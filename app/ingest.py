import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
from openai import APIError, APIStatusError
from pypdf.errors import PyPdfError

from app.chunker import CHUNK_OVERLAP, CHUNK_SIZE, chunk_pages
from app.embedder import embed_chunks
from app.loader import load_pdf
from app.preprocessor import preprocess_pages
from app.tracing import Trace, measure
from app.vector_store import INDEX_DIR, load_index, save_index


RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def ingest(raw_dir: Path = RAW_DIR, index_dir: Path = INDEX_DIR) -> None:
    trace = {
        "index_id": uuid4().hex,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "documents": [],
        "api_calls": [],
        "timings_ms": {},
    }
    with measure(trace, "total"):
        _build_index(raw_dir, index_dir, trace)

    (index_dir / "ingest.json").write_text(
        json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"저장 위치: {index_dir}")


def _build_index(raw_dir: Path, index_dir: Path, trace: Trace) -> None:
    pdf_paths = sorted(
        path for path in raw_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )
    if not pdf_paths:
        raise ValueError(f"{raw_dir}에 PDF 파일이 없습니다.")

    pages = []
    with measure(trace, "pdf_extraction"):
        for path in pdf_paths:
            try:
                document = load_pdf(path)
            except PyPdfError as exc:
                raise ValueError(f"{path.name}을 읽지 못했습니다. {exc}") from exc
            pages.extend(document)
            trace["documents"].append({"source": path.name, "pages": len(document)})
            print(f"  {path.name} ({len(document)}페이지)")
    print(f"[1/4] PDF {len(pdf_paths)}개에서 총 {len(pages)}페이지를 읽었습니다.")

    with measure(trace, "preprocessing"):
        cleaned = preprocess_pages(pages)
    with measure(trace, "chunking"):
        chunks = chunk_pages(cleaned)
    if not chunks:
        raise ValueError("PDF에서 임베딩할 텍스트를 찾지 못했습니다.")
    print(f"[2/4] 청크 {len(chunks)}개를 만들었습니다.")

    print("[3/4] 엘리스 API로 임베딩을 요청합니다.", flush=True)
    with measure(trace, "document_embedding"):
        embedded = embed_chunks(chunks, trace=trace)
    with measure(trace, "index_save"):
        save_index(embedded, index_dir)

    with measure(trace, "index_verify"):
        vectors, metadata = load_index(index_dir)
        expected = np.asarray([chunk["embedding"] for chunk in embedded], dtype=np.float32)
        if metadata != chunks or not np.array_equal(vectors, expected):
            raise ValueError("저장한 인덱스가 원본 청크 또는 임베딩과 일치하지 않습니다.")
    trace["chunk_count"], trace["dimensions"] = vectors.shape
    print(f"[4/4] 벡터 {vectors.shape[0]}개({vectors.shape[1]}차원)와 메타데이터 저장 검증 완료")


if __name__ == "__main__":
    try:
        ingest()
    except APIStatusError as exc:
        raise SystemExit(f"임베딩 API 요청 실패 (HTTP {exc.status_code})") from None
    except APIError as exc:
        raise SystemExit(f"임베딩 API 호출 실패 ({type(exc).__name__})") from None
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
