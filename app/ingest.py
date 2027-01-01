import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
from openai import APIError, APIStatusError
from pypdf.errors import PyPdfError

from app.chunker import STRATEGIES, chunk_pages
from app.config import CHUNK_OVERLAP, CHUNK_SIZE, CHUNK_STRATEGY, INDEX_DIRS, RAW_DIR
from app.embedder import embed_chunks
from app.loader import load_pdf
from app.preprocessor import preprocess_pages
from app.tracing import Trace, measure
from app.vector_store import load_index, save_index


def ingest(
    raw_dir: Path = RAW_DIR, index_dir: Path | None = None, *,
    strategy: str = CHUNK_STRATEGY, dry_run: bool = False,
    reuse_index: Path | None = None,
) -> None:
    if strategy not in INDEX_DIRS:
        raise ValueError(f"지원하지 않는 청킹 방식입니다. {strategy}")
    index_dir = index_dir or INDEX_DIRS[strategy]
    if reuse_index is not None and reuse_index.resolve() == index_dir.resolve():
        raise ValueError("벡터를 가져올 인덱스와 저장할 인덱스 경로를 구분하세요.")
    trace = {
        "index_id": uuid4().hex,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "chunk_strategy": strategy,
        "documents": [],
        "api_calls": [],
        "timings_ms": {},
    }
    with measure(trace, "total"):
        chunks = _prepare_chunks(raw_dir, trace)
        if dry_run:
            print("청킹 확인 완료. 임베딩 호출과 인덱스 저장을 생략했습니다.")
            return
        _build_index(chunks, index_dir, trace, reuse_index)

    (index_dir / "ingest.json").write_text(
        json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"저장 위치: {index_dir}")


def _prepare_chunks(raw_dir: Path, trace: Trace) -> list[dict]:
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
        chunks = chunk_pages(cleaned, strategy=trace["chunk_strategy"])
    if not chunks:
        raise ValueError("PDF에서 임베딩할 텍스트를 찾지 못했습니다.")
    trace["chunk_levels"] = dict(Counter(c.get("level", "fixed") for c in chunks))
    trace["duplicates_removed"] = sum(len(c.get("alternative_locations", [])) for c in chunks)
    print(f"[2/4] {trace['chunk_strategy']} 청크 {len(chunks)}개 {trace['chunk_levels']}")
    print(f"  본문 중복 제거 {trace['duplicates_removed']}개")
    return chunks


def _reuse_embeddings(chunks: list[dict], directory: Path, trace: Trace) -> list[dict]:
    """기존 본문과 같은 입력만 재사용한다. 일치하지 않으면 유료 호출 없이 중단한다."""
    info = json.loads((directory / "ingest.json").read_text(encoding="utf-8"))
    models = {call["model"] for call in info["api_calls"]}
    if info.get("embedding_model"):
        models.add(info["embedding_model"])
    if len(models) != 1:
        raise ValueError("기존 인덱스의 임베딩 모델을 확인할 수 없습니다.")
    vectors, metadata = load_index(directory)
    lookup = {}
    for row, vector in zip(metadata, vectors, strict=True):
        lookup.setdefault((row["source"], row["text"]), vector)
    embedded = []
    for chunk in chunks:
        vector = lookup.get((chunk["source"], chunk["text"]))
        if vector is None:
            raise ValueError(f"기존 인덱스에 동일 본문이 없습니다. {chunk['chunk_id']}")
        embedded.append({**chunk, "embedding": vector})
    trace.update(embedding_model=models.pop(), reused_index_id=info["index_id"])
    return embedded


def _build_index(
    chunks: list[dict], index_dir: Path, trace: Trace, reuse_index: Path | None = None,
) -> None:
    if reuse_index is None:
        print("[3/4] 엘리스 API로 임베딩을 요청합니다.", flush=True)
        with measure(trace, "document_embedding"):
            embedded = embed_chunks(chunks, trace=trace)
    else:
        print("[3/4] 기존 인덱스에서 동일 본문의 벡터를 가져옵니다.")
        with measure(trace, "embedding_reuse"):
            embedded = _reuse_embeddings(chunks, reuse_index, trace)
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
    parser = argparse.ArgumentParser(description="PDF를 청킹하고 검색용 인덱스를 생성합니다.")
    parser.add_argument("--strategy", choices=STRATEGIES, default=CHUNK_STRATEGY)
    parser.add_argument("--index-dir", type=Path, help="생략하면 청킹 방식별 기본 경로에 저장")
    parser.add_argument("--reuse-index", type=Path, help="동일 본문의 벡터를 재사용할 기존 인덱스 경로")
    parser.add_argument("--dry-run", action="store_true", help="임베딩이나 저장 없이 청킹 결과만 확인")
    args = parser.parse_args()
    try:
        ingest(index_dir=args.index_dir, strategy=args.strategy, dry_run=args.dry_run,
               reuse_index=args.reuse_index)
    except APIStatusError as exc:
        raise SystemExit(f"임베딩 API 요청 실패 (HTTP {exc.status_code})") from None
    except APIError as exc:
        raise SystemExit(f"임베딩 API 호출 실패 ({type(exc).__name__})") from None
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
