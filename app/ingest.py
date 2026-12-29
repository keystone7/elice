from pathlib import Path

import numpy as np
from openai import APIError, APIStatusError

from app.chunker import chunk_pages
from app.embedder import embed_chunks
from app.loader import load_pdf
from app.preprocessor import preprocess_pages
from app.vector_store import INDEX_DIR, load_index, save_index


PDF_PATH = Path(__file__).resolve().parent.parent / "data" / "arcaea_system.pdf"


def ingest(pdf_path: Path = PDF_PATH, index_dir: Path = INDEX_DIR) -> None:
    pages = load_pdf(pdf_path)
    print(f"[1/4] {pdf_path.name}에서 {len(pages)}페이지를 읽었습니다.")

    chunks = chunk_pages(preprocess_pages(pages))
    if not chunks:
        raise ValueError("PDF에서 임베딩할 텍스트를 찾지 못했습니다.")
    print(f"[2/4] 청크 {len(chunks)}개를 만들었습니다.")

    print("[3/4] 엘리스 API로 임베딩을 요청합니다.", flush=True)
    embedded = embed_chunks(chunks)
    save_index(embedded, index_dir)

    vectors, metadata = load_index(index_dir)
    expected = np.asarray([chunk["embedding"] for chunk in embedded], dtype=np.float32)
    if metadata != chunks or not np.array_equal(vectors, expected):
        raise ValueError("저장한 인덱스가 원본 청크 또는 임베딩과 일치하지 않습니다.")
    print(f"[4/4] 벡터 {vectors.shape[0]}개({vectors.shape[1]}차원)와 메타데이터 저장 검증 완료")
    print(f"저장 위치: {index_dir}")


if __name__ == "__main__":
    try:
        ingest()
    except APIStatusError as exc:
        raise SystemExit(f"임베딩 API 요청 실패 (HTTP {exc.status_code})") from None
    except APIError as exc:
        raise SystemExit(f"임베딩 API 호출 실패 ({type(exc).__name__})") from None
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
