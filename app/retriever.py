import argparse
from typing import Any

from openai import APIError, APIStatusError

from app.embedder import embed_query
from app.vector_store import Index, load_index, search


def retrieve(
    query: str, top_k: int = 5, index: Index | None = None
) -> list[dict[str, Any]]:
    query = query.strip()
    if not query:
        raise ValueError("질문을 입력하세요.")
    if top_k < 1:
        raise ValueError("top_k는 1 이상이어야 합니다.")

    if index is None:
        index = load_index()

    query_vector = embed_query(query)
    return search(query_vector, top_k=top_k, index=index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="저장된 인덱스에서 질문과 관련된 청크를 검색합니다.")
    parser.add_argument("query", help="검색할 질문")
    parser.add_argument("--top-k", type=int, default=5, help="최대 검색 결과 수")
    args = parser.parse_args()

    try:
        results = retrieve(args.query, top_k=args.top_k)
    except APIStatusError as exc:
        raise SystemExit(f"임베딩 API 요청 실패 (HTTP {exc.status_code})") from None
    except APIError as exc:
        raise SystemExit(f"임베딩 API 호출 실패 ({type(exc).__name__})") from None
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None

    for rank, result in enumerate(results, start=1):
        print(
            f"[{rank}] {result['source']} p.{result['page']} "
            f"({result['chunk_id']}, 유사도 {result['score']:.4f})"
        )
        print(result["text"], end="\n\n")
