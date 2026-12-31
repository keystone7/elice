import argparse
from pathlib import Path
from typing import Any

from openai import APIError, APIStatusError

from app.embedder import embed_query
from app.references import link_reference
from app.tracing import Trace, measure
from app.vector_store import Index, load_index, search


def ranked_chunk(rank: int, chunk: dict[str, Any]) -> dict[str, Any]:
    if "spans" in chunk:
        return {**chunk, "rank": rank}
    start = chunk.get("start")
    if start is None:
        # 위치를 저장하기 전의 인덱스는 500자 청크, 100자 중복으로 생성했다.
        prefix = f"{Path(chunk['source']).stem}_p{chunk['page']}_c"
        number = chunk["chunk_id"].removeprefix(prefix)
        if chunk["chunk_id"].startswith(prefix) and number.isdecimal():
            start = int(number) * 400
    return {
        "rank": rank,
        "chunk_id": chunk["chunk_id"],
        "source": chunk["source"],
        "page": chunk["page"],
        "start": start,
        "end": start + len(chunk["text"]) if start is not None else None,
        "text": chunk["text"],
        "score": chunk["score"],
    }


def retrieve(
    query: str, top_k: int = 5, index: Index | None = None, *, trace: Trace | None = None,
    link_references: bool = False,
) -> list[dict[str, Any]]:
    query = query.strip()
    if not query:
        raise ValueError("질문을 입력하세요.")
    if top_k < 1:
        raise ValueError("top_k는 1 이상이어야 합니다.")

    if index is None:
        with measure(trace, "index_load"):
            index = load_index()
    if link_references and not any(c.get("article") for c in index[1]):
        raise ValueError("참조 조항 연결에는 조문 정보가 있는 계층형 인덱스가 필요합니다.")

    with measure(trace, "total", "retrieval"):
        with measure(trace, "query_embedding", "retrieval"):
            query_vector = embed_query(query, trace=trace)
        with measure(trace, "vector_search", "retrieval"):
            ranked = search(query_vector, top_k=len(index[1]) if link_references else top_k, index=index)
        chunks = ranked
        if link_references:
            with measure(trace, "reference_linking", "retrieval"):
                chunks = link_reference(ranked, top_k)
                if trace is not None:
                    trace["vector_chunks"] = [
                        ranked_chunk(i, c) for i, c in enumerate(ranked[:top_k], 1)
                    ]
        if trace is not None:
            trace["chunks"] = [ranked_chunk(i, chunk) for i, chunk in enumerate(chunks, 1)]
        return chunks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="저장된 인덱스에서 질문과 관련된 청크를 검색합니다.")
    parser.add_argument("query", help="검색할 질문")
    parser.add_argument("--top-k", type=int, default=5, help="최대 검색 결과 수")
    parser.add_argument("--link-references", action="store_true", help="참조 조항 자동 연결")
    parser.add_argument("--index-dir", help="검색할 인덱스 폴더")
    args = parser.parse_args()

    try:
        index = load_index(args.index_dir) if args.index_dir else None
        results = retrieve(args.query, top_k=args.top_k, index=index, link_references=args.link_references)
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
