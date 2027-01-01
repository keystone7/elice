import argparse
import json
from pathlib import Path
from typing import Any

from openai import APIError, APIStatusError

from app.bm25 import BM25Index
from app.config import INDEX_DIR, LINK_REFERENCES, RETRIEVER, TOP_K
from app.embedder import embed_query
from app.hybrid import HybridIndex
from app.references import link_reference
from app.tracing import Trace, measure
from app.vector_store import Index, load_index, search


RETRIEVERS = ("vector", "bm25", "hybrid")
SearchIndex = Index | BM25Index | HybridIndex


def add_search_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR, help="검색할 인덱스 폴더")
    parser.add_argument("--retriever", choices=RETRIEVERS, default=RETRIEVER,
                        help=f"최초 검색 방식 (기본 {RETRIEVER})")
    parser.add_argument("--link-references", action=argparse.BooleanOptionalAction,
                        default=LINK_REFERENCES, help="참조 조항 자동 연결 (기본 사용)")


def load_search_index(directory: str | Path = INDEX_DIR, retriever: str = RETRIEVER) -> SearchIndex:
    if retriever == "vector":
        return load_index(directory)
    if retriever == "hybrid":
        return HybridIndex(load_index(directory))
    if retriever == "bm25":
        path = Path(directory) / "metadata.json"
        return BM25Index(json.loads(path.read_text(encoding="utf-8")))
    raise ValueError(f"지원하지 않는 검색 방식입니다. {retriever}")


def has_articles(index: SearchIndex) -> bool:
    chunks = index.chunks if isinstance(index, (BM25Index, HybridIndex)) else index[1]
    return any(c.get("article") for c in chunks)


def rank_vector(query: str, index: Index, top_k: int, trace: Trace | None = None) -> list[dict]:
    with measure(trace, "query_embedding", "retrieval"):
        query_vector = embed_query(query, trace=trace)
    with measure(trace, "vector_search", "retrieval"):
        return search(query_vector, top_k=top_k, index=index)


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
        **({"fusion": chunk["fusion"]} if "fusion" in chunk else {}),
    }


def retrieve(
    query: str, top_k: int = TOP_K, index: SearchIndex | None = None, *, trace: Trace | None = None,
    link_references: bool | None = None,
) -> list[dict[str, Any]]:
    query = query.strip()
    if not query:
        raise ValueError("질문을 입력하세요.")
    if top_k < 1:
        raise ValueError("top_k는 1 이상이어야 합니다.")

    if index is None:
        with measure(trace, "index_load"):
            index = load_search_index()
    if link_references is None:
        # 직접 전달한 과거 고정 길이 인덱스에는 연결할 조문이 없다.
        link_references = LINK_REFERENCES and has_articles(index)
    if link_references and not has_articles(index):
        raise ValueError("참조 조항 연결에는 조문 정보가 있는 계층형 인덱스가 필요합니다.")

    with measure(trace, "total", "retrieval"):
        if isinstance(index, HybridIndex):
            vector = rank_vector(query, index.vector, len(index.chunks), trace)
            with measure(trace, "bm25_search", "retrieval"):
                keyword = index.bm25.rank(query)
            with measure(trace, "rrf", "retrieval"):
                ranked = index.fuse(vector, keyword)
            initial_key, rank_key = "initial_chunks", "retrieval_rank"
        elif isinstance(index, BM25Index):
            with measure(trace, "bm25_search", "retrieval"):
                ranked = index.rank(query)
                # 일치하는 단어가 없으면 임의의 청크로 채우지 않는다.
                top_k = sum(c["score"] > 0 for c in ranked[:top_k])
            initial_key, rank_key = "initial_chunks", "retrieval_rank"
        else:
            ranked = rank_vector(query, index, len(index[1]) if link_references else top_k, trace)
            initial_key, rank_key = "vector_chunks", "vector_rank"
        chunks = ranked[:top_k]
        if link_references:
            with measure(trace, "reference_linking", "retrieval"):
                chunks = link_reference(ranked, top_k, rank_key=rank_key)
                if trace is not None:
                    trace[initial_key] = [
                        ranked_chunk(i, c) for i, c in enumerate(ranked[:top_k], 1)
                    ]
        if trace is not None:
            trace["chunks"] = [ranked_chunk(i, chunk) for i, chunk in enumerate(chunks, 1)]
        return chunks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="저장된 인덱스에서 질문과 관련된 청크를 검색합니다.")
    parser.add_argument("query", help="검색할 질문")
    parser.add_argument("--top-k", type=int, default=TOP_K, help="최대 검색 결과 수")
    add_search_arguments(parser)
    args = parser.parse_args()

    try:
        index = load_search_index(args.index_dir, args.retriever)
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
            f"({result['chunk_id']}, 검색 점수 {result['score']:.4f})"
        )
        print(result["text"], end="\n\n")
