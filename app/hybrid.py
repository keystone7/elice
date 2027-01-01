"""같은 청크를 대상으로 계산한 벡터 순위와 BM25 순위를 RRF로 결합한다."""

from app.bm25 import BM25Index
from app.config import RRF_K as K
from app.vector_store import Index


SETTINGS = {"method": "rrf", "k": K, "candidates": "all", "bm25_min_exclusive": 0,
            "tie_break": "index_order"}


class HybridIndex:
    def __init__(self, vector: Index):
        self.vector = vector
        self.chunks = vector[1]
        if len({c["chunk_id"] for c in self.chunks}) != len(self.chunks):
            raise ValueError("하이브리드 검색에는 고유한 청크 ID가 필요합니다.")
        self.bm25 = BM25Index(self.chunks)

    def fuse(self, vector_ranked: list[dict], bm25_ranked: list[dict]) -> list[dict]:
        """두 검색기의 원점수는 진단용으로만 남긴다. 순위는 1부터 센다."""
        vector = {c["chunk_id"]: (i, c["score"]) for i, c in enumerate(vector_ranked, 1)}
        keyword = {c["chunk_id"]: (i, c["score"]) for i, c in enumerate(bm25_ranked, 1)
                   if c["score"] > 0}
        fused = []
        for chunk in self.chunks:
            cid = chunk["chunk_id"]
            vr, vs = vector[cid]
            br, bs = keyword.get(cid, (None, 0.0))
            score = 1 / (K + vr)
            if br is not None:
                score += 1 / (K + br)
            fused.append({**chunk, "score": score, "fusion": {
                "vector_rank": vr, "vector_score": vs, "bm25_rank": br, "bm25_score": bs,
            }})
        # 같은 점수는 인덱스 순서를 유지한다. 하위 청크도 참조 연결에 필요하다.
        return sorted(fused, key=lambda c: c["score"], reverse=True)
