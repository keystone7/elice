import unittest
from unittest.mock import patch

import numpy as np

from app.chunker import chunk_pages
from app.hybrid import HybridIndex
from app.retriever import retrieve


class HybridTest(unittest.TestCase):
    def setUp(self):
        self.chunks = chunk_pages([{"source": "a.pdf", "page": 1, "text":
            "제1조(시작) 연구비는 제2조에 따른다.\n제2조(기준) 금액\n제3조(기타) 예외"}])
        self.index = HybridIndex((np.array([[-1, 0], [0, 1], [1, 0]], dtype=np.float32), self.chunks))

    @patch("app.retriever.embed_query", return_value=[1, 0])
    def test_fusion_precedes_reference_expansion(self, embed):
        trace = {}
        found = retrieve("연구비", top_k=1, index=self.index, trace=trace, link_references=True)
        embed.assert_called_once()
        self.assertEqual([c["article"] for c in found], ["제1조", "제2조"])
        self.assertEqual(found[0]["fusion"]["vector_rank"], 3)
        self.assertEqual(found[0]["fusion"]["bm25_rank"], 1)
        self.assertAlmostEqual(found[0]["score"], 1 / 63 + 1 / 61)
        self.assertEqual(found[1]["reference"]["retrieval_rank"], 3)
        self.assertEqual(trace["initial_chunks"], trace["chunks"][:1])
        self.assertNotIn("score", self.chunks[0])

    @patch("app.retriever.embed_query", return_value=[1, 0])
    def test_no_keyword_match_preserves_vector_order(self, embed):
        found = retrieve("xyz", index=self.index)
        self.assertEqual([c["article"] for c in found], ["제3조", "제2조", "제1조"])
        self.assertTrue(all(c["fusion"]["bm25_rank"] is None for c in found))
        self.assertAlmostEqual(found[0]["score"], 1 / 61)

    def test_rank_ties_follow_index_order_without_raw_score_weighting(self):
        a, b, c = self.chunks
        fused = self.index.fuse(
            [{**b, "score": 1}, {**a, "score": 0.1}, {**c, "score": 0}],
            [{**a, "score": 999}, {**b, "score": 1}, {**c, "score": 0}],
        )
        self.assertEqual([x["chunk_id"] for x in fused], [x["chunk_id"] for x in self.chunks])
        self.assertEqual(fused[0]["score"], fused[1]["score"])
        self.assertAlmostEqual(fused[2]["score"], 1 / 63)
