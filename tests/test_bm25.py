import math
import unittest
from unittest.mock import patch

from app.bm25 import BM25Index, bigrams
from app.chunker import chunk_pages
from app.rag import ask
from app.retriever import retrieve


class BM25Test(unittest.TestCase):
    def test_bigrams_keep_word_boundaries_and_lowercase(self):
        self.assertEqual(list(bigrams("연구비는 A-B, CD 1")), ["연구", "구비", "비는", "cd"])

    def test_score_frequency_length_and_stable_order(self):
        docs = [{"text": s, "chunk_id": i} for i, s in enumerate(["aa aa", "aa", "aa", "bb bb"])]
        index = BM25Index(docs)
        ranked = index.rank("aa aa")
        self.assertEqual(ranked, index.rank("AA"))
        self.assertEqual([r["chunk_id"] for r in ranked], [0, 1, 2, 3])
        expected = math.log(5 / 3.5) * 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 2 / 1.5))
        self.assertAlmostEqual(ranked[0]["score"], expected)
        self.assertEqual(ranked[-1]["score"], 0)
        self.assertNotIn("score", docs[0])
        self.assertEqual(len(retrieve("aa", index=index, top_k=2)), 2)

    def test_zero_score_only_enters_context_via_reference(self):
        chunks = chunk_pages([{"source": "a.pdf", "page": 1, "text":
                               "제1조(시작) 연구비는 제2조에 따른다.\n제2조(기준) 금액\n제3조(기타) 예외"}])
        index = BM25Index(chunks)
        trace = {}
        with patch("app.retriever.embed_query", side_effect=AssertionError):
            found = retrieve("연구비", index=index, trace=trace, link_references=True)
        self.assertEqual([c["article"] for c in found], ["제1조", "제2조"])
        self.assertEqual(found[1]["reference"]["retrieval_rank"], 2)
        self.assertEqual(found[1]["score"], 0)
        self.assertEqual(trace["initial_chunks"], trace["chunks"][:1])
        self.assertNotIn("vector_chunks", trace)

    def test_no_match_does_not_pad_or_call_models(self):
        index = BM25Index([{"text": "연구개발비"}])
        for query in ("법", "xyz"):
            trace = {}
            answer = ask(query, index=index, trace=trace)
            self.assertFalse(answer["answerable"])
            self.assertEqual(trace["chunks"], [])
            self.assertEqual(trace["api_calls"], [])
            self.assertIsNotNone(trace["timings_ms"]["total"])
