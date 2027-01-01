import json
import unittest

from app.generator import build_citations, build_prompt
from evaluation import metrics
from evaluation.runner import GOLDEN_SET


def entry(eid, *alternatives, source="a.pdf"):
    return {
        "id": eid, "source": source,
        "alternatives": [{"spans": spans} for spans in alternatives],
    }


def span(text, page=1, **extra):
    return {"page": page, "text": text, **extra}


def response(pages, ranges, cited):
    chunks = [
        {
            "rank": i, "chunk_id": f"chunk{i}", "source": source, "page": page,
            "start": start, "end": end, "text": pages[source, page][start:end],
        }
        for i, (source, page, start, end) in enumerate(ranges, 1)
    ]
    return {
        "status": "completed", "question": "질문", "chunks": chunks,
        "messages": [{"role": "user", "content": build_prompt("질문", chunks)}],
        "response": {"answer": "답변", "citations": build_citations(cited, chunks)},
    }


class MetricsTest(unittest.TestCase):
    def test_supplementary_text_contributes_precision_but_is_not_required(self):
        pages = {("a.pdf", 1): "ab01234567"}
        q = {"evidence": [entry("E1", [span("a")]),
                          {**entry("E2", [span("b")]), "required_for_recall": False}]}
        row = response(pages, [("a.pdf", 1, 0, 1)], [1])
        result = metrics.calculate(q, row, "correct", pages)
        self.assertEqual(result["required_ids"], ["E1"])
        self.assertEqual(result["context_recall"]["score"], 100)
        self.assertEqual(result["evidence_quality"]["score"], 100)
        row = response(pages, [("a.pdf", 1, 1, 2)], [1])
        result = metrics.calculate(q, row, "correct", pages)
        self.assertEqual(result["recall_at_5"]["score"], 0)
        self.assertEqual(result["evidence_quality"]["score"], 0)
        row = response(pages, [("a.pdf", 1, 0, 10)], [1])
        self.assertEqual(metrics.calculate(q, row, "correct", pages)["evidence_quality"]["score"], 40)
        q["evidence"][0]["required_for_recall"] = False
        with self.assertRaises(ValueError):
            metrics.resolve_locations(q, pages)

    def test_documented_example(self):
        text = "".join(chr(0xAC00 + i) for i in range(1400))
        pages = {("a.pdf", 1): text}
        q = {"evidence": [
            entry(eid, [span(text[a:b])])
            for eid, a, b in [("A", 0, 120), ("B", 200, 280), ("C", 640, 760), ("D", 950, 990)]
        ]}
        ranges = [(0, 500), (500, 750), (650, 900), (900, 1200), (1200, 1400)]
        row = response(pages, [("a.pdf", 1, a, b) for a, b in ranges], [1, 2, 3, 5])
        result = metrics.calculate(q, row, "correct", pages)
        quality = result["evidence_quality"]
        self.assertEqual(quality["cited_chars"], 1100)
        self.assertEqual(quality["matched_chars"], 320)
        self.assertEqual(quality["covered_ids"], ["A", "B", "C"])
        self.assertAlmostEqual(quality["score"], 100 * 640 / 1100 * 0.75)
        self.assertEqual(result["recall_at_5"]["score"], 100)

    def test_distinct_pages_and_alternatives_cannot_be_spliced(self):
        pages = {("a.pdf", i): "abc" for i in range(1, 5)}
        pages["b.pdf", 1] = "abc"
        q = {"evidence": [
            entry("E1", [span("abc"), span("abc", 2)], [span("abc", 3), span("abc", 4)]),
            entry("E2", [span("ab")]), entry("E3", [span("abc")], source="b.pdf"),
        ]}
        row = response(pages, [("a.pdf", i, 0, 3) for i in [1, 4, 3, 2]], [1, 2])
        result = metrics.calculate(q, row, "correct", pages)
        self.assertEqual(result["recall_at_5"]["covered_ids"], ["E1", "E2"])
        quality = result["evidence_quality"]
        self.assertEqual(quality["covered_ids"], ["E2"])
        # E1은 동률이므로 첫 위치를 선택하고 E2와 겹친 문자는 한 번만 센다.
        self.assertEqual(quality["matched_chars"], 3)
        self.assertAlmostEqual(quality["score"], 100 / 3)

    def test_occurrences_and_best_fraction(self):
        pages = {("a.pdf", 1): "aaaa bbcdefgh"}
        row = response(pages, [("a.pdf", 1, 1, 4), ("a.pdf", 1, 5, 12)], [1, 2])
        q = {"evidence": [entry("E", [span("bbcdefgh")], [span("aaa", occurrence=2)])]}
        result = metrics.calculate(q, row, "correct", pages)
        self.assertEqual(result["evidence_quality"]["matched_chars"], 3)
        self.assertEqual(result["evidence_quality"]["score"], 60)
        for invalid in [span("aaa"), span("aaa", occurrence=3), span("absent")]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                metrics.calculate({"evidence": [entry("E", [invalid])]}, row, "correct", pages)

    def test_rank_cutoff_actual_prompt_and_final_citations(self):
        pages = {("a.pdf", 1): "abcdef"}
        q = {"evidence": [entry("E", [span("f")])]}
        row = response(pages, [("a.pdf", 1, i, i + 1) for i in range(6)], [6])
        row["chunks"].reverse()
        result = metrics.calculate(q, row, "correct", pages)
        self.assertEqual(result["recall_at_5"]["score"], 0)
        self.assertEqual(result["context_recall"]["score"], 100)
        self.assertEqual(result["evidence_quality"]["score"], 100)
        row["messages"][0]["content"] = build_prompt("질문", [])
        with self.assertRaises(ValueError):
            metrics.calculate(q, row, "correct", pages)
        row["response"]["citations"] = []
        q = {"evidence": [entry("E", [span("a")])]}
        result = metrics.calculate(q, row, "correct", pages)
        self.assertEqual(result["recall_at_5"]["score"], 0)
        self.assertEqual(result["context_recall"]["score"], 0)
        self.assertEqual(result["evidence_quality"]["score"], 0)

    def test_eighth_chunk_can_complete_evidence_with_first_five(self):
        pages = {("a.pdf", 1): "abcdefgh"}
        row = response(pages, [("a.pdf", 1, i, i + 1) for i in range(8)], [1, 8])
        row["vector_chunks"] = row["chunks"][:5]
        question = {"evidence": [entry("E", [span("a"), span("h")])]}
        result = metrics.calculate(question, row, "correct", pages)
        self.assertEqual(result["recall_at_5"]["covered_ids"], [])
        self.assertEqual(result["context_recall"]["covered_ids"], ["E"])
        self.assertEqual(result["evidence_quality"]["score"], 100)

    def test_exclusions_timeout_and_incomplete_verdict(self):
        pages = {("a.pdf", 1): "abc"}
        q = {"evidence": [entry("E", [span("abc")])]}
        row = response(pages, [("a.pdf", 1, 0, 3)], [])
        for verdict, status in [(None, "pending"), ("critical_error", "skipped"),
                                ("non_critical_error", "skipped")]:
            result = metrics.calculate(q, row, verdict, pages)
            self.assertEqual(result["evidence_quality"]["status"], status)
            self.assertIsNone(result["evidence_quality"]["score"])
            self.assertEqual(result["recall_at_5"]["score"], 100)
        for chunks, score in [(None, 0), (row["chunks"], 100)]:
            timeout = {"status": "timeout", "chunks": chunks}
            result = metrics.calculate(q, timeout, None, pages)
            self.assertEqual(result["recall_at_5"]["score"], score)
            self.assertEqual(result["context_recall"]["score"], score)
            self.assertEqual(result["evidence_quality"]["status"], "skipped")
        excluded = metrics.calculate({"evidence": []}, row, "correct", pages)
        self.assertIsNone(excluded["recall_at_5"]["score"])
        self.assertIsNone(excluded["context_recall"]["score"])
        self.assertIsNone(excluded["evidence_quality"]["score"])

    def test_inconsistent_trace_rejected(self):
        pages = {("a.pdf", 1): "abc"}
        q = {"evidence": [entry("E", [span("abc")])]}
        row = response(pages, [("a.pdf", 1, 0, 3)], [1])
        row["response"]["citations"][0]["page"] = 2
        with self.assertRaisesRegex(ValueError, "인용"):
            metrics.calculate(q, row, "correct", pages)
        row["chunks"][0]["end"] = 2
        with self.assertRaisesRegex(ValueError, "원문"):
            metrics.calculate(q, row, "correct", pages)

    def test_all_golden_locations_resolve_on_preprocessed_pages(self):
        pages = metrics.load_pages()
        questions = json.loads(GOLDEN_SET.read_text(encoding="utf-8"))
        for q in questions:
            with self.subTest(qid=q["id"]):
                ranges = {
                    (e["source"], s["page"], 0, len(pages[e["source"], s["page"]]))
                    for e in q["evidence"] for s in e["alternatives"][0]["spans"]
                }
                row = response(pages, sorted(ranges), range(1, len(ranges) + 1))
                result = metrics.calculate(q, row, "correct", pages)
                if ranges:
                    self.assertEqual(result["evidence_quality"]["recall"], 1)
                    if len(ranges) <= 5:
                        self.assertEqual(result["recall_at_5"]["score"], 100)
                else:
                    self.assertEqual(result["status"], "skipped")
