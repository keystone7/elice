import json
import unittest

from app.chunker import chunk_pages
from app.generator import build_citations, build_prompt
from app.retriever import ranked_chunk
from evaluation import ablation, metrics, runner


def page(text, number=1, source="test.pdf"):
    return {"source": source, "page": number, "text": text}


class ChunkerTest(unittest.TestCase):
    def test_whitespace_only_deduplication_preserves_word_boundaries(self):
        original = "신청 기한은 30일"
        copies = [original, "  신청\n기한은  30일\t", "신청 기한은 30일\n"]
        changed = ["신청기한은 30일", "신청 기한은 31일"]
        pages = [page(text, n) for n, text in enumerate(copies + changed, 1)]
        pages.append(page(original, source="other.pdf"))
        result = chunk_pages(pages)
        self.assertEqual([c["text"] for c in result], [original, *changed, original])
        self.assertEqual(build_citations([1], result)[0]["pages"], [1, 2, 3])
        self.assertEqual(len(chunk_pages(pages, strategy="hierarchical_exact")), len(pages))

    def test_whitespace_variant_evidence_after_shift_is_counted_and_removed_once(self):
        original = "제1조(신청) 제출 기한은 30일 이내다."
        other = "제1조(신청) 제출\n  기한은\t30일 이내다."
        raw = [page(original), page(other, 2)]
        pages = {(p["source"], p["page"]): p["text"] for p in raw}
        chunks = chunk_pages(raw)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"], original)
        row = {
            "id": "Q01", "status": "completed", "question": "기한은?",
            "chunks": [ranked_chunk(1, chunks[0])],
            "messages": [{"role": "user", "content": build_prompt("기한은?", chunks)}],
            "response": {"answer": "30일", "citations": build_citations([1], chunks)},
        }
        question = {
            "id": "Q01", "required_facts": [{"id": "F1", "evidence_ids": ["E1"]}],
            "evidence": [{"id": "E1", "source": "test.pdf",
                          "alternatives": [{"spans": [{"page": 2, "text": "30일"}]}]}],
        }
        result = metrics.calculate(question, row, "correct", pages)
        self.assertEqual(result["recall_at_5"]["score"], 100)
        self.assertEqual(result["evidence_quality"]["cited_chars"], len(original))
        self.assertEqual(result["evidence_quality"]["matched_chars"], 3)
        target = ablation.Target(id="Q01", fact_id="F1", claim="30일")
        data, audit = ablation.prepare(target, question, row, pages)
        self.assertNotIn("30일", data["chunks"][0]["text"])
        self.assertEqual(audit["removed"][0]["offset"], original.index("30일"))
        pages["test.pdf", 2] = other.replace("30일", "31일")
        self.assertFalse(metrics._matches_original(chunks[0], pages))

    def test_exact_match_per_document_only(self):
        same = "제1조(신청) ① 10일 이내 신청한다."
        pages = [page(same + "\n" + same), page(same, 2),
                 page(same.replace("10일", "11일"), 3), page(same, source="other.pdf")]
        raw = chunk_pages(pages, strategy="hierarchical_raw")
        result = chunk_pages(pages)
        self.assertEqual(len(raw), 5)
        self.assertEqual([c["chunk_id"] for c in result], [raw[i]["chunk_id"] for i in (0, 3, 4)])
        self.assertEqual([loc["spans"] for loc in result[0]["alternative_locations"]],
                         [raw[1]["spans"], raw[2]["spans"]])
        self.assertEqual(build_citations([1], result)[0]["pages"], [1, 2])
        self.assertEqual(len(chunk_pages([page(same), page(same, 2)], strategy="fixed")), 2)

    def test_duplicate_across_page_break_scores_once_and_supports_ablation(self):
        text = "제1조(기한) 신청은\n30일 이내로 한다."
        raw = [page(text), page(text.split("\n")[0], 2), page(text.split("\n")[1], 3)]
        pages = {(p["source"], p["page"]): p["text"] for p in raw}
        chunks = chunk_pages(raw)
        self.assertEqual(len(chunks), 1)
        citations = build_citations([1], chunks)
        self.assertEqual(citations[0]["pages"], [1, 2, 3])
        row = {
            "id": "Q01", "status": "completed", "question": "기한은?",
            "chunks": [ranked_chunk(1, chunks[0])],
            "messages": [{"role": "user", "content": build_prompt("기한은?", chunks)}],
            "response": {"answer": "30일", "citations": citations},
        }
        question = {
            "id": "Q01", "required_facts": [{"id": "F1", "evidence_ids": ["E1"]}],
            "evidence": [{"id": "E1", "source": "test.pdf",
                          "alternatives": [{"spans": [{"page": 3, "text": "30일"}]}]}],
        }
        result = metrics.calculate(question, row, "correct", pages)
        self.assertEqual(result["recall_at_5"]["score"], 100)
        self.assertEqual(result["evidence_quality"]["cited_chars"], len(text))
        self.assertEqual(result["evidence_quality"]["matched_chars"], 3)
        target = ablation.Target(id="Q01", fact_id="F1", claim="30일")
        data, audit = ablation.prepare(target, question, row, pages)
        self.assertNotIn("30일", data["chunks"][0]["text"])
        self.assertEqual(audit["removed"][0]["offset"], text.index("30일"))
        chunks[0]["alternative_locations"][0]["spans"][-1]["end"] -= 1
        with self.assertRaisesRegex(ValueError, "원문"):
            metrics.calculate(question, row, "correct", pages)

    def test_article_threshold_and_repeated_numbers(self):
        first = "제2조의2(정의) ① 가\n② 나"
        text = first + "\n제2조의2(정의) 다\n부칙 <제1호>\n제1조(시행일) 라"
        result = chunk_pages([page(text)], len(first), 2)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]["level"], "article")
        self.assertEqual(result[0]["text"], first)
        self.assertEqual(result[0]["article"], "제2조의2")
        self.assertEqual(result[0]["article_title"], "정의")
        self.assertNotEqual(result[0]["chunk_id"], result[1]["chunk_id"])
        self.assertTrue(result[2]["text"].startswith("부칙 <제1호>\n제1조"))

    def test_paragraph_then_item_preserves_intro_and_excludes_siblings(self):
        text = ("제12조(지급) ① 다음 각 호에 한한다.\n1. 사과와 배를 지급한다.\n"
                "1의2. 감과 밤을 지급한다.\n② 예외를 인정한다.")
        result = chunk_pages([page(text)], 32, 4)
        self.assertEqual([c["level"] for c in result], ["item", "item", "paragraph"])
        self.assertEqual(result[1]["paragraph"], "①")
        self.assertEqual(result[1]["item"], "1의2.")
        self.assertIn("제12조(지급) ① 다음 각 호에 한한다.", result[1]["text"])
        self.assertNotIn("사과", result[1]["text"])
        self.assertNotIn("다음 각 호", result[2]["text"])
        self.assertEqual(result[2]["paragraph"], "②")

    def test_fixed_fallback_and_non_legal_documents(self):
        text = "제1조(신청) " + "가" * 30
        result = chunk_pages([page(text)], 12, 3, strategy="hierarchical_raw")
        self.assertEqual([c["level"] for c in result], ["fixed"] * 3)
        self.assertTrue(all(c["text"].startswith("제1조(신청)") for c in result))
        self.assertEqual(result[0]["spans"][-1]["end"] - result[1]["spans"][-1]["start"], 3)
        merged = chunk_pages([page(text)], 12, 3, strategy="hierarchical_exact")
        self.assertEqual(len(merged), 2)
        self.assertEqual(merged[1]["alternative_locations"][0]["spans"], result[2]["spans"])
        # 제목 뒤의 공백과 개행 차이까지 무시하면 세 조각 모두 같다.
        normalized = chunk_pages([page(text)], 12, 3)
        self.assertEqual(len(normalized), 1)
        self.assertEqual(len(normalized[0]["alternative_locations"]), 2)
        other = [page("연구개발과제 수행과 관련한 문서")]
        self.assertEqual(chunk_pages(other, 8, 2), chunk_pages(other, 8, 2, strategy="fixed"))
        old = chunk_pages([page(text)], 12, 3, strategy="fixed")
        self.assertEqual(old[1]["start"], 9)
        self.assertNotIn("spans", old[0])

    def test_multipage_trace_citation_scoring_and_ablation(self):
        raw = [page("법제처 1 국가법령정보센터\n테스트법\n제3조(기한) ① 신청은"),
               page("법제처 2 국가법령정보센터\n테스트법\n30일 이내로 한다.", 2)]
        pages = {(p["source"], p["page"]): p["text"] for p in raw}
        chunks = chunk_pages(raw)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["text"], "테스트법\n제3조(기한) ① 신청은\n30일 이내로 한다.")
        citations = build_citations([1], chunks)
        self.assertEqual(citations[0]["pages"], [1, 2])
        row = {
            "status": "completed", "question": "언제?", "id": "Q01",
            "chunks": [ranked_chunk(1, {**chunks[0], "score": 1.0})],
            "messages": [{"role": "user", "content": build_prompt("언제?", chunks)}],
            "response": {"answer": "30일", "citations": citations},
        }
        spans = [{"page": 1, "text": "신청은"}, {"page": 2, "text": "30일"}]
        question = {
            "id": "Q01", "required_facts": [{"id": "F1", "evidence_ids": ["E1"]}],
            "evidence": [{"id": "E1", "source": "test.pdf", "alternatives": [{"spans": spans}]}],
        }
        result = metrics.calculate(question, row, "correct", pages)
        self.assertEqual(result["recall_at_5"]["score"], 100)
        self.assertEqual(result["evidence_quality"]["matched_chars"], 6)
        target = ablation.Target(id="Q01", fact_id="F1", claim="30일")
        data, audit = ablation.prepare(target, question, row, pages)
        self.assertEqual([s["page"] for s in audit["removed"]], [1, 2])
        self.assertNotIn("30일", data["chunks"][0]["text"])
        citations[0]["pages"] = [1]
        with self.assertRaisesRegex(ValueError, "인용"):
            metrics.calculate(question, row, "correct", pages)
        row["chunks"][0]["spans"][-1]["end"] -= 1
        with self.assertRaisesRegex(ValueError, "원문"):
            metrics.calculate(question, row, "correct", pages)

    def test_all_registered_evidence_is_preserved(self):
        pages = metrics.load_pages()
        chunks = chunk_pages([page(text, n, source) for (source, n), text in pages.items()])
        self.assertEqual(len(chunks), len({c["chunk_id"] for c in chunks}))
        self.assertEqual(len(chunks), len({(c["source"], tuple(c["text"].split())) for c in chunks}))
        self.assertTrue(all(metrics._matches_original(c, pages) for c in chunks))
        combined = metrics._union(chunks)
        for question in json.loads(runner.GOLDEN_SET.read_text(encoding="utf-8")):
            for eid, choices in metrics.resolve_locations(question, pages).items():
                with self.subTest(qid=question["id"], evidence=eid):
                    self.assertTrue(all(pos <= combined for pos in choices))
