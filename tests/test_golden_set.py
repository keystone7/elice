import json
import re
import unittest
from collections import Counter
from pathlib import Path

from app.loader import load_pdf
from app.preprocessor import preprocess_pages
from app.schemas import AskRequest


DATA = Path(__file__).resolve().parents[1] / "data"


class GoldenSetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = DATA / "evaluation" / "golden_set.json"
        cls.questions = json.loads(path.read_text(encoding="utf-8"))
        cls.pages = {
            (pdf.name, page["page"]): page["text"]
            for pdf in (DATA / "raw").glob("*.pdf")
            for page in preprocess_pages(load_pdf(pdf))
        }

    def test_questions(self):
        ids = [q["id"] for q in self.questions]
        self.assertCountEqual(ids, [f"Q{i:02}" for i in range(1, 31)])
        self.assertEqual(len({q["question"] for q in self.questions}), len(ids))
        self.assertEqual(
            Counter(q["expected_behavior"] for q in self.questions),
            {"answer": 24, "abstain": 2, "clarify": 1, "partial_answer": 3},
        )
        for q in self.questions:
            with self.subTest(question=q["id"]):
                AskRequest(question=q["question"])
                self.assertTrue(q["reference_answer"].strip())
                self.assertEqual(len(q["special_cases"]), len(set(q["special_cases"])))

    def test_fact_links(self):
        for q in self.questions:
            with self.subTest(question=q["id"]):
                facts = q["required_facts"]
                evidence = q["evidence"]
                fact_ids = {fact["id"] for fact in facts}
                evidence_ids = {entry["id"] for entry in evidence}
                self.assertEqual(len(fact_ids), len(facts))
                self.assertEqual(len(evidence_ids), len(evidence))
                self.assertEqual(bool(facts), q["expected_behavior"] != "abstain")
                referenced = set()
                for fact in facts:
                    self.assertTrue(fact["content"].strip())
                    links = fact["evidence_ids"]
                    self.assertTrue(links)
                    self.assertEqual(len(links), len(set(links)))
                    referenced.update(links)
                self.assertEqual(referenced, evidence_ids)
                if q["expected_behavior"] == "partial_answer":
                    covered = set()
                    for part in q["criteria"]["subquestions"]:
                        if part["expected_behavior"] == "answer":
                            self.assertTrue(part["fact_ids"])
                        else:
                            self.assertIn(part["expected_behavior"], {"abstain", "clarify"})
                            self.assertTrue(part["reason"].strip())
                        covered.update(part.get("fact_ids", []))
                    self.assertEqual(covered, fact_ids)

    def test_criteria(self):
        fields = {
            "procedure": ["required_order"],
            "comparison": ["differences"],
            "reasoning": ["reasoning_steps", "conclusion"],
            "false_premise": ["premise_correction"],
            "insufficient_information": ["required_information"],
            "partial_answer": ["subquestions"],
        }
        for q in self.questions:
            with self.subTest(question=q["id"]):
                criteria = q["criteria"]
                for kind in [q["question_type"], *q["special_cases"]]:
                    for key in fields.get(kind, []):
                        self.assertTrue(criteria[key])
                for option in criteria.get("required_information", []):
                    self.assertIsInstance(option, list)
                    self.assertTrue(option)
                    self.assertTrue(all(item.strip() for item in option))

    def resolve_span(self, source, span):
        page = span["page"]
        text = span["text"]
        self.assertTrue(text.strip())
        # 시작 위치를 기준으로 세므로 서로 겹치는 일치도 포함한다.
        pattern = f"(?={re.escape(text)})"
        matches = list(re.finditer(pattern, self.pages[source, page]))
        if "occurrence" not in span:
            self.assertEqual(len(matches), 1, (source, page, text))
        occurrence = span.get("occurrence", 1)
        self.assertIs(type(occurrence), int)
        self.assertTrue(1 <= occurrence <= len(matches), (source, page, text))
        start = matches[occurrence - 1].start()
        return page, start, start + len(text)

    def test_evidence_locations(self):
        for q in self.questions:
            for entry in q["evidence"]:
                with self.subTest(question=q["id"], evidence=entry["id"]):
                    self.assertTrue(entry["article"].strip())
                    self.assertTrue(entry["alternatives"])
                    seen = set()
                    for alt in entry["alternatives"]:
                        self.assertTrue(alt["spans"])
                        ranges = [self.resolve_span(entry["source"], s) for s in alt["spans"]]
                        self.assertEqual(ranges, sorted(set(ranges)))
                        self.assertNotIn(tuple(ranges), seen)
                        seen.add(tuple(ranges))
