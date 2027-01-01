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

    def test_revision_preserves_old_reports_and_distinguishes_supplementary_sources(self):
        from evaluation import oracle, runner

        old = DATA / "evaluation" / "golden_set_v2.json"
        baseline = DATA.parent / "results" / "baseline_v2" / "run_config.json"
        self.assertEqual(runner._digest(old), json.loads(baseline.read_text(encoding="utf-8"))[
            "settings"]["golden_set_sha256"])
        self.assertNotEqual(runner._digest(old), runner._digest(runner.GOLDEN_SET))
        qs = {q["id"]: q for q in self.questions}
        supplemental = {(k, e["id"]) for k, q in qs.items() for e in q["evidence"]
                        if not e.get("required_for_recall", True)}
        self.assertEqual(supplemental, {("Q11", "E2"), ("Q16", "E2"), ("Q30", "E4")})
        contexts = oracle.build_contexts(qs, self.pages)
        self.assertTrue(any("미리 통지" in c["text"] for c in contexts["Q03"]))
        self.assertTrue(any("국가연구개발혁신법" in c["text"] for c in contexts["Q16"]))
        self.assertEqual(qs["Q25"]["required_facts"][0]["evidence_ids"], ["E1", "E2"])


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
