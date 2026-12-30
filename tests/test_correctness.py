import copy
import json
import unittest

from evaluation.judges import correctness
from evaluation.runner import GOLDEN_SET


class CorrectnessInputTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions = {
            q["id"]: q for q in json.loads(GOLDEN_SET.read_text(encoding="utf-8"))
        }
        cls.template = correctness.PROMPT_PATH.read_text(encoding="utf-8")

    def prepare(self, qid):
        question = self.questions[qid]
        row = {
            "status": "completed", "id": qid, "question": question["question"],
            "messages": [{"role": "user", "content": json.dumps({
                "question": question["question"],
                "documents": [{"id": 1, "text": "전달된 원문"}],
            })}],
            "chunks": [{"text": "검색 후보"}], "response": {
                "answer": "최종 답변", "citations": [{"id": 1}]},
            "faithfulness": {"reason": "기존 채점 사유"},
        }
        data = correctness.build_input(row, question)
        return data, correctness.build_prompt(data, self.template)

    def test_every_fact_covered_and_no_previous_judgment(self):
        before = copy.deepcopy(self.questions)
        count = 0
        for qid, question in self.questions.items():
            with self.subTest(qid=qid):
                data, prompt = self.prepare(qid)
                self.assertEqual(data["question"], question["question"])
                self.assertEqual(data["chunks"], [{"id": 1, "text": "전달된 원문"}])
                self.assertEqual(data["answer"], "최종 답변")
                self.assertEqual(data["reference_answer"], question["reference_answer"])
                self.assertEqual(data["required_facts"], question["required_facts"])
                for key in ("metadata", "citations", "faithfulness", "model", "score"):
                    self.assertNotIn(key, data)
                self.assertNotIn("기존 채점 사유", json.dumps(data, ensure_ascii=False))
                specs = correctness.part_specs(data)
                count += len(specs)
                self.assertCountEqual(
                    [fid for spec in specs for fid in spec.fact_ids],
                    [f["id"] for f in question["required_facts"]],
                )
                for spec in specs:
                    for check in spec.extra_checks:
                        self.assertIn(check, prompt)
        self.assertEqual(count, 36)
        self.assertEqual(self.questions, before)

    def test_prompt_selects_applicable_rules_only(self):
        _, plain = self.prepare("Q01")
        _, correction = self.prepare("Q20")
        _, compound = self.prepare("Q30")
        self.assertNotIn("procedure_order", plain)
        self.assertNotIn("premise_correction", plain)
        self.assertIn("procedure_order", correction)
        self.assertIn("premise_correction", correction)
        self.assertNotIn("clarification", correction)
        self.assertIn("clarification", compound)
        self.assertIn("reasoning_steps", compound)
        self.assertNotIn("procedure_order", compound)

    def test_checks_for_compound_questions(self):
        expected = {
            "Q04": [([], ["refusal"])],
            "Q11": [(["F1"], ["clarification"])],
            "Q15": [(["F1", "F2"], []), (["F3", "F4"], []), ([], ["refusal"])],
            "Q24": [(["F1", "F2", "F3", "F4"], ["comparison"]), ([], ["clarification"])],
            "Q27": [(["F1", "F2", "F3"], ["reasoning", "conclusion"]),
                    (["F4", "F5"], ["reasoning", "conclusion"])],
            "Q29": [(["F1", "F3", "F4", "F5"], ["reasoning", "conclusion"]),
                    (["F2", "F6"], ["reasoning", "conclusion"])],
            "Q30": [(["F1", "F2"], ["premise_correction", "reasoning", "conclusion"]),
                    (["F3", "F4"], ["clarification", "reasoning", "conclusion"])],
        }
        for qid, mapping in expected.items():
            data, _ = self.prepare(qid)
            specs = correctness.part_specs(data)
            self.assertEqual([(s.fact_ids, s.extra_checks) for s in specs], mapping)
            if qid in ("Q27", "Q29", "Q30"):
                parts = data["criteria"]["subquestions"]
                original = self.questions[qid]["criteria"]
                self.assertEqual([p["conclusion"] for p in parts], original["conclusion"])
                self.assertEqual({s for p in parts for s in p["reasoning_steps"]},
                                 set(original["reasoning_steps"]))

    def test_alternative_locations_preserve_distinct_originals(self):
        self.assertEqual(len(self.prepare("Q01")[0]["evidence"][0]["alternatives"]), 1)
        self.assertEqual(len(self.prepare("Q28")[0]["evidence"][0]["alternatives"]), 2)
        for qid, question in self.questions.items():
            data, _ = self.prepare(qid)
            for source, sent in zip(question["evidence"], data["evidence"], strict=True):
                self.assertEqual(sent["id"], source["id"])
                self.assertEqual(
                    {tuple(alt) for alt in sent["alternatives"]},
                    {tuple(span["text"] for span in alt["spans"]) for alt in source["alternatives"]},
                )

    def test_incomplete_rubrics_are_rejected(self):
        bad = copy.deepcopy(self.questions["Q30"])
        bad["criteria"]["subquestions"][0]["fact_ids"] = ["F1"]
        with self.assertRaises(ValueError):
            correctness.subquestions(bad)
        data, _ = self.prepare("Q30")
        with self.assertRaises(ValueError):
            correctness.build_prompt(data, self.template.replace("[reasoning]", "[unused]"))
