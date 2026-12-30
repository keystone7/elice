import json
import unittest

from evaluation.judges import readability
from evaluation.runner import GOLDEN_SET
from evaluation.schemas import ReadabilityResult


def scoring_example(first=(2,), concise=2, deductions=0, structure=2):
    def rated(score):
        return {"score": score, "reason": None if score == 2 else "감점 사유"}

    return ReadabilityResult.model_validate({
        "conclusion_first": [
            {"subquestion_id": i, **rated(score)} for i, score in enumerate(first, 1)
        ],
        "conciseness": rated(concise),
        "clarity": {
            "difficult_vocabulary": deductions >= 1,
            "complex_sentences": deductions >= 2,
            "excessive_omission": deductions >= 3,
            "reason": "명료성 감점 사유" if deductions else None,
        },
        "structure": rated(structure),
    })


class ReadabilityTest(unittest.TestCase):
    def test_question_projection_and_part_counts(self):
        questions = json.loads(GOLDEN_SET.read_text(encoding="utf-8"))
        count = 0
        for q in questions:
            with self.subTest(qid=q["id"]):
                row = {
                    "id": q["id"], "status": "completed", "question": q["question"],
                    "response": {"answer": "최종 답변", "citations": [{"id": 1}]},
                    "messages": [{"content": "검색 원문"}], "model_output": {"answer": "출력"},
                }
                data = readability.build_input(row, q)
                expected = {"question", "question_type", "answer", "special_cases",
                            "expected_behavior", "subquestions"}
                if q["id"] in {"Q11", "Q24", "Q30"}:
                    expected.add("required_information")
                    self.assertEqual(data["required_information"], q["criteria"]["required_information"])
                self.assertEqual(set(data), expected)
                self.assertEqual(data["answer"], "최종 답변")
                parts = data["subquestions"]
                count += len(parts)
                for i, part in enumerate(parts, 1):
                    self.assertEqual(part["id"], i)
                    self.assertIn("expected_behavior", part)
                    self.assertLessEqual(set(part), {"id", "question", "expected_behavior"})
                    if len(parts) > 1:
                        self.assertTrue(part["question"])
                self.assertEqual(len(readability.part_specs(data)), len(parts))
        self.assertEqual(count, 36)

    def test_minimum_and_summary_weight_preserve_raw_score(self):
        raw = scoring_example(first=(2, 1, 2), concise=1, deductions=1)
        ordinary = readability.calculate_scores(raw, "reasoning")
        summary = readability.calculate_scores(raw, "summary")
        self.assertEqual(ordinary["scores"], {
            "conclusion_first": 1, "conciseness": 1, "clarity": 1, "structure": 2,
        })
        self.assertEqual(ordinary["normalized_score"], 62.5)
        self.assertEqual(summary["scores"]["conciseness"], 3)
        self.assertEqual((summary["total_score"], summary["max_score"]), (7, 12))
        self.assertAlmostEqual(summary["normalized_score"], 100 * 7 / 12)
        self.assertEqual(raw.conciseness.score, 1)

    def test_score_bounds_and_clarity_floor(self):
        for kind, maximum in [("summary", 12), ("fact", 8)]:
            best = readability.calculate_scores(scoring_example(), kind)
            self.assertEqual(best["total_score"], maximum)
            self.assertEqual(best["normalized_score"], 100)
            for count in (2, 3):
                raw = scoring_example(first=(2, 0), concise=0, deductions=count, structure=0)
                lowest = readability.calculate_scores(raw, kind)
                self.assertEqual(lowest["scores"]["clarity"], 0)
                self.assertEqual(lowest["normalized_score"], 0)
