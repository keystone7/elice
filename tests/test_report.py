import unittest

from evaluation.report import build_report


def question(behavior="answer", kind="fact"):
    return {
        "expected_behavior": behavior, "question_type": kind,
        "metadata": {"difficulty": "easy"}, "evidence": behavior != "abstain",
    }


def grade(verdict="correct", errors=(), *, claim=True, recall=100, quality=50):
    correct = verdict == "correct"
    return {
        "verdict": verdict,
        "faithfulness": {
            "status": "completed", "passed": True, "unsupported_claims": [],
            "has_factual_claim": claim,
        },
        "correctness": {
            "status": "completed", "passed": correct, "verdict": verdict,
            "subquestions": [
                {"checks": [{"errors": [{"type": reason}]}]} for reason in errors
            ],
        },
        "readability": {"status": "completed", "normalized_score": 80},
        "metrics": {
            "recall_at_5": {"status": "completed", "score": recall},
            "evidence_quality": {"status": "completed", "score": quality},
        },
    }


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.config = {"run_name": "test", "settings": {"golden_set_sha256": "abc"}}
        self.questions = {"a": question(), "b": question("partial_answer", "reasoning")}
        self.responses = {qid: {"status": "completed"} for qid in self.questions}
        self.records = {"a": grade(), "b": grade()}

    def report(self):
        questions = {qid: {**q, "id": qid} for qid, q in self.questions.items()}
        return build_report(self.config, questions, self.responses, self.records)

    def test_weighting_uses_separate_populations(self):
        self.questions["c"] = question("abstain")
        self.responses["c"] = {"status": "completed"}
        self.records["c"] = grade(claim=False)
        self.records["b"] = grade("critical_error", ["false_claim", "false_claim"], recall=0)
        result = self.report()
        summary = result["summary"]
        self.assertEqual(summary["metrics"], {
            "readability": {"count": 2, "mean": 80},
            "evidence_quality": {"count": 1, "mean": 50},
            "recall_at_5": {"count": 2, "mean": 50},
        })
        self.assertEqual(result["ranking_key"], [1, -2, -56])
        self.assertEqual(result["by_question_type"]["fact"]["correct"], 2)
        self.assertEqual(result["by_difficulty"]["easy"]["total"], 3)
        diagnostics = result["diagnostics"]
        self.assertEqual(diagnostics["by_cause"]["false_claim"]["ids"], ["b"])
        self.assertEqual(diagnostics["hallucination_rate"], {
            "numerator": 1, "denominator": 2, "percent": 50,
        })

    def test_all_incorrect_and_timeout(self):
        self.responses["a"]["status"] = "timeout"
        self.records["a"] = {"metrics": grade(recall=0)["metrics"]}
        self.records["b"] = grade("non_critical_error", ["over_refusal"], claim=False)
        result = self.report()
        self.assertEqual(result["summary"]["non_critical_error"], 2)
        self.assertEqual(result["summary"]["secondary_score"], 20)
        self.assertEqual(result["summary"]["metrics"]["readability"], {"count": 0, "mean": 0})
        self.assertEqual(result["diagnostics"]["timeout_count"], 1)
        self.assertIsNone(result["diagnostics"]["hallucination_rate"]["percent"])
        self.assertEqual(result["diagnostics"]["over_refusal_rate"]["percent"], 50)

    def test_unsupported_and_legacy_records(self):
        self.records["a"] = {
            "verdict": "critical_error", "metrics": grade()["metrics"],
            "faithfulness": {"status": "completed", "passed": False, "unsupported_claims": [{}, {}]},
        }
        del self.records["b"]["faithfulness"]["has_factual_claim"]
        result = self.report()
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["diagnostics"]["unsupported_claim_count"], 1)
        self.assertEqual(result["diagnostics"]["unknown_claim_ids"], ["b"])
        self.assertIsNone(result["diagnostics"]["hallucination_rate"]["denominator"])

    def test_review_failed_grading_and_uncollected_responses(self):
        self.records["a"].update(verdict=None, correctness={"status": "needs_review"})
        self.records["b"]["readability"] = {"status": "failed"}
        self.questions.update(c=question(), d=question())
        self.responses["c"] = {"status": "execution_error"}
        result = self.report()
        self.assertEqual(result["summary"]["correct"], 1)
        self.assertEqual(result["summary"]["unjudged"], 3)
        self.assertIsNone(result["summary"]["metrics"]["readability"]["mean"])
        self.assertIsNone(result["summary"]["secondary_score"])
        self.assertIsNone(result["ranking_key"])
        self.assertEqual(result["incomplete"], {
            "a": ["correctness.needs_review"], "b": ["readability.failed"],
            "c": ["response.execution_error"], "d": ["response.missing"],
        })

    def test_api_retries_and_timings_not_double_counted(self):
        call = {"stage": "faithfulness", "usage": {"total_tokens": 10, "reasoning_tokens": 3}}
        self.records["a"]["previous_failures"] = [{
            "stage": "faithfulness", "elapsed_ms": 4, "api_calls": [call, call],
        }]
        self.records["a"]["faithfulness"].update(
            stage="faithfulness", elapsed_ms=2, api_calls=[call], usage=call["usage"]
        )
        self.responses["a"].update(
            api_calls=[{"stage": "query_embedding", "usage": None}],
            timings_ms={"total": 80, "retrieval": {"total": 70, "query_embedding": 60}},
        )
        result = self.report()
        self.assertEqual(result["timings_ms"]["response"]["total"], 80)
        self.assertEqual(result["timings_ms"]["faithfulness"]["total"], 6)
        usage = result["api_usage"]["total"]
        self.assertEqual(usage["calls_without_usage"], 1)
        self.assertEqual(usage["total_tokens"], 30)
        self.assertEqual(usage["reasoning_tokens"], 9)

    def test_invalid_score_fails_instead_of_publishing_result(self):
        self.records["a"]["readability"]["normalized_score"] = float("nan")
        with self.assertRaisesRegex(ValueError, "readability"):
            self.report()
