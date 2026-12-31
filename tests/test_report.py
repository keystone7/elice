import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluation import aggregate
from evaluation.report import _compare_baseline, build_report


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


class AggregateTest(unittest.TestCase):
    def setUp(self):
        self.names = ["one", "two", "three"]
        self.root = Path(self.enterContext(TemporaryDirectory()))
        (self.root / "one").mkdir()
        self.data = {}
        for i, name in enumerate(self.names):
            config = {"run_name": name, "settings": {"golden_set_sha256": "abc"}}
            questions = {key: dict(question(), id=key) for key in "abcd"}
            responses = {key: {"status": "completed", "time": i} for key in questions}
            records = {
                "a": grade(quality=60 + i * 20, recall=i * 50),
                "b": grade("critical_error" if i == 0 else "non_critical_error"),
                "c": grade("critical_error" if i != 0 else "correct"),
                "d": grade(),
            }
            self.data[name] = (config, questions, responses, records)
        self.data["two"][3]["a"] = grade("non_critical_error", recall=50)
        self.data["two"][3]["d"] = grade("critical_error")
        self.data["three"][2]["d"]["status"] = "timeout"
        self.data["three"][3]["d"] = grade("non_critical_error")
        self.enterContext(patch("evaluation.judge.load_run", side_effect=lambda name, *_: self.data[name]))

    def test_votes_rates_and_equal_question_weights(self):
        result = aggregate.run(self.names, results_dir=self.root)
        self.assertEqual(json.loads((self.root / "one/aggregate.json").read_text(encoding="utf-8")), result)
        self.assertEqual([q["verdict"] for q in result["questions"]], [
            "correct", "non_critical_error", "critical_error", "non_critical_error",
        ])
        diag = result["diagnostics"]
        self.assertEqual(diag["critical_error_rate"]["numerator"], 4)
        self.assertEqual(diag["critical_error_rate"]["denominator"], 12)
        self.assertEqual(diag["any_critical_ids"], ["b", "c", "d"])
        self.assertEqual(diag["any_critical_rate"]["percent"], 75)
        self.assertEqual(diag["unanimity_rate"]["percent"], 0)
        self.assertEqual(diag["timeout_count"], 1)
        metrics = result["summary"]["metrics"]
        self.assertEqual(metrics["evidence_quality"], {"mean": 80, "count": 1})
        self.assertEqual(metrics["recall_at_5"], {"mean": 87.5, "count": 4})
        self.assertEqual(result["ranking_key"], [1, -1, -83.75])

    def test_unanimous_and_dry_run(self):
        for _, _, responses, records in self.data.values():
            responses["d"]["status"] = "completed"
            records.update({key: grade() for key in records})
        result = aggregate.run(self.names, results_dir=self.root, dry_run=True)
        self.assertEqual(result["diagnostics"]["unanimity_rate"]["percent"], 100)
        self.assertEqual(result["diagnostics"]["any_critical_ids"], [])
        self.assertFalse((self.root / "one/aggregate.json").exists())

    def test_requires_three_distinct_complete_compatible_runs(self):
        for names in [self.names[:2], ["one", "one", "three"]]:
            with self.assertRaises(ValueError):
                aggregate.run(names, dry_run=True)
        with patch.dict(self.data["two"][0]["settings"], {"system_prompt": "changed"}):
            with self.assertRaisesRegex(ValueError, "설정"):
                aggregate.run(self.names, dry_run=True)
        with patch.dict(self.data["two"][2], self.data["one"][2]):
            with self.assertRaisesRegex(ValueError, "중복"):
                aggregate.run(self.names, dry_run=True)
        self.data["two"][3].pop("a")
        with self.assertRaisesRegex(ValueError, "미완료"):
            aggregate.run(self.names, dry_run=True)


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.config = {"run_name": "test", "settings": {"golden_set_sha256": "abc"}}
        self.questions = {"a": question(), "b": question("partial_answer", "reasoning")}
        self.responses = {qid: {"status": "completed"} for qid in self.questions}
        self.records = {"a": grade(), "b": grade()}

    def report(self):
        questions = {qid: {**q, "id": qid} for qid, q in self.questions.items()}
        return build_report(self.config, questions, self.responses, self.records)

    def test_readability_is_ignored_for_new_and_historical_results(self):
        original = self.report()
        self.records["a"].pop("readability")
        self.records["b"]["readability"] = {"status": "failed"}
        self.assertEqual(self.report(), original)
        self.assertEqual(original["summary"]["secondary_score"], 75)
        self.assertNotIn("readability", original["summary"]["metrics"])
        self.config["settings"]["context_mode"] = "oracle"
        diagnostic = self.report()
        self.assertEqual(diagnostic["status"], "completed")
        self.assertEqual(diagnostic["summary"]["metrics"], {})
        self.assertIsNone(diagnostic["summary"]["secondary_score"])

    def test_oracle_compares_only_compatible_completed_runs(self):
        questions = {qid: {**q, "id": qid} for qid, q in self.questions.items()}
        for response in self.responses.values():
            response["response"] = {"answerable": True}
        before = {**self.records, "a": grade("non_critical_error", ["over_refusal"])}
        baseline = (self.config, questions, self.responses, before)
        self.records["b"] = grade("critical_error", ["false_claim"])
        config = {"run_name": "oracle_context", "settings": {**self.config["settings"], "context_mode": "oracle"}}
        current = build_report(config, questions, self.responses, self.records)
        with patch("evaluation.judge.load_run", return_value=baseline):
            comparison = _compare_baseline(config, current, None, None)
            self.assertEqual(comparison["gained_correct"], ["a"])
            self.assertEqual(comparison["lost_correct"], ["b"])
            self.assertEqual(comparison["both_correct"], [])
            config["settings"]["generation_model"] = "other"
            self.assertEqual(_compare_baseline(config, current, None, None)["status"], "baseline_incompatible")

    def test_weighting_uses_separate_populations(self):
        self.questions["c"] = question("abstain")
        self.responses["c"] = {"status": "completed"}
        self.records["c"] = grade(claim=False)
        self.records["b"] = grade("critical_error", ["false_claim", "false_claim"], recall=0)
        result = self.report()
        summary = result["summary"]
        self.assertEqual(summary["metrics"], {
            "evidence_quality": {"count": 1, "mean": 50},
            "recall_at_5": {"count": 2, "mean": 50},
            "context_recall": {"count": 2, "mean": 50},
        })
        self.assertEqual(result["ranking_key"], [1, -2, -50])
        self.assertEqual(result["by_question_type"]["fact"]["correct"], 2)
        self.assertEqual(result["by_difficulty"]["easy"]["total"], 3)
        diagnostics = result["diagnostics"]
        self.assertEqual(diagnostics["by_cause"]["false_claim"]["ids"], ["b"])
        self.assertEqual(diagnostics["hallucination_rate"], {
            "numerator": 1, "denominator": 2, "percent": 50,
        })

    def test_input_usage_excludes_missing_usage_and_embedding_tokens(self):
        for row in self.responses.values():
            row.update(messages=[{}], chunks=[{}] * 5, api_calls=[
                {"stage": "query_embedding", "usage": {"input_tokens": 4}},
                {"stage": "llm_call", "usage": None},
            ])
        self.responses["a"]["api_calls"][1]["usage"] = {"input_tokens": 125}
        usage = self.report()["diagnostics"]["context_usage"]
        self.assertEqual(usage["context_chunks"], {"count": 2, "mean": 5})
        self.assertEqual(usage["generation_input_tokens"], {"count": 1, "mean": 125})

    def test_missing_context_score_for_expanded_input_is_not_replaced_by_vector_score(self):
        self.responses["a"]["chunks"] = [{}] * 6
        result = self.report()
        self.assertEqual(result["incomplete"], {"a": ["context_recall.missing"]})
        self.assertIsNone(result["ranking_key"])

    def test_all_incorrect_and_timeout(self):
        self.responses["a"]["status"] = "timeout"
        self.records["a"] = {"metrics": grade(recall=0)["metrics"]}
        self.records["b"] = grade("non_critical_error", ["over_refusal"], claim=False)
        result = self.report()
        self.assertEqual(result["summary"]["non_critical_error"], 2)
        self.assertEqual(result["summary"]["secondary_score"], 25)
        self.assertEqual(result["summary"]["metrics"]["evidence_quality"], {"count": 0, "mean": 0})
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
        self.assertNotIn("readability", result["summary"]["metrics"])
        self.assertIsNone(result["summary"]["secondary_score"])
        self.assertIsNone(result["ranking_key"])
        self.assertEqual(result["incomplete"], {
            "a": ["correctness.needs_review"],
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
        self.records["a"]["metrics"]["evidence_quality"]["score"] = float("nan")
        with self.assertRaisesRegex(ValueError, "evidence_quality"):
            self.report()
