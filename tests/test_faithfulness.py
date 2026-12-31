import hashlib
import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx2

from app.generator import FIXED_REFUSAL, build_citations, build_prompt
from evaluation import judge, metrics, report, runner
from evaluation.client import JudgeRequestError
from evaluation.judges import faithfulness


def response(question):
    text = question["question"]
    return {
        "id": question["id"], "status": "completed", "question": text,
        "chunks": [{"rank": 1, "text": "검색 후보만", "score": 0.92}],
        "messages": [
            {"role": "system", "content": "생성 지침"},
            {"role": "user", "content": build_prompt(text, [
                {"text": " 규칙\n원문 "}, {"text": "예외 원문"},
            ])},
        ],
        "model_output": {"answer": "후처리 이전 답변"},
        "response": {"answer": "신청 기한은 30일입니다.", "citations": [{"id": 1}]},
        "reference_answer": "비공개 모범 답안",
    }


class FaithfulnessInputTest(unittest.TestCase):
    def test_only_actual_documents_and_final_answer(self):
        row = response({"id": "test", "question": "기한은?"})
        sent = json.loads(row["messages"][1]["content"])
        sent["documents"][0]["score"] = 0.95
        sent["documents"][1]["id"] = 7
        row["messages"][1]["content"] = json.dumps(sent)
        row["response"] = {"answer": "제공된 문서에서 확인하기 어렵습니다.", "citations": []}
        self.assertEqual(faithfulness.build_input(row), {
            "question": row["question"],
            "answer": row["response"]["answer"],
            "chunks": [{"id": 1, "text": " 규칙\n원문 "}, {"id": 7, "text": "예외 원문"}],
        })

    def test_missing_or_inconsistent_inputs_are_not_reconstructed(self):
        row = response({"id": "test", "question": "기한은?"})
        for change in [
            {"status": "running"}, {"messages": None}, {"messages": row["messages"] * 2},
            {"question": "다른 질문"}, {"response": {"answer": " "}},
            {"messages": [{"role": "user", "content": "invalid"}]},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                faithfulness.build_input(row | change)
        for docs in [
            [{"id": 1, "text": "A"}, {"id": 1, "text": "B"}],
            [{"id": 1, "text": "  "}], [{"id": True, "text": "A"}], None,
        ]:
            row["messages"][1]["content"] = json.dumps({"question": "기한은?", "documents": docs})
            with self.subTest(docs=docs), self.assertRaises(ValueError):
                faithfulness.build_input(row)


class _JudgeRunCase(unittest.TestCase):
    def setUp(self):
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.directory = Path(self.enterContext(TemporaryDirectory())) / "sample"
        self.directory.mkdir()
        self.output = self.directory / "evaluations.jsonl"
        self.config = self.directory / "run_config.json"
        self.config.write_text(json.dumps({
            "run_name": "sample",
            "settings": {"golden_set_sha256": runner._digest(runner.GOLDEN_SET)},
        }), encoding="utf-8")
        self.rows = [response(q) for q in json.loads(runner.GOLDEN_SET.read_text(encoding="utf-8"))]
        self.save_responses()

        self.enterContext(patch.dict(os.environ, {
            "JUDGE_CROSS_CHECK": "off",
            "JUDGE_BASE_URL": "https://judge.invalid/v1", "JUDGE_MODEL": "mock-terra",
            "JUDGE_API_KEY": "judge-secret",
        }))
        self.enterContext(patch("evaluation.client.load_dotenv"))
        self.enterContext(patch("evaluation.client.sleep"))
        self.replies = []
        self.requests = []

        def offline_send(transport, request, **kwargs):
            self.assertEqual(str(request.url), "https://judge.invalid/v1/chat/completions")
            body = json.loads(request.content)
            self.requests.append(body)
            reply = self.replies.pop(0) if self.replies else {
                "has_factual_claim": True, "unsupported_claims": [],
            }
            if isinstance(reply, dict) and "unsupported_claims" in reply:
                reply.setdefault("has_factual_claim", True)
            if callable(reply):
                reply = reply(json.loads(body["messages"][1]["content"]))
            if isinstance(reply, int):
                return httpx2.Response(reply, json={"error": {"message": "judge-secret"}})
            return httpx2.Response(200, json={
                "id": "mock", "created": 1, "model": "mock-terra", "object": "chat.completion",
                "choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(reply)},
                }],
            })

        self.enterContext(patch.object(httpx2.HTTPTransport, "handle_request", offline_send))

    def save_responses(self):
        (self.directory / "responses.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self.rows),
            encoding="utf-8",
        )

    def execute(self, **kwargs):
        return judge.run_faithfulness("sample", results_dir=self.directory.parent, **kwargs)


class FaithfulnessRunTest(_JudgeRunCase):
    def test_cannot_enable_voting_only_after_faithfulness(self):
        self.execute(limit=1)
        os.environ.update(
            JUDGE_CROSS_CHECK="majority", API_KEY="judge-secret",
            SONNET_MODEL="sonnet", SONNET_BASE_URL="https://judge.invalid/v1",
            HELIUM_MODEL="helium", HELIUM_BASE_URL="https://judge.invalid/v1",
        )
        with self.assertRaisesRegex(ValueError, "교차 검증 설정"):
            judge.run_correctness("sample", results_dir=self.directory.parent)
        self.assertEqual(len(self.requests), 1)

    def test_resume_helium_only_after_failed_tie_break(self):
        os.environ.update(
            JUDGE_CROSS_CHECK="majority", API_KEY="judge-secret",
            SONNET_MODEL="sonnet", SONNET_BASE_URL="https://judge.invalid/v1",
            HELIUM_MODEL="helium", HELIUM_BASE_URL="https://judge.invalid/v1",
        )
        self.replies = [
            {"unsupported_claims": [{"claim": "30일", "reason": "기한 없음"}]},
            {"unsupported_claims": []}, 401,
        ]
        with self.assertRaises(JudgeRequestError):
            self.execute(limit=1)
        failed = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertIsNone(failed["verdict"])
        self.assertEqual(failed["faithfulness"]["status"], "failed")
        with patch.dict(os.environ, {"HELIUM_MODEL": "other"}), self.assertRaises(ValueError):
            self.execute(resume=True, limit=1)
        records = self.execute(resume=True, limit=1)
        self.assertEqual([r["model"] for r in self.requests],
                         ["mock-terra", "sonnet", "helium", "helium"])
        row = records["Q01"]
        self.assertIsNone(row["verdict"])
        self.assertTrue(judge._passed_faithfulness(row))
        self.assertEqual(row["faithfulness"]["cross_check"]["selected"], "sonnet")
        scores = report.run("sample", results_dir=self.directory.parent, dry_run=True)
        self.assertEqual(scores["api_usage"]["total"]["calls"], 4)
        self.assertEqual(scores["cross_checks"][0]["decision"], "pass")
        self.assertEqual(scores["cross_checks"][0]["votes"]["terra"], "critical_error")
        self.assertEqual(scores["settings"]["cross_check"]["helium"]["reasoning_effort"], "low")
        self.assertEqual(scores["settings"]["cross_check"]["rule"], "critical_median_v2")
        self.assertEqual(scores["settings"]["cross_check"]["sonnet"]["reasoning_effort"], "medium")
        self.assertNotIn("judge-secret", self.output.read_text(encoding="utf-8"))


    def test_fixed_refusals_are_graded_locally_by_expected_behavior(self):
        for row in self.rows:
            row["response"] = {"answerable": False, "answer": FIXED_REFUSAL, "citations": []}
        self.save_responses()
        self.execute()
        records = judge.run_correctness("sample", results_dir=self.directory.parent)
        self.assertFalse(self.requests)
        self.assertEqual({k for k, v in records.items() if v["verdict"] == "correct"}, {"Q04", "Q17"})
        for row in records.values():
            self.assertFalse(row["faithfulness"]["has_factual_claim"])
            self.assertEqual(row["correctness"]["attempts"], 0)
            self.assertEqual(row["correctness"]["error_counts"]["critical"], 0)
        self.assertEqual([s["verdict"] for s in records["Q15"]["correctness"]["subquestions"]],
                         ["non_critical_error", "non_critical_error", "correct"])
        scores = report.run("sample", results_dir=self.directory.parent, dry_run=True)
        self.assertEqual(scores["summary"]["non_critical_error"], 28)
        self.assertEqual(scores["diagnostics"]["over_refusal_rate"]["numerator"], 27)
        self.assertIn("Q11", scores["diagnostics"]["by_cause"]["missing_information_request"]["ids"])
        self.assertEqual(scores["api_usage"]["total"]["calls"], 0)

    def test_refusal_with_added_claim_or_unexpected_flags_needs_model(self):
        for row, extra in zip(self.rows[:3], [
            {"answer": FIXED_REFUSAL + " 규정이 존재하지 않습니다."},
            {"citations": [{"id": 1}]}, {"answerable": True},
        ], strict=True):
            row["response"] = {"answerable": False, "answer": FIXED_REFUSAL, "citations": [], **extra}
        self.save_responses()
        self.execute(limit=3)
        self.assertEqual(len(self.requests), 3)
        settings = json.loads(self.config.read_text(encoding="utf-8"))["judges"]["faithfulness"]
        self.assertEqual(settings["reasoning_effort"], "medium")
        self.assertEqual(settings["refusal_rule"], "fixed_refusal_v1")

    def test_dry_run_and_preflight(self):
        config = self.config.read_bytes()
        self.execute(dry_run=True, limit=1)
        self.assertIn("예외 원문", self.stdout.getvalue())
        self.assertNotIn("모범 답안", self.stdout.getvalue())
        self.assertEqual(self.config.read_bytes(), config)
        self.rows[-1]["messages"] = None
        self.save_responses()
        with self.assertRaisesRegex(ValueError, "Q30"):
            self.execute()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.requests)

    def test_full_run_resume_and_payload(self):
        self.execute(limit=1)
        with self.assertRaises(FileExistsError):
            self.execute()
        records = self.execute(resume=True)
        self.execute(resume=True)
        self.assertEqual(len(self.requests), 30)
        self.assertEqual(len(self.output.read_text(encoding="utf-8").splitlines()), 30)
        prompt = faithfulness.PROMPT_PATH.read_text(encoding="utf-8")
        for row, request in zip(self.rows, self.requests, strict=True):
            messages = request["messages"]
            self.assertEqual(messages[0]["content"], prompt)
            self.assertEqual(json.loads(messages[1]["content"]), {
                "question": row["question"], "answer": row["response"]["answer"],
                "chunks": [{"id": 1, "text": " 규칙\n원문 "}, {"id": 2, "text": "예외 원문"}],
            })
            result = records[row["id"]]
            self.assertTrue(result["faithfulness"]["passed"])
            self.assertIsNone(result["verdict"])
            self.assertEqual(result["faithfulness"]["prompt_version"],
                             hashlib.sha256(prompt.encode()).hexdigest())
        for path in (self.config, self.output):
            self.assertNotIn("judge-secret", path.read_text(encoding="utf-8"))

    def test_timeout_and_unsupported_claim_skip_following_steps(self):
        self.rows[0].update(status="timeout", response=None, messages=None)
        self.save_responses()
        self.replies = [{"unsupported_claims": [{"claim": "30일", "reason": "기한 없음"}]}]
        records = self.execute(ids=["Q30", "Q01"])
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(records["Q01"]["verdict"], "non_critical_error")
        self.assertEqual(records["Q01"]["faithfulness"]["status"], "skipped")
        result = records["Q30"]
        self.assertEqual(result["verdict"], "critical_error")
        self.assertEqual(result["faithfulness"]["reason"], "unsupported_claim")
        self.assertFalse(result["faithfulness"]["passed"])
        self.assertEqual(result["readability"]["status"], "skipped")
        self.assertEqual([s["status"] for s in result["correctness"]["subquestions"]],
                         ["skipped", "skipped"])

    def test_resume_checks_settings_and_original_response(self):
        self.execute(limit=1)
        with patch.dict(os.environ, {"JUDGE_MODEL": "changed"}), self.assertRaises(ValueError):
            self.execute(resume=True)
        self.rows[0]["response"]["answer"] = "변경"
        self.save_responses()
        with self.assertRaises(ValueError):
            self.execute(resume=True)
        self.assertEqual(len(self.requests), 1)

    def test_failure_is_not_scored_and_can_be_resumed(self):
        self.replies = [503, 503, 503]
        failed = self.execute(limit=2)
        self.assertIsNone(failed["Q01"]["verdict"])
        self.assertIsNone(failed["Q01"]["faithfulness"]["passed"])
        self.assertTrue(failed["Q02"]["faithfulness"]["passed"])
        result = self.execute(resume=True, ids=["Q01", "Q02"])
        self.assertEqual(len(self.requests), 5)
        self.assertEqual(result["Q01"]["previous_failures"][0]["attempts"], 3)

    def test_authentication_failure_is_saved_before_stopping(self):
        self.replies = [401]
        with self.assertRaises(JudgeRequestError):
            self.execute()
        self.assertEqual(len(self.requests), 1)
        row = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(row["faithfulness"]["error"]["status_code"], 401)
        self.assertIsNone(row["verdict"])


def _all_checks_pass(data):
    parts = []
    for spec in data["criteria"]["subquestions"]:
        checks = [{"criterion": key, "errors": []} for key in spec["checks"]]
        checks[0]["fact_results"] = {key: True for key in spec["fact_ids"]}
        parts.append({"id": spec["id"], "checks": checks})
    return {"subquestions": parts, "review_reason": None}


class CorrectnessRunTest(_JudgeRunCase):
    def grade(self, **kwargs):
        return judge.run_correctness("sample", results_dir=self.directory.parent, **kwargs)

    def test_full_pipeline_independent_calls_and_resume(self):
        before = self.execute()
        original = self.output.read_bytes()
        self.grade(dry_run=True, ids=["Q30"])
        self.assertEqual(self.output.read_bytes(), original)
        self.assertEqual(len(self.requests), 30)
        self.replies = [_all_checks_pass] * 30
        self.grade(limit=1)
        with self.assertRaises(FileExistsError):
            self.grade()
        after = self.grade(resume=True)
        self.grade(resume=True)
        self.execute(resume=True)
        self.assertEqual(len(self.requests), 60)
        self.assertEqual(len(self.output.read_text(encoding="utf-8").splitlines()), 30)
        for key, result in after.items():
            self.assertEqual(result["faithfulness"], before[key]["faithfulness"])
            self.assertEqual(result["verdict"], "correct")
            self.assertEqual(result["correctness"]["status"], "completed")
            self.assertNotIn("readability", result)
            self.assertNotIn("judge-secret", json.dumps(result))
        config = json.loads(self.config.read_text(encoding="utf-8"))
        self.assertEqual(set(config["judges"]), {"faithfulness", "correctness"})
        self.assertIn("Q29", config["judges"]["correctness"]["subquestions"])

    def test_only_passed_responses_are_eligible(self):
        with self.assertRaises(FileNotFoundError):
            self.grade()
        self.rows[0].update(status="timeout", response=None, messages=None)
        self.save_responses()
        self.replies = [{"unsupported_claims": [{"claim": "30일", "reason": "기한 없음"}]},
                        503, 503, 503, {"unsupported_claims": []}]
        before = self.execute(limit=4)
        self.replies = [_all_checks_pass]
        after = self.grade(limit=1)
        self.assertEqual(len(self.requests), 6)
        for key in ["Q01", "Q02", "Q03"]:
            self.assertEqual(after[key], before[key])
        self.assertEqual(after["Q04"]["verdict"], "correct")
        self.assertNotIn("Q05", after)

    def test_partial_answer_verdict_and_counts(self):
        def errors(data):
            reply = _all_checks_pass(data)
            first, second = reply["subquestions"]
            first["checks"][1]["errors"].append({
                "type": "false_claim", "severity": "critical", "reason": "추가 조건 왜곡",
            })
            second["checks"][2]["errors"].append({
                "type": "missing_information_request", "severity": "non_critical",
                "reason": "실시 사유와 근거 조항을 모두 묻지 않음",
            })
            return reply

        self.execute(ids=["Q30"])
        self.replies = [errors]
        row = self.grade()["Q30"]
        result = row["correctness"]
        self.assertEqual(row["verdict"], "critical_error")
        self.assertEqual(result["error_counts"], {"critical": 1, "non_critical": 1})
        first, second = result["subquestions"]
        self.assertEqual(first["verdict"], "critical_error")
        self.assertEqual(second["verdict"], "non_critical_error")
        self.assertFalse(second["checks"][2]["passed"])
        self.assertEqual(row["readability"]["status"], "skipped")

    def test_incomplete_grading_retries_and_missing_fact_is_noncritical(self):
        def missing_fact(data):
            reply = _all_checks_pass(data)
            check = reply["subquestions"][0]["checks"][0]
            check["fact_results"]["F1"] = False
            check["errors"] = [{
                "type": "missing_fact", "severity": "non_critical", "reason": "F1 누락",
            }]
            return reply

        self.execute(ids=["Q03"])
        self.replies = [{"subquestions": [], "review_reason": None}, missing_fact]
        saved = self.grade(ids=["Q03"])["Q03"]
        self.assertEqual(saved["verdict"], "non_critical_error")
        self.assertEqual(saved["correctness"]["attempts"], 2)
        self.assertEqual(saved["correctness"]["error_counts"], {"critical": 0, "non_critical": 1})
        self.assertEqual(self.requests[1], self.requests[2])

    def test_inconsistent_pass_flag_stops_before_grading(self):
        row = self.execute(limit=1)["Q01"]
        row["faithfulness"]["passed"] = False
        self.output.write_text(json.dumps(row), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.grade()
        self.assertEqual(len(self.requests), 1)

    def test_review_and_failed_evaluation_are_not_wrong_answers(self):
        self.execute(limit=2)
        self.replies = [{"subquestions": [], "review_reason": "상충하는 원문"}, 503, 503, 503]
        results = self.grade()
        for row in results.values():
            self.assertIsNone(row["verdict"])
            self.assertNotIn("readability", row)
        self.assertEqual(results["Q01"]["correctness"]["status"], "needs_review")
        self.assertEqual(results["Q02"]["correctness"]["status"], "failed")
        with patch.dict(os.environ, {"JUDGE_MODEL": "changed"}), self.assertRaises(ValueError):
            self.grade(resume=True)
        self.replies = [_all_checks_pass]
        retried = self.grade(resume=True)
        self.assertEqual(retried["Q01"], results["Q01"])
        self.assertEqual(retried["Q02"]["verdict"], "correct")
        self.assertEqual(retried["Q02"]["previous_failures"][0]["stage"], "correctness")
        self.assertEqual(len(self.requests), 7)

    def test_auth_failure_does_not_destroy_faithfulness_record(self):
        before = self.execute(limit=1)["Q01"]
        self.replies = [401]
        with self.assertRaises(JudgeRequestError):
            self.grade()
        saved = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(saved["faithfulness"], before["faithfulness"])
        self.assertEqual(saved["correctness"]["status"], "failed")
        self.assertIsNone(saved["verdict"])


def _readability_reply(data):
    return {
        "conclusion_first": [
            {"subquestion_id": part["id"], "score": 2, "reason": None}
            for part in data["subquestions"]
        ],
        "conciseness": {"score": 1, "reason": "불필요한 부가 설명"},
        "clarity": {
            "difficult_vocabulary": False, "complex_sentences": False,
            "excessive_omission": False, "reason": None,
        },
        "structure": {"score": 2, "reason": None},
    }


class MetricsRunTest(_JudgeRunCase):
    def setUp(self):
        super().setUp()
        pages = metrics.load_pages()
        self.enterContext(patch("evaluation.metrics.load_pages", return_value=pages))
        source = "national_rd_innovation_act.pdf"
        text = pages[source, 6]
        chunk = {
            "source": source, "page": 6, "rank": 1, "text": text,
            "start": 0, "end": len(text), "chunk_id": "sample",
        }
        for row in self.rows:
            row["chunks"] = [chunk]
            row["messages"][1]["content"] = build_prompt(row["question"], [chunk])
            row["response"]["citations"] = build_citations([1], [chunk])
        self.save_responses()

    def measure(self, **kwargs):
        return judge.run_metrics("sample", results_dir=self.directory.parent, **kwargs)

    def test_report_after_all_stages_and_changed_input(self):
        options = {"results_dir": self.directory.parent}
        path = self.directory / "report.json"
        partial = report.run("sample", dry_run=True, **options)
        self.assertFalse(path.exists())
        self.assertEqual(partial["summary"]["unjudged"], 30)
        self.execute()
        self.replies = [_all_checks_pass] * 30
        judge.run_correctness("sample", **options)
        self.replies = [_readability_reply] * 30
        judge.run_readability("sample", **options)
        self.measure()
        records = self.output.read_bytes()
        result = report.run("sample", **options)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["summary"]["correct"], 30)
        self.assertEqual(result["summary"]["metrics"]["recall_at_5"]["count"], 28)
        self.assertEqual(result["api_usage"]["total"]["calls"], 90)
        self.assertEqual(result["timings_ms"]["metrics"]["count"], 30)
        self.assertEqual(len(self.requests), 90)
        self.assertEqual(path.read_text(encoding="utf-8").count("judge-secret"), 0)
        self.assertEqual(self.output.read_bytes(), records)
        self.rows[0]["response"]["answer"] = "수정됨"
        self.save_responses()
        with self.assertRaisesRegex(ValueError, "Q01"):
            report.run("sample", **options)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), result)

    def test_measure_before_and_after_verdict(self):
        config = self.config.read_bytes()
        self.measure(dry_run=True, limit=1)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.config.read_bytes(), config)
        before = self.measure(limit=1)["Q01"]["metrics"]
        self.assertEqual(before["recall_at_5"]["score"], 100)
        self.assertEqual(before["evidence_quality"]["status"], "pending")
        self.assertFalse(self.requests)
        self.execute(limit=1)
        self.replies = [_all_checks_pass]
        graded = judge.run_correctness("sample", results_dir=self.directory.parent)["Q01"]
        self.assertEqual(graded["metrics"], before)
        after = self.measure(resume=True, limit=1)["Q01"]
        self.assertEqual(after["correctness"], graded["correctness"])
        self.assertEqual(after["metrics"]["evidence_quality"]["recall"], 1)
        self.assertEqual(after["metrics"]["status"], "completed")
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(json.loads(self.output.read_text(encoding="utf-8")), after)
        with patch("evaluation.metrics.PRECISION_FACTOR", 3), self.assertRaises(ValueError):
            self.measure(resume=True)

    def test_skip_incomplete_responses_and_keep_timeout(self):
        self.rows[0].update(status="timeout", messages=None, response=None)
        self.rows[1].update(status="execution_error", response=None)
        self.save_responses()
        self.execute(limit=1)
        records = self.measure(ids=["Q01", "Q02", "Q17"])
        self.assertEqual(set(records), {"Q01", "Q17"})
        self.assertEqual(records["Q01"]["verdict"], "non_critical_error")
        self.assertEqual(records["Q01"]["metrics"]["recall_at_5"]["score"], 100)
        self.assertEqual(records["Q17"]["metrics"]["status"], "skipped")
        self.assertFalse(self.requests)


class ReadabilityRunTest(_JudgeRunCase):
    def grade(self, **kwargs):
        return judge.run_correctness("sample", results_dir=self.directory.parent, **kwargs)

    def score(self, **kwargs):
        return judge.run_readability("sample", results_dir=self.directory.parent, **kwargs)

    def test_all_questions_with_mock_grades_and_resume(self):
        self.execute()
        self.replies = [_all_checks_pass] * 30
        before = self.grade()
        files = [self.output, self.config]
        originals = [p.read_bytes() for p in files]
        self.score(dry_run=True, ids=["Q30"])
        self.assertEqual(len(self.requests), 60)
        self.assertEqual([p.read_bytes() for p in files], originals)
        self.replies = [_readability_reply] * 30
        self.score(limit=1)
        with self.assertRaises(FileExistsError):
            self.score()
        with patch("evaluation.judges.readability.SUMMARY_WEIGHT", 2), self.assertRaises(ValueError):
            self.score(resume=True)
        self.score(resume=True)
        done = self.score(resume=True)
        self.assertEqual(len(self.requests), 90)
        self.assertEqual(len(done), 30)
        for qid, row in done.items():
            score = row["readability"]
            self.assertEqual(row["correctness"], before[qid]["correctness"])
            self.assertEqual(row["verdict"], "correct")
            self.assertEqual(score["raw_result"]["conciseness"]["score"], 1)
            self.assertEqual(score["status"], "completed")
            is_summary = qid in {"Q12", "Q13", "Q14", "Q15"}
            self.assertEqual(score["normalized_score"], 75 if is_summary else 87.5)
            self.assertEqual(score["scores"]["conciseness"], 3 if is_summary else 1)
            sent = json.loads(score["messages"][1]["content"])
            self.assertNotIn("chunks", sent)
            self.assertNotIn("reference_answer", sent)
            self.assertNotIn("correctness", sent)
        self.assertEqual(len(done["Q15"]["readability"]["raw_result"]["conclusion_first"]), 3)

    def test_only_confirmed_correct_answers_are_graded(self):
        def incorrect(data):
            result = _all_checks_pass(data)
            result["subquestions"][0]["checks"][1]["errors"].append({
                "type": "false_claim", "severity": "critical", "reason": "잘못된 수치",
            })
            return result

        self.rows[0].update(status="timeout", response=None, messages=None)
        self.save_responses()
        self.replies = [{"unsupported_claims": [{"claim": "30일", "reason": "근거 없음"}]}]
        self.execute(limit=7)
        self.replies = [incorrect, {"subquestions": [], "review_reason": "원문 충돌"},
                        503, 503, 503, _all_checks_pass]
        results = self.grade(limit=4)
        calls = len(self.requests)
        self.replies = [_readability_reply]
        after = self.score(limit=1)
        self.assertEqual(len(self.requests), calls + 1)
        self.assertEqual(after["Q06"]["readability"]["status"], "completed")
        for qid in ("Q01", "Q02", "Q03", "Q04", "Q05", "Q07"):
            self.assertEqual(results[qid], after[qid])

    def test_failed_score_preserves_verdict_and_retries_only_readability(self):
        self.execute(ids=["Q30"])
        self.replies = [_all_checks_pass]
        before = self.grade()["Q30"]
        self.replies = [503, 503, 503]
        failed = self.score()["Q30"]
        self.assertEqual(failed["verdict"], "correct")
        self.assertEqual(failed["readability"]["status"], "failed")
        self.assertIsNone(failed["readability"]["normalized_score"])
        self.replies = [_readability_reply]
        done = self.score(resume=True)["Q30"]
        self.assertEqual(done["previous_failures"][0]["stage"], "readability")
        self.assertEqual(done["correctness"], before["correctness"])
        self.assertEqual(done["readability"]["attempts"], 1)
        self.assertEqual(len(self.requests), 6)

    def test_inconsistent_verdict_does_not_trigger_call(self):
        self.execute(limit=1)
        self.replies = [_all_checks_pass]
        row = self.grade()["Q01"]
        row["verdict"] = "non_critical_error"
        self.output.write_text(json.dumps(row), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.score()
        self.assertEqual(len(self.requests), 2)
