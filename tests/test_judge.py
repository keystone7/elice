import json
import os
import unittest
from unittest.mock import patch

import httpx2
from pydantic import ValidationError

from evaluation.client import JudgeCall, JudgeRequestError, call_judge
from tests.mock_chat import chat_response
from evaluation.schemas import (
    CorrectnessResult,
    FaithfulnessResult,
    PartSpec,
    ReadabilityResult,
    parse_result,
)


def part_result(number, facts, errors=None):
    return {
        "id": number,
        "checks": [
            {"criterion": "completeness", "fact_results": facts, "errors": errors or []},
            {"criterion": "factual_accuracy", "errors": []},
        ],
    }


def readability():
    return {
        "conclusion_first": [{"subquestion_id": 1, "score": 2, "reason": None}],
        "conciseness": {"score": 1, "reason": "불필요한 설명"},
        "clarity": {
            "difficult_vocabulary": True, "complex_sentences": True,
            "excessive_omission": True, "reason": "주체를 생략하고 문장이 복잡하다.",
        },
        "structure": {"score": 2, "reason": None},
    }


class JudgeSchemaTest(unittest.TestCase):
    def test_false_claim_flag_only_accepts_an_empty_list(self):
        data = {"has_factual_claim": False, "unsupported_claims": []}
        self.assertTrue(FaithfulnessResult.model_validate(data).passed)
        data["unsupported_claims"].append({"claim": "30일", "reason": "근거 없음"})
        with self.assertRaises(ValueError):
            FaithfulnessResult.model_validate(data)

    def test_claims_must_be_verbatim_and_nonempty(self):
        for quote in ("신청 기한은 30일", "   "):
            with self.assertRaises(ValueError):
                parse_result("faithfulness", json.dumps({
                    "has_factual_claim": True,
                    "unsupported_claims": [{"claim": quote, "reason": "기한 없음"}],
                }), answer="신청 기한은 20일입니다.", parts=[])
        result = parse_result("faithfulness", json.dumps({
            "has_factual_claim": True,
            "unsupported_claims": [{"claim": "20일", "reason": "기한 없음"}],
        }), answer="신청 기한은 20일입니다.", parts=[])
        self.assertFalse(result.passed)

    def test_subquestion_ids_facts_and_criteria(self):
        parts = [
            PartSpec(fact_ids=["F1"]),
            PartSpec(fact_ids=[], extra_checks=["refusal"]),
        ]
        first = part_result(1, {"F1": True})
        second = part_result(2, {})
        second["checks"].append({"criterion": "refusal", "errors": []})
        for invalid in (
            [first], [first, first], [first, part_result(2, {})],
            [part_result(1, {"F2": True}), second],
            [part_result(1, {"F1": True, "F2": True}), second],
            [part_result(1, {"F1": 1}), second],
            [part_result(1, {"F1": False}), second],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_result("correctness", json.dumps({"subquestions": invalid}),
                             answer="답변", parts=parts)
        raw = json.dumps({"subquestions": [first, second]})
        result = parse_result("correctness", raw, answer="답변", parts=parts)
        self.assertEqual(result.verdict, "correct")
        with self.assertRaises(ValueError):
            parse_result("correctness", raw.replace('"F1": true', '"F1": false, "F1": true'),
                         answer="답변", parts=parts)

    def test_verdict_and_error_validation(self):
        missing = {"type": "missing_fact", "severity": "non_critical", "reason": "F1 누락"}
        first = part_result(1, {"F1": False}, [missing])
        second = part_result(2, {})
        second["checks"][1]["errors"] = [
            {"type": "false_claim", "severity": "critical", "reason": "허위 요건"},
        ]
        result = CorrectnessResult.model_validate({"subquestions": [first, second]})
        self.assertEqual(result.subquestions[0].verdict, "non_critical_error")
        self.assertEqual(result.verdict, "critical_error")
        for change in ({"type": "unknown"}, {"severity": "minor"}, {"severity": "critical"},
                       {"reason": "  "}, {"reason": "F10 누락"}):
            with self.assertRaises(ValidationError):
                CorrectnessResult.model_validate({"subquestions": [
                    part_result(1, {"F1": False}, [missing | change])
                ]})
        duplicate = part_result(1, {"F1": True})
        duplicate["checks"].append(duplicate["checks"][0])
        for row in (part_result(1, {"F1": True}, [missing]), duplicate):
            with self.assertRaises(ValidationError):
                CorrectnessResult.model_validate({"subquestions": [row]})

    def test_readability_score_reasons_and_ids(self):
        data = readability()
        result = parse_result("readability", json.dumps(data), answer="답변",
                              parts=[PartSpec(fact_ids=[])])
        self.assertEqual(result.clarity.score, 0)
        with self.assertRaises(ValueError):
            result.validate_parts([PartSpec(fact_ids=[])] * 2)
        for name, change in [
            ("structure", {"score": 3}), ("structure", {"score": True}),
            ("structure", {"reason": "감점 없음"}), ("conciseness", {"reason": None}),
            ("clarity", {"difficult_vocabulary": "true"}), ("clarity", {"reason": None}),
        ]:
            with self.subTest(change=change), self.assertRaises(ValidationError):
                bad = readability()
                bad[name].update(change)
                ReadabilityResult.model_validate(bad)


class JudgeClientTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "JUDGE_CROSS_CHECK": "off",
            "JUDGE_MODEL": "mock-terra", "JUDGE_BASE_URL": "https://judge.invalid/v1",
            "JUDGE_API_KEY": "", "API_KEY": "test-secret",
            "LLM_MODEL": "mock-luna", "LLM_BASE_URL": "https://generator.invalid/v1",
        }))
        self.enterContext(patch("evaluation.client.load_dotenv"))
        self.wait = self.enterContext(patch("evaluation.client.sleep"))
        self.replies = []
        self.requests = []

        def offline_send(transport, request, **kwargs):
            self.assertEqual(str(request.url), "https://judge.invalid/v1/chat/completions")
            self.requests.append(json.loads(request.content))
            reply = self.replies.pop(0)
            if isinstance(reply, int):
                return httpx2.Response(reply, headers={"retry-after-ms": "100"}, json={
                    "error": {"message": "test-secret", "type": "test"},
                })
            if isinstance(reply, Exception):
                raise reply
            if isinstance(reply, httpx2.Response):
                return reply
            return chat_response(reply, {
                "prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 17,
                "completion_tokens_details": {"reasoning_tokens": 3},
            })

        self.enterContext(patch.object(httpx2.HTTPTransport, "handle_request", offline_send))
        self.data = {"question": "질문", "answer": "답변", "chunks": [{"id": 1, "text": "근거"}]}

    def evaluate(self, stage="faithfulness", parts=None):
        record = call_judge(stage, prompt="평가 지침", data=self.data, parts=parts)
        self.assertEqual(JudgeCall.model_validate_json(record.model_dump_json()), record)
        return record

    def test_combined_retry_budget_and_usage(self):
        self.replies = [429, "broken json", '{"has_factual_claim":true,"unsupported_claims":[]}']
        record = self.evaluate()
        self.assertIsInstance(record.raw_result, FaithfulnessResult)
        self.assertTrue(record.raw_result.passed)
        self.assertIsNone(record.error)
        self.assertEqual(record.attempts, 3)
        self.assertEqual(record.status, "completed")
        self.assertEqual(record.usage, {
            "input_tokens": 20, "output_tokens": 14, "reasoning_tokens": 6, "total_tokens": 34,
        })
        self.assertEqual(record.api_calls[1]["raw_output"], "broken json")
        self.assertEqual(record.api_calls[0]["error"]["status_code"], 429)
        self.assertEqual(self.wait.call_args_list[0].args, (0.1,))
        self.assertEqual(self.wait.call_count, 2)
        self.assertEqual(self.requests, [self.requests[0]] * 3)
        self.assertEqual(record.messages, self.requests[0]["messages"])
        self.assertEqual(self.requests[0]["reasoning_effort"], "medium")
        self.assertNotIn("temperature", self.requests[0])
        self.assertEqual(record.model, "mock-terra")
        self.assertNotIn("test-secret", record.model_dump_json())
        self.assertGreater(record.elapsed_ms, 0)

    def test_truncated_stream_is_not_a_vote_even_if_json_is_valid(self):
        complete = '{"has_factual_claim":true,"unsupported_claims":[]}'
        self.replies = [chat_response(complete, finish_reason="length"),
                        chat_response(complete, finish_reason=None), complete]
        result = self.evaluate()
        self.assertEqual(result.status, "completed")
        self.assertEqual([c["finish_reason"] for c in result.api_calls], ["length", None, "stop"])
        self.assertIn("length", result.api_calls[0]["error"]["reason"])
        self.assertIsNotNone(result.api_calls[1]["error"])

    def test_transient_and_invalid_results_are_not_verdicts(self):
        self.replies = [
            httpx2.ConnectError("test-secret"), 503,
            json.dumps({"has_factual_claim": True, "unsupported_claims": [
                {"claim": "없는 발췌", "reason": "근거 없음"},
            ]}),
        ]
        record = self.evaluate()
        self.assertEqual(record.status, "failed")
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(record.attempts, 3)
        self.assertIsNone(record.raw_result)
        self.assertNotIn("test-secret", record.model_dump_json())

    def test_valid_negative_verdict_is_not_retried(self):
        self.replies = [json.dumps({"has_factual_claim": True, "unsupported_claims": [
            {"claim": "답변", "reason": "제공된 원문에서 확인할 수 없음"},
        ]})]
        record = self.evaluate()
        self.assertEqual(record.status, "completed")
        self.assertFalse(record.raw_result.passed)
        self.assertEqual(record.attempts, 1)
        self.wait.assert_not_called()

    def test_validation_failure_is_recorded_and_retried(self):
        self.replies = ['{"has_factual_claim":true,"unsupported_claims":null}'] * 3
        record = self.evaluate()
        self.assertEqual(record.status, "failed")
        self.assertEqual(record.error["fields"], [["unsupported_claims"]])
        self.assertEqual(record.usage["total_tokens"], 51)
        self.assertEqual(len(self.requests), 3)

    def test_fatal_auth_error_and_no_fallback_to_generator(self):
        self.replies = [401]
        with self.assertRaises(JudgeRequestError) as raised:
            self.evaluate()
        self.assertEqual(raised.exception.record.attempts, 1)
        self.assertNotIn("test-secret", raised.exception.record.model_dump_json())
        os.environ["JUDGE_BASE_URL"] = ""
        with self.assertRaises(ValueError):
            self.evaluate()
        self.assertEqual(len(self.requests), 1)
        self.wait.assert_not_called()

    def test_conflict_requires_review_without_retry(self):
        self.replies = [json.dumps({"subquestions": [], "review_reason": "원문 충돌"})]
        result = self.evaluate("correctness", [PartSpec(fact_ids=["F1"])])
        self.assertEqual(result.status, "needs_review")
        self.assertIsNone(result.raw_result.verdict)
        self.wait.assert_not_called()

    def test_structured_format_and_context_validation(self):
        parts = [PartSpec(fact_ids=["F1"]), PartSpec(fact_ids=[])]
        first = part_result(1, {"F1": True})
        self.replies = [
            json.dumps({"subquestions": [first]}),
            json.dumps({"subquestions": [first, part_result(2, {})], "review_reason": None}),
        ]
        record = self.evaluate("correctness", parts)
        self.assertEqual(record.attempts, 2)
        self.assertEqual(record.raw_result.verdict, "correct")
        fmt = self.requests[0]["response_format"]["json_schema"]
        self.assertTrue(fmt["strict"])
        props = fmt["schema"]["$defs"]["CompletenessCheck"]["properties"]
        self.assertEqual([s["required"] for s in props["fact_results"]["anyOf"]], [["F1"], []])

        self.replies = [json.dumps(readability())]
        record = self.evaluate("readability", parts[:1])
        self.assertIsInstance(record.raw_result, ReadabilityResult)
        self.assertEqual(record.raw_result.clarity.score, 0)

    def enable_majority(self):
        os.environ.update(
            JUDGE_CROSS_CHECK="majority",
            SONNET_MODEL="sonnet", SONNET_BASE_URL="https://judge.invalid/v1",
            HELIUM_MODEL="helium", HELIUM_BASE_URL="https://judge.invalid/v1",
        )

    def test_only_critical_triggers_blind_review_and_two_matching_votes_stop(self):
        self.enable_majority()
        ok = '{"has_factual_claim":true,"unsupported_claims":[]}'
        bad = json.dumps({"has_factual_claim": True, "unsupported_claims": [
            {"claim": "답변", "reason": "비공개 근거 판단"},
        ]})
        self.replies = [ok, bad, bad]
        self.assertIsNone(self.evaluate().cross_check)
        result = self.evaluate()
        self.assertEqual([r["model"] for r in self.requests], ["mock-terra", "mock-terra", "sonnet"])
        self.assertEqual(result.cross_check["selected"], "terra")
        self.assertFalse(result.raw_result.passed)
        self.assertEqual(result.usage["total_tokens"], 34)
        sonnet = self.requests[-1]
        self.assertEqual(sonnet["reasoning_effort"], "medium")
        self.assertNotIn("response_format", sonnet)
        self.assertEqual(sonnet["messages"][1], self.requests[1]["messages"][1])
        self.assertNotIn("비공개 근거 판단", str(sonnet))
        self.assertIn("unsupported_claims", sonnet["messages"][0]["content"])

    def test_correctness_median_and_early_stop(self):
        self.enable_majority()
        correct = part_result(1, {"F1": True})
        critical = part_result(1, {"F1": True})
        critical["checks"][1]["errors"] = [
            {"type": "false_claim", "severity": "critical", "reason": "모순"},
        ]
        minor = part_result(1, {"F1": False}, [
            {"type": "missing_fact", "severity": "non_critical", "reason": "F1 누락"},
        ])
        for ballot, expected, selected in [
            ([minor], "non_critical_error", None),
            ([critical, critical], "critical_error", "terra"),
            ([critical, correct, correct], "correct", "sonnet"),
            ([critical, minor, minor], "non_critical_error", "sonnet"),
            ([critical, minor, critical], "critical_error", "terra"),
            ([critical, correct, critical], "critical_error", "terra"),
            ([critical, minor, correct], "non_critical_error", "sonnet"),
            ([critical, correct, minor], "non_critical_error", "helium"),
        ]:
            with self.subTest(expected=expected, selected=selected):
                self.replies = [json.dumps({"subquestions": [p]}) for p in ballot]
                result = self.evaluate("correctness", [PartSpec(fact_ids=["F1"])])
                self.assertEqual(result.attempts, len(ballot))
                self.assertEqual(result.raw_result.verdict, expected)
                self.assertEqual(result.status, "completed")
                self.assertEqual((result.cross_check or {}).get("selected"), selected)
                if selected:
                    vote = result.cross_check["votes"][selected]
                    self.assertEqual(result.raw_result.model_dump(), vote["raw_result"])
                if len(ballot) == 3:
                    self.assertEqual(self.requests[-1]["model"], "helium")
                    self.assertEqual(self.requests[-1]["messages"], self.requests[-3]["messages"])
                    for request in self.requests[-3:]:
                        self.assertEqual(request["reasoning_effort"], "medium")
                        self.assertEqual(request["max_completion_tokens"], 8192)
                        self.assertTrue(request["stream"])
                        self.assertTrue(request["stream_options"]["include_usage"])

    def test_review_request_is_not_a_third_vote(self):
        self.enable_majority()
        critical = part_result(1, {"F1": True})
        critical["checks"][1]["errors"] = [
            {"type": "false_claim", "severity": "critical", "reason": "모순"},
        ]
        self.replies = [
            json.dumps({"subquestions": [critical]}),
            json.dumps({"subquestions": [part_result(1, {"F1": True})]}),
            json.dumps({"subquestions": [], "review_reason": "원문 충돌"}),
        ]
        result = self.evaluate("correctness", [PartSpec(fact_ids=["F1"])])
        self.assertEqual(result.status, "needs_review")
        self.assertIsNone(result.cross_check["selected"])
        self.assertIsNone(result.raw_result.verdict)

    def test_incomplete_or_duplicate_panel_is_rejected_before_call(self):
        self.enable_majority()
        for model in ("", "vendor/sonnet"):
            os.environ["HELIUM_MODEL"] = model
            with self.assertRaises(ValueError):
                self.evaluate()
        self.assertFalse(self.requests)
