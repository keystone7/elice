import hashlib
import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluation import client, judge, reliability, runner, schemas
from evaluation.judges import correctness, faithfulness


def fake_call(stage, *, data, prompt, parts=None, outcome="pass", previous=None):
    if stage == "faithfulness":
        claims = [{"claim": "10년", "reason": "기간 근거 없음"}] if outcome == "reject" else []
        result = {"has_factual_claim": True, "unsupported_claims": claims}
    else:
        result = {"subquestions": [{"id": 1, "checks": [
            {"criterion": "completeness", "fact_results": {"F1": True}, "errors": []},
            {"criterion": "factual_accuracy", "errors": []},
        ]}]}
    error = {"type": "TimeoutError"} if outcome == "error" else None
    return client.JudgeCall(
        stage=stage, model="mock-terra", prompt_version=hashlib.sha256(prompt.encode()).hexdigest(),
        messages=[{"role": "system", "content": prompt},
                  {"role": "user", "content": json.dumps(data, ensure_ascii=False)}],
        status="failed" if error else "completed",
        raw_result=None if error else schemas.parse_result(
            stage, json.dumps(result), answer=data["answer"], parts=parts or [],
        ),
        api_calls=[{"usage": {"total_tokens": 3}}], elapsed_ms=1, attempts=1,
        error=error, usage={"total_tokens": 3},
    )


class ReliabilityTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.dict(os.environ, {
            "JUDGE_CROSS_CHECK": "off",
            "JUDGE_BASE_URL": "https://example.invalid/v1", "JUDGE_API_KEY": "mock",
            "JUDGE_MODEL": "mock-terra",
        }))
        self.enterContext(patch("evaluation.client.load_dotenv"))
        self.api = self.enterContext(patch("evaluation.client.call_judge", side_effect=fake_call))
        root = Path(self.enterContext(TemporaryDirectory()))
        self.base = root / "trial"
        self.base.mkdir()
        self.out = self.base / "reliability"
        self.golden, self.plan = root / "gold.json", root / "plan.json"
        text = "앞10년뒤10년기타근거"
        self.enterContext(patch("evaluation.metrics.load_pages", return_value={("a", 1): text}))
        questions, rows, records, targets = {}, {}, {}, []
        for i in range(6):
            k = f"Q{i}"
            q = questions[k] = {
                "id": k, "question": f"질문 {i}", "expected_behavior": "answer",
                "question_type": "fact", "special_cases": [], "criteria": {},
                "reference_answer": "10년",
                "required_facts": [{"id": "F1", "content": "10년", "evidence_ids": ["E1"]}],
                "evidence": [{"id": "E1", "source": "a", "article": "1조", "alternatives": [
                    {"spans": [{"page": 1, "text": "10년", "occurrence": n}]} for n in [1, 2]
                ]}],
            }
            row = rows[k] = {"id": k, "question": q["question"], "status": "timeout"}
            if i == 5:
                records[k] = judge._store_result(
                    "faithfulness", {"status": "skipped", "reason": "timeout"}, {}, q, row,
                )
                continue
            targets.append({"id": k, "fact_id": "F1", "claim": "10년", "extra_text": ["기타"]})
            chunks = [
                {"rank": rank, "text": text[start:end], "source": "a", "page": 1,
                 "start": start, "end": end, "chunk_id": str(rank)}
                for rank, start, end in [(1, 0, 4), (2, 2, len(text)), (3, 0, 5)]
            ]
            row.update(status="completed", response={"answer": "10년입니다."}, chunks=chunks,
                       messages=[{"role": "user", "content": json.dumps({
                           "question": q["question"],
                           "documents": [{"id": d["rank"], "text": d["text"]} for d in chunks[:2]],
                       })}])
            with patch("evaluation.judges.faithfulness.call_judge", side_effect=fake_call), \
                    patch("evaluation.judges.correctness.call_judge", side_effect=fake_call):
                first = faithfulness.stage_record(faithfulness.evaluate(row))
                second = correctness.stage_record(correctness.evaluate(row, q))
            records[k] = judge._store_result(
                "correctness", second, judge._store_result("faithfulness", first, {}, q, row), q, row,
            )
        self.golden.write_text(json.dumps(list(questions.values())), encoding="utf-8")
        self.plan.write_text(json.dumps(targets), encoding="utf-8")
        config = {"run_name": "trial", "settings": {"golden_set_sha256": runner._digest(self.golden)}}
        config["judges"] = {s: judge.stage_settings(
            s, judge.STAGES[s].PROMPT_PATH.read_text(encoding="utf-8"), config, questions,
        ) for s in ("faithfulness", "correctness")}
        (self.base / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
        judge._save(self.base / "responses.jsonl", questions, rows)
        judge._save(self.base / "evaluations.jsonl", questions, records)
        self.original = {p: p.read_bytes() for p in self.base.iterdir()}

    def execute(self, experiment="consistency", **options):
        return reliability.run("trial", experiment, results_dir=self.base.parent,
                               golden_set=self.golden, **options)

    def test_consistency_and_reuse(self):
        self.assertEqual(len(self.execute(dry_run=True)["tasks"]), 10)
        self.assertFalse(self.out.exists())
        self.api.assert_not_called()
        partial = self.execute(limit=1)
        self.assertEqual(partial["status"], "partial")
        self.assertIsNone(partial["summary"]["percent"])
        self.assertEqual(self.api.call_count, 2)
        with self.assertRaises(FileExistsError):
            self.execute()
        result = self.execute(resume=True)
        self.assertEqual(result["summary"], {
            "total": 6, "completed": 6, "successes": 6, "percent": 100,
        })
        self.assertEqual(result["without_timeout"]["total"], 5)
        self.assertEqual(result["additional_usage"]["total_tokens"], 60)
        self.assertTrue(result["items"][-1]["timeout"])
        self.assertEqual(result, self.execute(resume=True))
        self.assertEqual(self.api.call_count, 20)
        self.assertEqual(self.original, {p: p.read_bytes() for p in self.original})

    def test_interruption_between_stages_never_repeats_faithfulness(self):
        def interrupted(stage, **kw):
            if stage == "correctness":
                raise KeyboardInterrupt
            return fake_call(stage, **kw)
        self.api.side_effect = interrupted
        with self.assertRaises(KeyboardInterrupt):
            self.execute()
        partial = json.loads((self.out / "consistency" / "report.json").read_bytes())
        self.assertEqual(partial["status"], "incomplete")
        self.api.side_effect = fake_call
        self.execute(resume=True, limit=1)
        self.assertEqual(self.api.call_count, 3)
        self.assertEqual(self.api.call_args.args, ("correctness",))

    def test_prompt_input_mismatch_rejected(self):
        path = self.base / "evaluations.jsonl"
        data = [json.loads(line) for line in path.read_bytes().splitlines()]
        data[1]["faithfulness"]["messages"][1]["content"] = "{}"
        path.write_text("\n".join(json.dumps(x) for x in data), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.execute()
        self.api.assert_not_called()

    def test_disagreement_and_failed_stage_retry(self):
        outcomes = iter(["reject", "pass", "error"])
        self.api.side_effect = lambda *a, **kw: fake_call(*a, **kw, outcome=next(outcomes))
        self.execute(limit=2)
        self.api.side_effect = fake_call
        result = self.execute(resume=True)
        self.assertEqual(self.api.call_args_list[3].args, ("correctness",))
        self.assertEqual(result["failures"], ["Q0"])
        self.assertEqual(result["without_timeout"]["percent"], 80)
        self.assertEqual(result["additional_usage"]["calls"], 20)
        self.assertIn("기간 근거 없음", result["items"][0]["rounds"][1]["reasons"][0])

    def test_ablation_only_removes_target_and_no_other_fields_leak(self):
        self.execute("ablation", plan=self.plan, preview=True)
        self.assertFalse(self.out.exists())
        self.api.assert_not_called()
        def answer(stage, **kw):
            self.assertEqual(stage, "faithfulness")
            data = kw["data"]
            self.assertEqual(set(data), {"question", "answer", "chunks"})
            self.assertEqual(data["answer"], "10년입니다.")
            self.assertEqual(data["chunks"], [{"id": 1, "text": "앞"}, {"id": 2, "text": "뒤\n근거"}])
            return fake_call(stage, **kw, outcome="pass" if data["question"] == "질문 1" else "reject")
        self.api.side_effect = answer
        report = self.execute("ablation", plan=self.plan)
        self.assertEqual(report["summary"]["percent"], 80)
        self.assertEqual(report["failures"], ["Q1"])
        self.assertEqual(self.execute("ablation", plan=self.plan, resume=True), report)
        self.assertEqual(self.api.call_count, 5)
        self.assertEqual(self.original, {p: p.read_bytes() for p in self.original})

    def test_invalid_plan_and_drift_caught_before_charging(self):
        targets = json.loads(self.plan.read_bytes())
        for bad in (targets[:4], [targets[0]] * 5, targets[:4] + [{**targets[4], "claim": "없음"}]):
            self.plan.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                self.execute("ablation", plan=self.plan)
        with patch.dict(os.environ, {"JUDGE_MODEL": "other"}), self.assertRaises(ValueError):
            self.execute()
        self.api.assert_not_called()
        self.assertFalse(self.out.exists())
        self.plan.write_text(json.dumps(targets), encoding="utf-8")
        self.execute("ablation", plan=self.plan, limit=1)
        targets[0]["extra_text"] = []
        self.plan.write_text(json.dumps(targets), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.execute("ablation", plan=self.plan, resume=True)
        self.assertEqual(self.api.call_count, 1)
