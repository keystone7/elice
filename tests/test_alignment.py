import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from evaluation import judge, review, runner


class AlignmentTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.golden = root / "golden.json"
        self.directory = root / "baseline"
        self.directory.mkdir()
        self.options = dict(
            golden_set=self.golden, results_dir=root, review_dir=root / "reviews",
            raw_dir=root, run_name="baseline",
        )
        (root / "sample.pdf").write_bytes(b"fixture")
        self.enterContext(patch("evaluation.review.metrics.load_pages", return_value={
            ("sample.pdf", 1): "테스트 본문",
        }))
        questions, responses, records = [], [], []
        for i, verdict in enumerate(["correct", "critical_error", "non_critical_error"], 1):
            qid, question = f"Q{i}", f"질문 {i}"
            questions.append({"id": qid, "question": question, "evidence": []})
            row = {
                "id": qid, "question": question, "status": "completed",
                "chunks": [{"text": "검색 후보 전용"}],
                "response": {"answer": "실제 답변", "citations": [{"id": 7}]},
                "messages": [{"role": "user", "content": json.dumps({
                    "question": question, "documents": [{"id": 7, "text": "생성 입력 원문"}],
                })}],
            }
            record = {"id": qid, "verdict": verdict}
            if i == 3:
                row.update(status="timeout", response=None, messages=None)
                record["faithfulness"] = {"status": "skipped", "reason": "timeout"}
            else:
                record["faithfulness"] = {
                    "status": "completed", "passed": i == 1,
                    "unsupported_claims": [] if i == 1 else [
                        {"claim": "실제 답변", "reason": "비공개 자동 판정 사유"},
                    ],
                }
                if i == 1:
                    record["correctness"] = {
                        "status": "completed", "passed": True, "verdict": verdict,
                        "subquestions": [{"checks": [{"errors": []}]}],
                    }
            record["response_sha256"] = judge._fingerprint(row)
            responses.append(row)
            records.append(record)
        self.golden.write_text(json.dumps(questions), encoding="utf-8")
        config = {"run_name": "baseline", "settings": {
            "golden_set_sha256": runner._digest(self.golden), "timeout_s": 10,
        }}
        (self.directory / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
        for name, rows in [("responses", responses), ("evaluations", records)]:
            (self.directory / f"{name}.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows), encoding="utf-8",
            )
        self.client = self.client_for_app()
        self.data = self.client.get("/api/review").json()

    def client_for_app(self):
        return self.enterContext(TestClient(
            review.create_app(**self.options), base_url="http://127.0.0.1:8766",
        ))

    def save(self, qid, status, note, revision=0):
        return self.client.put("/api/review/" + qid, json={
            "version": self.data["version"], "revision": revision, "status": status, "note": note,
        })

    def finalize(self, revisions):
        return self.client.post("/api/finalize", json={
            "version": self.data["version"], "revisions": revisions,
        })

    def test_only_generation_input_and_no_judge_leaks(self):
        self.assertEqual(self.data["answers"]["Q1"], {
            "answer": "실제 답변", "citations": [7], "chunks": [{"id": 7, "text": "생성 입력 원문"}],
        })
        for payload in (self.data, self.client.get("/api/export").json()):
            self.assertNotIn("comparison", payload)
            self.assertNotIn("비공개 자동 판정 사유", json.dumps(payload, ensure_ascii=False))
            self.assertEqual(set(payload["reviews"]), {"Q3"})
        self.assertEqual(self.save("Q3", "correct", "변경 시도").status_code, 409)
        self.assertEqual(self.save("Q1", "keep", "잘못된 상태").status_code, 422)
        self.assertEqual(self.finalize({"Q3": 0}).status_code, 409)

    def test_finalization_requires_reasons_and_locks_verdicts(self):
        files = {path: path.read_bytes() for path in self.directory.iterdir()}
        self.assertEqual(self.save("Q1", "correct", "조건 충족").status_code, 200)
        self.save("Q2", "hold", "확인 중")
        revisions = {"Q1": 1, "Q2": 1, "Q3": 0}
        self.assertEqual(self.finalize(revisions).status_code, 409)
        self.save("Q2", "non_critical_error", "  ", 1)
        self.assertEqual(self.finalize({**revisions, "Q2": 2}).status_code, 409)
        self.save("Q2", "non_critical_error", "일부 누락", 2)
        self.assertEqual(self.finalize(revisions).status_code, 409)
        result = self.finalize({**revisions, "Q2": 3}).json()
        self.assertEqual(result["overall"]["matched"], 2)
        self.assertEqual(result["overall"]["total"], 3)
        self.assertEqual(result["without_timeout"]["percent"], 50)
        self.assertEqual(result["timeout_count"], 1)
        self.assertEqual(result["items"][1]["human"], "non_critical_error")
        self.assertEqual(result["items"][1]["automatic"], "critical_error")
        self.assertIn("비공개 자동 판정 사유", result["items"][1]["reasons"][0])
        self.assertEqual(self.save("Q1", "critical_error", "재시도", 1).status_code, 409)
        reopened = self.client_for_app()
        self.assertEqual(reopened.get("/api/export").json()["comparison"], result)
        self.assertEqual(reopened.get("/api/review").json()["comparison"], result)
        self.assertEqual(files, {path: path.read_bytes() for path in self.directory.iterdir()})

    def test_wrong_golden_set_and_modified_responses_rejected(self):
        path = self.directory / "responses.jsonl"
        path.write_text(path.read_text(encoding="utf-8").replace('"id": 7', '"id": 8'), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "응답이 변경"):
            review.create_app(**self.options)
        self.golden.write_text(self.golden.read_text(encoding="utf-8") + " ", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "골든 셋"):
            review.create_app(**self.options)
