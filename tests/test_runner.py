import json
import os
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import patch

from app.vector_store import save_index
from evaluation import judge, runner


class StubAPI(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(request)
        status = self.server.statuses.pop(0) if self.server.statuses else 200
        if status == "block":
            self.server.release.wait(20)
            return
        if status != 200:
            payload = {"error": {"message": "test-secret", "type": "mock"}}
        elif "input" in request:
            payload = {
                "object": "list", "model": request["model"],
                "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 0.0]}],
                "usage": {"prompt_tokens": 4, "total_tokens": 4},
            }
        else:
            if request["model"] == "mock-terra":
                answer = {"unsupported_claims": []}
            else:
                answer = {"answerable": True, "answer": "테스트 답변", "citation_ids": [1]}
            payload = {
                "id": "test", "object": "chat.completion", "created": 1,
                "model": request["model"],
                "choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": json.dumps(answer)},
                }],
            }
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("retry-after-ms", "1")
        self.end_headers()
        self.wfile.write(body)


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        root = Path(self.enterContext(TemporaryDirectory()))
        self.server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), StubAPI))
        self.server.requests = []
        self.server.statuses = []
        self.server.release = Event()
        thread = Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.release.set)
        url = f"http://127.0.0.1:{self.server.server_port}/v1"
        self.enterContext(patch.dict(os.environ, {
            "EMBEDDING_BASE_URL": url, "LLM_BASE_URL": url, "API_KEY": "test-secret",
            "EMBEDDING_MODEL": "mock-embedding", "LLM_MODEL": "mock-llm",
            "JUDGE_BASE_URL": url, "JUDGE_MODEL": "mock-terra", "JUDGE_API_KEY": "test-secret",
            "NO_PROXY": "127.0.0.1",
        }))
        self.golden = root / "golden.json"
        self.golden.write_text(json.dumps([
            {"id": f"Q{i}", "question": f"질문 {i}", "reference_answer": "hidden-gold"}
            for i in range(1, 4)
        ]), encoding="utf-8")
        self.index = root / "index"
        save_index([{
            "chunk_id": "sample_p1_c0", "source": "sample.pdf", "page": 1,
            "text": "근거", "embedding": [1, 0],
        }], self.index)
        self.results = root / "results"
        self.output = self.results / "trial"

    def execute(self, **kwargs):
        return runner.run(
            "trial", golden_set=self.golden, index_dir=self.index,
            results_dir=self.results, **kwargs,
        )

    def responses(self):
        raw = (self.output / "responses.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("test-secret", raw)
        return [json.loads(line) for line in raw.splitlines()]

    def test_limit_resume_and_version_checks(self):
        self.execute(limit=1)
        original = self.responses()[0]
        self.assertEqual(original["response"]["answer"], "테스트 답변")
        self.assertEqual(original["chunks"][0]["text"], "근거")
        self.assertEqual(original["messages"], self.server.requests[1]["messages"])
        config = (self.output / "run_config.json").read_text(encoding="utf-8")
        self.assertNotIn("test-secret", config)
        self.assertEqual(json.loads(config)["settings"]["timeout_s"], 10)
        with self.assertRaises(FileExistsError):
            self.execute()
        with self.assertRaises(ValueError):
            self.execute(resume=True, timeout_s=3)
        self.execute(resume=True)
        self.execute(resume=True)
        rows = self.responses()
        self.assertEqual([r["id"] for r in rows], ["Q1", "Q2", "Q3"])
        self.assertEqual(rows[0], original)
        self.assertEqual(len(self.server.requests), 6)
        self.assertNotIn("hidden-gold", json.dumps(self.server.requests))
        self.golden.write_text(self.golden.read_text(encoding="utf-8") + " ", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.execute(resume=True)

    def test_faithfulness_reuses_actual_runner_output(self):
        self.execute(limit=1)
        options = {"golden_set": self.golden, "results_dir": self.results}
        records = judge.run_faithfulness("trial", **options)
        self.assertTrue(records["Q1"]["faithfulness"]["passed"])
        self.assertEqual(len(self.server.requests), 3)
        generated = json.loads(self.server.requests[1]["messages"][1]["content"])
        evaluated = json.loads(self.server.requests[2]["messages"][1]["content"])
        self.assertEqual(evaluated, {
            "question": generated["question"], "chunks": generated["documents"],
            "answer": self.responses()[0]["response"]["answer"],
        })
        self.assertNotIn("hidden-gold", json.dumps(self.server.requests))
        self.execute(resume=True)
        records = judge.run_faithfulness("trial", resume=True, **options)
        self.assertEqual(len(records), 3)
        self.assertEqual(len(self.server.requests), 9)

    def test_timeout_interrupts_worker_and_preserves_search(self):
        self.server.statuses = ["block", 200, "block"]
        self.execute(timeout_s=1.5)
        first, second, third = self.responses()
        self.assertEqual(first["status"], "timeout")
        self.assertEqual(first["error"]["stage"], "retrieval.query_embedding")
        self.assertIsNone(first["chunks"])
        self.assertIsNone(first["timings_ms"]["generation"]["total"])
        self.assertEqual(second["status"], "timeout")
        self.assertEqual(second["error"]["stage"], "generation.llm_call")
        self.assertEqual(second["timings_ms"]["total"], 1500)
        self.assertEqual(second["chunks"][0]["text"], "근거")
        self.assertIsNotNone(second["messages"])
        self.assertIsNone(second["response"])
        self.assertEqual(third["status"], "completed")
        self.execute(resume=True, timeout_s=1.5)
        self.assertEqual(len(self.server.requests), 5)

    def test_interrupt_keeps_progress_and_restarts_incomplete_question(self):
        write = runner._write

        def interrupt(path, content):
            write(path, content)
            if path.name == "responses.jsonl" and content and json.loads(content)["messages"]:
                raise KeyboardInterrupt

        with patch("evaluation.runner._write", interrupt), self.assertRaises(KeyboardInterrupt):
            self.execute()
        first = self.responses()[0]
        self.assertEqual(first["status"], "running")
        self.assertTrue(first["chunks"])
        self.assertTrue(first["messages"])
        self.execute(resume=True, limit=1)
        self.assertEqual([r["status"] for r in self.responses()], ["completed"])

    def test_authentication_error_stops_and_resumes(self):
        self.server.statuses = [200, 401]
        with self.assertRaises(RuntimeError):
            self.execute()
        self.assertEqual(len(self.server.requests), 2)
        self.assertEqual(self.responses()[0]["status"], "execution_error")
        self.execute(resume=True, limit=1)
        self.assertEqual([r["status"] for r in self.responses()], ["completed"])

    def test_transient_errors_retry_only_failing_call(self):
        self.server.statuses = [200, 503, 503, 503]
        self.execute(limit=2)
        first, second = self.responses()
        self.assertEqual(first["status"], "execution_error")
        self.assertEqual(first["api_calls"][-1]["attempts"], 3)
        self.assertEqual(second["status"], "completed")
        self.assertEqual(len(self.server.requests), 6)

    def test_full_golden_set_in_order(self):
        runner.run("trial", index_dir=self.index, results_dir=self.results)
        rows = self.responses()
        self.assertEqual([r["id"] for r in rows], [f"Q{i:02d}" for i in range(1, 31)])
        self.assertTrue(all(row["status"] == "completed" for row in rows))
        self.assertEqual(len(self.server.requests), 60)
        for row, request in zip(rows, self.server.requests[::2], strict=True):
            self.assertEqual(request["input"], [row["question"]])
