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

from app.chunker import chunk_pages
from app.vector_store import save_index
from evaluation import compare, judge, metrics, pipeline, runner
from tests.mock_chat import chat_events


def mock_grade(request):
    stage = request["response_format"]["json_schema"]["name"]
    data = json.loads(request["messages"][1]["content"])
    if stage == "faithfulness":
        return {"has_factual_claim": True, "unsupported_claims": []}
    if stage == "correctness":
        parts = []
        for part in data["criteria"]["subquestions"]:
            checks = [{"criterion": c, "errors": []} for c in part["checks"]]
            checks[0]["fact_results"] = dict.fromkeys(part["fact_ids"], True)
            parts.append({"id": part["id"], "checks": checks})
        return {"subquestions": parts, "review_reason": None}
    score = {"score": 2, "reason": None}
    return {
        "conclusion_first": [{"subquestion_id": p["id"], **score} for p in data["subquestions"]],
        "conciseness": score, "structure": score,
        "clarity": {
            "difficult_vocabulary": False, "complex_sentences": False,
            "excessive_omission": False, "reason": None,
        },
    }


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
                answer = mock_grade(request)
            else:
                answer = {"answerable": True, "answer": "테스트 답변", "citation_ids": [1]}
            payload = chat_events(json.dumps(answer), {
                "prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40,
            })
        streaming = isinstance(payload, bytes)
        body = payload if streaming else json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/event-stream" if streaming else "application/json")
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
            "JUDGE_CROSS_CHECK": "off",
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
        settings = json.loads(config)["settings"]
        self.assertEqual(settings["timeout_s"], 10)
        self.assertEqual(original["messages"][0], {"role": "system", "content": settings["system_prompt"]})
        options = settings["generation_options"]
        self.assertEqual(options, {"reasoning_effort": "medium", "stream": True,
                                   "max_completion_tokens": 8192, "stream_options": {"include_usage": True}})
        self.assertEqual({k: self.server.requests[1][k] for k in options}, options)
        self.assertEqual(self.server.requests[1]["reasoning_effort"], "medium")
        self.assertNotIn("temperature", self.server.requests[1])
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

    def prepare_pipeline(self):
        pages = metrics.load_pages()
        self.enterContext(patch("evaluation.metrics.load_pages", return_value=pages))
        source = "national_rd_innovation_act.pdf"
        save_index([{
            "source": source, "page": 6, "chunk_id": "sample", "start": 0,
            "text": pages[source, 6][:500], "embedding": [1, 0],
        }], self.index)
        return {"index_dir": self.index, "results_dir": self.results}

    def test_oracle_pipeline_uses_all_and_only_registered_text(self):
        pages = metrics.load_pages()
        self.enterContext(patch("evaluation.metrics.load_pages", return_value=pages))
        self.enterContext(patch.dict(os.environ, {"EMBEDDING_MODEL": "", "EMBEDDING_BASE_URL": ""}))
        options = {"index_dir": self.index / "absent", "results_dir": self.results, "oracle": True}
        self.assertEqual(len(pipeline.run("trial", dry_run=True, **options)), 30)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.server.requests)
        with patch("evaluation.metrics.load_pages", return_value={}), self.assertRaisesRegex(
            ValueError, "Q01"
        ):
            pipeline.run("trial", **options)
        self.assertFalse(self.server.requests)
        partial = pipeline.run("trial", limit=1, **options)
        self.assertEqual(partial["oracle"]["comparison"]["status"], "pending")
        self.assertEqual(len(self.server.requests), 3)
        with self.assertRaisesRegex(ValueError, "oracle"):
            pipeline.run("trial", resume=True, results_dir=self.results)
        with self.assertRaisesRegex(ValueError, "Oracle"):
            judge.run_metrics("trial", resume=True, results_dir=self.results)
        done = pipeline.run("trial", resume=True, **options)
        self.assertEqual(done["status"], "completed")
        self.assertEqual(done["oracle"]["with_evidence"]["total"], 28)
        self.assertNotIn("readability", done["oracle"])
        self.assertIsNone(done["ranking_key"])
        self.assertIsNone(done["summary"]["secondary_score"])
        self.assertEqual(done["summary"]["metrics"], {})
        self.assertEqual(pipeline.run("trial", resume=True, **options), done)
        self.assertEqual(len(self.server.requests), 28 + 2 * 28)
        self.assertFalse(any("input" in request for request in self.server.requests))
        requests = iter(r for r in self.server.requests if r["model"] == "mock-llm")
        questions = json.loads(runner.GOLDEN_SET.read_text(encoding="utf-8"))
        for question, row in zip(questions, self.responses(), strict=True):
            self.assertIsNotNone(row["timings_ms"]["total"])
            self.assertIsNone(row["timings_ms"]["retrieval"]["total"])
            if question["id"] in {"Q04", "Q17"}:
                self.assertEqual(row["chunks"], [])
                self.assertIsNone(row["messages"])
                self.assertFalse(row["api_calls"])
                self.assertFalse(row["response"]["answerable"])
                continue
            expected = {(e["source"], s["text"]) for e in question["evidence"]
                        for a in e["alternatives"] for s in a["spans"]}
            self.assertEqual(len(row["chunks"]), len(expected))
            self.assertEqual({(c["source"], c["text"]) for c in row["chunks"]}, expected)
            self.assertEqual(next(requests)["messages"], row["messages"])
            self.assertEqual(json.loads(row["messages"][1]["content"]), {
                "question": question["question"],
                "documents": [{"id": c["rank"], "text": c["text"]} for c in row["chunks"]],
            })
        self.assertIsNone(next(requests, None))

    def test_pipeline_preview_limit_resume_and_full_report(self):
        options = self.prepare_pipeline()
        plan = pipeline.run("trial", dry_run=True, limit=1, **options)
        self.assertEqual(plan, {"Q01": "response"})
        self.assertFalse(self.output.exists())
        self.assertFalse(self.server.requests)
        with patch.dict(os.environ, {"JUDGE_MODEL": ""}), self.assertRaises(ValueError):
            pipeline.run("trial", limit=1, **options)
        with patch("evaluation.metrics.load_pages", return_value={}), self.assertRaisesRegex(
            ValueError, "Q01"
        ):
            pipeline.run("trial", limit=1, **options)
        self.assertFalse(self.server.requests)
        partial = pipeline.run("trial", limit=1, **options)
        self.assertEqual(partial["summary"]["correct"], 1)
        self.assertIsNone(partial["ranking_key"])
        self.assertEqual(len(self.server.requests), 4)
        with self.assertRaises(FileExistsError):
            pipeline.run("trial", **options)
        with patch.dict(os.environ, {"JUDGE_MODEL": "other"}), self.assertRaises(ValueError):
            pipeline.run("trial", resume=True, **options)
        self.assertEqual(len(self.server.requests), 4)
        done = pipeline.run("trial", resume=True, **options)
        self.assertEqual(done["status"], "completed")
        self.assertEqual(done["summary"]["correct"], 30)
        self.assertNotIn("readability", done["settings"]["judge_models"])
        self.assertEqual(done["settings"]["weights"], {"evidence_quality": 0.5, "context_recall": 0.5})
        self.assertEqual(done["summary"]["metrics"]["recall_at_5"]["count"], 28)
        self.assertEqual(len(self.server.requests), 120)
        self.assertEqual(json.loads((self.output / "report.json").read_text(encoding="utf-8")), done)
        self.assertEqual(pipeline.run("trial", resume=True, **options), done)
        self.assertEqual(len(self.server.requests), 120)

    def test_pipeline_reuses_collected_responses_and_retries_failed_stage(self):
        options = self.prepare_pipeline()
        runner.run("trial", limit=2, **options)
        self.server.statuses = [200, 503, 503, 503]
        partial = pipeline.run("trial", resume=True, limit=1, **options)
        self.assertIn("correctness.failed", partial["incomplete"]["Q01"])
        self.assertEqual(len(self.server.requests), 8)
        self.assertEqual(len(self.responses()), 2)
        plan = pipeline.run("trial", resume=True, limit=2, dry_run=True, **options)
        self.assertEqual(plan, {"Q01": "correctness", "Q02": "faithfulness"})
        resumed = pipeline.run("trial", resume=True, limit=1, **options)
        self.assertEqual(resumed["summary"]["correct"], 1)
        self.assertEqual(len(self.server.requests), 9)
        self.assertNotIn("Q01", resumed["incomplete"])

    def test_regrade_reuses_only_saved_responses_and_never_regenerates(self):
        options = self.prepare_pipeline()
        runner.run("trial", **options)
        before = {p.name: p.read_bytes() for p in self.output.iterdir()}
        self.server.requests.clear()
        opts = {"results_dir": self.results, "limit": 1}
        pipeline.run("new", regrade_from="trial", dry_run=True, **opts)
        self.assertFalse((self.results / "new").exists())
        result = pipeline.run("new", regrade_from="trial", **opts)
        self.assertEqual(result["regrade_from"], "trial")
        self.assertEqual(result["summary"]["correct"], 1)
        resumed = pipeline.run("new", resume=True, **opts)
        self.assertEqual(resumed["summary"]["correct"], 2)
        self.assertEqual([r["model"] for r in self.server.requests], ["mock-terra"] * 4)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.output.iterdir()})
        with self.assertRaises(FileExistsError):
            pipeline.run("trial", regrade_from="trial", **opts)

    def test_pipeline_does_not_grade_a_generation_error(self):
        options = self.prepare_pipeline()
        self.server.statuses = [503, 503, 503]
        partial = pipeline.run("trial", limit=2, **options)
        self.assertEqual(partial["incomplete"]["Q01"], ["response.execution_error"])
        self.assertEqual(partial["summary"]["correct"], 1)
        self.assertEqual(len(self.server.requests), 7)
        resumed = pipeline.run("trial", resume=True, limit=1, **options)
        self.assertEqual(resumed["summary"]["correct"], 2)
        self.assertEqual(len(self.server.requests), 11)

    def test_pipeline_cli_distinguishes_limit_from_error(self):
        argv = ["evaluation.pipeline", "--run", "trial", "--limit", "1"]
        with patch("sys.argv", argv), patch("evaluation.pipeline.run") as execute:
            execute.return_value = {"incomplete": {"Q02": ["faithfulness.missing"]}}
            pipeline.main()
            execute.return_value = {"incomplete": {"Q01": ["correctness.needs_review"]}}
            with self.assertRaises(SystemExit):
                pipeline.main()

    def test_reference_pipeline_keeps_five_and_measures_same_query_before_and_after(self):
        options = self.prepare_pipeline()
        pages = metrics.load_pages()
        chunks = chunk_pages([
            {"source": source, "page": page, "text": text}
            for (source, page), text in pages.items() if source == "national_rd_innovation_act.pdf"
        ])
        # 고정된 임베딩 동점 순서로 제40조를 상위 5개에, 제39조를 6위에 배치한다.
        selected = [next(c for c in chunks if c.get("article") == f"제{n}조" and not c.get("supplement"))
                    for n in [40, 1, 4, 5, 6, 39]]
        save_index([{**c, "embedding": [1, 0]} for c in selected], self.index)
        question = next(q for q in json.loads(runner.GOLDEN_SET.read_text(encoding="utf-8")) if q["id"] == "Q25")
        self.golden.write_text(json.dumps([question]), encoding="utf-8")
        options["golden_set"] = self.golden
        result = pipeline.run_three("trial", link_references=True, **options)
        row = self.responses()[0]
        self.assertEqual(row["vector_chunks"][-1]["article"], "제6조")
        self.assertEqual(row["chunks"][-1]["article"], "제39조")
        self.assertEqual(row["chunks"][-1]["reference"]["vector_rank"], 6)
        docs = json.loads(row["messages"][1]["content"])["documents"]
        self.assertEqual(row["chunks"][:5], row["vector_chunks"])
        self.assertEqual(len(docs), 6)
        self.assertEqual(docs[-1]["text"], selected[-1]["text"])
        self.assertIn("reference_linking", row["timings_ms"]["retrieval"])
        diag = result["diagnostics"]["reference_linking"]
        self.assertEqual((diag["linked_count"], diag["paired_count"]), (3, 3))
        self.assertEqual((diag["before"], diag["after"]), (50, 100))
        self.assertEqual(diag["improved_ids"], ["Q25"])
        scores = result["summary"]["metrics"]
        self.assertEqual(scores["recall_at_5"]["mean"], 50)
        self.assertEqual(scores["context_recall"]["mean"], 100)
        self.assertEqual(result["summary"]["secondary_score"], (scores["evidence_quality"]["mean"] + 100) / 2)
        usage = result["diagnostics"]["context_usage"]
        self.assertEqual(usage["context_chunks"], {"count": 3, "mean": 6})
        self.assertEqual(usage["generation_input_tokens"], {"count": 3, "mean": 30})
        self.assertEqual(len(self.server.requests), 12)
        with self.assertRaisesRegex(ValueError, "link-references"):
            pipeline.run_three("trial", resume=True, **options)

    def test_bm25_pipeline_uses_only_metadata_and_resumes_with_same_method(self):
        options = self.prepare_pipeline()
        pages = metrics.load_pages()
        chunks = chunk_pages([{"source": src, "page": page, "text": text}
                              for (src, page), text in pages.items()])
        metadata = self.index / "bm25"
        metadata.mkdir()
        (metadata / "metadata.json").write_text(json.dumps(chunks), encoding="utf-8")
        question = next(q for q in json.loads(runner.GOLDEN_SET.read_text(encoding="utf-8")) if q["id"] == "Q21")
        self.golden.write_text(json.dumps([question]), encoding="utf-8")
        options.update(index_dir=metadata, golden_set=self.golden, link_references=True)
        with patch.dict(os.environ, {"EMBEDDING_BASE_URL": "", "EMBEDDING_MODEL": ""}):
            result = pipeline.run_three("trial", retriever="bm25", **options)
            self.assertEqual(result, pipeline.run_three("trial", retriever="bm25", resume=True, **options))
        row = self.responses()[0]
        self.assertEqual(row["initial_chunks"], row["chunks"][:5])
        self.assertEqual([call["stage"] for call in row["api_calls"]], ["llm_call"])
        self.assertIsNotNone(row["timings_ms"]["retrieval"]["bm25_search"])
        self.assertIsNone(row["timings_ms"]["retrieval"]["query_embedding"])
        self.assertIsNotNone(row["timings_ms"]["total"])
        self.assertEqual(len(self.server.requests), 9)
        settings = json.loads((self.output / "run_config.json").read_text(encoding="utf-8"))["settings"]
        self.assertEqual(settings["retriever"], "bm25")
        self.assertEqual(settings["bm25"]["k1"], 1.5)
        self.assertNotIn("embeddings_sha256", settings["index"])
        diag = result["diagnostics"]["reference_linking"]
        self.assertEqual((diag["before"], diag["after"]), (50, 100))
        with self.assertRaisesRegex(ValueError, "retriever"):
            pipeline.run_three("trial", resume=True, **options)
        with self.assertRaisesRegex(ValueError, "retriever"):
            pipeline.run("trial", resume=True, **options)

    def test_bm25_cannot_run_with_oracle_or_regrading(self):
        with self.assertRaisesRegex(ValueError, "retriever"):
            pipeline.run_three("trial", oracle=True, retriever="bm25", dry_run=True)
        with self.assertRaisesRegex(ValueError, "retriever"):
            pipeline.run("trial", regrade_from="previous", retriever="bm25", dry_run=True)

    def test_compare_preflight_five_configurations_and_resume(self):
        self.prepare_pipeline()
        url = os.environ["JUDGE_BASE_URL"]
        self.enterContext(patch.dict(os.environ, {
            "JUDGE_CROSS_CHECK": "majority", "SONNET_MODEL": "mock-sonnet", "HELIUM_MODEL": "mock-helium",
            "SONNET_BASE_URL": url, "HELIUM_BASE_URL": url,
        }))
        question = json.loads(runner.GOLDEN_SET.read_text(encoding="utf-8"))[2]
        self.golden.write_text(json.dumps([question]), encoding="utf-8")
        pages = metrics.load_pages()
        documents = [{"source": s, "page": p, "text": t} for (s, p), t in sorted(pages.items())]
        for strategy, folder in [("fixed", self.index), ("hierarchical", self.index / "deduplicated_ws")]:
            chunks = chunk_pages(documents, strategy=strategy)
            save_index([{**c, "embedding": [1, 0]} for c in chunks], folder)
        opts = dict(golden_set=self.golden, results_dir=self.results, index_dir=self.index)
        self.assertIsNone(compare.run(dry_run=True, **opts))
        with self.assertRaises(FileNotFoundError):
            compare.run(resume=True, **opts)
        self.assertFalse(self.server.requests)
        self.assertFalse(self.results.exists())

        # 모의 서버만 사용해 첫 구성의 1회차가 저장된 상태에서 전체 실행을 재개한다.
        pipeline.run("baseline", **opts)
        with self.assertRaises(FileExistsError):
            compare.run(**opts)
        result = compare.run(resume=True, **opts)
        self.assertEqual(len(result["experiments"]), 5)
        self.assertEqual(len(list(self.results.glob("*/report.json"))), 15)
        self.assertEqual(len(list(self.results.glob("*/aggregate.json"))), 5)
        self.assertEqual(json.loads((self.results / "comparison.json").read_text(encoding="utf-8")), result)
        self.assertEqual(list(result["experiments"]), [
            "baseline", "hierarchical", "hierarchical_refs", "bm25_refs", "hybrid_refs",
        ])
        reports = {name: json.loads((self.results / name / "report.json").read_text(encoding="utf-8"))
                   for name in result["experiments"]}
        for name, report in reports.items():
            self.assertEqual("reference_linking" in report["settings"], name.endswith("_refs"))
        settings = reports["hybrid_refs"]["settings"]
        self.assertEqual(settings["retriever"], "hybrid")
        self.assertEqual(settings["fusion"]["k"], 60)
        self.assertEqual(settings["embedding_model"], "mock-embedding")
        self.assertEqual(settings["bm25"]["k1"], 1.5)
        row = json.loads((self.results / "hybrid_refs" / "responses.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(row["initial_chunks"], row["chunks"][:5])
        self.assertTrue(all("fusion" in chunk for chunk in row["chunks"]))
        self.assertIn("rrf", row["timings_ms"]["retrieval"])
        self.assertEqual(sum("input" in req for req in self.server.requests), 12)
        self.assertEqual(len(self.server.requests), 12 + 15 * 3)
        self.assertEqual(compare.run(resume=True, **opts), result)
        self.assertEqual(len(self.server.requests), 12 + 15 * 3)
        with patch.dict(os.environ, {"JUDGE_MODEL": "changed"}), self.assertRaises(ValueError):
            compare.run(resume=True, **opts)

    def test_cli_preserves_vector_only_and_skips_retrieval_for_diagnostics(self):
        for options in (
            ["--retriever", "vector", "--no-link-references"],
            ["--oracle"],
            ["--regrade-from", "original"],
        ):
            argv = ["evaluation.pipeline", "--run", "trial", "--dry-run", *options]
            with self.subTest(options=options), patch("sys.argv", argv), patch("evaluation.pipeline.run") as run:
                pipeline.main()
                self.assertEqual(run.call_args.kwargs["retriever"], "vector")
                self.assertFalse(run.call_args.kwargs["link_references"])

    def test_repeat_cli_preview_and_name_collision(self):
        argv = ["evaluation.pipeline", "--run", "trial", "--repeat", "3", "--dry-run"]
        with patch("sys.argv", argv), patch("evaluation.pipeline.run_three") as execute:
            pipeline.main()
            execute.assert_called_once_with(
                "trial", oracle=False, index_dir=runner.INDEX_DIR, resume=False, limit=None, dry_run=True,
                link_references=True, retriever="hybrid", golden_set=runner.GOLDEN_SET,
            )
        with patch("sys.argv", argv + ["--golden-set", str(self.golden)]), patch(
            "evaluation.pipeline.run_three"
        ) as execute:
            pipeline.main()
            self.assertEqual(execute.call_args.kwargs["golden_set"], self.golden)
        options = self.prepare_pipeline()
        pipeline.run_three("trial", dry_run=True, **options)
        self.assertFalse(self.results.exists())
        (self.results / "trial_3").mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            pipeline.run_three("trial", **options)
        with self.assertRaises(FileNotFoundError):
            pipeline.run_three("trial", resume=True, **options)
        self.assertFalse(self.server.requests)

    def test_repeat_resume_after_second_run_error_and_aggregate(self):
        options = self.prepare_pipeline()
        self.golden.write_text(json.dumps([
            json.loads(runner.GOLDEN_SET.read_text(encoding="utf-8"))[0]
        ]), encoding="utf-8")
        options["golden_set"] = self.golden
        # 1회차 완료 후 2회차의 정답 조건 채점만 실패한다.
        self.server.statuses = [200] * 7 + [503] * 3
        with self.assertRaisesRegex(RuntimeError, "trial_2"):
            pipeline.run_three("trial", **options)
        self.assertEqual(len(self.server.requests), 10)
        self.assertFalse((self.results / "trial_3").exists())
        path = self.output / "aggregate.json"
        self.assertFalse(path.exists())
        with patch.dict(os.environ, {"LLM_MODEL": "other"}), self.assertRaises(ValueError):
            pipeline.run_three("trial", resume=True, **options)
        self.assertEqual(len(self.server.requests), 10)
        result = pipeline.run_three("trial", resume=True, **options)
        self.assertEqual(result["runs"], ["trial", "trial_2", "trial_3"])
        self.assertEqual(result["diagnostics"]["unanimity_rate"]["percent"], 100)
        self.assertEqual(result["summary"]["correct"], 1)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), result)
        stale_report = self.output / "report.json"
        stale_report.write_text('{"status":"incomplete"}', encoding="utf-8")
        self.assertEqual(pipeline.run_three("trial", resume=True, **options), result)
        self.assertEqual(json.loads(stale_report.read_text(encoding="utf-8"))["status"], "completed")
        self.assertEqual(len(self.server.requests), 15)
        self.assertEqual(sum(r["model"] == "mock-llm" for r in self.server.requests), 3)

    def test_repeat_limits_each_run_and_defers_aggregation(self):
        options = self.prepare_pipeline()
        self.assertIsNone(pipeline.run_three("trial", limit=1, **options))
        self.assertEqual(len(self.server.requests), 12)
        for name in ("trial", "trial_2", "trial_3"):
            self.assertTrue((self.results / name / "report.json").is_file())
        self.assertFalse((self.output / "aggregate.json").exists())

    def test_pipeline_timeout_and_review_do_not_trigger_paid_retries(self):
        self.assertEqual(pipeline._next_step({"status": "timeout"}, {}), "faithfulness")
        review = {
            "faithfulness": {"status": "completed", "passed": True, "unsupported_claims": []},
            "correctness": {"status": "needs_review"}, "verdict": None,
        }
        self.assertEqual(pipeline._next_step({"status": "completed"}, review), "metrics")
        review["metrics"] = {"status": "pending"}
        self.assertIsNone(pipeline._next_step({"status": "completed"}, review))
