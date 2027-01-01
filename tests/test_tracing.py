import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx2
import numpy as np
from fastapi.testclient import TestClient
from openai import AuthenticationError

from app.chunker import chunk_pages
from app.config import INDEX_DIR, INDEX_ROOT
from app.hybrid import HybridIndex
from app.ingest import ingest
from app.main import app
from app.rag import ask, main
from app.vector_store import load_index
from tests.mock_chat import chat_response


class TracingTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        for name in ("RAG_INDEX_DIR", "RAG_RETRIEVER", "LINK_REFERENCES"):
            os.environ.pop(name, None)
        self.enterContext(patch("app.main.load_dotenv"))
        self.enterContext(patch.dict(os.environ, {
            "API_KEY": "secret-for-test",
            "EMBEDDING_BASE_URL": "https://embedding.invalid/v1",
            "LLM_BASE_URL": "https://generator.invalid/v1",
            "EMBEDDING_MODEL": "test-embedding",
            "LLM_MODEL": "test-generator",
        }))
        self.requests = []
        self.failures = []
        self.citation_ids = [1]
        self.pages = [{"source": "test.pdf", "page": 3, "text": "가나다라마바사"}]
        chunks = chunk_pages(self.pages, chunk_size=5, chunk_overlap=1)
        self.index = (np.array([[0, 1], [1, 0]], dtype=np.float32), chunks)

        # 실제 SDK의 직렬화, 응답 파싱, 재시도 콜백을 거치되 네트워크는 사용하지 않는다.
        def offline_send(client, request, **kwargs):
            return self.respond(request)

        self.enterContext(patch.object(httpx2.HTTPTransport, "handle_request", offline_send))
        for module in ("embedder", "generator"):
            self.enterContext(patch(f"app.{module}.load_dotenv"))

    def respond(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        if self.failures and self.failures[0][0] == body["model"]:
            _, status = self.failures.pop(0)
            return httpx2.Response(status, headers={"retry-after-ms": "1"}, json={
                "error": {"message": "secret-for-test", "type": "test"},
            })
        if "input" in body:
            return httpx2.Response(200, json={
                "model": body["model"],
                "object": "list",
                "data": [
                    {"object": "embedding", "index": i, "embedding": [1.0, 0.0]}
                    for i in range(len(body["input"]))
                ],
                "usage": {"prompt_tokens": 7, "total_tokens": 7},
            })
        answer = {"answerable": True, "answer": "답변", "citation_ids": self.citation_ids}
        return chat_response(json.dumps(answer), {
            "prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40,
            "completion_tokens_details": {"reasoning_tokens": 3},
        })

    def test_trace_matches_real_inputs_and_public_response(self):
        trace = {}
        answer = ask("질문", index=self.index, trace=trace)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(trace["messages"], self.requests[1]["messages"])
        documents = json.loads(trace["messages"][1]["content"])["documents"]
        self.assertEqual(documents, [
            {"id": c["rank"], "text": c["text"]} for c in trace["chunks"]
        ])
        first = trace["chunks"][0]
        self.assertEqual((first["rank"], first["start"], first["end"]), (1, 4, 7))
        self.assertEqual(first["score"], 1.0)
        self.assertEqual(first["chunk_id"], answer["citations"][0]["chunk_id"])
        self.assertEqual(trace["response"], answer)
        self.assertNotIn("secret-for-test", json.dumps(trace, allow_nan=False))
        self.assertNotIn("rank", self.index[1][1])

        embedding, generation = trace["api_calls"]
        self.assertEqual(generation["finish_reason"], "stop")
        self.assertTrue(self.requests[1]["response_format"]["json_schema"]["strict"])
        self.assertEqual(embedding["usage"]["input_tokens"], 7)
        self.assertIsNone(embedding["usage"]["output_tokens"])
        self.assertEqual(generation["usage"], {
            "input_tokens": 30, "output_tokens": 10, "reasoning_tokens": 3, "total_tokens": 40,
        })
        self.assertEqual(generation["attempts"], 1)
        times = trace["timings_ms"]
        self.assertIsNone(times["index_load"])
        for group in ("retrieval", "generation"):
            for duration in times[group].values():
                self.assertGreaterEqual(duration, 0)
                self.assertLessEqual(duration, times[group]["total"])
        self.assertGreaterEqual(
            times["total"], times["retrieval"]["total"] + times["generation"]["total"]
        )

        self.assertEqual(answer, ask("질문", index=self.index))
        with (patch.dict(os.environ, {"LINK_REFERENCES": "0", "RAG_RETRIEVER": "vector"}),
              patch("app.retriever.load_index", return_value=self.index), TestClient(app) as client):
            response = client.post("/ask", json={"question": "질문"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), answer)
        self.assertEqual(set(answer), {"answerable", "answer", "citations"})
        self.assertEqual(self.requests[:2], self.requests[2:4])
        self.assertEqual(self.requests[:2], self.requests[4:])

    def test_server_requires_manual_ingest_for_an_empty_index(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"RAG_INDEX_DIR": directory}):
            with self.assertRaisesRegex(RuntimeError, "docker compose run --rm ingest"):
                with TestClient(app):
                    self.fail("인덱스 없이 서버가 시작됐습니다.")
            self.assertEqual(list(Path(directory).iterdir()), [])
            self.assertEqual(self.requests, [])

    def test_server_uses_linked_article_for_generation_and_citation(self):
        texts = ["제1조(적용) 제6조에 따른다."] + [f"제{i}조(제목) 본문" for i in range(2, 7)]
        chunks = chunk_pages([{"source": "test.pdf", "page": 1, "text": "\n".join(texts)}])
        index = (np.array([[1, 0]] * 6, dtype=np.float32), chunks)
        self.citation_ids = [6]
        with (
            patch("app.retriever.load_index", return_value=index) as load,
            TestClient(app) as client,
        ):
            self.assertIsInstance(app.state.index, HybridIndex)
            self.assertTrue(app.state.link_references)
            response = client.post("/ask", json={"question": "질문"})
        self.assertEqual(INDEX_DIR, INDEX_ROOT / "deduplicated_ws")
        load.assert_called_once_with(INDEX_DIR)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(response.json()["citations"][0]["chunk_id"], chunks[5]["chunk_id"])
        docs = json.loads(self.requests[1]["messages"][1]["content"])["documents"]
        self.assertEqual([d["text"] for d in docs], texts)
        trace = {}
        with patch("app.retriever.load_index", return_value=index):
            direct = ask("질문", trace=trace)
        self.assertEqual(self.requests[:2], self.requests[2:])
        self.assertEqual(direct, response.json())
        self.assertEqual(len(trace["initial_chunks"]), 5)
        self.assertEqual(len(trace["chunks"]), 6)
        self.assertIn("rrf", trace["timings_ms"]["retrieval"])

    def test_default_ingest_keeps_fixed_index_separate(self):
        pages = [{"source": "a.pdf", "page": 1, "text": "제1조(시작) 본문"}]
        with (TemporaryDirectory() as directory, redirect_stdout(StringIO()),
              patch("app.ingest.load_pdf", return_value=pages)):
            raw = Path(directory)
            (raw / "a.pdf").touch()
            root = raw / "index"
            with patch.dict("app.ingest.INDEX_DIRS", {"fixed": root, "hierarchical": root / "deduplicated_ws"}):
                ingest(raw, strategy="fixed")
                original = (root / "metadata.json").read_bytes()
                ingest(raw)
            self.assertEqual((root / "metadata.json").read_bytes(), original)
            self.assertEqual(load_index(root / "deduplicated_ws")[1][0]["article"], "제1조")

    def test_server_never_returns_partial_generation(self):
        respond = self.respond

        def truncate(request):
            if "input" in json.loads(request.content):
                return respond(request)
            return chat_response('{"answerable":true,"answer":"일부', finish_reason="length")

        with (patch.dict(os.environ, {"LINK_REFERENCES": "0"}),
              patch.object(self, "respond", side_effect=truncate),
              patch("app.retriever.load_index", return_value=self.index), TestClient(app) as client):
            response = client.post("/ask", json={"question": "질문"})
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("일부", response.text)

    def test_retries_and_invalid_citations(self):
        self.failures = [("test-embedding", 429)]
        self.citation_ids = [9]
        trace = {}
        answer = ask("질문", index=self.index, trace=trace)
        call = trace["api_calls"][0]
        self.assertEqual((call["attempts"], call["retries"]), (2, 1))
        self.assertEqual(len(call["attempts_ms"]), 2)
        self.assertLessEqual(sum(call["attempts_ms"]), call["elapsed_ms"])
        self.assertEqual(call["retry_events"][0]["status_code"], 429)
        self.assertGreaterEqual(call["retry_wait_ms"], 0)
        self.assertTrue(trace["model_output"]["answerable"])
        self.assertFalse(answer["answerable"])
        self.assertEqual(trace["response"]["citations"], [])

    def test_failure_keeps_completed_stages_only(self):
        trace = {}
        for model, stage in [("test-generator", "generation.llm_call"),
                             ("test-embedding", "retrieval.query_embedding")]:
            self.failures = [(model, 401)]
            with self.assertRaises(AuthenticationError):
                ask("질문", index=self.index, trace=trace)
            self.assertEqual(trace["error"]["stage"], stage)
            self.assertEqual(trace["error"]["status_code"], 401)
            self.assertNotIn("secret-for-test", json.dumps(trace))
            self.assertIsNone(trace["response"])
            self.assertIsNone(trace["timings_ms"]["generation"]["postprocessing"])
            self.assertIsNotNone(trace["timings_ms"]["total"])
            self.assertEqual(bool(trace["chunks"]), model == "test-generator")
            self.assertEqual(bool(trace["messages"]), model == "test-generator")

    def test_trace_cli_preserves_failure(self):
        self.failures = [("test-generator", 401)]
        with (
            patch("sys.argv", ["app.rag", "질문", "--trace", "--no-link-references", "--retriever", "vector"]),
            patch("app.retriever.load_index", return_value=self.index),
            redirect_stdout(StringIO()) as output,
            self.assertRaises(SystemExit),
        ):
            main()
        trace = json.loads(output.getvalue())
        self.assertEqual(trace["error"]["stage"], "generation.llm_call")
        self.assertIsNone(trace["response"])
        self.assertNotIn("secret-for-test", output.getvalue())

    def test_legacy_index(self):
        vectors, _ = self.index
        chunks = chunk_pages([{**self.pages[0], "text": "가" * 505}])
        for chunk in chunks:
            del chunk["start"], chunk["end"]
        trace = {}
        with patch("app.retriever.load_index", return_value=(vectors, chunks)):
            ask("질문", trace=trace)
        self.assertIsNotNone(trace["timings_ms"]["index_load"])
        self.assertEqual(trace["chunks"][0]["start"], 400)
        self.assertEqual(trace["chunks"][0]["end"], 505)

    def test_ingestion_records_each_batch(self):
        pages = [{**self.pages[0], "page": i, "text": f"문서 {i}"} for i in range(1, 102)]
        with (
            TemporaryDirectory() as folder,
            patch("app.ingest.load_pdf", return_value=pages),
            redirect_stdout(StringIO()),
        ):
            raw = Path(folder)
            (raw / "test.pdf").touch()
            ingest(raw, raw / "index")
            trace = json.loads((raw / "index" / "ingest.json").read_text(encoding="utf-8"))
            _, chunks = load_index(raw / "index")
        self.assertEqual(len(chunks), trace["chunk_count"])
        self.assertEqual(trace["dimensions"], 2)
        self.assertEqual([c["input_count"] for c in trace["api_calls"]], [100, 1])
        self.assertNotIn("secret-for-test", json.dumps(trace))
        self.assertEqual(set(trace["timings_ms"]), {
            "pdf_extraction", "preprocessing", "chunking", "document_embedding",
            "index_save", "index_verify", "total",
        })

    def test_deduplicate_before_embedding_and_reuse_first_vector_offline(self):
        pages = [{"source": "test.pdf", "page": i, "text": "제1조(목적) 내용"} for i in (1, 2)]
        with (
            TemporaryDirectory() as folder,
            patch("app.ingest.load_pdf", return_value=pages),
            redirect_stdout(StringIO()),
        ):
            raw = Path(folder)
            (raw / "test.pdf").touch()
            ingest(raw, raw / "old", strategy="hierarchical_raw")
            ingest(raw, raw / "new")
            self.assertEqual([len(r["input"]) for r in self.requests], [2, 1])
            offline = raw / "offline"
            ingest(raw, offline, reuse_index=raw / "old")
            config = json.loads((offline / "ingest.json").read_text(encoding="utf-8"))
            self.assertEqual(config["duplicates_removed"], 1)
            self.assertEqual(config["api_calls"], [])
            self.assertEqual(config["embedding_model"], "test-embedding")
            self.assertEqual(load_index(offline)[1], load_index(raw / "new")[1])
            self.assertEqual(len(load_index(raw / "old")[1]), 2)
            pages[1]["text"] += " 변경"
            with self.assertRaisesRegex(ValueError, "동일 본문"):
                ingest(raw, offline, reuse_index=raw / "old")
            self.assertEqual(len(self.requests), 2)

    def test_hierarchical_ingest_and_ask(self):
        pages = [
            {"source": "test.pdf", "page": 1, "text": "제1조(지원) ① 지원 대상은"},
            {"source": "test.pdf", "page": 2, "text": "소속 연구자다."},
        ]
        with (
            TemporaryDirectory() as folder,
            patch("app.ingest.load_pdf", return_value=pages),
            redirect_stdout(StringIO()),
        ):
            raw = Path(folder)
            (raw / "test.pdf").touch()
            directory = raw / "hierarchical"
            ingest(raw, directory, dry_run=True)
            self.assertFalse(directory.exists())
            self.assertFalse(self.requests)
            ingest(raw, directory)
            config = json.loads((directory / "ingest.json").read_text(encoding="utf-8"))
            self.assertEqual(config["chunk_strategy"], "hierarchical")
            self.assertEqual(config["chunk_levels"], {"article": 1})
            index = load_index(directory)
            with patch("app.retriever.load_index", return_value=index), TestClient(app) as client:
                result = client.post("/ask", json={"question": "대상은 누구인가?"})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json()["citations"][0]["pages"], [1, 2])
            docs = json.loads(self.requests[-1]["messages"][1]["content"])["documents"]
            self.assertEqual(self.requests[0]["input"], [docs[0]["text"]])
