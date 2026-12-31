import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from evaluation import review, runner


class ReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.original = runner.GOLDEN_SET.read_bytes()
        cls.app = review.create_app(review_dir=cls.folder)
        cls.client = cls.enterClassContext(TestClient(cls.app, base_url="http://127.0.0.1:8765"))
        cls.data = cls.client.get("/api/review").json()

    def test_blind_review_and_all_spans(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/static/review.js").status_code, 200)
        self.assertEqual(len(self.data["questions"]), 30)
        self.assertEqual(self.data["reviews"], {})
        for q in self.data["questions"]:
            self.assertTrue({"response", "verdict", "correctness", "messages"}.isdisjoint(q))
            for e in q["evidence"]:
                for alt in e["alternatives"]:
                    for span in alt["spans"]:
                        text = self.data["documents"][e["source"]][str(span["page"])]
                        self.assertEqual(text[span["start"]:span["end"]], span["text"])

    def test_pdf_allowlist_and_host(self):
        for source in self.data["documents"]:
            res = self.client.get("/pdf/" + source, headers={"Range": "bytes=0-3"})
            self.assertEqual(res.status_code, 206)
            self.assertEqual(res.content, b"%PDF")
        for path in ("/pdf/.env", "/results/baseline/responses.jsonl", "/static/../review.py"):
            self.assertEqual(self.client.get(path).status_code, 404)
        self.assertEqual(self.client.get("/", headers={"host": "other.example"}).status_code, 400)

    def test_save_restart_export_conflicts_and_version_isolation(self):
        payload = {
            "status": "revise", "note": "예외 조건\n확인 필요",
            "version": self.data["version"], "revision": 0,
        }
        url = "/api/review/Q01"
        res = self.client.put(url, json=payload)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["revision"], 1)
        self.assertEqual(self.client.put(url, json=payload).status_code, 409)
        with TestClient(review.create_app(review_dir=self.folder), base_url="http://localhost") as client:
            self.assertEqual(client.get("/api/review").json()["reviews"]["Q01"], res.json())
            self.assertEqual(client.get("/api/export").json()["reviews"]["Q01"], res.json())
        changed = self.folder / "modified.json"
        rows = json.loads(self.original)
        rows[0]["question"] += " (수정)"
        changed.write_text(json.dumps(rows), encoding="utf-8")
        with TestClient(review.create_app(changed, review_dir=self.folder), base_url="http://localhost") as client:
            self.assertEqual(client.get("/api/review").json()["reviews"], {})
            self.assertEqual(client.put(url, json=payload).status_code, 409)
        self.assertEqual(runner.GOLDEN_SET.read_bytes(), self.original)

    def test_invalid_writes(self):
        payload = {"status": "hold", "note": "", "version": self.data["version"], "revision": 0}
        url = "/api/review/Q05"
        self.assertEqual(self.client.put("/api/review/Q99", json=payload).status_code, 404)
        self.assertEqual(self.client.put(url, json=payload | {"status": "correct"}).status_code, 422)
        res = self.client.put(url, json=payload, headers={"Origin": "https://other.example"})
        self.assertEqual(res.status_code, 403)
        self.assertNotIn("Q05", self.client.get("/api/export").json()["reviews"])
