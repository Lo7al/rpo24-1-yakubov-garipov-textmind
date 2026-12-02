import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import pymupdf
from fastapi.testclient import TestClient

from backend.llm import ModelUnavailable, NO_ANSWER, Ollama
from backend.main import app


def example_pdf(pages=2, with_text=True):
    with pymupdf.open() as pdf:
        for index in range(pages):
            page = pdf.new_page()
            if with_text:
                page.insert_text((60, 65), "Opening hours: Tuesday." if index == 0 else "Books are issued on Wednesday.")
        return pdf.tobytes()


class ProjectTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.environment = patch.dict("os.environ", {"TEXTMIND_DB": str(Path(self.folder.name) / "state.sqlite3")})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.calls = []
        self.client = TestClient(app, base_url="http://localhost")
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)
        model = app.state.model
        self.mock = patch.object(model, "request", side_effect=self.fake_ollama)
        self.mock.start()
        self.addCleanup(self.mock.stop)

    async def fake_ollama(self, path, payload):
        if path == "/api/embed":
            self.assertEqual(payload["model"], "bge-m3")
            if payload["input"][0] == "An unrelated subject":
                return {"embeddings": [[0.0, 1.0] + [0.0] * 1022 for _ in payload["input"]]}
            return {"embeddings": [[1.0] + [0.0] * 1023 for _ in payload["input"]]}
        self.assertEqual(payload["model"], "qwen2.5:3b")
        request = json.loads(payload["messages"][-1]["content"])
        self.calls.append(request)
        question = request["question"]
        if question == "Unanswerable":
            quotes = []
        elif question == "Invented":
            quotes = [{"fragment": 0, "text": "Books go to the moon."}]
        elif question == "Retry retrieval" and "Пример:" not in payload["messages"][0]["content"]:
            quotes = []
        else:
            hit = next(item for item in request["fragments"] if "Wednesday" in item["text"])
            quotes = [{"fragment": hit["id"], "text": hit["text"]}]
        return {"message": {"content": json.dumps({"quotes": quotes})}}

    def upload(self):
        response = self.client.post("/api/documents", files={"file": ("sample.pdf", example_pdf())})
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["pages"], 2)
        self.assertIn("HttpOnly", response.headers["Set-Cookie"])
        return response.json()["id"]

    def test_questions_are_grounded_and_use_previous_turns(self):
        doc_id = self.upload()
        for question in ("When are books issued?", "On what day?", "What is issued then?"):
            result = self.client.post(f"/api/documents/{doc_id}/questions", json={"question": question})
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(result.json()["citations"], [
                {"text": "Books are issued on Wednesday.", "page": 2, "paragraph": 1},
            ])
        self.assertEqual(len(self.calls[-1]["history"]), 2)
        retried = self.client.post(f"/api/documents/{doc_id}/questions", json={"question": "Retry retrieval"})
        self.assertEqual(retried.json()["citations"][0]["page"], 2)
        self.assertEqual([item["question"] for item in self.calls[-2:]], ["Retry retrieval", "Retry retrieval"])
        unrelated = self.client.post(f"/api/documents/{doc_id}/questions", json={"question": "An unrelated subject"})
        self.assertEqual(unrelated.json()["answer"], NO_ANSWER)
        self.assertEqual(self.calls[-1]["question"], "Retry retrieval")
        for question in ("Unanswerable", "Invented"):
            result = self.client.post(f"/api/documents/{doc_id}/questions", json={"question": question})
            self.assertEqual(result.json()["answer"], NO_ANSWER)
        self.assertIn("Books are issued", self.client.get(f"/documents/{doc_id}/text").text)
        with pymupdf.open(stream=self.client.get(f"/documents/{doc_id}/source").content) as source:
            self.assertIn("Wednesday", source[1].get_text())

    def test_session_isolation_and_expiry_delete_all_rows(self):
        doc_id = self.upload()
        self.client.post(f"/api/documents/{doc_id}/questions", json={"question": "When?"})
        other = TestClient(app, base_url="http://localhost")
        self.assertEqual(other.get(f"/api/documents/{doc_id}").status_code, 404)
        self.assertEqual(other.get(f"/documents/{doc_id}/source").status_code, 404)
        store = app.state.store
        with store.connection() as db:
            db.execute("UPDATE documents SET expires_at=?", (time.time() - 1,))
        self.assertEqual(self.client.get(f"/api/documents/{doc_id}").status_code, 404)
        store.purge()
        with store.connection() as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM documents").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM turns").fetchone()[0], 0)

    def test_bad_files_and_model_unavailable(self):
        for filename, payload, expected in (
            ("file.txt", b"test", 415),
            ("file.pdf", b"test", 422),
            ("file.docx", b"test", 422),
            ("scan.pdf", example_pdf(1, False), 422),
            ("long.pdf", example_pdf(101), 422),
        ):
            result = self.client.post("/api/documents", files={"file": (filename, payload)})
            self.assertEqual(result.status_code, expected, result.text)
        doc_id = self.upload()
        with patch.object(Ollama, "chat", side_effect=TimeoutError):
            result = self.client.post(
                f"/documents/{doc_id}/ask", data={"question": "Когда?"}, headers={"HX-Request": "true"},
            )
        self.assertIn("Повторить", result.text)
        self.assertIn("Когда?", result.text)
        self.assertEqual(self.client.delete(f"/api/documents/{doc_id}").status_code, 204)
        self.assertEqual(self.client.get(f"/documents/{doc_id}").status_code, 404)


class OllamaProtocolTest(unittest.IsolatedAsyncioTestCase):
    async def test_real_request_shape_and_network_failure(self):
        model = Ollama()
        await model.client.aclose()
        hits = []

        def fake_server(request):
            hits.append((request.url.path, json.loads(request.content)))
            if request.url.path == "/api/chat":
                return httpx.Response(200, json={"message": {"content": "Да"}})
            return httpx.Response(503, json={"error": "unavailable"})

        async with httpx.AsyncClient(base_url="http://localhost:11434", transport=httpx.MockTransport(fake_server)) as client:
            model.client = client
            self.assertEqual(await model.chat("Ты работаешь?", "Ответь одним словом."), "Да")
            with self.assertRaises(ModelUnavailable):
                await model.embed(["текст"])
        self.assertEqual(hits[0][1]["model"], "qwen2.5:3b")
        self.assertEqual(hits[1][1]["model"], "bge-m3")
