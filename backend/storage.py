import json
import logging
import os
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np

from backend.extract import Fragment, Source


LOG = logging.getLogger(__name__)
RETENTION = 24 * 60 * 60 - 60


class DocumentMissing(Exception):
    pass


class ConcurrentQuestion(Exception):
    pass


class Store:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or os.getenv("TEXTMIND_DB", "data/textmind.sqlite3"))

    @contextmanager
    def connection(self):
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA secure_delete=ON")
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, owner TEXT NOT NULL, filename TEXT NOT NULL,
                    pages INTEGER NOT NULL, expires_at REAL NOT NULL,
                    pdf BLOB NOT NULL, fragments TEXT NOT NULL, vectors BLOB NOT NULL
                );
                CREATE INDEX IF NOT EXISTS documents_expiry ON documents(expires_at);
                CREATE TABLE IF NOT EXISTS turns (
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    number INTEGER NOT NULL, question TEXT NOT NULL,
                    answer TEXT NOT NULL, citations TEXT NOT NULL,
                    PRIMARY KEY (document_id, number)
                );
            """)
        self.purge()

    def purge(self):
        with self.connection() as db:
            count = db.execute("DELETE FROM documents WHERE expires_at <= ?", (time.time(),)).rowcount
        if count:
            LOG.info("Expired documents removed: %d", count)

    def add(self, doc_id: str, owner: str, filename: str, source: Source, vectors: np.ndarray, started: float):
        expires = started + RETENTION
        with self.connection() as db:
            db.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    doc_id, owner, filename, source.pages, expires, source.pdf,
                    json.dumps([asdict(item) for item in source.fragments], ensure_ascii=False),
                    vectors.astype("<f4", copy=False).tobytes(),
                ),
            )
        return expires

    def document(self, db, doc_id, owner, columns):
        row = db.execute(
            f"SELECT {columns} FROM documents WHERE id=? AND owner=? AND expires_at>?",
            (doc_id, owner, time.time()),
        ).fetchone()
        if row is None:
            raise DocumentMissing
        return row

    def metadata(self, doc_id: str, owner: str) -> dict:
        with self.connection() as db:
            row = self.document(db, doc_id, owner, "id, filename, pages, expires_at")
            return dict(row)

    def source(self, doc_id: str, owner: str) -> bytes:
        with self.connection() as db:
            return self.document(db, doc_id, owner, "pdf")["pdf"]

    def fragments(self, doc_id: str, owner: str) -> list[Fragment]:
        with self.connection() as db:
            row = self.document(db, doc_id, owner, "fragments")
            return [Fragment(**item) for item in json.loads(row["fragments"])]

    def turns(self, doc_id: str, owner: str) -> list[dict]:
        with self.connection() as db:
            self.document(db, doc_id, owner, "id")
            return self.get_turns(db, doc_id)

    @staticmethod
    def get_turns(db, doc_id):
        return [
            {"question": row[0], "answer": row[1], "citations": json.loads(row[2])}
            for row in db.execute(
                "SELECT question, answer, citations FROM turns WHERE document_id=? ORDER BY number", (doc_id,),
            )
        ]

    def context(self, doc_id: str, owner: str):
        with self.connection() as db:
            db.execute("BEGIN")
            row = self.document(db, doc_id, owner, "fragments, vectors")
            fragments = [Fragment(**item) for item in json.loads(row["fragments"])]
            vectors = np.frombuffer(row["vectors"], dtype="<f4").reshape(len(fragments), -1)
            return fragments, vectors, self.get_turns(db, doc_id)

    def append(self, doc_id: str, owner: str, turn: dict, expected: int):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            self.document(db, doc_id, owner, "id")
            count = db.execute("SELECT COUNT(*) FROM turns WHERE document_id=?", (doc_id,)).fetchone()[0]
            if count != expected:
                raise ConcurrentQuestion
            db.execute("INSERT INTO turns VALUES (?, ?, ?, ?, ?)", (
                doc_id, expected + 1, turn["question"], turn["answer"],
                json.dumps(turn["citations"], ensure_ascii=False),
            ))

    def delete(self, doc_id: str, owner: str):
        with self.connection() as db:
            removed = db.execute("DELETE FROM documents WHERE id=? AND owner=?", (doc_id, owner)).rowcount
            if not removed:
                raise DocumentMissing
