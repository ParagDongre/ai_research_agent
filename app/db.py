"""SQLite holds session metadata and reports; ChromaDB holds vectors."""
import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from app.config import settings


class Database:
    def __init__(self, path=None):
        self.path = path or f"{settings.data_dir}/app.db"
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, objective TEXT NOT NULL, "
                       "status TEXT NOT NULL, report TEXT DEFAULT '', sources TEXT DEFAULT '[]', "
                       "created TEXT DEFAULT CURRENT_TIMESTAMP)")

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def create(self, objective):
        session_id = uuid.uuid4().hex
        with self._connect() as db:
            db.execute("INSERT INTO sessions (id, objective, status) VALUES (?, ?, 'running')",
                       (session_id, objective))
        return session_id

    def finish(self, session_id, status, report, sources):
        with self._connect() as db:
            db.execute("UPDATE sessions SET status=?, report=?, sources=? WHERE id=?",
                       (status, report, json.dumps(sources), session_id))

    def mark_interrupted(self):
        """At server start nothing can still be running (single-process app)."""
        with self._connect() as db:
            return db.execute("UPDATE sessions SET status='interrupted' WHERE status='running'").rowcount

    def get(self, session_id):
        with self._connect() as db:
            row = db.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        return {**dict(row), "sources": json.loads(row["sources"])} if row else None

    def list(self, limit=20):
        with self._connect() as db:
            rows = db.execute("SELECT id, objective, status, created FROM sessions "
                              "ORDER BY created DESC, rowid DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
