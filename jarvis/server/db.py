"""SQLite persistence for JARVIS threads, messages, settings, and coding sessions."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from jarvis.server.config import DEFAULT_USER_SETTINGS

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS threads (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    model_id TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL REFERENCES threads(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    reasoning TEXT NOT NULL DEFAULT '',
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    images_json TEXT NOT NULL DEFAULT '[]',
    meta_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_thread_time
    ON messages(thread_id, created_at);

CREATE TABLE IF NOT EXISTS coding_sessions (
    id TEXT PRIMARY KEY,
    opencode_session_id TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    project_dir TEXT NOT NULL,
    model_id TEXT NOT NULL,
    thread_id TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""


class JarvisDB:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    # --- settings -------------------------------------------------------------

    def get_settings(self) -> dict[str, Any]:
        result = dict(DEFAULT_USER_SETTINGS)
        with self._connect() as conn:
            for row in conn.execute("SELECT key, value FROM settings"):
                try:
                    result[row["key"]] = json.loads(row["value"])
                except json.JSONDecodeError:
                    result[row["key"]] = row["value"]
        return result

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        allowed = set(DEFAULT_USER_SETTINGS.keys())
        with self._connect() as conn:
            for key, value in patch.items():
                if key not in allowed:
                    continue
                if value is None:
                    conn.execute("DELETE FROM settings WHERE key = ?", (key,))
                    continue
                conn.execute(
                    "INSERT INTO settings (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, json.dumps(value)),
                )
        return self.get_settings()

    # --- threads --------------------------------------------------------------

    def list_threads(self, limit: int = 80) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT t.*, (SELECT COUNT(*) FROM messages m WHERE m.thread_id = t.id) AS message_count "
                "FROM threads t ORDER BY t.updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_thread(self, thread_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM threads WHERE id = ?", (thread_id,)).fetchone()
            return dict(row) if row else None

    def create_thread(self, title: str = "New Session", model_id: str | None = None) -> dict[str, Any]:
        settings = self.get_settings()
        chosen_model = model_id or str(settings["default_model"])
        now = time.time()
        thread_id = uuid.uuid4().hex[:12]
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO threads (id, title, model_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (thread_id, title, chosen_model, now, now),
            )
        return {
            "id": thread_id,
            "title": title,
            "model_id": chosen_model,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
        }

    def update_thread(
        self,
        thread_id: str,
        *,
        title: str | None = None,
        model_id: str | None = None,
    ) -> dict[str, Any] | None:
        existing = self.get_thread(thread_id)
        if not existing:
            return None
        new_title = title if title is not None else existing["title"]
        new_model = model_id if model_id is not None else existing["model_id"]
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "UPDATE threads SET title = ?, model_id = ?, updated_at = ? WHERE id = ?",
                (new_title, new_model, now, thread_id),
            )
        return self.get_thread(thread_id)

    def delete_thread(self, thread_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM threads WHERE id = ?", (thread_id,))
            return cur.rowcount > 0

    # --- messages -------------------------------------------------------------

    def list_messages(self, thread_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE thread_id = ? ORDER BY created_at ASC",
                (thread_id,),
            ).fetchall()
            return [self._decode_message(dict(r)) for r in rows]

    def add_message(
        self,
        thread_id: str,
        role: str,
        content: str = "",
        *,
        reasoning: str = "",
        tool_calls: list[dict[str, Any]] | None = None,
        images: list[str] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        msg_id = uuid.uuid4().hex[:14]
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO messages "
                "(id, thread_id, role, content, reasoning, tool_calls_json, "
                "images_json, meta_json, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    msg_id,
                    thread_id,
                    role,
                    content,
                    reasoning,
                    json.dumps(tool_calls or []),
                    json.dumps(images or []),
                    json.dumps(meta or {}),
                    now,
                ),
            )
            conn.execute("UPDATE threads SET updated_at = ? WHERE id = ?", (now, thread_id))
        return {
            "id": msg_id,
            "thread_id": thread_id,
            "role": role,
            "content": content,
            "reasoning": reasoning,
            "tool_calls": tool_calls or [],
            "images": images or [],
            "meta": meta or {},
            "created_at": now,
        }

    @staticmethod
    def _decode_message(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": row["id"],
            "thread_id": row["thread_id"],
            "role": row["role"],
            "content": row["content"],
            "reasoning": row["reasoning"],
            "tool_calls": json.loads(row.get("tool_calls_json") or "[]"),
            "images": json.loads(row.get("images_json") or "[]"),
            "meta": json.loads(row.get("meta_json") or "{}"),
            "created_at": row["created_at"],
        }

    # --- tracked coding sessions ----------------------------------------------

    def upsert_coding_session(
        self,
        *,
        opencode_session_id: str,
        title: str,
        project_dir: str,
        model_id: str,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM coding_sessions WHERE opencode_session_id = ?",
                (opencode_session_id,),
            ).fetchone()
            if row:
                conn.execute(
                    "UPDATE coding_sessions SET title = ?, project_dir = ?, model_id = ?, updated_at = ? "
                    "WHERE opencode_session_id = ?",
                    (title, project_dir, model_id, now, opencode_session_id),
                )
                rec_id = row["id"]
                created_at = row["created_at"]
            else:
                rec_id = uuid.uuid4().hex[:12]
                created_at = now
                conn.execute(
                    "INSERT INTO coding_sessions "
                    "(id, opencode_session_id, title, project_dir, model_id, "
                    "thread_id, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (rec_id, opencode_session_id, title, project_dir, model_id, thread_id, created_at, now),
                )
        return {
            "id": rec_id,
            "opencode_session_id": opencode_session_id,
            "title": title,
            "project_dir": project_dir,
            "model_id": model_id,
            "thread_id": thread_id,
            "created_at": created_at,
            "updated_at": now,
        }

    def list_coding_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM coding_sessions ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_coding_session(self, opencode_session_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM coding_sessions WHERE opencode_session_id = ?",
                (opencode_session_id,),
            ).fetchone()
            return dict(row) if row else None
