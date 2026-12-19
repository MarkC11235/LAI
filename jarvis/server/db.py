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
CREATE TABLE IF NOT EXISTS agent_watches (
    sid TEXT PRIMARY KEY, attempt TEXT NOT NULL, state TEXT NOT NULL,
    updated REAL NOT NULL, data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_events (
    id INTEGER PRIMARY KEY, sid TEXT NOT NULL, attempt TEXT NOT NULL,
    state TEXT NOT NULL, created REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS threads (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    model_id TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'act',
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
    repo_dir TEXT NOT NULL DEFAULT '',
    worktree_dir TEXT NOT NULL DEFAULT '',
    branch_name TEXT NOT NULL DEFAULT '',
    base_commit TEXT NOT NULL DEFAULT '',
    target TEXT NOT NULL DEFAULT '',
    mission_id TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL DEFAULT '',
    hidden_at REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS calendar_events (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL DEFAULT '',
    all_day INTEGER NOT NULL DEFAULT 0,
    location TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT 'general',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_calendar_start
    ON calendar_events(start_time);

CREATE TABLE IF NOT EXISTS todos (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open',
    priority TEXT NOT NULL DEFAULT 'normal',
    due_date TEXT NOT NULL DEFAULT '',
    project TEXT NOT NULL DEFAULT '',
    assignee TEXT NOT NULL DEFAULT 'user',
    auto_eligible INTEGER NOT NULL DEFAULT 0,
    coding_session_id TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    completed_at REAL
);

CREATE INDEX IF NOT EXISTS idx_todos_status_due
    ON todos(status, due_date);

CREATE TABLE IF NOT EXISTS media_jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    model_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    negative_prompt TEXT NOT NULL DEFAULT '',
    params_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'queued',
    progress REAL NOT NULL DEFAULT 0.0,
    stage TEXT NOT NULL DEFAULT '',
    upstream_job_id TEXT NOT NULL DEFAULT '',
    file_name TEXT NOT NULL DEFAULT '',
    mime_type TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    thread_id TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    completed_at REAL
);

CREATE INDEX IF NOT EXISTS idx_media_jobs_created
    ON media_jobs(created_at DESC);

CREATE TABLE IF NOT EXISTS missions (
    id TEXT PRIMARY KEY,
    thread_id TEXT,
    title TEXT NOT NULL,
    goal TEXT NOT NULL,
    project TEXT NOT NULL,
    repo_dir TEXT NOT NULL,
    base_branch TEXT NOT NULL DEFAULT '',
    base_commit TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT 'supervised',
    status TEXT NOT NULL DEFAULT 'running',
    coordinator_turns INTEGER NOT NULL DEFAULT 0,
    max_turns INTEGER NOT NULL DEFAULT 8,
    summary TEXT NOT NULL DEFAULT '',
    hidden_at REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    completed_at REAL
);

CREATE INDEX IF NOT EXISTS idx_missions_updated
    ON missions(updated_at DESC);

CREATE TABLE IF NOT EXISTS mission_tasks (
    id TEXT PRIMARY KEY,
    mission_id TEXT NOT NULL REFERENCES missions(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    title TEXT NOT NULL,
    prompt TEXT NOT NULL,
    complexity TEXT NOT NULL DEFAULT 'medium',
    target TEXT NOT NULL DEFAULT 'auto',
    resolved_target TEXT NOT NULL DEFAULT '',
    model_id TEXT NOT NULL DEFAULT '',
    depends_on_json TEXT NOT NULL DEFAULT '[]',
    use_worktree INTEGER NOT NULL DEFAULT 1,
    opencode_session_id TEXT NOT NULL DEFAULT '',
    worktree_dir TEXT NOT NULL DEFAULT '',
    branch_name TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'queued',
    review_rounds INTEGER NOT NULL DEFAULT 0,
    result_summary TEXT NOT NULL DEFAULT '',
    changed_files_json TEXT NOT NULL DEFAULT '[]',
    error TEXT NOT NULL DEFAULT '',
    wait_reason TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    completed_at REAL
);

CREATE INDEX IF NOT EXISTS idx_mission_tasks_mission
    ON mission_tasks(mission_id, created_at);

CREATE INDEX IF NOT EXISTS idx_mission_tasks_session
    ON mission_tasks(opencode_session_id);

CREATE TABLE IF NOT EXISTS mission_notes (
    id TEXT PRIMARY KEY,
    mission_id TEXT NOT NULL REFERENCES missions(id) ON DELETE CASCADE,
    author TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_mission_notes_mission
    ON mission_notes(mission_id, created_at);

CREATE TABLE IF NOT EXISTS pending_actions (
    id TEXT PRIMARY KEY,
    thread_id TEXT,
    tool_name TEXT NOT NULL,
    arguments_json TEXT NOT NULL DEFAULT '{}',
    summary TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    result_json TEXT NOT NULL DEFAULT '{}',
    error TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pending_actions_thread_status
    ON pending_actions(thread_id, status, created_at DESC);

CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    category TEXT NOT NULL DEFAULT 'general',
    key TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    project TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'jarvis',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memories_category_updated
    ON memories(category, updated_at DESC);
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
        conn.execute("PRAGMA busy_timeout = 15000")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.executescript(SCHEMA_SQL)
            th_cols = {row["name"] for row in conn.execute("PRAGMA table_info(threads)")}
            if "mode" not in th_cols:
                conn.execute("ALTER TABLE threads ADD COLUMN mode TEXT NOT NULL DEFAULT 'act'")
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(media_jobs)")}
            if "stage" not in cols:
                conn.execute("ALTER TABLE media_jobs ADD COLUMN stage TEXT NOT NULL DEFAULT ''")
            cs_cols = {row["name"] for row in conn.execute("PRAGMA table_info(coding_sessions)")}
            extra_cs_cols = (
                "repo_dir", "worktree_dir", "branch_name", "base_commit",
                "target", "mission_id", "role",
            )
            for col in extra_cs_cols:
                if col not in cs_cols:
                    conn.execute(f"ALTER TABLE coding_sessions ADD COLUMN {col} TEXT NOT NULL DEFAULT ''")
            # When the user hid a mission or coding session from the chat (display only).
            if "hidden_at" not in cs_cols:
                conn.execute("ALTER TABLE coding_sessions ADD COLUMN hidden_at REAL")
            m_cols = {row["name"] for row in conn.execute("PRAGMA table_info(missions)")}
            if "hidden_at" not in m_cols:
                conn.execute("ALTER TABLE missions ADD COLUMN hidden_at REAL")
                # The chat strip never showed failed missions and now does: keep old ones out of it.
                conn.execute("UPDATE missions SET hidden_at = updated_at WHERE status = 'failed'")
            mt_cols = {row["name"] for row in conn.execute("PRAGMA table_info(mission_tasks)")}
            if "review_rounds" not in mt_cols:
                # Reviewer send-backs so far; bounds how often one task can be revised.
                conn.execute("ALTER TABLE mission_tasks ADD COLUMN review_rounds INTEGER NOT NULL DEFAULT 0")
            if "wait_reason" not in mt_cols:
                # Why a queued task hasn't started (set by the dispatcher), shown on the board.
                conn.execute("ALTER TABLE mission_tasks ADD COLUMN wait_reason TEXT NOT NULL DEFAULT ''")
            self._migrate_retired_model_ids(conn)

    @staticmethod
    def _migrate_retired_model_ids(conn: sqlite3.Connection) -> None:
        """Remap retired effort-pinned model IDs to their unified zero-reload entries."""
        aliases = {
            "qwen38-flash-next-medium": "qwen38-flash-next",
            "qwen38-flash-next-low": "qwen38-flash-next",
            "qwen4-35b-c0-low": "qwen4-35b-c0",
            "qwen4-35b-c1-low": "qwen4-35b-c1",
        }
        for old_id, new_id in aliases.items():
            conn.execute("UPDATE threads SET model_id = ? WHERE model_id = ?", (new_id, old_id))
        for key in ("default_model", "default_coding_model"):
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
            if not row:
                continue
            try:
                cur = json.loads(row["value"])
            except json.JSONDecodeError:
                cur = row["value"]
            if isinstance(cur, str) and cur in aliases:
                conn.execute(
                    "UPDATE settings SET value = ? WHERE key = ?",
                    (json.dumps(aliases[cur]), key),
                )
        row = conn.execute("SELECT value FROM settings WHERE key = 'agent_models_by_target'").fetchone()
        if row:
            try:
                mapping = json.loads(row["value"])
            except json.JSONDecodeError:
                mapping = None
            if isinstance(mapping, dict):
                changed = False
                for tgt, mid in list(mapping.items()):
                    if isinstance(mid, str) and mid in aliases:
                        mapping[tgt] = aliases[mid]
                        changed = True
                if changed:
                    conn.execute(
                        "UPDATE settings SET value = ? WHERE key = 'agent_models_by_target'",
                        (json.dumps(mapping),),
                    )

    # --- settings -------------------------------------------------------------

    def get_settings(self) -> dict[str, Any]:
        result = dict(DEFAULT_USER_SETTINGS)
        with self._connect() as conn:
            for row in conn.execute("SELECT key, value FROM settings"):
                try:
                    result[row["key"]] = json.loads(row["value"])
                except json.JSONDecodeError:
                    result[row["key"]] = row["value"]
        result["system_prompt_customized"] = result["system_prompt"] != DEFAULT_USER_SETTINGS["system_prompt"]
        return result

    def update_settings(self, patch: dict[str, Any]) -> dict[str, Any]:
        allowed = set(DEFAULT_USER_SETTINGS.keys())
        with self._connect() as conn:
            for key, value in patch.items():
                if key not in allowed:
                    continue
                # A prompt equal to the built-in default (or blank) is stored as "no override",
                # so the HUD's full-form save never freezes today's default in the database.
                if key == "system_prompt" and (
                    not str(value or "").strip()
                    or str(value).strip() == str(DEFAULT_USER_SETTINGS["system_prompt"]).strip()
                ):
                    value = None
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

    def create_thread(
        self,
        title: str = "New Session",
        model_id: str | None = None,
        mode: str | None = None,
    ) -> dict[str, Any]:
        settings = self.get_settings()
        chosen_model = model_id or str(settings["default_model"])
        raw_mode = (mode or str(settings.get("default_chat_mode") or "act")).strip().lower()
        chosen_mode = raw_mode if raw_mode in ("plan", "act") else "act"
        now = time.time()
        thread_id = uuid.uuid4().hex[:12]
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO threads (id, title, model_id, mode, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (thread_id, title, chosen_model, chosen_mode, now, now),
            )
        return {
            "id": thread_id,
            "title": title,
            "model_id": chosen_model,
            "mode": chosen_mode,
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
        mode: str | None = None,
    ) -> dict[str, Any] | None:
        existing = self.get_thread(thread_id)
        if not existing:
            return None
        new_title = title if title is not None else existing["title"]
        new_model = model_id if model_id is not None else existing["model_id"]
        new_mode = existing.get("mode") or "act"
        if mode is not None and mode.strip().lower() in ("plan", "act"):
            new_mode = mode.strip().lower()
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "UPDATE threads SET title = ?, model_id = ?, mode = ?, updated_at = ? WHERE id = ?",
                (new_title, new_model, new_mode, now, thread_id),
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

    def delete_message(self, message_id: str) -> bool:
        with self._connect() as conn:
            return conn.execute("DELETE FROM messages WHERE id = ?", (message_id,)).rowcount > 0

    def last_user_message_at(self) -> float | None:
        """When the user last sent a chat message, in any thread (None if never)."""
        with self._connect() as conn:
            row = conn.execute("SELECT MAX(created_at) FROM messages WHERE role = 'user'").fetchone()
            return float(row[0]) if row and row[0] is not None else None

    def add_message(
        self,
        thread_id: str,
        role: str,
        content: str = "",
        *,
        message_id: str = "",
        reasoning: str = "",
        tool_calls: list[dict[str, Any]] | None = None,
        images: list[str] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        msg_id = message_id or uuid.uuid4().hex[:14]
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO messages "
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
        repo_dir: str | None = None,
        worktree_dir: str | None = None,
        branch_name: str | None = None,
        base_commit: str | None = None,
        target: str | None = None,
        mission_id: str | None = None,
        role: str | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM coding_sessions WHERE opencode_session_id = ?",
                (opencode_session_id,),
            ).fetchone()
            if row:
                new_repo = repo_dir if repo_dir is not None else str(row["repo_dir"] or "")
                new_wt = worktree_dir if worktree_dir is not None else str(row["worktree_dir"] or "")
                new_branch = branch_name if branch_name is not None else str(row["branch_name"] or "")
                new_base = base_commit if base_commit is not None else str(row["base_commit"] or "")
                new_target = target if target is not None else str(row["target"] or "")
                new_mission = mission_id if mission_id is not None else str(row["mission_id"] or "")
                new_role = role if role is not None else str(row["role"] or "")
                conn.execute(
                    "UPDATE coding_sessions SET title = ?, project_dir = ?, model_id = ?, "
                    "repo_dir = ?, worktree_dir = ?, branch_name = ?, base_commit = ?, "
                    "target = ?, mission_id = ?, role = ?, updated_at = ? "
                    "WHERE opencode_session_id = ?",
                    (
                        title,
                        project_dir,
                        model_id,
                        new_repo,
                        new_wt,
                        new_branch,
                        new_base,
                        new_target,
                        new_mission,
                        new_role,
                        now,
                        opencode_session_id,
                    ),
                )
                rec_id = row["id"]
                created_at = row["created_at"]
            else:
                rec_id = uuid.uuid4().hex[:12]
                created_at = now
                new_repo = repo_dir or ""
                new_wt = worktree_dir or ""
                new_branch = branch_name or ""
                new_base = base_commit or ""
                new_target = target or ""
                new_mission = mission_id or ""
                new_role = role or ""
                conn.execute(
                    "INSERT INTO coding_sessions "
                    "(id, opencode_session_id, title, project_dir, model_id, thread_id, "
                    "repo_dir, worktree_dir, branch_name, base_commit, target, mission_id, role, "
                    "created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        rec_id,
                        opencode_session_id,
                        title,
                        project_dir,
                        model_id,
                        thread_id,
                        new_repo,
                        new_wt,
                        new_branch,
                        new_base,
                        new_target,
                        new_mission,
                        new_role,
                        created_at,
                        now,
                    ),
                )
        return {
            "id": rec_id,
            "opencode_session_id": opencode_session_id,
            "title": title,
            "project_dir": project_dir,
            "model_id": model_id,
            "thread_id": thread_id,
            "repo_dir": new_repo,
            "worktree_dir": new_wt,
            "branch_name": new_branch,
            "base_commit": new_base,
            "target": new_target,
            "mission_id": new_mission,
            "role": new_role,
            "created_at": created_at,
            "updated_at": now,
        }

    def current_attempt(self, sid, attempt):
        with self._connect() as conn:
            return bool(conn.execute("SELECT 1 FROM agent_watches WHERE sid=? AND attempt=?",
                                     (sid, attempt)).fetchone())

    def watches(self):
        with self._connect() as conn:
            return [json.loads(row[0]) for row in conn.execute("SELECT data FROM agent_watches")]

    def save_watch(self, data, *, replace=False, finish=False, notice="", retire_reassigned=False):
        sid, attempt, state = data["session_id"], data["attempt"], data["state"]
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            old = conn.execute("SELECT attempt,state FROM agent_watches WHERE sid=?", (sid,)).fetchone()
            if not replace and (not old or old[0] != attempt):
                return False
            # Recheck ownership inside the same transaction as closing the watch.
            if retire_reassigned and (
                not finish or replace or not conn.execute("""
                    SELECT 1 FROM coding_sessions prev
                    JOIN mission_tasks t ON t.mission_id=prev.mission_id AND t.role=prev.role
                    JOIN coding_sessions successor ON successor.opencode_session_id=t.opencode_session_id
                      AND successor.mission_id=t.mission_id AND successor.role=t.role
                    WHERE prev.opencode_session_id=? AND prev.role!='' AND prev.mission_id!=''
                      AND successor.created_at>prev.created_at AND successor.created_at>?
                      AND NOT EXISTS (SELECT 1 FROM mission_tasks WHERE opencode_session_id=?)
                """, (sid, data["progress"], sid)).fetchone()
            ):
                return False
            if notice and conn.execute("SELECT 1 FROM threads WHERE id=?", (data["thread_id"],)).fetchone():
                meta = json.dumps({"proactive": True, "kind": "agent_supervision", "session_id": sid})
                conn.execute(
                    "INSERT INTO messages (id,thread_id,role,content,reasoning,tool_calls_json,images_json,"
                    "meta_json,created_at) VALUES (?,?, 'assistant',?, '', '[]','[]',?,?)",
                    (uuid.uuid4().hex, data["thread_id"], notice, meta, time.time()),
                )
            if finish:
                conn.execute("DELETE FROM agent_watches WHERE sid=?", (sid,))
            else:
                conn.execute("INSERT OR REPLACE INTO agent_watches VALUES (?,?,?,?,?)",
                             (sid, attempt, state, time.time(), json.dumps(data)))
            if not old or tuple(old) != (attempt, state) or finish:
                conn.execute("INSERT INTO agent_events(sid,attempt,state,created) VALUES (?,?,?,?)",
                             (sid, attempt, state, time.time()))
                conn.execute("DELETE FROM agent_events WHERE id <= last_insert_rowid()-5000")
            return True

    def list_coding_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM coding_sessions ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def set_coding_session_hidden(self, opencode_session_id: str, hidden: bool) -> dict[str, Any] | None:
        """Hide a session from the chat (display only), or show it again."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE coding_sessions SET hidden_at = ? WHERE opencode_session_id = ?",
                (time.time() if hidden else None, opencode_session_id),
            )
        return self.get_coding_session(opencode_session_id)

    def get_coding_session(self, opencode_session_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM coding_sessions WHERE opencode_session_id = ?",
                (opencode_session_id,),
            ).fetchone()
            return dict(row) if row else None

    def delete_coding_session(self, opencode_session_id: str) -> dict[str, Any] | None:
        existing = self.get_coding_session(opencode_session_id)
        with self._connect() as conn:
            conn.execute(
                "UPDATE mission_tasks SET opencode_session_id = '' WHERE opencode_session_id = ?",
                (opencode_session_id,),
            )
            conn.execute(
                "DELETE FROM coding_sessions WHERE opencode_session_id = ?",
                (opencode_session_id,),
            )
        return existing

    # --- calendar events ------------------------------------------------------

    @staticmethod
    def _decode_event(row: dict[str, Any]) -> dict[str, Any]:
        return {**row, "all_day": bool(row.get("all_day"))}

    def list_calendar_events(
        self,
        *,
        start: str | None = None,
        end: str | None = None,
        query: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if start:
            clauses.append("start_time >= ?")
            params.append(start)
        if end:
            # Include all timestamps on the end date when YYYY-MM-DD is provided
            bound = f"{end}T23:59:59" if len(end) == 10 else end
            clauses.append("start_time <= ?")
            params.append(bound)
        if query:
            like = f"%{query.strip()}%"
            clauses.append("(title LIKE ? OR notes LIKE ? OR location LIKE ? OR category LIKE ?)")
            params.extend([like, like, like, like])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM calendar_events {where} ORDER BY start_time ASC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._decode_event(dict(r)) for r in rows]

    def get_calendar_event(self, event_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM calendar_events WHERE id = ?", (event_id,)).fetchone()
            return self._decode_event(dict(row)) if row else None

    def create_calendar_event(
        self,
        *,
        title: str,
        start_time: str,
        end_time: str = "",
        all_day: bool = False,
        location: str = "",
        notes: str = "",
        category: str = "general",
    ) -> dict[str, Any]:
        ev_id = uuid.uuid4().hex[:12]
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO calendar_events "
                "(id, title, start_time, end_time, all_day, location, notes, category, "
                "created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    ev_id,
                    title.strip(),
                    start_time.strip(),
                    end_time.strip(),
                    1 if all_day else 0,
                    location.strip(),
                    notes.strip(),
                    category.strip() or "general",
                    now,
                    now,
                ),
            )
        return self.get_calendar_event(ev_id)  # type: ignore[return-value]

    def update_calendar_event(self, event_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
        existing = self.get_calendar_event(event_id)
        if not existing:
            return None
        allowed = {"title", "start_time", "end_time", "all_day", "location", "notes", "category"}
        updates: list[str] = []
        params: list[Any] = []
        for k, v in patch.items():
            if k not in allowed or v is None:
                continue
            if k == "all_day":
                updates.append("all_day = ?")
                params.append(1 if v else 0)
            else:
                updates.append(f"{k} = ?")
                params.append(str(v).strip())
        if updates:
            updates.append("updated_at = ?")
            params.append(time.time())
            params.append(event_id)
            with self._connect() as conn:
                conn.execute(f"UPDATE calendar_events SET {', '.join(updates)} WHERE id = ?", params)
        return self.get_calendar_event(event_id)

    def delete_calendar_event(self, event_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM calendar_events WHERE id = ?", (event_id,))
            return cur.rowcount > 0

    # --- todos (human + future J.A.R.V.I.S. autonomous idle queue) ------------

    @staticmethod
    def _decode_todo(row: dict[str, Any]) -> dict[str, Any]:
        return {**row, "auto_eligible": bool(row.get("auto_eligible"))}

    def list_todos(
        self,
        *,
        status: str | None = None,
        assignee: str | None = None,
        project: str | None = None,
        include_done: bool = True,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        elif not include_done:
            clauses.append("status != 'done'")
        if assignee:
            clauses.append("assignee = ?")
            params.append(assignee)
        if project:
            clauses.append("LOWER(project) = LOWER(?)")
            params.append(project.strip())
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order = (
            "CASE status WHEN 'in_progress' THEN 0 WHEN 'open' THEN 1 "
            "WHEN 'blocked' THEN 2 ELSE 3 END, "
            "CASE priority WHEN 'urgent' THEN 0 WHEN 'high' THEN 1 "
            "WHEN 'normal' THEN 2 ELSE 3 END, "
            "CASE WHEN due_date = '' THEN '9999-99-99' ELSE due_date END ASC, "
            "updated_at DESC"
        )
        sql = f"SELECT * FROM todos {where} ORDER BY {order} LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [self._decode_todo(dict(r)) for r in rows]

    def get_todo(self, todo_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM todos WHERE id = ?", (todo_id,)).fetchone()
            return self._decode_todo(dict(row)) if row else None

    def create_todo(
        self,
        *,
        title: str,
        notes: str = "",
        status: str = "open",
        priority: str = "normal",
        due_date: str = "",
        project: str = "",
        assignee: str = "user",
        auto_eligible: bool = False,
        coding_session_id: str = "",
    ) -> dict[str, Any]:
        todo_id = uuid.uuid4().hex[:12]
        now = time.time()
        completed_at = now if status == "done" else None
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO todos "
                "(id, title, notes, status, priority, due_date, project, assignee, "
                "auto_eligible, coding_session_id, created_at, updated_at, completed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    todo_id,
                    title.strip(),
                    notes.strip(),
                    status,
                    priority,
                    due_date.strip(),
                    project.strip(),
                    assignee,
                    1 if auto_eligible else 0,
                    coding_session_id.strip(),
                    now,
                    now,
                    completed_at,
                ),
            )
        return self.get_todo(todo_id)  # type: ignore[return-value]

    def update_todo(self, todo_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
        existing = self.get_todo(todo_id)
        if not existing:
            return None
        allowed = {
            "title",
            "notes",
            "status",
            "priority",
            "due_date",
            "project",
            "assignee",
            "auto_eligible",
            "coding_session_id",
        }
        updates: list[str] = []
        params: list[Any] = []
        now = time.time()
        for k, v in patch.items():
            if k not in allowed or v is None:
                continue
            if k == "auto_eligible":
                updates.append("auto_eligible = ?")
                params.append(1 if v else 0)
            else:
                updates.append(f"{k} = ?")
                params.append(str(v).strip())
            if k == "status":
                updates.append("completed_at = ?")
                params.append(now if str(v) == "done" else None)
        if updates:
            updates.append("updated_at = ?")
            params.append(now)
            params.append(todo_id)
            with self._connect() as conn:
                conn.execute(f"UPDATE todos SET {', '.join(updates)} WHERE id = ?", params)
        return self.get_todo(todo_id)

    def delete_todo(self, todo_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM todos WHERE id = ?", (todo_id,))
            return cur.rowcount > 0

    # --- media jobs (image & video generation) --------------------------------

    @staticmethod
    def _decode_media_job(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["params"] = json.loads(d.pop("params_json", "{}"))
        except json.JSONDecodeError:
            d["params"] = {}
        file_name = d.get("file_name") or ""
        d["file_url"] = f"/api/media/{d['id']}/file" if file_name else None
        return d

    def list_media_jobs(self, *, kind: str | None = None, limit: int = 80) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if kind in ("image", "video"):
            clauses.append("kind = ?")
            params.append(kind)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(int(limit), 200)))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM media_jobs {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [self._decode_media_job(r) for r in rows]

    def get_media_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM media_jobs WHERE id = ?", (job_id,)).fetchone()
            return self._decode_media_job(row) if row else None

    def create_media_job(
        self,
        *,
        kind: str,
        model_id: str,
        prompt: str,
        negative_prompt: str = "",
        params: dict[str, Any] | None = None,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        job_id = uuid.uuid4().hex[:12]
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO media_jobs "
                "(id, kind, model_id, prompt, negative_prompt, params_json, status, progress, "
                "upstream_job_id, file_name, mime_type, error, thread_id, "
                "created_at, updated_at, completed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, 'queued', 0.0, '', '', '', '', ?, ?, ?, NULL)",
                (
                    job_id,
                    kind,
                    model_id,
                    prompt.strip(),
                    negative_prompt.strip(),
                    json.dumps(params or {}),
                    thread_id,
                    now,
                    now,
                ),
            )
        return self.get_media_job(job_id)  # type: ignore[return-value]

    def update_media_job(self, job_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "status",
            "progress",
            "stage",
            "upstream_job_id",
            "file_name",
            "mime_type",
            "error",
            "completed_at",
        }
        updates: list[str] = []
        params: list[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            updates.append(f"{k} = ?")
            params.append(v)
        if not updates:
            return self.get_media_job(job_id)
        updates.append("updated_at = ?")
        params.append(time.time())
        params.append(job_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE media_jobs SET {', '.join(updates)} WHERE id = ?", params)
        return self.get_media_job(job_id)

    def delete_media_job(self, job_id: str) -> dict[str, Any] | None:
        existing = self.get_media_job(job_id)
        if not existing:
            return None
        with self._connect() as conn:
            conn.execute("DELETE FROM media_jobs WHERE id = ?", (job_id,))
        return existing

    def mark_interrupted_media_jobs(self) -> int:
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE media_jobs SET status = 'failed', error = 'Interrupted by server restart', "
                "updated_at = ?, completed_at = ? WHERE status IN ('queued', 'running')",
                (now, now),
            )
            return cur.rowcount

    # --- multi-agent missions (mini-swarms) -----------------------------------

    @staticmethod
    def _decode_mission_task(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["use_worktree"] = bool(d.get("use_worktree"))
        d["depends_on"] = json.loads(d.pop("depends_on_json", "[]") or "[]")
        d["changed_files"] = json.loads(d.pop("changed_files_json", "[]") or "[]")
        return d

    def create_mission(
        self,
        *,
        title: str,
        goal: str,
        project: str,
        repo_dir: str,
        base_branch: str = "",
        base_commit: str = "",
        mode: str = "supervised",
        max_turns: int = 8,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        mission_id = f"msn_{uuid.uuid4().hex[:8]}"
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO missions "
                "(id, thread_id, title, goal, project, repo_dir, base_branch, base_commit, "
                "mode, status, coordinator_turns, max_turns, summary, created_at, updated_at, completed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', 0, ?, '', ?, ?, NULL)",
                (
                    mission_id,
                    thread_id,
                    title.strip(),
                    goal.strip(),
                    project.strip(),
                    repo_dir,
                    base_branch,
                    base_commit,
                    mode,
                    max(1, int(max_turns)),
                    now,
                    now,
                ),
            )
        return self.get_mission(mission_id)  # type: ignore[return-value]

    def get_mission(self, mission_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM missions WHERE id = ?", (mission_id,)).fetchone()
            if not row:
                return None
            mission = dict(row)
            tasks = conn.execute(
                "SELECT * FROM mission_tasks WHERE mission_id = ? ORDER BY created_at ASC",
                (mission_id,),
            ).fetchall()
            notes = conn.execute(
                "SELECT * FROM mission_notes WHERE mission_id = ? ORDER BY created_at ASC",
                (mission_id,),
            ).fetchall()
            mission["tasks"] = [self._decode_mission_task(t) for t in tasks]
            mission["notes"] = [dict(n) for n in notes]
            return mission

    def list_missions(self, *, status: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT id FROM missions WHERE status = ? ORDER BY updated_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id FROM missions ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            ids = [str(r["id"]) for r in rows]
        result: list[dict[str, Any]] = []
        for mid in ids:
            m = self.get_mission(mid)
            if m:
                result.append(m)
        return result

    def hold_mission(self, mission_id: str, reason: str):
        """Commit a visible intervention and its thread notice together, once."""
        now = time.time()
        with self._connect() as conn:
            changed = conn.execute(
                "UPDATE missions SET status='awaiting_user',summary=?,updated_at=? "
                "WHERE id=? AND status IN ('running','reviewing')", (reason, now, mission_id),
            ).rowcount
            if changed:
                conn.execute(
                    "INSERT INTO messages (id,thread_id,role,content,reasoning,tool_calls_json,"
                    "images_json,meta_json,created_at) "
                    "SELECT ?,thread_id,'assistant',?,'','[]','[]',?,? FROM missions "
                    "WHERE id=? AND thread_id IN (SELECT id FROM threads)",
                    (uuid.uuid4().hex, reason, json.dumps({"kind": "mission_attention",
                     "mission_id": mission_id, "proactive": True}), now, mission_id),
                )
        return self.get_mission(mission_id)

    def update_mission(self, mission_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "title", "mode", "status", "coordinator_turns", "max_turns", "summary", "completed_at",
            "hidden_at",
        }
        updates: list[str] = []
        params: list[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                continue
            updates.append(f"{k} = ?")
            params.append(v)
        if fields.get("status") in ("running", "reviewing") and "hidden_at" not in fields:
            # Work started again on a finished mission the user hid: show it again.
            # (Hiding one that is still running sticks.)
            current = self.get_mission(mission_id)
            if current and current.get("status") not in ("running", "reviewing"):
                updates.append("hidden_at = NULL")
        if not updates:
            return self.get_mission(mission_id)
        updates.append("updated_at = ?")
        params.append(time.time())
        params.append(mission_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE missions SET {', '.join(updates)} WHERE id = ?", params)
        return self.get_mission(mission_id)

    def delete_mission(self, mission_id: str) -> dict[str, Any] | None:
        existing = self.get_mission(mission_id)
        if not existing:
            return None
        with self._connect() as conn:
            conn.execute(
                "UPDATE coding_sessions SET mission_id = '', role = '' WHERE mission_id = ?",
                (mission_id,),
            )
            conn.execute("DELETE FROM missions WHERE id = ?", (mission_id,))
        return existing

    def add_mission_task(
        self,
        *,
        mission_id: str,
        role: str,
        title: str,
        prompt: str,
        complexity: str = "medium",
        target: str = "auto",
        depends_on: list[str] | None = None,
        use_worktree: bool = True,
    ) -> dict[str, Any]:
        now = time.time()
        task_id = f"tsk_{uuid.uuid4().hex[:8]}"
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO mission_tasks "
                "(id, mission_id, role, title, prompt, complexity, target, resolved_target, "
                "model_id, depends_on_json, use_worktree, opencode_session_id, worktree_dir, "
                "branch_name, status, result_summary, changed_files_json, error, "
                "created_at, updated_at, completed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, '', '', ?, ?, '', '', '', 'queued', '', '[]', '', ?, ?, NULL)",
                (
                    task_id,
                    mission_id,
                    role.strip(),
                    title.strip(),
                    prompt.strip(),
                    complexity,
                    target,
                    json.dumps(depends_on or []),
                    1 if use_worktree else 0,
                    now,
                    now,
                ),
            )
            conn.execute("UPDATE missions SET updated_at = ? WHERE id = ?", (now, mission_id))
        return self.get_mission_task(task_id)  # type: ignore[return-value]

    def get_mission_task(self, task_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM mission_tasks WHERE id = ?", (task_id,)).fetchone()
            return self._decode_mission_task(row) if row else None

    def get_mission_task_by_session(self, opencode_session_id: str) -> dict[str, Any] | None:
        if not opencode_session_id:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM mission_tasks WHERE opencode_session_id = ?",
                (opencode_session_id,),
            ).fetchone()
            return self._decode_mission_task(row) if row else None

    def list_active_mission_tasks(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM mission_tasks "
                "WHERE status IN ('running', 'waiting_permission', 'waiting_input', 'in_review') "
                "ORDER BY created_at ASC",
            ).fetchall()
            return [self._decode_mission_task(r) for r in rows]

    def update_mission_task(self, task_id: str, **fields: Any) -> dict[str, Any] | None:
        allowed = {
            "prompt",
            "complexity",
            "target",
            "resolved_target",
            "model_id",
            "opencode_session_id",
            "worktree_dir",
            "branch_name",
            "status",
            "result_summary",
            "error",
            "completed_at",
            "review_rounds",
            "wait_reason",
        }
        updates: list[str] = []
        params: list[Any] = []
        for k, v in fields.items():
            if k == "changed_files":
                updates.append("changed_files_json = ?")
                params.append(json.dumps(list(v or [])))
                continue
            if k not in allowed:
                continue
            updates.append(f"{k} = ?")
            params.append(v)
        if not updates:
            return self.get_mission_task(task_id)
        now = time.time()
        updates.append("updated_at = ?")
        params.append(now)
        params.append(task_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE mission_tasks SET {', '.join(updates)} WHERE id = ?", params)
            row = conn.execute(
                "SELECT mission_id FROM mission_tasks WHERE id = ?", (task_id,),
            ).fetchone()
            if row:
                conn.execute("UPDATE missions SET updated_at = ? WHERE id = ?", (now, row["mission_id"]))
        return self.get_mission_task(task_id)

    def add_mission_note(self, mission_id: str, author: str, content: str) -> dict[str, Any]:
        now = time.time()
        note_id = f"nte_{uuid.uuid4().hex[:8]}"
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO mission_notes (id, mission_id, author, content, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (note_id, mission_id, author.strip() or "jarvis", content.strip(), now),
            )
            conn.execute("UPDATE missions SET updated_at = ? WHERE id = ?", (now, mission_id))
        return {
            "id": note_id,
            "mission_id": mission_id,
            "author": author.strip() or "jarvis",
            "content": content.strip(),
            "created_at": now,
        }

    # --- pending action confirmations (Always Confirm / Plan proposals) -------

    @staticmethod
    def _decode_pending_action(row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        try:
            d["arguments"] = json.loads(d.pop("arguments_json", "{}") or "{}")
        except json.JSONDecodeError:
            d["arguments"] = {}
        try:
            d["result"] = json.loads(d.pop("result_json", "{}") or "{}")
        except json.JSONDecodeError:
            d["result"] = {}
        return d

    def create_pending_action(
        self,
        *,
        thread_id: str | None,
        tool_name: str,
        arguments: dict[str, Any],
        summary: str,
    ) -> dict[str, Any]:
        action_id = f"act_{uuid.uuid4().hex[:10]}"
        now = time.time()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO pending_actions "
                "(id, thread_id, tool_name, arguments_json, summary, status, result_json, error, "
                "created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, 'pending', '{}', '', ?, ?)",
                (
                    action_id,
                    thread_id,
                    tool_name,
                    json.dumps(arguments, ensure_ascii=False),
                    summary.strip(),
                    now,
                    now,
                ),
            )
        return self.get_pending_action(action_id)  # type: ignore[return-value]

    def get_pending_action(self, action_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM pending_actions WHERE id = ?",
                (action_id,),
            ).fetchone()
            return self._decode_pending_action(row) if row else None

    def list_pending_actions(
        self,
        *,
        thread_id: str | None = None,
        status: str | None = "pending",
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if thread_id:
            clauses.append("thread_id = ?")
            params.append(thread_id)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(int(limit), 200)))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM pending_actions {where} ORDER BY created_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [self._decode_pending_action(r) for r in rows]

    def claim_pending_action(
        self,
        action_id: str,
        *,
        new_status: str = "approved",
    ) -> dict[str, Any] | None:
        """Atomically transition a pending action out of 'pending' so concurrent taps cannot double-run."""
        now = time.time()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE pending_actions SET status = ?, updated_at = ? "
                "WHERE id = ? AND status = 'pending'",
                (new_status, now, action_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT * FROM pending_actions WHERE id = ?",
                (action_id,),
            ).fetchone()
            return self._decode_pending_action(row) if row else None

    def update_pending_action(
        self,
        action_id: str,
        *,
        status: str | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> dict[str, Any] | None:
        existing = self.get_pending_action(action_id)
        if not existing:
            return None
        updates: list[str] = []
        params: list[Any] = []
        if status is not None:
            updates.append("status = ?")
            params.append(status)
        if result is not None:
            updates.append("result_json = ?")
            params.append(json.dumps(result, ensure_ascii=False))
        if error is not None:
            updates.append("error = ?")
            params.append(error)
        if not updates:
            return existing
        updates.append("updated_at = ?")
        params.append(time.time())
        params.append(action_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE pending_actions SET {', '.join(updates)} WHERE id = ?", params)
        return self.get_pending_action(action_id)

    # --- long-term memories (cross-session preferences & project notes) -------

    def list_memories(
        self,
        *,
        category: str | None = None,
        project: str | None = None,
        query: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if category:
            clauses.append("LOWER(category) = LOWER(?)")
            params.append(category.strip())
        if project:
            clauses.append("LOWER(project) = LOWER(?)")
            params.append(project.strip())
        if query:
            like = f"%{query.strip()}%"
            clauses.append("(content LIKE ? OR key LIKE ? OR category LIKE ? OR project LIKE ?)")
            params.extend([like, like, like, like])
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(int(limit), 200)))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM memories {where} ORDER BY updated_at DESC LIMIT ?",
                params,
            ).fetchall()
            return [dict(r) for r in rows]

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
            return dict(row) if row else None

    def upsert_memory(
        self,
        *,
        content: str,
        category: str = "general",
        key: str = "",
        project: str = "",
        source: str = "jarvis",
        memory_id: str | None = None,
    ) -> dict[str, Any]:
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("memory content cannot be empty")
        cat = category.strip() or "general"
        k = key.strip()
        proj = project.strip()
        src = source.strip() or "jarvis"
        now = time.time()

        with self._connect() as conn:
            existing_id: str | None = None
            if memory_id:
                row = conn.execute("SELECT id FROM memories WHERE id = ?", (memory_id,)).fetchone()
                if row:
                    existing_id = str(row["id"])
            if existing_id is None and k:
                row = conn.execute(
                    "SELECT id FROM memories WHERE LOWER(key) = LOWER(?) AND LOWER(project) = LOWER(?)",
                    (k, proj),
                ).fetchone()
                if row:
                    existing_id = str(row["id"])

            if existing_id is not None:
                conn.execute(
                    "UPDATE memories SET category = ?, key = ?, content = ?, project = ?, "
                    "source = ?, updated_at = ? WHERE id = ?",
                    (cat, k, cleaned, proj, src, now, existing_id),
                )
                mid = existing_id
            else:
                mid = f"mem_{uuid.uuid4().hex[:10]}"
                conn.execute(
                    "INSERT INTO memories "
                    "(id, category, key, content, project, source, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (mid, cat, k, cleaned, proj, src, now, now),
                )
        return self.get_memory(mid)  # type: ignore[return-value]

    def delete_memory(self, memory_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            return cur.rowcount > 0
