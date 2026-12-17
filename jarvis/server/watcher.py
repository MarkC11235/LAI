"""Background OpenCode coding-session watcher for proactive J.A.R.V.I.S. debriefs."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from jarvis.server.config import ServerConfig
from jarvis.server.db import JarvisDB
from jarvis.server.opencode import OpenCodeClient
from jarvis.server.telemetry import TelemetryCollector

logger = logging.getLogger("jarvis.watcher")

_RECENT_WINDOW_S = 6 * 3600.0
_NO_ACTIVITY_DROP_S = 180.0


@dataclass
class WatchedSession:
    session_id: str
    project_dir: str
    thread_id: str | None
    title: str
    model_id: str
    dispatched_at: float
    baseline_msg_count: int = 0
    saw_busy: bool = False


def _extract_last_assistant(messages: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """Return (last_assistant_text, tool_errors) from an OpenCode message list."""
    for msg in reversed(messages):
        info = msg.get("info") or {}
        if info.get("role") != "assistant":
            continue
        parts = msg.get("parts") or []
        texts = [str(p.get("text") or "").strip() for p in parts if p.get("type") == "text"]
        errors: list[str] = []
        for p in parts:
            if p.get("type") != "tool":
                continue
            st = p.get("state") or {}
            if st.get("error"):
                errors.append(f"{p.get('tool', 'tool')}: {str(st['error'])[:160]}")
            elif st.get("status") == "error":
                errors.append(f"{p.get('tool', 'tool')} failed")
        return "\n".join(t for t in texts if t).strip(), errors
    return "", []


def _first_sentence(text: str, limit: int = 200) -> str:
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.strip().startswith("```")
    ]
    cleaned = " ".join(lines)
    if not cleaned:
        return ""
    for sep in (". ", "! ", "? "):
        idx = cleaned.find(sep)
        if 20 <= idx <= limit:
            return cleaned[: idx + 1]
    return cleaned[:limit].rstrip() + ("..." if len(cleaned) > limit else "")


def format_fallback_debrief(
    project_name: str,
    title: str,
    last_text: str,
    changed_files: list[str],
    tool_errors: list[str],
) -> str:
    """Deterministic J.A.R.V.I.S.-voiced debrief when the chat model isn't warm."""
    if tool_errors:
        err_note = tool_errors[0]
        return f"Sir, the coding session on {project_name} stopped with an error: {err_note}."

    n_files = len(changed_files)
    if n_files == 1:
        file_phrase = f"modifying {Path(changed_files[0]).name}"
    elif n_files > 1:
        preview = ", ".join(Path(f).name for f in changed_files[:3])
        extra = f" and {n_files - 3} more" if n_files > 3 else ""
        file_phrase = f"modifying {n_files} files ({preview}{extra})"
    else:
        file_phrase = "with no file modifications"

    snippet = _first_sentence(last_text, limit=180)
    if snippet:
        return f"Sir, the coding session on {project_name} has finished, {file_phrase}. {snippet}"
    return f"Sir, the coding session '{title}' on {project_name} has finished, {file_phrase}."


class CodingSessionWatcher:
    """Watches OpenCode sessions and publishes proactive completion & permission alerts."""

    def __init__(
        self,
        *,
        config: ServerConfig,
        db: JarvisDB,
        opencode: OpenCodeClient,
        telemetry: TelemetryCollector,
        publish: Callable[[str, dict[str, Any]], None],
    ) -> None:
        self.config = config
        self.db = db
        self.opencode = opencode
        self.telemetry = telemetry
        self.publish = publish
        self.orchestrator: Any | None = None
        self._active: dict[str, WatchedSession] = {}
        self._notified_permissions: set[str] = set()
        self._notified_questions: set[str] = set()
        self._reconciled_startup: bool = False
        self._consecutive_errors: int = 0
        # Sessions busy at the last poll (None until the first), to spot one starting again.
        self._busy_last: set[str] | None = None

    def _unhide_if_hidden(self, sid: str) -> None:
        """A session the user hid from the chat is working again: show it again."""
        rec = self.db.get_coding_session(sid)
        if rec and rec.get("hidden_at"):
            self.db.set_coding_session_hidden(sid, False)
            self.publish("coding_session_updated", {"session_id": sid, "hidden_at": None})

    def mark_dispatched(
        self,
        *,
        session_id: str,
        project_dir: str,
        thread_id: str | None = None,
        title: str = "",
        model_id: str = "",
        baseline_msg_count: int = 0,
    ) -> None:
        self._active[session_id] = WatchedSession(
            session_id=session_id,
            project_dir=project_dir,
            thread_id=thread_id,
            title=title or session_id,
            model_id=model_id,
            dispatched_at=time.monotonic(),
            baseline_msg_count=baseline_msg_count,
            saw_busy=False,
        )

    def unwatch(self, session_id: str) -> None:
        self._active.pop(session_id, None)

    async def run_forever(self, interval: float = 3.0) -> None:
        while True:
            try:
                await self.poll_once()
                self._consecutive_errors = 0
            except asyncio.CancelledError:
                raise
            except Exception:
                self._consecutive_errors += 1
                if self._consecutive_errors == 1 or self._consecutive_errors % 10 == 0:
                    logger.exception(
                        "CodingSessionWatcher poll_once failed (consecutive=%d)",
                        self._consecutive_errors,
                    )
            await asyncio.sleep(interval)

    async def poll_once(self) -> None:
        # Auto-dispatch any queued mission tasks whose target/peer just came online or freed up
        if self.orchestrator is not None:
            active_missions = self.db.list_missions(status="running", limit=10)
            if any(
                t["status"] == "queued"
                for m in active_missions
                for t in (m.get("tasks") or [])
            ):
                await self.orchestrator.missions.dispatch_ready()

        now_wall = time.time()
        tracked = self.db.list_coding_sessions(limit=25)
        recent = [r for r in tracked if (now_wall - float(r.get("updated_at") or 0)) <= _RECENT_WINDOW_S]
        active_mission_tasks = (
            self.db.list_active_mission_tasks() if self.orchestrator is not None else []
        )
        active_mission_sids = {
            str(t["opencode_session_id"])
            for t in active_mission_tasks
            if t.get("opencode_session_id")
        }

        if not self._active and not recent and not active_mission_sids:
            return
        if not await self.opencode.healthy():
            return

        dirs: list[str | None] = [
            *(ws.project_dir for ws in self._active.values() if ws.project_dir),
            *(str(r["project_dir"]) for r in recent if r.get("project_dir")),
            *(str(t["worktree_dir"]) for t in active_mission_tasks if t.get("worktree_dir")),
        ]
        statuses = await self.opencode.get_all_statuses(dirs)
        permissions = await self.opencode.list_all_permissions(dirs)
        questions = await self.opencode.list_all_questions(dirs)

        # 1. Surface any new pending permission prompts immediately
        live_perm_ids: set[str] = set()
        perms_by_sid: dict[str, list[dict[str, Any]]] = {}
        for perm in permissions:
            pid = str(perm.get("id") or "")
            psid = str(perm.get("sessionID") or perm.get("session_id") or "")
            if psid:
                perms_by_sid.setdefault(psid, []).append(perm)
            if not pid:
                continue
            live_perm_ids.add(pid)
            if pid not in self._notified_permissions:
                self._notified_permissions.add(pid)
                await self._emit_permission(psid, perm)
        self._notified_permissions.intersection_update(live_perm_ids)

        # 1b. Surface questions agents asked through their question tool. The session
        # stays busy until one is answered, so without this it just looks slow.
        live_question_ids: set[str] = set()
        questions_by_sid: dict[str, list[dict[str, Any]]] = {}
        for q in questions:
            qid = str(q.get("id") or "")
            qsid = str(q.get("sessionID") or "")
            if qsid:
                questions_by_sid.setdefault(qsid, []).append(q)
            if not qid:
                continue
            live_question_ids.add(qid)
            if qid not in self._notified_questions:
                self._notified_questions.add(qid)
                await self._emit_question(qsid, q)
        self._notified_questions.intersection_update(live_question_ids)
        blocked_sids = set(perms_by_sid) | set(questions_by_sid)

        # 2. Register any running/busy sessions (including ones started outside chat)
        busy_now: set[str] = set()
        for sid, raw_st in statuses.items():
            st_type = raw_st.get("type") if isinstance(raw_st, dict) else str(raw_st)
            if st_type not in (None, "idle"):
                # A session blocked on a permission or question still reports busy;
                # only a busy session with neither has actually resumed.
                if self.orchestrator is not None and sid not in blocked_sids:
                    self.orchestrator.on_session_resumed(sid)
                busy_now.add(sid)
                if self._busy_last is not None and sid not in self._busy_last:
                    self._unhide_if_hidden(sid)
                if sid in self._active:
                    self._active[sid].saw_busy = True
                else:
                    rec = self.db.get_coding_session(sid)
                    if rec:
                        self._active[sid] = WatchedSession(
                            session_id=sid,
                            project_dir=str(rec.get("project_dir") or ""),
                            thread_id=rec.get("thread_id"),
                            title=str(rec.get("title") or sid),
                            model_id=str(rec.get("model_id") or ""),
                            dispatched_at=time.monotonic(),
                            baseline_msg_count=0,
                            saw_busy=True,
                        )

        self._busy_last = busy_now

        # 2b. Reconcile any mission tasks that were left 'running' across a server restart
        if not self._reconciled_startup and self.orchestrator is not None:
            await self._reconcile_mission_tasks(
                active_mission_tasks, statuses, {**perms_by_sid, **questions_by_sid},
            )
            self._reconciled_startup = True

        # 3. Check active sessions that have transitioned back to idle
        now_mono = time.monotonic()
        for sid, ws in list(self._active.items()):
            raw_st = statuses.get(sid)
            st_type = (raw_st.get("type") if isinstance(raw_st, dict) else str(raw_st)) if raw_st else "idle"
            if st_type != "idle":
                continue
            # Never declare complete while waiting on a permission prompt or a question
            if sid in blocked_sids:
                continue

            if not ws.saw_busy:
                elapsed = now_mono - ws.dispatched_at
                if elapsed < 2.0:
                    continue

            try:
                detail = await self.opencode.get_session_detail(sid, directory=ws.project_dir or None)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:
                    self._active.pop(sid, None)
                    if sid in active_mission_sids and self.orchestrator is not None:
                        await self.orchestrator.on_session_completed(
                            sid,
                            last_text="",
                            changed_files=[],
                            tool_errors=["OpenCode session no longer exists (HTTP 404)."],
                        )
                continue
            except httpx.HTTPError:
                continue

            if detail.get("permissions") or detail.get("questions"):
                continue

            messages = detail.get("messages") or []
            if not ws.saw_busy:
                last_text, last_errs = _extract_last_assistant(messages)
                has_new_reply = len(messages) > ws.baseline_msg_count and bool(last_text or last_errs)
                if not has_new_reply:
                    if (
                        sid not in active_mission_sids
                        and (now_mono - ws.dispatched_at) >= _NO_ACTIVITY_DROP_S
                    ):
                        self._active.pop(sid, None)
                    continue

            self._active.pop(sid, None)
            await self._emit_completion(ws, detail)

    async def _reconcile_mission_tasks(
        self,
        active_tasks: list[dict[str, Any]],
        statuses: dict[str, Any],
        perms_by_sid: dict[str, list[dict[str, Any]]],
    ) -> None:
        """Reconcile mission tasks whose OpenCode sessions finished or disappeared while JARVIS was down."""
        for task in active_tasks:
            if task.get("status") == "in_review":
                # Its review wakeup died with the old process; start it again.
                if self.orchestrator is not None:
                    self.orchestrator.resume_review(task)
                continue
            sid = str(task.get("opencode_session_id") or "")
            if not sid or sid in self._active or perms_by_sid.get(sid):
                continue
            raw_st = statuses.get(sid)
            st_type = (raw_st.get("type") if isinstance(raw_st, dict) else str(raw_st)) if raw_st else "idle"
            rec = self.db.get_coding_session(sid)
            pdir = str(task.get("worktree_dir") or (rec or {}).get("project_dir") or "")
            ws = WatchedSession(
                session_id=sid,
                project_dir=pdir,
                thread_id=(rec or {}).get("thread_id"),
                title=str(task.get("title") or sid),
                model_id=str(task.get("model_id") or ""),
                dispatched_at=time.monotonic(),
                baseline_msg_count=0,
                saw_busy=True,
            )
            if st_type != "idle":
                self._active[sid] = ws
                continue
            try:
                detail = await self.opencode.get_session_detail(sid, directory=pdir or None)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404 and self.orchestrator is not None:
                    logger.warning(
                        "Reconciling lost OpenCode session %s for mission task %s",
                        sid,
                        task["id"],
                    )
                    await self.orchestrator.on_session_completed(
                        sid,
                        last_text="",
                        changed_files=[],
                        tool_errors=["OpenCode session no longer exists (lost across restart)."],
                    )
                continue
            except httpx.HTTPError:
                continue

            if detail.get("permissions") or detail.get("questions"):
                self._active[sid] = ws
                continue
            logger.info("Reconciling completed mission task %s (session %s) after restart", task["id"], sid)
            await self._emit_completion(ws, detail)

    def _resolve_target_thread(self, preferred_thread_id: str | None) -> str | None:
        if preferred_thread_id and self.db.get_thread(preferred_thread_id):
            return preferred_thread_id
        threads = self.db.list_threads(limit=1)
        return str(threads[0]["id"]) if threads else None

    async def _summarize_with_warm_model(
        self,
        *,
        project_name: str,
        title: str,
        last_text: str,
        changed_files: list[str],
        tool_errors: list[str],
    ) -> str | None:
        """Ask J.A.R.V.I.S. for a 1–2 sentence debrief ONLY if his model is already resident."""
        settings = self.db.get_settings()
        model_id = str(settings.get("default_model") or "")
        if not model_id:
            return None
        try:
            snap = await asyncio.to_thread(self.telemetry.snapshot, include_services=False)
        except Exception:
            return None
        if model_id not in (snap.get("loaded_models") or []):
            return None

        files_str = ", ".join(changed_files[:12]) if changed_files else "(none)"
        errs_str = "; ".join(tool_errors[:3]) if tool_errors else "(none)"
        prompt = (
            f"Project: {project_name}\n"
            f"Task: {title}\n"
            f"Changed files ({len(changed_files)}): {files_str}\n"
            f"Tool errors: {errs_str}\n"
            f"Coding agent final message:\n{last_text[:1800]}\n\n"
            "Give the user a crisp 1–2 sentence J.A.R.V.I.S. spoken debrief reporting that the "
            "coding session finished, what it accomplished or failed on, and how many files changed. "
            "Plain prose only, no markdown lists, lead with a short opening clause."
        )
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": str(settings.get("system_prompt") or "")},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 140,
            "stream": False,
        }
        try:
            async with httpx.AsyncClient(base_url=self.config.swap_base_url, timeout=15.0) as client:
                resp = await client.post("/v1/chat/completions", json=payload)
                if resp.status_code != 200:
                    return None
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                content = str((choice.get("message") or {}).get("content") or "").strip()
                return content or None
        except (httpx.HTTPError, ValueError):
            return None

    async def _emit_completion(self, ws: WatchedSession, detail: dict[str, Any]) -> None:
        changed_files = [
            str(d.get("file") or d.get("path") or "")
            for d in (detail.get("diffs") or [])
            if d.get("file") or d.get("path")
        ]
        last_text, tool_errors = _extract_last_assistant(detail.get("messages") or [])

        # If this session belongs to a multi-agent mission, let the orchestrator unlock
        # dependent DAG tasks and coordinate the swarm debrief instead of spamming solo debriefs.
        if self.orchestrator is not None:
            handled = await self.orchestrator.on_session_completed(
                ws.session_id,
                last_text=last_text,
                changed_files=changed_files,
                tool_errors=tool_errors,
            )
            if handled:
                return

        settings = self.db.get_settings()
        notify_mode = str(settings.get("agent_notify_mode") or "vocal")
        project_name = Path(ws.project_dir).name if ws.project_dir else "your project"

        summary = await self._summarize_with_warm_model(
            project_name=project_name,
            title=ws.title,
            last_text=last_text,
            changed_files=changed_files,
            tool_errors=tool_errors,
        )
        if not summary:
            summary = format_fallback_debrief(project_name, ws.title, last_text, changed_files, tool_errors)

        thread_id = self._resolve_target_thread(ws.thread_id)
        if thread_id:
            msg = self.db.add_message(
                thread_id,
                "assistant",
                summary,
                meta={
                    "proactive": True,
                    "kind": "coding_completed",
                    "session_id": ws.session_id,
                    "project": project_name,
                    "changed_files": changed_files[:20],
                },
            )
            self.publish("message_added", {"thread_id": thread_id, "message": msg})

        self.publish(
            "coding_session_completed",
            {
                "session_id": ws.session_id,
                "title": ws.title,
                "project": project_name,
                "project_dir": ws.project_dir,
                "changed_files": changed_files[:20],
                "has_errors": bool(tool_errors),
                "summary": summary,
                "thread_id": thread_id,
                "notify_mode": notify_mode,
            },
        )

    async def _emit_question(self, session_id: str, question: dict[str, Any]) -> None:
        settings = self.db.get_settings()
        notify_mode = str(settings.get("agent_notify_mode") or "vocal")
        ws = self._active.get(session_id)
        rec = self.db.get_coding_session(session_id) if session_id else None
        pdir = (ws.project_dir if ws else "") or str((rec or {}).get("project_dir") or "")
        project_name = Path(pdir).name if pdir else "the active coding session"
        items = question.get("questions") or []
        first = items[0] if items else {}
        asked = str(first.get("question") or "a question").strip()
        options = "; ".join(str(o.get("label") or "") for o in (first.get("options") or [])[:4])
        more = f" (+{len(items) - 1} more)" if len(items) > 1 else ""
        opts = f" Options: {options}." if options else ""
        mission_ctx = (
            self.orchestrator.on_session_question(session_id, question)
            if self.orchestrator is not None
            else None
        )
        if mission_ctx:
            m_rec, t_rec = mission_ctx
            tgt = t_rec.get("resolved_target") or t_rec.get("target") or ""
            summary = (
                f"Sir, mission '{m_rec['title']}' worker '{t_rec['role']}'"
                f"{f' on {tgt}' if tgt else ''} asks: {asked}{more}{opts}"
            )
        else:
            summary = f"Sir, the coding agent on {project_name} asks: {asked}{more}{opts}"

        preferred_tid = (ws.thread_id if ws else None) or (rec.get("thread_id") if rec else None)
        thread_id = self._resolve_target_thread(preferred_tid)
        qid = str(question.get("id") or "")
        if thread_id:
            msg = self.db.add_message(
                thread_id,
                "assistant",
                summary,
                meta={
                    "proactive": True,
                    "kind": "coding_question",
                    "session_id": session_id,
                    "question_id": qid,
                    "project": project_name,
                },
            )
            self.publish("message_added", {"thread_id": thread_id, "message": msg})

        self.publish(
            "coding_question",
            {
                "session_id": session_id,
                "question_id": qid,
                "question": asked,
                "project": project_name,
                "summary": summary,
                "thread_id": thread_id,
                "notify_mode": notify_mode,
            },
        )

    async def _emit_permission(self, session_id: str, perm: dict[str, Any]) -> None:
        settings = self.db.get_settings()
        notify_mode = str(settings.get("agent_notify_mode") or "vocal")
        ws = self._active.get(session_id)
        rec = self.db.get_coding_session(session_id) if session_id else None
        pdir = (ws.project_dir if ws else "") or str((rec or {}).get("project_dir") or "")
        project_name = Path(pdir).name if pdir else "the active coding session"
        desc = str(perm.get("title") or perm.get("permission") or perm.get("id") or "an action").strip()
        mission_ctx = (
            self.orchestrator.on_session_permission(session_id)
            if self.orchestrator is not None
            else None
        )
        if mission_ctx:
            m_rec, t_rec = mission_ctx
            tgt = t_rec.get("resolved_target") or t_rec.get("target") or ""
            summary = (
                f"Sir, mission '{m_rec['title']}' worker '{t_rec['role']}'"
                f"{f' on {tgt}' if tgt else ''} is waiting for permission to run: {desc}."
            )
        else:
            summary = f"Sir, the coding agent on {project_name} is waiting for permission to run: {desc}."

        preferred_tid = (ws.thread_id if ws else None) or (rec.get("thread_id") if rec else None)
        thread_id = self._resolve_target_thread(preferred_tid)
        if thread_id:
            msg = self.db.add_message(
                thread_id,
                "assistant",
                summary,
                meta={
                    "proactive": True,
                    "kind": "coding_permission",
                    "session_id": session_id,
                    "permission_id": str(perm.get("id") or ""),
                    "project": project_name,
                },
            )
            self.publish("message_added", {"thread_id": thread_id, "message": msg})

        self.publish(
            "coding_permission_needed",
            {
                "session_id": session_id,
                "permission_id": str(perm.get("id") or ""),
                "title": desc,
                "project": project_name,
                "summary": summary,
                "thread_id": thread_id,
                "notify_mode": notify_mode,
            },
        )
