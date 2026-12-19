"""Background OpenCode coding-session watcher for proactive J.A.R.V.I.S. debriefs."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from jarvis.server.agent_activity import recent_calls, repeated_results
from jarvis.server.config import ServerConfig
from jarvis.server.db import JarvisDB
from jarvis.server.opencode import OpenCodeClient
from jarvis.server.telemetry import TelemetryCollector

logger = logging.getLogger("jarvis.watcher")

_RECENT_WINDOW_S = 6 * 3600.0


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
    attempt: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: str = "starting"
    progress: float = field(default_factory=time.time)
    observed: float = 0
    next_check: float = 0
    fingerprint: str = ""
    visibility: str = ""
    failures: int = 0
    alerted: bool = False
    baseline_id: str = ""
    last_checkin: float = field(default_factory=time.time)


def outcome(messages):
    """Never use a previous assistant answer as proof of completion."""
    if not messages:
        return None
    last = messages[-1]
    info = last.get("info") or {}
    if info.get("role") != "assistant":
        return None
    if info.get("error"):
        error = info["error"]
        name = error.get("name") if isinstance(error, dict) else None
        return "", [f"OpenCode worker error: {name or 'unknown'}"]
    finish = info.get("finish")
    if finish in ("length", "error", "content-filter", "cancelled", "aborted"):
        return "", [f"OpenCode stopped: {finish}"]
    if finish and finish not in ("stop", "end_turn"):
        return None
    if "time" in info and not (info.get("time") or {}).get("completed"):
        return None
    if any(
        p.get("type") == "tool" and (p.get("state") or {}).get("status") in ("pending", "running")
        for p in last.get("parts") or []
    ):
        return None
    text, errors = _extract_last_assistant([last])
    if errors or text:
        return text, errors
    if finish:
        return "", ["OpenCode returned an empty final answer"]
    return None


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
        line.strip() for line in text.splitlines() if line.strip() and not line.strip().startswith("```")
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
        self._active = {r["session_id"]: WatchedSession(**r) for r in db.watches()}
        for ws in self._active.values():
            ws.dispatched_at = time.monotonic() - max(2, time.time() - ws.progress)
            ws.next_check = 0
            ws.visibility = ""  # OpenCode may have reloaded while JARVIS was offline.
        self.last_poll = 0.0
        self._dispatch = None
        self._slots = asyncio.Semaphore(6)
        self._checking = {}
        self._reviews = set()
        self._startup = True
        self.traffic = None
        self._notified_permissions: set[str] = set()
        self._notified_questions: set[str] = set()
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
        baseline_id: str = "",
    ) -> Callable[[], None]:
        self._active[session_id] = WatchedSession(
            session_id=session_id,
            project_dir=project_dir,
            thread_id=thread_id,
            title=title or session_id,
            model_id=model_id,
            dispatched_at=time.monotonic(),
            baseline_msg_count=baseline_msg_count,
            saw_busy=False,
            baseline_id=baseline_id,
        )
        ws = self._active[session_id]
        self.db.save_watch(asdict(ws), replace=True)

        def accepted():
            if self._active.get(session_id) is ws:
                self._state(ws, "accepted")

        return accepted

    def unwatch(self, session_id: str) -> None:
        ws = self._active.pop(session_id, None)
        if ws:
            self.db.save_watch(dict(asdict(ws), state="closed"), finish=True)

    def request_check(self, sid):
        ws = self._active.get(sid)
        if not ws:
            return False
        ws.visibility = ""
        ws.next_check = 0
        return True

    def snapshot(self):
        now = time.time()
        return {
            "last_poll": self.last_poll,
            "errors": self._consecutive_errors,
            "sessions": {
                sid: {
                    "state": ws.state,
                    "last_progress": ws.progress,
                    "age": int(max(0, now - ws.progress)),
                    "next_check": ws.next_check,
                    "observed": ws.observed,
                    "alert": ws.alerted,
                }
                for sid, ws in self._active.items()
            },
        }

    def _state(self, ws, state, alert=False):
        changed = ws.alerted != alert
        ws.state, ws.alerted = state, alert
        notice = ""
        if changed and ws.thread_id:
            notice = f"Agent {ws.title}: {state}. " + (
                "I will keep checking without resending the prompt." if alert else "Monitoring updated."
            )
        if not self.db.save_watch(asdict(ws), notice=notice):
            return
        if changed:
            self.publish(
                "agent_supervision",
                {"session_id": ws.session_id, "state": state, "alert": alert, "title": ws.title},
            )

    async def _schedule(self):
        try:
            if self.orchestrator and any(
                t["status"] == "queued"
                for m in self.db.list_missions(status="running", limit=-1)
                for t in m["tasks"]
            ):
                await self.orchestrator.missions.dispatch_ready()
        except Exception:
            logger.exception("Queue dispatch failed; watcher continues")

    async def run_forever(self, interval: float = 3.0) -> None:
        while True:
            try:
                if self._dispatch is None or self._dispatch.done():
                    self._dispatch = asyncio.create_task(self._schedule())
                await self.poll_once(schedule=False)
                self._consecutive_errors = 0
            except asyncio.CancelledError:
                if self._dispatch:
                    self._dispatch.cancel()
                raise
            except Exception:
                self._consecutive_errors += 1
                if self._consecutive_errors == 1 or self._consecutive_errors % 10 == 0:
                    logger.exception(
                        "CodingSessionWatcher poll_once failed (consecutive=%d)",
                        self._consecutive_errors,
                    )
            await asyncio.sleep(interval)

    async def poll_once(self, schedule=True) -> None:
        if schedule:
            await self._schedule()
        self.last_poll = time.time()
        now_wall = time.time()
        tracked = self.db.list_coding_sessions(limit=25)
        recent = [r for r in tracked if (now_wall - float(r.get("updated_at") or 0)) <= _RECENT_WINDOW_S]
        active_mission_tasks = self.db.list_active_mission_tasks() if self.orchestrator is not None else []
        active_mission_sids = {
            str(t["opencode_session_id"]) for t in active_mission_tasks if t.get("opencode_session_id")
        }

        for sid in list(self._active):
            task = self.db.get_mission_task_by_session(sid)
            if task and task["status"] == "aborted":
                self.unwatch(sid)
        if self._startup and self.orchestrator:
            for state in ("reviewing", "running"):
                for mission in self.db.list_missions(status=state, limit=-1):
                    states = {task["status"] for task in mission["tasks"]}
                    if state == "reviewing" and "in_review" not in states:
                        self.db.hold_mission(
                            mission["id"], "Coordinator interrupted by restart. Check worker status."
                        )
                    elif states and states <= {"done", "failed", "aborted"}:
                        self.db.hold_mission(
                            mission["id"], "Workers stopped before final coordination. Review results."
                        )
                    elif any(
                        t["status"] == "running" and not t.get("opencode_session_id")
                        for t in mission["tasks"]
                    ):
                        self.db.hold_mission(
                            mission["id"], "Missing worker session. Inspect before retrying."
                        )
            self._startup = False
        if not self._active and not recent and not active_mission_sids and not active_mission_tasks:
            return
        for task in active_mission_tasks:
            sid = task.get("opencode_session_id")
            if task["status"] == "in_review":
                mission = self.db.get_mission(task["mission_id"])
                if not mission or mission["status"] not in ("running", "reviewing"):
                    continue
                if task["id"] not in self._reviews and not self.orchestrator.has_review(task):
                    self.orchestrator.resume_review(task)
                    self._reviews.add(task["id"])
                continue
            if (
                not sid
                or sid in self._active
                or (
                    task["status"] == "waiting_input"
                    and (task.get("result_summary") or "").startswith("Asked:")
                )
            ):
                continue
            rec = self.db.get_coding_session(sid) or {}
            self.mark_dispatched(
                session_id=sid,
                project_dir=task.get("worktree_dir") or rec.get("project_dir", ""),
                title=task.get("title", ""),
                model_id=task.get("model_id") or rec.get("model_id", ""),
                thread_id=rec.get("thread_id")
                or (self.db.get_mission(task["mission_id"]) or {}).get("thread_id"),
            )
            ws = self._active[sid]
            ws.saw_busy = True
            ws.state = "reattached"
            self.db.save_watch(asdict(ws))
        if not await self.opencode.healthy():
            for ws in self._active.values():
                ws.next_check = time.time() + 3
                self._state(ws, "OpenCode unavailable", True)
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
                await self._emit_permission(psid, perm)
                self._notified_permissions.add(pid)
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
                await self._emit_question(qsid, q)
                self._notified_questions.add(qid)
        self._notified_questions.intersection_update(live_question_ids)
        blocked_sids = set(perms_by_sid) | set(questions_by_sid)

        # 2. Register any running/busy sessions (including ones started outside chat)
        busy_now: set[str] = set()
        for sid, raw_st in statuses.items():
            st_type = raw_st.get("type") if isinstance(raw_st, dict) else str(raw_st)
            if st_type not in (None, "idle"):
                # A session blocked on a permission or question still reports busy;
                # only a busy session with neither has actually resumed.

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
                        self.db.save_watch(asdict(self._active[sid]), replace=True)

        self._busy_last = busy_now

        async def check(ws):
            sid = ws.session_id
            if sid in blocked_sids:
                ws.progress = ws.observed = time.time()
                ws.next_check = time.time() + 3
                self._state(ws, "waiting for permission" if sid in perms_by_sid else "waiting for input")
                return
            busy = sid in busy_now
            if (
                ws.next_check > time.time()
                and (busy or ws.failures)
                and not ws.state.startswith("waiting for")
            ):
                return
            if not busy and not ws.saw_busy and time.monotonic() - ws.dispatched_at < 2:
                return
            try:
                await self._observe(ws, busy)
            except Exception as exc:
                ws.failures += 1
                ws.next_check = time.time() + min(60, 2 ** min(ws.failures, 6))
                logger.warning(
                    "Worker observation failed attempt=%s error=%s", ws.attempt, type(exc).__name__
                )
                self._state(ws, "observation failed, retrying", ws.failures >= 2 or ws.alerted)

        if schedule:
            await asyncio.gather(*(check(ws) for ws in list(self._active.values())))
        else:
            for sid, job in list(self._checking.items()):
                if job.done():
                    del self._checking[sid]
                    if not job.cancelled() and job.exception():
                        logger.error("Worker observation crashed: %s", type(job.exception()).__name__)
            for sid, ws in self._active.items():
                if sid not in self._checking:
                    self._checking[sid] = asyncio.create_task(check(ws))

    async def shutdown(self):
        jobs = list(self._checking.values())
        if self._dispatch:
            jobs.append(self._dispatch)
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)

    async def _observe(self, ws, busy):
        sid = ws.session_id
        observe = (
            self.opencode.observe_session
            if hasattr(type(self.opencode), "observe_session")
            else self.opencode.get_session_detail
        )
        try:
            async with self._slots:
                detail = await asyncio.wait_for(observe(sid, directory=ws.project_dir or None), 35)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404 or busy:
                raise
            if self._active.get(sid) is ws:
                await self._finish(
                    ws, {}, ("", ["OpenCode session lost across restart or deleted (HTTP 404)."])
                )
            return
        if self._active.get(sid) is not ws:
            return
        now = time.time()
        ws.observed = now
        if detail.get("permissions") or detail.get("questions"):
            self._state(ws, "waiting for input")
            return
        messages = detail.get("messages") or []
        if ws.baseline_id:
            start = next(
                (i + 1 for i, m in enumerate(messages) if m.get("info", {}).get("id") == ws.baseline_id), None
            )
            if start is None:
                raise ValueError("missing dispatch baseline")
        else:
            start = ws.baseline_msg_count
        fresh = messages[start:]
        current = (detail.get("status") or {}).get("type", "idle")
        busy = busy or current != "idle"
        if busy and self.orchestrator:
            self.orchestrator.on_session_resumed(sid)
        result = None if busy else outcome(fresh)
        if result:
            users = [m["info"] for m in fresh if m.get("info", {}).get("role") == "user"]
            parent = fresh[-1]["info"].get("parentID")
            if (ws.baseline_id and not users) or (parent and (not users or parent != users[-1].get("id"))):
                result = None
        if result:
            await self._finish(ws, detail, result)
            return
        if fresh:
            fingerprint = hashlib.sha256(
                json.dumps([len(fresh), fresh[-1]], sort_keys=True).encode()
            ).hexdigest()
            if fingerprint != ws.fingerprint:
                ws.progress, ws.fingerprint = now, fingerprint
                ws.visibility = ""
        ws.failures = 0
        ws.next_check = now + (30 if busy else 3)
        elapsed = now - ws.progress
        if not fresh:
            elapsed = max(elapsed, time.monotonic() - ws.dispatched_at)
        state = "working" if busy else "awaiting final reply"
        if current == "retry":
            state = "OpenCode retrying"
        elif fresh and any(
            p.get("type") == "tool" and (p.get("state") or {}).get("status") == "running"
            for p in fresh[-1].get("parts", [])
        ):
            state = "tool running"
        unanswered = not busy and bool(fresh) and all(
            m.get("info", {}).get("role") == "user" for m in fresh
        )
        if unanswered:
            state = "idle · prompt saved without an assistant reply"
        alert = elapsed >= (120 if unanswered or (not fresh and not busy) else 300)
        if (
            alert and unanswered and (detail.get("status") or {}).get("type") == "idle"
            and detail.get("diffs_available") and detail.get("diffs") == []
            and all(m.get("info", {}).get("role") == "user" for m in messages)
            and self.db.save_watch(
                dict(asdict(ws), state="role reassigned"), finish=True, retire_reassigned=True,
                notice=(
                    f"Stopped monitoring {ws.title}. Another session took over this mission role. "
                    "The previous session and its files are still available."
                    if ws.alerted and ws.thread_id else ""
                ),
            )
        ):
            self._active.pop(sid, None)
            self.publish("agent_supervision", {
                "session_id": sid, "state": "role reassigned", "alert": False, "title": ws.title,
            })
            return
        if alert and unanswered and ws.model_id:
            if not ws.visibility:
                ws.visibility = await self.opencode.model_visibility(
                    ws.model_id, directory=ws.project_dir or None
                )
                if self._active.get(sid) is not ws:
                    return
            if ws.visibility in ("model missing", "provider missing", "provider disconnected"):
                state += f" · OpenCode {ws.visibility}"
        if alert:
            state = f"{state} · no recent progress" if fresh or busy else "dispatch unconfirmed"
        # Flag a loop even when new tool messages continually reset the activity clock.
        recent = recent_calls(fresh, limit=12)
        calls = recent[-3:]
        if len(calls) == 3 and all(
            p.get("tool") == calls[0].get("tool")
            and p.get("state", {}).get("input") == calls[0].get("state", {}).get("input")
            and p.get("state", {}).get("status") == "error"
            for p in calls
        ):
            state, alert = "repeated tool failure", True
        elif repeated_results(recent):
            state, alert = "repeated commands or reads with identical results", True
        if alert and ws.model_id and self.traffic and state != "repeated tool failure":
            # Model-level telemetry is context only. Another session can share this model.
            try:
                traffic = await asyncio.to_thread(self.traffic.get)
                model = traffic["models"].get(ws.model_id, {})
                if model.get("processing"):
                    state += " (model processing)"
                elif model.get("state") in ("loading", "starting", "stopping"):
                    state += " (model switching)"
            except Exception:
                logger.debug("No traffic context for alert")
            if self._active.get(sid) is not ws:
                return
        if now - ws.last_checkin >= 900:
            ws.last_checkin = now
            logger.info("Worker check-in attempt=%s state=%s", ws.attempt, state)
        self._state(ws, state, alert)

    async def _finish(self, ws, detail, result):
        await self._emit_completion(ws, detail, result)
        if self._active.get(ws.session_id) is ws:
            if ws.alerted:
                self._state(ws, "worker finished")
            self.unwatch(ws.session_id)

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

    async def _emit_completion(self, ws: WatchedSession, detail: dict[str, Any], result) -> None:
        changed_files = [
            str(d.get("file") or d.get("path") or "")
            for d in (detail.get("diffs") or [])
            if d.get("file") or d.get("path")
        ]
        last_text, tool_errors = result

        # If this session belongs to a multi-agent mission, let the orchestrator unlock
        # dependent DAG tasks and coordinate the swarm debrief instead of spamming solo debriefs.
        if self.orchestrator is not None:
            handled = await self.orchestrator.on_session_completed(
                ws.session_id,
                last_text=last_text,
                changed_files=changed_files,
                tool_errors=tool_errors,
                attempt=ws.attempt,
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
        if self._active.get(ws.session_id) is not ws:
            return
        if thread_id:
            msg = self.db.add_message(
                thread_id,
                "assistant",
                summary,
                message_id=ws.attempt,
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
            self.orchestrator.on_session_permission(session_id) if self.orchestrator is not None else None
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
