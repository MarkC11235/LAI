"""Event-driven J.A.R.V.I.S. coordinator loop for multi-agent mini-swarms.

Hooks into CodingSessionWatcher: when a mission worker finishes or fails, the
orchestrator immediately updates task state, unlocks any ready downstream DAG
tasks, and—on worker failure or terminal mission completion—wakes J.A.R.V.I.S.
on SYCL0 for a bounded tool-enabled coordination turn.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from typing import Any

import httpx

from jarvis.server.config import ServerConfig
from jarvis.server.db import JarvisDB
from jarvis.server.missions import MissionManager
from jarvis.server.tools import ToolRuntime

MAX_COORDINATOR_TOOL_ROUNDS = 4
_COORDINATOR_ALLOWED_TOOLS = frozenset({
    "get_mission_status",
    "update_mission",
    "merge_mission",
    "abort_mission",
    "inspect_coding_session",
    "inspect_worktree_diff",
    "read_project_file",
    "inspect_project_git",
})


def _brief_snippet(text: str, limit: int = 220) -> str:
    lines = [
        ln.strip()
        for ln in text.splitlines()
        if ln.strip() and not ln.strip().startswith("```")
    ]
    joined = " ".join(lines)
    if len(joined) <= limit:
        return joined
    return joined[:limit].rstrip() + "..."


def format_mission_fallback_debrief(
    mission: dict[str, Any],
    *,
    trigger: str,
    failed_roles: list[str],
    conflicts: dict[str, list[str]],
) -> str:
    """Deterministic J.A.R.V.I.S.-voiced debrief when the coordinator model is unavailable."""
    tasks = mission.get("tasks") or []
    done_count = sum(1 for t in tasks if t["status"] == "done")
    total = len(tasks)
    title = mission.get("title") or mission.get("id")
    if failed_roles:
        return (
            f"Sir, mission '{title}' hit a snag on {', '.join(failed_roles)} "
            f"({done_count}/{total} tasks done). Open the Agents tab to inspect or retry."
        )
    if conflicts:
        conflict_roles = ", ".join(conflicts)
        return (
            f"Sir, all {total} workers on mission '{title}' have finished, but merge conflicts were "
            f"detected on {conflict_roles}. Review the branches in the Agents tab before merging."
        )
    if mission.get("status") == "completed":
        return f"Sir, mission '{title}' is complete ({done_count}/{total} tasks finished and integrated)."
    return (
        f"Sir, all {total} workers on mission '{title}' have finished cleanly ({done_count}/{total} done, "
        f"{trigger.replace('_', ' ')}). Branches are ready for your review and merge in the Agents tab."
    )


class MissionOrchestrator:
    """Per-mission single-flight event coordinator backed by J.A.R.V.I.S. on SYCL0."""

    def __init__(
        self,
        *,
        config: ServerConfig,
        db: JarvisDB,
        missions: MissionManager,
        tools: ToolRuntime,
        publish: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.missions = missions
        self.tools = tools
        self.publish = publish
        self._locks: dict[str, asyncio.Lock] = {}

    def _lock_for(self, mission_id: str) -> asyncio.Lock:
        lock = self._locks.get(mission_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[mission_id] = lock
        return lock

    def _emit(self, event: str, payload: dict[str, Any]) -> None:
        if self.publish:
            self.publish(event, payload)

    def _resolve_thread(self, preferred: str | None) -> str | None:
        if preferred and self.db.get_thread(preferred):
            return preferred
        threads = self.db.list_threads(limit=1)
        return str(threads[0]["id"]) if threads else None

    def on_session_resumed(self, session_id: str) -> None:
        task = self.db.get_mission_task_by_session(session_id)
        if not task or task["status"] != "waiting_permission":
            return
        self.db.update_mission_task(task["id"], status="running")
        mission = self.db.get_mission(task["mission_id"])
        if mission:
            self._emit("mission_updated", {"mission": mission})

    def on_session_permission(self, session_id: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
        task = self.db.get_mission_task_by_session(session_id)
        if not task:
            return None
        self.db.update_mission_task(task["id"], status="waiting_permission")
        mission = self.db.get_mission(task["mission_id"])
        if mission:
            self._emit("mission_updated", {"mission": mission})
            return mission, task
        return None

    async def on_session_completed(
        self,
        session_id: str,
        *,
        last_text: str,
        changed_files: list[str],
        tool_errors: list[str],
    ) -> bool:
        """Handle completion of an OpenCode session. Returns True if it belonged to a mission."""
        task = self.db.get_mission_task_by_session(session_id)
        if not task:
            return False

        mission_id = str(task["mission_id"])
        async with self._lock_for(mission_id):
            mission = self.db.get_mission(mission_id)
            if not mission or mission["status"] in ("aborted", "completed"):
                return True

            failed = bool(tool_errors)
            summary = _brief_snippet(tool_errors[0] if failed else (last_text or "Completed."))
            self.db.update_mission_task(
                task["id"],
                status="failed" if failed else "done",
                result_summary=summary,
                changed_files=changed_files[:40],
                error="; ".join(tool_errors[:3]) if failed else "",
                completed_at=time.time(),
            )

            # Immediately unlock any dependent DAG tasks or queued overflow tasks
            dispatched = await self.missions.dispatch_ready(mission_id)
            mission = self.db.get_mission(mission_id) or mission
            self._emit("mission_updated", {"mission": mission})

            tasks = mission.get("tasks") or []
            active_tasks = [t for t in tasks if t["status"] in ("queued", "running", "waiting_permission")]

            if failed:
                await self._wake_coordinator(mission_id, trigger="task_failed", trigger_role=task["role"])
            elif not active_tasks:
                await self._wake_coordinator(
                    mission_id, trigger="all_tasks_finished", trigger_role=task["role"],
                )
            elif dispatched:
                # Downstream stage started cleanly; keep working silently until done or failed
                pass

            return True

    async def _wake_coordinator(
        self,
        mission_id: str,
        *,
        trigger: str,
        trigger_role: str,
    ) -> None:
        mission = self.db.get_mission(mission_id)
        if not mission or mission["status"] in ("aborted", "completed"):
            return

        status_bundle = await asyncio.to_thread(self.missions.get_mission_status, mission_id)
        mission = status_bundle["mission"]
        wt_checks = status_bundle.get("worktrees") or {}
        conflicts = {
            role: info["merge_check"]["conflicts"]
            for role, info in wt_checks.items()
            if not info.get("merge_check", {}).get("clean", True)
        }
        failed_roles = [t["role"] for t in (mission.get("tasks") or []) if t["status"] == "failed"]

        cur_turns = int(mission.get("coordinator_turns") or 0)
        max_turns = int(mission.get("max_turns") or 8)
        if cur_turns >= max_turns:
            final_status = "failed" if failed_roles else "awaiting_user"
            mission = self.db.update_mission(mission_id, status=final_status) or mission
            debrief = (
                f"Sir, mission '{mission['title']}' reached its coordinator turn limit ({max_turns}). "
                + format_mission_fallback_debrief(
                    mission, trigger=trigger, failed_roles=failed_roles, conflicts=conflicts,
                )
            )
            self._post_debrief(mission, debrief, failed=bool(failed_roles))
            return

        self.db.update_mission(mission_id, coordinator_turns=cur_turns + 1, status="reviewing")

        debrief = await self._run_coordinator_llm(
            mission_id=mission_id,
            status_bundle=status_bundle,
            trigger=trigger,
            trigger_role=trigger_role,
        )

        # Re-read after coordinator tool calls (it may have added/retried tasks or merged!)
        refreshed = self.db.get_mission(mission_id) or mission
        tasks = refreshed.get("tasks") or []
        still_active = any(t["status"] in ("queued", "running", "waiting_permission") for t in tasks)
        still_failed = [t["role"] for t in tasks if t["status"] == "failed"]

        if still_active:
            if refreshed["status"] == "reviewing":
                refreshed = self.db.update_mission(mission_id, status="running") or refreshed
            self._emit("mission_updated", {"mission": refreshed})
            # If the coordinator spawned a retry or follow-up task, only post if it wrote an update
            if debrief:
                self._post_debrief(refreshed, debrief, failed=False, final=False)
            return

        # Terminal state: no active tasks remain
        if refreshed["status"] == "reviewing":
            next_status = "failed" if still_failed else "awaiting_user"
            refreshed = self.db.update_mission(mission_id, status=next_status) or refreshed

        if not debrief:
            debrief = format_mission_fallback_debrief(
                refreshed, trigger=trigger, failed_roles=still_failed, conflicts=conflicts,
            )
        self.db.update_mission(mission_id, summary=debrief)
        refreshed = self.db.get_mission(mission_id) or refreshed
        self._post_debrief(refreshed, debrief, failed=bool(still_failed), final=True)

    async def _run_coordinator_llm(
        self,
        *,
        mission_id: str,
        status_bundle: dict[str, Any],
        trigger: str,
        trigger_role: str,
    ) -> str | None:
        settings = self.db.get_settings()
        model_id = str(settings.get("default_model") or "")
        if not model_id:
            return None

        mission = status_bundle["mission"]
        mode = str(mission.get("mode") or "supervised")
        tasks = mission.get("tasks") or []
        wt_checks = status_bundle.get("worktrees") or {}

        task_lines = []
        for t in tasks:
            wt = wt_checks.get(t["role"])
            merge_note = ""
            if wt:
                mc = wt.get("merge_check") or {}
                merge_note = (
                    " | merge=CLEAN"
                    if mc.get("clean", True)
                    else f" | merge=CONFLICTS({', '.join(mc.get('conflicts', [])[:5])})"
                )
            err_note = f" | error={t['error']}" if t.get("error") else ""
            task_lines.append(
                f"- role={t['role']} status={t['status']} target={t.get('resolved_target') or t['target']} "
                f"branch={t.get('branch_name') or 'main'}{merge_note}{err_note}\n"
                f"  summary: {t.get('result_summary') or '(none)'}"
            )

        mode_guidance = (
            "Mode is AUTONOMOUS: if all tasks succeeded and merge checks are CLEAN, call "
            "merge_mission(mission_id=..., cleanup=true) to integrate them now, then report completion. "
            "If a task failed or conflicts exist, you may use update_mission(retry_task=...) or "
            "add_tasks to fix it, or report clearly to the user."
            if mode == "autonomous"
            else (
                "Mode is SUPERVISED: do NOT merge automatically. If a task failed and a clean retry "
                "on a stronger node makes sense, you may call update_mission(retry_task=...). "
                "Otherwise verify status, summarize what each agent produced and whether merges are "
                "clean, and tell the user the branches are ready to review and merge in the Agents tab."
            )
        )

        coord_prompt = (
            f"[Internal coordinator wakeup — do not echo bracketed tags]\n"
            f"Mission ID: {mission_id}\n"
            f"Title: {mission['title']}\n"
            f"Goal: {mission['goal']}\n"
            f"Project: {mission['project']} | Mode: {mode}\n"
            f"Trigger: {trigger} (worker role: {trigger_role})\n"
            f"Workers:\n" + "\n".join(task_lines) + "\n\n"
            f"{mode_guidance}\n"
            "Finish with a crisp 1–3 sentence J.A.R.V.I.S. plain-prose debrief for the user."
        )

        all_schemas = await self.tools.all_tool_schemas(include_mcpo=False)
        coord_tools = [
            s for s in all_schemas
            if (s.get("function") or {}).get("name") in _COORDINATOR_ALLOWED_TOOLS
        ]

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": str(settings.get("system_prompt") or "")},
            {"role": "user", "content": coord_prompt},
        ]

        try:
            async with httpx.AsyncClient(base_url=self.config.swap_base_url, timeout=90.0) as client:
                for round_idx in range(MAX_COORDINATOR_TOOL_ROUNDS + 1):
                    allow_tools = round_idx < MAX_COORDINATOR_TOOL_ROUNDS
                    payload: dict[str, Any] = {
                        "model": model_id,
                        "messages": messages,
                        "stream": False,
                        "max_tokens": 500,
                    }
                    if allow_tools and coord_tools:
                        payload["tools"] = coord_tools
                        payload["tool_choice"] = "auto"

                    resp = await client.post("/v1/chat/completions", json=payload)
                    if resp.status_code != 200:
                        return None
                    data = resp.json()
                    msg = ((data.get("choices") or [{}])[0]).get("message") or {}
                    content = str(msg.get("content") or "").strip()
                    tool_calls = msg.get("tool_calls") or []

                    if not tool_calls or not allow_tools:
                        return content or None

                    messages.append({
                        "role": "assistant",
                        "content": content or None,
                        "tool_calls": tool_calls,
                    })
                    for tc in tool_calls:
                        fn = tc.get("function") or {}
                        tname = str(fn.get("name") or "")
                        raw_args = fn.get("arguments") or "{}"
                        try:
                            parsed = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        except (ValueError, TypeError):
                            parsed = {}
                        if tname not in _COORDINATOR_ALLOWED_TOOLS:
                            result: dict[str, Any] = {"error": f"Tool '{tname}' not permitted in coordinator"}
                        else:
                            result = await self.tools.execute(
                                tname, parsed, thread_id=mission.get("thread_id"),
                            )
                        messages.append({
                            "role": "tool",
                            "tool_call_id": str(tc.get("id") or f"coord_{round_idx}"),
                            "content": json.dumps(result, ensure_ascii=False)[:6000],
                        })
        except (httpx.HTTPError, ValueError):
            return None
        return None

    def _post_debrief(
        self,
        mission: dict[str, Any],
        summary: str,
        *,
        failed: bool,
        final: bool = True,
    ) -> None:
        settings = self.db.get_settings()
        notify_mode = str(settings.get("agent_notify_mode") or "vocal")
        thread_id = self._resolve_thread(mission.get("thread_id"))
        if thread_id:
            msg = self.db.add_message(
                thread_id,
                "assistant",
                summary,
                meta={
                    "proactive": True,
                    "kind": "mission_debrief",
                    "mission_id": mission["id"],
                    "project": mission.get("project") or "",
                },
            )
            self._emit("message_added", {"thread_id": thread_id, "message": msg})

        self._emit("mission_updated", {"mission": mission})
        if final:
            self._emit(
                "mission_completed",
                {
                    "mission_id": mission["id"],
                    "title": mission.get("title") or mission["id"],
                    "project": mission.get("project") or "",
                    "status": mission.get("status"),
                    "has_errors": failed,
                    "summary": summary,
                    "thread_id": thread_id,
                    "notify_mode": notify_mode,
                },
            )
