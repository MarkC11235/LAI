"""Event-driven J.A.R.V.I.S. coordinator loop for multi-agent mini-swarms.

Hooks into CodingSessionWatcher: when a mission worker finishes or fails, the
orchestrator immediately updates task state, unlocks any ready downstream DAG
tasks, and—on worker failure or terminal mission completion—wakes J.A.R.V.I.S.
on SYCL0 for a bounded tool-enabled coordination turn.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

from jarvis.server.chat import resolve_reasoning_kwargs
from jarvis.server.config import ServerConfig
from jarvis.server.db import JarvisDB
from jarvis.server.missions import MissionManager, extract_worker_question
from jarvis.server.text_tool_calls import split_text_tool_calls
from jarvis.server.tools import ToolRuntime
from jarvis.server.traffic import LLM_INFLIGHT

logger = logging.getLogger(__name__)

# A review takes ~4 rounds on its own (diff, checks, verdict, merge on the last task).
MAX_COORDINATOR_TOOL_ROUNDS = 6
# Room for reasoning plus the reply. 500 tokens could all go to reasoning on a
# thinking model (GLM-5.3-Flash on high), leaving an empty reply.
COORDINATOR_MAX_TOKENS = 4096
# Per request, not per round. A cold call prefills the system prompt and tool
# schemas (~200 tok/s on GLM-5.3-Flash) before decoding a full budget at
# ~12 tok/s, which takes minutes, not the 90 s this used to allow.
COORDINATOR_TIMEOUT = httpx.Timeout(600.0, connect=10.0)
# Wakeups that need judgement get high effort; everything else (later: routine
# check-ins) gets low, so a slow model answers quickly.
_DEEP_TRIGGERS = frozenset({"task_failed", "all_tasks_finished", "task_review", "worker_question"})
# Task states that still hold a worker (and keep the mission from finishing).
ACTIVE_TASK_STATUSES = ("queued", "running", "waiting_permission", "waiting_input", "in_review")
# Wakeups that don't count against a mission's coordinator_turns: each is tied to
# one task event (bounded by tasks x MAX_REVIEW_ROUNDS), and counting them would
# exhaust an 8-turn budget halfway through a 10-task mission.
_UNMETERED_TRIGGERS = frozenset({"task_review", "worker_question"})
# A worker's session holds a task in these states; a completion in any other is stale.
_WORKING_TASK_STATUSES = ("running", "waiting_permission", "waiting_input")
# States a busy session can sit in while blocked on the user or J.A.R.V.I.S.
_BLOCKED_TASK_STATUSES = ("waiting_permission", "waiting_input")
_COORDINATOR_ALLOWED_TOOLS = frozenset({
    "get_mission_status",
    "update_mission",
    "merge_mission",
    "abort_mission",
    "inspect_coding_session",
    "inspect_worktree_diff",
    "read_project_file",
    "inspect_project_git",
    "answer_coding_question",
    "run_worktree_checks",
    "review_mission_task",
})


def final_round_tools(coord_tools: list[dict[str, Any]], trigger: str) -> list[dict[str, Any]]:
    """Tools offered on the coordinator's last round, after its tool budget is spent.

    A review still needs its verdict: a thorough one can spend every round on
    checks, and with no tools left the model wrote the call as text instead.
    """
    if trigger != "task_review":
        return []
    return [s for s in coord_tools if (s.get("function") or {}).get("name") == "review_mission_task"]


def coordinator_request_options(model_id: str, trigger: str) -> dict[str, Any]:
    """Payload fields for one coordinator call: output budget and reasoning effort.

    Effort goes through `resolve_reasoning_kwargs`, so each model gets values its
    template accepts; models with a pinned effort suffix get none.
    """
    effort = "high" if trigger in _DEEP_TRIGGERS else "low"
    kwargs, _label = resolve_reasoning_kwargs(
        model_id, effort, chat_mode="chat", spoken=False, user_text="",
    )
    options: dict[str, Any] = {"max_tokens": COORDINATOR_MAX_TOKENS}
    if kwargs:
        options["chat_template_kwargs"] = kwargs
    return options


_TURN_LABELS = {
    "task_review": "Reviewing {role}",
    "worker_question": "Answering {role}'s question",
    "task_failed": "Deciding what to do about {role} failing",
    "all_tasks_finished": "Wrapping up the mission",
}


def describe_turn(trigger: str, role: str) -> str:
    """Plain label for a background coordinator turn, e.g. "Reviewing monsters"."""
    template = _TURN_LABELS.get(trigger, "Checking on the mission ({trigger})")
    return template.format(role=role or "a task", trigger=trigger)


def format_review_for_prompt(mission: dict[str, Any], task: dict[str, Any]) -> str:
    """The coordinator's brief for reviewing one finished task before its dependents start."""
    role = str(task.get("role") or "")
    sid = str(task.get("opencode_session_id") or "")
    files = ", ".join((task.get("changed_files") or [])[:20]) or "(none reported)"
    dependents = [
        t["role"] for t in mission.get("tasks") or [] if role in (t.get("depends_on") or [])
    ]
    rounds = int(task.get("review_rounds") or 0)
    return "\n".join([
        f"Review task '{role}' (session_id={sid}, branch={task.get('branch_name') or '?'}, "
        f"revisions so far: {rounds}).",
        f"  Its instructions: {str(task.get('prompt') or '')[:600]}",
        f"  Worker's final message: {str(task.get('result_summary') or '')[:400]}",
        f"  Files changed: {files}",
        f"  Waiting on it: {', '.join(dependents) or 'nothing (no dependents)'}",
        "Steps: inspect_worktree_diff(session_id) for commits and uncommitted changes, and "
        "run_worktree_checks(session_id) for the project's tests and lint. Then call "
        f"review_mission_task(mission_id, role='{role}', verdict=...): approve if the work does "
        "what its instructions ask, is committed, and checks pass (or none exist); revise with "
        "specific, fixable feedback (it goes back to the same worker); reject only if the "
        "approach is wrong, then consider update_mission(retry_task=...).",
    ])


def format_question_for_prompt(question: dict[str, Any], *, session_id: str) -> str:
    """The coordinator's view of a worker's pending question, with how to answer it."""
    lines = [f"Pending worker question (session_id={session_id}, question_id={question.get('id', '')}):"]
    for i, item in enumerate(question.get("questions") or [], start=1):
        lines.append(f"  Q{i}: {item.get('question', '')}")
        for opt in item.get("options") or []:
            lines.append(f"    - {opt.get('label', '')}: {opt.get('description', '')}")
    lines.append(
        "The worker is blocked until this is answered. If the answer follows from the mission "
        "goal, answer it with answer_coding_question (one answer per question, option labels "
        "preferred). If it needs the user's judgement, do not answer; say what the worker is "
        "asking in your debrief so the user can decide."
    )
    return "\n".join(lines)


def format_text_question_for_prompt(question: str, *, role: str) -> str:
    """The coordinator's view of a question a worker asked in plain text (a `QUESTION:` line)."""
    return (
        f"Worker [{role}] asked, in plain text:\n{question}\n"
        "It ended its turn to wait for an answer. If the answer follows from the mission goal, "
        f"reply with update_mission steer_task {{\"role\": \"{role}\", \"prompt\": <your answer>}}, "
        "and it carries on. answer_coding_question does not apply: there is no question tool call. "
        "If it needs the user's judgement, do not answer; say what the worker is asking in your debrief."
    )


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
        self._turns: dict[str, dict[str, Any]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._coordinators: dict[str, asyncio.Lock] = {}
        self._wakeups: set[asyncio.Task[None]] = set()

    def _lock_for(self, mission_id: str) -> asyncio.Lock:
        lock = self._locks.get(mission_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[mission_id] = lock
        return lock

    def _spawn_wakeup(
        self, mission_id: str, *, trigger: str, trigger_role: str, detail: str = "",
    ) -> None:
        """Run a coordinator wakeup off the caller's path.

        Wakeups are called from the watcher's poll loop, and one can take minutes
        on a slow model (COORDINATOR_TIMEOUT per round). Awaiting it there would
        stop permission alerts and completion notices for that long.
        """
        name = f"coordinator-{mission_id}-{trigger}-{trigger_role}"
        if trigger == "all_tasks_finished" and any(
            job.get_name().startswith(f"coordinator-{mission_id}-{trigger}-") and not job.done()
            for job in self._wakeups
        ):
            return
        task = asyncio.create_task(
            self._wake_coordinator_locked(
                mission_id, trigger=trigger, trigger_role=trigger_role, detail=detail,
            ),
            name=name,
        )
        self._wakeups.add(task)
        task.add_done_callback(self._wakeups.discard)

    async def drain(self) -> None:
        """Wait for pending coordinator wakeups, including any they start."""
        while self._wakeups:
            await asyncio.gather(*list(self._wakeups), return_exceptions=True)

    def cancel_pending(self) -> None:
        """Cancel pending coordinator wakeups, e.g. at server shutdown."""
        for task in list(self._wakeups):
            task.cancel()

    async def _wake_coordinator_locked(
        self, mission_id: str, *, trigger: str, trigger_role: str, detail: str = "",
    ) -> None:
        turn = self._begin_turn(mission_id, trigger=trigger, role=trigger_role)
        try:
            async with self._coordinators.setdefault(mission_id, asyncio.Lock()):
                self._update_turn(turn, state="running")
                try:
                    await self._wake_coordinator(
                        mission_id, trigger=trigger, trigger_role=trigger_role, detail=detail,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    mission = self.db.get_mission(mission_id)
                    if mission and mission["status"] in ("reviewing", "running"):
                        message = "Coordinator interrupted. Check the worker and review before continuing."
                        self.db.update_mission(mission_id, status="awaiting_user", summary=message)
                        self._post_debrief(self.db.get_mission(mission_id), message, failed=True, final=False)
                    logger.exception("Coordinator wakeup failed for mission %s (%s)", mission_id, trigger)
        finally:
            self._end_turn(turn)

    # --- background turns the HUD can show -----------------------------------

    def active_turns(self) -> list[dict[str, Any]]:
        """Coordinator turns queued or running now, oldest first."""
        return sorted(self._turns.values(), key=lambda t: t["started_at"])

    def _publish_turns(self) -> None:
        self._emit("coordinator_turns", {"turns": self.active_turns()})

    def _begin_turn(self, mission_id: str, *, trigger: str, role: str) -> str:
        mission = self.db.get_mission(mission_id) or {}
        turn_id = f"turn_{time.time_ns()}"
        self._turns[turn_id] = {
            "id": turn_id,
            "mission_id": mission_id,
            "mission_title": str(mission.get("title") or ""),
            "trigger": trigger,
            "role": role,
            "label": describe_turn(trigger, role),
            # queued: another turn for this mission holds its lock
            "state": "queued",
            "started_at": time.time(),
        }
        self._publish_turns()
        return turn_id

    def _update_turn(self, turn_id: str, **changes: Any) -> None:
        if turn_id in self._turns:
            self._turns[turn_id].update(changes)
            self._publish_turns()

    def _end_turn(self, turn_id: str) -> None:
        if self._turns.pop(turn_id, None) is not None:
            self._publish_turns()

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
        if not task or task["status"] not in _BLOCKED_TASK_STATUSES:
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

    def on_session_question(
        self, session_id: str, question: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """A worker asked a question through its question tool: hold the task and wake J.A.R.V.I.S.

        The task stays `waiting_input` (dependents locked) until the question is
        answered and the session moves again (`on_session_resumed`).
        """
        task = self.db.get_mission_task_by_session(session_id)
        if not task:
            return None
        mission = self.db.get_mission(task["mission_id"])
        if not mission or mission["status"] in ("aborted", "completed"):
            return None
        self.db.update_mission_task(task["id"], status="waiting_input")
        mission = self.db.get_mission(task["mission_id"]) or mission
        self._emit("mission_updated", {"mission": mission})
        self._spawn_wakeup(
            str(mission["id"]),
            trigger="worker_question",
            trigger_role=str(task["role"]),
            detail=format_question_for_prompt(question, session_id=session_id),
        )
        return mission, task

    async def _hold_for_text_question(
        self, session_id: str, mission_id: str, question: str, attempt: str = ""
    ) -> None:
        """A worker asked in plain text (`QUESTION:`) and stopped: it isn't done.

        Held as `waiting_input` (dependents stay locked) and J.A.R.V.I.S. is woken to answer;
        the answer moves the session again, which puts the task back to running.
        """
        async with self._lock_for(mission_id):
            mission = self.db.get_mission(mission_id)
            task = self.db.get_mission_task_by_session(session_id)
            if attempt and not self.db.current_attempt(session_id, attempt):
                return
            if not mission or mission["status"] in ("aborted", "completed") or not task:
                return
            if task["status"] not in _WORKING_TASK_STATUSES:
                return
            self.db.update_mission_task(
                task["id"], status="waiting_input", result_summary=_brief_snippet(f"Asked: {question}"),
            )
            self._emit("mission_updated", {"mission": self.db.get_mission(mission_id) or mission})
        self._spawn_wakeup(
            mission_id,
            trigger="worker_question",
            trigger_role=str(task["role"]),
            detail=format_text_question_for_prompt(question, role=str(task["role"])),
        )

    async def on_session_completed(
        self,
        session_id: str,
        *,
        last_text: str,
        changed_files: list[str],
        tool_errors: list[str],
        attempt: str = "",
    ) -> bool:
        """Handle completion of an OpenCode session. Returns True if it belonged to a mission."""
        task = self.db.get_mission_task_by_session(session_id)
        if not task:
            return False

        mission_id = str(task["mission_id"])
        question = None if tool_errors else extract_worker_question(last_text)
        if question:
            await self._hold_for_text_question(session_id, mission_id, question, attempt)
            return True

        async with self._lock_for(mission_id):
            mission = self.db.get_mission(mission_id)
            if not mission or mission["status"] in ("aborted", "completed"):
                return True
            if attempt and not self.db.current_attempt(session_id, attempt):
                return True
            task = self.db.get_mission_task_by_session(session_id)
            if not task:
                return True
            if task["status"] not in _WORKING_TASK_STATUSES:
                return True  # already settled (in review, done, failed): a stale completion

            failed = bool(tool_errors)
            summary = _brief_snippet(tool_errors[0] if failed else (last_text or "Completed."))
            # Successful worktree tasks wait for J.A.R.V.I.S.'s review before their
            # dependents start; tasks without a worktree have no diff to review.
            review = (
                not failed
                and bool(task.get("worktree_dir"))
                and bool(self.db.get_settings().get("review_mission_tasks", True))
            )
            self.db.update_mission_task(
                task["id"],
                status="failed" if failed else ("in_review" if review else "done"),
                result_summary=summary,
                changed_files=changed_files[:40],
                error="; ".join(tool_errors[:3]) if failed else "",
                completed_at=time.time(),
            )

        # Immediately unlock any dependent DAG tasks or queued overflow tasks
        try:
            dispatched = await self.missions.dispatch_ready(mission_id)
        except Exception:
            logger.exception("Dispatch after completion failed, queue will be checked again")
            dispatched = []
        async with self._lock_for(mission_id):
            mission = self.db.get_mission(mission_id) or mission
            if mission["status"] in ("aborted", "completed"):
                return True
            self._emit("mission_updated", {"mission": mission})

            tasks = mission.get("tasks") or []
            active_tasks = [t for t in tasks if t["status"] in ACTIVE_TASK_STATUSES]

        # Woken outside the lock: the wakeup takes it again, so wakeups for one
        # mission stay single-flight without holding up the watcher.
        if failed:
            self._spawn_wakeup(mission_id, trigger="task_failed", trigger_role=task["role"])
        elif review:
            self._spawn_wakeup(
                mission_id,
                trigger="task_review",
                trigger_role=task["role"],
                detail=format_review_for_prompt(
                    mission, {**task, "result_summary": summary, "changed_files": changed_files},
                ),
            )
        elif not active_tasks:
            self._spawn_wakeup(mission_id, trigger="all_tasks_finished", trigger_role=task["role"])
        elif dispatched:
            # Downstream stage started cleanly; keep working silently until done or failed
            pass

        return True

    def has_review(self, task):
        name = f"coordinator-{task['mission_id']}-task_review-{task['role']}"
        return any(not job.done() and job.get_name() == name for job in self._wakeups)

    def resume_review(self, task: dict[str, Any]) -> None:
        """Re-wake the coordinator for a task left in review, e.g. across a server restart."""
        mission = self.db.get_mission(str(task["mission_id"]))
        if not mission or mission["status"] in ("aborted", "completed"):
            return
        self._spawn_wakeup(
            str(mission["id"]),
            trigger="task_review",
            trigger_role=str(task["role"]),
            detail=format_review_for_prompt(mission, task),
        )

    async def _settle_unreviewed(self, mission_id: str, role: str) -> None:
        """Approve a task the coordinator left in review, so a mission never stalls on a review.

        Covers a coordinator model that is unset, unreachable, or answers without a verdict.
        Reviews are an extra check: without one, the task proceeds as it did before reviews.
        """
        mission = self.db.get_mission(mission_id)
        task = next((t for t in (mission or {}).get("tasks") or [] if t["role"] == role), None)
        if not task or task["status"] != "in_review":
            return
        logger.warning("No review verdict for %s/%s; approving by default", mission_id, role)
        await self.missions.review_task(
            mission_id, role, "approve", "No verdict from the coordinator; approved without review.",
        )

    async def _wake_coordinator(
        self,
        mission_id: str,
        *,
        trigger: str,
        trigger_role: str,
        detail: str = "",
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

        metered = trigger not in _UNMETERED_TRIGGERS
        cur_turns = int(mission.get("coordinator_turns") or 0)
        max_turns = int(mission.get("max_turns") or 8)
        if metered and cur_turns >= max_turns:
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

        if metered:
            self.db.update_mission(mission_id, coordinator_turns=cur_turns + 1, status="reviewing")
        else:
            self.db.update_mission(mission_id, status="reviewing")

        debrief = await self._run_coordinator_llm(
            mission_id=mission_id,
            status_bundle=status_bundle,
            trigger=trigger,
            trigger_role=trigger_role,
            detail=detail,
        )

        if trigger == "task_review":
            await self._settle_unreviewed(mission_id, trigger_role)

        # Re-read after coordinator tool calls (it may have added/retried tasks or merged!)
        refreshed = self.db.get_mission(mission_id) or mission
        tasks = refreshed.get("tasks") or []
        still_active = any(t["status"] in ACTIVE_TASK_STATUSES for t in tasks)
        still_failed = [t["role"] for t in tasks if t["status"] == "failed"]

        if (
            trigger == "task_review"
            and not still_active
            and refreshed["status"] not in ("completed", "aborted", "failed")
        ):
            # The last review settled the last task. Hand over to the normal end-of-mission
            # turn (merge in autonomous mode, debrief in supervised) unless the reviewer
            # already finished the mission itself.
            for turn in list(self._turns.values()):
                if turn["mission_id"] == mission_id and turn["state"] == "running":
                    self._update_turn(
                        turn["id"], trigger="all_tasks_finished",
                        label=describe_turn("all_tasks_finished", trigger_role),
                    )
            await self._wake_coordinator(
                mission_id, trigger="all_tasks_finished", trigger_role=trigger_role,
            )
            return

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
        detail: str = "",
    ) -> str | None:
        settings = self.db.get_settings()
        model_id = str(settings.get("default_model") or "")
        if not model_id:
            return None

        mission = status_bundle["mission"]
        mission_mode = str(mission.get("mode") or "supervised")
        global_mode = str(settings.get("orchestrator_mode") or "supervised")
        mode = "autonomous" if "autonomous" in (mission_mode, global_mode) else mission_mode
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
            + (f"{detail}\n\n" if detail else "")
            + f"{mode_guidance}\n"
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
            async with httpx.AsyncClient(
                base_url=self.config.swap_base_url, timeout=COORDINATOR_TIMEOUT,
            ) as client:
                for round_idx in range(MAX_COORDINATOR_TOOL_ROUNDS + 1):
                    final_round = round_idx == MAX_COORDINATOR_TOOL_ROUNDS
                    round_tools = final_round_tools(coord_tools, trigger) if final_round else coord_tools
                    payload: dict[str, Any] = {
                        "model": model_id,
                        "messages": messages,
                        "stream": False,
                        **coordinator_request_options(model_id, trigger),
                    }
                    if round_tools:
                        payload["tools"] = round_tools
                        payload["tool_choice"] = "auto"

                    with LLM_INFLIGHT.track(model_id):
                        resp = await client.post("/v1/chat/completions", json=payload)
                    if resp.status_code != 200:
                        return None
                    data = resp.json()
                    msg = ((data.get("choices") or [{}])[0]).get("message") or {}
                    content = str(msg.get("content") or "").strip()
                    tool_calls = msg.get("tool_calls") or []
                    # A call written as text (seen when a review ran out of tool rounds)
                    # still runs if its tool was offered; the markup never reaches the chat.
                    text_calls, content = split_text_tool_calls(content)
                    offered = {(s.get("function") or {}).get("name") for s in round_tools}
                    if not tool_calls:
                        tool_calls = text_calls
                    if final_round or tool_calls is text_calls:
                        tool_calls = [
                            c for c in tool_calls
                            if (c.get("function") or {}).get("name") in offered
                        ]

                    if not tool_calls:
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
                    if final_round:
                        return content or None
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
