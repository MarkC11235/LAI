"""Multi-agent mission (mini-swarm) manager, DAG validator, and complexity-aware fleet scheduler."""

from __future__ import annotations

import asyncio
import contextlib
import re
import subprocess
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from jarvis.server import worktrees
from jarvis.server.db import JarvisDB
from jarvis.server.opencode import OpenCodeClient, OpenCodeError
from jarvis.server.telemetry import (
    TelemetryCollector,
    effective_target_models,
    jarvis_auto_placement,
    resolve_target_key,
)
from jarvis.server.tools import coding
from jarvis.server.worktrees import WorktreeError

_COMPLEXITY_ORDER = {"high": 0, "medium": 1, "low": 2}
_VALID_COMPLEXITIES = set(_COMPLEXITY_ORDER)
_VALID_MODES = {"supervised", "autonomous"}
_PREFERRED_TARGET_ORDER = ("SYCL1", "VICTUS", "HP")
_WEAK_QUANT_MARKERS = ("iq2", "q2_", "q2-", "iq1", "ptq1", "pq2")
_STRONG_MODEL_MARKERS = ("qwen4-35b", "qwen38", "qwen36", "flash-next", "35b", "27b", "125b")


class MissionError(RuntimeError):
    """Raised when a mission definition or operation is invalid."""


def validate_task_dag(
    tasks: list[dict[str, Any]],
    *,
    existing_roles: set[str] | None = None,
) -> None:
    """Validate unique task roles, valid depends_on references, and acyclicity."""
    if not tasks:
        raise MissionError("Mission must include at least one task.")

    seen_new: set[str] = set()
    known = set(existing_roles or ())
    for t in tasks:
        role = str(t.get("role") or "").strip()
        if not role:
            raise MissionError("Every mission task must specify a non-empty 'role'.")
        if role in seen_new or role in known:
            raise MissionError(f"Duplicate task role '{role}' within mission.")
        seen_new.add(role)
        complexity = str(t.get("complexity") or "medium").strip().lower()
        if complexity not in _VALID_COMPLEXITIES:
            raise MissionError(
                f"Task '{role}' has invalid complexity '{complexity}' (use high, medium, or low)."
            )
        if not str(t.get("prompt") or "").strip():
            raise MissionError(f"Task '{role}' prompt cannot be empty.")

    all_roles = known | seen_new
    # Build adjacency graph for new tasks (existing roles have no incoming edges from new tasks)
    indegree: dict[str, int] = {role: 0 for role in seen_new}
    dependents: dict[str, list[str]] = {role: [] for role in seen_new}
    for t in tasks:
        role = str(t["role"]).strip()
        deps = [str(d).strip() for d in (t.get("depends_on") or []) if str(d).strip()]
        for dep in deps:
            if dep == role:
                raise MissionError(f"Task '{role}' cannot depend on itself.")
            if dep not in all_roles:
                raise MissionError(f"Task '{role}' depends on unknown role '{dep}'.")
            if dep in seen_new:
                dependents[dep].append(role)
                indegree[role] += 1

    queue = deque(r for r, deg in indegree.items() if deg == 0)
    visited = 0
    while queue:
        cur = queue.popleft()
        visited += 1
        for nxt in dependents[cur]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    if visited != len(seen_new):
        raise MissionError("Mission task dependencies contain a cycle.")


def infer_target_tier(
    target_id: str,
    model_meta: dict[str, Any] | None,
    overrides: dict[str, Any] | None = None,
) -> int:
    """Return capability tier for a compute target (1 = smartest/primary, 2 = helper/lightweight)."""
    key = target_id.upper()
    if isinstance(overrides, dict):
        raw_override = overrides.get(key) or overrides.get(key.lower())
        if raw_override in (1, 2, "1", "2"):
            return int(raw_override)

    if not model_meta:
        return 1 if key in ("SYCL1", "VICTUS") else 2

    blob = f"{model_meta.get('id', '')} {model_meta.get('name', '')}".lower()
    if any(marker in blob for marker in _WEAK_QUANT_MARKERS):
        return 2
    if any(marker in blob for marker in _STRONG_MODEL_MARKERS):
        return 1
    if float(model_meta.get("vram_gb") or 0) >= 16.0:
        return 1
    return 2


def _target_sort_key(target_id: str) -> tuple[int, str]:
    key = target_id.upper()
    if key in _PREFERRED_TARGET_ORDER:
        return (_PREFERRED_TARGET_ORDER.index(key), key)
    return (len(_PREFERRED_TARGET_ORDER), key)


def is_dual_card_loaded(loaded_models: list[str], models: list[dict[str, Any]]) -> bool:
    """Return True if a dual-GPU (device=None / 'ALL') model is currently resident locally."""
    if not loaded_models:
        return False
    loaded = set(loaded_models)
    for m in models:
        if str(m.get("id") or "") not in loaded:
            continue
        if m.get("peer"):
            continue
        dev = str(m.get("device") or "ALL").upper()
        if dev == "ALL":
            return True
    return False


def target_capacity(target: str, effective_targets: dict[str, str], models: list[dict[str, Any]]) -> int:
    """How many agents may work on a target at once.

    A nemo model gives every session the full context (`parallel` is its session
    count), so it takes that many agents. A llama.cpp model's slots split its
    context, so its target keeps one agent, as before.
    """
    meta = next((m for m in models if str(m.get("id")) == effective_targets.get(target)), None)
    if meta and meta.get("engine") == "nemo":
        return max(1, int(meta.get("parallel") or 1))
    return 1


def busy_by_capacity(
    active_targets: list[str], effective_targets: dict[str, str], models: list[dict[str, Any]]
) -> set[str]:
    """Targets whose agent count has reached their capacity."""
    counts: dict[str, int] = {}
    for target in active_targets:
        counts[target.upper()] = counts.get(target.upper(), 0) + 1
    return {t for t, n in counts.items() if n >= target_capacity(t, effective_targets, models)}


def select_target_for_task(
    complexity: str,
    requested_target: str,
    *,
    effective_targets: dict[str, str],
    models: list[dict[str, Any]],
    online_peers: dict[str, bool],
    busy_targets: set[str],
    target_tiers: dict[str, Any] | None = None,
    avoid_local_gpu: bool = False,
    jarvis_auto: bool = False,
) -> str | None:
    """Pick an idle, online compute target for a task, or None if it must stay queued."""
    model_by_id = {str(m["id"]): m for m in models}
    req = (requested_target or "auto").strip()
    busy = {b.upper() for b in busy_targets}

    def _is_peer(tid: str) -> bool:
        mid = effective_targets.get(tid)
        meta = model_by_id.get(mid or "")
        return bool(meta and meta.get("peer"))

    def _is_online(tid: str) -> bool:
        if _is_peer(tid):
            if not online_peers:
                return True
            return bool(online_peers.get(tid, True))
        return True

    if req.lower() != "auto":
        resolved = resolve_target_key(req, models)
        if resolved == "JARVIS" and resolved not in effective_targets:
            raise MissionError(
                "Target 'JARVIS' is unavailable: lending J.A.R.V.I.S.'s model is off in Settings, "
                "or his model is not a local text model."
            )
        if not resolved or resolved not in effective_targets:
            raise MissionError(f"Unknown compute target '{req}'.")
        if resolved in busy or not _is_online(resolved):
            return None
        return resolved

    # Automatic worker pool excludes SYCL0 (hosts JARVIS) and ALL (evicts SYCL0 + SYCL1)
    worker_targets = sorted(
        (
            t for t in effective_targets
            if t not in ("SYCL0", "ALL") and _is_online(t) and (t != "JARVIS" or jarvis_auto)
        ),
        key=_target_sort_key,
    )
    # Co-residency protection: when a dual-card model (e.g. Flash-Next) is loaded on the main box,
    # route auto-scheduled agents to online remote peers first so SYCL1 doesn't evict JARVIS.
    if avoid_local_gpu:
        # JARVIS shares the resident model's spare slot, so it evicts nothing.
        remote_workers = [t for t in worker_targets if _is_peer(t) or t == "JARVIS"]
        if remote_workers:
            worker_targets = remote_workers
    if not worker_targets:
        return None

    tier1 = [
        t for t in worker_targets
        if infer_target_tier(t, model_by_id.get(effective_targets[t]), target_tiers) == 1
    ]
    tier2 = [t for t in worker_targets if t not in tier1]
    idle_t1 = [t for t in tier1 if t not in busy]
    idle_t2 = [t for t in tier2 if t not in busy]

    comp = (complexity or "medium").strip().lower()
    # A worker on J.A.R.V.I.S.'s own model shares his decode, so ordinary tasks use it
    # only when nothing else is idle; hard tasks may take it as a strong model.
    jarvis_idle = "JARVIS" in worker_targets and "JARVIS" not in busy
    if comp != "high" and jarvis_idle:
        idle_t1 = [t for t in idle_t1 if t != "JARVIS"]
        idle_t2 = [t for t in idle_t2 if t != "JARVIS"]
        if not idle_t1 and not idle_t2:
            return "JARVIS"

    if comp == "high":
        if idle_t1:
            return idle_t1[0]
        # Wait in queue for a Tier 1 node rather than downgrading a hard task to Tier 2
        if tier1:
            return None
        return idle_t2[0] if idle_t2 else None

    if comp == "low":
        if idle_t2:
            return idle_t2[0]
        # Overflow to least-preferred Tier 1 first (keeps SYCL1 free longest when VICTUS is idle)
        return idle_t1[-1] if idle_t1 else None

    # medium: prefer strongest idle node across the fleet
    if idle_t1:
        return idle_t1[0]
    if idle_t2:
        return idle_t2[0]
    return None


# How many times a reviewer may send one task back to its worker.
MAX_REVIEW_ROUNDS = 2


def compose_worker_prompt(mission: dict[str, Any], task: dict[str, Any]) -> str:
    """Build the full OpenCode prompt for a mission worker with upstream context and notes."""
    parts = [
        f"Mission: {mission['title']}",
        f"Overall Goal: {mission['goal']}",
        f"Your Role: {task['role']} ({task['title']})",
        "",
        "Task Instructions:",
        task["prompt"],
    ]

    deps = set(task.get("depends_on") or [])
    if deps:
        dep_lines: list[str] = []
        for other in mission.get("tasks") or []:
            if other["role"] in deps:
                files = ", ".join(other.get("changed_files") or []) or "(none recorded)"
                summary = other.get("result_summary") or "(no summary)"
                branch = other.get("branch_name") or ""
                dep_lines.append(
                    f"- [{other['role']}] ({other['status']}"
                    f"{f', branch {branch}' if branch else ''}): {summary} | files: {files}"
                )
        if dep_lines:
            parts.extend(["", "Completed Upstream Tasks:", *dep_lines])

    notes = mission.get("notes") or []
    if notes:
        note_lines = [f"- ({n['author']}): {n['content']}" for n in notes[-10:]]
        parts.extend(["", "Shared Mission Notes:", *note_lines])

    parts.extend([
        "",
        "Questions:",
        "- If you cannot continue without a decision you can't make yourself, ask with your "
        "question tool if you have one.",
        f"- Otherwise end your final message with a line starting `{QUESTION_MARKER}` followed by the "
        "question (and the options, if any). The answer arrives as your next message; then carry on.",
        "- Don't ask about anything you can reasonably decide from the goal and the code.",
    ])

    if task.get("use_worktree"):
        parts.extend([
            "",
            "Workspace Rules:",
            "- You are working in an isolated git worktree on your own branch.",
            "- Stay focused on your assigned scope and avoid unrelated file edits.",
            "- Run relevant checks/tests and commit your changes cleanly on this branch when done.",
        ])
    return "\n".join(parts)


QUESTION_MARKER = "QUESTION:"
_QUESTION_RE = re.compile(r"^[\s>*_]*QUESTION:[*_]*\s*(.*)", re.MULTILINE)


def extract_worker_question(text: str) -> str | None:
    """The question a worker ended its turn with (a `QUESTION:` line and what follows), or None."""
    matches = list(_QUESTION_RE.finditer(text or ""))
    if not matches:
        return None
    last = matches[-1]
    question = (last.group(1) + text[last.end():]).strip()
    return question[:1500] or None


_DEP_PHRASES = {
    "queued": "waiting for {role}, which hasn't started yet",
    "running": "waiting for {role} to finish{where}",
    "in_review": "waiting for J.A.R.V.I.S. to review {role}",
    "waiting_permission": "waiting for {role}, which needs your approval",
    "waiting_input": "waiting for {role}, which asked a question",
    "failed": "blocked: {role} failed",
    "aborted": "blocked: {role} was aborted",
}


def dependency_wait_reason(task: dict[str, Any], tasks_by_role: dict[str, dict[str, Any]]) -> str:
    """Why a queued task can't start yet because of what it depends on, in plain words."""
    parts = []
    for dep in task.get("depends_on") or []:
        other = tasks_by_role.get(dep)
        if other is None:
            parts.append(f"blocked: it depends on {dep}, which isn't in this mission")
            continue
        if other["status"] == "done":
            continue
        target = str(other.get("resolved_target") or "")
        phrase = _DEP_PHRASES.get(other["status"], "waiting for {role} ({status})")
        parts.append(phrase.format(role=dep, status=other["status"], where=f" on {target}" if target else ""))
    if not parts:
        return ""
    text = "; ".join(parts)
    return text[0].upper() + text[1:] + "."


def no_machine_reason(task: dict[str, Any], busy_with: dict[str, str]) -> str:
    """Why a ready task wasn't placed: every machine that could take it is busy."""
    wanted = str(task.get("target") or "auto")
    if wanted.lower() != "auto":
        holder = busy_with.get(wanted.upper())
        return (
            f"Ready, waiting for {wanted}" + (f" (busy with {holder})." if holder else " to be free.")
        )
    if not busy_with:
        size = task.get("complexity") or "medium"
        return f"Ready, but no suitable machine is online for a {size} task."
    busy = ", ".join(f"{t} with {r}" for t, r in sorted(busy_with.items()))
    return f"Ready, waiting for a free machine (busy: {busy})."


class MissionManager:
    """Coordinates multi-agent missions, task DAG scheduling, and branch integration."""

    def __init__(
        self,
        *,
        db: JarvisDB,
        opencode: OpenCodeClient,
        telemetry: TelemetryCollector,
        on_session_dispatched: Callable[..., Any] | None = None,
        publish: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.db = db
        self.opencode = opencode
        self.telemetry = telemetry
        self.on_session_dispatched = on_session_dispatched
        self.publish = publish
        self._dispatch_lock = asyncio.Lock()

    def _emit(self, event: str, payload: dict[str, Any]) -> None:
        if self.publish:
            self.publish(event, payload)

    @staticmethod
    def _git_head_info(repo_dir: Path) -> tuple[str, str]:
        if not worktrees.is_git_repo(repo_dir):
            return "", ""
        br = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, check=False,
        )
        sha = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False,
        )
        return (
            br.stdout.strip() if br.returncode == 0 else "",
            sha.stdout.strip() if sha.returncode == 0 else "",
        )

    def _fleet_state(
        self,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, str], dict[str, bool], bool]:
        settings = self.db.get_settings()
        _, models = self.telemetry.load_registry_models()
        eff_targets = effective_target_models(settings, models)
        snap = self.telemetry.snapshot(include_services=False)
        online_peers: dict[str, bool] = {}
        for p in snap.get("peers") or []:
            pid = str(p.get("id") or "").upper()
            if pid:
                online_peers[pid] = bool(p.get("up"))
        avoid_local = is_dual_card_loaded(snap.get("loaded_models") or [], models)
        return settings, models, eff_targets, online_peers, avoid_local

    async def create_mission(
        self,
        *,
        project: str,
        goal: str,
        tasks: list[dict[str, Any]],
        title: str | None = None,
        mode: str | None = None,
        max_turns: int = 8,
        initial_note: str | None = None,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        settings = self.db.get_settings()
        projects_root = str(settings["projects_root"])
        repo_dir = Path(self.opencode.resolve_project_dir(project, projects_root)).resolve()

        chosen_mode = (mode or str(settings.get("orchestrator_mode") or "supervised")).strip().lower()
        if chosen_mode not in _VALID_MODES:
            raise MissionError(f"Invalid mode '{chosen_mode}' (use 'supervised' or 'autonomous').")

        validate_task_dag(tasks)
        any_worktree = any(bool(t.get("worktree", True)) for t in tasks)
        if any_worktree and not await asyncio.to_thread(worktrees.is_git_repo, repo_dir):
            raise MissionError(
                f"Project '{repo_dir.name}' is not a git repository; set worktree=false or init git first."
            )

        base_branch, base_commit = await asyncio.to_thread(self._git_head_info, repo_dir)
        mission_title = (title or goal).strip()[:80]
        mission = self.db.create_mission(
            title=mission_title,
            goal=goal,
            project=repo_dir.name,
            repo_dir=str(repo_dir),
            base_branch=base_branch,
            base_commit=base_commit,
            mode=chosen_mode,
            max_turns=max_turns,
            thread_id=thread_id,
        )
        for t in tasks:
            self.db.add_mission_task(
                mission_id=mission["id"],
                role=str(t["role"]).strip(),
                title=str(t.get("title") or t["role"]).strip(),
                prompt=str(t["prompt"]).strip(),
                complexity=str(t.get("complexity") or "medium").strip().lower(),
                target=str(t.get("target") or "auto").strip(),
                depends_on=[str(d).strip() for d in (t.get("depends_on") or []) if str(d).strip()],
                use_worktree=bool(t.get("worktree", True)),
            )
        if initial_note and initial_note.strip():
            self.db.add_mission_note(mission["id"], "jarvis", initial_note.strip())

        fresh = self.db.get_mission(mission["id"]) or mission
        self._emit("mission_created", {"mission": fresh})

        dispatched = await self.dispatch_ready(mission["id"])
        updated = self.db.get_mission(mission["id"]) or fresh
        return {
            "ok": True,
            "mission": updated,
            "dispatched": dispatched,
        }

    async def dispatch_ready(self, mission_id: str | None = None) -> list[dict[str, Any]]:
        """Dispatch all DAG-ready queued tasks onto currently idle, capable compute slots."""
        async with self._dispatch_lock:
            missions = (
                [m for m in [self.db.get_mission(mission_id)] if m]
                if mission_id
                else self.db.list_missions(status="running", limit=-1)
            )
            if not missions:
                return []

            settings, models, eff_targets, online_peers, avoid_local = await asyncio.to_thread(
                self._fleet_state
            )
            target_tiers = settings.get("target_tiers")
            jarvis_auto = jarvis_auto_placement(
                settings, models, last_user_message_at=self.db.last_user_message_at(), now=time.time(),
            )
            active_tasks = self.db.list_active_mission_tasks()
            active_targets = [
                str(t.get("resolved_target") or "").upper()
                for t in active_tasks
                if t.get("resolved_target")
            ]
            busy_targets = busy_by_capacity(active_targets, eff_targets, models)
            busy_with = {
                str(t.get("resolved_target") or "").upper(): str(t.get("role") or "a task")
                for t in active_tasks
                if t.get("resolved_target")
            }

            dispatched: list[dict[str, Any]] = []
            for mission in missions:
                if mission["status"] not in ("running", "reviewing"):
                    continue
                tasks = mission.get("tasks") or []
                status_by_role = {t["role"]: t["status"] for t in tasks}

                ready = [
                    t for t in tasks
                    if t["status"] == "queued"
                    and all(status_by_role.get(dep) == "done" for dep in (t.get("depends_on") or []))
                ]
                ready.sort(key=lambda t: (_COMPLEXITY_ORDER.get(t["complexity"], 1), t["created_at"]))
                tasks_by_role = {t["role"]: t for t in tasks}
                for task in tasks:
                    if task["status"] == "queued" and task not in ready:
                        self._set_wait_reason(task, dependency_wait_reason(task, tasks_by_role))

                dispatch_failed = False
                for task in ready:
                    try:
                        chosen_target = select_target_for_task(
                            task["complexity"],
                            task["target"],
                            effective_targets=eff_targets,
                            models=models,
                            online_peers=online_peers,
                            busy_targets=busy_targets,
                            target_tiers=target_tiers if isinstance(target_tiers, dict) else None,
                            avoid_local_gpu=avoid_local,
                            jarvis_auto=jarvis_auto,
                        )
                    except MissionError as exc:
                        dispatch_failed = True
                        self.db.update_mission_task(
                            task["id"],
                            status="failed",
                            error=str(exc),
                            completed_at=time.time(),
                        )
                        continue

                    if not chosen_target:
                        self._set_wait_reason(task, no_machine_reason(task, busy_with))
                        continue

                    prompt_text = compose_worker_prompt(mission, task)
                    try:
                        res = await coding.open_coding_session(
                            self.db,
                            self.opencode,
                            {
                                "project": mission["repo_dir"],
                                "task": prompt_text,
                                "target": chosen_target,
                                "title": f"[{task['role']}] {task['title']}",
                                "worktree": bool(task["use_worktree"]),
                                "branch_slug": f"{mission['id'][-4:]}-{task['role']}",
                                "role": task["role"],
                                "mission_id": mission["id"],
                            },
                            mission_task_id=task["id"],
                            thread_id=mission.get("thread_id"),
                            on_dispatched=self.on_session_dispatched,
                            registry_models=models,
                        )
                    except (OpenCodeError, WorktreeError, ValueError, OSError, httpx.HTTPError) as exc:
                        current = self.db.get_mission_task(task["id"])
                        if not current or current["status"] != "queued":
                            # Ownership was saved before send. A timeout does not imply rejection.
                            if current and current["status"] == "running":
                                active_targets.append(chosen_target.upper())
                                busy_targets = busy_by_capacity(active_targets, eff_targets, models)
                                self._set_wait_reason(current, "Dispatch unconfirmed. Checking session.")
                            continue
                        dispatch_failed = True
                        self.db.update_mission_task(
                            task["id"],
                            status="failed",
                            resolved_target=chosen_target,
                            error=str(exc),
                            completed_at=time.time(),
                        )
                        continue

                    active_targets.append(chosen_target.upper())
                    busy_targets = busy_by_capacity(active_targets, eff_targets, models)
                    # A slow prompt acknowledgement can arrive after a worker has already finished.
                    current = self.db.get_mission_task(task["id"])
                    if not current or current["status"] not in ("running", "queued"):
                        continue
                    if current["opencode_session_id"] not in ("", None, res.get("session_id")):
                        continue
                    self.db.update_mission_task(
                        task["id"],
                        status="running",
                        resolved_target=chosen_target,
                        model_id=str(res.get("model_id") or ""),
                        opencode_session_id=str(res.get("session_id") or ""),
                        worktree_dir=str(res.get("worktree_dir") or ""),
                        branch_name=str(res.get("branch_name") or ""),
                        error="",
                        wait_reason="",
                    )
                    dispatched.append({
                        "mission_id": mission["id"],
                        "task_id": task["id"],
                        "role": task["role"],
                        "target": chosen_target,
                        "model_id": res.get("model_id"),
                        "session_id": res.get("session_id"),
                        "branch_name": res.get("branch_name"),
                    })

                refreshed = self.db.get_mission(mission["id"])
                if refreshed and refreshed["status"] == "running":
                    states = {item["status"] for item in refreshed["tasks"]}
                    if dispatch_failed and states <= {"failed", "done", "queued", "aborted"}:
                        refreshed = self.db.hold_mission(
                            mission["id"], "Dispatch failed. Inspect worker errors before retrying.",
                        )
                if refreshed:
                    self._emit("mission_updated", {"mission": refreshed})

            return dispatched

    def _set_wait_reason(self, task: dict[str, Any], reason: str) -> None:
        if str(task.get("wait_reason") or "") != reason:
            self.db.update_mission_task(task["id"], wait_reason=reason)
            task["wait_reason"] = reason

    def get_mission_status(self, mission_id: str | None = None) -> dict[str, Any]:
        if mission_id:
            mission = self.db.get_mission(mission_id)
        else:
            all_missions = self.db.list_missions(limit=1)
            mission = all_missions[0] if all_missions else None
        if not mission:
            raise MissionError("No mission found.")

        worktree_checks: dict[str, Any] = {}
        repo = Path(mission["repo_dir"])
        for t in mission.get("tasks") or []:
            if t.get("worktree_dir") and t.get("branch_name"):
                with contextlib.suppress(WorktreeError, OSError):
                    worktree_checks[t["role"]] = worktrees.inspect_worktree(
                        repo,
                        Path(t["worktree_dir"]),
                        str(t["branch_name"]),
                        str(mission.get("base_commit") or ""),
                    )

        settings, models, eff_targets, online_peers, _ = self._fleet_state()
        target_tiers = settings.get("target_tiers")
        model_by_id = {str(m["id"]): m for m in models}
        busy = {
            str(t.get("resolved_target") or "").upper()
            for t in self.db.list_active_mission_tasks()
            if t.get("resolved_target")
        }
        fleet = [
            {
                "target": tid,
                "model_id": mid,
                "tier": infer_target_tier(
                    tid, model_by_id.get(mid), target_tiers if isinstance(target_tiers, dict) else None,
                ),
                "online": online_peers.get(tid, True),
                "busy": tid in busy,
            }
            for tid, mid in eff_targets.items()
            if tid not in ("SYCL0", "ALL")
        ]

        return {
            "mission": mission,
            "worktrees": worktree_checks,
            "fleet": fleet,
        }

    async def update_mission(
        self,
        mission_id: str,
        *,
        add_tasks: list[dict[str, Any]] | None = None,
        steer_task: dict[str, Any] | None = None,
        retry_task: dict[str, Any] | None = None,
        post_note: str | None = None,
        note_author: str = "jarvis",
        status: str | None = None,
        summary: str | None = None,
    ) -> dict[str, Any]:
        mission = self.db.get_mission(mission_id)
        if not mission:
            raise MissionError(f"Mission '{mission_id}' not found.")

        existing_tasks = mission.get("tasks") or []
        by_role = {t["role"]: t for t in existing_tasks}
        actions: list[str] = []

        if post_note and post_note.strip():
            self.db.add_mission_note(mission_id, note_author, post_note.strip())
            actions.append("note_added")

        if add_tasks:
            validate_task_dag(add_tasks, existing_roles=set(by_role))
            for t in add_tasks:
                self.db.add_mission_task(
                    mission_id=mission_id,
                    role=str(t["role"]).strip(),
                    title=str(t.get("title") or t["role"]).strip(),
                    prompt=str(t["prompt"]).strip(),
                    complexity=str(t.get("complexity") or "medium").strip().lower(),
                    target=str(t.get("target") or "auto").strip(),
                    depends_on=[str(d).strip() for d in (t.get("depends_on") or []) if str(d).strip()],
                    use_worktree=bool(t.get("worktree", True)),
                )
            actions.append(f"added_{len(add_tasks)}_tasks")

        if steer_task:
            role = str(steer_task.get("role") or "").strip()
            prompt = str(steer_task.get("prompt") or "").strip()
            task = by_role.get(role)
            if not task or not task.get("opencode_session_id"):
                raise MissionError(f"Cannot steer task '{role}': no active OpenCode session.")
            _, models = self.telemetry.load_registry_models()
            await coding.send_to_coding_session(
                self.db,
                self.opencode,
                {
                    "session_id": task["opencode_session_id"],
                    "prompt": prompt,
                    "target": steer_task.get("target"),
                },
                thread_id=mission.get("thread_id"),
                on_dispatched=self.on_session_dispatched,
                registry_models=models,
            )
            self.db.update_mission_task(task["id"], status="running", error="")
            actions.append(f"steered_{role}")

        if retry_task:
            role = str(retry_task.get("role") or "").strip()
            task = by_role.get(role)
            if not task:
                raise MissionError(f"Cannot retry unknown task role '{role}'.")
            updates: dict[str, Any] = {
                "status": "queued",
                "error": "",
                "completed_at": None,
                "opencode_session_id": "",
                "resolved_target": "",
            }
            if retry_task.get("target"):
                updates["target"] = str(retry_task["target"]).strip()
            if retry_task.get("complexity"):
                updates["complexity"] = str(retry_task["complexity"]).strip().lower()
            if retry_task.get("prompt"):
                updates["prompt"] = str(retry_task["prompt"]).strip()
            self.db.update_mission_task(task["id"], **updates)
            actions.append(f"requeued_{role}")

        patch: dict[str, Any] = {}
        if (retry_task or add_tasks) and mission["status"] == "awaiting_user" and not status:
            patch["status"] = "running"
        if status:
            patch["status"] = status
            if status in ("completed", "failed", "aborted"):
                patch["completed_at"] = time.time()
        if summary is not None:
            patch["summary"] = summary
        if patch:
            self.db.update_mission(mission_id, **patch)
            actions.append(f"status_{status or 'updated'}")

        dispatched: list[dict[str, Any]] = []
        if add_tasks or retry_task:
            dispatched = await self.dispatch_ready(mission_id)

        updated = self.db.get_mission(mission_id) or mission
        self._emit("mission_updated", {"mission": updated})
        return {"ok": True, "actions": actions, "dispatched": dispatched, "mission": updated}

    async def review_task(
        self,
        mission_id: str,
        role: str,
        verdict: str,
        feedback: str = "",
    ) -> dict[str, Any]:
        """Settle a task in review: approve it, send it back to its worker, or reject it.

        approve: the task is done and its dependents may start.
        revise:  the feedback goes to the same worker session, at most
                 MAX_REVIEW_ROUNDS times; the task is reviewed again when it finishes.
        reject:  the task fails; update_mission(retry_task=...) can requeue it.
        """
        mission = self.db.get_mission(mission_id)
        if not mission:
            raise MissionError(f"Mission '{mission_id}' not found.")
        task = next((t for t in mission.get("tasks") or [] if t["role"] == role), None)
        if not task:
            raise MissionError(f"Mission '{mission_id}' has no task '{role}'.")
        if task["status"] != "in_review":
            return {"ok": False, "error": f"Task '{role}' is {task['status']}, not in review."}
        verdict = verdict.strip().lower()
        feedback = feedback.strip()

        if verdict == "approve":
            self.db.update_mission_task(task["id"], status="done")
            if feedback:
                self.db.add_mission_note(mission_id, "jarvis", f"Review of {role}: {feedback}")
            await self.dispatch_ready(mission_id)
        elif verdict == "revise":
            rounds = int(task.get("review_rounds") or 0)
            if rounds >= MAX_REVIEW_ROUNDS:
                return {
                    "ok": False,
                    "error": (
                        f"Task '{role}' was already sent back {rounds} time(s), the limit. "
                        "Approve it or reject it."
                    ),
                }
            if not feedback:
                return {"ok": False, "error": "Say what to fix: feedback is required to revise."}
            _, models = self.telemetry.load_registry_models()
            sent = await coding.send_to_coding_session(
                self.db,
                self.opencode,
                {
                    "session_id": task["opencode_session_id"],
                    "prompt": (
                        "Review feedback from J.A.R.V.I.S. (the mission coordinator):\n"
                        f"{feedback}\n\n"
                        "Fix these, re-run the project's checks, commit on your branch, and finish "
                        "with a short summary of what changed."
                    ),
                },
                thread_id=mission.get("thread_id"),
                on_dispatched=self.on_session_dispatched,
                registry_models=models,
            )
            if not sent.get("ok"):
                return {"ok": False, "error": sent.get("error") or "Could not reach the worker."}
            self.db.update_mission_task(
                task["id"], status="running", review_rounds=rounds + 1, completed_at=None,
            )
        elif verdict == "reject":
            self.db.update_mission_task(
                task["id"],
                status="failed",
                error=f"Rejected in review: {feedback or 'no reason given'}",
                completed_at=time.time(),
            )
        else:
            return {"ok": False, "error": "verdict must be approve, revise or reject."}

        updated = self.db.get_mission(mission_id) or mission
        self._emit("mission_updated", {"mission": updated})
        return {"ok": True, "role": role, "verdict": verdict, "mission": updated}

    async def abort_mission(self, mission_id: str) -> dict[str, Any]:
        mission = self.db.get_mission(mission_id)
        if not mission:
            raise MissionError(f"Mission '{mission_id}' not found.")

        aborted_sessions: list[str] = []
        now = time.time()
        for t in mission.get("tasks") or []:
            holds_worker = t["status"] in ("running", "waiting_permission", "waiting_input", "in_review")
            if holds_worker and t.get("opencode_session_id"):
                with contextlib.suppress(OpenCodeError, Exception):
                    await self.opencode.abort_session(
                        t["opencode_session_id"],
                        directory=t.get("worktree_dir") or mission["repo_dir"],
                    )
                aborted_sessions.append(t["opencode_session_id"])
            if t["status"] in ("queued", "running", "waiting_permission", "waiting_input", "in_review"):
                self.db.update_mission_task(t["id"], status="aborted", completed_at=now)

        updated = self.db.update_mission(mission_id, status="aborted", completed_at=now) or mission
        self._emit("mission_updated", {"mission": updated})
        return {"ok": True, "aborted_sessions": aborted_sessions, "mission": updated}

    async def delete_mission(self, mission_id: str) -> dict[str, Any]:
        mission = self.db.get_mission(mission_id)
        if not mission:
            raise MissionError(f"Mission '{mission_id}' not found.")

        aborted_sessions: list[str] = []
        worker_sessions: list[str] = []
        for t in mission.get("tasks") or []:
            sid = str(t.get("opencode_session_id") or "")
            if sid:
                worker_sessions.append(sid)
            if t["status"] in ("running", "waiting_permission", "waiting_input", "in_review") and sid:
                with contextlib.suppress(OpenCodeError, Exception):
                    await self.opencode.abort_session(
                        sid,
                        directory=t.get("worktree_dir") or mission["repo_dir"],
                    )
                aborted_sessions.append(sid)

        self.db.delete_mission(mission_id)
        self._emit("mission_deleted", {"id": mission_id})
        return {
            "ok": True,
            "id": mission_id,
            "aborted_sessions": aborted_sessions,
            "worker_sessions": worker_sessions,
        }

    def merge_mission(
        self,
        mission_id: str,
        *,
        commit_uncommitted: bool = True,
        cleanup: bool = True,
        allow_supervised: bool = False,
    ) -> dict[str, Any]:
        mission = self.db.get_mission(mission_id)
        if not mission:
            raise MissionError(f"Mission '{mission_id}' not found.")

        mission_mode = str(mission.get("mode") or "supervised")
        repo = Path(mission["repo_dir"])
        settings = self.db.get_settings()
        global_mode = str(settings.get("orchestrator_mode") or "supervised")
        mode = "autonomous" if "autonomous" in (mission_mode, global_mode) else mission_mode
        projects_root = Path(str(settings["projects_root"])).expanduser()

        mergeable = [
            t for t in (mission.get("tasks") or [])
            if t["status"] == "done" and t.get("worktree_dir") and t.get("branch_name")
        ]
        if not mergeable:
            return {"ok": True, "merged": [], "note": "No completed worktree branches to merge."}

        if not allow_supervised and mode != "autonomous":
            checks = {
                t["role"]: worktrees.inspect_worktree(
                    repo,
                    Path(t["worktree_dir"]),
                    str(t["branch_name"]),
                    str(mission.get("base_commit") or ""),
                )["merge_check"]
                for t in mergeable
            }
            return {
                "ok": False,
                "requires_approval": True,
                "mode": mode,
                "merge_checks": checks,
                "error": (
                    "Mission is running in 'supervised' mode; ask the user to click Merge in the "
                    "HUD or switch mode to 'autonomous'."
                ),
            }

        merged: list[dict[str, Any]] = []
        for t in mergeable:
            res = worktrees.merge_worktree(
                repo,
                Path(t["worktree_dir"]),
                projects_root,
                str(t["branch_name"]),
                commit_uncommitted=commit_uncommitted,
                commit_message=f"[{t['role']}] {t['title']}",
                cleanup=cleanup,
            )
            merged.append({"role": t["role"], **res})

        updated = self.db.update_mission(
            mission_id, status="completed", completed_at=time.time(),
        ) or mission
        self._emit("mission_completed", {"mission": updated})
        return {"ok": True, "merged": merged, "mission": updated}
