"""OpenCode coding-session orchestration tools for J.A.R.V.I.S."""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from jarvis.server import checks, worktrees
from jarvis.server.agent_activity import activity_summary
from jarvis.server.db import JarvisDB
from jarvis.server.opencode import OpenCodeClient, OpenCodeError, check_model_route
from jarvis.server.telemetry import effective_target_models, resolve_coding_model, resolve_target_key
from jarvis.server.worktrees import WorktreeError


def resolve_coding_session(
    db: JarvisDB,
    args: dict[str, Any],
    *,
    thread_id: str | None = None,
) -> tuple[str, str | None, dict[str, Any] | None]:
    """Resolve an OpenCode session by explicit ID, project hint, thread, or latest tracked."""
    raw_sid = str(args.get("session_id") or "").strip()
    project_hint = str(args.get("project") or "").strip().lower()
    tracked_list = db.list_coding_sessions(limit=50)

    if raw_sid:
        exact = db.get_coding_session(raw_sid)
        if exact:
            return raw_sid, exact["project_dir"], exact
        # A shortened id (e.g. 'ses_d82c26' from an earlier reply), if it is unambiguous
        if raw_sid.startswith("ses_") and len(raw_sid) >= 8:
            prefixed = [r for r in tracked_list if r["opencode_session_id"].startswith(raw_sid)]
            if len(prefixed) == 1:
                rec = prefixed[0]
                return rec["opencode_session_id"], rec["project_dir"], rec
        low = raw_sid.lower()
        for rec in tracked_list:
            base = Path(rec["project_dir"]).name.lower()
            if base == low or low in rec["title"].lower():
                return rec["opencode_session_id"], rec["project_dir"], rec
        return raw_sid, None, None

    if project_hint:
        for rec in tracked_list:
            base = Path(rec["project_dir"]).name.lower()
            if base == project_hint or project_hint in base or project_hint in rec["title"].lower():
                return rec["opencode_session_id"], rec["project_dir"], rec

    if thread_id:
        for rec in tracked_list:
            if rec.get("thread_id") == thread_id:
                return rec["opencode_session_id"], rec["project_dir"], rec

    if tracked_list:
        rec = tracked_list[0]
        return rec["opencode_session_id"], rec["project_dir"], rec

    raise ValueError("No coding session found. Open one first with open_coding_session.")


async def open_coding_session(
    db: JarvisDB,
    opencode: OpenCodeClient,
    args: dict[str, Any],
    *,
    thread_id: str | None = None,
    on_dispatched: Callable[..., Any] | None = None,
    registry_models: list[dict[str, Any]] | None = None,
    mission_task_id: str = "",
    avoid_local_gpu: bool = False,
    online_peers: dict[str, bool] | None = None,
) -> dict[str, Any]:
    settings = db.get_settings()
    projects_root = Path(str(settings["projects_root"])).expanduser()
    repo_dir = opencode.resolve_project_dir(
        str(args.get("project", "")),
        str(projects_root),
    )
    task = str(args.get("task", "")).strip()
    if not task:
        raise ValueError("task cannot be empty")
    raw_target = str(args.get("target") or args.get("machine") or "").strip() or None
    raw_model = str(args.get("model") or "").strip() or None
    models_list = registry_models or []

    # Co-residency protection: if a dual-card model (e.g. Flash-Next) is resident on the main box
    # and the user didn't explicitly ask for a local card/model, route to an online remote peer
    # (preferring VICTUS -> HP) so the coding agent doesn't evict J.A.R.V.I.S. off both B70s.
    if avoid_local_gpu and not raw_model and not raw_target and models_list:
        eff_targets = effective_target_models(settings, models_list)
        model_by_id = {str(m["id"]): m for m in models_list}
        peer_order = ("VICTUS", "HP")
        remote_targets = [
            tid for tid, mid in eff_targets.items()
            if (model_by_id.get(mid) or {}).get("peer")
            and (not online_peers or online_peers.get(tid, True))
        ]
        remote_targets.sort(
            key=lambda t: (peer_order.index(t) if t in peer_order else len(peer_order), t)
        )
        if remote_targets:
            raw_target = remote_targets[0]

    model_id, resolved_target = resolve_coding_model(
        settings,
        models_list,
        model=raw_model,
        target=raw_target,
    )
    title = str(args.get("title") or task[:64])
    use_worktree = bool(args.get("worktree"))
    role = str(args.get("role") or "").strip()
    mission_id = str(args.get("mission_id") or "").strip()

    wt_info: dict[str, str] | None = None
    session_dir = repo_dir
    if use_worktree:
        slug_src = role or str(args.get("branch_slug") or title)
        wt_info = worktrees.create_worktree(Path(repo_dir), projects_root, slug_src)
        session_dir = wt_info["worktree_dir"]

    try:
        await opencode.ensure_running()
        await check_model_route(opencode, model_id, session_dir)
        created = await opencode.create_session(session_dir, title=title)
        sid = str(created.get("id") or "")
        if not sid:
            raise OpenCodeError("OpenCode returned a session without an id")

    except Exception:
        if wt_info:
            with contextlib.suppress(WorktreeError):
                worktrees.remove_worktree(
                    Path(wt_info["repo_dir"]),
                    Path(wt_info["worktree_dir"]),
                    projects_root,
                    wt_info["branch_name"],
                    delete_branch=True,
                    force=True,
                )
        raise

    record = db.upsert_coding_session(
        opencode_session_id=sid,
        title=created.get("title") or title,
        project_dir=session_dir,
        model_id=model_id,
        thread_id=thread_id,
        repo_dir=wt_info["repo_dir"] if wt_info else repo_dir,
        worktree_dir=wt_info["worktree_dir"] if wt_info else "",
        branch_name=wt_info["branch_name"] if wt_info else "",
        base_commit=wt_info["base_commit"] if wt_info else "",
        target=resolved_target or "",
        mission_id=mission_id,
        role=role,
    )
    if mission_id and mission_task_id:
        owner = db.get_mission_task(mission_task_id)
        if not owner or owner["mission_id"] != mission_id or owner["status"] != "queued":
            raise OpenCodeError("Task changed before dispatch")
        db.update_mission_task(owner["id"], status="running", opencode_session_id=sid,
                               resolved_target=resolved_target, model_id=model_id,
                               worktree_dir=record["worktree_dir"] or "",
                               branch_name=record["branch_name"] or "", error="", wait_reason="")
    accepted = None
    if on_dispatched:
        accepted = on_dispatched(
            session_id=sid,
            project_dir=session_dir,
            thread_id=thread_id,
            title=record["title"],
            model_id=model_id,
            baseline_msg_count=0,
        )
    # Once sending begins the remote outcome may be unknown. Retain the worktree and ownership.
    await opencode.send_prompt(sid, task, directory=session_dir, model_id=model_id, async_mode=True)
    if callable(accepted):
        accepted()
    return {
        "ok": True,
        "session_id": sid,
        "title": record["title"],
        "project_dir": session_dir,
        "repo_dir": record["repo_dir"],
        "worktree_dir": record["worktree_dir"] or None,
        "branch_name": record["branch_name"] or None,
        "model_id": model_id,
        "target": resolved_target,
        "local_url": opencode.external_session_url(sid, use_tailscale=False),
        "tailscale_url": opencode.external_session_url(sid, use_tailscale=True),
        "_ui_event": {
            "type": "coding_session_opened",
            "session": record,
            "auto_open": bool(settings.get("auto_open_coding_tab", True)),
        },
    }


def compact_question(q: dict[str, Any]) -> dict[str, Any]:
    """A pending OpenCode question in the shape the model and alerts need."""
    return {
        "question_id": str(q.get("id") or ""),
        "session_id": str(q.get("sessionID") or ""),
        "questions": [
            {
                "question": str(item.get("question") or ""),
                "header": str(item.get("header") or ""),
                "multiple": bool(item.get("multiple")),
                "options": [
                    {"label": str(o.get("label") or ""), "description": str(o.get("description") or "")}
                    for o in (item.get("options") or [])
                ],
            }
            for item in (q.get("questions") or [])
        ],
    }


def _match_answer(raw: Any, item: dict[str, Any]) -> list[str]:
    """Turn one model answer into OpenCode's list of labels for one question.

    Accepts a label, a list of labels (multiple choice), or free text. A label
    matches case-insensitively, or by prefix (models often drop '(Recommended)');
    anything else is sent as the user's own free-text answer.
    """
    picks = raw if isinstance(raw, list) else [raw]
    labels = [str(o.get("label") or "") for o in (item.get("options") or [])]
    out: list[str] = []
    for pick in picks:
        text = str(pick).strip()
        if not text:
            continue
        low = text.lower()
        exact = [lab for lab in labels if lab.lower() == low]
        prefix = [lab for lab in labels if lab.lower().startswith(low)]
        out.append(exact[0] if exact else prefix[0] if len(prefix) == 1 else text)
    return out


async def pending_questions_for(
    opencode: OpenCodeClient, session_id: str, directory: str | None,
) -> list[dict[str, Any]]:
    return [
        q for q in await opencode.list_all_questions([directory])
        if q.get("sessionID") == session_id
    ]


async def list_coding_sessions(db: JarvisDB, opencode: OpenCodeClient) -> dict[str, Any]:
    tracked = db.list_coding_sessions(limit=30)
    live_up = await opencode.healthy()
    if not live_up:
        return {
            "opencode_up": False,
            "sessions": [
                {
                    "session_id": r["opencode_session_id"],
                    "title": r["title"],
                    "project": Path(r["project_dir"]).name,
                    "project_dir": r["project_dir"],
                    "model_id": r["model_id"],
                    "status": "offline",
                }
                for r in tracked[:15]
            ],
            "pending_permissions": [],
        }
    dirs = [r["project_dir"] for r in tracked if r.get("project_dir")]
    statuses = await opencode.get_all_statuses(dirs)
    live = await opencode.list_all_sessions(dirs)
    permissions = await opencode.list_all_permissions(dirs)
    questions = await opencode.list_all_questions(dirs)
    questions_by_sid: dict[str, int] = {}
    for q in questions:
        qsid = str(q.get("sessionID") or "")
        if qsid:
            questions_by_sid[qsid] = questions_by_sid.get(qsid, 0) + 1

    perms_by_sid: dict[str, int] = {}
    for p in permissions:
        psid = str(p.get("sessionID") or p.get("session_id") or "")
        if psid:
            perms_by_sid[psid] = perms_by_sid.get(psid, 0) + 1

    merged: dict[str, dict[str, Any]] = {}
    for r in tracked:
        sid = r["opencode_session_id"]
        st = statuses.get(sid, {"type": "idle"})
        merged[sid] = {
            "session_id": sid,
            "title": r["title"],
            "project": Path(r["project_dir"]).name,
            "project_dir": r["project_dir"],
            "model_id": r["model_id"],
            "status": st.get("type", "idle") if isinstance(st, dict) else str(st),
            "pending_permissions": perms_by_sid.get(sid, 0),
            "pending_questions": questions_by_sid.get(sid, 0),
            "updated_at": r["updated_at"],
        }
    for s in live:
        sid = str(s.get("id") or "")
        if not sid or sid in merged:
            continue
        st = statuses.get(sid, {"type": "idle"})
        pdir = str(s.get("directory") or "")
        merged[sid] = {
            "session_id": sid,
            "title": s.get("title") or sid,
            "project": Path(pdir).name if pdir else "",
            "project_dir": pdir,
            "model_id": "",
            "status": st.get("type", "idle") if isinstance(st, dict) else str(st),
            "pending_permissions": perms_by_sid.get(sid, 0),
            "pending_questions": questions_by_sid.get(sid, 0),
            "updated_at": ((s.get("time") or {}).get("updated") or 0) / 1000.0,
        }

    ordered = sorted(merged.values(), key=lambda x: x.get("updated_at") or 0, reverse=True)[:15]
    return {
        "opencode_up": True,
        "sessions": ordered,
        "pending_permissions": permissions,
        "pending_questions": [compact_question(q) for q in questions],
    }


async def inspect_coding_session(
    db: JarvisDB,
    opencode: OpenCodeClient,
    args: dict[str, Any],
    *,
    thread_id: str | None = None,
) -> dict[str, Any]:
    sid, directory, _tracked = resolve_coding_session(db, args, thread_id=thread_id)
    await opencode.ensure_running()
    observe = (opencode.observe_session if hasattr(type(opencode), "observe_session")
               else opencode.get_session_detail)
    detail = await observe(sid, directory=directory)
    compact_msgs = []
    for msg in detail["messages"][-8:]:
        info = msg.get("info") or {}
        parts = msg.get("parts") or []
        text_bits = [p.get("text", "") for p in parts if p.get("type") == "text" and p.get("text")]
        tool_bits = []
        for p in parts:
            if p.get("type") != "tool":
                continue
            st = p.get("state") or {}
            entry: dict[str, Any] = {
                "tool": p.get("tool"),
                "status": st.get("status"),
            }
            if st.get("title"):
                entry["title"] = str(st["title"])[:160]
            if st.get("input") is not None:
                raw_in = st["input"]
                in_txt = raw_in if isinstance(raw_in, str) else json.dumps(raw_in, ensure_ascii=False)
                entry["input"] = in_txt[:260]
            if st.get("error"):
                entry["error"] = str(st["error"])[:500]
            elif st.get("output"):
                entry["output"] = str(st["output"])[:500]
            tool_bits.append(entry)
        error = info.get("error")
        compact_msgs.append({
            "role": info.get("role"),
            "finish": info.get("finish"),
            "error_type": (error.get("name", "unknown") if isinstance(error, dict)
                           else ("unknown" if error else None)),
            "raw_tool_markup": any("<｜DSML｜" in text for text in text_bits),
            "text": "\n".join(text_bits)[:1600],
            "tools": tool_bits[-10:],
        })

    changed = [
        {
            "file": d.get("file") or d.get("path") or "",
            "additions": d.get("additions"),
            "deletions": d.get("deletions"),
        }
        for d in detail["diffs"][:30]
    ]
    return {
        "session_id": sid,
        "title": (detail["session"] or {}).get("title"),
        "project_dir": directory or (detail["session"] or {}).get("directory"),
        "status": detail["status"],
        "pending_permissions": detail["permissions"],
        "pending_questions": [compact_question(q) for q in detail.get("questions") or []],
        "changed_files": changed if detail.get("diffs_available", True) else None,
        "recent_messages": compact_msgs,
        "since_last_prompt": activity_summary(detail["messages"]),
    }


async def send_to_coding_session(
    db: JarvisDB,
    opencode: OpenCodeClient,
    args: dict[str, Any],
    *,
    thread_id: str | None = None,
    on_dispatched: Callable[..., Any] | None = None,
    registry_models: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    sid, directory, tracked = resolve_coding_session(db, args, thread_id=thread_id)
    prompt = str(args["prompt"]).strip()
    if not prompt:
        raise ValueError("prompt cannot be empty")
    await opencode.ensure_running()
    # A session blocked on its question tool stays busy: a new prompt would only
    # queue behind the unanswered question and never be read.
    waiting = await pending_questions_for(opencode, sid, directory)
    if waiting:
        return {
            "ok": False,
            "session_id": sid,
            "error": (
                "This session is waiting on a question from the agent, so a new message would only "
                "queue behind it. Answer it with answer_coding_question instead."
            ),
            "pending_questions": [compact_question(q) for q in waiting],
        }
    raw_target = str(args.get("target") or args.get("machine") or "").strip() or None
    raw_model = str(args.get("model") or "").strip() or None
    resolved_target: str | None = None
    if raw_model or raw_target:
        model_id, resolved_target = resolve_coding_model(
            db.get_settings(),
            registry_models or [],
            model=raw_model,
            target=raw_target,
        )
    else:
        model_id = tracked["model_id"] if tracked else None
        if model_id and registry_models:
            matched = next((m for m in registry_models if m["id"] == model_id), None)
            if matched:
                resolved_target = str(matched.get("device") or "ALL").upper()
            elif "/" in model_id:
                resolved_target = resolve_target_key(model_id.split("/", 1)[0], registry_models)
    await check_model_route(opencode, model_id, directory)
    observe = (opencode.observe_session if hasattr(type(opencode), "observe_session")
               else opencode.get_session_detail)
    detail = await observe(sid, directory=directory)
    messages = detail.get("messages") or []
    accepted = None
    if on_dispatched:
        accepted = on_dispatched(
            session_id=sid,
            project_dir=directory or "",
            thread_id=thread_id or (tracked.get("thread_id") if tracked else None),
            title=(tracked.get("title") if tracked else sid),
            model_id=str(model_id or ""),
            baseline_msg_count=len(messages),
            baseline_id=messages[-1].get("info", {}).get("id", "") if messages else "",
        )
    res = await opencode.send_prompt(
        sid, prompt, directory=directory, model_id=model_id, async_mode=True,
    )
    if callable(accepted):
        accepted()
    if tracked and model_id and model_id != tracked.get("model_id"):
        db.upsert_coding_session(
            opencode_session_id=sid,
            title=tracked["title"],
            project_dir=tracked["project_dir"],
            model_id=model_id,
            thread_id=tracked.get("thread_id"),
        )
    return {
        "ok": True,
        "session_id": sid,
        "project_dir": directory,
        "model_id": model_id,
        "target": resolved_target,
        "response": res,
    }


async def abort_coding_session(
    db: JarvisDB,
    opencode: OpenCodeClient,
    args: dict[str, Any],
    *,
    thread_id: str | None = None,
) -> dict[str, Any]:
    sid, directory, _tracked = resolve_coding_session(db, args, thread_id=thread_id)
    await opencode.ensure_running()
    return await opencode.abort_session(sid, directory=directory)


async def respond_coding_permission(
    db: JarvisDB,
    opencode: OpenCodeClient,
    args: dict[str, Any],
    *,
    thread_id: str | None = None,
) -> dict[str, Any]:
    """Reject a pending permission on the model's behalf; never approve one.

    The model's context holds web pages, search results and file contents, any of
    which can carry injected instructions, and an approval lets OpenCode run shell
    commands on the host. So granting stays with a human click in the HUD
    (POST /api/coding/sessions/{sid}/permissions/{pid}); the model may only refuse.
    """
    decision = str(args.get("decision") or "reject")
    if decision != "reject":
        return {
            "ok": False,
            "error": (
                "Approving OpenCode permissions requires the user to click Approve in the HUD's "
                "coding panel. Tell the user the request is waiting there; do not retry."
            ),
        }
    sid, directory, _tracked = resolve_coding_session(db, args, thread_id=thread_id)
    pid = str(args["permission_id"])
    await opencode.ensure_running()
    return await opencode.reply_permission(sid, pid, decision, directory=directory)


async def answer_coding_question(
    db: JarvisDB,
    opencode: OpenCodeClient,
    args: dict[str, Any],
    *,
    thread_id: str | None = None,
) -> dict[str, Any]:
    """Answer (or dismiss) a question an agent asked through OpenCode's question tool."""
    sid, directory, _tracked = resolve_coding_session(db, args, thread_id=thread_id)
    await opencode.ensure_running()
    pending = await pending_questions_for(opencode, sid, directory)
    wanted = str(args.get("question_id") or "").strip()
    match = next((q for q in pending if q.get("id") == wanted), None) if wanted else (
        pending[0] if pending else None
    )
    if match is None:
        return {
            "ok": False,
            "session_id": sid,
            "error": "No pending question on this session." if not wanted
            else f"Question {wanted} is not pending on this session (already answered?).",
        }
    qid = str(match["id"])
    if args.get("reject"):
        return await opencode.reject_question(qid, directory=directory)

    items = match.get("questions") or []
    raw_answers = args.get("answers")
    if not isinstance(raw_answers, list) or not raw_answers:
        return {
            "ok": False,
            "error": "Give one answer per question in `answers`.",
            "pending_question": compact_question(match),
        }
    if len(raw_answers) != len(items):
        return {
            "ok": False,
            "error": f"The agent asked {len(items)} question(s); got {len(raw_answers)} answer(s).",
            "pending_question": compact_question(match),
        }
    answers = [_match_answer(raw, item) for raw, item in zip(raw_answers, items, strict=True)]
    if any(not a for a in answers):
        return {
            "ok": False,
            "error": "Every answer must be non-empty.",
            "pending_question": compact_question(match),
        }
    result = await opencode.reply_question(qid, answers, directory=directory)
    return {**result, "session_id": sid}


def _require_worktree_session(
    db: JarvisDB,
    args: dict[str, Any],
    *,
    thread_id: str | None = None,
) -> dict[str, Any]:
    sid, _dir, tracked = resolve_coding_session(db, args, thread_id=thread_id)
    if not tracked or not tracked.get("worktree_dir") or not tracked.get("branch_name"):
        raise WorktreeError(
            f"Coding session '{sid}' is not running in an isolated git worktree."
        )
    return tracked


def inspect_worktree_diff(
    db: JarvisDB,
    args: dict[str, Any],
    *,
    thread_id: str | None = None,
) -> dict[str, Any]:
    tracked = _require_worktree_session(db, args, thread_id=thread_id)
    info = worktrees.inspect_worktree(
        Path(tracked["repo_dir"]),
        Path(tracked["worktree_dir"]),
        str(tracked["branch_name"]),
        str(tracked.get("base_commit") or ""),
    )
    return {
        "session_id": tracked["opencode_session_id"],
        "title": tracked["title"],
        "target": tracked.get("target") or None,
        **info,
    }


def run_worktree_checks(
    db: JarvisDB,
    args: dict[str, Any],
    *,
    thread_id: str | None = None,
) -> dict[str, Any]:
    """Run the project's tests and lint in a session's worktree (blocking; call in a thread)."""
    tracked = _require_worktree_session(db, args, thread_id=thread_id)
    repo_dir = str(tracked.get("repo_dir") or "")
    result = checks.run_worktree_checks(
        Path(tracked["worktree_dir"]),
        project=Path(repo_dir).name if repo_dir else "",
        overrides=db.get_settings().get("worktree_check_commands") or {},
    )
    return {"session_id": tracked["opencode_session_id"], **result}


def merge_coding_worktree(
    db: JarvisDB,
    args: dict[str, Any],
    *,
    thread_id: str | None = None,
    allow_supervised: bool = False,
) -> dict[str, Any]:
    tracked = _require_worktree_session(db, args, thread_id=thread_id)
    settings = db.get_settings()
    mode = str(settings.get("orchestrator_mode") or "supervised")
    if not allow_supervised and mode != "autonomous":
        dry = worktrees.inspect_worktree(
            Path(tracked["repo_dir"]),
            Path(tracked["worktree_dir"]),
            str(tracked["branch_name"]),
            str(tracked.get("base_commit") or ""),
        )
        return {
            "ok": False,
            "requires_approval": True,
            "orchestrator_mode": mode,
            "branch_name": tracked["branch_name"],
            "merge_check": dry["merge_check"],
            "error": (
                "Orchestrator mode is 'supervised', so merging worktree branches requires the user "
                "to click Merge in the HUD (or switch orchestrator_mode to 'autonomous' in Settings)."
            ),
        }
    projects_root = Path(str(settings["projects_root"])).expanduser()
    res = worktrees.merge_worktree(
        Path(tracked["repo_dir"]),
        Path(tracked["worktree_dir"]),
        projects_root,
        str(tracked["branch_name"]),
        commit_uncommitted=bool(args.get("commit_uncommitted", False)),
        commit_message=str(args.get("commit_message") or "").strip() or None,
        cleanup=bool(args.get("cleanup", False)),
    )
    return {"session_id": tracked["opencode_session_id"], **res}


def cleanup_coding_worktree(
    db: JarvisDB,
    args: dict[str, Any],
    *,
    thread_id: str | None = None,
) -> dict[str, Any]:
    tracked = _require_worktree_session(db, args, thread_id=thread_id)
    settings = db.get_settings()
    projects_root = Path(str(settings["projects_root"])).expanduser()
    res = worktrees.remove_worktree(
        Path(tracked["repo_dir"]),
        Path(tracked["worktree_dir"]),
        projects_root,
        str(tracked["branch_name"]),
        delete_branch=bool(args.get("delete_branch", False)),
        force=bool(args.get("force", False)),
    )
    return {"session_id": tracked["opencode_session_id"], **res}
