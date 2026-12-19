"""J.A.R.V.I.S. ToolRuntime package: OpenCode, project Q&A, web/weather, hardware, and mcpo."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx

from jarvis.server.config import ServerConfig
from jarvis.server.db import JarvisDB
from jarvis.server.media import MediaManager
from jarvis.server.missions import MissionError, MissionManager, is_dual_card_loaded
from jarvis.server.opencode import OpenCodeClient, OpenCodeError
from jarvis.server.telemetry import TelemetryCollector, effective_target_models, resolve_unload_target
from jarvis.server.tools import coding, mcpo, planner, project, web
from jarvis.server.tools import media as media_tools
from jarvis.server.tools.mcpo import McpoEndpoint, deref_schema, extract_request_schema
from jarvis.server.tools.schemas import BUILTIN_SCHEMAS
from jarvis.server.tools.web import assert_public_url
from jarvis.server.worktrees import WorktreeError
from lai.proxy import Proxy

logger = logging.getLogger("jarvis.tools")

__all__ = [
    "BUILTIN_SCHEMAS",
    "READ_ONLY_TOOLS",
    "McpoEndpoint",
    "ToolRuntime",
    "assert_public_url",
    "deref_schema",
    "describe_action",
    "extract_request_schema",
    "is_read_only_tool",
]

# Tools that only inspect state or propose plans without mutating files, sessions,
# schedules, media, or GPU allocations. Everything else is gated in Plan mode and
# intercepted for confirmation when `confirm_before_action` is enabled.
READ_ONLY_TOOLS: frozenset[str] = frozenset({
    "list_coding_sessions",
    "inspect_coding_session",
    "inspect_worktree_diff",
    "get_mission_status",
    "list_missions",
    "list_projects",
    "list_project_files",
    "search_project_code",
    "read_project_file",
    "inspect_project_git",
    "web_search",
    "get_weather",
    "fetch_webpage",
    "list_calendar_events",
    "list_todos",
    "check_media_job",
    "list_media_jobs",
    "get_system_status",
    "get_diagnostics",
    "propose_plan",
    "list_memories",
    "save_memory",
})

_READ_ONLY_MCPO_PREFIXES = ("searxng_", "ldr_")


def is_read_only_tool(name: str) -> bool:
    """Return True if a tool is strictly read-only / non-mutating."""
    return name in READ_ONLY_TOOLS or name.startswith(_READ_ONLY_MCPO_PREFIXES)


# Names models use instead of a tool's own parameter name. Mapped before checking,
# so a call that says `prompt` where the schema says `task` still works.
_ARGUMENT_ALIASES: dict[str, dict[str, tuple[str, ...]]] = {
    "open_coding_session": {"task": ("prompt", "instructions", "description", "message")},
    "send_to_coding_session": {"prompt": ("message", "task", "text", "instructions")},
}

_SCHEMA_BY_NAME: dict[str, dict[str, Any]] = {
    s["function"]["name"]: s["function"].get("parameters") or {} for s in BUILTIN_SCHEMAS
}


def normalize_arguments(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Move aliased argument names onto the schema's names (the schema name wins)."""
    aliases = _ARGUMENT_ALIASES.get(name)
    if not aliases:
        return args
    out = dict(args)
    for canonical, alts in aliases.items():
        if str(out.get(canonical) or "").strip():
            continue
        for alt in alts:
            if str(out.get(alt) or "").strip():
                out[canonical] = out.pop(alt)
                break
    return out


def split_unknown_arguments(name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """(the arguments the built-in tool's schema knows, the names of the rest).

    Unknown names (e.g. `branch` on open_coding_session) would be silently ignored by
    the tool; they're dropped from the call and reported back, so the model learns.
    """
    schema = _SCHEMA_BY_NAME.get(name)
    if schema is None or schema.get("additionalProperties"):
        return args, []
    known = set((schema.get("properties") or {}).keys())
    unknown = sorted(k for k in args if k not in known)
    if not unknown:
        return args, []
    return {k: v for k, v in args.items() if k in known}, unknown


def check_arguments(name: str, args: dict[str, Any]) -> str | None:
    """Why a built-in tool call can't run as given (missing required values), or None.

    Checked before a call becomes an approval card, so the model hears about it in the
    same turn and can retry, instead of the user approving a call that then fails.
    """
    schema = _SCHEMA_BY_NAME.get(name)
    if not schema:
        return None  # MCP tools validate themselves
    missing = [
        key for key in schema.get("required") or []
        if args.get(key) is None or (isinstance(args.get(key), str) and not args[key].strip())
    ]
    if not missing:
        return None
    props = schema.get("properties") or {}
    wanted = "; ".join(
        f"`{k}`: {str((props.get(k) or {}).get('description') or '').strip()[:120]}" for k in missing
    )
    given = ", ".join(sorted(args)) or "nothing"
    return (
        f"{name} needs {', '.join(f'`{k}`' for k in missing)} (got: {given}). {wanted} "
        "Call it again with every required argument filled in."
    )


def describe_ignored_arguments(name: str, ignored: list[str]) -> str:
    known = sorted(((_SCHEMA_BY_NAME.get(name) or {}).get("properties") or {}).keys())
    return (
        f"{name} has no {', '.join(f'`{k}`' for k in ignored)} argument, so "
        f"{'it was' if len(ignored) == 1 else 'they were'} left out of the call. "
        f"Its arguments are: {', '.join(known) or 'none'}. If that value mattered, say how "
        "you'll handle it another way (e.g. put it in the task text)."
    )


def describe_action(name: str, args: dict[str, Any]) -> str:
    """Produce a concise, human-readable 1-line summary for a pending action card."""
    if name == "open_coding_session":
        proj = str(args.get("project") or "project")
        tgt = f" on {args['target']}" if args.get("target") else ""
        task = str(args.get("title") or args.get("task") or "")[:90]
        return f"Open coding session in {proj}{tgt}: {task}".strip(": ")
    if name == "send_to_coding_session":
        proj = str(args.get("project") or args.get("session_id") or "latest session")
        prompt = str(args.get("prompt") or "")[:90]
        return f"Steer coding session ({proj}): {prompt}".strip(": ")
    if name == "answer_coding_question":
        target = str(args.get("session_id") or args.get("project") or "latest session")
        if args.get("reject"):
            return f"Dismiss the coding agent's question ({target})"
        picked = "; ".join(str(a) for a in (args.get("answers") or []))[:90]
        return f"Answer coding agent ({target}): {picked}".strip(": ")
    if name == "create_mission":
        proj = str(args.get("project") or "project")
        tasks = args.get("tasks") or []
        goal = str(args.get("title") or args.get("goal") or "")[:80]
        return f"Launch {len(tasks)}-task mission in {proj}: {goal}".strip(": ")
    if name == "update_mission":
        mid = str(args.get("mission_id") or "mission")
        return f"Update mission {mid}"
    if name == "review_mission_task":
        verdict = str(args.get("verdict") or "review")
        return f"{verdict.capitalize()} mission task {args.get('role') or ''}".strip()
    if name == "run_worktree_checks":
        return f"Run tests and lint in worktree ({args.get('session_id') or args.get('project') or 'latest'})"
    if name in ("abort_coding_session", "abort_mission"):
        target = str(args.get("mission_id") or args.get("session_id") or args.get("project") or "active")
        return f"Abort {name.replace('abort_', '').replace('_', ' ')} ({target})"
    if name in ("merge_coding_worktree", "merge_mission"):
        target = str(args.get("mission_id") or args.get("session_id") or "worktree")
        return f"Merge worktree/mission ({target})"
    if name == "cleanup_coding_worktree":
        return f"Clean up worktree ({args.get('session_id') or 'latest'})"
    if name == "upsert_todo":
        return f"Save TODO: {str(args.get('title') or args.get('todo_id') or '')[:80]}".strip(": ")
    if name == "delete_todo":
        return f"Delete TODO: {str(args.get('title') or args.get('todo_id') or '')[:80]}".strip(": ")
    if name == "upsert_calendar_event":
        when = f" ({args['start_time']})" if args.get("start_time") else ""
        return f"Save calendar event: {str(args.get('title') or args.get('event_id') or '')[:70]}{when}"
    if name == "delete_calendar_event":
        return f"Delete calendar event: {str(args.get('title') or args.get('event_id') or '')[:80]}"
    if name == "generate_image":
        return f"Generate image: {str(args.get('prompt') or '')[:90]}"
    if name == "generate_video":
        return f"Generate video: {str(args.get('prompt') or '')[:90]}"
    if name == "load_model":
        return f"Load model {args.get('model_id') or ''}".strip()
    if name == "unload_model":
        return f"Unload model {args.get('model_id') or 'all'}".strip()
    if name == "delete_memory":
        return f"Delete memory {args.get('memory_id') or ''}".strip()
    return f"Run tool {name}"


class ToolRuntime:
    def __init__(
        self,
        config: ServerConfig,
        db: JarvisDB,
        opencode: OpenCodeClient,
        telemetry: TelemetryCollector,
        on_session_dispatched: Callable[..., Any] | None = None,
        publish: Callable[[str, dict[str, Any]], None] | None = None,
        media: MediaManager | None = None,
        missions: MissionManager | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.opencode = opencode
        self.telemetry = telemetry
        self.on_session_dispatched = on_session_dispatched
        self.publish = publish
        self.media = media
        self.missions = missions
        self._mcpo_map: dict[str, McpoEndpoint] = {}
        self._mcpo_cache_schemas: list[dict[str, Any]] = []
        self._mcpo_cache_until: float = 0.0

    # Backwards-compatible helpers used by tests
    _extract_request_schema = staticmethod(extract_request_schema)

    def _resolve_coding_session(
        self,
        args: dict[str, Any],
        *,
        thread_id: str | None = None,
    ) -> tuple[str, str | None, dict[str, Any] | None]:
        return coding.resolve_coding_session(self.db, args, thread_id=thread_id)

    def _tool_read_project_file(self, args: dict[str, Any]) -> dict[str, Any]:
        return project.read_project_file(self.db, self.opencode, args)

    async def discover_mcpo_tools(self, *, force: bool = False) -> list[dict[str, Any]]:
        """Discover live OpenAPI tool endpoints exposed by mcpo (:8002).

        Cached for 60s and sorted deterministically so llama-server's KV prefix
        cache stays hot across turns instead of re-prefilling tool schemas.
        """
        now = time.monotonic()
        if not force and now < self._mcpo_cache_until:
            return list(self._mcpo_cache_schemas)

        schemas, new_map = await mcpo.discover_mcpo(self.config.mcpo_url)
        self._mcpo_map = new_map
        self._mcpo_cache_schemas = schemas
        self._mcpo_cache_until = now + (60.0 if schemas else 15.0)
        return list(schemas)

    async def all_tool_schemas(
        self,
        *,
        include_mcpo: bool = True,
        read_only_only: bool = False,
    ) -> list[dict[str, Any]]:
        tools = list(BUILTIN_SCHEMAS)
        if include_mcpo:
            tools.extend(await self.discover_mcpo_tools())
        if read_only_only:
            tools = [
                s for s in tools
                if is_read_only_tool(str((s.get("function") or {}).get("name") or ""))
            ]
        return tools

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute a tool call and return JSON-serializable result (+ optional _ui_event)."""
        arguments, _ignored = split_unknown_arguments(name, normalize_arguments(name, arguments))
        problem = check_arguments(name, arguments)
        if problem:
            return {"ok": False, "error": problem}
        try:
            if name == "open_coding_session":
                _, reg_models = self.telemetry.load_registry_models()
                snap = await asyncio.to_thread(self.telemetry.snapshot, include_services=False)
                online_peers = {
                    str(p.get("id") or "").upper(): bool(p.get("up"))
                    for p in (snap.get("peers") or [])
                    if p.get("id")
                }
                avoid_local = is_dual_card_loaded(snap.get("loaded_models") or [], reg_models)
                return await coding.open_coding_session(
                    self.db,
                    self.opencode,
                    arguments,
                    thread_id=thread_id,
                    on_dispatched=self.on_session_dispatched,
                    registry_models=reg_models,
                    avoid_local_gpu=avoid_local,
                    online_peers=online_peers,
                )
            if name == "list_coding_sessions":
                return await coding.list_coding_sessions(self.db, self.opencode)
            if name == "inspect_coding_session":
                return await coding.inspect_coding_session(
                    self.db, self.opencode, arguments, thread_id=thread_id,
                )
            if name == "send_to_coding_session":
                _, reg_models = self.telemetry.load_registry_models()
                return await coding.send_to_coding_session(
                    self.db,
                    self.opencode,
                    arguments,
                    thread_id=thread_id,
                    on_dispatched=self.on_session_dispatched,
                    registry_models=reg_models,
                )
            if name == "abort_coding_session":
                return await coding.abort_coding_session(
                    self.db, self.opencode, arguments, thread_id=thread_id,
                )
            if name == "respond_coding_permission":
                return await coding.respond_coding_permission(
                    self.db, self.opencode, arguments, thread_id=thread_id,
                )
            if name == "answer_coding_question":
                return await coding.answer_coding_question(
                    self.db, self.opencode, arguments, thread_id=thread_id,
                )
            if name == "run_worktree_checks":
                return await asyncio.to_thread(
                    coding.run_worktree_checks, self.db, arguments, thread_id=thread_id,
                )
            if name == "inspect_worktree_diff":
                return await asyncio.to_thread(
                    coding.inspect_worktree_diff, self.db, arguments, thread_id=thread_id,
                )
            if name == "merge_coding_worktree":
                return await asyncio.to_thread(
                    coding.merge_coding_worktree,
                    self.db,
                    arguments,
                    thread_id=thread_id,
                    allow_supervised=False,
                )
            if name == "cleanup_coding_worktree":
                return await asyncio.to_thread(
                    coding.cleanup_coding_worktree, self.db, arguments, thread_id=thread_id,
                )
            if name == "create_mission":
                if not self.missions:
                    return {"error": "Mission manager is not initialized"}
                return await self.missions.create_mission(
                    project=str(arguments.get("project", "")),
                    goal=str(arguments.get("goal", "")),
                    tasks=list(arguments.get("tasks") or []),
                    title=arguments.get("title"),
                    mode=arguments.get("mode"),
                    initial_note=arguments.get("initial_note"),
                    thread_id=thread_id,
                )
            if name == "get_mission_status":
                if not self.missions:
                    return {"error": "Mission manager is not initialized"}
                return await asyncio.to_thread(
                    self.missions.get_mission_status, arguments.get("mission_id"),
                )
            if name == "review_mission_task":
                if not self.missions:
                    return {"error": "Mission manager is not initialized"}
                return await self.missions.review_task(
                    str(arguments["mission_id"]),
                    str(arguments["role"]),
                    str(arguments.get("verdict") or ""),
                    str(arguments.get("feedback") or ""),
                )
            if name == "update_mission":
                if not self.missions:
                    return {"error": "Mission manager is not initialized"}
                return await self.missions.update_mission(
                    str(arguments["mission_id"]),
                    add_tasks=arguments.get("add_tasks"),
                    steer_task=arguments.get("steer_task"),
                    retry_task=arguments.get("retry_task"),
                    post_note=arguments.get("post_note"),
                    status=arguments.get("status"),
                    summary=arguments.get("summary"),
                )
            if name == "merge_mission":
                if not self.missions:
                    return {"error": "Mission manager is not initialized"}
                return await asyncio.to_thread(
                    self.missions.merge_mission,
                    str(arguments["mission_id"]),
                    commit_uncommitted=bool(arguments.get("commit_uncommitted", True)),
                    cleanup=bool(arguments.get("cleanup", True)),
                    allow_supervised=False,
                )
            if name == "abort_mission":
                if not self.missions:
                    return {"error": "Mission manager is not initialized"}
                return await self.missions.abort_mission(str(arguments["mission_id"]))
            if name == "list_projects":
                settings = self.db.get_settings()
                return {
                    "projects_root": settings["projects_root"],
                    "projects": self.opencode.list_projects(str(settings["projects_root"])),
                }
            if name == "list_project_files":
                return await asyncio.to_thread(
                    project.list_project_files, self.db, self.opencode, arguments,
                )
            if name == "search_project_code":
                return await asyncio.to_thread(
                    project.search_project_code, self.db, self.opencode, arguments,
                )
            if name == "read_project_file":
                return await asyncio.to_thread(project.read_project_file, self.db, self.opencode, arguments)
            if name == "inspect_project_git":
                return await asyncio.to_thread(project.inspect_project_git, self.db, self.opencode, arguments)
            if name == "web_search":
                return await web.web_search(self.config.searxng_url, arguments)
            if name == "get_weather":
                return await web.get_weather(self.db, arguments)
            if name == "fetch_webpage":
                return await web.fetch_webpage(arguments)
            if name == "list_calendar_events":
                return planner.list_calendar_events(self.db, arguments)
            if name == "upsert_calendar_event":
                return planner.upsert_calendar_event(self.db, arguments, publish=self.publish)
            if name == "delete_calendar_event":
                return planner.delete_calendar_event(self.db, arguments, publish=self.publish)
            if name == "list_todos":
                return planner.list_todos(self.db, arguments)
            if name == "upsert_todo":
                return planner.upsert_todo(self.db, arguments, publish=self.publish)
            if name == "delete_todo":
                return planner.delete_todo(self.db, arguments, publish=self.publish)
            if name == "generate_image":
                if not self.media:
                    return {"error": "Media manager is not initialized"}
                return await media_tools.generate_image(self.media, arguments, thread_id=thread_id)
            if name == "generate_video":
                if not self.media:
                    return {"error": "Media manager is not initialized"}
                return await media_tools.generate_video(self.media, arguments, thread_id=thread_id)
            if name == "check_media_job":
                if not self.media:
                    return {"error": "Media manager is not initialized"}
                return media_tools.check_media_job(self.media, arguments)
            if name == "list_media_jobs":
                if not self.media:
                    return {"error": "Media manager is not initialized"}
                return media_tools.list_media_jobs(self.media, arguments)
            if name == "get_system_status":
                return await asyncio.to_thread(self._tool_system_status, thread_id)
            if name == "get_diagnostics":
                return await asyncio.to_thread(self._tool_diagnostics, arguments)
            if name == "list_missions":
                return self._tool_list_missions(arguments)
            if name == "load_model":
                return await self._tool_load_model(arguments)
            if name == "unload_model":
                return await self._tool_unload_model(arguments)
            if name == "propose_plan":
                return self._tool_propose_plan(arguments, thread_id=thread_id)
            if name == "list_memories":
                items = self.db.list_memories(
                    category=arguments.get("category"),
                    project=arguments.get("project"),
                    query=arguments.get("query"),
                )
                return {"ok": True, "count": len(items), "memories": items}
            if name == "save_memory":
                saved = self.db.upsert_memory(
                    content=str(arguments.get("content", "")),
                    category=str(arguments.get("category") or "general"),
                    key=str(arguments.get("key") or ""),
                    project=str(arguments.get("project") or ""),
                    source="jarvis",
                )
                if self.publish:
                    self.publish("memories_updated", {"action": "saved", "memory": saved})
                return {"ok": True, "memory": saved}
            if name == "delete_memory":
                mid = str(arguments.get("memory_id") or "").strip()
                if not mid:
                    raise ValueError("memory_id is required")
                deleted = self.db.delete_memory(mid)
                if not deleted:
                    return {"ok": False, "error": f"Memory '{mid}' not found"}
                if self.publish:
                    self.publish("memories_updated", {"action": "deleted", "id": mid})
                return {"ok": True, "deleted": mid}
            if name in self._mcpo_map:
                return await mcpo.execute_mcpo(self.config.mcpo_url, self._mcpo_map[name], arguments)
            return {"error": f"Unknown tool: {name}"}
        except (
            OpenCodeError,
            WorktreeError,
            MissionError,
            httpx.HTTPError,
            ValueError,
            KeyError,
            TypeError,
            OSError,
        ) as exc:
            return {"error": str(exc)}
        except Exception as exc:
            logger.exception("Unexpected error executing tool '%s'", name)
            return {"error": f"Internal tool error ({type(exc).__name__}): {exc}"}

    def _tool_system_status(self, thread_id: str | None) -> dict[str, Any]:
        """Live telemetry plus who J.A.R.V.I.S. is running as and which coding targets are usable."""
        snap = self.telemetry.snapshot(include_services=True)
        _, models = self.telemetry.load_registry_models()
        settings = self.db.get_settings()
        by_id = {str(m["id"]): m for m in models}

        thread = self.db.get_thread(thread_id) if thread_id else None
        my_model = str((thread or {}).get("model_id") or settings.get("default_model") or "")
        my_meta = by_id.get(my_model) or {}
        my_device = str(my_meta.get("device") or "")
        loaded = set(snap.get("loaded_models") or [])
        snap["jarvis"] = {
            "model_id": my_model,
            "device": my_device,
            "uses": "both local GPUs" if my_device == "ALL" else my_device or "unknown",
            "loaded": my_model in loaded,
        }

        card_models = {str(g.get("id")): g.get("model_id") for g in snap.get("gpus") or []}
        peers = {str(p.get("id") or "").upper(): p for p in snap.get("peers") or []}
        targets: list[dict[str, Any]] = []
        for target, model_id in effective_target_models(settings, models).items():
            if target in peers:
                reachable = bool(peers[target].get("up"))
                occupied = list(peers[target].get("loaded_models") or [])
            else:
                reachable = bool(snap.get("swap_up"))
                cards = list(card_models) if target == "ALL" else [target]
                occupied = sorted({str(card_models[c]) for c in cards if card_models.get(c)})
            targets.append({
                "target": target,
                "coding_model": model_id,
                "reachable": reachable,
                "loaded_models": occupied,
            })
        snap["coding_targets"] = targets
        return snap

    def _tool_list_missions(self, args: dict[str, Any]) -> dict[str, Any]:
        status = str(args.get("status") or "").strip() or None
        try:
            limit = max(1, min(30, int(args.get("limit") or 10)))
        except (TypeError, ValueError):
            limit = 10
        missions = []
        for m in self.db.list_missions(status=status, limit=limit):
            tasks = m.get("tasks") or []
            missions.append({
                "mission_id": m["id"],
                "title": m.get("title"),
                "project": m.get("project"),
                "status": m.get("status"),
                "tasks_done": sum(1 for t in tasks if t.get("status") == "done"),
                "tasks_total": len(tasks),
                "updated_at": m.get("updated_at"),
                # The user cleared it from the chat; it is otherwise unchanged and can be merged.
                "hidden": bool(m.get("hidden_at")),
            })
        return {"ok": True, "count": len(missions), "missions": missions}

    def _tool_diagnostics(self, args: dict[str, Any]) -> dict[str, Any]:
        from types import SimpleNamespace

        from lai import diag, paths, registry
        from lai.host import Host
        from lai.proxy import Proxy

        since = str(args.get("since") or "2h")
        since_s = diag.parse_since(since)
        reg = registry.load(paths.registry_file())
        diag_app = SimpleNamespace(
            registry=reg,
            host=Host(paths.gen_dir() / "llama-env.sh"),
            proxy=Proxy(self.config.swap_base_url),
            gen_dir=paths.gen_dir(),
        )
        bundle = diag.collect_bundle(
            diag_app,
            since_s=since_s,
            limit=50,
            target=str(args.get("target") or "") or None,
            failures_only=bool(args.get("failures_only")),
        )
        return {
            "generated_at": bundle["generated_at"],
            "hints": bundle["hints"],
            "memory_mib": bundle["memory_mib"],
            "registry": bundle["registry"],
            "markdown": diag.format_markdown(bundle),
        }

    async def _tool_load_model(self, args: dict[str, Any]) -> dict[str, Any]:
        model_id = str(args["model_id"])
        proxy = Proxy(self.config.swap_base_url)
        resp = await asyncio.to_thread(
            proxy.chat, model_id, [{"role": "user", "content": "hi"}], max_tokens=1, timeout=600,
        )
        if not resp.ok:
            return {"error": f"Failed to load {model_id}: HTTP {resp.status} {resp.text[:200]}"}
        return {"ok": True, "loaded": model_id}

    async def _tool_unload_model(self, args: dict[str, Any]) -> dict[str, Any]:
        model_id = args.get("model_id")
        _, reg_models = self.telemetry.load_registry_models()
        proxy_url, proxy_mid = resolve_unload_target(self.config.swap_base_url, reg_models, model_id)
        proxy = Proxy(proxy_url)
        resp = await asyncio.to_thread(proxy.unload, proxy_mid)
        if resp.status not in (200, 204):
            return {"error": f"Unload failed: HTTP {resp.status} {resp.text[:200]}"}
        return {"ok": True, "unloaded": model_id or "all"}

    def _tool_propose_plan(
        self,
        args: dict[str, Any],
        *,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        title = str(args.get("title") or "Proposed Plan").strip()
        goal = str(args.get("goal") or "").strip()
        project_name = str(args.get("project") or "").strip()
        steps = [str(s).strip() for s in (args.get("steps") or []) if str(s).strip()]
        questions = [str(q).strip() for q in (args.get("questions") or []) if str(q).strip()]
        rec = args.get("recommended_action")
        action_record: dict[str, Any] | None = None
        if isinstance(rec, dict) and rec.get("tool"):
            rec_tool = str(rec["tool"]).strip()
            rec_args = rec.get("arguments") if isinstance(rec.get("arguments"), dict) else {}
            if rec_tool and rec_tool != "propose_plan":
                action_record = self.db.create_pending_action(
                    thread_id=thread_id,
                    tool_name=rec_tool,
                    arguments=rec_args,
                    summary=describe_action(rec_tool, rec_args),
                )
                if self.publish:
                    self.publish("action_proposed", {"action": action_record})
        out: dict[str, Any] = {
            "ok": True,
            "status": "plan_proposed",
            "title": title,
            "goal": goal,
            "project": project_name or None,
            "steps": steps,
            "questions": questions,
        }
        if action_record:
            out["action_id"] = action_record["id"]
            out["recommended_tool"] = action_record["tool_name"]
            out["recommended_summary"] = action_record["summary"]
            out["awaiting_confirmation"] = True
            out["_ui_event"] = {"type": "action_proposed", "action": action_record}
        return out
