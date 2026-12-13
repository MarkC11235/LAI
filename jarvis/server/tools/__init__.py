"""J.A.R.V.I.S. ToolRuntime package: OpenCode, project Q&A, web/weather, hardware, and mcpo."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

import httpx

from jarvis.server.config import ServerConfig
from jarvis.server.db import JarvisDB
from jarvis.server.media import MediaManager
from jarvis.server.missions import MissionError, MissionManager
from jarvis.server.opencode import OpenCodeClient, OpenCodeError
from jarvis.server.telemetry import TelemetryCollector, resolve_unload_target
from jarvis.server.tools import coding, mcpo, planner, project, web
from jarvis.server.tools import media as media_tools
from jarvis.server.tools.mcpo import McpoEndpoint, deref_schema, extract_request_schema
from jarvis.server.tools.schemas import BUILTIN_SCHEMAS
from jarvis.server.tools.web import assert_public_url
from jarvis.server.worktrees import WorktreeError
from lai.proxy import Proxy

__all__ = [
    "BUILTIN_SCHEMAS",
    "McpoEndpoint",
    "ToolRuntime",
    "assert_public_url",
    "deref_schema",
    "extract_request_schema",
]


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

    async def all_tool_schemas(self, *, include_mcpo: bool = True) -> list[dict[str, Any]]:
        tools = list(BUILTIN_SCHEMAS)
        if include_mcpo:
            tools.extend(await self.discover_mcpo_tools())
        return tools

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        """Execute a tool call and return JSON-serializable result (+ optional _ui_event)."""
        try:
            if name == "open_coding_session":
                _, reg_models = self.telemetry.load_registry_models()
                return await coding.open_coding_session(
                    self.db,
                    self.opencode,
                    arguments,
                    thread_id=thread_id,
                    on_dispatched=self.on_session_dispatched,
                    registry_models=reg_models,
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
                return await asyncio.to_thread(self.telemetry.snapshot, include_services=True)
            if name == "load_model":
                return await self._tool_load_model(arguments)
            if name == "unload_model":
                return await self._tool_unload_model(arguments)
            if name in self._mcpo_map:
                return await mcpo.execute_mcpo(self.config.mcpo_url, self._mcpo_map[name], arguments)
            return {"error": f"Unknown tool: {name}"}
        except (OpenCodeError, WorktreeError, MissionError, httpx.HTTPError, ValueError, OSError) as exc:
            return {"error": str(exc)}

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
