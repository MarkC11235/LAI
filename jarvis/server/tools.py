"""JARVIS agent tool runtime: OpenCode orchestration + LAI system control + dynamic mcpo bridge."""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from jarvis.server.config import ServerConfig
from jarvis.server.db import JarvisDB
from jarvis.server.opencode import OpenCodeClient, OpenCodeError
from jarvis.server.telemetry import TelemetryCollector
from lai import paths
from lai.proxy import Proxy

_SAFE_TOOL_RE = re.compile(r"[^a-zA-Z0-9_-]+")


@dataclass
class McpoEndpoint:
    tool_name: str
    server_name: str
    path: str
    method: str
    description: str
    parameters: dict[str, Any]


BUILTIN_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "open_coding_session",
            "description": (
                "Open a new OpenCode coding session for a project directory and dispatch an initial task. "
                "Automatically starts OpenCode if down and defaults to the configured SYCL1 coding model "
                "so JARVIS on SYCL0 stays resident concurrently."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "project": {
                        "type": "string",
                        "description": "Project folder name under projects_root (e.g. 'LAI') or full path.",
                    },
                    "task": {
                        "type": "string",
                        "description": "Clear engineering task prompt for the OpenCode coding agent.",
                    },
                    "model": {
                        "type": "string",
                        "description": (
                            "Optional LAI model routing key (defaults to settings.default_coding_model)."
                        ),
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional short human-readable title for the session.",
                    },
                },
                "required": ["project", "task"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_coding_sessions",
            "description": "List active and recent OpenCode coding sessions with their current status.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_coding_session",
            "description": (
                "Inspect an OpenCode coding session: status, latest messages/tool calls, file diffs, "
                "and any pending permission requests awaiting approval."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "The OpenCode session ID."},
                },
                "required": ["session_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_to_coding_session",
            "description": "Send a follow-up instruction or message to an existing OpenCode coding session.",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "prompt": {"type": "string"},
                    "model": {"type": "string", "description": "Optional LAI model routing key override."},
                },
                "required": ["session_id", "prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "abort_coding_session",
            "description": "Immediately abort/stop a running OpenCode coding session.",
            "parameters": {
                "type": "object",
                "properties": {"session_id": {"type": "string"}},
                "required": ["session_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "respond_coding_permission",
            "description": (
                "Approve ('once' or 'always') or reject ('reject') a pending OpenCode permission prompt."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "permission_id": {"type": "string"},
                    "decision": {"type": "string", "enum": ["once", "always", "reject"]},
                },
                "required": ["session_id", "permission_id", "decision"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_projects",
            "description": "List available project directories inside the configured projects_root folder.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_status",
            "description": (
                "Read live dual Intel Arc B70 GPU telemetry, loaded models, host RAM/CPU, and LAI services."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_model",
            "description": "Pre-load a model by routing key into llama-swap.",
            "parameters": {
                "type": "object",
                "properties": {"model_id": {"type": "string"}},
                "required": ["model_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "unload_model",
            "description": "Unload a specific model (or all models if omitted) to free GPU VRAM.",
            "parameters": {
                "type": "object",
                "properties": {"model_id": {"type": "string"}},
            },
        },
    },
]


class ToolRuntime:
    def __init__(
        self,
        config: ServerConfig,
        db: JarvisDB,
        opencode: OpenCodeClient,
        telemetry: TelemetryCollector,
    ) -> None:
        self.config = config
        self.db = db
        self.opencode = opencode
        self.telemetry = telemetry
        self._mcpo_map: dict[str, McpoEndpoint] = {}
        self._mcpo_cache_schemas: list[dict[str, Any]] = []
        self._mcpo_cache_until: float = 0.0

    async def discover_mcpo_tools(self, *, force: bool = False) -> list[dict[str, Any]]:
        """Discover live OpenAPI tool endpoints exposed by mcpo (:8002).

        Cached for 60s and sorted deterministically so llama-server's KV prefix
        cache stays hot across turns instead of re-prefilling tool schemas.
        """
        now = time.monotonic()
        if not force and now < self._mcpo_cache_until:
            return list(self._mcpo_cache_schemas)

        server_names: list[str] = []
        if paths.MCPO_CONFIG.exists():
            try:
                cfg = json.loads(paths.MCPO_CONFIG.read_text())
                server_names = sorted((cfg.get("mcpServers") or {}).keys())
            except (OSError, json.JSONDecodeError):
                pass
        if not server_names:
            server_names = ["ldr", "playwright", "searxng"]

        schemas: list[dict[str, Any]] = []
        new_map: dict[str, McpoEndpoint] = {}

        timeout = httpx.Timeout(2.0, connect=0.6)
        async with httpx.AsyncClient(base_url=self.config.mcpo_url, timeout=timeout) as client:
            for srv in server_names:
                try:
                    resp = await client.get(f"/{srv}/openapi.json")
                    if resp.status_code != 200:
                        continue
                    spec = resp.json()
                except (httpx.HTTPError, ValueError):
                    continue

                components = spec.get("components", {}).get("schemas", {})
                for route_path, methods in sorted((spec.get("paths") or {}).items()):
                    if not isinstance(methods, dict):
                        continue
                    for method, op in sorted(methods.items()):
                        if method.lower() != "post" or not isinstance(op, dict):
                            continue
                        raw_name = op.get("operationId") or route_path.strip("/")
                        clean_name = _SAFE_TOOL_RE.sub("_", f"{srv}__{raw_name}").strip("_")[:60]
                        params = self._extract_request_schema(op, components)
                        raw_desc = op.get("summary") or op.get("description") or f"MCP tool {srv}{route_path}"
                        desc = str(raw_desc)[:400]
                        endpoint = McpoEndpoint(
                            tool_name=clean_name,
                            server_name=srv,
                            path=f"/{srv}{route_path}",
                            method="POST",
                            description=desc,
                            parameters=params,
                        )
                        new_map[clean_name] = endpoint
                        schemas.append({
                            "type": "function",
                            "function": {
                                "name": clean_name,
                                "description": f"[{srv}] {desc}",
                                "parameters": params,
                            },
                        })

        schemas.sort(key=lambda s: s["function"]["name"])
        self._mcpo_map = new_map
        self._mcpo_cache_schemas = schemas
        self._mcpo_cache_until = now + (60.0 if schemas else 15.0)
        return list(schemas)

    @staticmethod
    def _extract_request_schema(op: dict[str, Any], components: dict[str, Any]) -> dict[str, Any]:
        body = op.get("requestBody") or {}
        content = (body.get("content") or {}).get("application/json") or {}
        schema = content.get("schema") or {"type": "object", "properties": {}}
        if "$ref" in schema:
            ref_name = str(schema["$ref"]).split("/")[-1]
            schema = components.get(ref_name) or {"type": "object", "properties": {}}
        if schema.get("type") != "object":
            return {"type": "object", "properties": {}}
        return {
            "type": "object",
            "properties": schema.get("properties") or {},
            "required": schema.get("required") or [],
        }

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
        """Execute a tool call and return JSON-serializable result (+ optional ui_event)."""
        try:
            if name == "open_coding_session":
                return await self._tool_open_coding_session(arguments, thread_id=thread_id)
            if name == "list_coding_sessions":
                return await self._tool_list_coding_sessions()
            if name == "inspect_coding_session":
                return await self._tool_inspect_coding_session(arguments)
            if name == "send_to_coding_session":
                return await self._tool_send_to_coding_session(arguments)
            if name == "abort_coding_session":
                return await self._tool_abort_coding_session(arguments)
            if name == "respond_coding_permission":
                return await self._tool_respond_coding_permission(arguments)
            if name == "list_projects":
                settings = self.db.get_settings()
                return {
                    "projects_root": settings["projects_root"],
                    "projects": self.opencode.list_projects(str(settings["projects_root"])),
                }
            if name == "get_system_status":
                return await asyncio.to_thread(self.telemetry.snapshot, include_services=True)
            if name == "load_model":
                return await self._tool_load_model(arguments)
            if name == "unload_model":
                return await self._tool_unload_model(arguments)
            if name in self._mcpo_map:
                return await self._execute_mcpo(self._mcpo_map[name], arguments)
            return {"error": f"Unknown tool: {name}"}
        except (OpenCodeError, httpx.HTTPError, ValueError, OSError) as exc:
            return {"error": str(exc)}

    async def _tool_open_coding_session(
        self,
        args: dict[str, Any],
        *,
        thread_id: str | None,
    ) -> dict[str, Any]:
        settings = self.db.get_settings()
        project_dir = self.opencode.resolve_project_dir(
            str(args.get("project", "")),
            str(settings["projects_root"]),
        )
        task = str(args.get("task", "")).strip()
        if not task:
            raise ValueError("task cannot be empty")
        model_id = str(args.get("model") or settings["default_coding_model"])
        title = str(args.get("title") or task[:64])

        await self.opencode.ensure_running()
        created = await self.opencode.create_session(project_dir, title=title)
        sid = str(created.get("id") or "")
        if not sid:
            raise OpenCodeError("OpenCode returned a session without an id")

        await self.opencode.send_prompt(sid, task, directory=project_dir, model_id=model_id, async_mode=True)
        record = self.db.upsert_coding_session(
            opencode_session_id=sid,
            title=created.get("title") or title,
            project_dir=project_dir,
            model_id=model_id,
            thread_id=thread_id,
        )
        return {
            "ok": True,
            "session_id": sid,
            "title": record["title"],
            "project_dir": project_dir,
            "model_id": model_id,
            "local_url": self.opencode.external_session_url(sid, use_tailscale=False),
            "tailscale_url": self.opencode.external_session_url(sid, use_tailscale=True),
            "_ui_event": {
                "type": "coding_session_opened",
                "session": record,
                "auto_open": bool(settings.get("auto_open_coding_tab", True)),
            },
        }

    async def _tool_list_coding_sessions(self) -> dict[str, Any]:
        tracked = self.db.list_coding_sessions()
        live_up = await self.opencode.healthy()
        if not live_up:
            return {"opencode_up": False, "tracked_sessions": tracked, "live_sessions": []}
        statuses = await self.opencode.get_statuses()
        live = await self.opencode.list_sessions()
        permissions = await self.opencode.list_permissions()
        return {
            "opencode_up": True,
            "tracked_sessions": tracked,
            "live_sessions": live[:25],
            "statuses": statuses,
            "pending_permissions": permissions,
        }

    async def _tool_inspect_coding_session(self, args: dict[str, Any]) -> dict[str, Any]:
        sid = str(args["session_id"])
        tracked = self.db.get_coding_session(sid)
        directory = tracked["project_dir"] if tracked else None
        await self.opencode.ensure_running()
        detail = await self.opencode.get_session_detail(sid, directory=directory)
        # Compact message summaries for LLM context efficiency
        compact_msgs = []
        for msg in detail["messages"][-8:]:
            info = msg.get("info") or {}
            parts = msg.get("parts") or []
            text_bits = [p.get("text", "") for p in parts if p.get("type") == "text" and p.get("text")]
            tool_bits = [
                {"tool": p.get("tool"), "state": (p.get("state") or {}).get("status")}
                for p in parts
                if p.get("type") == "tool"
            ]
            compact_msgs.append({
                "role": info.get("role"),
                "text": "\n".join(text_bits)[:1200],
                "tools": tool_bits[:10],
            })
        return {
            "session_id": sid,
            "title": (detail["session"] or {}).get("title"),
            "project_dir": directory,
            "status": detail["status"],
            "pending_permissions": detail["permissions"],
            "changed_files": [d.get("file") or d.get("path") for d in detail["diffs"]][:25],
            "recent_messages": compact_msgs,
        }

    async def _tool_send_to_coding_session(self, args: dict[str, Any]) -> dict[str, Any]:
        sid = str(args["session_id"])
        prompt = str(args["prompt"]).strip()
        tracked = self.db.get_coding_session(sid)
        directory = tracked["project_dir"] if tracked else None
        model_id = args.get("model") or (tracked["model_id"] if tracked else None)
        await self.opencode.ensure_running()
        res = await self.opencode.send_prompt(
            sid, prompt, directory=directory, model_id=model_id, async_mode=True,
        )
        return {"ok": True, "session_id": sid, "response": res}

    async def _tool_abort_coding_session(self, args: dict[str, Any]) -> dict[str, Any]:
        sid = str(args["session_id"])
        tracked = self.db.get_coding_session(sid)
        directory = tracked["project_dir"] if tracked else None
        await self.opencode.ensure_running()
        return await self.opencode.abort_session(sid, directory=directory)

    async def _tool_respond_coding_permission(self, args: dict[str, Any]) -> dict[str, Any]:
        sid = str(args["session_id"])
        pid = str(args["permission_id"])
        decision = str(args["decision"])
        tracked = self.db.get_coding_session(sid)
        directory = tracked["project_dir"] if tracked else None
        await self.opencode.ensure_running()
        return await self.opencode.reply_permission(sid, pid, decision, directory=directory)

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
        proxy = Proxy(self.config.swap_base_url)
        resp = await asyncio.to_thread(proxy.unload, model_id)
        if resp.status not in (200, 204):
            return {"error": f"Unload failed: HTTP {resp.status} {resp.text[:200]}"}
        return {"ok": True, "unloaded": model_id or "all"}

    async def _execute_mcpo(self, endpoint: McpoEndpoint, arguments: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(base_url=self.config.mcpo_url, timeout=180.0) as client:
            resp = await client.post(endpoint.path, json=arguments)
            resp.raise_for_status()
            try:
                data = resp.json()
            except ValueError:
                data = resp.text
            # Cap oversized payloads so we don't blow model context
            text = json.dumps(data) if not isinstance(data, str) else data
            if len(text) > 12000:
                return {"result": text[:12000] + "\n...[truncated]"}
            return {"result": data}
