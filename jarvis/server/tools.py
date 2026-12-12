"""JARVIS agent tool runtime: OpenCode orchestration + LAI system control + dynamic mcpo bridge."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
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
                "Inspect an OpenCode coding session: live status, latest replies, tool commands & outputs, "
                "file diffs (+add/-del), and pending permission prompts. If session_id is omitted, "
                "inspects the most recent session for this chat or matching project."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "Optional OpenCode session ID. Omit for the latest active session.",
                    },
                    "project": {
                        "type": "string",
                        "description": "Optional project folder name (e.g. 'LAI') for its latest session.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_to_coding_session",
            "description": (
                "Send a follow-up instruction or message to an existing OpenCode coding session. "
                "If session_id is omitted, targets the latest session for this chat or project."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "Optional OpenCode session ID."},
                    "project": {
                        "type": "string",
                        "description": "Optional project name if session_id is omitted.",
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Follow-up instruction preserving user specifics.",
                    },
                    "model": {"type": "string", "description": "Optional LAI model routing key override."},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "abort_coding_session",
            "description": "Abort/stop a running OpenCode coding session (defaults to latest active).",
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "project": {"type": "string"},
                },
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
                "required": ["permission_id", "decision"],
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
            "name": "read_project_file",
            "description": (
                "Read a file inside a project directory (read-only) to answer follow-up questions about "
                "code, architecture, or recent edits without launching a coding agent."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "project": {
                        "type": "string",
                        "description": "Project folder name under projects_root (e.g. 'LAI') or full path.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Relative file path inside the project (e.g. 'jarvis/server/app.py').",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "1-based starting line number (default 1).",
                    },
                    "max_lines": {
                        "type": "integer",
                        "description": "Maximum lines to return (default 160, max 300).",
                    },
                },
                "required": ["project", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_project_git",
            "description": (
                "Inspect a project's git status, recent commits, diff stat, and optional file diff "
                "(read-only) to explain what a coding agent changed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "project": {
                        "type": "string",
                        "description": "Project folder name under projects_root (e.g. 'LAI') or full path.",
                    },
                    "diff_file": {
                        "type": "string",
                        "description": "Optional relative file path to inspect its exact unified diff.",
                    },
                },
                "required": ["project"],
            },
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
        on_session_dispatched: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.opencode = opencode
        self.telemetry = telemetry
        self.on_session_dispatched = on_session_dispatched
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
                return await self._tool_inspect_coding_session(arguments, thread_id=thread_id)
            if name == "send_to_coding_session":
                return await self._tool_send_to_coding_session(arguments, thread_id=thread_id)
            if name == "abort_coding_session":
                return await self._tool_abort_coding_session(arguments, thread_id=thread_id)
            if name == "respond_coding_permission":
                return await self._tool_respond_coding_permission(arguments, thread_id=thread_id)
            if name == "list_projects":
                settings = self.db.get_settings()
                return {
                    "projects_root": settings["projects_root"],
                    "projects": self.opencode.list_projects(str(settings["projects_root"])),
                }
            if name == "read_project_file":
                return await asyncio.to_thread(self._tool_read_project_file, arguments)
            if name == "inspect_project_git":
                return await asyncio.to_thread(self._tool_inspect_project_git, arguments)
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
        if self.on_session_dispatched:
            self.on_session_dispatched(
                session_id=sid,
                project_dir=project_dir,
                thread_id=thread_id,
                title=record["title"],
                model_id=model_id,
                baseline_msg_count=0,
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

    def _resolve_coding_session(
        self,
        args: dict[str, Any],
        *,
        thread_id: str | None = None,
    ) -> tuple[str, str | None, dict[str, Any] | None]:
        """Resolve an OpenCode session by explicit ID, project hint, thread, or latest tracked."""
        raw_sid = str(args.get("session_id") or "").strip()
        project_hint = str(args.get("project") or "").strip().lower()
        tracked_list = self.db.list_coding_sessions(limit=50)

        if raw_sid:
            exact = self.db.get_coding_session(raw_sid)
            if exact:
                return raw_sid, exact["project_dir"], exact
            # If the model passed a project name in session_id (e.g. "LAI"), try matching it
            low = raw_sid.lower()
            for rec in tracked_list:
                base = Path(rec["project_dir"]).name.lower()
                if base == low or low in rec["title"].lower():
                    return rec["opencode_session_id"], rec["project_dir"], rec
            # Otherwise assume it's a valid untracked OpenCode session ID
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

    async def _tool_list_coding_sessions(self) -> dict[str, Any]:
        tracked = self.db.list_coding_sessions(limit=30)
        live_up = await self.opencode.healthy()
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
        statuses = await self.opencode.get_all_statuses(dirs)
        live = await self.opencode.list_all_sessions(dirs)
        permissions = await self.opencode.list_all_permissions(dirs)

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
                "updated_at": ((s.get("time") or {}).get("updated") or 0) / 1000.0,
            }

        ordered = sorted(merged.values(), key=lambda x: x.get("updated_at") or 0, reverse=True)[:15]
        return {
            "opencode_up": True,
            "sessions": ordered,
            "pending_permissions": permissions,
        }

    async def _tool_inspect_coding_session(
        self,
        args: dict[str, Any],
        *,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        sid, directory, _tracked = self._resolve_coding_session(args, thread_id=thread_id)
        await self.opencode.ensure_running()
        detail = await self.opencode.get_session_detail(sid, directory=directory)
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
            compact_msgs.append({
                "role": info.get("role"),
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
            "changed_files": changed,
            "recent_messages": compact_msgs,
        }

    async def _tool_send_to_coding_session(
        self,
        args: dict[str, Any],
        *,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        sid, directory, tracked = self._resolve_coding_session(args, thread_id=thread_id)
        prompt = str(args["prompt"]).strip()
        if not prompt:
            raise ValueError("prompt cannot be empty")
        model_id = args.get("model") or (tracked["model_id"] if tracked else None)
        await self.opencode.ensure_running()
        # Capture baseline message count before dispatching so the watcher detects completion accurately
        baseline = 0
        try:
            detail = await self.opencode.get_session_detail(sid, directory=directory)
            baseline = len(detail.get("messages") or [])
        except httpx.HTTPError:
            pass
        res = await self.opencode.send_prompt(
            sid, prompt, directory=directory, model_id=model_id, async_mode=True,
        )
        if self.on_session_dispatched:
            self.on_session_dispatched(
                session_id=sid,
                project_dir=directory or "",
                thread_id=thread_id or (tracked.get("thread_id") if tracked else None),
                title=(tracked.get("title") if tracked else sid),
                model_id=str(model_id or ""),
                baseline_msg_count=baseline,
            )
        return {"ok": True, "session_id": sid, "project_dir": directory, "response": res}

    async def _tool_abort_coding_session(
        self,
        args: dict[str, Any],
        *,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        sid, directory, _tracked = self._resolve_coding_session(args, thread_id=thread_id)
        await self.opencode.ensure_running()
        return await self.opencode.abort_session(sid, directory=directory)

    async def _tool_respond_coding_permission(
        self,
        args: dict[str, Any],
        *,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        sid, directory, _tracked = self._resolve_coding_session(args, thread_id=thread_id)
        pid = str(args["permission_id"])
        decision = str(args["decision"])
        await self.opencode.ensure_running()
        return await self.opencode.reply_permission(sid, pid, decision, directory=directory)

    def _tool_read_project_file(self, args: dict[str, Any]) -> dict[str, Any]:
        settings = self.db.get_settings()
        project_dir = Path(
            self.opencode.resolve_project_dir(
                str(args.get("project", "")),
                str(settings["projects_root"]),
            )
        ).resolve()
        rel = str(args.get("path", "")).strip()
        if not rel:
            raise ValueError("path cannot be empty")
        target = (project_dir / rel).resolve()
        if not target.is_relative_to(project_dir):
            raise ValueError("Refusing to read path outside the project directory.")
        if not target.is_file():
            raise ValueError(f"File not found: {rel}")

        start_line = max(1, int(args.get("start_line") or 1))
        max_lines = max(1, min(int(args.get("max_lines") or 160), 300))
        raw = target.read_text(encoding="utf-8", errors="replace")
        lines = raw.splitlines()
        total = len(lines)
        sliced = lines[start_line - 1 : start_line - 1 + max_lines]
        numbered = "\n".join(f"{start_line + i}: {line}" for i, line in enumerate(sliced))
        if len(numbered) > 10000:
            numbered = numbered[:10000] + "\n...[truncated]"
        return {
            "project": project_dir.name,
            "path": str(target.relative_to(project_dir)),
            "start_line": start_line,
            "end_line": min(total, start_line + len(sliced) - 1),
            "total_lines": total,
            "content": numbered,
        }

    def _tool_inspect_project_git(self, args: dict[str, Any]) -> dict[str, Any]:
        settings = self.db.get_settings()
        project_dir = Path(
            self.opencode.resolve_project_dir(
                str(args.get("project", "")),
                str(settings["projects_root"]),
            )
        ).resolve()

        def _git(*git_args: str) -> str:
            proc = subprocess.run(
                ["git", "-C", str(project_dir), *git_args],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            return proc.stdout.strip() if proc.returncode == 0 else proc.stderr.strip()

        diff_file = str(args.get("diff_file") or "").strip()
        diff_text = ""
        if diff_file:
            target = (project_dir / diff_file).resolve()
            if not target.is_relative_to(project_dir):
                raise ValueError("diff_file must stay inside the project directory.")
            diff_text = _git("diff", "--", str(target.relative_to(project_dir)))[:6000]
        else:
            full_diff = _git("diff")
            suffix = "\n...[truncated; pass diff_file for full diff]" if len(full_diff) > 4000 else ""
            diff_text = full_diff[:4000] + suffix

        return {
            "project": project_dir.name,
            "project_dir": str(project_dir),
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "status": _git("status", "--short") or "(clean working tree)",
            "recent_commits": _git("log", "-n", "5", "--oneline"),
            "diff_stat": _git("diff", "--stat"),
            "diff": diff_text,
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
