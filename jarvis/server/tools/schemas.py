"""Built-in OpenAI-format tool schemas exposed to J.A.R.V.I.S."""

from __future__ import annotations

from typing import Any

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
            "name": "web_search",
            "description": (
                "Search the web for current information, news, documentation, or facts. "
                "Uses local SearXNG when running and falls back to DuckDuckGo automatically."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "max_results": {
                        "type": "integer",
                        "description": "Number of results to return (default 5, max 10).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Fetch live current weather and multi-day forecast (high/low, rain chance, wind) "
                "for a city or region via Open-Meteo. Uses configured default_location if omitted."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": (
                            "City, state/country (e.g. 'Austin, TX' or 'London'). "
                            "Optional if default_location is set."
                        ),
                    },
                    "days": {
                        "type": "integer",
                        "description": "Forecast days including today (default 3, max 7).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_webpage",
            "description": "Fetch a public http(s) webpage and return its clean readable text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full http:// or https:// URL."},
                },
                "required": ["url"],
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
