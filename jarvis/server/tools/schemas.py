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
                "Automatically starts OpenCode if down. Pass `target` whenever the user specifies a "
                "machine or GPU slot (e.g. 'HP', 'SYCL1', 'SYCL0', 'ALL') so it uses that machine's "
                "assigned coding model concurrently. Otherwise uses settings.default_coding_model."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "project": {
                        "type": "string",
                        "description": (
                            "Project folder name under projects_root (e.g. 'LAI'), "
                            "or an absolute path inside it."
                        ),
                    },
                    "task": {
                        "type": "string",
                        "description": "Clear engineering task prompt for the OpenCode coding agent.",
                    },
                    "target": {
                        "type": "string",
                        "description": (
                            "Optional compute target / machine (e.g. 'HP', 'SYCL1', 'SYCL0', 'ALL'). "
                            "Resolves to the coding model assigned to that machine/slot."
                        ),
                    },
                    "model": {
                        "type": "string",
                        "description": (
                            "Optional explicit LAI model routing key override (e.g. 'hp/qwen35-9b' or "
                            "'qwen4-35b-c1'). Overrides `target` when provided."
                        ),
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional short human-readable title for the session.",
                    },
                    "worktree": {
                        "type": "boolean",
                        "description": (
                            "If true, create an isolated git worktree + branch (jarvis/<slug>) for this "
                            "agent. Always set true when launching multiple concurrent agents on the "
                            "same git repository so they never overwrite each other's files or tests."
                        ),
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
                    "target": {
                        "type": "string",
                        "description": (
                            "Optional compute target / machine (e.g. 'HP', 'SYCL1') to switch the "
                            "follow-up to that machine's assigned model."
                        ),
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
                "Reject a pending OpenCode permission prompt. You cannot approve one: approvals "
                "need the user's own click on Approve in the HUD's coding panel, so when asked to "
                "approve, point the user there."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "permission_id": {"type": "string"},
                    "decision": {"type": "string", "enum": ["reject"]},
                },
                "required": ["permission_id", "decision"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "answer_coding_question",
            "description": (
                "Answer a question a coding agent asked through its question tool (shown as "
                "pending_questions by inspect_coding_session or list_coding_sessions, or in a "
                "'worker asks' alert). The agent is blocked until it is answered: "
                "send_to_coding_session cannot reach it meanwhile. Pick option labels, or give "
                "free text; set reject=true to dismiss the question instead."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "OpenCode session ID."},
                    "project": {
                        "type": "string",
                        "description": "Optional project name if session_id is omitted.",
                    },
                    "question_id": {
                        "type": "string",
                        "description": "Optional; defaults to the session's pending question.",
                    },
                    "answers": {
                        "type": "array",
                        "description": (
                            "One answer per question, in order: an option label, free text, or a "
                            "list of labels for a multiple-choice question."
                        ),
                        "items": {
                            "anyOf": [
                                {"type": "string"},
                                {"type": "array", "items": {"type": "string"}},
                            ],
                        },
                    },
                    "reject": {"type": "boolean", "description": "Dismiss the question instead."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_worktree_checks",
            "description": (
                "Run the project's own tests and lint in a coding session's git worktree (commands "
                "from the worktree_check_commands setting, or detected: test.sh, make test, npm "
                "test, pytest, ruff). Returns each command's exit code and output tail. Runs the "
                "worker's code on the CPU; up to 5 minutes per command."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "OpenCode session ID."},
                    "project": {
                        "type": "string",
                        "description": "Optional project hint if session_id is omitted.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_worktree_diff",
            "description": (
                "Inspect an isolated coding session's git worktree: commits, uncommitted files, "
                "diff stat, preview, and zero-side-effect merge conflict check (git merge-tree)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string", "description": "OpenCode session ID."},
                    "project": {
                        "type": "string",
                        "description": "Optional project hint if session_id is omitted.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "merge_coding_worktree",
            "description": (
                "Merge an isolated coding session's git worktree branch back into the repo's main "
                "working copy. Allowed automatically only when orchestrator_mode is 'autonomous'; "
                "in 'supervised' mode, returns the conflict check and directs the user to click "
                "Merge in the HUD."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "commit_uncommitted": {
                        "type": "boolean",
                        "description": (
                            "Stage and commit uncommitted worktree edits on the agent branch first."
                        ),
                    },
                    "commit_message": {"type": "string"},
                    "cleanup": {
                        "type": "boolean",
                        "description": "Remove the worktree directory and branch after a clean merge.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cleanup_coding_worktree",
            "description": (
                "Remove an isolated coding session's worktree directory (and optionally its branch)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "session_id": {"type": "string"},
                    "delete_branch": {"type": "boolean", "description": "Also delete the jarvis/* branch."},
                    "force": {"type": "boolean", "description": "Force removal even with uncommitted edits."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_mission",
            "description": (
                "Launch a coordinated mini-swarm mission of coding agents across your compute fleet "
                "(SYCL1, VICTUS, HP). Tasks run in isolated git worktrees by default, respect DAG "
                "dependencies (depends_on), enforce 1 active worker per machine, and route by "
                "complexity ('high' -> smartest Tier 1 nodes, 'low' -> helper nodes first)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "project": {
                        "type": "string",
                        "description": "Project folder name under projects_root (e.g. 'LAI').",
                    },
                    "goal": {
                        "type": "string",
                        "description": "Overall engineering goal shared by the mini-swarm.",
                    },
                    "title": {"type": "string", "description": "Optional short title for the mission."},
                    "mode": {
                        "type": "string",
                        "enum": ["supervised", "autonomous"],
                        "description": (
                            "Optional override ('supervised' requires user merge approval; "
                            "'autonomous' permits clean auto-merges). Defaults to settings.orchestrator_mode."
                        ),
                    },
                    "initial_note": {
                        "type": "string",
                        "description": "Optional shared interface/contract note visible to all workers.",
                    },
                    "tasks": {
                        "type": "array",
                        "description": "Subtasks forming a DAG.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "role": {
                                    "type": "string",
                                    "description": "Unique short role slug (e.g. 'backend', 'ui', 'tests').",
                                },
                                "title": {"type": "string"},
                                "prompt": {
                                    "type": "string",
                                    "description": "Clear instructions for this worker.",
                                },
                                "complexity": {
                                    "type": "string",
                                    "enum": ["high", "medium", "low"],
                                    "description": (
                                        "'high' routes to smartest Tier 1 nodes (SYCL1/VICTUS); "
                                        "'low' prefers helper nodes (HP) first."
                                    ),
                                },
                                "target": {
                                    "type": "string",
                                    "description": (
                                        "Optional machine override ('SYCL1', 'VICTUS', 'HP', 'JARVIS', "
                                        "or 'auto'). "
                                        "'JARVIS' lends your own model to one agent; your replies wait "
                                        "behind its requests while it runs. 'auto' uses it only when "
                                        "the user is away and the peers are busy."
                                    ),
                                },
                                "depends_on": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "Optional list of upstream task role slugs to wait for.",
                                },
                                "worktree": {
                                    "type": "boolean",
                                    "description": "Isolate in a git worktree (default true).",
                                },
                            },
                            "required": ["role", "prompt"],
                        },
                    },
                },
                "required": ["project", "goal", "tasks"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_mission_status",
            "description": (
                "Inspect a multi-agent mission's live task states, fleet availability, shared notes, "
                "and git merge-tree conflict checks. Omit mission_id for the most recent mission."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "mission_id": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_missions",
            "description": (
                "List recent multi-agent missions with their status and task progress, newest first. "
                "Use it to find mission IDs before calling get_mission_status. "
                "hidden=true only means the user cleared it from the chat; it can still be merged."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "description": (
                            "Only missions in this status: running, reviewing, awaiting_user, "
                            "completed, failed or aborted."
                        ),
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum missions to return (1-30, default 10).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "review_mission_task",
            "description": (
                "Settle a mission task that is in review (status in_review): approve lets its "
                "dependents start; revise sends specific feedback back to the same worker (at "
                "most twice per task), and it is reviewed again when done; reject fails it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "mission_id": {"type": "string"},
                    "role": {"type": "string", "description": "The task's role."},
                    "verdict": {"type": "string", "enum": ["approve", "revise", "reject"]},
                    "feedback": {
                        "type": "string",
                        "description": "Required for revise: what to fix. Optional note otherwise.",
                    },
                },
                "required": ["mission_id", "role", "verdict"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_mission",
            "description": (
                "Dynamically coordinate an existing mission: add follow-up DAG tasks, steer an active "
                "worker with new context, retry a failed task on another machine, post a shared note, "
                "or update mission status/summary."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "mission_id": {"type": "string"},
                    "post_note": {
                        "type": "string",
                        "description": "Append a shared note for downstream tasks.",
                    },
                    "add_tasks": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "Optional new tasks to append to the DAG and dispatch.",
                    },
                    "steer_task": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string"},
                            "prompt": {"type": "string"},
                            "target": {"type": "string"},
                        },
                        "required": ["role", "prompt"],
                    },
                    "retry_task": {
                        "type": "object",
                        "properties": {
                            "role": {"type": "string"},
                            "target": {"type": "string"},
                            "complexity": {"type": "string", "enum": ["high", "medium", "low"]},
                            "prompt": {"type": "string"},
                        },
                        "required": ["role"],
                    },
                    "status": {
                        "type": "string",
                        "enum": ["running", "reviewing", "awaiting_user", "completed", "failed", "aborted"],
                    },
                    "summary": {"type": "string"},
                },
                "required": ["mission_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "merge_mission",
            "description": (
                "Merge all completed worktree branches of a mission into the repo. Allowed directly "
                "only in 'autonomous' mode; in 'supervised' mode returns conflict checks for user approval."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "mission_id": {"type": "string"},
                    "commit_uncommitted": {"type": "boolean"},
                    "cleanup": {"type": "boolean"},
                },
                "required": ["mission_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "abort_mission",
            "description": "Abort all running workers and cancel queued tasks in a mission.",
            "parameters": {
                "type": "object",
                "properties": {
                    "mission_id": {"type": "string"},
                },
                "required": ["mission_id"],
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
            "name": "list_project_files",
            "description": (
                "List files and subdirectories inside a project (read-only, automatically skips "
                ".git, node_modules, .venv, dist, and build noise). Use before read_project_file "
                "when exploring a codebase."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "project": {
                        "type": "string",
                        "description": "Project folder name under projects_root (e.g. 'LAI').",
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional relative subdirectory inside the project.",
                    },
                    "glob": {
                        "type": "string",
                        "description": "Optional filename glob filter (e.g. '*.py' or '*.tsx').",
                    },
                    "max_depth": {
                        "type": "integer",
                        "description": "Directory traversal depth (default 3, max 6).",
                    },
                    "max_entries": {
                        "type": "integer",
                        "description": "Maximum entries to return (default 120, max 300).",
                    },
                },
                "required": ["project"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_project_code",
            "description": (
                "Search across files inside a project directory using regex or literal text "
                "(read-only). Use to locate functions, symbols, config keys, or error messages "
                "before reading specific files."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "project": {
                        "type": "string",
                        "description": "Project folder name under projects_root (e.g. 'LAI').",
                    },
                    "query": {
                        "type": "string",
                        "description": "Regex or literal text pattern to search for.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional relative subdirectory or file to restrict the search.",
                    },
                    "glob": {
                        "type": "string",
                        "description": "Optional filename glob filter (e.g. '*.py').",
                    },
                    "case_sensitive": {
                        "type": "boolean",
                        "description": "Case-sensitive search (default false).",
                    },
                    "max_matches": {
                        "type": "integer",
                        "description": "Maximum matching lines to return (default 40, max 100).",
                    },
                },
                "required": ["project", "query"],
            },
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
                        "description": (
                            "Project folder name under projects_root (e.g. 'LAI'), "
                            "or an absolute path inside it."
                        ),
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
                        "description": (
                            "Project folder name under projects_root (e.g. 'LAI'), "
                            "or an absolute path inside it."
                        ),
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
            "name": "list_calendar_events",
            "description": (
                "List or search events on the user's local calendar. Defaults to today through the next "
                "14 days when start_date/end_date/query are omitted."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {
                        "type": "string",
                        "description": "Optional start date/time filter (YYYY-MM-DD or YYYY-MM-DDTHH:MM).",
                    },
                    "end_date": {
                        "type": "string",
                        "description": "Optional end date/time filter (YYYY-MM-DD or YYYY-MM-DDTHH:MM).",
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional keyword to match in title, notes, or location.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "upsert_calendar_event",
            "description": (
                "Create a new calendar event, or update an existing one when event_id is provided."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "event_id": {
                        "type": "string",
                        "description": "Existing event ID to update (omit to create).",
                    },
                    "title": {"type": "string", "description": "Event title."},
                    "start_time": {
                        "type": "string",
                        "description": (
                            "Start time in local ISO format: YYYY-MM-DDTHH:MM "
                            "(or YYYY-MM-DD for all-day)."
                        ),
                    },
                    "end_time": {
                        "type": "string",
                        "description": "Optional end time in local ISO format (YYYY-MM-DDTHH:MM).",
                    },
                    "all_day": {"type": "boolean", "description": "True for an all-day event."},
                    "location": {"type": "string", "description": "Optional location or meeting link."},
                    "notes": {"type": "string", "description": "Optional details/notes."},
                    "category": {
                        "type": "string",
                        "enum": ["general", "work", "personal", "deadline", "reminder"],
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_calendar_event",
            "description": "Delete a calendar event by event_id or title.",
            "parameters": {
                "type": "object",
                "properties": {
                    "event_id": {"type": "string"},
                    "title": {"type": "string", "description": "Title match if event_id is unknown."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_todos",
            "description": (
                "List tasks from the local TODO queue (both user tasks and tasks assigned to J.A.R.V.I.S.)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["open", "in_progress", "done", "blocked"]},
                    "assignee": {"type": "string", "enum": ["user", "jarvis"]},
                    "project": {"type": "string", "description": "Optional project folder name filter."},
                    "include_done": {
                        "type": "boolean",
                        "description": "Include completed tasks (default false).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "upsert_todo",
            "description": (
                "Create a new TODO item or update an existing one (mark done, change priority, "
                "assign to 'user' or 'jarvis', attach a project repo, or set auto_eligible for idle work)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "todo_id": {
                        "type": "string",
                        "description": "Existing TODO ID to edit (omit to create).",
                    },
                    "title": {"type": "string", "description": "Short actionable task title."},
                    "notes": {"type": "string", "description": "Optional context or acceptance notes."},
                    "status": {"type": "string", "enum": ["open", "in_progress", "done", "blocked"]},
                    "priority": {"type": "string", "enum": ["low", "normal", "high", "urgent"]},
                    "due_date": {"type": "string", "description": "Optional YYYY-MM-DD due date."},
                    "project": {"type": "string", "description": "Optional repo name (e.g. 'LAI')."},
                    "assignee": {"type": "string", "enum": ["user", "jarvis"]},
                    "auto_eligible": {
                        "type": "boolean",
                        "description": "Whether J.A.R.V.I.S. may work on this autonomously when idle.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_todo",
            "description": "Delete a TODO item by todo_id or title.",
            "parameters": {
                "type": "object",
                "properties": {
                    "todo_id": {"type": "string"},
                    "title": {"type": "string", "description": "Title match if todo_id is unknown."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_image",
            "description": (
                "Generate an image locally on SYCL1 via sd-server (behind llama-swap) while "
                "J.A.R.V.I.S. stays resident on SYCL0. Waits for completion and displays the "
                "rendered image inline in chat and in the Studio tab."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Detailed visual description of the image to generate.",
                    },
                    "model": {
                        "type": "string",
                        "description": (
                            "Optional image model routing key (e.g. 'z-image-turbo' for fast "
                            "renders or 'qwen-image-21' for higher quality / text rendering)."
                        ),
                    },
                    "width": {"type": "integer", "description": "Width in pixels (default 1024)."},
                    "height": {"type": "integer", "description": "Height in pixels (default 1024)."},
                    "steps": {"type": "integer", "description": "Optional denoising steps override."},
                    "negative_prompt": {"type": "string", "description": "Optional things to avoid."},
                    "seed": {"type": "integer", "description": "Optional deterministic RNG seed."},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_video",
            "description": (
                "Start a local video generation job on SYCL1 via sd-server (e.g. Wan 2.2). "
                "Runs asynchronously in the background and notifies the HUD when ready."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "Detailed scene and motion description for the video.",
                    },
                    "model": {
                        "type": "string",
                        "description": (
                            "Optional video model routing key (defaults to settings.default_video_model)."
                        ),
                    },
                    "width": {"type": "integer", "description": "Width in pixels (default 832)."},
                    "height": {"type": "integer", "description": "Height in pixels (default 480)."},
                    "video_frames": {"type": "integer", "description": "Number of frames (default 33)."},
                    "fps": {"type": "integer", "description": "Frames per second (default 16)."},
                    "steps": {"type": "integer", "description": "Optional sampling steps override."},
                    "negative_prompt": {"type": "string"},
                    "seed": {"type": "integer"},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_media_job",
            "description": "Check the status, progress, or output URL of a media generation job.",
            "parameters": {
                "type": "object",
                "properties": {
                    "job_id": {
                        "type": "string",
                        "description": "Media job ID (omit to inspect the most recent job).",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_media_jobs",
            "description": "List recent generated images/videos and available local image/video models.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["image", "video"]},
                    "limit": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_status",
            "description": (
                "Read live machine state: which model you (J.A.R.V.I.S.) are running as and which "
                "GPUs it occupies, per-GPU telemetry and resident models, every coding target with "
                "its assigned model, whether it is reachable now and what is loaded on it, peer "
                "machines, host RAM/CPU, and LAI service health."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_diagnostics",
            "description": (
                "Collect a read-only diagnostic bundle (services, RAM/VRAM by PCI address, "
                "registry drift and `lai check` findings, llama-swap log tail, journalctl tails "
                "for down units, recent failure events, and likely causes/fixes). Call this when "
                "a model won't load or services are disconnected."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "since": {
                        "type": "string",
                        "description": "Event window, e.g. '30m', '2h', '1d' (default: '2h').",
                    },
                    "failures_only": {
                        "type": "boolean",
                        "description": "Return only failed events in the timeline.",
                    },
                    "target": {
                        "type": "string",
                        "description": "Optional model ID or service name filter.",
                    },
                },
            },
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
    {
        "type": "function",
        "function": {
            "name": "propose_plan",
            "description": (
                "Present a structured plan, design options, and clarifying questions for user review "
                "WITHOUT executing changes. Use this in Plan mode or whenever the user wants to "
                "discuss an approach before acting. Optionally attach a `recommended_action` (e.g. "
                "`open_coding_session` or `create_mission`) that the user can approve with one click."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short plan title."},
                    "goal": {"type": "string", "description": "What this plan accomplishes."},
                    "project": {
                        "type": "string",
                        "description": "Optional project folder name under projects_root.",
                    },
                    "steps": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Ordered implementation steps.",
                    },
                    "questions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional clarifying questions or trade-offs to decide first.",
                    },
                    "recommended_action": {
                        "type": "object",
                        "description": (
                            "Optional follow-up tool call the user can click Approve & Execute on "
                            "(must include `tool` and `arguments`)."
                        ),
                        "properties": {
                            "tool": {"type": "string"},
                            "arguments": {"type": "object"},
                        },
                        "required": ["tool", "arguments"],
                    },
                },
                "required": ["title", "goal", "steps"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_memories",
            "description": (
                "Search or list durable cross-session memories (user preferences, hardware/project "
                "facts, workflow rules)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["general", "preference", "project", "workflow", "hardware"],
                    },
                    "project": {"type": "string", "description": "Optional project filter."},
                    "query": {"type": "string", "description": "Optional keyword search."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": (
                "Save or update a durable cross-session memory (user preference, workflow rule, "
                "architecture decision, or hardware detail). Use a short stable `key` so updates "
                "overwrite cleanly instead of duplicating. Never store secrets or one-off chatter."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string", "description": "Concise durable fact or preference."},
                    "category": {
                        "type": "string",
                        "enum": ["general", "preference", "project", "workflow", "hardware"],
                    },
                    "key": {
                        "type": "string",
                        "description": "Optional short unique slug (e.g. 'tts_engine', 'coding_style').",
                    },
                    "project": {
                        "type": "string",
                        "description": "Optional repo/project name this memory applies to.",
                    },
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_memory",
            "description": "Delete an outdated or unwanted memory by memory_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "memory_id": {"type": "string"},
                },
                "required": ["memory_id"],
            },
        },
    },
]
