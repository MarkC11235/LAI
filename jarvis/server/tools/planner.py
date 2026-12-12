"""Local Calendar & TODO management tools backed by jarvis.db."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from jarvis.server.db import JarvisDB

_VALID_CATEGORIES = {"general", "work", "personal", "deadline", "reminder"}
_VALID_STATUSES = {"open", "in_progress", "done", "blocked"}
_VALID_PRIORITIES = {"low", "normal", "high", "urgent"}
_VALID_ASSIGNEES = {"user", "jarvis"}


def list_calendar_events(db: JarvisDB, args: dict[str, Any]) -> dict[str, Any]:
    start = str(args.get("start_date") or "").strip() or None
    end = str(args.get("end_date") or "").strip() or None
    query = str(args.get("query") or "").strip() or None

    # Default window: today through +14 days when neither range nor search query is given
    if not start and not end and not query:
        today = datetime.now().astimezone().date()
        start = today.isoformat()
        end = (today + timedelta(days=14)).isoformat()

    events = db.list_calendar_events(start=start, end=end, query=query, limit=100)
    return {
        "range": {"start": start, "end": end, "query": query},
        "count": len(events),
        "events": events,
    }


def upsert_calendar_event(
    db: JarvisDB,
    args: dict[str, Any],
    *,
    publish: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    event_id = str(args.get("event_id") or "").strip()
    category = str(args.get("category") or "general").strip().lower()
    if category not in _VALID_CATEGORIES:
        category = "general"

    if event_id:
        patch: dict[str, Any] = {}
        for key in ("title", "start_time", "end_time", "location", "notes"):
            if key in args and args[key] is not None:
                patch[key] = str(args[key])
        if "all_day" in args and args["all_day"] is not None:
            patch["all_day"] = bool(args["all_day"])
        if "category" in args and args["category"] is not None:
            patch["category"] = category
        updated = db.update_calendar_event(event_id, patch)
        if not updated:
            raise ValueError(f"Calendar event '{event_id}' not found.")
        if publish:
            publish("calendar_updated", {"action": "updated", "event": updated})
        return {"ok": True, "action": "updated", "event": updated}

    title = str(args.get("title") or "").strip()
    start_time = str(args.get("start_time") or "").strip()
    if not title:
        raise ValueError("title is required to create a calendar event.")
    if not start_time:
        raise ValueError("start_time (YYYY-MM-DD or YYYY-MM-DDTHH:MM) is required.")

    created = db.create_calendar_event(
        title=title,
        start_time=start_time,
        end_time=str(args.get("end_time") or ""),
        all_day=bool(args.get("all_day", len(start_time) == 10)),
        location=str(args.get("location") or ""),
        notes=str(args.get("notes") or ""),
        category=category,
    )
    if publish:
        publish("calendar_updated", {"action": "created", "event": created})
    return {"ok": True, "action": "created", "event": created}


def delete_calendar_event(
    db: JarvisDB,
    args: dict[str, Any],
    *,
    publish: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    event_id = str(args.get("event_id") or "").strip()
    title_hint = str(args.get("title") or "").strip().lower()

    if not event_id and title_hint:
        candidates = db.list_calendar_events(query=title_hint, limit=10)
        if not candidates:
            raise ValueError(f"No calendar event matching '{title_hint}'.")
        event_id = str(candidates[0]["id"])
    if not event_id:
        raise ValueError("Provide event_id or title to delete a calendar event.")

    if not db.delete_calendar_event(event_id):
        raise ValueError(f"Calendar event '{event_id}' not found.")
    if publish:
        publish("calendar_updated", {"action": "deleted", "id": event_id})
    return {"ok": True, "deleted_id": event_id}


def list_todos(db: JarvisDB, args: dict[str, Any]) -> dict[str, Any]:
    status = str(args.get("status") or "").strip().lower() or None
    if status and status not in _VALID_STATUSES:
        raise ValueError(f"status must be one of {sorted(_VALID_STATUSES)}")
    assignee = str(args.get("assignee") or "").strip().lower() or None
    if assignee and assignee not in _VALID_ASSIGNEES:
        raise ValueError(f"assignee must be one of {sorted(_VALID_ASSIGNEES)}")
    project = str(args.get("project") or "").strip() or None
    include_done = bool(args.get("include_done", status == "done"))

    items = db.list_todos(
        status=status,
        assignee=assignee,
        project=project,
        include_done=include_done,
        limit=100,
    )
    return {"count": len(items), "todos": items}


def upsert_todo(
    db: JarvisDB,
    args: dict[str, Any],
    *,
    publish: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    todo_id = str(args.get("todo_id") or "").strip()
    status = str(args.get("status") or "open").strip().lower()
    if status not in _VALID_STATUSES:
        status = "open"
    priority = str(args.get("priority") or "normal").strip().lower()
    if priority not in _VALID_PRIORITIES:
        priority = "normal"
    assignee = str(args.get("assignee") or "user").strip().lower()
    if assignee not in _VALID_ASSIGNEES:
        assignee = "user"

    if todo_id:
        patch: dict[str, Any] = {}
        for key in ("title", "notes", "due_date", "project", "coding_session_id"):
            if key in args and args[key] is not None:
                patch[key] = str(args[key])
        if "status" in args and args["status"] is not None:
            patch["status"] = status
        if "priority" in args and args["priority"] is not None:
            patch["priority"] = priority
        if "assignee" in args and args["assignee"] is not None:
            patch["assignee"] = assignee
        if "auto_eligible" in args and args["auto_eligible"] is not None:
            patch["auto_eligible"] = bool(args["auto_eligible"])
        updated = db.update_todo(todo_id, patch)
        if not updated:
            raise ValueError(f"TODO '{todo_id}' not found.")
        if publish:
            publish("todos_updated", {"action": "updated", "todo": updated})
        return {"ok": True, "action": "updated", "todo": updated}

    title = str(args.get("title") or "").strip()
    if not title:
        raise ValueError("title is required to create a TODO.")

    auto_eligible = bool(args.get("auto_eligible", assignee == "jarvis"))
    created = db.create_todo(
        title=title,
        notes=str(args.get("notes") or ""),
        status=status,
        priority=priority,
        due_date=str(args.get("due_date") or ""),
        project=str(args.get("project") or ""),
        assignee=assignee,
        auto_eligible=auto_eligible,
    )
    if publish:
        publish("todos_updated", {"action": "created", "todo": created})
    return {"ok": True, "action": "created", "todo": created}


def delete_todo(
    db: JarvisDB,
    args: dict[str, Any],
    *,
    publish: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    todo_id = str(args.get("todo_id") or "").strip()
    title_hint = str(args.get("title") or "").strip().lower()

    if not todo_id and title_hint:
        matches = [t for t in db.list_todos(include_done=True) if title_hint in t["title"].lower()]
        if not matches:
            raise ValueError(f"No TODO matching '{title_hint}'.")
        todo_id = str(matches[0]["id"])
    if not todo_id:
        raise ValueError("Provide todo_id or title to delete a TODO.")

    if not db.delete_todo(todo_id):
        raise ValueError(f"TODO '{todo_id}' not found.")
    if publish:
        publish("todos_updated", {"action": "deleted", "id": todo_id})
    return {"ok": True, "deleted_id": todo_id}
