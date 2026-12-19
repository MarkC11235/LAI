"""Summarize OpenCode tools since the most recent user instruction."""

import json
from collections import Counter

_EDIT = {"edit", "write", "apply_patch", "multiedit", "patch"}
_READ = {"read", "glob", "grep", "list", "bash", "shell"}


def _call(part):
    tool = part.get("tool")
    state = part.get("state") or {}
    args = state.get("input")
    if tool in ("bash", "shell") and isinstance(args, dict):
        # Descriptions can change between invocations of the same command.
        args = {k: v for k, v in args.items() if k != "description"}
    return tool, args


def recent_calls(messages, limit=None):
    calls = []
    for message in reversed(messages):
        if message.get("info", {}).get("role") == "user":
            break
        for part in reversed(message.get("parts") or []):
            if part.get("type") == "tool":
                calls.append(part)
                if limit and len(calls) >= limit:
                    return calls[::-1]
    return calls[::-1]


def repeated_results(calls):
    """Detect a repeating suffix of completed reads or shell calls, including alternating commands."""
    tail = []
    for part in reversed(calls[-12:]):
        state = part.get("state") or {}
        tool, args = _call(part)
        if tool not in _READ or not args or state.get("status") != "completed":
            break
        if not isinstance(state.get("output"), str):
            break
        tail.append((tool, args, state["output"]))
    for width in range(1, 5):
        repeats = max(3, 6 // width)
        if len(tail) >= width * repeats and tail[:width * repeats] == tail[:width] * repeats:
            return True
    return False


def activity_summary(messages):
    calls = recent_calls(messages)
    counts = Counter()
    seen = set()
    duplicates = edits = errors = 0
    sequence = []
    for part in calls:
        tool, args = _call(part)
        status = (part.get("state") or {}).get("status")
        label = tool if tool in _READ | _EDIT | {"task", "todowrite", "webfetch", "question"} else "other"
        counts[label] += 1
        edits += int(tool in _EDIT and status == "completed")
        errors += int(status == "error")
        key = (tool, json.dumps(args, sort_keys=True))
        duplicate = bool(args) and key in seen
        duplicates += int(duplicate)
        seen.add(key)
        sequence.append(label + ("*" if duplicate else "") + ("!" if status == "error" else ""))
    return {
        "calls": len(calls), "by_tool": dict(counts), "completed_edit_calls": edits,
        "errors": errors, "reused_inputs": duplicates, "repeating_results": repeated_results(calls),
        "last_12": sequence[-12:],
    }
