"""Tool calls a model wrote into its reply text instead of the `tool_calls` field.

A model sometimes writes a call as text: when the server's parser misses it,
or when it was offered no tools that round but still wants to act. Two forms
are seen from the models LAI serves:

    <tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>
    <tool_call>{"name": NAME, "arguments": {...}}</tool_call>

The `<tool_call>` wrapper is sometimes missing around the first form.
"""

from __future__ import annotations

import json
import re
from typing import Any

_WRAPPED = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
_FUNCTION = re.compile(r"<function=([\w.\-]+)>(.*?)(?:</function>|$)", re.DOTALL)
_PARAMETER = re.compile(r"<parameter=([\w.\-]+)>(.*?)(?:</parameter>|(?=<parameter=)|$)", re.DOTALL)


def _param_value(raw: str) -> Any:
    text = raw.strip()
    try:
        value = json.loads(text)
    except ValueError:
        return text
    # Keep plain words as text; decode only numbers, booleans, null, lists and objects.
    return text if isinstance(value, str) else value


def _xml_calls(text: str) -> list[dict[str, Any]]:
    calls = []
    for name, body in _FUNCTION.findall(text):
        args = {key: _param_value(val) for key, val in _PARAMETER.findall(body)}
        calls.append({"name": name, "arguments": args})
    return calls


def _json_call(text: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    return {"name": obj["name"], "arguments": args if isinstance(args, dict) else {}}


def split_text_tool_calls(content: str) -> tuple[list[dict[str, Any]], str]:
    """Return (calls, remaining text) for tool calls written into `content`.

    Each call is in the OpenAI `tool_calls` shape, with a made-up id. The
    remaining text has the call markup removed, so it never reaches the user.
    """
    found: list[dict[str, Any]] = []
    spans: list[tuple[int, int]] = []
    for match in _WRAPPED.finditer(content):
        body = match.group(1)
        parsed = _xml_calls(body) or [c for c in [_json_call(body)] if c]
        found.extend(parsed)
        spans.append(match.span())
    if not spans:
        for match in _FUNCTION.finditer(content):
            found.extend(_xml_calls(match.group(0)))
            spans.append(match.span())
    if not spans:
        return [], content

    remaining, last = [], 0
    for start, end in spans:
        remaining.append(content[last:start])
        last = end
    remaining.append(content[last:])
    calls = [
        {
            "id": f"text_call_{i}",
            "type": "function",
            "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])},
        }
        for i, c in enumerate(found)
    ]
    return calls, "".join(remaining).strip()


_DSML_INSPECT = re.compile(
    r'<｜DSML｜ calls>\s*<｜DSML｜ invoke name="inspect_coding_session">\s*'
    r'<｜DSML｜ parameter name="session_id" string="true">(ses_[a-zA-Z0-9_-]{8,100})'
    r'</｜DSML｜ parameter>\s*</｜DSML｜ invoke>\s*</｜DSML｜ calls>\s*'
)


def dsml_inspection(block: str) -> str | None:
    """Accept exactly one complete inspection, never general instructions embedded in text."""
    match = _DSML_INSPECT.fullmatch(block)
    return match.group(1) if match else None


def stream_prefix(text: str) -> tuple[str, str]:
    """Keep a possible DSML suffix across arbitrary SSE boundaries."""
    marker = "<｜DSML｜"
    start = text.find(marker)
    if start >= 0:
        return text[:start], text[start:]
    for n in range(min(len(marker)-1, len(text)), 0, -1):
        if text.endswith(marker[:n]):
            return text[:-n], text[-n:]
    return text, ""
