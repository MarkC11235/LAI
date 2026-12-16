"""Plain-language status for a chat turn: what J.A.R.V.I.S. is waiting on, right now.

A turn can sit for a minute or more before its first token: llama-swap holds the
request while it loads the model, and llama.cpp sends nothing (not even response
headers) until a slot starts on it, e.g. while another request on the same model
is being read. These helpers turn what llama-swap and llama.cpp report into a
status the HUD can show, so a wait never looks like a freeze.

Pure functions plus one probe; chat.py decides when to call them.
"""

from __future__ import annotations

import time
import urllib.parse
from typing import Any

import httpx

PROBE_TIMEOUT_S = 2.0


def fmt_duration(seconds: float) -> str:
    s = max(0, round(seconds))
    if s < 60:
        return f"{s} s"
    return f"{s // 60} min {s % 60:02d} s" if s < 3600 else f"{s // 3600} h {s % 3600 // 60:02d} min"


def _short(model: str) -> str:
    return model.split("/", 1)[-1] if "/" in model else model


async def probe_wait_state(client: httpx.AsyncClient, model: str, *, is_peer: bool) -> dict[str, Any]:
    """What a request to `model` is waiting on: {"state", "busy", "slots"}.

    state is "loading" (not resident yet, or starting), "ready", or "unknown". busy is
    how many of its slots are generating (None when unknown). The slots probe runs
    only on a ready local model, since /upstream would otherwise trigger a load.
    """
    out: dict[str, Any] = {"state": "unknown", "busy": None, "slots": None}
    try:
        resp = await client.get("/running", timeout=PROBE_TIMEOUT_S)
        running = (resp.json().get("running") or []) if resp.status_code == 200 else []
    except (httpx.HTTPError, ValueError):
        return out
    entry = next((r for r in running if r.get("model") == model), None)
    if is_peer:
        out["state"] = "ready" if entry else "unknown"
        return out
    if entry is None or entry.get("state") not in (None, "ready"):
        out["state"] = "loading"
        return out
    out["state"] = "ready"
    try:
        resp = await client.get(
            f"/upstream/{urllib.parse.quote(model, safe='')}/slots", timeout=PROBE_TIMEOUT_S,
        )
        slots = resp.json() if resp.status_code == 200 else None
    except (httpx.HTTPError, ValueError):
        slots = None
    if isinstance(slots, list):
        out["slots"] = len(slots)
        out["busy"] = sum(1 for s in slots if isinstance(s, dict) and s.get("is_processing"))
    return out


def describe_wait(
    model: str, probe: dict[str, Any], *, waited_s: float, own_other_requests: int = 0,
) -> dict[str, Any]:
    """Status while the request hasn't started: loading, queued, or unknown."""
    name = _short(model)
    waited = fmt_duration(waited_s)
    state = probe.get("state")
    busy, slots = probe.get("busy"), probe.get("slots")
    if state == "loading":
        return {
            "phase": "loading_model",
            "message": f"Loading {name} into memory ({waited} so far); large models take a few minutes.",
        }
    if state == "ready" and busy and slots and busy >= slots:
        who = (
            "one of my own background turns (a review or an agent's question)"
            if own_other_requests
            else "another request, most likely a coding agent"
        )
        return {
            "phase": "queued",
            "message": f"Waiting for {name}: it's busy with {who} ({waited} so far). "
                       "I'll start as soon as it finishes.",
        }
    if state == "ready":
        return {"phase": "starting", "message": f"Starting on {name} ({waited})."}
    return {"phase": "waiting", "message": f"Waiting for {name} to respond ({waited} so far)."}


def describe_progress(progress: dict[str, Any]) -> dict[str, Any] | None:
    """Status from llama.cpp's `prompt_progress` (return_progress=true) while it reads."""
    try:
        total = int(progress.get("total") or 0)
        cache = int(progress.get("cache") or 0)
        processed = int(progress.get("processed") or 0)
        time_ms = float(progress.get("time_ms") or 0.0)
    except (TypeError, ValueError):
        return None
    if total <= 0:
        return None
    new_total = max(0, total - cache)
    new_done = max(0, processed - cache)
    if new_total <= 0 or new_done >= new_total:
        return {"phase": "reading", "message": "Read the conversation; thinking...",
                "progress": {"done": total, "total": total}}
    eta = ""
    if new_done > 0 and time_ms > 0:
        rate = new_done / (time_ms / 1000.0)
        eta = f", about {fmt_duration((new_total - new_done) / rate)} left"
    cached = f" ({cache:,} already cached)" if cache else ""
    return {
        "phase": "reading",
        "message": f"Reading the conversation: {new_done:,} of {new_total:,} new tokens{cached}{eta}.",
        "progress": {"done": new_done, "total": new_total},
    }


def describe_thinking(tokens: int, elapsed_s: float) -> dict[str, Any]:
    return {"phase": "thinking", "message": f"Thinking ({tokens:,} tokens, {fmt_duration(elapsed_s)})."}


def describe_tool_writing(name: str, tokens: int) -> dict[str, Any]:
    what = f"the {name.replace('_', ' ')} call" if name else "a tool call"
    return {"phase": "tool_writing", "tool": name, "message": f"Writing {what} ({tokens:,} tokens)."}


def describe_tool(name: str) -> dict[str, Any]:
    return {"phase": "tool", "tool": name, "message": f"Running {name.replace('_', ' ')}..."}


class TurnTimeline:
    """Each stage a turn went through and when (seconds from the start), kept on the reply.

    Answers "why did that take so long?" after the fact: e.g. queued 0-48 s behind an
    agent, reading 48-91 s, thinking 91-130 s. A run of updates in one stage (reading
    progress, thinking token counts) is one entry whose message is the latest.
    """

    MAX_ENTRIES = 80

    def __init__(self, started: float) -> None:
        self.started = started
        self.entries: list[dict[str, Any]] = []

    def _now(self) -> float:
        return round(time.monotonic() - self.started, 1)

    def note(self, status: dict[str, Any]) -> None:
        phase = str(status.get("phase") or "")
        message = str(status.get("message") or "")
        if phase == "writing":
            message = message or "Writing the answer."
        if not phase or not message:
            return
        key = (phase, status.get("tool") or "")
        now = self._now()
        last = self.entries[-1] if self.entries else None
        if last and (last["phase"], last.get("tool") or "") == key:
            last["message"] = message
            last["until"] = now
            return
        if last:
            last.setdefault("until", now)
        if len(self.entries) >= self.MAX_ENTRIES:
            return
        entry: dict[str, Any] = {"at": now, "phase": phase, "message": message}
        if status.get("tool"):
            entry["tool"] = status["tool"]
        self.entries.append(entry)

    def finish(self, outcome: str, message: str = "") -> list[dict[str, Any]]:
        now = self._now()
        if self.entries:
            last = self.entries[-1]
            last["until"] = max(float(last.get("until") or 0.0), now)
        self.entries.append({"at": now, "phase": outcome, "message": message or outcome.capitalize() + "."})
        return self.entries
