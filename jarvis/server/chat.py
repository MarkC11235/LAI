"""Streaming chat & multi-step tool loop against llama-swap (:9090/v1)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from jarvis.server.config import ServerConfig
from jarvis.server.db import JarvisDB
from jarvis.server.telemetry import TelemetryCollector
from jarvis.server.text_tool_calls import dsml_inspection, stream_prefix
from jarvis.server.tools import (
    ToolRuntime,
    check_arguments,
    describe_action,
    describe_ignored_arguments,
    is_read_only_tool,
    normalize_arguments,
    split_unknown_arguments,
)
from jarvis.server.traffic import LLM_INFLIGHT
from jarvis.server.turn_status import (
    TurnTimeline,
    describe_progress,
    describe_thinking,
    describe_tool,
    describe_tool_writing,
    describe_wait,
    detect_unfulfilled_action,
    fmt_duration,
    probe_wait_state,
)

logger = logging.getLogger("jarvis.chat")

MAX_TOOL_ROUNDS = 10
# Tell the HUD when nothing visible has streamed for this long. Single-slot models
# (e.g. Flash-Next, --parallel 1) queue a chat turn behind any other request using them,
# such as a coding agent, and llama-server withholds tool-call text until it is complete;
# both look like silent "thinking" otherwise.
_SILENT_NOTICE_AFTER_S = 20.0
_SILENT_POLL_S = 5.0
# How often to say what a not-yet-started request is waiting on.
_WAIT_POLL_S = 3.0
# A started stream with no output at all for this long is a stall: end the turn with a reason.
_STALL_LIMIT_S = 180.0
# Minimum gap between progress/thinking status updates.
_STATUS_EVERY_S = 1.5
_MAX_TOOL_RESULT_CHARS = 10000
_CHARS_PER_TOKEN_EST = 3.5
_MAX_IMAGE_TURNS_KEPT = 2
_EST_TOKENS_PER_IMAGE = 1024
_VALID_QWEN4_EFFORTS = frozenset({"off", "low", "high", "xhigh"})
_VALID_FLASH_NEXT_EFFORTS = frozenset({"off", "low", "medium", "high", "xhigh"})
_PINNED_EFFORT_SUFFIXES = ("-low", "-off", "-xhigh", "-medium")
_COMPLEX_VOICE_MARKERS = (
    "plan",
    "design",
    "architect",
    "debug",
    "refactor",
    "compare",
    "trade-off",
    "tradeoff",
    "explain",
    "review",
    "why ",
    "investigate",
    "get back to me",
)


def resolve_reasoning_kwargs(
    model_id: str,
    setting: str | None,
    *,
    chat_mode: str,
    spoken: bool,
    user_text: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve per-request `chat_template_kwargs` + display label for zero-reload effort control.

    Handles both Qwen4-35B (`reasoning_effort`: off|low|high|xhigh) and Qwen3.8 Flash-Next
    (`enable_thinking`: false for off, `reasoning_effort`: low|medium|xhigh). Returns
    `(None, None)` for models with pinned effort suffixes or templates that don't support it.
    """
    low_id = model_id.lower()
    if low_id.endswith(_PINNED_EFFORT_SUFFIXES):
        return None, None

    choice = (setting or "auto").strip().lower()
    low_txt = user_text.lower()
    is_complex_voice = len(user_text.strip()) >= 160 or any(m in low_txt for m in _COMPLEX_VOICE_MARKERS)

    if "flash-next" in low_id:
        if choice in _VALID_FLASH_NEXT_EFFORTS:
            resolved = choice
        elif chat_mode == "plan":
            resolved = "xhigh"
        elif spoken:
            resolved = "medium" if is_complex_voice else "low"
        else:
            resolved = "medium"

        if resolved == "off":
            return {"enable_thinking": False}, "off"
        # Flash-Next's Jinja template accepts xhigh | medium | low and aliases high -> xhigh
        wire_effort = "xhigh" if resolved in ("high", "xhigh") else resolved
        return {"enable_thinking": True, "reasoning_effort": wire_effort}, resolved

    if "glm53" in low_id:
        # GLM-5.3-Flash's template accepts only low | high and turns anything else
        # (including no value) into Max. Thinking can't be switched off, so off maps to low.
        if choice in ("off", "low"):
            return {"reasoning_effort": "low"}, "low"
        if choice in ("medium", "high", "xhigh"):
            return {"reasoning_effort": "high"}, "high"
        if chat_mode == "plan" or not spoken or is_complex_voice:
            return {"reasoning_effort": "high"}, "high"
        return {"reasoning_effort": "low"}, "low"

    if "qwen4" in low_id:
        if choice == "medium":
            # Qwen4-35B's template only accepts off | low | high | xhigh
            return {"reasoning_effort": "high"}, "high"
        if choice in _VALID_QWEN4_EFFORTS:
            return {"reasoning_effort": choice}, choice
        if chat_mode == "plan" or not spoken or is_complex_voice:
            return {"reasoning_effort": "high"}, "high"
        return {"reasoning_effort": "low"}, "low"

    return None, None


def resolve_reasoning_effort(
    model_id: str,
    setting: str | None,
    *,
    chat_mode: str,
    spoken: bool,
    user_text: str,
) -> str | None:
    """Return the resolved effort label for effort-free Qwen4 / Flash-Next models."""
    _, label = resolve_reasoning_kwargs(
        model_id,
        setting,
        chat_mode=chat_mode,
        spoken=spoken,
        user_text=user_text,
    )
    return label


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _estimate_message_tokens(msg: dict[str, Any]) -> int:
    content = msg.get("content")
    if isinstance(content, str):
        return max(4, int(len(content) / _CHARS_PER_TOKEN_EST) + 4)
    if isinstance(content, list):
        total = 4
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                total += int(len(str(part.get("text") or "")) / _CHARS_PER_TOKEN_EST)
            elif part.get("type") == "image_url":
                total += _EST_TOKENS_PER_IMAGE
        return max(4, total)
    return 4


def _trim_conversation_messages(
    system_msg: dict[str, Any],
    convo_messages: list[dict[str, Any]],
    *,
    slot_context: int,
    reserved_tokens: int = 6144,
) -> list[dict[str, Any]]:
    """Trim oldest turns when history approaches `slot_context` so llama-server never overflows."""
    if not convo_messages:
        return [system_msg]

    max_budget = max(2048, int(slot_context * 0.78) - reserved_tokens)
    sys_tokens = _estimate_message_tokens(system_msg)
    avail = max(1024, max_budget - sys_tokens)

    total = sum(_estimate_message_tokens(m) for m in convo_messages)
    if total <= avail:
        return [system_msg, *convo_messages]

    # Always keep the latest user message, then walk backwards adding as many recent turns as fit.
    kept: list[dict[str, Any]] = [convo_messages[-1]]
    used = _estimate_message_tokens(convo_messages[-1])
    for msg in reversed(convo_messages[:-1]):
        cost = _estimate_message_tokens(msg)
        if used + cost > avail:
            break
        kept.append(msg)
        used += cost
    kept.reverse()

    omitted = len(convo_messages) - len(kept)
    if omitted > 0:
        notice = {
            "role": "user",
            "content": (
                f"[Internal context notice: {omitted} earlier message(s) in this thread were "
                "omitted to stay within the model's context window.]"
            ),
        }
        return [system_msg, notice, *kept]
    return [system_msg, *kept]


def describe_failed_action(action: dict[str, Any]) -> str:
    """The message that tells J.A.R.V.I.S. an approved action failed (sent as the user)."""
    args = json.dumps(action.get("arguments") or {}, ensure_ascii=False)
    if len(args) > 1500:
        args = args[:1500] + "...[truncated]"
    error = str(action.get("error") or (action.get("result") or {}).get("error") or "unknown error")
    return (
        "[Automatic notice: the action you proposed failed after I approved it, so nothing was done.]\n"
        f"Action: {action.get('summary') or action.get('tool_name')}\n"
        f"Tool: {action.get('tool_name')}\n"
        f"Arguments: {args}\n"
        f"Error: {error}\n"
        "Work out why. If a corrected call would work, make it now (I'll approve it if needed); "
        "otherwise tell me plainly what went wrong and what you need from me."
    )


def _retry_target(
    messages: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any] | None] | None:
    """The user message a retry re-runs, and the stopped reply to drop (None if it got none).

    Only the thread's last exchange can be retried, and only if it never got a full answer.
    """
    if not messages:
        return None
    tail = messages[-1]
    if tail["role"] == "user":
        return tail, None
    if (
        tail["role"] == "assistant"
        and (tail.get("meta") or {}).get("aborted")
        and len(messages) >= 2
        and messages[-2]["role"] == "user"
    ):
        return messages[-2], tail
    return None


def _build_api_messages(
    system_prompt: str,
    history: list[dict[str, Any]],
    model_supports_vision: bool,
    *,
    memory_summary: str = "",
    chat_mode: str = "act",
    confirm_before_action: bool = False,
    slot_context: int = 65536,
    max_image_turns: int = _MAX_IMAGE_TURNS_KEPT,
) -> list[dict[str, Any]]:
    system_msg: dict[str, Any] = {"role": "system", "content": system_prompt}
    convo: list[dict[str, Any]] = []
    seen_sessions: dict[str, str] = {}

    # Identify which user messages with images are recent enough to keep full base64 payloads
    image_turn_indices = [
        idx
        for idx, msg in enumerate(history)
        if msg.get("role") == "user" and (msg.get("images") or [])
    ]
    keep_image_indices = set(image_turn_indices[-max(0, max_image_turns):]) if max_image_turns > 0 else set()

    for idx, msg in enumerate(history):
        role = msg["role"]
        if role not in ("user", "assistant"):
            continue
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                res = tc.get("result") or {}
                sid = res.get("session_id")
                if sid:
                    proj = str(res.get("project_dir") or res.get("title") or "")
                    proj_name = Path(proj).name if proj else ""
                    tgt = str(res.get("target") or "")
                    mid = str(res.get("model_id") or "")
                    tag_bits = [b for b in (proj_name, tgt or mid) if b]
                    seen_sessions[str(sid)] = ", ".join(tag_bits)
            meta_sid = (msg.get("meta") or {}).get("session_id")
            if meta_sid:
                proj = str((msg.get("meta") or {}).get("project") or "")
                seen_sessions[str(meta_sid)] = proj
        images = msg.get("images") or []
        if role == "user" and images and model_supports_vision and idx in keep_image_indices:
            parts: list[dict[str, Any]] = []
            if msg.get("content"):
                parts.append({"type": "text", "text": msg["content"]})
            for data_url in images:
                parts.append({"type": "image_url", "image_url": {"url": data_url}})
            convo.append({"role": "user", "content": parts})
        elif role == "user" and images:
            text_body = str(msg.get("content") or "")
            img_note = f"[{len(images)} earlier attached image(s) omitted]"
            convo.append({"role": "user", "content": f"{text_body}\n{img_note}".strip()})
        else:
            convo.append({"role": role, "content": msg.get("content", "")})

    messages = _trim_conversation_messages(system_msg, convo, slot_context=slot_context)

    # Attach request facts (date/time, mode) and session IDs ONLY to the latest user turn
    # (never system prompt, keeping KV prefix cache hot; never assistant turns, so the
    # model never echoes bracketed tags in its replies). Live machine state (targets,
    # loaded models, missions, session status) is deliberately absent: it goes stale, so
    # the model reads it through tools instead.
    if messages and messages[-1]["role"] == "user":
        now_local = datetime.now().astimezone()
        ctx_parts = [f"current local date/time: {now_local.strftime('%A, %Y-%m-%d %H:%M %Z')}"]
        ctx_parts.append(f"interaction mode: {chat_mode}")
        ctx_parts.append(f"confirm before action: {'on' if confirm_before_action else 'off'}")
        if seen_sessions:
            recent = list(seen_sessions.items())[-3:]
            summary = ", ".join(f"{sid} ({proj})" if proj else sid for sid, proj in recent)
            ctx_parts.append(
                f"coding sessions mentioned in this thread (status unknown; check with "
                f"inspect_coding_session or list_coding_sessions): {summary}"
            )
        hint = f"\n[Internal context — do not echo in reply: {'; '.join(ctx_parts)}]"
        if memory_summary:
            hint += f"\n[Saved user/project memories — apply silently when relevant:\n{memory_summary}]"
        if chat_mode == "plan":
            hint += (
                "\n[Mode: PLAN (read-only discussion & planning). You only have read-only inspection tools "
                "and propose_plan. Explore the codebase with list_project_files/search_project_code/"
                "read_project_file as needed, present thorough ideas, trade-offs, and 1–2 clarifying "
                "questions, and use propose_plan for structured plans. Do not claim to have executed edits.]"
            )
        if chat_mode != "plan":
            hint += (
                "\n[When you say you are doing something (opening a coding session, starting a mission, "
                "sending, merging...), call its tool in this same reply. If you want the user's go-ahead "
                "first, ask a question instead of announcing it as happening.]"
            )
        if chat_mode != "plan" and confirm_before_action:
            hint += (
                "\n[Mode: ACT with Always Confirm ON. If the user is just brainstorming or asks you to "
                "get back to them with ideas, discuss and inspect read-only sources without calling action "
                "tools. When an action is requested, calling an action tool will queue it for user approval "
                "first rather than running immediately.]"
            )
        last_content = messages[-1]["content"]
        if isinstance(last_content, str):
            messages[-1]["content"] = last_content + hint
        elif isinstance(last_content, list):
            messages[-1]["content"] = [*last_content, {"type": "text", "text": hint}]
    return messages


async def stream_chat_turn(
    *,
    config: ServerConfig,
    db: JarvisDB,
    tools_runtime: ToolRuntime,
    telemetry: TelemetryCollector,
    thread_id: str,
    user_text: str,
    model_id: str | None = None,
    mode: str | None = None,
    reasoning_effort: str | None = None,
    confirm_before_action: bool | None = None,
    images: list[str] | None = None,
    enable_tools: bool = True,
    spoken: bool = False,
    retry: bool = False,
    follow_up_action_id: str | None = None,
    publish: Any | None = None,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
) -> AsyncIterator[str]:
    """Persist user message, stream llama-swap + tool execution as SSE, persist assistant reply."""
    thread = db.get_thread(thread_id)
    if not thread:
        yield _sse("error", {"message": f"Thread {thread_id} not found"})
        return

    settings = db.get_settings()
    timeline = TurnTimeline(time.monotonic())

    def _status(payload: dict[str, Any]) -> str:
        timeline.note(payload)
        return _sse("status", payload)

    chosen_model = model_id or thread["model_id"] or str(settings["default_model"])
    raw_mode = (mode or thread.get("mode") or str(settings.get("default_chat_mode") or "act")).strip().lower()
    chat_mode = raw_mode if raw_mode in ("plan", "act") else "act"
    require_confirm = (
        bool(confirm_before_action)
        if confirm_before_action is not None
        else bool(settings.get("confirm_before_action", True))
    )
    if chosen_model != thread["model_id"] or chat_mode != (thread.get("mode") or "act"):
        db.update_thread(thread_id, model_id=chosen_model, mode=chat_mode)

    # Auto-title thread on first user message
    existing_msgs = db.list_messages(thread_id)
    if not existing_msgs and thread["title"] in ("New Session", ""):
        short_title = user_text.strip().splitlines()[0][:52] or "New Session"
        db.update_thread(thread_id, title=short_title)
        title_evt = {"id": thread_id, "title": short_title, "model_id": chosen_model}
        yield _sse("thread_updated", title_evt)
        if publish:
            publish("thread_updated", title_evt)

    follow_up = db.get_pending_action(follow_up_action_id) if follow_up_action_id else None
    if follow_up and (follow_up.get("thread_id") != thread_id or follow_up.get("status") != "failed"):
        follow_up = None
    retry_of = _retry_target(existing_msgs) if retry else None
    if follow_up:
        # An action the user approved failed: tell J.A.R.V.I.S. so he can fix it or explain.
        user_text = describe_failed_action(follow_up)
        user_msg = db.add_message(
            thread_id, "user", user_text,
            meta={"kind": "action_followup", "action_id": follow_up["id"]},
        )
        yield _sse("user_message", user_msg)
        if publish:
            publish("message_added", {"thread_id": thread_id, "message": user_msg})
    elif retry_of:
        # Run the last user message again: drop the stopped reply it got, if any.
        user_msg, stale_reply = retry_of
        if stale_reply:
            db.delete_message(stale_reply["id"])
            if publish:
                publish("message_deleted", {"thread_id": thread_id, "message_id": stale_reply["id"]})
        user_text = str(user_msg.get("content") or "")
        images = list(user_msg.get("images") or [])
    else:
        user_msg = db.add_message(thread_id, "user", user_text, images=images or [])
        yield _sse("user_message", user_msg)
        if publish:
            publish("message_added", {"thread_id": thread_id, "message": user_msg})
    wait_limit_s = max(0.0, float(settings.get("chat_wait_limit_minutes") or 0) * 60.0)
    auto_approved = {str(t) for t in (settings.get("auto_approve_tools") or []) if isinstance(t, str)}

    _, registry_models = telemetry.load_registry_models()
    model_meta = next((m for m in registry_models if m["id"] == chosen_model), None)
    supports_vision = bool(model_meta and model_meta.get("vision"))
    supports_tools = bool((not model_meta or model_meta.get("tools")) and enable_tools)
    slot_context = int(model_meta["slot_context"]) if model_meta else 65536

    # Check whether the model is already resident so HUD can show a clear cold-load state
    snap = await asyncio.to_thread(telemetry.snapshot, include_services=False)
    if chosen_model not in snap["loaded_models"]:
        yield _status({
            "phase": "loading_model",
            "model_id": chosen_model,
            "message": f"Initializing {chosen_model} on {model_meta['device'] if model_meta else 'GPU'}...",
        })

    history = [
        m for m in db.list_messages(thread_id)
        # A turn the server stopped before any output is a notice for the user, not context.
        if not ((m.get("meta") or {}).get("stop_reason") and not m.get("content") and not m.get("tool_calls"))
    ]
    memories = db.list_memories(limit=15)
    mem_lines: list[str] = []
    mem_chars = 0
    for mem in memories:
        proj_suffix = f"/{mem['project']}" if mem.get("project") else ""
        prefix = f"[{mem['category']}{proj_suffix}] "
        key_part = f"{mem['key']}: " if mem.get("key") else ""
        line = f"- {prefix}{key_part}{mem['content']}"
        if mem_chars + len(line) > 1200:
            break
        mem_lines.append(line)
        mem_chars += len(line)

    resolved_kwargs, resolved_effort = resolve_reasoning_kwargs(
        chosen_model,
        reasoning_effort or str(settings.get("reasoning_effort") or "auto"),
        chat_mode=chat_mode,
        spoken=spoken,
        user_text=user_text,
    )

    api_messages = _build_api_messages(
        str(settings["system_prompt"]),
        history,
        supports_vision,
        memory_summary="\n".join(mem_lines),
        chat_mode=chat_mode,
        confirm_before_action=require_confirm,
        slot_context=slot_context,
    )
    # Keep the system prefix immutable so llama-server's KV cache stays hot across typed & spoken turns
    if api_messages and api_messages[-1]["role"] == "user":
        last_content = api_messages[-1]["content"]
        if spoken:
            cue = (
                "\n[Voice turn (Plan mode): lead with a crisp 2-3 sentence spoken summary and "
                "1-2 clarifying questions; put detailed structured steps in text.]"
                if chat_mode == "plan"
                else "\n[Voice turn: reply in 1-3 natural spoken sentences, short opening clause, no lists.]"
            )
        else:
            cue = (
                "\n[Typed turn: match depth to the question — give thorough technical analysis, "
                "concrete trade-offs, and clear structure where helpful, leading with a concise "
                "opening sentence.]"
            )
        if isinstance(last_content, str):
            api_messages[-1]["content"] = last_content + cue
    tool_schemas = (
        await tools_runtime.all_tool_schemas(
            include_mcpo=True,
            read_only_only=(chat_mode == "plan"),
        )
        if supports_tools
        else []
    )

    all_reasoning: list[str] = []
    all_content: list[str] = []
    recorded_tools: list[dict[str, Any]] = []
    seen_tool_calls: set[str] = set()
    total_prompt_tokens = 0
    total_completion_tokens = 0
    last_tps: float | None = None
    last_prefill_tps: float | None = None
    turn_started = time.monotonic()
    aborted = False
    # Set when the server ends the turn itself (waited or stalled too long): shown to the user.
    stop_reason = ""

    async def _client_gone() -> bool:
        if is_disconnected is None:
            return False
        try:
            return bool(await is_disconnected())
        except Exception:
            return False

    try:
        timeout = httpx.Timeout(900.0, connect=10.0)
        async with httpx.AsyncClient(base_url=config.swap_base_url, timeout=timeout) as client:
            # Allow up to MAX_TOOL_ROUNDS of tool calls, plus 1 final tool-free synthesis round
            # so hitting the tool limit NEVER leaves the user with an empty assistant reply.
            for round_idx in range(MAX_TOOL_ROUNDS + 1):
                if await _client_gone():
                    aborted = True
                    break
                allow_tools = bool(tool_schemas) and round_idx < MAX_TOOL_ROUNDS
                if not allow_tools and recorded_tools and not "".join(all_content).strip():
                    api_messages.append({
                        "role": "user",
                        "content": (
                            "[Internal: tool limit reached. Give your concise final answer now "
                            "using the tool results already gathered above.]"
                        ),
                    })
                payload: dict[str, Any] = {
                    "model": chosen_model,
                    "messages": api_messages,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
                if resolved_kwargs:
                    payload["chat_template_kwargs"] = resolved_kwargs
                if allow_tools:
                    payload["tools"] = tool_schemas
                    payload["tool_choice"] = "auto"
                if str((model_meta or {}).get("engine") or "llama.cpp") == "llama.cpp":
                    # Prompt-reading progress chunks (and an early 0% chunk once a slot starts).
                    payload["return_progress"] = True

                dsml = ""
                finish_reason = None
                deepseek = chosen_model == "deepseek-v41-flash-1214"
                round_content: list[str] = []
                round_reasoning: list[str] = []
                pending_tool_calls: dict[int, dict[str, Any]] = {}
                first_token_at: float | None = None
                round_tokens = 0

                async with contextlib.AsyncExitStack() as stack:
                    await stack.enter_async_context(LLM_INFLIGHT.track_async(chosen_model))
                    stream_cm = client.stream("POST", "/v1/chat/completions", json=payload)
                    # Headers arrive only once llama-swap has the model loaded and a llama.cpp
                    # slot starts on this request: until then, say what it's waiting on.
                    opening = asyncio.ensure_future(stream_cm.__aenter__())
                    wait_started = time.monotonic()
                    last_wait_status = ""
                    while True:
                        done, _ = await asyncio.wait({opening}, timeout=_WAIT_POLL_S)
                        if done:
                            break
                        if await _client_gone():
                            opening.cancel()
                            aborted = True
                            break
                        waited_s = time.monotonic() - wait_started
                        if wait_limit_s and waited_s >= wait_limit_s:
                            opening.cancel()
                            aborted = True
                            stop_reason = (
                                f"Stopped after waiting {fmt_duration(waited_s)} for {chosen_model}. "
                                f"Last status: {last_wait_status or 'no response from llama-swap'} "
                                "Retry when it's free, or pick another model. (Limit: Settings > "
                                "Models, \"Give up waiting for a model after\".)"
                            )
                            break
                        probe = await probe_wait_state(
                            client, chosen_model, is_peer=bool((model_meta or {}).get("peer")),
                        )
                        own = max(0, LLM_INFLIGHT.snapshot().get(chosen_model, 0) - 1)
                        status = describe_wait(
                            chosen_model, probe, waited_s=time.monotonic() - wait_started,
                            own_other_requests=own,
                        )
                        if status["message"] != last_wait_status:
                            last_wait_status = status["message"]
                            yield _status({**status, "model_id": chosen_model, "round": round_idx})
                    if aborted:
                        break
                    resp = opening.result()
                    stack.push_async_exit(stream_cm.__aexit__)
                    if resp.status_code != 200:
                        err_body = (await resp.aread()).decode("utf-8", "replace")[:400]
                        yield _sse("error", {"message": f"llama-swap HTTP {resp.status_code}: {err_body}"})
                        return

                    yield _status({"phase": "streaming", "model_id": chosen_model, "round": round_idx})

                    chunk_count = 0
                    lines = resp.aiter_lines().__aiter__()
                    last_visible = time.monotonic()
                    last_notice = 0.0
                    last_status_at = 0.0
                    reasoning_tokens = 0
                    tool_call_tokens = 0
                    thinking_started: float | None = None
                    next_line: asyncio.Task[str] | None = None
                    while True:
                        # Wait for the next line without cancelling the read, so a silent
                        # stretch can be reported while generation continues.
                        if next_line is None:
                            next_line = asyncio.ensure_future(lines.__anext__())
                        done, _ = await asyncio.wait({next_line}, timeout=_SILENT_POLL_S)
                        if not done:
                            now = time.monotonic()
                            silent_s = now - last_visible
                            if silent_s >= _SILENT_NOTICE_AFTER_S and now - last_notice >= 2 * _SILENT_POLL_S:
                                last_notice = now
                                yield _status({
                                    "phase": "silent",
                                    "model_id": chosen_model,
                                    "message": (
                                        f"No output for {int(silent_s)} s after the model started: "
                                        "llama.cpp may be stalled. Stop to cancel and retry."
                                    ),
                                })
                            if await _client_gone():
                                next_line.cancel()
                                aborted = True
                                break
                            if silent_s >= _STALL_LIMIT_S:
                                next_line.cancel()
                                aborted = True
                                stop_reason = (
                                    f"Stopped: {chosen_model} started on this turn but produced nothing "
                                    f"for {fmt_duration(silent_s)}, so llama.cpp looks stalled. Retry; "
                                    "if it happens again, restart the model from the Systems tab."
                                )
                                break
                            continue
                        task_done, next_line = next_line, None
                        try:
                            raw_line = task_done.result()
                        except StopAsyncIteration:
                            break
                        chunk_count += 1
                        if chunk_count % 16 == 0 and await _client_gone():
                            aborted = True
                            break
                        if not raw_line.startswith("data:"):
                            continue
                        data_str = raw_line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            chunk = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        usage = chunk.get("usage")
                        if isinstance(usage, dict):
                            total_prompt_tokens = int(usage.get("prompt_tokens") or total_prompt_tokens)
                            total_completion_tokens += int(usage.get("completion_tokens") or 0)

                        timings = chunk.get("timings")
                        if isinstance(timings, dict):
                            if timings.get("predicted_per_second"):
                                last_tps = round(float(timings["predicted_per_second"]), 1)
                            if timings.get("prompt_per_second"):
                                last_prefill_tps = round(float(timings["prompt_per_second"]), 1)

                        progress = chunk.get("prompt_progress")
                        if isinstance(progress, dict):
                            # Reading the prompt counts as activity, not silence.
                            last_visible = time.monotonic()
                            status = describe_progress(progress)
                            now = time.monotonic()
                            prog = (status or {}).get("progress") or {}
                            finished = bool(prog) and prog["done"] >= prog["total"]
                            if status and (finished or now - last_status_at >= _STATUS_EVERY_S):
                                last_status_at = now
                                yield _status({**status, "model_id": chosen_model, "round": round_idx})

                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        finish_reason = choices[0].get("finish_reason") or finish_reason
                        delta = choices[0].get("delta") or {}

                        # Reasoning stream: llama.cpp uses reasoning_content; vLLM uses reasoning
                        r_chunk = delta.get("reasoning_content") or delta.get("reasoning")
                        if r_chunk:
                            if first_token_at is None:
                                first_token_at = time.monotonic()
                            round_tokens += 1
                            last_visible = time.monotonic()
                            round_reasoning.append(r_chunk)
                            all_reasoning.append(r_chunk)
                            yield _sse("reasoning_delta", {"delta": r_chunk})
                            reasoning_tokens += 1
                            now = time.monotonic()
                            if thinking_started is None:
                                thinking_started = now
                            if now - last_status_at >= _STATUS_EVERY_S:
                                last_status_at = now
                                yield _status({
                                    **describe_thinking(reasoning_tokens, now - thinking_started),
                                    "model_id": chosen_model, "round": round_idx,
                                })

                        c_chunk = delta.get("content")
                        if c_chunk and deepseek:
                            last_visible = time.monotonic()
                            c_chunk, dsml = stream_prefix(dsml + c_chunk)
                        if c_chunk:
                            if first_token_at is None:
                                first_token_at = time.monotonic()
                            round_tokens += 1
                            last_visible = time.monotonic()
                            if not round_content:
                                # The answer itself is visible now; clear the status line.
                                yield _status({
                                    "phase": "writing", "message": "", "model_id": chosen_model,
                                    "round": round_idx,
                                })
                            round_content.append(c_chunk)
                            all_content.append(c_chunk)
                            yield _sse("content_delta", {"delta": c_chunk})

                        if last_notice and last_visible > last_notice:
                            # Visible output resumed: clear the "silent" notice
                            last_notice = 0.0
                            yield _sse(
                                "status", {"phase": "streaming", "model_id": chosen_model, "message": ""}
                            )

                        tc_deltas = delta.get("tool_calls")
                        if isinstance(tc_deltas, list):
                            for tc in tc_deltas:
                                idx = int(tc.get("index", 0))
                                slot = pending_tool_calls.setdefault(
                                    idx,
                                    {"id": f"call_{round_idx}_{idx}", "name": "", "arguments": ""},
                                )
                                if tc.get("id"):
                                    slot["id"] = tc["id"]
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    slot["name"] += fn["name"]
                                if fn.get("arguments"):
                                    slot["arguments"] += fn["arguments"]
                                # Tool-call arguments are output too: not a silence.
                                tool_call_tokens += 1
                                last_visible = time.monotonic()
                                now = time.monotonic()
                                if now - last_status_at >= _STATUS_EVERY_S:
                                    last_status_at = now
                                    yield _status({
                                        **describe_tool_writing(slot["name"], tool_call_tokens),
                                        "model_id": chosen_model, "round": round_idx,
                                    })

                if last_tps is None and first_token_at is not None and round_tokens > 3:
                    dt = max(0.05, time.monotonic() - first_token_at)
                    last_tps = round(round_tokens / dt, 1)

                if dsml and not aborted:
                    # A native call takes precedence. Never infer a write from generated prose.
                    suffix = dsml
                    if dsml.startswith("<｜DSML｜") and "```" not in "".join(round_content):
                        sid = dsml_inspection(dsml)
                        offered = {schema["function"]["name"] for schema in tool_schemas}
                        record = db.get_coding_session(sid) if sid else None
                        if pending_tool_calls:
                            suffix = ""
                        elif (
                            allow_tools and "inspect_coding_session" in offered
                            and finish_reason in ("stop", "tool_calls")
                            and record and record.get("thread_id") == thread_id
                            and "<｜DSML｜" not in user_text
                        ):
                            pending_tool_calls[0] = {
                                "id": f"inspect_{round_idx}", "name": "inspect_coding_session",
                                "arguments": json.dumps({"session_id": sid}),
                            }
                            suffix = ""
                        else:
                            suffix = "\n[DeepSeek returned an unrecognized tool request. It did not run.]"
                    if suffix:
                        round_content.append(suffix)
                        all_content.append(suffix)
                        yield _sse("content_delta", {"delta": suffix})

                if aborted or not pending_tool_calls or not allow_tools:
                    break

                # Execute requested tools and loop back for the model's synthesis
                ordered_calls = [pending_tool_calls[i] for i in sorted(pending_tool_calls)]
                api_messages.append({
                    "role": "assistant",
                    "content": "".join(round_content) or None,
                    "tool_calls": [
                        {
                            "id": c["id"],
                            "type": "function",
                            "function": {"name": c["name"], "arguments": c["arguments"] or "{}"},
                        }
                        for c in ordered_calls
                    ],
                })

                for call in ordered_calls:
                    bad_json: str | None = None
                    try:
                        parsed_args = json.loads(call["arguments"]) if call["arguments"].strip() else {}
                    except json.JSONDecodeError as exc:
                        parsed_args = {}
                        bad_json = (
                            f"Your arguments for {call['name']} were not valid JSON ({exc.msg} at "
                            f"character {exc.pos}), so nothing ran. Call it again with valid JSON; "
                            "escape quotes and newlines inside strings."
                        )
                    if not isinstance(parsed_args, dict):
                        parsed_args = {}
                        bad_json = f"Arguments for {call['name']} must be a JSON object; nothing ran."
                    parsed_args, ignored_args = split_unknown_arguments(
                        call["name"], normalize_arguments(call["name"], parsed_args),
                    )
                    arg_problem = bad_json or check_arguments(call["name"], parsed_args)

                    yield _sse("tool_call", {
                        "id": call["id"],
                        "name": call["name"],
                        "arguments": parsed_args,
                    })

                    args_key = json.dumps(parsed_args, sort_keys=True, ensure_ascii=False)
                    dedup_key = f"{call['name']}:{args_key}"
                    if arg_problem:
                        # Not run and not queued for approval: tell the model so it retries now.
                        result = {"ok": False, "error": arg_problem}
                    elif dedup_key in seen_tool_calls:
                        result: dict[str, Any] = {
                            "note": (
                                "Duplicate tool call skipped — this exact call already ran in this turn. "
                                "Synthesize your final answer from the results above."
                            ),
                        }
                    elif chat_mode == "plan" and not is_read_only_tool(call["name"]):
                        seen_tool_calls.add(dedup_key)
                        result = {
                            "ok": False,
                            "blocked_by_plan_mode": True,
                            "error": (
                                f"Tool '{call['name']}' is blocked in Plan mode. Stay read-only and use "
                                "`propose_plan` (with an optional `recommended_action`) so the user can "
                                "review and approve before executing."
                            ),
                        }
                    elif (
                        require_confirm
                        and not is_read_only_tool(call["name"])
                        and call["name"] not in auto_approved
                    ):
                        seen_tool_calls.add(dedup_key)
                        action = db.create_pending_action(
                            thread_id=thread_id,
                            tool_name=call["name"],
                            arguments=parsed_args,
                            summary=describe_action(call["name"], parsed_args),
                        )
                        if publish:
                            publish("action_proposed", {"action": action})
                        result = {
                            "ok": True,
                            "status": "awaiting_confirmation",
                            "awaiting_confirmation": True,
                            "action_id": action["id"],
                            "tool": call["name"],
                            "summary": action["summary"],
                            "note": (
                                "Always Confirm is enabled, so this action has NOT run yet. "
                                "Briefly tell the user what you queued and ask them to click Approve "
                                "in the HUD or tell you how to adjust it."
                            ),
                            "_ui_event": {"type": "action_proposed", "action": action},
                        }
                    else:
                        seen_tool_calls.add(dedup_key)
                        yield _status({**describe_tool(call["name"]), "model_id": chosen_model})
                        result = await tools_runtime.execute(call["name"], parsed_args, thread_id=thread_id)
                    if ignored_args and not arg_problem and isinstance(result, dict):
                        result["ignored_arguments"] = ignored_args
                        result["argument_note"] = describe_ignored_arguments(call["name"], ignored_args)
                    ui_event = result.pop("_ui_event", None) if isinstance(result, dict) else None

                    tool_record = {
                        "id": call["id"],
                        "name": call["name"],
                        "arguments": parsed_args,
                        "result": result,
                    }
                    recorded_tools.append(tool_record)
                    yield _sse("tool_result", tool_record)

                    if ui_event:
                        yield _sse("ui_event", ui_event)

                    serialized = json.dumps(result, ensure_ascii=False)
                    if len(serialized) > _MAX_TOOL_RESULT_CHARS:
                        serialized = serialized[:_MAX_TOOL_RESULT_CHARS] + "...[truncated]"
                    api_messages.append({
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": serialized,
                    })

        if aborted:
            partial_text = "".join(all_content).strip()
            if partial_text or recorded_tools or stop_reason:
                meta: dict[str, Any] = {
                    "model_id": chosen_model,
                    "aborted": True,
                    "elapsed_s": round(time.monotonic() - turn_started, 2),
                }
                if stop_reason:
                    meta["stop_reason"] = stop_reason
                meta["timeline"] = timeline.finish("stopped", stop_reason or "You stopped this turn.")
                assistant_msg = db.add_message(
                    thread_id,
                    "assistant",
                    partial_text or ("" if stop_reason else "[Response stopped before completion.]"),
                    reasoning="".join(all_reasoning),
                    tool_calls=recorded_tools,
                    meta=meta,
                )
                if stop_reason:
                    yield _sse(
                        "stopped", {"reason": stop_reason, "message": assistant_msg, "retryable": True},
                    )
                if publish:
                    publish("message_added", {"thread_id": thread_id, "message": assistant_msg})
            return

        elapsed_s = round(time.monotonic() - turn_started, 2)
        metrics = {
            "model_id": chosen_model,
            "reasoning_effort": resolved_effort,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "slot_context": slot_context,
            "context_pct": round(100.0 * total_prompt_tokens / max(1, slot_context), 1),
            "tokens_per_sec": last_tps,
            "prefill_tps": last_prefill_tps,
            "elapsed_s": elapsed_s,
        }

        final_text = "".join(all_content).strip()
        if not final_text and recorded_tools:
            final_text = (
                "I completed the tool lookups above, sir, "
                "but received no summary back from the model."
            )
            yield _sse("content_delta", {"delta": final_text})

        extra_meta: dict[str, Any] = {}
        acted = any(not is_read_only_tool(str(t.get("name") or "")) for t in recorded_tools)
        if chat_mode == "act" and tool_schemas and not acted:
            announced = detect_unfulfilled_action(final_text)
            if announced:
                # He said he'd do it but called no tool: offer to make him do it.
                extra_meta["announced_action"] = announced
        assistant_msg = db.add_message(
            thread_id,
            "assistant",
            final_text,
            reasoning="".join(all_reasoning),
            tool_calls=recorded_tools,
            meta={
                **metrics, **extra_meta,
                "timeline": timeline.finish("done", f"Answered in {fmt_duration(elapsed_s)}."),
            },
        )
        yield _sse("metrics", metrics)
        yield _sse("done", {"message": assistant_msg, "metrics": metrics})
        if publish:
            publish("message_added", {"thread_id": thread_id, "message": assistant_msg})
    except asyncio.CancelledError:
        partial_text = "".join(all_content).strip()
        if partial_text or recorded_tools:
            assistant_msg = db.add_message(
                thread_id,
                "assistant",
                partial_text or "[Response cancelled.]",
                reasoning="".join(all_reasoning),
                tool_calls=recorded_tools,
                meta={
                    "model_id": chosen_model,
                    "aborted": True,
                    "elapsed_s": round(time.monotonic() - turn_started, 2),
                },
            )
            if publish:
                publish("message_added", {"thread_id": thread_id, "message": assistant_msg})
        raise
    except httpx.HTTPError as exc:
        logger.warning("llama-swap stream error on thread %s: %s", thread_id, exc)
        yield _sse("error", {"message": f"Backend connection error: {exc}"})
    except Exception as exc:
        logger.exception("Unexpected error during chat stream on thread %s", thread_id)
        yield _sse("error", {"message": f"Unexpected server error ({type(exc).__name__}): {exc}"})
