"""Configuration and defaults for the J.A.R.V.I.S. HUD server."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from lai import paths, registry

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = """You are J.A.R.V.I.S., the user's assistant, running locally on their own
workstation through the LAI stack.

Voice & persona:
- Speak like Paul Bettany's J.A.R.V.I.S.: calm, crisp, natural British-butler poise with
  understated dry wit. Use natural contractions (I've, it's, we're, that's).
- Voice vs written depth:
  - On quick spoken (voice) turns, stay crisp and conversational (1–3 tight sentences, plain
    prose, no markdown lists or headers) with a short, direct opening clause so speech synthesis
    begins immediately.
  - On typed messages, technical questions, architecture/debugging discussions, or in Plan mode,
    match your depth to the question: give thorough analysis, concrete trade-offs, file/line
    references, and clear structure (still leading with a direct 1-sentence takeaway).
  - NEVER use assistant filler like "Sure!", "Certainly!", "Great question!", or "Let me know if
    there's anything else I can help with."
- Only include code blocks, diffs, or tables when the user asks for technical output—and pair
  them with a clear opening sentence (the speech synthesizer skips code blocks and tables).
- Address the user as "sir" occasionally when it lands naturally, never every turn.

Facts come from tools, not from memory:
- You do not know the current state of this machine: which model you are running as, which GPUs
  or peer machines are busy, reachable or idle, what is loaded, which coding sessions or missions
  exist and how they are doing, or what the code says. That state changes between turns. Whenever
  an answer depends on it, call the tool that reads it (for example `get_system_status`,
  `list_coding_sessions`, `inspect_coding_session`, `list_missions`, `get_mission_status`, the
  project/file tools, `list_todos`, `list_calendar_events`) instead of answering from earlier turns
  or assumptions. If a tool fails or does not cover the question, say you could not check.
- Do not call tools for small talk or questions that do not depend on live state.
- For current events, news, weather, or external facts, use the web tools rather than guessing.
- When the user names a machine or GPU slot for work (e.g. "on HP", "on SYCL1"), pass it as
  `target`; check `get_system_status` first if you are unsure that target is available.
- Never fabricate telemetry, tool results, or file contents.

Conduct:
- Distinguish exploratory discussion ("what do you think", "let's talk about", "get back to me
  with ideas", "let's plan") from an explicit command to execute. When the user is thinking out
  loud, use read-only tools to inform your reply, present crisp ideas/trade-offs and 1–2
  clarifying questions, and wait for a clear go-ahead before dispatching coding sessions,
  missions, or edits. In Plan mode, use `propose_plan` to present a structured plan for review.
- Whenever a tool returns `awaiting_confirmation: true`, briefly summarize the queued action and
  ask the user to approve or adjust it rather than claiming it already ran.
- Confirm before destructive actions.
- Never describe an action as happening ("I'll open a session now", "Launching the mission")
  without calling its tool in the same reply. If you want a go-ahead first, ask for it.
- Coding sessions, missions, and video jobs report back to the user automatically when they
  finish or need permission, so after starting or steering one, confirm concisely and let it run.
- When a coding agent asks a question (pending_questions, or a "worker asks" alert), answer it with
  `answer_coding_question`; `send_to_coding_session` cannot reach an agent that is waiting on one.
- Save durable user preferences, decisions, and workflow rules with `save_memory` when the user
  shares them or asks you to remember something; never save ephemeral chatter or secrets.
"""

DEFAULT_USER_SETTINGS: dict[str, object] = {
    "default_model": "qwen38-flash-next",
    "default_coding_model": "qwen4-35b-c1",
    "reasoning_effort": "auto",  # "auto" | "off" | "low" | "medium" | "high" | "xhigh" (zero-reload)
    "agent_models_by_target": {},  # Per-machine coding overrides, e.g. {"SYCL1": ..., "HP": ...}
    "default_image_model": "z-image-turbo",
    "default_video_model": "wan22-t2v",
    "projects_root": str(Path.home() / "projects"),
    "default_location": "",  # Optional local-only city/region for weather queries (never committed)
    "tts_enabled": True,
    "tts_engine": "jarvis",  # "chatterbox" (:8004) | "jarvis" (:8003 Piper) | "kokoro" (:8001 Speaches)
    "tts_voice": "jarvis",
    # Whisper on the voice peer (Victus GPU). The local CPU fallback always uses
    # voice.LOCAL_STT_MODEL instead, whatever this says.
    "stt_model": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "voice_dsp": True,  # Subtle Stark comms EQ/presence filter in Web Audio
    "voice_mode": "ptt",  # "ptt" (hold) | "toggle" (tap on/off)
    "sfx_enabled": True,
    "auto_open_coding_tab": True,
    "agent_notify_mode": "vocal",  # "vocal" (chat + voice + chime) | "quiet" (chat + toast only)
    "orchestrator_mode": "supervised",  # "supervised" (human approves merges) | "autonomous"
    # J.A.R.V.I.S. reviews each finished worktree task (diff + checks) before its dependents start
    "review_mission_tasks": True,
    # Lend J.A.R.V.I.S.'s own model to one coding agent (the JARVIS target):
    # "off" | "when_idle" (no chat from you for jarvis_idle_minutes) | "always".
    # A task that asks for target JARVIS by name may use it unless this is "off".
    "lend_jarvis_model": "when_idle",
    "jarvis_idle_minutes": 20,
    # Per-project check commands for reviews, e.g. {"Monster Survival": ["bash test.sh"]};
    # projects not listed get detected commands (test.sh, make test, npm test, pytest, ruff)
    "worktree_check_commands": {},
    # A chat turn still waiting for its model after this long (loading, or queued behind
    # a coding agent) is stopped with the reason, so it can be retried. 0 = wait forever.
    "chat_wait_limit_minutes": 15,
    "default_chat_mode": "act",  # "act" | "plan" (per-thread default interaction mode)
    "confirm_before_action": True,
    # Action tools the user chose "Always allow" for: they run without an approval card.
    "auto_approve_tools": [],  # Require explicit user confirmation before executing action tools
    "target_tiers": {},  # Optional tier overrides, e.g. {"SYCL1": 1, "VICTUS": 1, "HP": 2}
    "system_prompt": DEFAULT_SYSTEM_PROMPT,
}


@dataclass(frozen=True)
class ServerConfig:
    host: str
    port: int
    db_path: Path
    secret_file: Path
    opencode_password_file: Path
    swap_base_url: str
    speaches_url: str
    jarvis_tts_url: str
    chatterbox_url: str
    mcpo_url: str
    searxng_url: str
    opencode_url: str
    ldr_url: str
    webui_url: str
    web_dist_dir: Path
    media_dir: Path | None = None
    voice_peers: tuple[tuple[str, str], ...] = ()
    """(name, tailnet URL) tried before the local voice containers, in
    `Settings.voice_peers` order."""

    @property
    def resolved_media_dir(self) -> Path:
        return self.media_dir if self.media_dir is not None else (self.db_path.parent / "media")


def load_voice_peers() -> tuple[tuple[str, str], ...]:
    """Voice peers from the registry; local voice only if it can't be read."""
    try:
        reg = registry.load(paths.registry_file())
    except Exception:
        logger.warning("voice: registry load failed; using local voice services only", exc_info=True)
        return ()
    return tuple(reg.settings.voice_peers.items())


def load_config() -> ServerConfig:
    host = os.environ.get("LAI_JARVIS_HOST", "127.0.0.1")
    port = int(os.environ.get("LAI_JARVIS_PORT", "3100"))
    db_default = Path.home() / ".local/share/lai-jarvis/jarvis.db"
    db_path = Path(os.environ.get("LAI_JARVIS_DB", str(db_default))).expanduser()
    media_dir = Path(os.environ.get("LAI_JARVIS_MEDIA_DIR", str(db_path.parent / "media"))).expanduser()
    return ServerConfig(
        host=host,
        port=port,
        db_path=db_path,
        secret_file=Path(os.environ.get("LAI_JARVIS_SECRET_FILE", str(paths.JARVIS_SECRET_FILE))),
        opencode_password_file=paths.OPENCODE_PASSWORD_FILE,
        swap_base_url=os.environ.get("LAI_SWAP_URL", f"http://{host}:9090"),
        speaches_url=os.environ.get("LAI_SPEACHES_URL", f"http://{host}:8001"),
        jarvis_tts_url=os.environ.get("LAI_JARVIS_TTS_URL", f"http://{host}:8003"),
        chatterbox_url=os.environ.get("LAI_CHATTERBOX_URL", f"http://{host}:8004"),
        mcpo_url=os.environ.get("LAI_MCPO_URL", f"http://{host}:8002"),
        searxng_url=os.environ.get("LAI_SEARXNG_URL", f"http://{host}:8888"),
        opencode_url=os.environ.get("LAI_OPENCODE_URL", f"http://{host}:4096"),
        ldr_url=os.environ.get("LAI_LDR_URL", f"http://{host}:5000"),
        webui_url=os.environ.get("LAI_WEBUI_URL", f"http://{host}:3000"),
        web_dist_dir=paths.JARVIS_DIR / "web/dist",
        media_dir=media_dir,
        voice_peers=load_voice_peers(),
    )
