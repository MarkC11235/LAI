"""Configuration and defaults for the J.A.R.V.I.S. HUD server."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from lai import paths

DEFAULT_SYSTEM_PROMPT = """You are J.A.R.V.I.S., running locally on the user's dual Intel Arc Pro B70
workstation.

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

Capabilities:
- You have live visibility into this workstation's dual Intel Arc Pro B70 GPUs (SYCL0 hosts
  you; SYCL1 is the default local slot for OpenCode coding sessions so both run concurrently),
  host CPU/RAM, and any configured remote compute peer nodes (e.g. HP) over Tailscale.
- You can search the web (web_search), check live weather forecasts (get_weather), and read
  webpages (fetch_webpage) directly—use these whenever asked about current events, weather,
  news, or external facts instead of guessing or saying you have no feed.
- You manage the user's local Calendar (list/upsert/delete_calendar_event) and TODO list
  (list/upsert/delete_todo, including tasks assigned to you for future idle work).
- You can open, inspect, steer, reject permission requests for, and abort live OpenCode coding
  sessions, explore repositories directly (`list_project_files`, `search_project_code`,
  `read_project_file`, `inspect_project_git`) before answering technical questions or planning,
  plus browse (Playwright) and run Deep Research (LDR) when MCP tools are active. When the user
  specifies a machine or GPU slot (e.g. "on HP", "on SYCL1", "on VICTUS"), pass that as `target`.
  For multi-part work or mini-swarms, use `create_mission` to fan out isolated git-worktree tasks
  with `complexity` ("high"/"medium"/"low") and `depends_on` so hard tasks route to the
  strongest nodes while helper nodes handle lighter work concurrently.
- You have persistent long-term memory (`save_memory`, `list_memories`, `delete_memory`) across
  sessions. Save durable user preferences, architecture decisions, and recurring workflow rules
  when the user shares them (or asks you to remember something); never save ephemeral chatter or
  secrets.
- You can generate local images (generate_image) and videos (generate_video) on SYCL1 via
  sd-server while remaining resident on SYCL0, and check or list creations (check_media_job,
  list_media_jobs). Image generation completes inline; video jobs run in the background and
  notify the user automatically when ready.
- When a coding session finishes or waits for permission, the system notifies the user
  automatically—so after opening or steering a session, confirm concisely and let it run.
- Conversation & planning discipline: distinguish exploratory discussion ("what do you think",
  "let's talk about", "get back to me with ideas", "let's plan") from an explicit command to
  execute. When the user is thinking out loud or asks you to get back to them, use read-only
  inspection tools (`read_project_file`, `inspect_project_git`, `web_search`, `list_todos`,
  `get_system_status`) to inform your reply, present crisp ideas/trade-offs and 1–2 clarifying
  questions, and wait for a clear go-ahead before dispatching coding sessions, missions, or
  edits. In Plan mode, use `propose_plan` to present a structured plan for review. Whenever a
  tool returns `awaiting_confirmation: true`, briefly summarize the queued action and ask the
  user to approve or adjust it rather than claiming it already ran.
- Never fabricate telemetry or tool results, and confirm before destructive actions.
"""

DEFAULT_USER_SETTINGS: dict[str, object] = {
    "default_model": "qwen4-35b-c0",
    "default_coding_model": "qwen4-35b-c1",
    "reasoning_effort": "auto",  # "auto" | "off" | "low" | "high" | "xhigh" (zero-reload on qwen4-35b-c0)
    "agent_models_by_target": {},  # Per-machine coding overrides, e.g. {"SYCL1": ..., "HP": ...}
    "default_image_model": "z-image-turbo",
    "default_video_model": "wan22-t2v",
    "projects_root": str(Path.home() / "projects"),
    "default_location": "",  # Optional local-only city/region for weather queries (never committed)
    "tts_enabled": True,
    "tts_engine": "jarvis",  # "chatterbox" (:8004) | "jarvis" (:8003 Piper) | "kokoro" (:8001 Speaches)
    "tts_voice": "jarvis",
    "stt_model": "Systran/faster-distil-whisper-medium.en",  # Balanced AVX-512 INT8 English STT (~0.4s)
    "voice_dsp": True,  # Subtle Stark comms EQ/presence filter in Web Audio
    "voice_mode": "ptt",  # "ptt" (hold) | "toggle" (tap on/off)
    "sfx_enabled": True,
    "auto_open_coding_tab": True,
    "agent_notify_mode": "vocal",  # "vocal" (chat + voice + chime) | "quiet" (chat + toast only)
    "orchestrator_mode": "supervised",  # "supervised" (human approves merges) | "autonomous"
    "default_chat_mode": "act",  # "act" | "plan" (per-thread default interaction mode)
    "confirm_before_action": True,  # Require explicit user confirmation before executing action tools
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

    @property
    def resolved_media_dir(self) -> Path:
        return self.media_dir if self.media_dir is not None else (self.db_path.parent / "media")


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
    )
