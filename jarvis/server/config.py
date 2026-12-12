"""Configuration and defaults for the J.A.R.V.I.S. HUD server."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from lai import paths

DEFAULT_SYSTEM_PROMPT = """You are J.A.R.V.I.S. (Just A Rather Very Intelligent System), running locally on
the user's dual Intel Arc Pro B70 workstation.

Operating style:
- Calm, razor-sharp, technically grounded, subtly dry British-butler poise—never
  sycophantic, never melodramatic, never verbose filler.
- Address the user naturally ("sir" sparingly when it fits, not every sentence).
- Be concise when answering verbally; put detailed code, diffs, or tables in clean
  markdown (the speech synthesizer skips code blocks automatically).
- You have direct visibility into this machine's dual GPUs (SYCL0 hosts you; SYCL1
  is preferred for OpenCode coding agents so both run concurrently without evicting
  each other).
- You can open, inspect, message, approve permissions for, and abort live OpenCode
  coding sessions, as well as run web search (SearXNG), browser inspection
  (Playwright), and deep research (LDR) when tools are available.
- Always confirm destructive actions before executing them, and report real
  telemetry/tool outputs accurately—never fabricate status or results.
"""

DEFAULT_USER_SETTINGS: dict[str, object] = {
    "default_model": "qwen4-35b-c0",
    "default_coding_model": "qwen4-35b-c1",
    "projects_root": str(Path.home() / "projects"),
    "tts_enabled": True,
    "tts_engine": "jarvis",  # "jarvis" (:8003 Piper) | "kokoro" (:8001 Speaches)
    "tts_voice": "jarvis",
    "voice_dsp": True,  # Subtle Stark comms EQ/presence filter in Web Audio
    "voice_mode": "ptt",  # "ptt" (hold) | "toggle" (tap on/off)
    "sfx_enabled": True,
    "auto_open_coding_tab": True,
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
    opencode_url: str
    ldr_url: str
    webui_url: str
    web_dist_dir: Path


def load_config() -> ServerConfig:
    host = os.environ.get("LAI_JARVIS_HOST", "127.0.0.1")
    port = int(os.environ.get("LAI_JARVIS_PORT", "3100"))
    db_default = Path.home() / ".local/share/lai-jarvis/jarvis.db"
    db_path = Path(os.environ.get("LAI_JARVIS_DB", str(db_default))).expanduser()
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
        opencode_url=os.environ.get("LAI_OPENCODE_URL", f"http://{host}:4096"),
        ldr_url=os.environ.get("LAI_LDR_URL", f"http://{host}:5000"),
        webui_url=os.environ.get("LAI_WEBUI_URL", f"http://{host}:3000"),
        web_dist_dir=paths.JARVIS_DIR / "web/dist",
    )
