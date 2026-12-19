"""Voice pipeline: speech sanitizer + Speaches STT (:8001) + Chatterbox/Piper/Kokoro TTS.

Each service is tried on the voice peers in `Settings.voice_peers` order, then on
the local container (see `VoiceRouting`).
"""

from __future__ import annotations

import logging
import re
import time
import urllib.parse
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

import httpx

logger = logging.getLogger(__name__)

# Ports each voice service listens on: on loopback locally, and as the
# `tailscale serve --https=<port>` port on a voice peer (host-setup/18-voice-node.sh).
SPEACHES_PORT = 8001
PIPER_PORT = 8003
CHATTERBOX_PORT = 8004

# A peer that is off or asleep can take a full connect timeout to fail. After one
# failure it is skipped for this long, so it costs one request, not every request.
NODE_COOLDOWN_S = 60.0
CONNECT_TIMEOUT_S = 3.0
# What the main box's compose.yaml preloads. A peer may run a bigger Whisper (the
# user's stt_model setting); the local fallback always gets this one, so failing
# over never makes the CPU container download and run a GPU-sized model.
LOCAL_STT_MODEL = "Systran/faster-distil-whisper-medium.en"
# Tailscale Serve answers 502 when the peer is up but the container behind it isn't.
_FAILOVER_STATUS = frozenset({502, 503, 504})

T = TypeVar("T")


@dataclass(frozen=True)
class VoiceEndpoint:
    node: str
    """'local' or the voice peer's name (e.g. 'victus')."""
    url: str
    stt_model: str = ""
    """Whisper model this node always uses; empty = the requested one."""


@dataclass
class VoicePool:
    """Ordered endpoints for one service; a failed endpoint sits out NODE_COOLDOWN_S."""

    endpoints: tuple[VoiceEndpoint, ...]
    cooldown_s: float = NODE_COOLDOWN_S
    clock: Callable[[], float] = time.monotonic
    _down_until: dict[str, float] = field(default_factory=dict)

    def ordered(self) -> list[VoiceEndpoint]:
        now = self.clock()
        up = [ep for ep in self.endpoints if self._down_until.get(ep.url, 0.0) <= now]
        # Everything cooling down: try them all rather than fail without trying.
        return up or list(self.endpoints)

    def mark_down(self, ep: VoiceEndpoint) -> None:
        self._down_until[ep.url] = self.clock() + self.cooldown_s

    def mark_up(self, ep: VoiceEndpoint) -> None:
        self._down_until.pop(ep.url, None)


@dataclass
class VoiceRouting:
    speaches: VoicePool
    piper: VoicePool
    chatterbox: VoicePool


def peer_service_url(peer_url: str, port: int) -> str:
    """The voice service on a peer's tailnet host (any port in `peer_url` is replaced)."""
    parsed = urllib.parse.urlparse(peer_url)
    return f"{parsed.scheme or 'https'}://{parsed.hostname}:{port}"


def build_routing(
    voice_peers: Sequence[tuple[str, str]],
    *,
    speaches_url: str,
    jarvis_tts_url: str,
    chatterbox_url: str,
) -> VoiceRouting:
    """`voice_peers` is (name, tailnet URL) in preference order."""

    def pool(local_url: str, port: int, local_stt: str = "") -> VoicePool:
        peers = tuple(VoiceEndpoint(key, peer_service_url(url, port)) for key, url in voice_peers)
        return VoicePool((*peers, VoiceEndpoint("local", local_url.rstrip("/"), local_stt)))

    return VoiceRouting(
        speaches=pool(speaches_url, SPEACHES_PORT, LOCAL_STT_MODEL),
        piper=pool(jarvis_tts_url, PIPER_PORT),
        chatterbox=pool(chatterbox_url, CHATTERBOX_PORT),
    )


def local_routing(*, speaches_url: str, jarvis_tts_url: str, chatterbox_url: str) -> VoiceRouting:
    return build_routing(
        (), speaches_url=speaches_url, jarvis_tts_url=jarvis_tts_url, chatterbox_url=chatterbox_url,
    )


def _timeout(total: float) -> httpx.Timeout:
    return httpx.Timeout(total, connect=CONNECT_TIMEOUT_S)


async def with_failover(
    pool: VoicePool, attempt: Callable[[VoiceEndpoint], Awaitable[T]],
) -> tuple[T, str]:
    """Run `attempt(endpoint)` on each endpoint in order until one answers; return (result, node).

    Transport errors (refused, unreachable, timeouts) and 502/503/504 move on to the
    next endpoint. Any other HTTP error is the service's real answer and is raised.
    """
    last: Exception | None = None
    for ep in pool.ordered():
        try:
            result = await attempt(ep)
        except httpx.TransportError as exc:
            last = exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in _FAILOVER_STATUS:
                raise
            last = exc
        else:
            pool.mark_up(ep)
            return result, ep.node
        pool.mark_down(ep)
        logger.warning("voice: %s at %s failed (%s); trying the next node", ep.node, ep.url, last)
    raise last or httpx.ConnectError("no voice endpoints configured")

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_INTERNAL_TAG_RE = re.compile(
    r"\[(?:Coding session|Internal context|Voice turn|Mode)[^\]]*\]",
    re.IGNORECASE,
)
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_MD_TABLE_LINE_RE = re.compile(r"(?m)^\s*\|.*\|\s*$")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+")
_BULLET_LINE_RE = re.compile(r"(?m)^\s*(?:[-*•]|\d+\.)\s+")
_MD_DECOR_RE = re.compile(r"(^|\n)\s*#{1,6}\s+|[*_~>|]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,;:.!?])")

_JARVIS_ACRONYM_RE = re.compile(r"\bJ\.A\.R\.V\.I\.S\.?", re.IGNORECASE)
_ARROW_RE = re.compile(r"\s*(?:->|→|=>)\s*")
_GTE_RE = re.compile(r"\s*>=\s*")
_LTE_RE = re.compile(r"\s*<=\s*")
_APPROX_RE = re.compile(r"~\s*(\d)")
_TPS_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:tok/s|t/s)\b", re.IGNORECASE)
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")

_DEGREE_F_RE = re.compile(r"(\d)\s*°\s*F\b")
_DEGREE_C_RE = re.compile(r"(\d)\s*°\s*C\b")
_DEGREE_RE = re.compile(r"(\d)\s*°")
_UNICODE_PUNCT_TABLE = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": ", ",
    "\u2014": ", ",
    "\u2026": ".",
    "\u00a0": " ",
})

DEFAULT_STT_PROMPT = (
    "Jarvis, SYCL0, SYCL1, Qwen4, OpenCode, llama-swap, worktree, Victus, HP, "
    "Chatterbox, Whisper, SearXNG."
)

# Whisper output on silence or clicks that is never a real request: dropped outright.
_WHISPER_JUNK_EXACT = frozenset({"you", "you.", "...", "."})

# Common Whisper hallucinations emitted on silence, clicks, or breath noise. They are also
# things people really say, so they go to the composer for review instead of vanishing.
_WHISPER_PHANTOM_EXACT = frozenset({
    "thank you",
    "thank you.",
    "thank you!",
    "thank you very much.",
    "thank you for watching.",
    "thank you for watching!",
    "thanks for watching.",
    "thanks for watching!",
    "please subscribe.",
    "subscribe.",
    "bye.",
    "bye-bye.",
    "goodbye.",
})
_WHISPER_PHANTOM_TAIL_RE = re.compile(
    r"(?:\s*(?:thank(?:s| you) for watching[.!]?|please subscribe[.!]?))+$",
    re.IGNORECASE,
)


def sanitize_for_speech(text: str) -> str:
    """Clean assistant text so J.A.R.V.I.S. speaks natural prose—never code blocks or reasoning."""
    cleaned = _THINK_RE.sub(" ", text)
    cleaned = _INTERNAL_TAG_RE.sub(" ", cleaned)
    had_code = bool(_FENCED_CODE_RE.search(cleaned))
    cleaned = _FENCED_CODE_RE.sub(" ", cleaned)
    had_table = bool(_MD_TABLE_LINE_RE.search(cleaned))
    cleaned = _MD_TABLE_LINE_RE.sub(" ", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _JARVIS_ACRONYM_RE.sub("Jarvis", cleaned)
    cleaned = _ARROW_RE.sub(" to ", cleaned)
    cleaned = _GTE_RE.sub(" at least ", cleaned)
    cleaned = _LTE_RE.sub(" at most ", cleaned)
    cleaned = _APPROX_RE.sub(r"about \1", cleaned)
    cleaned = _TPS_RE.sub(r"\1 tokens per second", cleaned)
    cleaned = _PERCENT_RE.sub(r"\1 percent", cleaned)
    cleaned = _BULLET_LINE_RE.sub("", cleaned)
    cleaned = _MD_DECOR_RE.sub(" ", cleaned)
    cleaned = _DEGREE_F_RE.sub(r"\1 degrees Fahrenheit", cleaned)
    cleaned = _DEGREE_C_RE.sub(r"\1 degrees Celsius", cleaned)
    cleaned = _DEGREE_RE.sub(r"\1 degrees", cleaned)
    cleaned = cleaned.translate(_UNICODE_PUNCT_TABLE)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned).strip()
    if not cleaned and had_code:
        return "I've displayed the code on screen, sir."
    if not cleaned and had_table:
        return "I've displayed the details on screen, sir."
    return cleaned


def analyze_transcript(text: str) -> tuple[str, bool]:
    """Filter common Whisper silence phantoms and flag repetitive loop artifacts.

    Returns ``(cleaned_text, suspicious)``. When ``suspicious`` is True, the HUD
    places the transcript in the input box for quick review instead of auto-sending.
    """
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return "", False

    low = cleaned.lower()
    if low in _WHISPER_JUNK_EXACT:
        return "", False
    if low in _WHISPER_PHANTOM_EXACT:
        return cleaned, True

    # Strip known phantom outro appended to real speech (e.g. "... Thank you for watching.")
    stripped_tail = _WHISPER_PHANTOM_TAIL_RE.sub("", cleaned).strip()
    if stripped_tail != cleaned:
        cleaned = stripped_tail
        if not cleaned:
            return "", False

    # Detect Whisper echoing the domain prompt verbatim
    prompt_words = [w.strip(".,").lower() for w in DEFAULT_STT_PROMPT.split() if len(w.strip(".,")) >= 3]
    words = [re.sub(r"[^a-z0-9'-]+", "", w.lower()) for w in cleaned.split()]
    words = [w for w in words if w]
    if not words:
        return "", False

    if len(words) >= 5:
        prompt_hits = sum(1 for w in words if w in prompt_words)
        if prompt_hits / len(words) >= 0.75:
            return cleaned, True

    # Detect stuck single-word repeats (>= 5 consecutive identical tokens)
    run = 1
    for i in range(1, len(words)):
        if words[i] == words[i - 1]:
            run += 1
            if run >= 5:
                return cleaned, True
        else:
            run = 1

    # Detect consecutive repeated n-gram phrases (2..8 words repeated >= 3x in a row)
    n = len(words)
    for span in range(2, 9):
        if n < span * 3:
            break
        for i in range(0, n - span * 3 + 1):
            pat = words[i : i + span]
            if words[i + span : i + span * 2] == pat and words[i + span * 2 : i + span * 3] == pat:
                return cleaned, True

    return cleaned, False


async def transcribe_audio(
    speaches_url: str,
    audio_bytes: bytes,
    filename: str = "audio.wav",
    content_type: str = "audio/wav",
    model: str = "Systran/faster-distil-whisper-medium.en",
    language: str = "en",
    prompt: str | None = DEFAULT_STT_PROMPT,
) -> str:
    base = speaches_url.rstrip("/")
    form_data: dict[str, str] = {
        "model": model,
        "response_format": "json",
        # Browser already gates silence with generous tail padding + trailing zero-pad;
        # Silero VAD double-trims soft sentence endings on short PTT clips.
        "vad_filter": "false",
    }
    if language:
        form_data["language"] = language
    if prompt:
        form_data["prompt"] = prompt
    async with httpx.AsyncClient(timeout=_timeout(120.0)) as client:
        resp = await client.post(
            f"{base}/v1/audio/transcriptions",
            data=form_data,
            files={"file": (filename, audio_bytes, content_type)},
        )
        if resp.status_code == 404:
            # Speaches returns 404 when a registry model isn't downloaded yet; install once & retry.
            pull = await client.post(f"{base}/v1/models/{model}")
            pull.raise_for_status()
            resp = await client.post(
                f"{base}/v1/audio/transcriptions",
                data=form_data,
                files={"file": (filename, audio_bytes, content_type)},
            )
        resp.raise_for_status()
        payload = resp.json()
        return str(payload.get("text", "")).strip()


async def transcribe_with_failover(
    pool: VoicePool,
    audio_bytes: bytes,
    filename: str = "audio.wav",
    content_type: str = "audio/wav",
    model: str = LOCAL_STT_MODEL,
) -> tuple[str, str, str]:
    """Transcribe on the first Speaches node that answers; return (text, node, model used)."""

    async def attempt(ep: VoiceEndpoint) -> tuple[str, str]:
        used = ep.stt_model or model
        text = await transcribe_audio(
            ep.url, audio_bytes, filename=filename, content_type=content_type, model=used,
        )
        return text, used

    (text, used), node = await with_failover(pool, attempt)
    return text, node, used


async def _post_speech(
    url: str, body: dict[str, str], timeout: float, default_type: str,
) -> tuple[bytes, str]:
    async with httpx.AsyncClient(timeout=_timeout(timeout)) as client:
        resp = await client.post(f"{url}/v1/audio/speech", json=body)
        resp.raise_for_status()
        return resp.content, resp.headers.get("content-type", default_type)


class _DegradedSpeech(Exception):
    """Chatterbox answered but flagged its own output as a bad decode."""


async def synthesize_routed(
    *, text: str, engine: str, voice: str, routing: VoiceRouting,
) -> tuple[bytes, str, str]:
    """Speak `text` with `engine`, failing over across nodes; return (audio, content type, node)."""
    spoken = sanitize_for_speech(text)
    if not spoken:
        return b"", "audio/mpeg", ""

    async def piper() -> tuple[bytes, str, str]:
        body = {"model": "tts-1", "voice": voice or "jarvis", "input": spoken, "response_format": "mp3"}
        (audio, ctype), node = await with_failover(
            routing.piper, lambda ep: _post_speech(ep.url, body, 45.0, "audio/mpeg"),
        )
        return audio, ctype, node

    if engine == "chatterbox":
        body = {
            "model": "chatterbox-turbo",
            "voice": voice or "jarvis",
            "input": spoken,
            "response_format": "wav",
        }

        async def attempt(ep: VoiceEndpoint) -> tuple[bytes, str]:
            async with httpx.AsyncClient(timeout=_timeout(90.0)) as client:
                resp = await client.post(f"{ep.url}/v1/audio/speech", json=body)
                resp.raise_for_status()
                if resp.headers.get("x-tts-quality") == "degraded" or len(resp.content) <= 100:
                    raise _DegradedSpeech
                return resp.content, resp.headers.get("content-type", "audio/wav")

        try:
            (audio, ctype), node = await with_failover(routing.chatterbox, attempt)
            return audio, ctype, node
        except (httpx.HTTPError, _DegradedSpeech):
            # Seamless fallback to Piper if Chatterbox is unavailable everywhere or
            # flagged a degenerate decode (another node would decode the same way).
            return await piper()

    if engine == "kokoro":
        body = {
            "model": "speaches-ai/Kokoro-82M-v1.0-ONNX",
            "voice": voice or "bm_george",
            "input": spoken,
            "response_format": "mp3",
        }
        (audio, ctype), node = await with_failover(
            routing.speaches, lambda ep: _post_speech(ep.url, body, 45.0, "audio/mpeg"),
        )
        return audio, ctype, node

    return await piper()


async def synthesize_speech(
    *,
    text: str,
    engine: str,
    voice: str,
    jarvis_tts_url: str,
    speaches_url: str,
    chatterbox_url: str = "http://127.0.0.1:8004",
) -> tuple[bytes, str]:
    """Single-node form of `synthesize_routed`, for callers with plain URLs."""
    routing = local_routing(
        speaches_url=speaches_url, jarvis_tts_url=jarvis_tts_url, chatterbox_url=chatterbox_url,
    )
    audio, ctype, _node = await synthesize_routed(text=text, engine=engine, voice=voice, routing=routing)
    return audio, ctype
