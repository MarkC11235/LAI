"""Local voice pipeline: speech sanitizer + Speaches STT (:8001) + Chatterbox/Piper/Kokoro TTS."""

from __future__ import annotations

import re

import httpx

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
    async with httpx.AsyncClient(timeout=120.0) as client:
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


async def synthesize_speech(
    *,
    text: str,
    engine: str,
    voice: str,
    jarvis_tts_url: str,
    speaches_url: str,
    chatterbox_url: str = "http://127.0.0.1:8004",
) -> tuple[bytes, str]:
    spoken = sanitize_for_speech(text)
    if not spoken:
        return b"", "audio/mpeg"

    async def _post_piper() -> tuple[bytes, str]:
        url = f"{jarvis_tts_url}/v1/audio/speech"
        body = {
            "model": "tts-1",
            "voice": voice or "jarvis",
            "input": spoken,
            "response_format": "mp3",
        }
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(url, json=body)
            resp.raise_for_status()
            return resp.content, resp.headers.get("content-type", "audio/mpeg")

    if engine == "chatterbox":
        url = f"{chatterbox_url}/v1/audio/speech"
        body = {
            "model": "chatterbox-turbo",
            "voice": voice or "jarvis",
            "input": spoken,
            "response_format": "wav",
        }
        try:
            async with httpx.AsyncClient(timeout=90.0) as client:
                resp = await client.post(url, json=body)
                resp.raise_for_status()
                if resp.headers.get("x-tts-quality") != "degraded" and len(resp.content) > 100:
                    return resp.content, resp.headers.get("content-type", "audio/wav")
        except httpx.HTTPError:
            pass
        # Seamless fallback to Piper if Chatterbox is unavailable or flagged a degenerate decode
        return await _post_piper()

    if engine == "kokoro":
        url = f"{speaches_url}/v1/audio/speech"
        body = {
            "model": "speaches-ai/Kokoro-82M-v1.0-ONNX",
            "voice": voice or "bm_george",
            "input": spoken,
            "response_format": "mp3",
        }
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(url, json=body)
            resp.raise_for_status()
            return resp.content, resp.headers.get("content-type", "audio/mpeg")

    return await _post_piper()
