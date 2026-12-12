"""Local voice pipeline: speech sanitizer + Speaches STT (:8001) + Chatterbox/Piper/Kokoro TTS."""

from __future__ import annotations

import re

import httpx

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_INTERNAL_TAG_RE = re.compile(
    r"\[(?:Coding session|Internal context|Voice turn)[^\]]*\]",
    re.IGNORECASE,
)
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL_RE = re.compile(r"https?://\S+")
_MD_DECOR_RE = re.compile(r"(^|\n)\s*#{1,6}\s+|[*_~>|]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,;:.!?])")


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


def sanitize_for_speech(text: str) -> str:
    """Clean assistant text so J.A.R.V.I.S. speaks natural prose—never code blocks or reasoning."""
    cleaned = _THINK_RE.sub(" ", text)
    cleaned = _INTERNAL_TAG_RE.sub(" ", cleaned)
    had_code = bool(_FENCED_CODE_RE.search(cleaned))
    cleaned = _FENCED_CODE_RE.sub(" ", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _MD_DECOR_RE.sub(" ", cleaned)
    cleaned = _DEGREE_F_RE.sub(r"\1 degrees Fahrenheit", cleaned)
    cleaned = _DEGREE_C_RE.sub(r"\1 degrees Celsius", cleaned)
    cleaned = _DEGREE_RE.sub(r"\1 degrees", cleaned)
    cleaned = cleaned.translate(_UNICODE_PUNCT_TABLE)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", cleaned).strip()
    if not cleaned and had_code:
        return "I've displayed the code on screen, sir."
    return cleaned


async def transcribe_audio(
    speaches_url: str,
    audio_bytes: bytes,
    filename: str = "audio.wav",
    content_type: str = "audio/wav",
    model: str = "Systran/faster-distil-whisper-small.en",
    language: str = "en",
) -> str:
    base = speaches_url.rstrip("/")
    form_data: dict[str, str] = {
        "model": model,
        "temperature": "0",
        "response_format": "json",
    }
    if language:
        form_data["language"] = language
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

    timeout = 45.0
    if engine == "chatterbox":
        url = f"{chatterbox_url}/v1/audio/speech"
        body = {
            "model": "chatterbox-turbo",
            "voice": voice or "jarvis",
            "input": spoken,
            "response_format": "wav",
        }
        timeout = 90.0
    elif engine == "kokoro":
        url = f"{speaches_url}/v1/audio/speech"
        body = {
            "model": "speaches-ai/Kokoro-82M-v1.0-ONNX",
            "voice": voice or "bm_george",
            "input": spoken,
            "response_format": "mp3",
        }
    else:
        url = f"{jarvis_tts_url}/v1/audio/speech"
        body = {
            "model": "tts-1",
            "voice": voice or "jarvis",
            "input": spoken,
            "response_format": "mp3",
        }

    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.post(url, json=body)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "audio/mpeg")
        return resp.content, content_type
