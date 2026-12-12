"""OpenAI-compatible /v1/audio/speech server for Chatterbox Turbo TTS (CPU, 0 GB VRAM).

Loads ResembleAI/chatterbox-turbo once at startup and pre-computes speaker
conditionals from `/app/voices/jarvis_ref.wav` so each sentence avoids
re-encoding the reference clip.
"""

from __future__ import annotations

import asyncio
import io
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import soundfile as sf
import torch
from chatterbox.tts_turbo import ChatterboxTurboTTS
from fastapi import FastAPI, HTTPException, Response
from huggingface_hub import snapshot_download
from pydantic import BaseModel

DEVICE = os.environ.get("CHATTERBOX_DEVICE", "cpu")
REF_WAV = Path(os.environ.get("CHATTERBOX_REF_WAV", "/app/voices/jarvis_ref.wav"))
REPO_ID = os.environ.get("CHATTERBOX_REPO_ID", "ResembleAI/chatterbox-turbo")
CPU_THREADS = int(os.environ.get("OMP_NUM_THREADS", "8"))

torch.set_num_threads(CPU_THREADS)

_model: ChatterboxTurboTTS | None = None
_conds_ready: bool = False
_infer_lock = asyncio.Lock()


def _load_model() -> tuple[ChatterboxTurboTTS, bool]:
    token: str | bool = os.environ.get("HF_TOKEN") or False
    print(f"[chatterbox] ensuring weights from {REPO_ID}...", flush=True)
    ckpt_dir = snapshot_download(repo_id=REPO_ID, token=token)
    print(f"[chatterbox] loading ChatterboxTurboTTS on {DEVICE} (threads={CPU_THREADS})...", flush=True)
    model = ChatterboxTurboTTS.from_local(ckpt_dir, device=DEVICE)

    conds_ok = False
    if REF_WAV.is_file() and hasattr(model, "prepare_conditionals"):
        print(f"[chatterbox] pre-computing speaker conditionals from {REF_WAV}...", flush=True)
        model.prepare_conditionals(str(REF_WAV))
        conds_ok = True
    elif REF_WAV.is_file():
        print(f"[chatterbox] will pass audio_prompt_path={REF_WAV} per request", flush=True)
    else:
        print(f"[chatterbox] WARNING: reference clip missing at {REF_WAV}", flush=True)
    return model, conds_ok


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _model, _conds_ready
    _model, _conds_ready = await asyncio.to_thread(_load_model)
    print("[chatterbox] ready on :8000", flush=True)
    yield


app = FastAPI(title="LAI J.A.R.V.I.S. Chatterbox Turbo TTS", lifespan=lifespan)


class SpeechRequest(BaseModel):
    model: str = "chatterbox-turbo"
    input: str
    voice: str = "jarvis"
    response_format: str = "wav"
    speed: float = 1.0


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ok": _model is not None,
        "device": DEVICE,
        "ref_wav_present": REF_WAV.is_file(),
        "conditionals_cached": _conds_ready,
    }


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": "chatterbox-turbo", "object": "model", "owned_by": "local"}],
    }


def _synthesize_wav(text: str) -> bytes:
    assert _model is not None
    t0 = time.monotonic()
    with torch.inference_mode():
        if _conds_ready:
            wav_tensor = _model.generate(text)
        elif REF_WAV.is_file():
            wav_tensor = _model.generate(text, audio_prompt_path=str(REF_WAV))
        else:
            wav_tensor = _model.generate(text)

    samples = wav_tensor.squeeze().detach().cpu().numpy()
    buf = io.BytesIO()
    sf.write(buf, samples, _model.sr, format="WAV", subtype="PCM_16")
    dt = time.monotonic() - t0
    dur = len(samples) / max(1, _model.sr)
    print(f"[chatterbox] synthesized {dur:.2f}s audio in {dt:.2f}s ({len(text)} chars)", flush=True)
    return buf.getvalue()


@app.post("/v1/audio/speech")
async def create_speech(body: SpeechRequest) -> Response:
    if _model is None:
        raise HTTPException(status_code=503, detail="Chatterbox Turbo model is still loading")
    text = body.input.strip()
    if not text:
        return Response(content=b"", media_type="audio/wav")

    async with _infer_lock:
        wav_bytes = await asyncio.to_thread(_synthesize_wav, text)
    return Response(content=wav_bytes, media_type="audio/wav")
