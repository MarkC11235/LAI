"""OpenAI-compatible /v1/audio/speech server for Chatterbox-Turbo ONNX (CPU, 0 GB VRAM).

Uses ResembleAI/chatterbox-turbo-ONNX (ungated, MIT license) with 4-bit (`q4`) or
8-bit (`q8`) quantized ONNX Runtime sessions tuned for AVX-512 CPU inference.
Speaker embeddings from `/app/voices/jarvis_ref.wav` are computed once at startup
and cached in RAM so per-sentence latency stays low.
"""

from __future__ import annotations

import asyncio
import io
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
from fastapi import FastAPI, HTTPException, Response
from huggingface_hub import hf_hub_download
from pydantic import BaseModel
from transformers import AutoTokenizer

MODEL_ID = os.environ.get("CHATTERBOX_REPO_ID", "ResembleAI/chatterbox-turbo-ONNX")
DTYPE = os.environ.get("CHATTERBOX_DTYPE", "q4")  # q4 (fast AVX-512 MatMulNBits) | q8 | fp16 | fp32
ENCODER_DTYPE = os.environ.get("CHATTERBOX_ENCODER_DTYPE", "q8")  # runs once at startup
DECODER_DTYPE = os.environ.get("CHATTERBOX_DECODER_DTYPE", "q4")  # q4 stays ~1.8s/clip on CPU
REF_WAV = Path(os.environ.get("CHATTERBOX_REF_WAV", "/app/voices/jarvis_ref.wav"))
CPU_THREADS = int(os.environ.get("OMP_NUM_THREADS", "8"))
MAX_NEW_TOKENS = int(os.environ.get("CHATTERBOX_MAX_TOKENS", "512"))
REPETITION_PENALTY = float(os.environ.get("CHATTERBOX_REP_PENALTY", "1.18"))
REP_WINDOW = int(os.environ.get("CHATTERBOX_REP_WINDOW", "36"))
TEMPERATURE = float(os.environ.get("CHATTERBOX_TEMPERATURE", "0.5"))
TOP_P = float(os.environ.get("CHATTERBOX_TOP_P", "0.88"))
TOP_K = int(os.environ.get("CHATTERBOX_TOP_K", "40"))
MAX_REF_SECONDS = float(os.environ.get("CHATTERBOX_MAX_REF_SECONDS", "7.0"))

_PUNCT_TABLE = str.maketrans({
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": ", ",
    "\u2014": ", ",
    "\u2026": ".",
    "\u00a0": " ",
})

SAMPLE_RATE = 24000
START_SPEECH_TOKEN = 6561
STOP_SPEECH_TOKEN = 6562
SILENCE_TOKEN = 4299
NUM_KV_HEADS = 16
HEAD_DIM = 64


@dataclass
class VoiceConditionals:
    cond_emb: np.ndarray
    prompt_token: np.ndarray
    speaker_embeddings: np.ndarray
    speaker_features: np.ndarray


@dataclass
class OnnxEngine:
    tokenizer: Any
    embed_tokens: ort.InferenceSession
    language_model: ort.InferenceSession
    cond_decoder: ort.InferenceSession
    voice: VoiceConditionals


_engine: OnnxEngine | None = None
_infer_lock = asyncio.Lock()


def _download_onnx(name: str, dtype: str) -> str:
    suffix = "" if dtype == "fp32" else "_quantized" if dtype == "q8" else f"_{dtype}"
    filename = f"{name}{suffix}.onnx"
    token: str | bool = os.environ.get("HF_TOKEN") or False
    graph = hf_hub_download(MODEL_ID, subfolder="onnx", filename=filename, token=token)
    hf_hub_download(MODEL_ID, subfolder="onnx", filename=f"{filename}_data", token=token)
    return graph


def _make_session(onnx_path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = CPU_THREADS
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])


def _normalize_text(text: str) -> str:
    """Normalize Unicode punctuation to clean ASCII so Chatterbox Turbo stays intelligible."""
    cleaned = " ".join(text.translate(_PUNCT_TABLE).split()).strip()
    if cleaned and cleaned[-1] not in ".!?":
        cleaned += "."
    return cleaned


def _apply_repetition_penalty(recent_ids: np.ndarray, scores: np.ndarray, penalty: float) -> np.ndarray:
    if penalty <= 1.0 or recent_ids.size == 0:
        return scores
    unique_ids = np.unique(recent_ids)
    processed = scores.copy()
    vals = processed[:, unique_ids]
    processed[:, unique_ids] = np.where(vals < 0, vals * penalty, vals / penalty)
    return processed


def _sample_next_token(logits_row: np.ndarray, *, temperature: float = TEMPERATURE) -> int:
    """Sample with temperature + top-k + top-p nucleus filtering (or greedy if temp <= 0)."""
    if temperature <= 0.0:
        return int(np.argmax(logits_row))

    scaled = logits_row.astype(np.float64) / temperature
    if 0 < TOP_K < scaled.size:
        kth = np.partition(scaled, -TOP_K)[-TOP_K]
        scaled = np.where(scaled >= kth, scaled, -np.inf)

    shifted = scaled - np.max(scaled)
    probs = np.exp(shifted)
    total = float(probs.sum())
    if not np.isfinite(total) or total <= 0.0:
        return int(np.argmax(logits_row))
    probs /= total

    if 0.0 < TOP_P < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_probs = probs[order]
        cum = np.cumsum(sorted_probs)
        cutoff = int(np.searchsorted(cum, TOP_P)) + 1
        keep = order[: max(1, cutoff)]
        kept_probs = probs[keep]
        kept_probs /= kept_probs.sum()
        return int(np.random.choice(keep, p=kept_probs))

    return int(np.random.choice(scaled.size, p=probs))


def _load_engine() -> OnnxEngine:
    if not REF_WAV.is_file():
        raise FileNotFoundError(
            f"Reference voice clip missing at {REF_WAV}; run host-setup/12-setup-jarvis-chatterbox.sh"
        )

    print(
        f"[chatterbox-onnx] downloading {MODEL_ID} (lm={DTYPE}, decoder={DECODER_DTYPE}, "
        f"encoder={ENCODER_DTYPE}, threads={CPU_THREADS})...",
        flush=True,
    )
    speech_encoder_path = _download_onnx("speech_encoder", ENCODER_DTYPE)
    embed_tokens_path = _download_onnx("embed_tokens", DTYPE)
    language_model_path = _download_onnx("language_model", DTYPE)
    cond_decoder_path = _download_onnx("conditional_decoder", DECODER_DTYPE)

    token: str | bool = os.environ.get("HF_TOKEN") or False
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=token)

    print(f"[chatterbox-onnx] encoding reference voice once from {REF_WAV}...", flush=True)
    audio_values, _ = librosa.load(str(REF_WAV), sr=SAMPLE_RATE)
    # 5-7s of clean speech is optimal for Chatterbox Turbo and keeps cond_emb/prompt_token fast
    max_samples = int(SAMPLE_RATE * MAX_REF_SECONDS)
    if len(audio_values) > max_samples:
        audio_values = audio_values[:max_samples]
    audio_values = audio_values[np.newaxis, :].astype(np.float32)
    speech_encoder = _make_session(speech_encoder_path)
    cond_emb, prompt_token, speaker_embeddings, speaker_features = speech_encoder.run(
        None, {"audio_values": audio_values},
    )
    del speech_encoder  # Free encoder RAM once reference conditionals are cached

    voice = VoiceConditionals(
        cond_emb=cond_emb,
        prompt_token=prompt_token,
        speaker_embeddings=speaker_embeddings,
        speaker_features=speaker_features,
    )

    print("[chatterbox-onnx] initializing ONNX Runtime inference sessions...", flush=True)
    return OnnxEngine(
        tokenizer=tokenizer,
        embed_tokens=_make_session(embed_tokens_path),
        language_model=_make_session(language_model_path),
        cond_decoder=_make_session(cond_decoder_path),
        voice=voice,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _engine
    _engine = await asyncio.to_thread(_load_engine)
    print(f"[chatterbox-onnx] ready on :8000 (dtype={DTYPE})", flush=True)
    yield


app = FastAPI(title="LAI J.A.R.V.I.S. Chatterbox-Turbo ONNX TTS", lifespan=lifespan)


class SpeechRequest(BaseModel):
    model: str = "chatterbox-turbo"
    input: str
    voice: str = "jarvis"
    response_format: str = "wav"
    speed: float = 1.0


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ok": _engine is not None,
        "backend": "onnxruntime-cpu",
        "dtype": DTYPE,
        "ref_wav_present": REF_WAV.is_file(),
    }


@app.get("/v1/models")
async def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [{"id": "chatterbox-turbo", "object": "model", "owned_by": "local"}],
    }


def _trim_silence(wav: np.ndarray, *, threshold: float = 0.008, pad_ms: int = 35) -> np.ndarray:
    """Trim dead leading/trailing air so multi-sentence streaming playback has no awkward gaps."""
    if wav.size == 0:
        return wav
    active = np.flatnonzero(np.abs(wav) > threshold)
    if active.size == 0:
        return wav
    pad = int(SAMPLE_RATE * pad_ms / 1000)
    start = max(0, int(active[0]) - pad)
    end = min(wav.shape[0], int(active[-1]) + pad)
    return wav[start:end]


def _detect_token_loop(tokens: list[int]) -> int | None:
    """If the tail of `tokens` is stuck repeating a 1..14 token cycle, return the trim index."""
    n = len(tokens)
    if n < 16:
        return None
    for period in range(1, 15):
        repeats = 5 if period <= 2 else 3
        span = period * repeats
        if n < span:
            continue
        pat = tokens[n - period :]
        if all(tokens[n - (k + 1) * period : n - k * period] == pat for k in range(1, repeats)):
            return n - span + period
    return None


def _generate_speech_tokens(
    eng: OnnxEngine,
    text_ids: np.ndarray,
    *,
    max_steps: int,
    temperature: float,
    rep_penalty: float,
) -> tuple[np.ndarray, bool, bool]:
    """Run autoregressive speech LM; returns (speech_tokens, hit_stop, looped)."""
    input_ids = text_ids
    generated: list[int] = [START_SPEECH_TOKEN]

    batch_size = 1
    past_key_values: dict[str, np.ndarray] = {}
    attention_mask = np.ones((1, 1), dtype=np.int64)
    position_ids = np.zeros((1, 1), dtype=np.int64)

    hit_stop = False
    looped = False
    for step in range(max_steps):
        inputs_embeds = eng.embed_tokens.run(None, {"input_ids": input_ids})[0]
        if step == 0:
            cond = eng.voice.cond_emb.astype(inputs_embeds.dtype, copy=False)
            inputs_embeds = np.concatenate((cond, inputs_embeds), axis=1)
            batch_size, seq_len, _ = inputs_embeds.shape
            past_key_values = {
                inp.name: np.zeros(
                    [batch_size, NUM_KV_HEADS, 0, HEAD_DIM],
                    dtype=np.float16 if inp.type == "tensor(float16)" else np.float32,
                )
                for inp in eng.language_model.get_inputs()
                if "past_key_values" in inp.name
            }
            attention_mask = np.ones((batch_size, seq_len), dtype=np.int64)
            position_ids = np.arange(seq_len, dtype=np.int64).reshape(1, -1).repeat(batch_size, axis=0)

        logits, *present_kv = eng.language_model.run(
            None,
            {
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                **past_key_values,
            },
        )
        recent = np.array([generated[-REP_WINDOW:]], dtype=np.int64)
        next_logits = _apply_repetition_penalty(recent, logits[:, -1, :], rep_penalty)
        next_tok = _sample_next_token(next_logits[0], temperature=temperature)
        generated.append(next_tok)

        if next_tok == STOP_SPEECH_TOKEN:
            hit_stop = True
            break

        trim_at = _detect_token_loop(generated[1:])
        if trim_at is not None:
            looped = True
            generated = generated[: 1 + trim_at]
            break

        input_ids = np.array([[next_tok]], dtype=np.int64)
        attention_mask = np.concatenate([attention_mask, np.ones((batch_size, 1), dtype=np.int64)], axis=1)
        position_ids = position_ids[:, -1:] + 1
        for idx, key in enumerate(past_key_values):
            past_key_values[key] = present_kv[idx]

    body = generated[1:-1] if hit_stop else generated[1:]
    arr = np.array([body], dtype=np.int64) if body else np.zeros((1, 0), dtype=np.int64)
    return arr, hit_stop, looped


def _synthesize_wav(text: str) -> bytes:
    assert _engine is not None
    eng = _engine
    t0 = time.monotonic()

    text = _normalize_text(text)
    text_ids = eng.tokenizer(text, return_tensors="np")["input_ids"].astype(np.int64)
    # Cap speech tokens proportional to text length so runaway gibberish tails cannot occur
    max_steps = min(MAX_NEW_TOKENS, max(90, int(len(text) * 4.2)))

    speech_tokens, hit_stop, looped = _generate_speech_tokens(
        eng, text_ids, max_steps=max_steps, temperature=TEMPERATURE, rep_penalty=REPETITION_PENALTY,
    )
    # If the LM looped or missed STOP_SPEECH_TOKEN, resample once with firmer penalty
    if looped or not hit_stop:
        print(
            f"[chatterbox-onnx] retry triggered (hit_stop={hit_stop}, looped={looped}, text={text[:60]!r})",
            flush=True,
        )
        retry_tokens, retry_stop, retry_looped = _generate_speech_tokens(
            eng,
            text_ids,
            max_steps=max_steps,
            temperature=max(0.35, TEMPERATURE - 0.1),
            rep_penalty=min(1.35, REPETITION_PENALTY + 0.1),
        )
        if retry_stop or (not retry_looped and retry_tokens.shape[1] > 0):
            speech_tokens = retry_tokens

    # Guard against out-of-range special tokens before vocoding
    speech_tokens = np.clip(speech_tokens, 0, START_SPEECH_TOKEN - 1)
    silence = np.full((speech_tokens.shape[0], 1), SILENCE_TOKEN, dtype=np.int64)
    full_tokens = np.concatenate([eng.voice.prompt_token, speech_tokens, silence], axis=1)

    wav = eng.cond_decoder.run(
        None,
        {
            "speech_tokens": full_tokens,
            "speaker_embeddings": eng.voice.speaker_embeddings,
            "speaker_features": eng.voice.speaker_features,
        },
    )[0].squeeze(axis=0)
    wav = _trim_silence(wav)

    buf = io.BytesIO()
    sf.write(buf, wav, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    dt = time.monotonic() - t0
    dur = len(wav) / SAMPLE_RATE
    print(
        f"[chatterbox-onnx] {dur:.2f}s audio in {dt:.2f}s "
        f"(RTF={dt / max(0.01, dur):.2f}, {speech_tokens.shape[1]} speech tok, {len(text)} chars)",
        flush=True,
    )
    return buf.getvalue()


@app.post("/v1/audio/speech")
async def create_speech(body: SpeechRequest) -> Response:
    if _engine is None:
        raise HTTPException(status_code=503, detail="Chatterbox-Turbo ONNX engine is still loading")
    text = body.input.strip()
    if not text:
        return Response(content=b"", media_type="audio/wav")

    async with _infer_lock:
        wav_bytes = await asyncio.to_thread(_synthesize_wav, text)
    return Response(content=wav_bytes, media_type="audio/wav")
