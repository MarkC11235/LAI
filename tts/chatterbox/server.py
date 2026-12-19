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
import re
import shutil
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
# cpu (default) | cuda: the CUDA image (ORT_PACKAGE build arg) runs the LM and the
# decoder on the GPU, where fp16 costs no more than q4 does on the CPU. The speech
# encoder runs once at startup and always stays on the CPU.
PROVIDER = os.environ.get("CHATTERBOX_PROVIDER", "cpu").strip().lower()
REF_WAV = Path(os.environ.get("CHATTERBOX_REF_WAV", "/app/voices/jarvis_ref.wav"))
CPU_THREADS = int(os.environ.get("OMP_NUM_THREADS", "8"))
MAX_NEW_TOKENS = int(os.environ.get("CHATTERBOX_MAX_TOKENS", "512"))
MAX_CHUNK_CHARS = int(os.environ.get("CHATTERBOX_MAX_CHUNK_CHARS", "135"))
REPETITION_PENALTY = float(os.environ.get("CHATTERBOX_REP_PENALTY", "1.22"))
REP_WINDOW = int(os.environ.get("CHATTERBOX_REP_WINDOW", "36"))
TEMPERATURE = float(os.environ.get("CHATTERBOX_TEMPERATURE", "0.42"))
TOP_P = float(os.environ.get("CHATTERBOX_TOP_P", "0.85"))
TOP_K = int(os.environ.get("CHATTERBOX_TOP_K", "40"))
MAX_REF_SECONDS = float(os.environ.get("CHATTERBOX_MAX_REF_SECONDS", "7.0"))

_JARVIS_RE = re.compile(r"\bJ\.A\.R\.V\.I\.S\.?", re.IGNORECASE)
_ABBREV_END_RE = re.compile(r"(?:^|\s)(?:Mr|Mrs|Ms|Dr|Prof|Jr|Sr|St|vs|etc|e\.g|i\.e)$", re.IGNORECASE)
_FILE_EXT_RE = re.compile(
    r"^(?:py|ts|tsx|js|jsx|json|yaml|yml|md|sh|gguf|wav|mp3|html|css|db|env|txt|com|org|net|io|ai)\b",
    re.IGNORECASE,
)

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
    data = hf_hub_download(MODEL_ID, subfolder="onnx", filename=f"{filename}_data", token=token)
    return _colocate(graph, data, filename, ONNX_DIR)


# Where each graph and its external-data file sit side by side (same volume as the
# Hugging Face cache, so hard links work and nothing is downloaded twice).
ONNX_DIR = Path(os.environ.get("CHATTERBOX_ONNX_DIR", "/root/.cache/huggingface/chatterbox-onnx"))


def _colocate(graph: str, data: str, filename: str, folder: Path) -> str:
    """Put a graph and its `<graph>_data` file in one real folder; return the graph path.

    The Hugging Face cache keeps each file as a symlink into its own blobs/
    subfolder, and newer ONNX Runtime refuses external data whose resolved path
    is outside the graph's resolved folder ("External data path escapes model
    directory"). Hard-link both into `folder`, or copy if links aren't possible.
    """
    folder.mkdir(parents=True, exist_ok=True)
    for src, name in ((graph, filename), (data, f"{filename}_data")):
        real = os.path.realpath(src)
        dst = folder / name
        if dst.exists() and os.path.samefile(dst, real):
            continue
        dst.unlink(missing_ok=True)
        try:
            os.link(real, dst)
        except OSError:
            shutil.copyfile(real, dst)
    return str(folder / filename)


_active_provider = "cpu"


def _make_session(onnx_path: str, *, cpu_only: bool = False) -> ort.InferenceSession:
    global _active_provider
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = CPU_THREADS
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CPUExecutionProvider"]
    if PROVIDER == "cuda" and not cpu_only:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session = ort.InferenceSession(onnx_path, sess_options=opts, providers=providers)
    if not cpu_only:
        got = session.get_providers()[0]
        _active_provider = "cuda" if got == "CUDAExecutionProvider" else "cpu"
        if PROVIDER == "cuda" and _active_provider != "cuda":
            print(f"[chatterbox-onnx] WARNING: CUDA requested, {onnx_path} fell back to {got}", flush=True)
    return session


_NP_FOR_ORT = {"tensor(float16)": np.float16, "tensor(float)": np.float32}


def _run(session: ort.InferenceSession, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
    """session.run with float inputs cast to what the graph declares and fp16 outputs
    returned as fp32, so fp32, fp16 and quantized files mix freely."""
    wanted = {i.name: _NP_FOR_ORT.get(i.type) for i in session.get_inputs()}
    cast = {
        name: arr.astype(wanted[name], copy=False)
        if wanted.get(name) is not None and np.issubdtype(arr.dtype, np.floating) else arr
        for name, arr in feeds.items()
    }
    return [o.astype(np.float32) if o.dtype == np.float16 else o for o in session.run(None, cast)]


def _normalize_text(text: str) -> str:
    """Normalize Unicode punctuation to clean ASCII so Chatterbox Turbo stays intelligible."""
    cleaned = _JARVIS_RE.sub("Jarvis", text)
    cleaned = " ".join(cleaned.translate(_PUNCT_TABLE).split()).strip()
    if cleaned and cleaned[-1] not in ".!?":
        cleaned += "."
    return cleaned


def _is_sentence_boundary(text: str, idx: int) -> bool:
    ch = text[idx]
    if ch in "!?\n":
        return idx + 1 >= len(text) or text[idx + 1].isspace()
    if ch != ".":
        return False
    nxt = text[idx + 1] if idx + 1 < len(text) else ""
    if nxt and not nxt.isspace() and (
        nxt.isdigit() or _FILE_EXT_RE.match(text[idx + 1 :]) or nxt.isalpha()
    ):
        return False
    before = text[max(0, idx - 12) : idx]
    return not _ABBREV_END_RE.search(before)


def _split_for_chatterbox(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split long input into <= max_chars chunks so Chatterbox Turbo never drifts off alignment."""
    rem = _normalize_text(text)
    if not rem:
        return []
    if len(rem) <= max_chars:
        return [rem]

    chunks: list[str] = []
    while rem:
        if len(rem) <= max_chars:
            chunks.append(rem)
            break

        # 1. Prefer the last complete sentence boundary within max_chars
        cut = -1
        for i in range(min(len(rem), max_chars) - 1, 20, -1):
            if _is_sentence_boundary(rem, i):
                cut = i + 1
                break

        # 2. Otherwise split cleanly on a clause boundary
        if cut < 0:
            for i in range(min(len(rem), max_chars) - 1, 32, -1):
                if rem[i] in ",;:" and (i + 1 >= len(rem) or rem[i + 1].isspace()):
                    cut = i + 1
                    break

        # 3. Last resort: word boundary
        if cut < 0:
            space = rem.rfind(" ", 24, max_chars + 1)
            cut = space if space > 0 else max_chars

        piece = rem[:cut].strip()
        rem = rem[cut:].strip()
        if piece:
            if piece[-1] not in ".!?,;:":
                piece += "."
            chunks.append(piece)

    return chunks


def _is_degenerate_tokens(n_tokens: int, char_len: int, hit_stop: bool, looped: bool) -> bool:
    """Detect runaway, looped, or collapsed speech-token generations."""
    if looped or not hit_stop or n_tokens <= 0:
        return True
    # Chatterbox Turbo runs at 25 Hz (~1.2-2.6 tok/char for normal English speech).
    min_tok = max(6, int(char_len * 0.55)) if char_len >= 12 else 4
    max_tok = max(75, int(char_len * 3.6))
    return n_tokens < min_tok or n_tokens > max_tok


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
    if PROVIDER == "cuda" and hasattr(ort, "preload_dlls"):
        ort.preload_dlls()  # CUDA/cuDNN from the onnxruntime-gpu[cuda,cudnn] pip wheels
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
    speech_encoder = _make_session(speech_encoder_path, cpu_only=True)
    cond_emb, prompt_token, speaker_embeddings, speaker_features = _run(
        speech_encoder, {"audio_values": audio_values},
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
    print(f"[chatterbox-onnx] ready on :8000 (dtype={DTYPE}, provider={_active_provider})", flush=True)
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
        "backend": f"onnxruntime-{_active_provider}",
        "dtype": DTYPE,
        "decoder_dtype": DECODER_DTYPE,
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
        # fp16 graphs return fp16 logits; sample in fp32 so softmax can't overflow.
        last = logits[:, -1, :].astype(np.float32, copy=False)
        next_logits = _apply_repetition_penalty(recent, last, rep_penalty)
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


def _apply_edge_fade(wav: np.ndarray, *, fade_ms: int = 5) -> np.ndarray:
    """Apply tiny 5ms fade-in/out so stitched chunks have zero clicks."""
    n = min(int(SAMPLE_RATE * fade_ms / 1000), wav.shape[0] // 2)
    if n <= 1:
        return wav
    out = wav.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=out.dtype)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def _synthesize_chunk(eng: OnnxEngine, chunk: str) -> tuple[np.ndarray, int, bool]:
    """Synthesize a single <=135-char chunk; returns (wav_1d, n_speech_tokens, degraded)."""
    text_ids = eng.tokenizer(chunk, return_tensors="np")["input_ids"].astype(np.int64)
    # Cap speech tokens proportional to chunk length so runaway gibberish tails cannot occur
    max_steps = min(MAX_NEW_TOKENS, max(90, int(len(chunk) * 3.8)))

    speech_tokens, hit_stop, looped = _generate_speech_tokens(
        eng, text_ids, max_steps=max_steps, temperature=TEMPERATURE, rep_penalty=REPETITION_PENALTY,
    )
    degraded = _is_degenerate_tokens(int(speech_tokens.shape[1]), len(chunk), hit_stop, looped)

    # If the LM looped, missed STOP_SPEECH_TOKEN, or drifted in length, resample once more firmly
    if degraded:
        print(
            f"[chatterbox-onnx] retry triggered (hit_stop={hit_stop}, looped={looped}, "
            f"tok={speech_tokens.shape[1]}, chars={len(chunk)}, text={chunk[:60]!r})",
            flush=True,
        )
        retry_tokens, retry_stop, retry_looped = _generate_speech_tokens(
            eng,
            text_ids,
            max_steps=max_steps,
            temperature=max(0.28, TEMPERATURE - 0.14),
            rep_penalty=min(1.38, REPETITION_PENALTY + 0.12),
        )
        retry_degraded = _is_degenerate_tokens(
            int(retry_tokens.shape[1]), len(chunk), retry_stop, retry_looped,
        )
        if (
            not retry_degraded
            or (retry_stop and not hit_stop)
            or (not retry_looped and retry_tokens.shape[1] > 0)
        ):
            speech_tokens = retry_tokens
            degraded = retry_degraded

    # Guard against out-of-range special tokens before vocoding
    speech_tokens = np.clip(speech_tokens, 0, START_SPEECH_TOKEN - 1)
    silence = np.full((speech_tokens.shape[0], 1), SILENCE_TOKEN, dtype=np.int64)
    full_tokens = np.concatenate([eng.voice.prompt_token, speech_tokens, silence], axis=1)

    wav = _run(
        eng.cond_decoder,
        {
            "speech_tokens": full_tokens,
            "speaker_embeddings": eng.voice.speaker_embeddings,
            "speaker_features": eng.voice.speaker_features,
        },
    )[0].squeeze(axis=0)
    wav = _apply_edge_fade(_trim_silence(wav))
    return wav, int(speech_tokens.shape[1]), degraded


def _synthesize_wav(text: str) -> tuple[bytes, bool]:
    assert _engine is not None
    eng = _engine
    t0 = time.monotonic()

    chunks = _split_for_chatterbox(text)
    if not chunks:
        return b"", False

    wav_parts: list[np.ndarray] = []
    total_tokens = 0
    any_degraded = False
    gap = np.zeros(int(SAMPLE_RATE * 0.11), dtype=np.float32)

    for idx, chunk in enumerate(chunks):
        wav_chunk, n_tok, degraded = _synthesize_chunk(eng, chunk)
        total_tokens += n_tok
        any_degraded = any_degraded or degraded
        if wav_chunk.size > 0:
            if idx > 0 and wav_parts:
                wav_parts.append(gap)
            wav_parts.append(wav_chunk)

    wav = np.concatenate(wav_parts) if wav_parts else np.zeros(0, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, wav, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    dt = time.monotonic() - t0
    dur = len(wav) / SAMPLE_RATE
    print(
        f"[chatterbox-onnx] {dur:.2f}s audio in {dt:.2f}s "
        f"(RTF={dt / max(0.01, dur):.2f}, {len(chunks)} chunk(s), "
        f"{total_tokens} speech tok, {len(text)} chars, degraded={any_degraded})",
        flush=True,
    )
    return buf.getvalue(), any_degraded


@app.post("/v1/audio/speech")
async def create_speech(body: SpeechRequest) -> Response:
    if _engine is None:
        raise HTTPException(status_code=503, detail="Chatterbox-Turbo ONNX engine is still loading")
    text = body.input.strip()
    if not text:
        return Response(content=b"", media_type="audio/wav")

    async with _infer_lock:
        wav_bytes, degraded = await asyncio.to_thread(_synthesize_wav, text)
    headers = {"X-TTS-Quality": "degraded" if degraded else "ok"}
    return Response(content=wav_bytes, media_type="audio/wav", headers=headers)
