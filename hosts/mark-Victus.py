"""Registry for mark-Victus: HP Victus laptop, RTX 4050 Laptop GPU (6 GB), CUDA build.

Selected automatically on this machine by hostname (see lai/paths.py). Same
workflow as models.py:  lai check && lai gen && lai restart && lai smoke <id>

Starts with one tiny model to prove the plumbing (proxy, wrapper, CUDA build,
opencode config) before anything that needs tuning for 6 GB of VRAM.

Since 2026-12-19 Victus is J.A.R.V.I.S.'s voice node only (Whisper turbo, Kokoro
and Chatterbox fp16 on the GPU; compose.voice-node.yaml). The main box no longer
lists it in Settings.peers and its llama-swap should be stopped. The entries
below keep their measurements for when it serves LLMs again; re-measure what
fits beside the voice stack first (docs/findings.md).
"""

from pathlib import Path

from lai.schema import Model, Settings

HOME = Path.home()

SETTINGS = Settings(
    # CUDA build (-DGGML_CUDA=ON, sm_89). Needs no oneAPI or other environment.
    llama_server=HOME / "llama.cpp/build-cuda/bin/llama-server",
    oneapi_setvars=None,
    # 6141 MiB total; the display runs on the AMD iGPU (PRIME on-demand).
    # Largest load measured: 5724 MiB (Bonsai PTQ1_0, -ngl 52). One more layer
    # needed ~230 MiB more and failed, so usable is between the two: 5.6.
    # Victus is a voice node first (docs/peer-roles-plan.md): Speaches (Whisper +
    # Kokoro on CUDA, compose.voice-node.yaml) measured 1130 MiB process / 1150 MiB
    # card after an ~8 s clip and a Kokoro line (582 MiB before Kokoro ran).
    # 5724 MiB usable - 1150 ≈ 4.45 GiB left for an LLM (docs/findings.md).
    cards={"CUDA0": 4.45},
    default_model="qwen4-35b",
    small_model="qwen4-35b",
    # No searxng MCP here yet: it needs Docker and node on this machine, so
    # opencode's built-in webfetch stays enabled.
)

# Qwen3.5/3.6 thinking mode, "precise coding" preset from the model cards
# (verified 2026-10-09 against Qwen3.5-9B and Qwen3.6-35B-A3B; identical).
# The general preset is temp 1.0 + presence_penalty 1.5; the penalty fights code
# that legitimately repeats identifiers, so the coding preset suits opencode.
# repeat_penalty is stated so a llama.cpp default change can't alter behaviour.
QWEN_THINKING_SAMPLER = {
    "temp": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repeat_penalty": 1.0,
}

# Plumbing test: small enough to load in seconds, still a thinking model with
# tool calls, so every smoke rung exercises something real.
QWEN3_TINY = Model(
    id="qwen3-0.6b",
    # Off: Victus is a voice node first, and this doesn't fit beside Speaches (~1.1 GB).
    enabled=False,
    name="Qwen3-0.6B Q8_0 · CUDA0 · plumbing test",
    weights="Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf",
    # 32768 is the smallest context the check accepts without a warning for
    # opencode, and it holds the smoke test's ~18k-token prefill.
    context=32768,
    # ~0.6 GiB weights + ~3.5 GiB f16 KV at 32k (28 layers x 8 KV heads x 128 dims)
    # + compute buffers. An estimate: confirm with nvidia-smi while it is loaded.
    vram_gb=4.5,
    device="CUDA0",
    reasoning_field="reasoning_content",
    max_output=8192,
)

# Qwen3.5-9B (hybrid Gated-DeltaNet, dense), IQ4_XS, everything on the GPU.
# Measured 2026-09-29 on this card:
#   f16 KV, -ub 2048 or 512: out of memory before the compute buffer.
#   auto-fit (no -ngl): 4.4 GiB, some layers on CPU, 20.5 t/s decode.
#   q8_0 KV, -ub 512, -ngl 99: 5.3 GiB, 30.8 t/s decode. <- this entry
QWEN35_9B = Model(
    id="qwen35-9b",
    # Off: Victus is a voice node first, and this doesn't fit beside Speaches (~1.1 GB).
    enabled=False,
    name="Qwen3.5-9B IQ4_XS · CUDA0",
    weights="Qwen3.5-9B/Qwen3.5-9B-IQ4_XS.gguf",
    context=32768,
    max_output=8192,
    vram_gb=5.2,  # nvidia-smi under LAI (--parallel 1): 5296 MiB
    device="CUDA0",
    kv_type="q8_0",  # halves the KV cache; f16 does not fit alongside the weights
    ubatch=512,      # the compute buffer scales with this; 2048 does not fit
    batch=2048,
    reasoning_field="reasoning_content",
    sampler=QWEN_THINKING_SAMPLER,
)

# Measured 2026-09-29, q8_0 KV, -ub 512, 32k context, each config run through a
# full-context prefill (loading alone proves nothing: CUDA grows a scratch pool for
# long prompts after load, and -ngl 44 loaded fine, then died on the first long one).
#   PTQ1_0 (5.9 GB): short-prompt tests only; 7.2 t/s decode at -ngl 52.
#   PQ2_0  (7.2 GB): -ngl 43 peaks at 5666 MiB with 31.5k tokens in context;
#                    prefill 242 t/s (130 s for 31.5k); decode 9.0 t/s at short
#                    context, 5.0 at 20k, 4.0 at 31.5k.                  <- this entry
#   PQ2_0 keeps more layers on the CPU than PTQ1_0 and is still faster: the
#   fork's PTQ1_0 CPU kernels are slow (a listed known issue), PQ2_0's are not.
#   -t 6 / 8 / 12: 9.0 / 8.6 / 7.8 t/s. One thread per physical core.
BONSAI_27B = Model(
    id="bonsai-27b",
    # Off: Victus is a voice node first, and this doesn't fit beside Speaches (~1.1 GB).
    enabled=False,
    name="Ternary Bonsai 2 27B PQ2_0 · 44/64 layers on CUDA0 · fork",
    weights="Ternary-Bonsai-2-27B/Ternary-Bonsai-2-27B-PQ2_0.gguf",
    llama_server=HOME / "llama.cpp-prism/build-cuda/bin/llama-server",
    context=32768,
    max_output=16384,
    vram_gb=5.53,    # 5666 MiB peak, with a full 32k context
    device="CUDA0",
    gpu_layers=43,   # 45 needs ~230 MiB more than the card has
    kv_type="q8_0",
    ubatch=512,
    batch=2048,
    reasoning_field="reasoning_content",
    # From the model card: thinking-mode sampling. The GGUF lacks min_p.
    sampler={"temp": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.05},
    # Default effort is xhigh, which often spends the whole budget reasoning and
    # returns an empty answer; "high" is rejected with HTTP 500. medium is the
    # model card's workaround, and was tested as a top-level request field.
    request_params={"reasoning_effort": "medium"},
    extra_args=["-t", "6"],  # measured best; the CPU kernels are compute-bound
    notes=(
        "20 of 64 layers run on the CPU: ~9 t/s decode. Stronger than qwen35-9b, "
        "3x slower. Fork build (llama.cpp-prism). The server rejects requests with "
        "more than one system message or a non-leading one (HTTP 500)."
    ),
)

# Qwen3.6-35B-A3B (MoE, ~3B active per token), UD-IQ4_XS (16.5 GiB). Attention and
# shared weights on the GPU, the experts of the first N of 40 layers in RAM.
# IQ4_XS rather than the desktop's Q4_K_XL (20.8 GiB): this laptop has 30 GiB of RAM.
# Measured 2026-09-29, q8_0 KV, -ub 512, 31.5k-token prefill:
#   --n-cpu-moe 32: out of VRAM at load. 30, 28: same.
#   --n-cpu-moe 34: 5166 MiB VRAM, 13.0 GiB RAM resident, prefill 575 t/s,
#                   decode 24.0 t/s with 31.5k tokens in context.     <- this entry
QWEN36_MOE = Model(
    id="qwen36-moe",
    # Off: Victus is a voice node first, and this doesn't fit beside Speaches (~1.1 GB).
    enabled=False,
    name="Qwen3.6-35B-A3B IQ4_XS · experts of 34/40 layers in RAM",
    weights="Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf",
    context=32768,
    max_output=16384,
    vram_gb=5.05,        # 5166 MiB peak, with a full 32k context
    device="CUDA0",
    cpu_moe_layers=34,   # 32 does not fit; see above
    load_mode="none",    # experts read into RAM, not mapped: mapped pages get evicted
                         # and re-read from disk mid-generation (desktop: 0.1 vs 10 t/s)
    kv_type="q8_0",
    ubatch=512,
    batch=2048,
    reasoning_field="reasoning_content",
    sampler=QWEN_THINKING_SAMPLER,
    request_params={"chat_template_kwargs": {"reasoning_effort": "medium"}},
    extra_args=["-t", "6"],  # experts run on the CPU; 6 = physical cores
    notes="Uses ~13 GiB of system RAM while loaded (experts), freed when it unloads.",
)

# Qwen4-35B-A3B (MoE, arch qwen4exp, 3B active), UD-Q4_K_XL (24 GB shard 1 + 11 GB
# IQ4_NL engram in shard 2). Needs llama.cpp CUDA b12973+ (PR #33626).
# Attention + DeltaNet + f16 KV (~0.65 GB at 32k; only 10/40 layers have KV) + a few
# expert layers stay on the RTX 4050 (5.6 GB); the rest of the experts run on CPU in
# the laptop's 30 GiB RAM, and the engram stays mmap'd on NVMe (qwen4exp constraint).
QWEN4_THINKING_SAMPLER = {
    "temp": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repeat_penalty": 1.0,
}

QWEN4_35B = Model(
    id="qwen4-35b",
    name="Qwen4-35B-A3B Q4_K_XL · CUDA0 · experts in RAM",
    arch="qwen4exp",
    weights="Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    # 32k instead of 64k so Whisper fits beside it (voice node). 64k measured
    # 5164 MiB; 32k saves ~0.8 GB of KV + buffers.
    context=32768,
    max_output=16384,
    # Estimate, not measured: 38@32k used 4918 MiB, and 39 instead of 38 freed
    # ~553 MiB at 64k, so ~4.4 GB. Measure with nvidia-smi beside Speaches.
    vram_gb=4.4,
    device="CUDA0",
    cpu_moe_layers=39,  # 36 OOM'd compute buffer; 38@32k used 4918 MiB; 39@64k measured 5164 MiB
    kv_type=None,       # f16 required by qwen4exp (only 10/40 layers have KV)
    load_mode=None,     # mmap required by qwen4exp so the 11 GB engram stays on NVMe
    ubatch=512,
    batch=2048,
    ttl=3600,
    reasoning_field="reasoning_content",
    sampler=QWEN4_THINKING_SAMPLER,
    request_params={"chat_template_kwargs": {"reasoning_effort": "high"}},
    extra_args=["-t", "6"],  # 6 physical cores, measured optimal on this laptop
    notes=(
        "Requires llama.cpp CUDA b12973+. Measured at 64k (b13229): 5164 MiB VRAM, "
        "556 t/s prefill / 30.2 t/s decode @ 20k (31.6 t/s short), 6s cold load, valid tool calls. "
        "Now 32k so Speaches fits beside it (unmeasured)."
    ),
)


MODELS: list[Model] = [
    QWEN4_35B,
    QWEN36_MOE,
    QWEN35_9B,
    BONSAI_27B,
    QWEN3_TINY,
]
