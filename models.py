"""The model registry: the only file edited to add, remove, or retune a model.

`lai gen` turns this into the llama-swap config, the backend launch scripts,
and opencode's config (see lai/render.py). Every field is documented in
lai/schema.py, and every non-default value below has a reason, recorded
either in a comment here or with its measurement in docs/findings.md.

After editing:  lai check && lai gen && lai restart && lai smoke <id>

Routing keys (`id`) are an interface: opencode sessions, ldr.env, and scripts
refer to them. Rename one only on purpose.
"""

from pathlib import Path

from lai.schema import Model, Settings

HOME = Path.home()
REPO_ROOT = Path(__file__).resolve().parent

# ===========================================================================
# Machine and client settings
# ===========================================================================

SETTINGS = Settings(
    # b10729. qwen4exp (Flash-Next) needs b10664+; `lai check` verifies it.
    llama_server=HOME / "llama.cpp-bin/llama-server",
    # SYCL build: every llama-server needs oneAPI's runtime on its library path.
    oneapi_setvars=Path("/opt/intel/oneapi/setvars.sh"),
    # 2x Arc Pro B70. SYCL0 drives the display and loses ~1 GiB.
    cards={"SYCL0": 31.0, "SYCL1": 32.0},
    default_model="qwen38-27b-c1-mtp",
    small_model="qwen38-27b-c1-mtp",  # session titles; local so nothing leaves the box
    opencode_extra={
        # Web search through the SearXNG container on :8888 (docs/deep-research.md).
        # Direct node invocation with absolute paths: opencode spawns this as a
        # subprocess, so it must not depend on PATH, conda, or the npm shebang.
        # The entry point is dist/cli.js, not index.js, as of mcp-searxng 1.16.
        "mcp": {
            "searxng": {
                "type": "local",
                "command": [
                    "/usr/bin/node",
                    str(HOME / ".npm-global/lib/node_modules/mcp-searxng/dist/cli.js"),
                ],
                "enabled": True,
                "environment": {"SEARXNG_URL": "http://127.0.0.1:8888"},
            },
            # Headless Chromium so the agent can load pages it builds and read
            # console errors. Same rule as searxng: absolute node + entry point,
            # no npx/PATH. WebGL headless runs on SwiftShader (slow, but enough
            # to catch shader/context errors).
            # Install:
            #   npm install -g @playwright/mcp
            #   node ~/.npm-global/lib/node_modules/@playwright/mcp/node_modules/playwright/cli.js \
            #       install chromium
            "playwright": {
                "type": "local",
                "command": [
                    "/usr/bin/node",
                    str(HOME / ".npm-global/lib/node_modules/@playwright/mcp/cli.js"),
                    "--browser", "chromium",
                    "--headless",
                    "--isolated",
                ],
                "enabled": True,
            },
            # Local Deep Research MCP server (quick_research, generate_report).
            # Invoked via `.venv-ldr/bin/python -m` rather than the `ldr-mcp`
            # wrapper script so a renamed repo path cannot break its shebang.
            "ldr": {
                "type": "local",
                "command": [
                    str(REPO_ROOT / ".venv-ldr/bin/python"),
                    "-m", "local_deep_research.mcp",
                ],
                "enabled": True,
                "environment": {
                    "LDR_LLM_PROVIDER": "openai_endpoint",
                    "LDR_LLM_OPENAI_ENDPOINT_URL": "http://127.0.0.1:9090/v1",
                    "LDR_LLM_OPENAI_ENDPOINT_API_KEY": "dummy",
                    "LDR_LLM_MODEL": "qwen38-27b-c1-mtp",
                    "LDR_SEARCH_TOOL": "searxng",
                    "LDR_SEARCH_ENGINE_WEB_SEARXNG_DEFAULT_PARAMS_INSTANCE_URL": "http://127.0.0.1:8888",
                    "LDR_DATA_DIR": str(REPO_ROOT / "ldr-data"),
                },
            },
        },
        # Two URL readers make a local model pick the wrong one. The MCP
        # `web_url_read` wins: it has length and section controls, webfetch has none.
        "tools": {"webfetch": False},
    },
)

# ===========================================================================
# Shared values
# ===========================================================================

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

# Image token budget for the vision projector. The floor keeps small images
# legible; the ceiling bounds prefill cost per image.
IMAGE_TOKEN_ARGS = ["--image-min-tokens", "1024", "--image-max-tokens", "2048"]

# Speculative decoding from the GGUF's own MTP head. Draft length 2: longer
# drafts from a single MTP layer lose acceptance faster than they gain tokens.
MTP_ARGS = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]


def effort(level: str) -> dict:
    """Per-request reasoning effort, injected by llama-swap into the chat template.

    It must be a request parameter, not `--chat-template-kwargs` in extra_args:
    that is how entries sharing weights differ, and the JSON quoting it needs on
    a command line was mangled once already.
    """
    return {"chat_template_kwargs": {"reasoning_effort": level}}


# ===========================================================================
# Qwen3.8-27B, vLLM XPU (GPTQ-Int4 with MTP speculative decoding)
# ===========================================================================

QWEN38_VLLM = Model(
    id="qwen38-vllm",
    name="Qwen3.8-27B GPTQ-Int4 · vLLM XPU · MTP2",
    engine="vllm",
    # Safetensors, not GGUF: llama.cpp's converter drops the mtp.* tensors
    # this checkpoint exists for. SergiioB's GPTQ-Int4, mtp.* at BF16, rev 9d189a60.
    weights="Qwen3.8-27B-GPTQ-Int4-MTP/model.safetensors.index.json",
    context=65536,
    max_output=32768,
    # What vLLM claims, not the 16.6 GB of weights: it takes
    # gpu-memory-utilization of the card at load and holds it.
    vram_gb=28,
    # Card 0 on purpose: vLLM's all-or-nothing claim would make it exclusive
    # with the SYCL1 models. The launcher's ZE_AFFINITY_MASK=0 must agree.
    device="SYCL0",
    ttl=3600,  # cold start is ~93 s without the compile cache, 12.7 s with it
    reasoning_field="reasoning",  # vLLM's field name, not "reasoning_content"
    # No llama-server CLI to map a sampler onto, so it rides in every request.
    request_params={"temperature": 1.0, "top_p": 0.95, "top_k": 20},
    notes=(
        "vLLM in Docker, not llama.cpp. Confirm 'XPUwNa16LinearKernel for "
        "AutoGPTQLinearMethod' in the startup log: without it the XMX integer path "
        "is off and the server runs at half speed with no error. MTP needs the two "
        "patches in vendor/vllm-xpu-mtp. GPTQ-Int4 quality vs the GGUF is unverified."
    ),
    # Plain bash. The generated header defines MODEL_ID, MODEL_DIR, CONTEXT and
    # REPO_ROOT; the image is pinned by digest because the MTP patches target it.
    launcher=r"""
PORT="${1:?usage: $0 PORT}"
IMAGE=vllm/vllm-openai-xpu@sha256:f01e24f6c7ff01f1e0662234255a1372297d1dbd89d003cf13c8fad3eab1ba4f
CONTAINER="vllm-$MODEL_ID"
PATCHES="$REPO_ROOT/vendor/vllm-xpu-mtp"

# MTP on B70 needs two monkeypatches to the nightly image (docs/findings.md).
for patch in patch_mtp_nightly.py patch_mtp_boundary.py; do
  if [[ ! -r "$PATCHES/$patch" ]]; then
    echo "FATAL: $PATCHES/$patch missing; see vendor/vllm-xpu-mtp/README.md" >&2
    exit 1
  fi
done

# A SIGKILLed run leaves the container name taken, and the next start fails
# with a name conflict that looks nothing like the real problem.
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true

serve_args=(
  /model
  --served-model-name "$MODEL_ID"
  --max-model-len "$CONTEXT"
  --port 8000
  --quantization gptq --dtype float16
  --kv-cache-dtype fp8
  --gpu-memory-utilization 0.88     # 0.90 without MTP; the draft buffers need the rest
  --max-num-seqs 8 --max-num-batched-tokens 8192
  --language-model-only
  --enable-auto-tool-choice
  --tool-call-parser qwen3_coder    # Qwen3.8 emits XML tool calls; "hermes" leaves them in content
  --reasoning-parser qwen3
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}'
)

# /dev/dri is both a device and a bind mount: oneCCL opens it by path and dies
# in ze_fd_manager without the mount, even at tensor-parallel size 1.
exec docker run --rm --name "$CONTAINER" \
  --device /dev/dri -v /dev/dri:/dev/dri:ro \
  --group-add "$(stat -c %g /dev/dri/renderD128)" \
  -v "$MODEL_DIR/Qwen3.8-27B-GPTQ-Int4-MTP:/model:ro" \
  -v "$HOME/.cache/vllm-xpu:/cache" \
  -v "$PATCHES:/patches:ro" \
  -p "127.0.0.1:$PORT:8000" \
  -e VLLM_CACHE_ROOT=/cache \
  -e VLLM_TARGET_DEVICE=xpu \
  -e ZE_FLAT_DEVICE_HIERARCHY=COMPOSITE \
  -e ZE_AFFINITY_MASK=0 \
  -e B70_MTP_BF16_DRAFT=1 \
  -e VLLM_XPU_ENABLE_XPU_GRAPH=1 \
  -e PYTORCH_ALLOC_CONF=expandable_segments:True \
  --entrypoint bash "$IMAGE" \
  -lc 'set -e
       python /patches/patch_mtp_nightly.py
       python /patches/patch_mtp_boundary.py
       exec vllm serve "$@"' vllm-serve "${serve_args[@]}"
""",
)

# ===========================================================================
# Qwen3.8 Flash-Next 125B-A6B (arch qwen4exp), UD-IQ3_XXS, both cards
# ===========================================================================


def flash_next(level: str) -> Model:
    """One entry per reasoning effort. They share weights, so switching reloads."""
    return Model(
        id=f"qwen38-flash-next-{level}",
        name=f"Qwen3.8 Flash-Next 125B-A6B IQ3_XXS · {level}",
        arch="qwen4exp",
        weights="Qwen3.8-Flash-Next/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf",
        mmproj="Qwen3.8-Flash-Next/mmproj-F16.gguf",
        vision=True,
        context=65536,
        max_output=32768,
        # Weights on the GPUs only; the ~29 GB n-gram (PLE) table stays in host RAM.
        vram_gb=52,
        device=None,  # needs both cards
        # The architecture's hard limits, all enforced by `lai check`:
        ubatch=2048,  # its sparse-attention budget; 2049 aborts with DEVICE_LOST
        kv_type=None,  # f16 only
        load_mode=None,  # mmap only; pinning the PLE table exceeds 64 GB of RAM
        ttl=3600,  # an 82 GB cold load; the default idle eviction makes it feel broken
        reasoning_field="reasoning_content",
        sampler={k: v for k, v in QWEN_THINKING_SAMPLER.items() if "penalty" not in k},
        request_params=effort(level),
        extra_args=[
            # Keep the 51B n-gram embedding table in host RAM; -ngl 99 would try to
            # put all of it on the cards. Never combine with cpu_moe_layers, which
            # already places this tensor: doing both wastes ~11 GB of VRAM.
            "-ot", r"per_layer_token_embd\.weight=CPU",
            *IMAGE_TOKEN_ARGS,
        ],
        notes=(
            "qwen4exp: 3 of 4 layers gated delta-net, the 4th Qwen Sparse Attention with a "
            "2048-token budget. Short prompts never reach the sparse path, so only the "
            "long-prefill smoke rung tests it. Do not use --slot-save-path: restores are "
            "accepted and never reused, so every request re-prefills."
        ),
    )


# ===========================================================================
# Qwen3.8-27B (dense), UD-Q5_K_XL, one card, MTP speculative decoding
# ===========================================================================


def qwen38_27b(card: str, level: str) -> Model:
    """The same 21 GB model pinned to either card, so two can run at once
    (e.g. an orchestrator and a subagent). Medium effort carries no suffix."""
    suffix = "" if level == "medium" else f"-{level}"
    return Model(
        id=f"qwen38-27b-c{card[-1]}-mtp{suffix}",
        name=f"Qwen3.8-27B Q5_K_XL · {card} · MTP · {level}",
        weights="Qwen3.8-27B/Qwen3.8-27B-UD-Q5_K_XL.gguf",
        mmproj="Qwen3.8-27B/mmproj-F16.gguf",
        vision=True,
        context=65536,
        max_output=32768,
        vram_gb=21,
        device=card,
        reasoning_field="reasoning_content",
        sampler=QWEN_THINKING_SAMPLER,
        request_params=effort(level),
        extra_args=[*MTP_ARGS, *IMAGE_TOKEN_ARGS],
        notes=(
            "MTP drafting combined with image input is untested; if vision output looks "
            "wrong, compare against a run without MTP_ARGS at temp 0."
        ),
    )


# ===========================================================================
# Qwen3.6-35B-A3B (MoE), UD-Q4_K_XL, one card, MTP
# ===========================================================================

QWEN36_MOE = Model(
    id="qwen36-moe-c1-mtp",
    name="Qwen3.6-35B-A3B Q4_K_XL · SYCL1 · MTP",
    weights="Qwen3.6-35B-A3B-MTP/UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
    context=32768,
    max_output=16384,
    vram_gb=21,
    device="SYCL1",
    reasoning_field="reasoning_content",
    sampler=QWEN_THINKING_SAMPLER,
    request_params=effort("medium"),
    extra_args=MTP_ARGS,
)

# ===========================================================================
# Qwen4-35B-A3B (MoE, arch qwen4exp), UD-Q4_K_XL, one card, sparse attention
# ===========================================================================

# Thinking-mode preset from the Qwen4 model card (2026-12-04). It publishes no
# separate coding preset and says to use thinking mode for coding and agents.
QWEN4_THINKING_SAMPLER = {
    "temp": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repeat_penalty": 1.0,
}


def qwen4_35b(card: str, level: str) -> Model:
    """Efforts are xhigh, high (the template's default), low, off. High carries no suffix.
    Pinned to either card so SYCL0 can host J.A.R.V.I.S. while SYCL1 runs a coding agent."""
    suffix = "" if level == "high" else f"-{level}"
    return Model(
        id=f"qwen4-35b-c{card[-1]}{suffix}",
        name=f"Qwen4-35B-A3B Q4_K_XL · {card} · sparse attn · {level}",
        # Same architecture as Flash-Next, so its qwen4exp rules in `lai check`
        # apply (ubatch <= 2048, f16 KV, mmap).
        arch="qwen4exp",
        # Patched llama.cpp: b12973 (59b716523, which has Qwen4 support, PR #33626)
        # plus the PLE-conv fix (70b9b7359) and a SYCL TOP_K_MASK kernel (e701fdb22),
        # branch sycl-top-k-mask. Unpatched, any ubatch of 1024+ tokens crashes the
        # server (docs/findings.md).
        # ARCH_MIN_BUILD keys on the arch, which Flash-Next shares, so it can't
        # enforce this; the pin here does.
        llama_server=HOME / "llama.cpp-qwen4/build-host/bin/llama-server",
        # Shard 1 (24.7 GB) is the model; shard 2 (11.5 GB) is the IQ4_NL engram
        # (n-gram/PLE table), kept in host RAM by the -ot below.
        weights="Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        mmproj="Qwen4-35B-A3B/mmproj-F16.gguf",
        vision=True,
        context=131072,
        max_output=65536,
        # Estimate: 24.7 GB shard 1 + 0.9 projector + f16 KV (only the 10
        # sparse-attention layers of 40 keep one, ~20 KB/token) + compute buffers.
        vram_gb=29,
        device=card,
        # Decode attends to the ~2k cells the indexer picks instead of the whole
        # cache: 72 vs 66 tok/s at 22k context, 70 vs 58 at 44k. Off by default
        # in llama.cpp. No MTP: on agent prompts it accepted ~50% of drafts and
        # was slower than no MTP, dense or sparse (docs/findings.md).
        env={"GGML_SYCL_SPARSE_FA": "1"},
        ttl=3600,
        reasoning_field="reasoning_content",
        sampler=QWEN4_THINKING_SAMPLER,
        request_params=effort(level),
        extra_args=[
            "-ot", r"per_layer_token_embd\.weight=CPU",
            # The vision encoder gives wrong colours on SYCL with b12973 (solid
            # blue -> "White", green -> "Pink" at temp 0) and correct ones on CPU.
            # Costs ~5 s per image.
            "--no-mmproj-offload",
            *IMAGE_TOKEN_ARGS,
        ],
        notes=(
            "Patched llama.cpp (~/llama.cpp-qwen4: PLE-conv fix, SYCL top-k mask). Sparse attention on via "
            "GGML_SYCL_SPARSE_FA=1; no MTP (slower on agent prompts). Vision encoder on "
            "CPU: SYCL misreads colours on this build. vram_gb is an estimate."
        ),
    )


# ===========================================================================
# Inkling 2 Mini (MoE, 26.4B / 3.4B active, middle 12 layers looped 3x), Q5_K_M
# ===========================================================================

INKLING2_MINI = Model(
    id="inkling2-mini-c1",
    # Parked 2026-12-04: decode 10.9 tok/s at ~2.8k context, ~6 at 24k, against
    # 32-39 for Qwen3.8-27B on the same card (docs/findings.md).
    enabled=False,
    name="Inkling 2 Mini Q5_K_M · SYCL1 · medium",
    arch="inkling2_loop",
    # inkling2_loop is newer than the shared build (b11783 lacks it); this
    # build is b12973, from llama.cpp-master at 59b716523 (2026-12-03).
    llama_server=HOME / "llama.cpp-master/build-inkling/bin/llama-server",
    weights="Inkling-2-Mini/Inkling-2-Mini-Q5_K_M.gguf",
    mmproj="Inkling-2-Mini/mmproj-Inkling-2-Mini-f16.gguf",
    vision=True,
    context=65536,
    max_output=32768,
    # Estimate, not yet measured: 19.8 GiB weights + 0.6 projector + ~2 GiB f16 KV
    # at 64k (only 1 layer in 6 is full attention; the rest slide over 1024 tokens).
    vram_gb=24,
    device="SYCL1",
    reasoning_field="reasoning_content",
    # The GGUF sets temp 1.0 and the model card publishes nothing else, so only
    # temp is pinned; the other samplers are llama.cpp's defaults.
    sampler={"temp": 1.0},
    # The template maps names to numbers (medium 0.7, high 0.9 = its default).
    # Medium, because the model card warns of repetitive reasoning loops.
    request_params=effort("medium"),
    notes=(
        "Per-model llama.cpp build (build-inkling). Unmeasured on B70: vram_gb is an "
        "estimate and the sampler is the GGUF's temp only. Model card: reasoning can "
        "loop, especially when debugging; minimum effort does not disable it."
    ),
)

# ===========================================================================
# Nanbeige4.3-3B (dense, looped transformer, 3B non-embedding), Q8_0, one card
# ===========================================================================

# "Agentic and tool-use" preset from the model card (2026-12-09). The card's
# chat/reasoning preset is temp 0.6; it publishes no min_p or penalties, so
# those are pinned to neutral values like the Qwen presets.
NANBEIGE_AGENT_SAMPLER = {
    "temp": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repeat_penalty": 1.0,
}

NANBEIGE43_3B = Model(
    id="nanbeige43-3b-c0",
    name="Nanbeige4.3-3B Q8_0 · SYCL0",
    arch="nanbeige",
    weights="Nanbeige4.3-3B/Nanbeige4.3-3B-Q8_0.gguf",
    # The card claims 512K; start at 128k until long prefill is measured here.
    context=131072,
    max_output=65536,  # the card's agentic max_new_tokens
    # Estimate: 4.4 GB weights + f16 KV + compute buffers. The card suggests a
    # q8_0/q5_1 KV cache; f16 is kept because 4-bit KV broke tool-call JSON
    # here (docs/findings.md) and the cache is cheap at 3B.
    vram_gb=9,
    device="SYCL0",
    reasoning_field="reasoning_content",
    sampler=NANBEIGE_AGENT_SAMPLER,
    # Card: preserve_thinking=True for multi-turn tool use and coding agents.
    # Thinking is on by default (enable_thinking).
    request_params={"chat_template_kwargs": {"preserve_thinking": True}},
    # Shared b11783 build loads it and passes every smoke rung (2026-12-09):
    # decode 61 tok/s short, 24 at 20k; prefill 646 tok/s at 20k (docs/findings.md).
    notes=(
        "Passes smoke on the shared build. Decode 61 tok/s short, 24 at 20k; prefill "
        "646 tok/s at 20k. vram_gb is an estimate (not yet read)."
    ),
)

# ===========================================================================
# The registry. Order is display order in `lai ls` and the opencode picker.
# ===========================================================================

MODELS: list[Model] = [
    QWEN38_VLLM,
    flash_next("medium"),
    flash_next("low"),
    qwen38_27b("SYCL0", "xhigh"),
    qwen38_27b("SYCL1", "xhigh"),
    qwen38_27b("SYCL0", "medium"),
    qwen38_27b("SYCL1", "medium"),
    QWEN36_MOE,
    qwen4_35b("SYCL0", "high"),
    qwen4_35b("SYCL0", "low"),
    qwen4_35b("SYCL1", "high"),
    qwen4_35b("SYCL1", "low"),
    INKLING2_MINI,
    NANBEIGE43_3B,
]
