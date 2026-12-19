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

from lai.schema import Model, Peer, Settings

HOME = Path.home()
REPO_ROOT = Path(__file__).resolve().parent

# ===========================================================================
# Machine and client settings
# ===========================================================================


# LAI's own loopback services, which have no auth (llama-swap logs, mcpo tools,
# TTS/STT, SearXNG) or are the user's chat apps. The Playwright MCP browser runs
# on this host, so without this a prompt-injected page could have the agent
# browse them. Only these ports are listed: the agent still loads dev servers it
# builds on other localhost ports. Playwright says origin lists are not a
# security boundary (redirects bypass them); this is defense in depth.
LAI_SERVICE_PORTS = (3000, 3100, 4096, 5000, 8001, 8002, 8003, 8004, 8888, 9090)
PLAYWRIGHT_BLOCKED_ORIGINS = ";".join(
    [
        f"{scheme}://{host}:{port}"
        for scheme in ("http", "https")
        for host in ("127.0.0.1", "localhost", "[::1]")
        for port in LAI_SERVICE_PORTS
    ]
    + ["http://100.100.100.100:*", "https://100.100.100.100:*"]  # Tailscale local API
)

SETTINGS = Settings(
    # b10729. qwen4exp (Flash-Next) needs b10664+; `lai check` verifies it.
    llama_server=HOME / "llama.cpp-bin/llama-server",
    # SYCL build: every llama-server needs oneAPI's runtime on its library path.
    oneapi_setvars=Path("/opt/intel/oneapi/setvars.sh"),
    # 2x Arc Pro B70. SYCL0 drives the display and loses ~1 GiB.
    cards={"SYCL0": 31.0, "SYCL1": 32.0},
    default_model="qwen4-35b-c1",
    small_model="qwen4-35b-c0",  # session titles on SYCL0 so SYCL1 stays unblocked
    peers={
        # Remote CUDA compute nodes over private Tailscale Serve HTTPS (docs/compute-nodes-plan.md).
        "hp": Peer(
            url="https://mark-hp.tail2503b4.ts.net:9443",
            registry="hosts/mark-HP.py",
        ),
        # mark-Victus is not an LLM peer while it is J.A.R.V.I.S.'s voice node: its
        # RTX 4050 holds Whisper large-v3-turbo, Kokoro and Chatterbox fp16 (decided
        # 2026-12-19, docs/peer-roles-plan.md). Its registry, hosts/mark-Victus.py,
        # keeps the measured LLM entries for when that changes.
    },
    # J.A.R.V.I.S. tries STT/TTS on these nodes in order, then the local containers
    # (host-setup/18-voice-node.sh).
    voice_peers={"victus": "https://mark-victus.tail2503b4.ts.net"},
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
                    "--blocked-origins", PLAYWRIGHT_BLOCKED_ORIGINS,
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
                    "LDR_LLM_MODEL": "qwen4-35b-c1",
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


def effort(level: str) -> dict:
    """Per-request reasoning effort, injected by llama-swap into the chat template.

    It must be a request parameter, not `--chat-template-kwargs` in extra_args:
    that is how entries sharing weights differ, and the JSON quoting it needs on
    a command line was mangled once already.
    """
    return {"chat_template_kwargs": {"reasoning_effort": level}}


# ===========================================================================
# Qwen3.8 Flash-Next 125B-A6B (arch qwen4exp), UD-IQ4_XS, both cards
# ===========================================================================


QWEN38_FLASH_NEXT = Model(
    id="qwen38-flash-next",
    name="Qwen3.8 Flash-Next 125B-A6B IQ4_XS · dual B70 · sparse attn · adaptive",
    arch="qwen4exp",
    # Patched b12973 (~/llama.cpp-qwen4): PLE-conv elementwise fix (70b9b7359),
    # SYCL TOP_K_MASK kernel (e701fdb22), and --ple external engram support.
    llama_server=HOME / "llama.cpp-qwen4/build-host/bin/llama-server",
    weights="Qwen3.8-Flash-Next/UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf",
    mmproj="Qwen3.8-Flash-Next/mmproj-F16.gguf",
    vision=True,
    context=131072,
    max_output=32768,
    # ~60.4 GiB GPU weights minus 5 offloaded MoE expert layers (~6.0 GiB) = ~54.4 GiB on both
    # cards (62.6 GiB usable) + ~3.0 GiB f16 KV at 131k + compute buffers; the 26.8 GiB n-gram
    # (PLE) table + 5 MoE layers (~32.8 GiB total) stay in host RAM.
    vram_gb=60,
    device=None,  # needs both cards
    # The architecture's hard limits, all enforced by `lai check`:
    ubatch=2048,  # its sparse-attention budget; 2049 aborts with DEVICE_LOST
    # One slot: --parallel 2 measured slower in total and didn't stop a chat stalling
    # behind an agent's long prompt (docs/findings.md). Agents borrow the whole model
    # when J.A.R.V.I.S. is idle instead (the JARVIS coding target).
    kv_type=None,  # f16 only
    load_mode=None,  # mmap only; pinning the PLE table exceeds 64 GB of RAM
    # Decode attends to the ~2k cells the indexer picks instead of the whole KV cache.
    env={"GGML_SYCL_SPARSE_FA": "1"},
    ttl=3600,  # an 87 GiB cold load; the default idle eviction makes it feel broken
    reasoning_field="reasoning_content",
    sampler={k: v for k, v in QWEN_THINKING_SAMPLER.items() if "penalty" not in k},
    # Omit setParams so clients (e.g. J.A.R.V.I.S.) can switch off/low/medium/xhigh
    # per request with zero model reload; server default stays safe 'medium' via
    # --chat-template-kwargs (avoiding runaway 32k-token default 'xhigh' turns).
    request_params={},
    extra_args=[
        # Keep the 51B n-gram embedding table in host RAM, plus offload 5 of 48 MoE expert
        # layers (blk.20 & blk.21 on SYCL0, blk.45-47 on SYCL1 -> ~6.0 GiB freed balanced
        # across both cards so 131k f16 KV + compute buffers fit cleanly). Must be comma-separated
        # in a single `-ot` flag (repeated `-ot` keeps only the last value). Never combine with
        # cpu_moe_layers (`--n-cpu-moe`).
        "-ot", r"per_layer_token_embd\.weight=CPU,blk\.(20|21|45|46|47)\.ffn_.*_exps\.weight=CPU",
        # Bias split toward SYCL1 to offset SYCL0's ~1.2 GiB display VRAM overhead.
        "-ts", "47,53",
        # Vision encoder on CPU on b12973 (SYCL misreads colours; also frees ~0.86 GiB VRAM).
        "--no-mmproj-offload",
        "--chat-template-kwargs", '{"reasoning_effort":"medium"}',
        *IMAGE_TOKEN_ARGS,
    ],
    notes=(
        "qwen4exp on patched b12973 + GGML_SYCL_SPARSE_FA=1: 3 of 4 layers gated delta-net, "
        "the 4th Qwen Sparse Attention with a 2048-token budget. Supports zero-reload per-turn "
        "thinking control (enable_thinking=false for off, reasoning_effort=low|medium|xhigh). "
        "Do not use --slot-save-path: restores are accepted and never reused."
    ),
)


DEEPSEEK_FLASH_1214 = Model(
    id="deepseek-v41-flash-1214",
    name="DeepSeek V4.1 Flash 1214 · EXL3 2.5 · dual B70",
    engine="xe-serve",
    xe_root=REPO_ROOT / ".lai-local/ds1214",
    weights="DeepSeek-V4.1-Flash-1214/exl3-2.5/model-00001-of-00041.safetensors",
    context=131072,
    max_output=32768,
    vram_gb=59,
    ttl=600,
    tools=True,
    vision=False,
    reasoning_field="reasoning_content",
    extra_args=[
        "--pp", "auto", "--devices", "all", "--vram-reserve-mb", "1536",
        "--moe-host-gb", "28", "--dspark", "5",
    ],
    notes="Both B70s, 28 GiB host cache and NVMe offload. Prepare with host setup 15 and 16.",
)

# Native SYCL Strata, both B70s. Host setup 13 and 14 prepare the 4-bit pack.
# Serial draft depth 4 won the isolated trial. See docs/findings.md.
QWEN38_FLASH_NEXT_STRATA = Model(
    id="qwen38-flash-next-strata",
    name="Flash-Next IQ4_XS · Strata MTP 4 · dual B70 · text",
    engine="strata",
    weights=QWEN38_FLASH_NEXT.weights,
    ple=QWEN38_FLASH_NEXT.weights.replace("-00001-of-00004", "-00004-of-00004"),
    context=131072,
    max_output=QWEN38_FLASH_NEXT.max_output,
    vram_gb=62,
    ttl=600,
    tools=True,
    vision=False,
    reasoning_field="reasoning_content",
    sampler={"temperature": 0.6, "top_p": 0.95, "top_k": 20, "repetition_penalty": 1.05},
    extra_args=[
        "--expert-cache",
        "auto",
        "--stream-experts",
        "--prefill",
        "4096",
        "--spec",
        "4",
        "--spec-min-p",
        "0.5",
        "--kv",
        "fp16",
        "--vram-reserve-mib",
        "1024",
        "--pipeline-windows",
        "0",
        "--kv-resident",
        "32768",
    ],
)


# ===========================================================================
# GLM-5.3-Flash 320B-A18B (arch glm5-next), UD-IQ2_XXS, both cards + host RAM
# ===========================================================================

# Model card and GGUF defaults (2026-12-16): temp 1.0, top_p 0.95. Nothing else
# is published, so min_p and the penalties are pinned neutral like the other presets.
GLM53_SAMPLER = {
    "temp": 1.0,
    "top_p": 0.95,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repeat_penalty": 1.0,
}

GLM53_FLASH = Model(
    id="glm53-flash",
    # Trial as J.A.R.V.I.S.'s driver (2026-12-16).
    enabled=True,
    name="GLM-5.3-Flash 320B-A18B UD-IQ2_XXS · dual B70 + RAM · high",
    arch="glm5-next",
    # Shared build b10729 predates glm5-next (#27773, b11279). This patched
    # b12973 has it, plus the SYCL TOP_K_MASK kernel its DSA indexer uses.
    llama_server=HOME / "llama.cpp-qwen4/build-host/bin/llama-server",
    # Shard 1 is metadata only (9 MB); shards 2-4 hold the 94.8 GiB of tensors.
    weights="GLM-5.3-Flash/UD-IQ2_XXS/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.gguf",
    # 64k to start: J.A.R.V.I.S.'s turns are short, and context costs host RAM
    # this model can't spare. The KV cache itself is small (hybrid: 34 KDA
    # recurrent layers, 12 DSA layers with a K-only MLA cache).
    context=65536,
    max_output=32768,
    # GGUF tensor table: 6.2 GiB non-expert + 43 MoE layers of ~2.0 GiB experts.
    # Experts of blk 3-11 and 35-45 (~42 GiB) live in host RAM. The first load,
    # with blk 11 still on SYCL0, put 30.2 GiB on it (~3 GiB over the estimate)
    # and failed to allocate the KV cache with 261 MiB left (2026-12-16).
    vram_gb=60,
    device=None,  # needs both cards
    # Weights (95 GiB) exceed RAM, so mmap would page the CPU experts back in
    # from disk every token: DeepSeek V4-Flash ran 0.1 t/s that way vs 10 t/s
    # loaded (docs/findings.md).
    load_mode="none",
    # MLA puts all 64 query heads on one KV head, so SYCL's MKL flash attention
    # handles ubatch x 64 query rows per call. At -ub 2048 with the default 8192-row
    # score tile, the ~18k smoke prefill failed to grow the SYCL scratch pool
    # (fattn-mkl.cpp, 2026-12-16). A 1024 ubatch halves the full-size buffers, and
    # a 2048-row tile cuts the score buffers from 384 to 96 MiB.
    ubatch=1024,
    env={"GGML_SYCL_MKL_FA_Q_TILE": "2048"},
    ttl=3600,  # a ~95 GiB cold load
    reasoning_field="reasoning_content",
    sampler=GLM53_SAMPLER,
    # No setParams, so a client can still send reasoning_effort per request.
    request_params={},
    extra_args=[
        # Expert tensors split evenly between the two cards' layer ranges
        # (-ts 50,50 puts ~blk 0-22 on SYCL0 and 23-45 on SYCL1). blk.45 is the
        # NextN (MTP) block, which decode doesn't use without MTP. One comma-
        # separated -ot: a repeated -ot keeps only the last value.
        "-ot", r"blk\.([3-9]|1[01]|3[5-9]|4[0-5])\.ffn_.*_exps\.weight=CPU",
        "-ts", "50,50",
        # The template only accepts low|high and otherwise uses Max, which spends
        # very long reasoning on every turn. High is the default for requests that
        # name no effort (J.A.R.V.I.S. sends none for this model yet).
        "--chat-template-kwargs", '{"reasoning_effort":"high"}',
    ],
    notes=(
        "Trial driver for J.A.R.V.I.S. Patched b12973 (glm5-next + SYCL top-k mask). ~42 GiB "
        "of experts in host RAM, load-mode none; leaves ~3-8 GiB RAM free. Decode 15 tok/s at "
        "4k, 11.6 at 23k; prefill ~200 tok/s. 2-bit quality not yet measured."
    ),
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
    """Efforts are xhigh, high (the template's default), low, off. High carries no suffix
    and omits `setParams` so clients (e.g. J.A.R.V.I.S.) can vary `reasoning_effort`
    per request without reloading the model, while clients omitting it still get `high`.
    Pinned to either card so SYCL0 can host J.A.R.V.I.S. while SYCL1 runs a coding agent."""
    suffix = "" if level == "high" else f"-{level}"
    label_effort = "adaptive (default high)" if level == "high" else level
    return Model(
        id=f"qwen4-35b-c{card[-1]}{suffix}",
        name=f"Qwen4-35B-A3B Q4_K_XL · Q8_0 engram · {card} · sparse attn · {label_effort}",
        # Same architecture as Flash-Next, so its qwen4exp rules in `lai check`
        # apply (ubatch <= 2048, f16 KV, mmap).
        arch="qwen4exp",
        # Patched llama.cpp: b12973 (59b716523, which has Qwen4 support, PR #33626,
        # and --ple external engram support, PR #31185) plus the PLE-conv fix
        # (70b9b7359) and a SYCL TOP_K_MASK kernel (e701fdb22), branch sycl-top-k-mask.
        # Unpatched, any ubatch of 1024+ tokens crashes the server (docs/findings.md).
        # ARCH_MIN_BUILD keys on the arch, which Flash-Next shares, so it can't
        # enforce this; the pin here does.
        llama_server=HOME / "llama.cpp-qwen4/build-host/bin/llama-server",
        # Shard 1 (24.7 GB) is the model on GPU. The bundled shard 2 is an 11.5 GB
        # IQ4_NL engram (RMSE 0.0758 vs BF16); `--ple` overrides it with Unsloth's
        # 21.8 GB Q8_0 engram (RMSE 0.0053, 14x lower error, 0 GB VRAM cost, shared
        # across SYCL0/SYCL1 via OS mmap page cache in host RAM).
        weights="Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        ple="Qwen4-35B-A3B/engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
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
        request_params={} if level == "high" else effort(level),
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
# Muse Glimmer 1.5 30B (dense ~27.9B text + ~1.8B vision), official QAT INT4
# ===========================================================================

# Recommended sampling from Meta / model card.
MUSE_GLIMMER_SAMPLER = {
    "temp": 1.0,
    "top_p": 0.95,
    "top_k": 64,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repeat_penalty": 1.0,
}


def muse_glimmer_30b(card: str) -> Model:
    """One instance per B70 (SYCL0 + SYCL1) so two 30B agents never stall
    each other's prefills. Start with parallel=1; measure --parallel 2 later."""
    return Model(
        id=f"muse-glimmer-15-30b-c{card[-1]}",
        name=f"Muse Glimmer 1.5 30B · INT4 Q4_K · DFlash · {card}",
        arch="muse-glimmer",
        # b11783 (SETTINGS.llama_server) fails with "unknown pre-tokenizer type:
        # 'inkling2'". b12973 loads the text model + DFlash cleanly, but rejects
        # mmproj ("unknown projector type: muse-glimmer-1.5"), so vision is off.
        llama_server=HOME / "llama.cpp-master/build-inkling/bin/llama-server",
        weights="Muse-Glimmer-1.5-30B/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        vision=False,
        context=131072,
        parallel=1,
        max_output=32768,
        # Measured 19,184 MiB on 0000:07:00.0 at -c 131072 with DFlash.
        vram_gb=20,
        device=card,
        ttl=3600,
        tools=True,
        reasoning_field="reasoning_content",
        sampler=MUSE_GLIMMER_SAMPLER,
        extra_args=[
            "-md",
            str(HOME / "models/Muse-Glimmer-1.5-30B/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
            "--spec-type",
            "draft-dflash",
        ],
        notes=(
            "Official Meta QAT INT4 GGUF, text-only (b12973 lacks the "
            "muse-glimmer-1.5 vision projector). DFlash measured 72.3 tok/s vs "
            "32.7 tok/s without it (~4.8 s cold load, 19.2 GiB VRAM)."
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
# Image & video generation (stable-diffusion.cpp `sd-server`, SYCL1)
# ===========================================================================
# Build `sd-server` first with `bash host-setup/12-build-sd-cpp.sh`, download
# weights into ~/models/, then set `enabled=True` on the entries you want and
# run `lai check && lai gen && lai restart && lai smoke <id>`.
# Pinned to SYCL1 so J.A.R.V.I.S. stays resident on SYCL0 concurrently.

QWEN_IMAGE_21 = Model(
    id="qwen-image-21",
    enabled=True,
    name="Qwen-Image 2.1 Q8_0 · SYCL1 (quality + edit)",
    engine="sd.cpp",
    modality="image",
    vision=True,  # Qwen3VL-8B + mmproj enables /v1/images/edits as well as txt2img
    weights="qwen-image-2.1/qwen_image_2.1-Q8_0.gguf",
    sd_vae="qwen-image-2.1/vae/*.safetensors",
    sd_llm="qwen-image-2.1/Qwen3VL-8B-Instruct-Q8_0.gguf",
    sd_llm_vision="qwen-image-2.1/mmproj-Qwen3VL-8B-Instruct-F16.gguf",
    context=0,
    tools=False,
    vram_gb=20,
    device="SYCL1",
    ttl=600,
    extra_args=[
        "--cfg-scale", "2.5",
        "--flow-shift", "3.0",
        "--steps", "20",
        "--width", "1024",
        "--height", "1024",
    ],
    notes=(
        "Qwen-Image 2.1 Q8_0 with Qwen3VL-8B + vision mmproj via sd-server "
        "(/v1/images/generations & /v1/images/edits). vram_gb is an estimate."
    ),
)

Z_IMAGE_TURBO = Model(
    id="z-image-turbo",
    enabled=True,
    name="Z-Image Turbo Q8_0 · SYCL1 (fast)",
    engine="sd.cpp",
    modality="image",
    weights="Z-Image-Turbo/z_image_turbo-Q8_0.gguf",
    sd_vae="Z-Image-Turbo/split_files/vae/ae.safetensors",
    sd_llm="Z-Image-Turbo/Qwen3-4B-Instruct-2507-Q8_0.gguf",
    context=0,
    tools=False,
    vram_gb=14,
    device="SYCL1",
    ttl=600,
    extra_args=["--cfg-scale", "1.0", "--steps", "8", "--width", "1024", "--height", "1024"],
    notes=(
        "Fast 8-step daily-driver image model via sd-server (/v1/images/generations). "
        "vram_gb is an estimate."
    ),
)

FLUX1_DEV = Model(
    id="flux1-dev",
    enabled=False,
    name="FLUX.1-dev Q8_0 · SYCL1 (quality)",
    engine="sd.cpp",
    modality="image",
    weights="FLUX.1-dev/flux1-dev-Q8_0.gguf",
    sd_vae="FLUX.1-dev/ae.safetensors",
    sd_clip_l="FLUX.1-dev/clip_l.safetensors",
    sd_t5xxl="FLUX.1-dev/t5xxl_fp16.safetensors",
    context=0,
    tools=False,
    vram_gb=22,
    device="SYCL1",
    ttl=600,
    extra_args=[
        "--cfg-scale", "1.0",
        "--sampling-method", "euler",
        "--steps", "20",
        "--width", "1024",
        "--height", "1024",
    ],
    notes="Higher-quality image model via sd-server (/v1/images/generations). vram_gb is an estimate.",
)

WAN22_T2V = Model(
    id="wan22-t2v",
    enabled=True,
    name="Wan 2.2 T2V A14B Q4_K_M · SYCL1 (video)",
    engine="sd.cpp",
    modality="video",
    weights="Wan2.2-T2V-A14B/wan2.2_t2v_low_noise_14B_Q4_K_M.gguf",
    sd_high_noise_model="Wan2.2-T2V-A14B/wan2.2_t2v_high_noise_14B_Q4_K_M.gguf",
    sd_vae="Wan2.2-T2V-A14B/split_files/vae/wan_2.1_vae.safetensors",
    sd_t5xxl="Wan2.2-T2V-A14B/umt5-xxl-encoder-Q8_0.gguf",
    # Keep weights on SYCL1 (32 GB): with --offload-to-cpu, 832x480x33 took
    # 1860 s streaming 9 GB experts over PCIe x8 (docs/findings.md).
    sd_offload_cpu=False,
    context=0,
    tools=False,
    vram_gb=26,
    device="SYCL1",
    ttl=600,
    extra_args=["--cfg-scale", "3.5", "--flow-shift", "5.0"],
    notes=(
        "Wan 2.2 MoE high/low-noise video via sd-server (/upstream/wan22-t2v/sdcpp/v1/vid_gen). "
        "Runs resident on SYCL1 (32 GB) with --vae-tiling."
    ),
)

# NemoChonkXe2 with the full-VRAM patch: every expert on the two B70s, so it runs
# alone. Built and checked by host-setup/17-mistral-nano.sh build-full / check-full.
# Each of the 16 sessions gets the full 128K context and shares one KV pool;
# J.A.R.V.I.S. gives an agent per session (missions.target_capacity).
# Settings and limits from the 2026-12-19 trials in docs/findings.md.
MISTRAL_5_NANO = Model(
    id="mistral-5-nano",
    name="Mistral 5 Nano · NemoChonkXe2 full VRAM · dual B70 · 16 sessions",
    engine="nemo",
    nemo_server=REPO_ROOT / ".lai-local/nemo-full/build-aot/nemo_serve",
    weights="mistral-5-nano/params.json",
    context=131072,
    parallel=16,
    max_output=32768,
    vram_gb=62,
    ttl=600,
    tools=True,
    vision=False,
    reasoning_field="reasoning_content",
    env={"ONEAPI_DEVICE_SELECTOR": "level_zero:gpu"},
    extra_args=[
        "--gpus", "2", "--full-vram", "--no-vision",
        # The stock layout pins a 49.6 GB host expert mirror and failed on its
        # first request here; full VRAM holds every expert on the cards.
        "--vram-gb", "32",
        # Shared KV pool, ~5.2 KB per token: 3 GB holds 16 agents at 32K each.
        "--kv-gb", "3",
        # Engine defaults. With --swap-gb 0 the server aborted ("KV pool
        # exhausted") under 8 concurrent 32K agents; swap lets it park a long
        # session in host RAM instead. Not yet measured under that load.
        "--prefix-cache-gb", "4",
        "--swap-gb", "8",
    ],
    notes=(
        "Native SYCL NemoChonkXe2, full VRAM, MTP. ~100 tok/s alone, ~490 tok/s "
        "across 16 clients. Simultaneous long prompts are read one at a time."
    ),
)

# ===========================================================================
# The registry. Order is display order in `lai ls` and the opencode picker.
# ===========================================================================

MODELS: list[Model] = [
    QWEN38_FLASH_NEXT,
    QWEN38_FLASH_NEXT_STRATA,
    DEEPSEEK_FLASH_1214,
    MISTRAL_5_NANO,
    GLM53_FLASH,
    qwen4_35b("SYCL0", "high"),
    qwen4_35b("SYCL1", "high"),
    muse_glimmer_30b("SYCL0"),
    muse_glimmer_30b("SYCL1"),
    INKLING2_MINI,
    NANBEIGE43_3B,
    QWEN_IMAGE_21,
    Z_IMAGE_TURBO,
    FLUX1_DEV,
    WAN22_T2V,
]
