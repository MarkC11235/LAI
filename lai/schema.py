"""The registry schema: what `models.py` is allowed to say.

`models.py` is data. This module is the contract that data must satisfy, and
the one place a reader learns what a field does: every field names the
llama-server flag, llama-swap key, or opencode setting it becomes.

Nothing here touches the filesystem or the network, so the schema can be
imported anywhere (tests, CI) without the GPUs or the toolchain present.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

HOME = Path.home()

Engine = Literal["llama.cpp", "vllm", "sd.cpp", "strata", "xe-serve", "nemo"]
ENGINES: tuple[str, ...] = ("llama.cpp", "vllm", "sd.cpp", "strata", "xe-serve", "nemo")

Modality = Literal["text", "image", "video"]
MODALITIES: tuple[str, ...] = ("text", "image", "video")

# "row" and "tensor" are valid llama.cpp values; they are listed so that
# `lai check` can reject them with the reason, rather than as unknown values.
SplitMode = Literal["layer", "none", "row", "tensor"]
SPLIT_MODES: tuple[str, ...] = ("layer", "none", "row", "tensor")

FlashAttn = Literal["on", "off", "auto"]
FLASH_ATTN_MODES: tuple[str, ...] = ("on", "off", "auto")

LoadMode = Literal["none", "mmap", "mlock", "mmap+mlock", "dio"]
LOAD_MODES: tuple[str, ...] = ("none", "mmap", "mlock", "mmap+mlock", "dio")


@dataclass(frozen=True)
class Peer:
    """A remote llama-swap compute node proxied by this machine's llama-swap.

    The main box reads the peer's own registry (`registry`, relative to repo root)
    so context limits, vision, reasoning fields, and output caps come from one
    definition and cannot drift.
    """

    url: str
    """Remote llama-swap base URL (e.g. 'https://mark-hp.<tailnet>.ts.net:9443')."""
    registry: str
    """Path to the peer's registry file, relative to repo root (e.g. 'hosts/mark-HP.py')."""
    models: tuple[str, ...] = ()
    """Optional allow-list of model ids on the peer; empty takes every enabled text model."""
    label: str = ""
    """Optional display label for clients (defaults to the registry filename stem, e.g. 'mark-HP')."""


@dataclass(frozen=True)
class Settings:
    """Machine-level configuration shared by every model."""

    # --- toolchain ------------------------------------------------------------
    llama_server: Path = HOME / "llama.cpp/build/bin/llama-server"
    sd_server: Path = HOME / "sd.cpp-bin/sd-server"
    """Default sd-server binary for engine='sd.cpp' (built via host-setup/12-build-sd-cpp.sh)."""
    oneapi_setvars: Path | None = None
    """Sourced before every llama-server start. Set it for a SYCL build
    (e.g. /opt/intel/oneapi/setvars.sh); leave None for builds that need no
    toolchain environment, such as CUDA or CPU."""
    model_dir: Path = HOME / "models"
    """Root that `Model.weights`, `Model.mmproj`, and `Model.ple` are relative to."""

    # --- proxy (llama-swap) ---------------------------------------------------
    listen_host: str = "127.0.0.1"
    """Deliberately loopback: llama-swap has no authentication."""
    listen_port: int = 9090
    """The only inference URL any client uses."""
    backend_start_port: int = 10001
    """llama-swap hands each backend a ${PORT} counting up from here."""
    health_timeout_s: int = 900
    """Cold loads of 80+ GB off a cold page cache need minutes, not the default 120 s."""
    idle_ttl_s: int = 1800
    """Unload a model after this many idle seconds unless the model sets `ttl`."""
    activity_db: Path = HOME / ".local/state/llama-swap/activity.db"

    # --- hardware ---------------------------------------------------------------
    cards: dict[str, float] = field(default_factory=dict)
    """Usable GiB per card, keyed by llama.cpp device name (`llama-server
    --list-devices`: SYCL0, CUDA0, ...), in device order. Subtract what the
    display or other processes hold. Drives `device` validation, the per-card
    size check, and the co-residency matrix. Required: `lai check` rejects an
    empty mapping."""

    # --- opencode -----------------------------------------------------------------
    opencode_config: Path = HOME / ".config/opencode/opencode.json"
    default_model: str = ""
    """opencode's startup model. Must be an enabled model id."""
    small_model: str = ""
    """Used for session titles. Keep it local so nothing leaves the machine."""
    opencode_extra: dict = field(default_factory=dict)
    """Deep-merged into the generated opencode.json: `mcp`, `permission`, ...
    Anything added by hand to the installed file is lost on the next `lai gen`,
    so it belongs here instead."""

    # --- compute peers ----------------------------------------------------------
    peers: dict[str, Peer] = field(default_factory=dict)
    """Remote llama-swap compute nodes keyed by short peer id (e.g. 'hp')."""
    voice_peers: dict[str, str] = field(default_factory=dict)
    """Voice nodes J.A.R.V.I.S. tries for STT/TTS, in order, before the local
    containers: name -> tailnet base URL (e.g. {'victus':
    'https://mark-victus.<tailnet>.ts.net'}). Separate from `peers`: a voice
    node need not serve LLMs. Each serves Speaches, Piper and Chatterbox at the
    local ports over HTTPS (:8001/:8003/:8004; host-setup/18-voice-node.sh).
    Read by J.A.R.V.I.S. at startup; `lai gen` renders nothing for it."""

    @property
    def base_url(self) -> str:
        return f"http://{self.listen_host}:{self.listen_port}"


@dataclass(frozen=True)
class Model:
    """One servable model. `id` is its routing key everywhere."""

    # --- identity -------------------------------------------------------------------
    id: str
    """Routing key: llama-swap model key, llama-server alias (-a), opencode model
    id, vLLM --served-model-name. Renaming it breaks every client that uses it."""
    name: str
    """Display name in the llama-swap UI and opencode's model picker."""
    weights: str
    """Path relative to `Settings.model_dir`; globs allowed. For split GGUFs,
    point at shard 1 (llama.cpp finds the rest). For vLLM, any file inside the
    checkpoint directory, used only to confirm the download exists."""
    context: int
    """Total context (-c). See `slot_context` for what one request gets."""
    vram_gb: float
    """Approximate GiB the model occupies on its card(s). For vLLM this is what it
    *claims* (gpu-memory-utilization x card), not the weight size."""

    engine: Engine = "llama.cpp"
    modality: Modality = "text"
    """Primary output modality: 'text' (LLM), 'image', or 'video'. Non-text models
    are excluded from opencode.json and J.A.R.V.I.S.'s chat model picker."""
    enabled: bool = True
    notes: str = ""
    """Shown in the llama-swap UI. What an operator needs at a glance; the
    evidence belongs in docs/findings.md."""

    # --- placement ------------------------------------------------------------------
    device: str | None = None
    """A key of `Settings.cards` (--device) to pin the model to one card; pinned
    models on different cards may run concurrently. None = needs every card and
    runs alone."""
    arch: str | None = None
    """GGUF `general.architecture`. Enables architecture-specific rules in
    `lai check` (see lai/checks.py)."""

    # --- llama-server (engine="llama.cpp") --------------------------------------------
    llama_server: Path | None = None
    """A different llama-server binary for this model only, e.g. a fork that adds
    a quant format mainline lacks. None = `Settings.llama_server`. The model
    gets its own generated wrapper, so the fork never touches other models."""
    gpu_layers: int = 99  # -ngl
    split_mode: SplitMode = "layer"  # -sm
    flash_attn: FlashAttn = "on"  # -fa
    cpu_moe_layers: int = 0  # --n-cpu-moe; 0 keeps every expert on the GPU
    load_mode: LoadMode | None = None  # --load-mode; None = llama.cpp default (mmap)
    kv_type: str | None = None  # -ctk / -ctv, e.g. "q8_0"; None = f16
    ubatch: int = 2048  # -ub
    batch: int = 4096  # -b
    parallel: int = 1  # --parallel; slots share `context` equally
    mmproj: str | None = None  # --mmproj, relative to Settings.model_dir
    ple: str | None = None
    """--ple, relative to Settings.model_dir. Extra per-layer n-gram embedding (engram)
    GGUF shard (e.g. Qwen4's `engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file`); overrides
    the bundled shard 2 when present (llama.cpp #31185 / #33626)."""
    sampler: dict[str, float | int | str] = field(default_factory=dict)
    """Server-side sampling defaults, emitted as `--<key> <value>`. Keys may use
    `_` or `-` (`top_p` becomes --top-p)."""
    extra_args: list[str] = field(default_factory=list)
    """Appended to the llama-server command, one argv token per item, exactly as
    subprocess would take them: ["-ot", r"blk\\.0\\.=CPU"]. Flags that a field
    above already controls are rejected by `lai check`."""
    env: dict[str, str] = field(default_factory=dict)
    """Environment variables for this model's llama-server process only, set by
    llama-swap (its per-model `env`): backend switches that have no CLI flag,
    e.g. {"GGML_SYCL_SPARSE_FA": "1"}. They do not reach a vLLM container; put
    those in its launcher's `docker run -e`."""

    xe_root: Path | None = None
    """Prepared xe-serve bundle. Contains xe-serve, kernels/, a staged directory
    named after the routing key and writable expert profiles. For this engine
    weights points to the first EXL3 shard, with engram/ beside its directory.
    extra_args carries the measured offload and drafting settings."""

    # --- Strata (engine="strata", native SYCL Flash-Next) --------------------------
    strata_root: Path = HOME / "strata/4f07a6b182"
    """Pinned source, env and build directories. The engine runs in the foreground."""
    strata_data: str = "strata/flash-next-iq4-xs"
    """Prepared pack/ and rt/ relative to Settings.model_dir. weights names GGUF
    shard one and ple names the shard containing the n-gram table. extra_args
    carries Strata engine flags and sampler supplies the JSON sampling defaults."""

    # --- NemoChonkXe2 (engine="nemo", native SYCL Mistral 5 Nano) -------------------------
    nemo_server: Path | None = None
    """The nemo_serve binary (built by host setup 17). weights names params.json in
    the model directory; the server is given that directory. It starts through the
    oneAPI wrapper. `parallel` is its --sessions: each session gets the full
    `context`, and the KV pool (--kv-gb in extra_args) is shared between them."""

    # --- vLLM (engine="vllm") -----------------------------------------------------------
    launcher: str | None = None
    """Bash body of the generated gen/vllm-<id>.sh. llama-swap runs it with the
    backend port as $1. The generated header defines $MODEL_ID, $MODEL_DIR,
    $CONTEXT and $REPO_ROOT from this registry; use them instead of repeating
    the values."""

    # --- stable-diffusion.cpp (engine="sd.cpp") -----------------------------------------
    sd_server: Path | None = None
    """A different sd-server binary for this model only. None = `Settings.sd_server`."""
    sd_high_noise_model: str | None = None
    """--high-noise-diffusion-model, relative to Settings.model_dir (e.g. Wan 2.2 A14B)."""
    sd_vae: str | None = None
    """--vae, relative to Settings.model_dir."""
    sd_llm: str | None = None
    """--llm, relative to Settings.model_dir (LLM text encoder, e.g. Z-Image / Qwen-Image)."""
    sd_llm_vision: str | None = None
    """--llm_vision, relative to Settings.model_dir (vision projector for Qwen-Image edit)."""
    sd_t5xxl: str | None = None
    """--t5xxl, relative to Settings.model_dir (T5 / UMT5-XXL encoder for FLUX and Wan)."""
    sd_clip_l: str | None = None
    """--clip_l, relative to Settings.model_dir (CLIP-L encoder for FLUX)."""
    sd_diffusion_fa: bool = True
    """--diffusion-fa: flash attention inside the diffusion transformer."""
    sd_vae_tiling: bool = True
    """--vae-tiling: tile VAE decode so 1024x1024+ conv2d IM2COL doesn't overflow SYCL's
    default -fsycl-id-queries-range=int limit (docs/findings.md)."""
    sd_offload_cpu: bool = False
    """--offload-to-cpu: stream model weights from host RAM when a model exceeds VRAM."""
    sd_check_endpoint: str = "/"
    """llama-swap checkEndpoint polled while sd-server loads weights."""

    # --- client-facing ----------------------------------------------------------------
    max_output: int = 8192
    """opencode's output-token budget (limit.output)."""
    tools: bool = True
    """Advertised to clients, and gates the tool-call smoke rung."""
    vision: bool = False
    """Advertise image input. llama.cpp models also need `mmproj`."""
    reasoning_field: str | None = None
    """Response field carrying reasoning text: "reasoning_content" (llama.cpp)
    or "reasoning" (vLLM). Without it opencode shows reasoning-only turns as blank."""
    request_params: dict = field(default_factory=dict)
    """Merged into every request body by llama-swap (setParams). Lets entries
    that share weights differ per request, e.g. reasoning effort."""
    ttl: int | None = None
    """Idle seconds before unload. None = the proxy-wide `Settings.idle_ttl_s`."""

    @property
    def slot_context(self) -> int:
        """Context available to a single request: llama-server divides `context`
        evenly across `parallel` slots. This, not `context`, is opencode's limit.
        nemo sessions each get the whole context."""
        if self.engine == "nemo":
            return self.context
        return self.context // max(1, self.parallel)
