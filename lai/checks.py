"""`lai check`: reject registry configurations that are known to fail.

Every ERROR here is a failure that already happened on this hardware, and its
message says what happened. That is the bar for adding one: a rule without a
recorded failure behind it is an opinion, and opinions are WARNs.

Rules are plain generator functions that yield `Finding`s:

    registry rules   rule(registry, host)          whole-registry invariants
    model rules      rule(model, registry, host)   run once per enabled model

To add a rule: write the function, append it to the matching tuple at the
bottom of this file, add a test that triggers it (tests/test_checks.py), and
record the failure behind it in docs/findings.md.
"""

from __future__ import annotations

import enum
import ipaddress
import re
import urllib.parse
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace

from lai.host import Host
from lai.paths import LDR_ENV_FILE, wrapper_path
from lai.registry import Registry
from lai.schema import ENGINES, FLASH_ATTN_MODES, LOAD_MODES, MODALITIES, SPLIT_MODES, Model


class Severity(enum.Enum):
    ERROR = "FAIL"  # blocks `lai gen` unless --force
    WARN = "NOTE"  # printed; does not block


@dataclass(frozen=True)
class Finding:
    severity: Severity
    message: str
    model_id: str | None = None

    def __str__(self) -> str:
        return f"{self.model_id}: {self.message}" if self.model_id else self.message


def error(message: str) -> Finding:
    return Finding(Severity.ERROR, message)


def warn(message: str) -> Finding:
    return Finding(Severity.WARN, message)


def run(registry: Registry, host: Host) -> list[Finding]:
    """Every finding for the registry, errors first."""
    findings: list[Finding] = []
    for registry_rule in REGISTRY_RULES:
        findings.extend(registry_rule(registry, host))
    for model in registry.active():
        rules = COMMON_RULES + ENGINE_RULES.get(model.engine, ())
        for model_rule in rules:
            findings.extend(replace(f, model_id=model.id) for f in model_rule(model, registry, host))
    return sorted(findings, key=lambda f: f.severity is not Severity.ERROR)


def has_errors(findings: Iterable[Finding]) -> bool:
    return any(f.severity is Severity.ERROR for f in findings)


# ===========================================================================
# Registry rules
# ===========================================================================

# Architectures newer than some builds: the first llama.cpp build that has them.
ARCH_MIN_BUILD = {
    "qwen4exp": 10664,
    "inkling2_loop": 12973,  # first build verified here; b11783 lacks the arch
    "glm5-next": 11279,  # GLM-5.3-Flash support (#27773)
    "muse-glimmer": 12973,  # b11783 fails with unknown pre-tokenizer 'inkling2'
}


def toolchain_present(registry: Registry, host: Host) -> Iterable[Finding]:
    """The native binaries every llama.cpp / sd.cpp entry starts through."""
    settings = registry.settings
    has_llama = any(m.engine == "llama.cpp" for m in registry.active())
    has_sd = any(m.engine == "sd.cpp" for m in registry.active())
    if not (has_llama or has_sd):
        return
    if has_llama:
        servers = {settings.llama_server} | {
            m.llama_server for m in registry.active() if m.engine == "llama.cpp" and m.llama_server
        }
        for server in sorted(servers):
            if not host.exists(server):
                yield error(f"llama-server not found at {server}")
    if has_sd:
        sd_servers = {
            m.sd_server or settings.sd_server
            for m in registry.active()
            if m.engine == "sd.cpp"
        }
        for server in sorted(sd_servers):
            if not host.exists(server):
                yield error(f"sd-server not found at {server}")
    if settings.oneapi_setvars is not None and not host.exists(settings.oneapi_setvars):
        yield error(f"oneAPI setvars.sh not found at {settings.oneapi_setvars}")

def cards_declared(registry: Registry, host: Host) -> Iterable[Finding]:
    """Without cards, every pinned model fails as "not in Settings.cards ()",
    which blames the models for what is missing from the settings."""
    if not registry.settings.cards:
        yield error(
            "Settings.cards is empty: list each GPU as {device: usable GiB}, "
            "using the names from `llama-server --list-devices` (e.g. {'CUDA0': 5.5})"
        )

def routing_keys_unique(registry: Registry, host: Host) -> Iterable[Finding]:
    """Two entries claiming one key would silently shadow each other in llama-swap."""
    seen: set[str] = set()
    for model in registry.models:
        if model.id in seen:
            yield error(f"duplicate routing key {model.id!r}")
        seen.add(model.id)


def client_defaults_enabled(registry: Registry, host: Host) -> Iterable[Finding]:
    active = {m.id: m for m in registry.active()}
    peer_models = {pm.qualified_id(m): m for pm in registry.peers for m in pm.models}
    settings = registry.settings
    for setting, model_id in (
        ("default_model", settings.default_model),
        ("small_model", settings.small_model),
    ):
        model = active.get(model_id)
        if model is None:
            if model_id in peer_models:
                yield warn(
                    f"Settings.{setting}={model_id!r} is a remote peer model: "
                    "if that node is offline, opencode cannot start a session"
                )
            else:
                yield error(f"Settings.{setting}={model_id!r} is not an enabled model")
        elif model.modality != "text" or model.engine == "sd.cpp":
            yield error(f"Settings.{setting}={model_id!r} must be a text LLM, not {model.modality!r}")


_PEER_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_TAILSCALE_CGNAT = ipaddress.ip_network("100.64.0.0/10")


def peer_keys_valid(registry: Registry, host: Host) -> Iterable[Finding]:
    """Peer keys become the `<peer>/` routing prefix and must not contain slashes."""
    for key in registry.settings.peers:
        if "/" in key or not _PEER_KEY.fullmatch(key):
            yield warn(
                f"peer key {key!r} should be alphanumeric (with optional -/_) and contain no '/'"
            )


def _is_tailnet_host(hostname: str) -> bool:
    lowered = hostname.rstrip(".").lower()
    if lowered.endswith(".ts.net"):
        return True
    try:
        return ipaddress.ip_address(lowered) in _TAILSCALE_CGNAT
    except ValueError:
        return False


def peer_urls_tailnet_https(registry: Registry, host: Host) -> Iterable[Finding]:
    """Peers should only be reached over Tailscale HTTPS (llama-swap has no default auth)."""
    for key, peer in registry.settings.peers.items():
        parsed = urllib.parse.urlparse(peer.url)
        hostname = parsed.hostname or ""
        if parsed.scheme != "https" or not hostname or not _is_tailnet_host(hostname):
            yield warn(
                f"peer {key!r} url {peer.url!r} is not https:// on *.ts.net or 100.64.0.0/10; "
                "llama-swap has no built-in auth, so keep peers on private Tailscale HTTPS"
            )


def voice_peer_urls_tailnet_https(registry: Registry, host: Host) -> Iterable[Finding]:
    """Voice nodes have no authentication either: keep them on private Tailscale HTTPS."""
    for name, url in registry.settings.voice_peers.items():
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "https" or not _is_tailnet_host(parsed.hostname or ""):
            yield warn(
                f"voice peer {name!r} url {url!r} is not https:// on *.ts.net or 100.64.0.0/10; "
                "Speaches, Piper and Chatterbox have no auth, so keep them on private Tailscale HTTPS"
            )


def peer_model_id_collisions(registry: Registry, host: Host) -> Iterable[Finding]:
    """An unqualified request matching both a local and peer model silently hits the local one."""
    local_ids = {m.id for m in registry.active()}
    seen_peer: dict[str, str] = {}
    for pm in registry.peers:
        if not pm.models:
            yield warn(f"peer {pm.key!r} ({pm.peer.registry}) exposes no enabled text models")
        allow = tuple(pm.peer.models)
        if allow:
            selected_ids = {m.id for m in pm.models}
            for wanted in allow:
                if wanted not in selected_ids:
                    yield warn(
                        f"peer {pm.key!r} allow-list includes {wanted!r}, "
                        f"which is not an enabled text model in {pm.peer.registry}"
                    )
        for model in pm.models:
            if model.id in local_ids:
                yield warn(
                    f"peer {pm.key!r} model {model.id!r} collides with local model {model.id!r}; "
                    "an unqualified request would silently route to the local model"
                )
            elif model.id in seen_peer:
                yield warn(
                    f"peer {pm.key!r} model {model.id!r} also exists on peer {seen_peer[model.id]!r}; "
                    "always address it with its peer prefix"
                )
            else:
                seen_peer[model.id] = pm.key


def build_supports_architectures(registry: Registry, host: Host) -> Iterable[Finding]:
    for model in registry.active():
        minimum = ARCH_MIN_BUILD.get(model.arch)
        if minimum is None:
            continue
        server = model.llama_server or registry.settings.llama_server
        wrapper = wrapper_path(host.env_wrapper.parent, model.id) if model.llama_server else None
        build = host.llama_build(server, wrapper)
        if build is None:
            yield warn(
                f"could not read the llama.cpp build number of {server}, so the minimum-build "
                f"check was skipped for {model.id}"
            )
        elif build < minimum:
            yield error(f"{model.id} needs llama.cpp b{minimum} or newer; {server} is b{build}")



_LDR_MODEL = re.compile(r"""^\s*LDR_LLM_MODEL\s*=\s*["']?([^"'\s#]+)""", re.MULTILINE)


def ldr_model_enabled(registry: Registry, host: Host) -> Iterable[Finding]:
    """ldr.env names a model by routing key; renaming the model breaks research runs."""
    text = host.read_text(LDR_ENV_FILE)
    match = _LDR_MODEL.search(text) if text else None
    if match and match.group(1) not in {m.id for m in registry.active()}:
        yield warn(
            f"ldr.env sets LDR_LLM_MODEL={match.group(1)}, which is not an enabled "
            "model; every Local Deep Research request would fail"
        )


# Keys of opencode.json that the generator derives from the registry.
GENERATED_OPENCODE_KEYS = ("provider", "model", "small_model")


def opencode_extra_does_not_replace_generated(registry: Registry, host: Host) -> Iterable[Finding]:
    """opencode_extra is deep-merged last, so it can silently override the routing keys."""
    for key in GENERATED_OPENCODE_KEYS:
        if key in registry.settings.opencode_extra:
            yield warn(
                f"Settings.opencode_extra sets {key!r}, which is generated from the registry; "
                "the override can reintroduce the routing-key drift generation exists to prevent"
            )


# ===========================================================================
# Model rules: every engine
# ===========================================================================


def known_values(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    """Literal types are not enforced at runtime; a typo would otherwise pass through."""
    if model.engine not in ENGINES:
        yield error(f"engine={model.engine!r}; expected one of {ENGINES}")
    if model.modality not in MODALITIES:
        yield error(f"modality={model.modality!r}; expected one of {MODALITIES}")
    cards = registry.settings.cards
    if model.device is not None and model.device not in cards:
        yield error(
            f"device={model.device!r} is not in Settings.cards ({', '.join(cards)}), "
            "so co-residency would be generated wrong"
        )
    if model.engine == "llama.cpp":
        if model.split_mode not in SPLIT_MODES:
            yield error(f"split_mode={model.split_mode!r}; expected one of {SPLIT_MODES}")
        if model.flash_attn not in FLASH_ATTN_MODES:
            yield error(f"flash_attn={model.flash_attn!r}; expected one of {FLASH_ATTN_MODES}")
        if model.load_mode is not None and model.load_mode not in LOAD_MODES:
            yield error(f"load_mode={model.load_mode!r}; expected None or one of {LOAD_MODES}")


def fits_pinned_card(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    capacity = registry.settings.cards.get(model.device) if model.device else None
    if capacity is not None and model.vram_gb > capacity:
        yield error(
            f"{model.vram_gb:.0f} GB pinned to {model.device}, which has ~{capacity:.0f} GB usable"
        )


def context_fits_agent_prompts(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    if model.modality != "text" or model.engine == "sd.cpp":
        return
    if model.tools and model.slot_context < 32768:
        yield warn(
            f"{model.slot_context} tokens per request is tight for opencode: its system "
            "prompt and tool schemas use 10-15k before the first message"
        )


def weights_present(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    if host.find(model.weights) is not None:
        return
    path = registry.settings.model_dir / model.weights
    if model.engine == "vllm":
        # The launcher mounts the directory itself; this path only confirms the download.
        yield warn(f"no file matches {path}; `lai ls` will show it as missing")
    else:
        yield error(f"no file matches {path}")


# ===========================================================================
# Model rules: llama.cpp
# ===========================================================================

# Flags the generator already emits from a field. llama.cpp keeps the last
# occurrence of a repeated flag, so any of these in extra_args silently wins
# over the field. That is how a stale --mmproj overrode the mmproj field.
FIELD_OWNED_FLAGS = {
    "-m": "weights", "--model": "weights",
    "--mmproj": "mmproj",
    "--ple": "ple", "--shard": "ple",
    "--port": "the proxy", "--host": "Settings.listen_host",
    "-a": "id", "--alias": "id",
    "-dev": "device", "--device": "device",
    "-ngl": "gpu_layers", "--gpu-layers": "gpu_layers", "--n-gpu-layers": "gpu_layers",
    "-sm": "split_mode", "--split-mode": "split_mode",
    "-ncmoe": "cpu_moe_layers", "--n-cpu-moe": "cpu_moe_layers",
    "--load-mode": "load_mode",
    "-c": "context", "--ctx-size": "context",
    "-ub": "ubatch", "--ubatch-size": "ubatch",
    "-b": "batch", "--batch-size": "batch",
    "-np": "parallel", "--parallel": "parallel",
    "-fa": "flash_attn", "--flash-attn": "flash_attn",
    "-ctk": "kv_type", "--cache-type-k": "kv_type",
    "-ctv": "kv_type", "--cache-type-v": "kv_type",
}  # fmt: skip


def extra_args_do_not_shadow_fields(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    sampler_flags = {f"--{key.replace('_', '-')}" for key in model.sampler}
    for token in model.extra_args:
        flag = token.split("=", 1)[0]
        owner = FIELD_OWNED_FLAGS.get(flag) or ("sampler" if flag in sampler_flags else None)
        if owner:
            yield error(
                f"extra_args sets {flag}, which `{owner}` already controls; llama.cpp "
                "keeps the last occurrence, so the field would be silently ignored"
            )


def ple_present(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    """External per-layer n-gram embedding (engram) shard passed via --ple must exist on disk."""
    if model.ple and host.find(model.ple) is None:
        yield error(f"ple missing: {registry.settings.model_dir / model.ple}")


def vision_has_projector(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    model_dir = registry.settings.model_dir
    if model.mmproj and host.find(model.mmproj) is None:
        yield error(f"mmproj missing: {model_dir / model.mmproj}")
    if model.vision and not model.mmproj:
        yield error(
            "vision=True with no mmproj: llama-swap and opencode would advertise image "
            "input that llama-server has no projector for"
        )
    if model.mmproj and not model.vision:
        yield warn(
            "mmproj is loaded but vision=False, so opencode strips images before they "
            "are sent and the projector occupies VRAM for nothing"
        )


def split_mode_known_bad(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    if model.split_mode == "tensor":
        yield error(
            "split_mode='tensor' is blocked: with no GPU interconnect it measured 56.7 t/s "
            "decode vs 84.5 on one card, older builds hung on long prefill, and it "
            "disables memory auto-fit, so a model larger than VRAM hangs at load. Use 'layer'."
        )
    elif model.split_mode == "row":
        yield error("split_mode='row' segfaults at model load on dual-B70 SYCL")


def kv_type_known_bad(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    if model.kv_type in ("q4_0", "q4_1"):
        yield error(
            f"kv_type={model.kv_type!r}: 4-bit KV corrupted tool-call argument JSON. "
            "Use 'q8_0', or None (f16, also the fastest when it fits)."
        )


def parallel_divides_context(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    if model.parallel > 1:
        yield warn(
            f"parallel={model.parallel}: each request gets {model.slot_context} tokens, "
            f"not {model.context}; opencode is told {model.slot_context}"
        )


def offload_is_loaded_not_mapped(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    if model.cpu_moe_layers and model.load_mode != "none":
        yield warn(
            f"{model.cpu_moe_layers} expert layers on CPU without load_mode='none': "
            "mmap pages hot weights from disk every token (measured 0.1 t/s vs 10 t/s)"
        )


# qwen4exp (Qwen3.8 Flash-Next): three constraints found the hard way.
QWEN4EXP_MAX_UBATCH = 2048  # its Qwen Sparse Attention budget


def qwen4exp_constraints(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    if model.arch != "qwen4exp":
        return
    if model.ubatch > QWEN4EXP_MAX_UBATCH:
        yield error(
            f"ubatch={model.ubatch}: qwen4exp aborts with UR_RESULT_ERROR_DEVICE_LOST above "
            f"{QWEN4EXP_MAX_UBATCH} (its sparse-attention budget); 2048 runs, 2049 does not"
        )
    if model.kv_type is not None:
        yield error("qwen4exp needs f16 KV (kv_type=None): quantized KV breaks its sparse-attention path")
    if model.load_mode == "none":
        yield error(
            "load_mode='none' pins qwen4exp's ~29 GB n-gram table into host RAM and "
            "exceeds 64 GB; leave it memory-mapped (None)"
        )
    if model.cpu_moe_layers and any("per_layer_token_embd" in arg for arg in model.extra_args):
        yield warn(
            "cpu_moe_layers already places per_layer_token_embd on CPU; overriding it "
            "in extra_args as well wastes ~11 GB of VRAM"
        )


# ===========================================================================
# Model rules: Strata and vLLM
# ===========================================================================


def xe_installation(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    root = model.xe_root
    if root is None:
        yield warn("Missing xe_root for xe-serve")
        return
    data = (registry.settings.model_dir / model.weights).parent.parent
    for path in (
        root / "xe-serve", root / "kernels/deepseek_v41_ops_bmg_g31.bin",
        root / model.id / "engram_meta.safetensors",
        root / model.id / "model-00041-of-00041.safetensors",
        data / "engram/model-00047-of-00048.safetensors",
        data / "engram/model-00048-of-00048.safetensors",
    ):
        if not host.exists(path):
            yield warn(f"Missing {path}. Run host setup 15, 16 and deepseek-trial.py check.")


def nemo_installation(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    if model.nemo_server is None:
        yield warn("Missing nemo_server for nemo")
        return
    data = (registry.settings.model_dir / model.weights).parent
    paths = [model.nemo_server, data / "tekken.json"]
    paths += [data / f"consolidated-{i:05}-of-00004.safetensors" for i in range(1, 5)]
    for path in paths:
        if not host.exists(path):
            yield warn(f"Missing {path}. Run host-setup/17-mistral-nano.sh build-full and check-full.")
    if "--full-vram" not in model.extra_args:
        # The stock build pins a 49.6 GB host expert mirror and failed its first
        # inference here (docs/findings.md, 2026-12-19).
        yield warn("nemo without --full-vram: the stock layout failed on this machine")


def strata_installation(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    root = model.strata_root
    data = registry.settings.model_dir / model.strata_data
    for path in (
        root / "build/strata", root / "env/bin/python", root / "src/terminal/serve/server.py",
        root / "src/engine/sycl/serve/strata-sycl-native.sh",
        root / "src/terminal/data/expert-profile-sycl.bin",
        data / "pack/dense.bin", data / "pack/index.txt", data / "pack/native_experts.txt",
        data / "pack/tokenizer/tokenizer.json", data / "rt/dense.bin", data / "rt/dense.txt",
        data / "rt/experts.bin",
    ):
        if not host.exists(path):
            yield warn(f"Strata file missing: {path}. Run host setup 13 and 14.")
    if not model.ple or host.find(model.ple) is None:
        yield warn("Strata needs a PLE shard for Flash-Next")


def vllm_launcher_consistent(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    if not model.launcher:
        yield error("engine='vllm' needs a launcher script")
        return
    if model.parallel != 1:
        yield error(
            "vLLM has no --parallel: slot_context would disagree with --max-model-len "
            "and opencode would compact at the wrong point"
        )
    yield from _launcher_flag_matches(
        model, "--max-model-len", "CONTEXT", str(model.context),
        consequence="opencode is told the registry value and would compact at the wrong point",
    )
    yield from _launcher_flag_matches(
        model, "--served-model-name", "MODEL_ID", model.id,
        consequence="llama-swap forwards the routing key unchanged and vLLM 404s any other name",
    )


def _launcher_flag_matches(
    model: Model, flag: str, variable: str, expected: str, *, consequence: str
) -> Iterable[Finding]:
    match = re.search(rf"{re.escape(flag)}(?:=|\s+)(\S+)", model.launcher or "")
    if not match:
        yield warn(f"launcher has no {flag}; cannot confirm it matches the registry")
        return
    value = match.group(1).strip("'\"\\")
    if value in (f"${variable}", f"${{{variable}}}", expected):
        return
    yield error(f"launcher passes {flag} {value}, registry says {expected}: {consequence}. Use ${variable}.")


# ===========================================================================
# Model rules: stable-diffusion.cpp
# ===========================================================================

SD_FIELD_OWNED_FLAGS = {
    "--listen-ip": "Settings.listen_host",
    "--listen-port": "the proxy",
    "--diffusion-model": "weights",
    "--high-noise-diffusion-model": "sd_high_noise_model",
    "--vae": "sd_vae",
    "--llm": "sd_llm",
    "--llm_vision": "sd_llm_vision",
    "--t5xxl": "sd_t5xxl",
    "--clip_l": "sd_clip_l",
    "--diffusion-fa": "sd_diffusion_fa",
    "--vae-tiling": "sd_vae_tiling",
    "--offload-to-cpu": "sd_offload_cpu",
}  # fmt: skip


def sd_modality_is_media(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    if model.modality not in ("image", "video"):
        yield error(
            f"engine='sd.cpp' needs modality='image' or 'video' (got {model.modality!r})"
        )


def sd_companion_files_present(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    model_dir = registry.settings.model_dir
    for field_name, relative in (
        ("sd_high_noise_model", model.sd_high_noise_model),
        ("sd_vae", model.sd_vae),
        ("sd_llm", model.sd_llm),
        ("sd_llm_vision", model.sd_llm_vision),
        ("sd_t5xxl", model.sd_t5xxl),
        ("sd_clip_l", model.sd_clip_l),
    ):
        if relative and host.find(relative) is None:
            yield error(f"{field_name} missing: {model_dir / relative}")


def sd_extra_args_do_not_shadow_fields(model: Model, registry: Registry, host: Host) -> Iterable[Finding]:
    for token in model.extra_args:
        flag = token.split("=", 1)[0]
        owner = SD_FIELD_OWNED_FLAGS.get(flag)
        if owner:
            yield error(
                f"extra_args sets {flag}, which `{owner}` already controls; sd-server "
                "would override the registry field"
            )


# ===========================================================================
# Rule tables
# ===========================================================================

RegistryRule = Callable[[Registry, Host], Iterable[Finding]]
ModelRule = Callable[[Model, Registry, Host], Iterable[Finding]]

REGISTRY_RULES: tuple[RegistryRule, ...] = (
    toolchain_present,
    cards_declared,
    routing_keys_unique,
    client_defaults_enabled,
    peer_keys_valid,
    peer_urls_tailnet_https,
    peer_model_id_collisions,
    voice_peer_urls_tailnet_https,
    build_supports_architectures,
    ldr_model_enabled,
    opencode_extra_does_not_replace_generated,
)

COMMON_RULES: tuple[ModelRule, ...] = (
    known_values,
    fits_pinned_card,
    context_fits_agent_prompts,
    weights_present,
)

ENGINE_RULES: dict[str, tuple[ModelRule, ...]] = {
    "llama.cpp": (
        extra_args_do_not_shadow_fields,
        ple_present,
        vision_has_projector,
        split_mode_known_bad,
        kv_type_known_bad,
        parallel_divides_context,
        offload_is_loaded_not_mapped,
        qwen4exp_constraints,
    ),
    "vllm": (vllm_launcher_consistent,),
    "strata": (strata_installation,),
    "xe-serve": (xe_installation,),
    "nemo": (nemo_installation,),
    "sd.cpp": (
        sd_modality_is_media,
        sd_companion_files_present,
        sd_extra_args_do_not_shadow_fields,
    ),
}
