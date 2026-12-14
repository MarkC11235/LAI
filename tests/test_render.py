"""Generation is pure: registry in, file contents out."""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from conftest import make_model, make_peer, make_registry

from lai import paths, render

GEN = Path("/repo/gen")


def args_of(model, **settings):
    registry = make_registry(model, **settings)
    groups = render.llama_server_args(model, registry.settings, "/models/m.gguf", None)
    return [token for group in groups for token in group]


def test_server_args_map_fields_to_flags():
    model = make_model(device="SYCL1", cpu_moe_layers=12, load_mode="none", kv_type="q8_0",
                       parallel=2, ubatch=4096, batch=8192, flash_attn="off")
    tokens = args_of(model)
    joined = " ".join(tokens)
    for expected in ["--port ${PORT}", "-a m", "-m /models/m.gguf", "--device SYCL1", "--n-cpu-moe 12",
                     "--load-mode none", "-c 65536", "-ub 4096 -b 8192", "--parallel 2", "-fa off",
                     "-ctk q8_0 -ctv q8_0", "--jinja"]:
        assert expected in joined


def test_optional_flags_are_omitted_at_defaults():
    joined = " ".join(args_of(make_model()))
    for absent in ["--device", "--n-cpu-moe", "--load-mode", "-ctk", "--mmproj"]:
        assert absent not in joined


def test_sampler_keys_normalise_to_dashes():
    joined = " ".join(args_of(make_model(sampler={"top_p": 0.95, "min-p": 0.0})))
    assert "--top-p 0.95" in joined and "--min-p 0.0" in joined


def test_group_flags_keeps_values_with_their_flag():
    assert render.group_flags(["-ot", "x=CPU", "--jinja", "--rope-scale", "-1.5"]) == [
        ["-ot", "x=CPU"], ["--jinja"], ["--rope-scale", "-1.5"],
    ]


@pytest.mark.parametrize("tokens", [
    ["-ot", r"per_layer_token_embd\.weight=CPU"],
    ["--chat-template-kwargs", '{"reasoning_effort": "low"}'],
    ["--port", "${PORT}"],
    ["--name", "it's"],
])
def test_shell_join_round_trips_through_a_shell_split(tokens):
    line = render.shell_join(tokens)
    assert shlex.split(line) == tokens
    if "${PORT}" in tokens:
        assert "'${PORT}'" not in line  # llama-swap substitutes the bare macro


def test_backend_command_marks_missing_weights():
    registry = make_registry(make_model())

    class NothingHost:
        def find(self, _):
            return None

    command = render.backend_command(registry.models[0], registry.settings, NothingHost(), GEN)
    assert "MISSING:/models/m/m.gguf" in command
    assert command.splitlines()[0] == "/repo/gen/llama-env.sh"


def test_vllm_backend_command_is_the_launcher(host_for):
    model = make_model(id="v", engine="vllm", launcher="true")
    registry = make_registry(model)
    command = render.backend_command(model, registry.settings, host_for(registry), GEN)
    assert command == "/repo/gen/vllm-v.sh ${PORT}"


def test_swap_entry_carries_model_env_only_when_set(host_for):
    registry = make_registry(
        make_model(id="a", env={"GGML_SYCL_SPARSE_FA": "1", "A_FIRST": "x y"}),
        make_model(id="b"),
    )
    document = yaml.safe_load(render.llama_swap_config(registry, host_for(registry), GEN))
    assert document["models"]["a"]["env"] == ["A_FIRST=x y", "GGML_SYCL_SPARSE_FA=1"]
    assert "env" not in document["models"]["b"]


def test_swap_config_parses_and_carries_capabilities(host_for):
    registry = make_registry(
        make_model(id="a", vision=True, mmproj="a/p.gguf", ple="a/engram-q8.gguf_file", parallel=2, ttl=60,
                   request_params={"chat_template_kwargs": {"reasoning_effort": "low"}}),
        make_model(id="b", enabled=False),
    )
    document = yaml.safe_load(render.llama_swap_config(registry, host_for(registry), GEN))
    assert list(document["models"]) == ["a"]
    entry = document["models"]["a"]
    assert entry["capabilities"] == {
        "tools": True, "context": 32768, "in": ["text", "image"], "out": ["text"],
    }
    assert entry["ttl"] == 60
    assert entry["setParams"] == {"chat_template_kwargs": {"reasoning_effort": "low"}}
    assert "--mmproj /models/a/p.gguf" in entry["cmd"]
    assert "--ple /models/a/engram-q8.gguf_file" in entry["cmd"]


def test_coresidency_matrix_pairs_one_model_per_card():
    registry = make_registry(
        make_model(id="zero-a", device="SYCL0", vram_gb=21.7),
        make_model(id="both"),
        make_model(id="one-a", device="SYCL1"),
        make_model(id="one-b", device="SYCL1"),
    )
    router = render.coresidency_router(registry)
    matrix = router["settings"]["matrix"]
    assert router["use"] == "matrix"
    assert matrix["vars"] == {"a0": "zero-a", "b0": "one-a", "b1": "one-b"}
    assert matrix["evict_costs"]["a0"] == 21
    assert matrix["sets"] == {"coresident": "(a0) & (b0 | b1)"}
    assert "both" not in matrix["vars"].values()  # unpinned: runs alone


def test_single_populated_card_falls_back_to_group_router():
    registry = make_registry(make_model(id="x", device="SYCL1"), make_model(id="y"))
    assert render.coresidency_router(registry) == {"use": "group"}


def test_opencode_limits_and_capabilities():
    registry = make_registry(
        make_model(id="a", parallel=4, max_output=1234, vision=True, mmproj="p", reasoning_field="reasoning"),
        make_model(id="b"),
    )
    config = render.opencode_config(registry)
    provider = config["provider"][render.OPENCODE_PROVIDER]
    assert provider["options"]["baseURL"] == "http://127.0.0.1:9090/v1"
    a, b = provider["models"]["a"], provider["models"]["b"]
    assert a["limit"] == {"context": 16384, "output": 1234}
    assert a["modalities"] == {"input": ["text", "image"], "output": ["text"]} and a["attachment"] is True
    assert a["interleaved"] == {"field": "reasoning"}
    assert "modalities" not in b and "interleaved" not in b
    assert config["model"] == "llamacpp/a"


def test_opencode_extra_deep_merges():
    registry = make_registry(opencode_extra={"mcp": {"s": {"type": "local"}},
                                             "provider": {"llamacpp": {"name": "renamed"}}})
    config = render.opencode_config(registry)
    assert config["mcp"] == {"s": {"type": "local"}}
    assert config["provider"]["llamacpp"]["name"] == "renamed"
    assert "models" in config["provider"]["llamacpp"]  # merged, not replaced


def test_deep_merge_does_not_mutate_inputs():
    base = {"a": {"b": 1}}
    render.deep_merge(base, {"a": {"c": 2}})
    assert base == {"a": {"b": 1}}


def test_templates_fill_completely():
    registry = make_registry(make_model(engine="vllm", launcher="echo \"$MODEL_ID\"\n"))
    settings, model = registry.settings, registry.models[0]
    wrapper = render.env_wrapper(settings)
    launcher = render.vllm_launcher_script(model, settings, repo_root=Path("/repo"))
    unit = render.systemd_unit(settings, "/bin/llama-swap", GEN / "llama-swap.yaml")
    for text in (wrapper, launcher, unit):
        assert not re.search(r"@[A-Z_]+@", text)
    assert "LLAMA_SERVER=/bin/llama-server" in wrapper
    assert "CONTEXT=65536" in launcher and "REPO_ROOT=/repo" in launcher
    assert launcher.endswith('echo "$MODEL_ID"\n')
    assert "--listen 127.0.0.1:9090" in unit


def test_fill_template_rejects_unfilled_placeholders():
    with pytest.raises(ValueError, match="@LLAMA_SERVER@"):
        render.fill_template("llama-env.sh", ONEAPI_SETVARS="/x")


def test_artifacts_cover_every_generated_file(host_for):
    registry = make_registry(make_model(id="a"), make_model(id="v", engine="vllm", launcher="true"))
    files = render.artifacts(registry, host_for(registry), GEN)
    assert [f.path.name for f in files] == ["llama-swap.yaml", "llama-env.sh", "vllm-v.sh", "opencode.json"]
    assert [f.executable for f in files] == [False, True, True, False]
    json.loads(files[-1].content)

@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck not installed")
@pytest.mark.parametrize(
    "registry_file",
    [paths.REGISTRY_FILE, *sorted(paths.HOSTS_DIR.glob("*.py"))],
    ids=lambda p: p.stem,
)
def test_generated_scripts_pass_shellcheck(tmp_path, registry_file):
    """Covers the templates and the real launcher bodies of every registry together."""
    from conftest import FakeHost

    from lai import registry

    repo = registry.load(registry_file)
    scripts = [a for a in render.artifacts(repo, FakeHost(repo.settings), tmp_path) if a.executable]
    assert scripts
    for script in scripts:
        script.path.write_text(script.content)
    checked = [str(s.path) for s in scripts] + [str(paths.REPO_ROOT / "bin/ldr")]
    result = subprocess.run(["shellcheck", "-x", "-S", "warning", *checked], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout

def test_wrapper_without_oneapi_has_no_toolchain_setup():
    wrapper = render.env_wrapper(make_registry(oneapi_setvars=None).settings)
    # Code, not comments: the header comment still explains the oneAPI history.
    code = [line for line in wrapper.splitlines() if not line.lstrip().startswith("#")]
    assert not any("ONEAPI_SETVARS" in line or "source " in line or "ZES_" in line for line in code)
    assert "strip_path" in wrapper  # the conda scrub applies to every backend
    assert wrapper.rstrip().endswith('exec "$LLAMA_SERVER" "$@"')


def test_wrapper_with_oneapi_sources_it():
    wrapper = render.env_wrapper(make_registry().settings)
    assert "ONEAPI_SETVARS=/opt/intel/oneapi/setvars.sh" in wrapper
    assert 'source "$ONEAPI_SETVARS" --force' in wrapper


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck not installed")
def test_wrapper_without_oneapi_passes_shellcheck(tmp_path):
    script = tmp_path / "llama-env.sh"
    script.write_text(render.env_wrapper(make_registry(oneapi_setvars=None).settings))
    result = subprocess.run(["shellcheck", "-S", "warning", str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout


# --- a model with its own llama-server binary ------------------------------------

FORK = Path("/opt/fork/bin/llama-server")


def test_own_binary_gets_its_own_wrapper(host_for):
    registry = make_registry(make_model(id="main"), make_model(id="forked", llama_server=FORK))
    files = {f.path.name: f for f in render.artifacts(registry, host_for(registry), GEN)}
    assert "llama-env-forked.sh" in files and "llama-env-main.sh" not in files
    assert files["llama-env-forked.sh"].executable
    assert f"LLAMA_SERVER={FORK}" in files["llama-env-forked.sh"].content
    assert "LLAMA_SERVER=/bin/llama-server" in files["llama-env.sh"].content  # shared one untouched


def test_each_model_starts_through_its_own_wrapper(host_for):
    registry = make_registry(make_model(id="main"), make_model(id="forked", llama_server=FORK))
    host = host_for(registry)
    main, forked = registry.models
    assert render.backend_command(main, registry.settings, host, GEN).splitlines()[0] == \
        "/repo/gen/llama-env.sh"
    assert render.backend_command(forked, registry.settings, host, GEN).splitlines()[0] == \
        "/repo/gen/llama-env-forked.sh"


# --- mcpo config and companion systemd units -------------------------------------


def test_mcpo_config_translates_enabled_local_mcps(host_for):
    reg = make_registry(
        make_model(id="a"),
        opencode_extra={
            "mcp": {
                "searxng": {
                    "type": "local",
                    "command": ["/usr/bin/node", "/opt/searxng.js"],
                    "enabled": True,
                    "environment": {"SEARXNG_URL": "http://127.0.0.1:8888"},
                },
                "disabled": {
                    "type": "local",
                    "command": ["/bin/true"],
                    "enabled": False,
                },
                "remote": {
                    "type": "remote",
                    "url": "https://example.invalid/mcp",
                    "enabled": True,
                },
            }
        },
    )
    cfg = render.mcpo_config(reg)
    assert cfg == {
        "mcpServers": {
            "searxng": {
                "command": "/usr/bin/node",
                "args": ["/opt/searxng.js"],
                "env": {"SEARXNG_URL": "http://127.0.0.1:8888"},
            }
        }
    }
    files = {f.path.name: f for f in render.artifacts(reg, host_for(reg), GEN)}
    assert "mcpo.json" in files and not files["mcpo.json"].executable
    assert json.loads(files["mcpo.json"].content) == cfg


def test_companion_systemd_units_fill_all_placeholders():
    oc_unit = render.opencode_systemd_unit(Path("/repo/bin/lai"), Path("/home/u/proj"), 4096)
    assert "ExecStart=/repo/bin/lai opencode --port 4096 /home/u/proj" in oc_unit
    assert "@" not in oc_unit

    mcpo_unit = render.mcpo_systemd_unit(Path("/repo/bin/lai"), 8002)
    assert "ExecStart=/repo/bin/lai mcpo --port 8002" in mcpo_unit
    assert "@" not in mcpo_unit


# --- stable-diffusion.cpp (sd-server) --------------------------------------------


def test_sd_cpp_rendering_env_and_opencode_exclusion(host_for):
    chat = make_model(id="chat", device="SYCL0")
    img = make_model(
        id="zimg",
        name="Z-Image",
        engine="sd.cpp",
        modality="image",
        weights="z/z.gguf",
        sd_vae="z/ae.safetensors",
        sd_llm="z/qwen.gguf",
        sd_llm_vision="z/mmproj.gguf",
        vision=True,
        context=0,
        tools=False,
        vram_gb=14,
        device="SYCL1",
        extra_args=["--steps", "8"],
    )
    vid = make_model(
        id="wan",
        name="Wan 2.2",
        engine="sd.cpp",
        modality="video",
        weights="w/lo.gguf",
        sd_high_noise_model="w/hi.gguf",
        sd_vae="w/vae.safetensors",
        sd_t5xxl="w/umt5.gguf",
        sd_offload_cpu=True,
        context=0,
        tools=False,
        vram_gb=26,
        device="SYCL1",
    )
    reg = make_registry(chat, img, vid)
    files = {f.path.name: f for f in render.artifacts(reg, host_for(reg), GEN)}
    assert "sd-env.sh" in files and files["sd-env.sh"].executable
    assert "SD_SERVER=/bin/sd-server" in files["sd-env.sh"].content

    swap = yaml.safe_load(files["llama-swap.yaml"].content)
    z_entry = swap["models"]["zimg"]
    assert z_entry["checkEndpoint"] == "/"
    assert z_entry["capabilities"] == {"tools": False, "in": ["text", "image"], "out": ["image"]}
    assert "ONEAPI_DEVICE_SELECTOR=level_zero:1" in z_entry["env"]
    assert "UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1" in z_entry["env"]
    assert "--listen-ip 127.0.0.1" in z_entry["cmd"]
    assert "--listen-port ${PORT}" in z_entry["cmd"]
    assert "--diffusion-model /models/z/z.gguf" in z_entry["cmd"]
    assert "--vae /models/z/ae.safetensors" in z_entry["cmd"]
    assert "--llm /models/z/qwen.gguf" in z_entry["cmd"]
    assert "--llm_vision /models/z/mmproj.gguf" in z_entry["cmd"]
    assert "--diffusion-fa" in z_entry["cmd"]
    assert "--vae-tiling" in z_entry["cmd"]
    assert "--steps 8" in z_entry["cmd"]

    w_entry = swap["models"]["wan"]
    assert w_entry["capabilities"]["out"] == ["image"]  # llama-swap v249 allows {text, audio, image}
    assert "--high-noise-diffusion-model /models/w/hi.gguf" in w_entry["cmd"]
    assert "--t5xxl /models/w/umt5.gguf" in w_entry["cmd"]
    assert "--offload-to-cpu" in w_entry["cmd"]

    # Non-text models must never pollute opencode.json
    oc = json.loads(files["opencode.json"].content)
    assert list(oc["provider"][render.OPENCODE_PROVIDER]["models"]) == ["chat"]


# --- compute peers ---------------------------------------------------------------


def test_peers_render_in_swap_yaml_and_opencode_json(host_for):
    peer = make_peer(
        "hp",
        make_model(
            id="qwen35-9b",
            name="Qwen3.5-9B",
            context=32768,
            max_output=8192,
            vision=True,
            mmproj="p.gguf",
            reasoning_field="reasoning_content",
        ),
    )
    reg = make_registry(make_model(id="local", device="SYCL0"), peers=(peer,))
    swap = yaml.safe_load(render.llama_swap_config(reg, host_for(reg), GEN))
    assert swap["peers"] == {
        "hp": {
            "proxy": "https://mark-hp.tail1234.ts.net:9443",
            "models": ["qwen35-9b"],
        }
    }
    oc = render.opencode_config(reg)
    peer_entry = oc["provider"][render.OPENCODE_PROVIDER]["models"]["hp/qwen35-9b"]
    assert peer_entry["name"] == "Qwen3.5-9B · mark-HP"
    assert peer_entry["limit"] == {"context": 32768, "output": 8192}
    assert peer_entry["modalities"] == {"input": ["text", "image"], "output": ["text"]}
    assert peer_entry["interleaved"] == {"field": "reasoning_content"}





