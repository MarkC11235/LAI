"""The real models.py: it loads, passes every check, and keeps its interfaces."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import FakeHost, make_model, make_registry

from lai import LaiError, checks, paths, registry

# Clients (opencode sessions, ldr.env, scripts) refer to these keys. Changing
# this set should be a deliberate edit to this test, never a side effect.
ROUTING_KEYS = {
    "qwen38-flash-next",
    "qwen38-flash-next-strata",
    "deepseek-v41-flash-1214",
    "mistral-5-nano",
    "glm53-flash",
    "qwen4-35b-c0",
    "qwen4-35b-c1",
    "muse-glimmer-15-30b-c0",
    "muse-glimmer-15-30b-c1",
    "nanbeige43-3b-c0",
    "qwen-image-21",
    "z-image-turbo",
    "wan22-t2v",
}


@pytest.fixture(scope="module")
def repo_registry():
    return registry.load(paths.REGISTRY_FILE)


def test_routing_keys_are_stable(repo_registry):
    assert {m.id for m in repo_registry.active()} == ROUTING_KEYS


def test_repo_registry_passes_every_check(repo_registry):
    # The installed builds: the shared one, and any per-model binary.
    host = FakeHost(repo_registry.settings, build=11783)
    host.builds = {m.llama_server: 12973 for m in repo_registry.active() if m.llama_server}
    found = checks.run(repo_registry, host)
    assert [str(f) for f in found if f.severity is checks.Severity.ERROR] == []


def test_default_models_are_single_card(repo_registry):
    """Defaults load on first opencode start; a both-cards default would evict everything."""
    for model_id in (repo_registry.settings.default_model, repo_registry.settings.small_model):
        assert repo_registry.get(model_id).device is not None


def test_same_weights_variants_differ_only_where_intended(repo_registry):
    c0 = repo_registry.get("qwen4-35b-c0")
    c1 = repo_registry.get("qwen4-35b-c1")
    fn = repo_registry.get("qwen38-flash-next")
    assert (c0.device, c1.device) == ("SYCL0", "SYCL1")
    # Adaptive entries omit setParams so clients can vary reasoning_effort per turn without reload
    assert c0.request_params == {}
    assert c1.request_params == {}
    assert fn.request_params == {}
    assert fn.env.get("GGML_SYCL_SPARSE_FA") == "1"
    ignore = {"id", "name", "device"}
    assert {k: v for k, v in vars(c0).items() if k not in ignore} == \
           {k: v for k, v in vars(c1).items() if k not in ignore}


def test_mcp_search_is_generated(repo_registry):
    extra = repo_registry.settings.opencode_extra
    assert "searxng" in extra["mcp"]
    assert extra["tools"]["webfetch"] is False


def test_get_unknown_model_lists_known_ids():
    reg = make_registry(make_model(id="known"))
    with pytest.raises(LaiError, match="known"):
        reg.get("unknown")


def test_pinned_to_ignores_disabled_models():
    reg = make_registry(make_model(id="a", device="SYCL1"), make_model(id="b", device="SYCL1", enabled=False))
    assert [m.id for m in reg.pinned_to("SYCL1")] == ["a"]


def test_load_rejects_a_file_without_the_contract(tmp_path):
    bad = tmp_path / "models.py"
    bad.write_text("MODELS = []\n")
    with pytest.raises(LaiError, match="SETTINGS"):
        registry.load(bad)

def test_registry_env_var_wins(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "HOSTS_DIR", tmp_path)
    (tmp_path / "box.py").write_text("")
    chosen = paths.registry_file({"LAI_REGISTRY": "~/elsewhere.py"}, hostname="box")
    assert chosen == Path("~/elsewhere.py").expanduser()


def test_host_file_used_when_present(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "HOSTS_DIR", tmp_path)
    (tmp_path / "box.py").write_text("")
    assert paths.registry_file({}, hostname="box") == tmp_path / "box.py"


def test_falls_back_to_models_py(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "HOSTS_DIR", tmp_path)
    assert paths.registry_file({}, hostname="unknown-box") == paths.REGISTRY_FILE


def test_missing_registry_is_a_clear_error(tmp_path):
    with pytest.raises(LaiError, match="does not exist"):
        registry.load(tmp_path / "nope.py")


def test_peer_registry_loads_and_resolves(tmp_path):
    peer_file = tmp_path / "hp.py"
    peer_file.write_text(
        "from lai.schema import Model, Settings\n"
        "SETTINGS = Settings(cards={'CUDA0': 7.5}, default_model='q9', small_model='q9')\n"
        "MODELS = [\n"
        "    Model(id='q9', name='Q9', weights='q9.gguf', context=32768, vram_gb=5.2),\n"
        "    Model(id='off', name='Off', weights='o.gguf', context=32768, vram_gb=5.0, enabled=False),\n"
        "    Model(id='img', name='Img', weights='i.gguf', context=0, vram_gb=10.0, "
        "engine='sd.cpp', modality='image', tools=False),\n"
        "]\n"
    )
    main_file = tmp_path / "models.py"
    main_file.write_text(
        "from lai.schema import Model, Peer, Settings\n"
        "SETTINGS = Settings(\n"
        "    cards={'SYCL0': 31.0}, default_model='local', small_model='local',\n"
        "    peers={'hp': Peer(url='https://mark-hp.tail1234.ts.net:9443', registry='hp.py')},\n"
        ")\n"
        "MODELS = [Model(id='local', name='Local', weights='l.gguf', context=65536, vram_gb=20.0)]\n"
    )
    reg = registry.load(main_file)
    assert len(reg.peers) == 1
    assert [m.id for m in reg.peers[0].models] == ["q9"]
    assert reg.peers[0].cards == {"CUDA0": 7.5}
    model, peer = reg.resolve("hp/q9")
    assert model.id == "hp/q9" and peer is not None and peer.key == "hp"


def test_missing_peer_registry_raises_lai_error(tmp_path):
    main_file = tmp_path / "models.py"
    main_file.write_text(
        "from lai.schema import Model, Peer, Settings\n"
        "SETTINGS = Settings(\n"
        "    cards={'SYCL0': 31.0}, default_model='local', small_model='local',\n"
        "    peers={'hp': Peer(url='https://mark-hp.tail1234.ts.net:9443', registry='missing.py')},\n"
        ")\n"
        "MODELS = [Model(id='local', name='Local', weights='l.gguf', context=65536, vram_gb=20.0)]\n"
    )
    with pytest.raises(LaiError, match="peer 'hp' registry"):
        registry.load(main_file)

# ---------------------------------------------------------------------------
# Every per-machine registry in hosts/ is held to the same bar as models.py
# ---------------------------------------------------------------------------

HOST_REGISTRIES = sorted(paths.HOSTS_DIR.glob("*.py"))


@pytest.mark.parametrize("path", HOST_REGISTRIES, ids=lambda p: p.stem)
def test_host_registry_passes_every_check(path):
    reg = registry.load(path)
    found = checks.run(reg, FakeHost(reg.settings, build=10729))
    assert [str(f) for f in found if f.severity is checks.Severity.ERROR] == []


@pytest.mark.parametrize("registry_file", [paths.REGISTRY_FILE, *sorted(paths.HOSTS_DIR.glob("*.py"))])
def test_playwright_browser_cannot_reach_lai_services(registry_file):
    """The agent's browser runs on this host: keep it off the unauthenticated
    local services (llama-swap logs, mcpo) and the chat apps."""
    mcp = (registry.load(registry_file).settings.opencode_extra or {}).get("mcp", {})
    if "playwright" not in mcp:
        pytest.skip(f"{registry_file.name} defines no playwright server")
    command = mcp["playwright"]["command"]
    blocked = set(command[command.index("--blocked-origins") + 1].split(";"))
    for origin in ("http://127.0.0.1:9090", "http://localhost:8002", "http://[::1]:3100",
                   "http://127.0.0.1:3000", "http://100.100.100.100:*"):
        assert origin in blocked
