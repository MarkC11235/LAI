"""Shared fixtures: an in-memory registry and a fake host, so no test needs
GPUs, model files, oneAPI, or a running proxy."""

from __future__ import annotations

from pathlib import Path

import pytest

from lai.registry import PeerModels, Registry
from lai.schema import Model, Peer, Settings


class FakeHost:
    """Stands in for lai.host.Host. Every path exists unless listed in `missing`."""

    def __init__(self, settings: Settings, *, build: int | None = 10729, missing: set[str] = frozenset(),
                 files: dict[Path, str] | None = None) -> None:
        self.settings = settings
        self.build = build
        self.builds: dict[Path, int | None] = {}  # per-binary overrides of `build`
        self.env_wrapper = Path("/gen/llama-env.sh")
        self.missing = set(missing)
        self.files = files or {}

    def find(self, relative_pattern: str) -> str | None:
        if relative_pattern in self.missing:
            return None
        return str(self.settings.model_dir / relative_pattern)

    def exists(self, path: Path) -> bool:
        return str(path) not in self.missing

    def read_text(self, path: Path) -> str | None:
        return self.files.get(path)

    def llama_build(self, server: Path | None = None, wrapper: Path | None = None) -> int | None:
        return self.builds.get(server, self.build) if server else self.build


def make_model(**overrides) -> Model:
    fields = {"id": "m", "name": "M", "weights": "m/m.gguf", "context": 65536, "vram_gb": 20.0}
    return Model(**{**fields, **overrides})


def make_registry(*models: Model, peers: tuple[PeerModels, ...] = (), **settings_overrides) -> Registry:
    models = models or (make_model(),)
    settings = {
        "model_dir": Path("/models"),
        "llama_server": Path("/bin/llama-server"),
        "sd_server": Path("/bin/sd-server"),
        "oneapi_setvars": Path("/opt/intel/oneapi/setvars.sh"),
        "cards": {"SYCL0": 31.0, "SYCL1": 32.0},
        "default_model": models[0].id,
        "small_model": models[0].id,
        "activity_db": Path("/state/activity.db"),
        "opencode_config": Path("/config/opencode.json"),
        **settings_overrides,
    }
    if peers and "peers" not in settings_overrides:
        settings["peers"] = {pm.key: pm.peer for pm in peers}
    return Registry(settings=Settings(**settings), models=tuple(models), peers=peers)


def make_peer(
    key: str = "hp",
    *models: Model,
    url: str = "https://mark-hp.tail1234.ts.net:9443",
    registry_path: str = "hosts/mark-HP.py",
    label: str = "mark-HP",
    allow: tuple[str, ...] = (),
) -> PeerModels:
    peer_models = models or (make_model(id="qwen35-9b", name="Qwen3.5-9B", context=32768, vram_gb=5.2),)
    return PeerModels(
        key=key,
        peer=Peer(url=url, registry=registry_path, models=allow, label=label),
        label=label,
        models=tuple(peer_models),
    )


@pytest.fixture
def host_for():
    def build(registry: Registry, **kwargs) -> FakeHost:
        return FakeHost(registry.settings, **kwargs)

    return build
