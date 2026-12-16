"""Load `models.py` and answer questions about it.

The registry is loaded from a file path rather than imported by name, so tests
can build a `Registry` in memory and nothing depends on `sys.path` tricks.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field, replace
from pathlib import Path

from lai import LaiError
from lai.paths import REGISTRY_ENV, REGISTRY_FILE, REPO_ROOT
from lai.schema import Model, Peer, Settings


@dataclass(frozen=True)
class PeerModels:
    """One resolved compute peer: its config plus its selected active text models."""

    key: str
    peer: Peer
    label: str
    models: tuple[Model, ...]
    cards: dict[str, float] = field(default_factory=dict)
    """The peer's own `Settings.cards` (usable GiB per device), from its registry."""

    def qualified_id(self, model: Model) -> str:
        return f"{self.key}/{model.id}"


@dataclass(frozen=True)
class Registry:
    settings: Settings
    models: tuple[Model, ...]
    peers: tuple[PeerModels, ...] = ()

    def active(self) -> list[Model]:
        """Enabled models, in registry order. Only these are generated."""
        return [m for m in self.models if m.enabled]

    def get(self, model_id: str) -> Model:
        for model in self.models:
            if model.id == model_id:
                return model
        known = ", ".join(m.id for m in self.active())
        raise LaiError(f"unknown model {model_id!r}. Known: {known}")

    def resolve(self, model_id: str) -> tuple[Model, PeerModels | None]:
        """Resolve either a local model id or a peer-qualified `<peer>/<id>`."""
        for model in self.models:
            if model.id == model_id:
                return model, None
        for peer_models in self.peers:
            for model in peer_models.models:
                if peer_models.qualified_id(model) == model_id:
                    return replace(model, id=model_id), peer_models
        known_local = [m.id for m in self.active()]
        known_peer = [pm.qualified_id(m) for pm in self.peers for m in pm.models]
        known = ", ".join(known_local + known_peer)
        raise LaiError(f"unknown model {model_id!r}. Known: {known}")

    def pinned_to(self, card: str) -> list[Model]:
        """Enabled models pinned to one card: the candidates for co-residency."""
        return [m for m in self.active() if m.device == card]


def _resolve_peer_path(raw: str, base_dir: Path) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    candidate = base_dir / path
    return candidate if candidate.exists() else REPO_ROOT / path


def load(path: Path = REGISTRY_FILE, *, _load_peers: bool = True) -> Registry:
    """Import a registry file and return its SETTINGS, MODELS, and resolved peers."""
    if not path.is_file():
        raise LaiError(f"registry {path} does not exist (check ${REGISTRY_ENV}, or hosts/<hostname>.py)")
    spec = importlib.util.spec_from_file_location("lai_registry", path)
    if spec is None or spec.loader is None:
        raise LaiError(f"cannot load registry from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    settings = getattr(module, "SETTINGS", None)
    models = getattr(module, "MODELS", None)
    if not isinstance(settings, Settings):
        raise LaiError(f"{path} must define SETTINGS = Settings(...)")
    if not isinstance(models, list) or not all(isinstance(m, Model) for m in models):
        raise LaiError(f"{path} must define MODELS as a list of Model(...)")

    resolved_peers: list[PeerModels] = []
    if _load_peers and settings.peers:
        for key, peer in settings.peers.items():
            if not isinstance(peer, Peer):
                raise LaiError(f"{path}: Settings.peers[{key!r}] must be a Peer(...)")
            peer_path = _resolve_peer_path(peer.registry, path.parent)
            if not peer_path.is_file():
                raise LaiError(
                    f"peer {key!r} registry {peer_path} does not exist (from Settings.peers[{key!r}])"
                )
            peer_reg = load(peer_path, _load_peers=False)
            active_text = [
                m for m in peer_reg.active() if m.modality == "text" and m.engine != "sd.cpp"
            ]
            allow = tuple(peer.models)
            if allow:
                by_id = {m.id: m for m in active_text}
                selected = tuple(by_id[mid] for mid in allow if mid in by_id)
            else:
                selected = tuple(active_text)
            label = peer.label or peer_path.stem
            resolved_peers.append(PeerModels(
                key=key, peer=peer, label=label, models=selected, cards=dict(peer_reg.settings.cards),
            ))

    return Registry(settings=settings, models=tuple(models), peers=tuple(resolved_peers))
