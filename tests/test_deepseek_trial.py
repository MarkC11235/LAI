import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

script = Path(__file__).resolve().parents[1] / "host-setup/deepseek-trial.py"
spec = importlib.util.spec_from_file_location("trial", script)
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)


def test_partial_download_and_repeat_staging(tmp_path, monkeypatch):
    root = tmp_path / "weights"
    out = tmp_path / "bundle"
    out.mkdir()
    sizes = {f"exl3-2.5/{i}": 1 for i in range(48)}
    sizes.update({"engram/a": 1, "engram/b": 1})
    (out / "sizes.json").write_text(json.dumps(sizes))
    for name in sizes:
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"x")
    (root / "engram/b").rename(root / "engram/b.part")
    with pytest.raises(SystemExit, match="engram/b"):
        trial.stage(root, out)
    (root / "engram/b.part").rename(root / "engram/b")
    (out / trial.META).write_bytes(b"x")
    with pytest.raises(SystemExit, match="metadata"):
        trial.stage(root, out)
    monkeypatch.setattr(trial, "DIGEST", hashlib.sha256(b"x").hexdigest())
    model = trial.stage(root, out)
    assert trial.stage(root, out) == model
    assert (model / trial.META).resolve() == out / trial.META
    assert (model / "0").resolve() == root / "exl3-2.5/0"
    assert len(list(model.iterdir())) == 49


def test_busy_proxy_blocks_trial(monkeypatch):
    monkeypatch.setattr(trial.Path, "read_text", lambda self: "MemAvailable: 50000000 kB")
    monkeypatch.setattr(trial.Proxy, "running", lambda *a, **kw: type("Unavailable", (), {"ok": False}))
    with pytest.raises(SystemExit, match="proxy"):
        trial.guard(True)
