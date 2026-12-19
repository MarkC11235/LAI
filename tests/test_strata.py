"""The opt-in Flash-Next trial must not change desktop artifacts or defaults."""

import json
import shlex
from pathlib import Path

import yaml
from conftest import FakeHost

from lai import checks, cli, paths, registry, render

TRIAL = paths.REPO_ROOT / "host-setup/strata-trial.py"


def test_private_config_and_foreground_command(tmp_path):
    app = cli.App(TRIAL, tmp_path)
    reg = app.registry
    base, model = reg.models
    desktop = registry.load(paths.REGISTRY_FILE)
    assert base == desktop.get("qwen38-flash-next")
    assert model.id == "qwen38-flash-next-strata"
    assert desktop.get(model.id) == model
    assert desktop.settings.default_model == "qwen4-35b-c1"
    assert desktop.settings.small_model == "qwen4-35b-c0"
    assert reg.settings.base_url == "http://127.0.0.1:19090"
    assert reg.settings.activity_db != desktop.settings.activity_db
    assert reg.settings.opencode_config != desktop.settings.opencode_config
    assert not reg.peers
    assert model.device is None and model.weights == base.weights
    files = {a.path.name: a.content for a in render.artifacts(reg, FakeHost(reg.settings), tmp_path)}
    proxy = yaml.safe_load(files["llama-swap.yaml"])
    assert set(proxy["models"]) == {model.id, base.id}
    entry = proxy["models"][model.id]
    assert entry["checkEndpoint"] == "/health"
    assert entry["capabilities"]["in"] == ["text"]
    assert entry["capabilities"]["tools"]
    argv = shlex.split(entry["cmd"])
    assert argv[-4:] == ["--host", "127.0.0.1", "--port", "${PORT}"]
    assert [*argv[:-1], "19101"] == cli.foreground_argv(app, model, 19101)
    config = json.loads(files[Path(argv[argv.index("--config") + 1]).name])
    assert config["model_name"] == model.id
    assert config["gpu"] == [0, 1]
    assert config["env"]["STRATA_SYCL_BIN"] == str(model.strata_root / "build/strata")
    args = config["args"]
    assert args[args.index("--native") + 1] == str(reg.settings.model_dir / base.weights)
    assert args[args.index("--ple-gguf") + 1].endswith("00004-of-00004.gguf")
    for flag, value in [
        ("--kv", "fp16"),
        ("--spec", "4"),
        ("--pipeline-windows", "0"),
        ("--max-context", "131072"),
        ("--kv-resident", "32768"),
    ]:
        assert args[args.index(flag) + 1] == value
    client = json.loads(files["opencode.json"])["provider"]["llamacpp"]
    assert client["options"]["baseURL"] == "http://127.0.0.1:19090/v1"
    assert client["models"][model.id]["limit"]["context"] == model.slot_context


def test_missing_draft_is_reported():
    reg = registry.load(TRIAL)
    model = reg.models[1]
    draft = reg.settings.model_dir / model.strata_data / "rt/experts.bin"
    host = FakeHost(reg.settings, missing={str(draft)})
    findings = list(checks.strata_installation(model, reg, host))
    assert len(findings) == 1 and str(draft) in findings[0].message
    assert not checks.has_errors(findings)
    assert not list(checks.strata_installation(model, reg, FakeHost(reg.settings)))


def test_private_generation_preserves_installed_client(tmp_path, monkeypatch, capsys):
    import runpy
    import sys

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", [str(TRIAL), "gen"])
    monkeypatch.setattr(cli.App, "host", property(lambda app: FakeHost(app.registry.settings)))
    script = runpy.run_path(str(TRIAL))
    assert script["STATE"].is_relative_to(tmp_path)
    assert script["main"]() == 0
    assert (script["STATE"] / "llama-swap.yaml").is_file()
    assert (script["STATE"] / "opencode.json").is_file()
    assert "lai restart" not in capsys.readouterr().out
    assert not (tmp_path / ".config/opencode/opencode.json").exists()


def test_trial_refuses_busy_production(monkeypatch):
    import runpy

    import pytest

    from lai import LaiError
    from lai.proxy import Proxy, Response

    monkeypatch.setattr(Proxy, "running", lambda self: Response(200, '{"running":[{"model":"busy"}]}'))
    with pytest.raises(LaiError, match="production"):
        runpy.run_path(str(TRIAL))["require_free_production"]()


def test_wrong_baseline_answer_fails_after_return_swap(monkeypatch):
    import runpy
    from types import SimpleNamespace

    import pytest

    from lai import LaiError, bench
    from lai.proxy import Proxy, Response

    script = runpy.run_path(str(TRIAL))
    primary, candidate = script["MODELS"]
    calls = []
    tested = []

    class TrialProxy:
        def running(self):
            return Response(200, '{"running":[]}')

        def request(self, path, *, body, **kwargs):
            model = body["model"]
            calls.append(model)
            content = "333333" if len(calls) == 1 else "blue"
            return Response(200, json.dumps({"model": model, "choices": [{"message": {"content": content}}]}))

        def upstream(self, *args, **kwargs):
            return Response(200, "{}")

        def props(self, model):
            return Response(200, '{"n_ctx":131072}')

        def unload(self, model):
            calls.append("unload " + model)
            return Response(200, "{}")

    monkeypatch.setattr(Proxy, "running", lambda self: Response(200, '{"running":[]}'))
    monkeypatch.setattr(bench, "check_idle", lambda proxy, model: True)
    monkeypatch.setattr(bench, "acceptance", lambda p, cfg, checks: tested.append(cfg["model"]))
    with pytest.raises(LaiError, match="1 verification failure"):
        script["verify"](SimpleNamespace(proxy=TrialProxy(), require_proxy=lambda: None))
    assert calls == [primary.id, candidate.id, primary.id, "unload " + primary.id]
    assert tested == [candidate.id]
