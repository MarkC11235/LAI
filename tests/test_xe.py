import json
import shlex
from unittest.mock import Mock

import pytest
import yaml
from conftest import FakeHost

from lai import cli, paths, render, smoke
from lai.proxy import Response


def test_xe_route(tmp_path):
    app = cli.App(paths.REGISTRY_FILE, tmp_path)
    reg = app.registry
    model = reg.get("deepseek-v41-flash-1214")
    assert model.device is None and model.tools and not model.vision
    files = {a.path.name: a.content for a in render.artifacts(reg, FakeHost(reg.settings), tmp_path)}
    config = yaml.safe_load(files["llama-swap.yaml"])
    entry = config["models"][model.id]
    assert entry["checkEndpoint"] == "/health"
    assert model.id not in str(config["routing"])
    args = shlex.split(entry["cmd"])
    assert [x if x != "${PORT}" else "19102" for x in args] == cli.foreground_argv(app, model, 19102)
    for flag, value in [
        ("--served-model-name", model.id),
        ("--host", "127.0.0.1"),
        ("--port", "${PORT}"),
        ("--max-seq", str(model.slot_context)),
        ("--moe-host-gb", "28"),
        ("--dspark", "5"),
        ("--model", str(model.xe_root / model.id)),
        ("--engram-dir", str(reg.settings.model_dir / "DeepSeek-V4.1-Flash-1214/engram")),
    ]:
        assert args[args.index(flag) + 1] == value
    client = json.loads(files["opencode.json"])["provider"]["llamacpp"]["models"][model.id]
    assert client["limit"]["context"] == entry["capabilities"]["context"] == model.slot_context
    assert entry["capabilities"]["in"] == ["text"]
    assert reg.settings.default_model == "qwen4-35b-c1"


def test_xe_health_identity_and_context():
    repo_registry = cli.App(paths.REGISTRY_FILE).registry
    model = repo_registry.get("deepseek-v41-flash-1214")
    proxy = Mock()
    ctx = smoke.SmokeContext(model, repo_registry.settings, proxy, 30)
    for key, size in [(model.id, 4096), ("other", model.slot_context), (model.id, model.slot_context)]:
        proxy.upstream.return_value = Response(200, json.dumps({"model": key, "effective_max_seq": size}))
        if key == model.id and size == model.slot_context:
            assert "limit.context" in smoke.context_matches_client(ctx)
        else:
            with pytest.raises(smoke.RungFailed):
                smoke.context_matches_client(ctx)


def test_xe_smoke_requires_visible_reply():
    reg = cli.App(paths.REGISTRY_FILE).registry
    proxy = Mock()
    ctx = smoke.SmokeContext(reg.get("deepseek-v41-flash-1214"), reg.settings, proxy, 30)
    proxy.chat.return_value = Response(200, '{"choices":[{"message":{"content":""}}]}')
    with pytest.raises(smoke.RungFailed, match="no visible answer"):
        smoke.loads_and_completes(ctx)
    assert proxy.chat.call_args.kwargs["max_tokens"] == 512
