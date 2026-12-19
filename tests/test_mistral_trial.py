import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

script = Path(__file__).resolve().parents[1] / "host-setup/mistral-trial.py"
spec = importlib.util.spec_from_file_location("nano", script)
nano = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nano)


def test_nano_missing_shard(tmp_path, monkeypatch):
    monkeypatch.setattr(nano, "WEIGHTS", tmp_path)
    with pytest.raises(SystemExit, match="Missing or unexpected shard"):
        nano.check()


@pytest.mark.parametrize(
    ("running", "ram", "gpu", "reason"),
    [
        (["other"], 56, 0, "proxy"),
        ([], 48, 0, "RAM"),
        ([], 56, 5000, "idle Xe"),
    ],
)
def test_nano_guard(monkeypatch, running, ram, gpu, reason):
    reply = SimpleNamespace(ok=True, json=lambda: {"running": running})
    monkeypatch.setattr(nano.Proxy, "running", lambda *a, **kw: reply)
    monkeypatch.setattr(Path, "read_text", lambda self: f"MemAvailable: {ram * 1024**2} kB")
    monkeypatch.setattr(nano.host, "memory_snapshot", lambda: {"gpu0": gpu, "gpu1": 0})
    with pytest.raises(SystemExit, match=reason):
        nano.guard(initial=True)


def test_nano_low_effort(monkeypatch):
    monkeypatch.setattr(nano.Proxy, "chat_events", lambda self, body, timeout: body)
    body = nano.NanoProxy(nano.URL).chat_events({"max_tokens": 64, "stream": True}, 5)
    assert body == {"reasoning_effort": "low", "max_tokens": 512, "stream": True}


@pytest.mark.parametrize("full", [True, False])
def test_server_launch_policy(monkeypatch, tmp_path, full):
    monkeypatch.setattr(nano, "FULL", full)
    monkeypatch.setattr(nano, "OUT", tmp_path)
    monkeypatch.setattr(nano, "guard", lambda initial=False: None)
    monkeypatch.setattr(nano.host, "memory_snapshot", lambda: {"ram": 100})
    commands = []

    def launch(cmd, **kwargs):
        commands.append(cmd)
        return SimpleNamespace(poll=lambda: 1)

    monkeypatch.setattr(nano.subprocess, "Popen", launch)
    with pytest.raises(SystemExit, match="Server exited"):
        nano.verify()
    (cmd,) = commands
    assert ("--full-vram" in cmd) == full
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--sessions") + 1] == "2"
    assert (tmp_path / "memory.json").is_file()


@pytest.fixture
def workloads():
    spec = importlib.util.spec_from_file_location("nano_bench", script.with_name("nano_bench.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_context_prompt_is_reproducible_and_ordered(workloads, tmp_path, monkeypatch):
    import json

    def tokenize(cmd):
        lines = json.loads(cmd[-1].read_text())
        return json.dumps([[1] * 15 for _ in lines])

    monkeypatch.setattr(workloads.subprocess, "check_output", tokenize)
    prompt, codes = workloads.context_prompt(8192, tmp_path, tmp_path, tmp_path)
    assert (prompt, codes) == workloads.context_prompt(8192, tmp_path, tmp_path, tmp_path)
    assert len(set(codes)) == 3
    for i, code in enumerate(codes):
        offset = prompt.index(f"RELEASE CODE {i + 1} = {code}")
        assert abs(offset / len(prompt) - (0.1 + 0.4 * i)) < 0.05
    assert not (tmp_path / "tokenizer-input.json").exists()


def test_parallel_waves_and_recall_scoring(workloads, monkeypatch):
    import re

    def fake(proxy, config, messages, limit):
        match = re.search(r"The release code is (\d+)", messages[0]["content"])
        answer = match[1] if match else ""
        metrics = dict(decode_tps=50, ttft_s=0.1, output=limit, elapsed_s=10)
        return metrics, answer, []

    monkeypatch.setattr(workloads.bench, "request", fake)
    rows = []
    workloads.parallel(None, {}, SimpleNamespace(sessions=2), rows.append)
    assert [w["width"] for w in rows] == [1, 1, 1, 2, 2, 2]
    assert rows[-1]["correct"] == 2
    assert 0 < rows[3]["total_tps"] <= 102.4
    assert rows[3]["median_decode"] == 50


def test_comparison_report(workloads, monkeypatch, tmp_path):
    import json

    info = {"id": "nano", "max_model_len": 131072}
    proxy = SimpleNamespace(
        list_models=lambda: SimpleNamespace(json=lambda: {"data": [info]}),
        request=lambda path: SimpleNamespace(json=lambda: {"expert_cache_coverage": 1.0}),
    )
    monkeypatch.setattr(workloads.host, "memory_snapshot", lambda: {"ram": 10})
    monkeypatch.setattr(workloads, "context_prompt", lambda *a: ("records", [123456, 456789, 123123]))
    answers = iter(
        [
            "OK",
            "123456,456789,123123",
            "code",
            "123456,123123,456789",
            "code",
            "missing",
            "123456,456789,123123",
        ]
    )

    def request(proxy, config, messages, limit):
        return {"prompt": 100}, next(answers), []

    monkeypatch.setattr(workloads.bench, "request", request)
    workloads.run(proxy, "nano", None, None, tmp_path, SimpleNamespace(case="compare"))
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["complete"]
    assert [row.get("correct") for row in result["rows"]] == [True, None, False, None, False, True]
    assert [row["target"] for row in result["rows"][:4]] == [32768, 32768, 131072, 131072]
    assert [row["case"] for row in result["rows"][-2:]] == ["interleave", "revisit"]
    assert "123456" not in json.dumps(result)


def test_agents_tool_round_trip_and_scoring(workloads, monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(workloads, "fit", lambda parts, size, *a: parts[:5])

    def request(proxy, config, messages, limit, tools=None):
        last = messages[-1]
        metrics = dict(decode_tps=40, ttft_s=0.2, output=100, elapsed_s=3, cached=10)
        if last["role"] == "user" and last["content"].startswith("Repository index"):
            path = last["content"].split("call read_file on ")[1].split(",")[0]
            function = dict(name="read_file", arguments=json.dumps({"path": path}))
            call = dict(id="c1", type="function", function=function)
            return metrics, "", [call]
        if last["role"] == "tool":
            # Agent 0 of each wave answers correctly; the rest misread the file.
            value = last["content"].rsplit("CONSTANT = ", 1)[1].strip()
            first = messages[1]["content"].split("Task ")[1].split(":")[0].endswith("000")
            return metrics, value if first else "0", []
        return metrics, "def test_constant(): ...", []

    monkeypatch.setattr(workloads.bench, "request", request)
    rows = []
    args = SimpleNamespace(sessions=8, agent_ctx=8192)
    workloads.agents(None, {}, args, tmp_path, tmp_path, tmp_path, rows.append)
    assert [r["width"] for r in rows] == [4, 8]
    assert [r["tool_calls"] for r in rows] == [4, 8]
    assert [r["correct"] for r in rows] == [1, 1]
    assert len(rows[1]["clients"]) == 24
    assert rows[0]["followup_decode_median"] == 40


def test_agents_share_one_system_prompt(workloads):
    assert workloads.agent_system() == workloads.agent_system()
