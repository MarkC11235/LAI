"""Benchmark tests use synthetic SSE, temporary history and no devices."""

import io
import json
from copy import deepcopy

import pytest

from lai import LaiError, bench, cli
from lai.proxy import Proxy, Response

CONFIG = dict(
    model="m", direct=True, context=32768, engine="test", profile="quick", thinking="off", runs=1, timeout=3
)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "DIRECTORY", tmp_path)
    monkeypatch.setattr(bench, "memory_snapshot", lambda: {"ram": 123})


class Server:
    def __init__(self):
        self.requests = []

    def chat_events(self, body, timeout):
        self.requests.append(deepcopy(body))
        answer = "private reply"
        if body.get("tools") and len(body["messages"]) == 1:
            for fragment in ['{"item":', '"prism"}']:
                fn = {"arguments": fragment}
                if fragment.startswith("{"):
                    fn["name"] = "lookup_color"
                delta = {"tool_calls": [dict(index=0, id="call", function=fn)]}
                yield {"choices": [{"delta": delta}]}
        else:
            if body.get("tools"):
                assert body["messages"][-1]["tool_call_id"] == "call"
                answer = "turquoise"
            elif body["max_tokens"] == 128:
                answer = "(n+6)//7"
            elif body["max_tokens"] == 32:
                answer = "blue"
            yield {"model": "m", "choices": [{"delta": {"content": answer}}]}
        yield {
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": 90},
            },
            "timings": {"prompt_n": 10, "prompt_per_second": 25, "predicted_per_second": 35},
        }


def test_full_history_and_compare(tmp_path, capsys):
    server = Server()
    assert bench.run(server, dict(CONFIG, profile="full")) == 0
    (path,) = tmp_path.glob("*.json")
    raw = path.read_text()
    assert "private reply" not in raw and "prism" not in raw and "Data:" not in raw
    report = json.loads(raw)
    assert report["checks"] == {
        "128K": "skipped (context)",
        "tool": True,
        "coding": True,
        "recovery_after_disconnect": True,
    }
    assert report["peak_mib"] == {"ram": 123}
    assert [r["case"] for r in report["samples"]] == ["4K", "32K", "follow-up"]
    assert report["samples"][0]["fresh"] == 10
    assert report["samples"][0]["cached"] == 90
    a, b = [r["messages"][0]["content"] for r in server.requests[2:4]]
    assert b.startswith(a) and len(b) > len(a)
    bench.history([])
    bench.history([path.stem, path.stem])
    assert "elapsed change +0.0%" in capsys.readouterr().out
    with pytest.raises(LaiError):
        bench.history(["../other"])


def test_sse(monkeypatch):
    def stream(data):
        monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: io.BytesIO(data))

    proxy = Proxy("http://localhost")
    stream(b': keepalive\n\ndata: {"choices":[]}\n\ndata: [DONE]\n')
    assert list(proxy.chat_events({}, 1)) == [{"choices": []}]
    stream(b"data: {}\n")
    with pytest.raises(LaiError, match="DONE"):
        list(proxy.chat_events({}, 1))


def test_error_is_recorded_without_payload(tmp_path, monkeypatch):
    def broken(*args):
        raise TimeoutError("private data")
        yield

    monkeypatch.setattr(Server, "chat_events", broken)
    assert bench.run(Server(), CONFIG) == 1
    (path,) = tmp_path.glob("*.json")
    assert json.loads(path.read_text())["error"] == "TimeoutError"


def test_missing_metrics_and_wrong_model(monkeypatch):
    def events(*args):
        yield {"model": "other", "choices": [{"delta": {"reasoning": "thought"}}]}

    monkeypatch.setattr(Server, "chat_events", events)
    with pytest.raises(LaiError, match="model"):
        bench.request(Server(), CONFIG, [], 1)
    result, _, _ = bench.request(Server(), dict(CONFIG, model="other"), [], 1)
    assert all(result[key] is None for key in ("cached", "prompt", "fresh", "prefill_tps", "decode_tps"))


@pytest.mark.parametrize("bad", ["n // 7", "n / 7", "n // 0", "print(n)", "n ** 3", "1" * 200])
def test_coding_rejects_invalid_expressions(bad):
    assert not bench.coding_passed(bad)


@pytest.mark.parametrize("url", ["http://external:9000", "http://user@localhost", "http://localhost/v1"])
def test_invalid_url(url):
    with pytest.raises(LaiError, match="loopback"):
        cli.cmd_bench(cli.App(), cli.build_parser().parse_args(["bench", "m", "--url", url]))


def test_load_timing():
    server = Server()
    server.upstream = lambda *a, **kw: Response(200, "{}")
    assert bench.run(server, dict(CONFIG, direct=False, resident=False, engine="llama.cpp")) == 0
    assert json.loads(next(bench.DIRECTORY.glob("*.json")).read_text())["load_s"] >= 0


@pytest.mark.parametrize("slots", [[], [{}], [{"is_processing": True}], None])
def test_busy_or_unverified_model_blocks_switch(slots):
    server = Server()
    server.running = lambda: Response(200, '{"running":[{"model":"m"}]}')
    server.upstream = lambda *a, **kw: Response(200, json.dumps(slots))
    with pytest.raises(LaiError, match="idle"):
        bench.check_idle(server, "m")
    with pytest.raises(LaiError, match="other"):
        bench.check_idle(server, "other")


def test_explicit_switch_replays_history():
    class Switching(Server):
        active = "m"

        def running(self):
            items = [{"model": self.active}] if self.active else []
            return Response(200, json.dumps({"running": items}))

        def upstream(self, *args, **kwargs):
            return Response(200, '[{"is_processing":false}]')

        def unload(self, model):
            assert model == self.active
            self.active = None
            return Response(200, "")

        def chat_events(self, body, timeout):
            self.active = body["model"]
            self.requests.append(body)
            yield {"choices": [{"delta": {"content": "teal" if len(body["messages"]) == 3 else "OK"}}]}

    server = Switching()
    report = {"checks": {}}
    bench.switch_test(server, dict(CONFIG, switch_to="other"), report)
    assert [r["model"] for r in server.requests] == ["m", "other", "m"]
    assert report["checks"]["history_after_swap"]


def test_direct_url(monkeypatch):
    def run(proxy, config):
        assert config["direct"] and config["context"] == 65536
        assert proxy.base_url == "http://127.0.0.1:1234"
        return 0

    monkeypatch.setattr(bench, "run", run)
    assert cli.main(["bench", "m", "--url", "http://127.0.0.1:1234/", "--context", "65536"]) == 0
