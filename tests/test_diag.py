"""Tests for lai.diag: scrubbing, JSONL rotation, filtering, hints and bundles."""

import json
import time

import pytest

from lai import LaiError, cli, diag
from lai.proxy import Response
from lai.stack import ServiceStatus


def test_scrub_text_redacts_common_secrets():
    raw = (
        "Authorization: Bearer abcdef1234567890 "
        "HF=hf_1234567890abcdef "
        "key=sk-1234567890abcdefghijklmn "
        "api_key=mysecret password=\"hunter2\" token=tok999"
    )
    out = diag.scrub_text(raw)
    assert "abcdef1234567890" not in out
    assert "hf_1234567890abcdef" not in out
    assert "sk-1234567890abcdefghijklmn" not in out
    assert "mysecret" not in out
    assert "hunter2" not in out
    assert "tok999" not in out
    assert "[REDACTED]" in out


def test_parse_since_and_invalid():
    assert diag.parse_since("90s") == 90.0
    assert diag.parse_since("30m") == 1800.0
    assert diag.parse_since("2h") == 7200.0
    assert diag.parse_since("1d") == 86400.0
    with pytest.raises(LaiError):
        diag.parse_since("soon")


def test_append_read_filter_and_rotate(tmp_path, monkeypatch):
    log = tmp_path / "events.jsonl"
    monkeypatch.setattr(diag, "MAX_EVENT_BYTES", 100)
    ev1 = diag.append_event("model_load_ok", "a", ok=True, summary="loaded", duration_s=4.2, path=log)
    ev2 = diag.append_event(
        "model_load_fail",
        "b",
        ok=False,
        summary="unknown pre-tokenizer type: 'inkling2'",
        log_tail=["line 1", "Authorization: Bearer supersecret123"],
        path=log,
    )
    # Force an older timestamp on ev1 by rewriting the rotated or current file check
    assert ev1["ok"] is True
    assert ev2["ok"] is False
    assert "supersecret123" not in json.dumps(ev2)

    all_events = diag.read_events(log, limit=10)
    assert [e["target"] for e in all_events] == ["a", "b"]

    fails = diag.read_events(log, failures_only=True, limit=10)
    assert [e["target"] for e in fails] == ["b"]

    only_a = diag.read_events(log, target="a", limit=10)
    assert [e["target"] for e in only_a] == ["a"]

    future = diag.read_events(log, since_s=1, now=time.time() + 100, limit=10)
    assert future == []

    # Rotation created at least one backup file
    assert (tmp_path / "events.jsonl.1").is_file()


def test_match_known_errors():
    text = (
        "error loading model vocabulary: unknown pre-tokenizer type: 'inkling2'\n"
        "error: load_hparams: unknown projector type: muse-glimmer-1.5\n"
        "what(): KV pool exhausted\n"
    )
    hits = diag.match_known_errors(text)
    causes = " ".join(h["cause"] for h in hits)
    assert "llama.cpp build" in causes
    assert "projector" in causes
    assert "KV pool" in causes


def test_collect_format_save_and_cli(tmp_path, monkeypatch, capsys):
    from conftest import FakeHost

    from lai import paths

    app = cli.App(paths.REGISTRY_FILE, tmp_path / "gen")
    app.host = FakeHost(app.registry.settings, build=11783)
    app.host.builds = {m.llama_server: 12973 for m in app.registry.active() if m.llama_server}

    events = tmp_path / "events.jsonl"
    diag.append_event(
        "model_load_fail",
        "muse-glimmer-15-30b-c1",
        ok=False,
        summary="upstream command exited prematurely",
        log_tail=["unknown projector type: muse-glimmer-1.5"],
        path=events,
    )
    monkeypatch.setattr(diag, "EVENTS_FILE", events)
    monkeypatch.setattr(diag, "DIAG_DIR", tmp_path / "diag")
    monkeypatch.setattr(
        diag.stack,
        "collect_status",
        lambda proxy, listen_port=9090: [
            ServiceStatus("llama-swap", "http://127.0.0.1:9090", True, "up"),
            ServiceStatus("opencode", "http://127.0.0.1:4096", False, "down"),
        ],
    )
    monkeypatch.setattr(diag.recovery, "hud_checks", lambda: {"jarvis": True})
    monkeypatch.setattr(diag.host, "memory_snapshot", lambda: {"ram": 8192, "0000:07:00.0": 19184})
    monkeypatch.setattr(app.proxy, "request", lambda path, timeout=5: Response(200, "all good\n"))
    monkeypatch.setattr(diag, "_journal_tail", lambda unit, lines=40: [f"{unit} failed"])

    bundle = diag.collect_bundle(app, events_path=events)
    assert bundle["memory_mib"]["0000:07:00.0"] == 19184
    assert "lai-opencode" in bundle["journal_tails"]
    assert any("projector" in h["cause"] for h in bundle["hints"])

    md = diag.format_markdown(bundle)
    assert "# LAI Diagnostics" in md
    assert "muse-glimmer-15-30b-c1" in md
    assert "lai-opencode" in md

    saved = diag.save_bundle(bundle, tmp_path / "out")
    assert saved.is_file()
    assert json.loads(saved.read_text())["schema"] == 1

    args = cli.build_parser().parse_args(["diag", "--json", "--save"])
    assert args.handler(app, args) == 0
    out = capsys.readouterr().out
    assert '"schema": 1' in out
