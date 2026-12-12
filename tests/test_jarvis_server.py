"""Tests for the J.A.R.V.I.S. server modules (DB, voice sanitizer, telemetry, FastAPI routes)."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.server.config import DEFAULT_USER_SETTINGS, ServerConfig
from jarvis.server.db import JarvisDB
from jarvis.server.telemetry import TelemetryCollector


def test_db_settings_threads_messages_and_coding_sessions(tmp_path: Path):
    db = JarvisDB(tmp_path / "jarvis.db")
    settings = db.get_settings()
    assert settings["default_model"] == "qwen4-35b-c0-low"
    assert settings["default_coding_model"] == "qwen4-35b-c1"
    assert settings["projects_root"] == DEFAULT_USER_SETTINGS["projects_root"]

    updated = db.update_settings({"projects_root": "/tmp/custom-projects", "voice_mode": "toggle"})
    assert updated["projects_root"] == "/tmp/custom-projects"
    assert updated["voice_mode"] == "toggle"

    thread = db.create_thread("Test Thread")
    assert thread["model_id"] == "qwen4-35b-c0-low"
    msg = db.add_message(thread["id"], "user", "hello jarvis")
    assert msg["content"] == "hello jarvis"
    assert len(db.list_messages(thread["id"])) == 1

    rec = db.upsert_coding_session(
        opencode_session_id="ses_123",
        title="Fix smoke test",
        project_dir="/tmp/projects/LAI",
        model_id="qwen4-35b-c1",
        thread_id=thread["id"],
    )
    assert rec["opencode_session_id"] == "ses_123"
    assert db.get_coding_session("ses_123")["project_dir"] == "/tmp/projects/LAI"


def test_telemetry_reads_intel_xe_sysfs(tmp_path: Path):
    # Simulate Intel card0 (0x8086) + AMD iGPU card1 (0x1002) + Intel card2 (0x8086)
    for idx, vendor in ((0, "0x8086"), (1, "0x1002"), (2, "0x8086")):
        dev = tmp_path / f"card{idx}/device"
        dev.mkdir(parents=True)
        (dev / "vendor").write_text(vendor + "\n")
        if vendor == "0x8086":
            hw = dev / "hwmon/hwmon0"
            hw.mkdir(parents=True)
            (hw / "temp2_label").write_text("pkg\n")
            (hw / "temp2_input").write_text(f"{48000 + idx * 1000}\n")
            (hw / "temp3_label").write_text("vram\n")
            (hw / "temp3_input").write_text("52000\n")
            (hw / "fan1_input").write_text("810\n")
            (hw / "energy1_label").write_text("card\n")
            (hw / "energy1_input").write_text("100000000\n")
            freq = dev / "tile0/gt0/freq0"
            freq.mkdir(parents=True)
            (freq / "act_freq").write_text("1200\n")
            (freq / "max_freq").write_text("2800\n")

    collector = TelemetryCollector("http://127.0.0.1:9090", drm_root=tmp_path)
    intel = collector._discover_intel_cards()
    assert [p.name for p in intel] == ["card0", "card2"]
    hw0 = collector._sample_card_hw("SYCL0", intel[0], now=10.0)
    assert hw0["pkg_temp_c"] == 48.0
    assert hw0["vram_temp_c"] == 52.0
    assert hw0["fan_rpm"] == 810
    assert hw0["freq_mhz"] == 1200


def test_voice_sanitizer_strips_code_and_think_blocks():
    httpx = pytest.importorskip("httpx")
    assert httpx is not None
    from jarvis.server.voice import sanitize_for_speech

    raw = "<think>internal thoughts</think>Here is the fix:\n```python\nprint('hi')\n```\nReady, sir."
    assert sanitize_for_speech(raw) == "Here is the fix: Ready, sir."
    assert sanitize_for_speech("```bash\nls\n```") == "I've displayed the code on screen, sir."


def test_fastapi_auth_and_settings_endpoints(tmp_path: Path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from jarvis.server.app import create_app

    cfg = ServerConfig(
        host="127.0.0.1",
        port=3100,
        db_path=tmp_path / "jarvis.db",
        secret_file=tmp_path / "jarvis.secret",
        opencode_password_file=tmp_path / "opencode.password",
        swap_base_url="http://127.0.0.1:1",
        speaches_url="http://127.0.0.1:1",
        jarvis_tts_url="http://127.0.0.1:1",
        chatterbox_url="http://127.0.0.1:1",
        mcpo_url="http://127.0.0.1:1",
        opencode_url="http://127.0.0.1:1",
        ldr_url="http://127.0.0.1:1",
        webui_url="http://127.0.0.1:1",
        web_dist_dir=tmp_path / "dist",
    )
    app = create_app(cfg)
    token = cfg.secret_file.read_text().strip()
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/api/settings").status_code == 401

    headers = {"Authorization": f"Bearer {token}"}
    r = client.get("/api/settings", headers=headers)
    assert r.status_code == 200
    assert r.json()["default_model"] == "qwen4-35b-c0-low"

    r2 = client.patch("/api/settings", headers=headers, json={"projects_root": "/tmp/my-code"})
    assert r2.status_code == 200
    assert r2.json()["projects_root"] == "/tmp/my-code"

    created = client.post("/api/threads", headers=headers, json={"title": "Demo"}).json()
    assert created["title"] == "Demo"
    assert len(client.get("/api/threads", headers=headers).json()) == 1

    # Verify /api/swap/activity returns summary + per-model + runs (falling back to jarvis.db)
    app.state.db.add_message(
        created["id"],
        "assistant",
        "Systems nominal, sir.",
        meta={
            "model_id": "qwen4-35b-c0-low",
            "prompt_tokens": 1200,
            "completion_tokens": 45,
            "tokens_per_sec": 71.2,
            "prefill_tps": 1950.0,
            "elapsed_s": 0.9,
        },
    )
    act = client.get("/api/swap/activity", headers=headers)
    assert act.status_code == 200
    payload = act.json()
    assert payload["summary"]["total_runs"] >= 1
    assert any(m["model_id"] == "qwen4-35b-c0-low" for m in payload["by_model"])
