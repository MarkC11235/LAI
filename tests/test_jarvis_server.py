"""Tests for the J.A.R.V.I.S. server modules (DB, voice sanitizer, telemetry, FastAPI routes)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from jarvis.server.config import DEFAULT_USER_SETTINGS, ServerConfig
from jarvis.server.db import JarvisDB
from jarvis.server.telemetry import TelemetryCollector


def test_db_settings_threads_messages_and_coding_sessions(tmp_path: Path):
    db = JarvisDB(tmp_path / "jarvis.db")
    settings = db.get_settings()
    assert settings["default_model"] == "qwen38-flash-next"
    assert settings["default_coding_model"] == "qwen4-35b-c1"
    assert settings["reasoning_effort"] == "auto"
    assert settings["projects_root"] == DEFAULT_USER_SETTINGS["projects_root"]

    updated = db.update_settings({"projects_root": "/tmp/custom-projects", "voice_mode": "toggle"})
    assert updated["projects_root"] == "/tmp/custom-projects"
    assert updated["voice_mode"] == "toggle"

    thread = db.create_thread("Test Thread")
    assert thread["model_id"] == "qwen38-flash-next"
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
    tagged = "Done, sir.\n[Coding session ses_abc123 (/tmp/oc_test)]"
    assert sanitize_for_speech(tagged) == "Done, sir."
    punct = "Clear skies, sir — 72°F today, 18°C tonight…"
    expected = "Clear skies, sir, 72 degrees Fahrenheit today, 18 degrees Celsius tonight."
    assert sanitize_for_speech(punct) == expected


def test_fastapi_auth_and_settings_endpoints(tmp_path: Path, monkeypatch):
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
        searxng_url="http://127.0.0.1:1",
        opencode_url="http://127.0.0.1:1",
        ldr_url="http://127.0.0.1:1",
        webui_url="http://127.0.0.1:1",
        web_dist_dir=tmp_path / "dist",
    )
    app = create_app(cfg)
    token = cfg.secret_file.read_text().strip()
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/api/health?registry=true").json()["registry_ok"] is True
    assert client.get("/api/diagnostics").status_code == 401
    assert client.get("/api/diagnostics/markdown").status_code == 401

    # Also test authenticated /api/diagnostics and /api/diagnostics/markdown
    auth_headers = {"Authorization": f"Bearer {token}"}
    d_resp = client.get("/api/diagnostics", headers=auth_headers)
    assert d_resp.status_code == 200, d_resp.text
    assert d_resp.json()["schema"] == 1
    dm_resp = client.get("/api/diagnostics/markdown", headers=auth_headers)
    assert dm_resp.status_code == 200, dm_resp.text
    assert "# LAI Diagnostics" in dm_resp.json()["markdown"]
    assert client.get("/api/logs/snapshot").status_code == 401
    assert client.get("/api/logs/snapshot?source=bogus", headers=auth_headers).status_code == 400
    ls_resp = client.get("/api/logs/snapshot?source=events&lines=20", headers=auth_headers)
    assert ls_resp.status_code == 200, ls_resp.text
    assert ls_resp.json()["source"] == "events"

    def broken_registry():
        raise TypeError("unexpected keyword xe_root")

    with monkeypatch.context() as patch:
        patch.setattr(app.state.telemetry, "load_registry_models", broken_registry)
        response = client.get("/api/health?registry=true")
        assert response.json()["registry_ok"] is False
        assert "xe_root" not in response.text
    assert client.get("/api/settings").status_code == 401

    # The secret is never accepted in the URL: it would land in history and logs.
    assert client.get("/api/settings", params={"token": token}).status_code == 401

    # Cookie is Secure when the browser is on HTTPS (Tailscale serve), plain on the
    # desktop shell's http://127.0.0.1, where a Secure cookie could not be stored.
    def login_cookie(origin: str) -> str:
        r = client.post("/api/auth/login", json={"token": token}, headers={"Origin": origin})
        assert r.status_code == 200
        client.cookies.clear()
        return r.headers["set-cookie"].lower()

    assert "; secure" in login_cookie("https://box.tailnet.ts.net")
    assert "; secure" not in login_cookie("http://127.0.0.1:3100")
    assert "httponly" in login_cookie("http://127.0.0.1:3100")

    headers = {"Authorization": f"Bearer {token}"}
    r = client.get("/api/settings", headers=headers)
    assert r.status_code == 200
    assert r.json()["default_model"] == "qwen38-flash-next"

    r2 = client.patch(
        "/api/settings",
        headers=headers,
        json={"projects_root": "/tmp/my-code", "agent_notify_mode": "quiet"},
    )
    assert r2.status_code == 200
    assert r2.json()["projects_root"] == "/tmp/my-code"
    assert r2.json()["agent_notify_mode"] == "quiet"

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


def test_read_project_file_and_session_resolution(tmp_path: Path):
    pytest.importorskip("httpx")
    from jarvis.server.opencode import OpenCodeClient, OpenCodeError
    from jarvis.server.tools import ToolRuntime

    proj_root = tmp_path / "projects"
    demo = proj_root / "DemoRepo"
    demo.mkdir(parents=True)
    (demo / "hello.py").write_text("line1\nline2\nline3\n")
    (tmp_path / "outside.txt").write_text("secret")

    db = JarvisDB(tmp_path / "jarvis.db")
    db.update_settings({"projects_root": str(proj_root)})
    thread = db.create_thread("Work")
    db.upsert_coding_session(
        opencode_session_id="ses_demo1",
        title="Refactor parser",
        project_dir=str(demo),
        model_id="qwen4-35b-c1",
        thread_id=thread["id"],
    )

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
        searxng_url="http://127.0.0.1:1",
        opencode_url="http://127.0.0.1:1",
        ldr_url="http://127.0.0.1:1",
        webui_url="http://127.0.0.1:1",
        web_dist_dir=tmp_path / "dist",
    )
    rt = ToolRuntime(cfg, db, OpenCodeClient("http://127.0.0.1:1"), TelemetryCollector("http://127.0.0.1:1"))

    # Read slice inside repo
    res = rt._tool_read_project_file(
        {"project": "DemoRepo", "path": "hello.py", "start_line": 2, "max_lines": 2},
    )
    assert res["start_line"] == 2
    assert "2: line2" in res["content"]
    assert "3: line3" in res["content"]

    # Path traversal must be rejected
    with pytest.raises(ValueError, match="outside the project"):
        rt._tool_read_project_file({"project": "DemoRepo", "path": "../../outside.txt"})

    # The project itself is confined to projects_root: absolute paths and symlinked
    # folders that land outside it would let `path` reach any file on the machine.
    (tmp_path / "home" / ".ssh").mkdir(parents=True)
    (tmp_path / "home" / ".ssh" / "id_test").write_text("key")
    with pytest.raises(OpenCodeError, match="outside the projects root"):
        rt._tool_read_project_file({"project": str(tmp_path / "home"), "path": ".ssh/id_test"})
    with pytest.raises(OpenCodeError, match="outside the projects root"):
        rt._tool_read_project_file({"project": "/", "path": "etc/hostname"})
    (proj_root / "escape").symlink_to(tmp_path / "home")
    with pytest.raises(OpenCodeError, match="not found"):
        rt._tool_read_project_file({"project": "escape", "path": ".ssh/id_test"})
    with pytest.raises(OpenCodeError, match="not found"):
        rt._tool_read_project_file({"project": "ESCAPE", "path": ".ssh/id_test"})
    with pytest.raises(OpenCodeError):
        rt._tool_read_project_file({"project": "../home", "path": ".ssh/id_test"})
    # ...while an absolute path inside the root still works.
    res_abs = rt._tool_read_project_file({"project": str(demo), "path": "hello.py"})
    assert "1: line1" in res_abs["content"]

    # Smart session resolution by thread or project name without explicit session_id
    sid, pdir, _ = rt._resolve_coding_session({}, thread_id=thread["id"])
    assert sid == "ses_demo1"
    assert pdir == str(demo)
    sid2, _, _ = rt._resolve_coding_session({"project": "demorepo"})
    assert sid2 == "ses_demo1"


def test_coding_session_watcher_emits_permission_and_completion(tmp_path: Path):
    import asyncio

    pytest.importorskip("httpx")
    from jarvis.server.chat import _build_api_messages
    from jarvis.server.watcher import CodingSessionWatcher

    db = JarvisDB(tmp_path / "jarvis.db")
    thread = db.create_thread("Watch Test")
    db.upsert_coding_session(
        opencode_session_id="ses_watch1",
        title="Add caching",
        project_dir=str(tmp_path / "LAI"),
        model_id="qwen4-35b-c1",
        thread_id=thread["id"],
    )

    class FakeOpenCode:
        def __init__(self) -> None:
            self.statuses: dict = {"ses_watch1": {"type": "busy"}}
            self.permissions: list[dict] = []
            self.detail: dict = {
                "session": {"id": "ses_watch1", "title": "Add caching"},
                "status": {"type": "idle"},
                "messages": [
                    {
                        "info": {"role": "assistant"},
                        "parts": [{"type": "text", "text": "Implemented LRU cache and all 12 tests pass."}],
                    },
                ],
                "diffs": [{"file": "lai/cache.py", "additions": 30, "deletions": 2}],
                "permissions": [],
            }

        async def healthy(self) -> bool:
            return True

        async def get_all_statuses(self, _dirs) -> dict:
            return dict(self.statuses)

        async def list_all_permissions(self, _dirs) -> list[dict]:
            return list(self.permissions)

        async def list_all_questions(self, directories: list) -> list:
            return []

        async def get_session_detail(self, _sid, directory=None) -> dict:
            return dict(self.detail)

    class FakeTelemetry:
        def snapshot(self, *, include_services: bool = False) -> dict:
            return {"loaded_models": []}

    events: list[tuple[str, dict]] = []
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
        searxng_url="http://127.0.0.1:1",
        opencode_url="http://127.0.0.1:1",
        ldr_url="http://127.0.0.1:1",
        webui_url="http://127.0.0.1:1",
        web_dist_dir=tmp_path / "dist",
    )
    oc = FakeOpenCode()
    watcher = CodingSessionWatcher(
        config=cfg,
        db=db,
        opencode=oc,  # type: ignore[arg-type]
        telemetry=FakeTelemetry(),  # type: ignore[arg-type]
        publish=lambda ev, data: events.append((ev, data)),
    )
    watcher.mark_dispatched(
        session_id="ses_watch1",
        project_dir=str(tmp_path / "LAI"),
        thread_id=thread["id"],
        title="Add caching",
        model_id="qwen4-35b-c1",
    )

    async def _scenario() -> None:
        # Tick 1: busy -> records saw_busy=True, no completion yet
        await watcher.poll_once()
        assert not any(ev == "coding_session_completed" for ev, _ in events)

        # Tick 2: permission arrives while idle -> emits permission alert once, does NOT complete
        oc.statuses = {}
        oc.permissions = [{"id": "perm_1", "sessionID": "ses_watch1", "title": "Run pytest"}]
        await watcher.poll_once()
        await watcher.poll_once()
        perm_events = [d for ev, d in events if ev == "coding_permission_needed"]
        assert len(perm_events) == 1
        assert "Run pytest" in perm_events[0]["summary"]
        assert not any(ev == "coding_session_completed" for ev, _ in events)

        # Tick 3: permission cleared & idle -> emits completion debrief + persists in thread
        oc.permissions = []
        await watcher.poll_once()
        done_events = [d for ev, d in events if ev == "coding_session_completed"]
        assert len(done_events) == 1
        assert done_events[0]["session_id"] == "ses_watch1"
        assert "cache.py" in done_events[0]["summary"]

    asyncio.run(_scenario())

    # Verify proactive debrief was persisted & _build_api_messages injects session_id
    # only on the latest user turn (never onto assistant turns where the LLM would echo it)
    msgs = db.list_messages(thread["id"])
    assert len(msgs) == 2  # permission alert + completion debrief
    db.add_message(thread["id"], "user", "What changed?")
    api_msgs = _build_api_messages("system", db.list_messages(thread["id"]), model_supports_vision=False)
    assert all("ses_watch1" not in str(m["content"]) for m in api_msgs if m["role"] == "assistant")
    assert "ses_watch1" in str(api_msgs[-1]["content"])
    # Sessions are only known to have been mentioned, so they are never labelled active
    assert "active coding sessions" not in str(api_msgs[-1]["content"])
    assert "status unknown" in str(api_msgs[-1]["content"])
    assert "current local date/time:" in str(api_msgs[-1]["content"])


def test_metrics_normalizes_nested_llama_swap_v249_tokens():
    pytest.importorskip("httpx")
    from jarvis.server.metrics import _normalize_run

    sample = {
        "id": 2376,
        "timestamp": "2026-12-11T23:32:00-06:00",
        "model": "qwen4-35b-c1",
        "resp_status_code": 200,
        "duration_ms": 7489,
        "tokens": {
            "cache_tokens": 95943,
            "draft_tokens": -1,
            "input_tokens": 126,
            "output_tokens": 504,
            "prompt_per_second": 395.91,
            "tokens_per_second": 70.67,
        },
    }
    norm = _normalize_run(sample, "llama-swap")
    assert norm is not None
    assert norm["model_id"] == "qwen4-35b-c1"
    assert norm["prompt_tokens"] == 126
    assert norm["output_tokens"] == 504
    assert norm["cached_tokens"] == 95943
    assert norm["prefill_tps"] == 395.9
    assert norm["decode_tps"] == 70.7
    assert norm["duration_s"] == 7.49
    assert norm["status"] == 200


def test_mcpo_extract_request_schema_resolves_nested_refs():
    pytest.importorskip("httpx")
    from jarvis.server.tools import ToolRuntime

    components = {
        "browser_fill_form_form_model": {
            "type": "object",
            "properties": {
                "fields": {
                    "type": "array",
                    "items": {"$ref": "#/components/schemas/browser_fill_form_form_model_fields_item_model"},
                },
            },
            "required": ["fields"],
        },
        "browser_fill_form_form_model_fields_item_model": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "value": {"type": "string"},
            },
            "required": ["name", "value"],
        },
    }
    op = {
        "requestBody": {
            "content": {
                "application/json": {
                    "schema": {"$ref": "#/components/schemas/browser_fill_form_form_model"},
                },
            },
        },
    }
    extracted = ToolRuntime._extract_request_schema(op, components)
    assert extracted["type"] == "object"
    assert extracted["required"] == ["fields"]
    items = extracted["properties"]["fields"]["items"]
    assert "$ref" not in items
    assert items["type"] == "object"
    assert "name" in items["properties"]
    assert "value" in items["properties"]


def test_fetch_webpage_ssrf_guard_blocks_loopback_and_private_ips():
    pytest.importorskip("httpx")
    from jarvis.server.tools import assert_public_url

    for bad in (
        "http://127.0.0.1:9090/v1/models",
        "http://localhost:3100/api/settings",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/",
        "http://192.168.1.1/",
        "http://[::1]:9090/",
        # Tailscale: CGNAT space is neither private nor global, so is_private missed it
        "https://100.113.45.84:9443/logs",
        "http://100.100.100.100/",
        "http://[fd7a:115c:a1e0::1]/",
        "http://[::ffff:10.0.0.1]/",
        "http://[::ffff:100.64.0.1]/",
        "file:///etc/passwd",
        "ftp://example.com/file",
    ):
        with pytest.raises(ValueError):
            assert_public_url(bad)

    # Public literal IP passes without needing DNS
    assert assert_public_url("https://1.1.1.1/test") == "https://1.1.1.1/test"


def test_voice_transcribe_auto_pulls_missing_model_on_404(monkeypatch):
    import asyncio

    httpx = pytest.importorskip("httpx")
    from jarvis.server import voice

    calls: list[tuple[str, str]] = []
    transcribe_payloads: list[dict] = []

    class FakeAsyncClient:
        def __init__(self, **_kw) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def post(self, url: str, **_kw):
            calls.append(("POST", url))
            if url.endswith("/v1/audio/transcriptions"):
                transcribe_payloads.append(dict(_kw.get("data") or {}))
            req = httpx.Request("POST", url)
            if url.endswith("/v1/audio/transcriptions") and len(calls) == 1:
                return httpx.Response(404, request=req, json={"detail": "model not installed"})
            if "/v1/models/" in url:
                return httpx.Response(200, request=req, json={"ok": True})
            return httpx.Response(200, request=req, json={"text": "hello sir"})

    monkeypatch.setattr(voice.httpx, "AsyncClient", FakeAsyncClient)
    out = asyncio.run(
        voice.transcribe_audio(
            "http://127.0.0.1:8001",
            b"RIFF....WAVE",
            model="Systran/faster-distil-whisper-small.en",
        ),
    )
    assert out == "hello sir"
    assert calls == [
        ("POST", "http://127.0.0.1:8001/v1/audio/transcriptions"),
        ("POST", "http://127.0.0.1:8001/v1/models/Systran/faster-distil-whisper-small.en"),
        ("POST", "http://127.0.0.1:8001/v1/audio/transcriptions"),
    ]
    assert transcribe_payloads and all(p.get("vad_filter") == "false" for p in transcribe_payloads)


def test_chatterbox_token_loop_detector():
    # Pure-logic test (loads _detect_token_loop without needing onnxruntime/librosa installed)
    repo_root = Path(__file__).resolve().parent.parent
    src = (repo_root / "tts/chatterbox/server.py").read_text()
    start = src.index("def _detect_token_loop")
    end = src.index("\n\ndef _generate_speech_tokens", start)
    ns: dict = {}
    exec(src[start:end], ns)
    detect = ns["_detect_token_loop"]

    assert detect([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160]) is None
    # 3 repeats of a 4-token cycle at the tail -> trimmed cleanly back to first occurrence
    looping = [1, 2, 3, 4, 5, 6] + [99, 100, 101, 102] * 3
    trim = detect(looping)
    assert trim is not None
    assert trim == 10
    # 5 repeats of a single stuck token
    stuck = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21] + [777] * 5
    assert detect(stuck) == 13


def test_calendar_and_todo_tools_and_rest_api(tmp_path: Path):
    import asyncio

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
        searxng_url="http://127.0.0.1:1",
        opencode_url="http://127.0.0.1:1",
        ldr_url="http://127.0.0.1:1",
        webui_url="http://127.0.0.1:1",
        web_dist_dir=tmp_path / "dist",
    )
    app = create_app(cfg)
    token = cfg.secret_file.read_text().strip()
    headers = {"Authorization": f"Bearer {token}"}
    client = TestClient(app)

    # 1. Calendar via tool runtime + REST read/update/delete
    ev_res = asyncio.run(
        app.state.tools.execute(
            "upsert_calendar_event",
            {
                "title": "Dentist appointment",
                "start_time": "2026-12-18T14:00",
                "end_time": "2026-12-18T15:00",
                "category": "personal",
                "location": "Downtown Dental",
            },
        ),
    )
    assert ev_res["ok"] is True
    ev_id = ev_res["event"]["id"]

    listed = client.get("/api/calendar", headers=headers, params={"start": "2026-12-18", "end": "2026-12-18"})
    assert listed.status_code == 200
    assert len(listed.json()) == 1
    assert listed.json()[0]["title"] == "Dentist appointment"

    patched = client.patch(f"/api/calendar/{ev_id}", headers=headers, json={"location": "Uptown Clinic"})
    assert patched.status_code == 200
    assert patched.json()["location"] == "Uptown Clinic"

    del_res = asyncio.run(app.state.tools.execute("delete_calendar_event", {"title": "Dentist"}))
    assert del_res["ok"] is True
    assert client.get("/api/calendar", headers=headers).json() == []

    # 2. TODOs via tool runtime + REST (including future idle-queue fields)
    t_res = asyncio.run(
        app.state.tools.execute(
            "upsert_todo",
            {
                "title": "Refactor unit tests",
                "priority": "high",
                "project": "LAI",
                "assignee": "jarvis",
                "due_date": "2026-12-20",
            },
        ),
    )
    assert t_res["ok"] is True
    todo = t_res["todo"]
    assert todo["assignee"] == "jarvis"
    assert todo["auto_eligible"] is True

    all_todos = client.get("/api/todos", headers=headers).json()
    assert len(all_todos) == 1
    assert all_todos[0]["project"] == "LAI"

    done_resp = client.patch(f"/api/todos/{todo['id']}", headers=headers, json={"status": "done"})
    assert done_resp.status_code == 200
    assert done_resp.json()["completed_at"] is not None

    # Default list_todos tool omits completed tasks unless include_done=True
    open_only = asyncio.run(app.state.tools.execute("list_todos", {}))
    assert open_only["count"] == 0
    with_done = asyncio.run(app.state.tools.execute("list_todos", {"include_done": True}))
    assert with_done["count"] == 1

    assert client.delete(f"/api/todos/{todo['id']}", headers=headers).status_code == 200


def test_model_can_reject_but_never_approve_coding_permissions(tmp_path: Path):
    """An approval lets OpenCode run commands on the host, so only the HUD's own
    button may grant one; the model's tool is limited to rejecting."""
    import asyncio

    from jarvis.server.tools import coding
    from jarvis.server.tools.schemas import BUILTIN_SCHEMAS

    schema = next(s for s in BUILTIN_SCHEMAS if s["function"]["name"] == "respond_coding_permission")
    assert schema["function"]["parameters"]["properties"]["decision"]["enum"] == ["reject"]

    class FakeOpenCode:
        def __init__(self) -> None:
            self.replies: list[tuple[str, str, str]] = []

        async def ensure_running(self) -> None:
            return None

        async def reply_permission(self, sid, pid, decision, *, directory=None):
            self.replies.append((sid, pid, decision))
            return {"ok": True, "permission_id": pid, "decision": decision}

    db = JarvisDB(tmp_path / "jarvis.db")
    oc = FakeOpenCode()
    for decision in ("once", "always", "ONCE", "approve"):
        res = asyncio.run(coding.respond_coding_permission(
            db, oc, {"session_id": "ses_1", "permission_id": "per_1", "decision": decision},
        ))
        assert res["ok"] is False
        assert "Approve in the HUD" in res["error"]
    assert oc.replies == []

    res = asyncio.run(coding.respond_coding_permission(
        db, oc, {"session_id": "ses_1", "permission_id": "per_1", "decision": "reject"},
    ))
    assert res["ok"] is True
    assert oc.replies == [("ses_1", "per_1", "reject")]


def test_media_jobs_endpoints_and_tools(tmp_path: Path, monkeypatch):
    fastapi_tc = pytest.importorskip("fastapi.testclient")
    import asyncio

    from jarvis.server.app import create_app
    from jarvis.server.media import parse_sdcpp_progress, sniff_media_format
    from lai.smoke import solid_png

    assert sniff_media_format(solid_png((10, 20, 30), size=8), default_kind="image") == (".png", "image/png")
    assert sniff_media_format(b"\x1a\x45\xdf\xa3" + b"\x00" * 32, default_kind="video") == (
        ".webm",
        "video/webm",
    )
    prog, label = parse_sdcpp_progress(
        {"progress": {"stage": "sampling", "completed": 10, "total": 20, "unit": "steps"}}
    )
    assert prog == pytest.approx(0.525)
    assert "Sampling 10/20 steps" in label
    prog_vae, label_vae = parse_sdcpp_progress({"progress": {"stage": "vae_decode"}})
    assert prog_vae == pytest.approx(0.93)
    assert "VAE" in label_vae

    cfg = ServerConfig(
        host="127.0.0.1",
        port=3100,
        db_path=tmp_path / "jarvis.db",
        secret_file=tmp_path / "jarvis.secret",
        opencode_password_file=tmp_path / "opencode.password",
        swap_base_url="http://127.0.0.1:9090",
        speaches_url="http://127.0.0.1:8001",
        jarvis_tts_url="http://127.0.0.1:8003",
        chatterbox_url="http://127.0.0.1:8004",
        mcpo_url="http://127.0.0.1:8002",
        searxng_url="http://127.0.0.1:8888",
        opencode_url="http://127.0.0.1:4096",
        ldr_url="http://127.0.0.1:5000",
        webui_url="http://127.0.0.1:3000",
        web_dist_dir=tmp_path / "dist",
        media_dir=tmp_path / "media",
    )
    app = create_app(cfg)
    fake_png = solid_png((200, 40, 40), size=16)

    monkeypatch.setattr(
        app.state.media,
        "available_models",
        lambda kind=None: [
            m
            for m in (
                {"id": "z-image-turbo", "name": "Z-Image", "engine": "sd.cpp", "modality": "image"},
                {"id": "wan22-t2v", "name": "Wan 2.2", "engine": "sd.cpp", "modality": "video"},
            )
            if kind is None or m["modality"] == kind
        ],
    )

    async def fake_img(_job):
        return fake_png

    monkeypatch.setattr(app.state.media, "_execute_image_job", fake_img)

    client = fastapi_tc.TestClient(app)
    token = app.state.access_token
    headers = {"Authorization": f"Bearer {token}"}

    # Image tool runs inline and saves the PNG under media_dir
    img_res = asyncio.run(app.state.tools.execute("generate_image", {"prompt": "a red sunset"}))
    assert img_res["status"] == "completed"
    assert img_res["model_id"] == "z-image-turbo"
    file_url = img_res["file_url"]
    assert file_url == f"/api/media/{img_res['job_id']}/file"

    # Unauthenticated file access is rejected; authenticated returns the PNG bytes
    assert client.get(file_url).status_code == 401
    got = client.get(file_url, headers=headers)
    assert got.status_code == 200
    assert got.headers["content-type"].startswith("image/png")
    assert got.content == fake_png

    # List & check tools + REST endpoints
    listed = client.get("/api/media", headers=headers).json()
    assert len(listed["jobs"]) == 1
    assert listed["jobs"][0]["id"] == img_res["job_id"]
    checked = asyncio.run(app.state.tools.execute("check_media_job", {"job_id": img_res["job_id"]}))
    assert checked["status"] == "completed"

    # Delete removes both the DB row and the saved file
    saved_path = tmp_path / "media" / f"{img_res['job_id']}.png"
    assert saved_path.is_file()
    assert client.delete(f"/api/media/{img_res['job_id']}", headers=headers).status_code == 200
    assert not saved_path.exists()
    assert client.get(f"/api/media/{img_res['job_id']}", headers=headers).status_code == 404


def test_per_machine_target_model_resolution_and_coding_dispatch(tmp_path: Path, monkeypatch):
    import asyncio

    from jarvis.server.chat import _build_api_messages
    from jarvis.server.telemetry import (
        effective_target_models,
        resolve_coding_model,
        resolve_target_key,
        resolve_unload_target,
    )
    from jarvis.server.tools import coding

    hp_url = "https://mark-hp.tail2503b4.ts.net:9443"
    sample_models = [
        {"id": "qwen4-35b-c0-low", "engine": "llama.cpp", "modality": "text", "device": "SYCL0"},
        {"id": "qwen4-35b-c1", "engine": "llama.cpp", "modality": "text", "device": "SYCL1"},
        {"id": "qwen4-35b-c1-low", "engine": "llama.cpp", "modality": "text", "device": "SYCL1"},
        {"id": "z-image-turbo", "engine": "sd.cpp", "modality": "image", "device": "SYCL1"},
        {
            "id": "hp/lfm25-24b",
            "engine": "llama.cpp",
            "modality": "text",
            "device": "HP",
            "peer": "hp",
            "peer_label": "mark-HP",
            "peer_url": hp_url,
        },
        {
            "id": "hp/qwen35-9b",
            "engine": "llama.cpp",
            "modality": "text",
            "device": "HP",
            "peer": "hp",
            "peer_label": "mark-HP",
            "peer_url": hp_url,
        },
    ]

    settings = {
        "default_coding_model": "qwen4-35b-c1",
        "agent_models_by_target": {"HP": "hp/qwen35-9b"},
    }
    eff = effective_target_models(settings, sample_models)
    assert eff == {
        "SYCL0": "qwen4-35b-c0-low",
        "SYCL1": "qwen4-35b-c1",
        "HP": "hp/qwen35-9b",
    }

    assert resolve_target_key("hp", sample_models) == "HP"
    assert resolve_target_key("mark-HP", sample_models) == "HP"
    assert resolve_target_key("sycl1", sample_models) == "SYCL1"
    assert resolve_target_key("c0", sample_models) == "SYCL0"

    assert resolve_coding_model(settings, sample_models, target="HP") == ("hp/qwen35-9b", "HP")
    assert resolve_coding_model(settings, sample_models, target="sycl1") == ("qwen4-35b-c1", "SYCL1")
    bare_hp = resolve_coding_model(settings, sample_models, model="qwen35-9b", target="hp")
    assert bare_hp == ("hp/qwen35-9b", "HP")
    assert resolve_coding_model(settings, sample_models) == ("qwen4-35b-c1", "SYCL1")

    with pytest.raises(ValueError, match="Available targets"):
        resolve_coding_model(settings, sample_models, target="nonexistent-box")

    # Peer unload resolves to peer URL + bare model ID; local stays on local proxy
    assert resolve_unload_target("http://127.0.0.1:9090", sample_models, "hp/qwen35-9b") == (
        "https://mark-hp.tail2503b4.ts.net:9443",
        "qwen35-9b",
    )
    assert resolve_unload_target("http://127.0.0.1:9090", sample_models, "qwen4-35b-c1") == (
        "http://127.0.0.1:9090",
        "qwen4-35b-c1",
    )

    # The target map is live state: it is read through get_system_status, never injected
    msgs = _build_api_messages(
        "SYS",
        [{"role": "user", "content": "Run tests on HP"}],
        model_supports_vision=False,
    )
    assert msgs[0]["content"] == "SYS"
    assert "hp/qwen35-9b" not in msgs[1]["content"]
    assert "coding targets" not in msgs[1]["content"]

    # open_coding_session + send_to_coding_session route by target
    proj = tmp_path / "projects" / "LAI"
    proj.mkdir(parents=True)
    db = JarvisDB(tmp_path / "jarvis.db")
    db.update_settings({
        "projects_root": str(tmp_path / "projects"),
        "default_coding_model": "qwen4-35b-c1",
        "agent_models_by_target": {"HP": "hp/qwen35-9b", "SYCL1": "qwen4-35b-c1-low"},
    })

    class FakeOpenCode:
        def __init__(self) -> None:
            self.prompts: list[tuple[str, str | None]] = []

        @staticmethod
        def resolve_project_dir(project: str, root: str) -> str:
            return str(Path(root) / project)

        async def ensure_running(self) -> bool:
            return True

        async def list_all_questions(self, directories: list) -> list:
            return []

        async def create_session(self, directory: str, title: str | None = None) -> dict:
            return {"id": f"ses_{len(self.prompts) + 1}", "title": title or "s"}

        async def send_prompt(self, sid: str, prompt: str, *, directory=None, model_id=None, async_mode=True):
            self.prompts.append((sid, model_id))
            return {"accepted": True}

        async def get_session_detail(self, sid: str, directory=None):
            return {"messages": []}

        @staticmethod
        def external_session_url(sid: str, *, use_tailscale: bool = False) -> str:
            return f"http://127.0.0.1:4096/session/{sid}"

    oc = FakeOpenCode()
    res_hp = asyncio.run(coding.open_coding_session(
        db, oc, {"project": "LAI", "task": "run checks", "target": "HP"}, registry_models=sample_models,
    ))
    assert res_hp["model_id"] == "hp/qwen35-9b"
    assert res_hp["target"] == "HP"

    res_c1 = asyncio.run(coding.open_coding_session(
        db, oc, {"project": "LAI", "task": "fix css", "target": "SYCL1"}, registry_models=sample_models,
    ))
    assert res_c1["model_id"] == "qwen4-35b-c1-low"
    assert res_c1["target"] == "SYCL1"

    res_send = asyncio.run(coding.send_to_coding_session(
        db,
        oc,
        {"session_id": res_c1["session_id"], "prompt": "continue on HP", "target": "hp"},
        registry_models=sample_models,
    ))
    assert res_send["model_id"] == "hp/qwen35-9b"
    assert res_send["target"] == "HP"
    assert oc.prompts == [
        ("ses_1", "hp/qwen35-9b"),
        ("ses_2", "qwen4-35b-c1-low"),
        ("ses_2", "hp/qwen35-9b"),
    ]


def test_peer_model_load_and_unload_endpoints(tmp_path: Path, monkeypatch):
    fastapi_tc = pytest.importorskip("fastapi.testclient")

    from jarvis.server.app import create_app
    from lai.proxy import Proxy, Response

    cfg = ServerConfig(
        host="127.0.0.1",
        port=3100,
        db_path=tmp_path / "jarvis.db",
        secret_file=tmp_path / "jarvis.secret",
        opencode_password_file=tmp_path / "opencode.password",
        swap_base_url="http://127.0.0.1:9090",
        speaches_url="http://127.0.0.1:8001",
        jarvis_tts_url="http://127.0.0.1:8003",
        chatterbox_url="http://127.0.0.1:8004",
        mcpo_url="http://127.0.0.1:8002",
        searxng_url="http://127.0.0.1:8888",
        opencode_url="http://127.0.0.1:4096",
        ldr_url="http://127.0.0.1:5000",
        webui_url="http://127.0.0.1:3000",
        web_dist_dir=tmp_path / "dist",
    )
    app = create_app(cfg)
    sample_models = [
        {
            "id": "hp/qwen35-9b",
            "name": "Qwen3.5-9B · mark-HP",
            "engine": "llama.cpp",
            "modality": "text",
            "device": "HP",
            "peer": "hp",
            "peer_label": "mark-HP",
            "peer_url": "https://mark-hp.tail2503b4.ts.net:9443",
        },
    ]
    monkeypatch.setattr(app.state.telemetry, "load_registry_models", lambda: ({}, sample_models))
    monkeypatch.setattr(
        app.state.telemetry,
        "snapshot",
        lambda include_services=True: {
            "ts": 0.0,
            "swap_up": True,
            "loaded_models": [],
            "gpus": [],
            "peers": [],
            "host": {},
            "services": [],
            "tailscale_dns": None,
        },
    )

    calls: list[tuple[str, str, str | None]] = []

    def fake_chat(self, model_id, messages, **kwargs):
        calls.append(("chat", self.base_url, model_id))
        return Response(200, '{"choices":[]}')

    def fake_unload(self, model_id=None, **kwargs):
        calls.append(("unload", self.base_url, model_id))
        return Response(200, "ok")

    monkeypatch.setattr(Proxy, "chat", fake_chat)
    monkeypatch.setattr(Proxy, "unload", fake_unload)

    client = fastapi_tc.TestClient(app)
    headers = {"Authorization": f"Bearer {app.state.access_token}"}

    # Path parameter with slash (hp/qwen35-9b) matches and loads via local llama-swap
    r_load = client.post("/api/models/hp/qwen35-9b/load", headers=headers)
    assert r_load.status_code == 200
    assert r_load.json()["model_id"] == "hp/qwen35-9b"

    # Unload forwards directly to the remote peer's proxy with the bare model ID
    r_unload = client.post("/api/models/unload?model_id=hp/qwen35-9b", headers=headers)
    assert r_unload.status_code == 200
    assert calls == [
        ("chat", "http://127.0.0.1:9090", "hp/qwen35-9b"),
        ("unload", "https://mark-hp.tail2503b4.ts.net:9443", "qwen35-9b"),
    ]


# Captured from llama-swap v249's /metrics (trimmed).
_SWAP_METRICS = """# HELP llamaswap_cpu_util_percent CPU utilization per core (0-100)
# TYPE llamaswap_cpu_util_percent gauge
llamaswap_cpu_util_percent{core="0"} 9.349593495800299
llamaswap_cpu_util_percent{core="1"} 4.6370967738256335
llamaswap_cpu_util_percent{core="2"} 8.519269776852918
llamaswap_cpu_util_percent{core="3"} 25.5
llamaswap_memory_total_bytes 65397587968
llamaswap_memory_used_bytes 14428405760
llamaswap_memory_free_bytes 2699034624
llamaswap_swap_total_bytes 8588886016
llamaswap_swap_used_bytes 8559525888
llamaswap_load_average{interval="1m"} 1.11
llamaswap_load_average{interval="5m"} 12.83
llamaswap_network_bytes_total{interface="enp13s0",direction="recv"} 261218285916
"""


def test_parse_host_metrics_from_llama_swap() -> None:
    from jarvis.server.telemetry import parse_host_metrics

    host = parse_host_metrics(_SWAP_METRICS)
    assert host == {
        "ram_total_gb": 60.9, "ram_used_gb": 13.4, "ram_pct": 22.1,
        "swap_total_gb": 8.0, "swap_used_gb": 8.0,
        "cpu_pct": 12.0, "cpu_threads": 4, "load_1m": 1.11,
    }
    assert parse_host_metrics("404 page not found") == {}
    assert parse_host_metrics("") == {}


def test_telemetry_snapshot_probes_peers_via_proxy(monkeypatch):
    from jarvis.server.telemetry import TelemetryCollector
    from lai import stack
    from lai.proxy import Proxy, Response

    monkeypatch.setattr(stack, "collect_status", lambda *a, **kw: [])
    monkeypatch.setattr(stack, "tailscale_dns_name", lambda: None)

    def fake_request(self, path: str, *, method: str = "GET", body=None, timeout: float = 30):
        if "mark-hp" in self.base_url:
            if path == "/health":
                return Response(200, "OK")
            if path == "/running":
                return Response(200, '{"running":[{"model":"qwen35-9b"}]}')
            if path == "/metrics":
                return Response(200, _SWAP_METRICS)
        if path == "/health":
            return Response(200, "OK")
        if path == "/running":
            return Response(200, '{"running":[{"model":"qwen4-35b-c0-low"}]}')
        return Response(404, "")

    monkeypatch.setattr(Proxy, "request", fake_request)

    collector = TelemetryCollector("http://127.0.0.1:9090")
    # Fast path (include_services=False) must never block on remote peer HTTP probes
    fast_calls: list[str] = []
    orig_fake = fake_request

    def tracking_request(self, path: str, *, method: str = "GET", body=None, timeout: float = 30):
        fast_calls.append(f"{self.base_url}{path}")
        return orig_fake(self, path, method=method, body=body, timeout=timeout)

    monkeypatch.setattr(Proxy, "request", tracking_request)
    fast_snap = collector.snapshot(include_services=False)
    assert fast_snap["swap_up"] is True
    assert not any("mark-hp" in url or "mark-victus" in url for url in fast_calls)

    snap = collector.snapshot(include_services=True)
    assert snap["swap_up"] is True
    assert "qwen4-35b-c0-low" in snap["loaded_models"]
    assert "hp/qwen35-9b" in snap["loaded_models"]
    hp_peer = next(p for p in snap["peers"] if p["key"] == "hp")
    assert hp_peer["up"] is True
    assert hp_peer["loaded_models"] == ["hp/qwen35-9b"]
    assert hp_peer["host"]["ram_total_gb"] == 60.9
    # A peer whose llama-swap has no /metrics (404) just reports no host stats.
    assert all(p["host"] == {} for p in snap["peers"] if p["key"] != "hp")

    # A single transient peer timeout should not flap an online peer to offline; 2 consecutive should
    def failing_hp_request(self, path: str, *, method: str = "GET", body=None, timeout: float = 30):
        if "mark-hp" in self.base_url:
            return Response(0, "timed out")
        return orig_fake(self, path, method=method, body=body, timeout=timeout)

    monkeypatch.setattr(Proxy, "request", failing_hp_request)
    snap_blip = collector.snapshot(include_services=True)
    assert next(p for p in snap_blip["peers"] if p["key"] == "hp")["up"] is True
    snap_down = collector.snapshot(include_services=True)
    assert next(p for p in snap_down["peers"] if p["key"] == "hp")["up"] is False


def test_git_worktree_isolation_conflict_detection_and_modes(tmp_path: Path):
    import asyncio
    import subprocess

    from jarvis.server import worktrees
    from jarvis.server.tools import coding
    from jarvis.server.worktrees import WorktreeError

    projects_root = tmp_path / "projects"
    repo = projects_root / "demo"
    repo.mkdir(parents=True)

    def git(*args: str, cwd: Path = repo) -> None:
        proc = subprocess.run(
            ["git", "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"git {args} failed: {proc.stderr}"

    git("init")
    git("config", "user.name", "Test User")
    git("config", "user.email", "test@example.com")
    (repo / "shared.txt").write_text("line1\n")
    git("add", "-A")
    git("commit", "-m", "initial")

    # Safety check: unmanaged path is refused
    with pytest.raises(WorktreeError, match="unmanaged"):
        worktrees.remove_worktree(repo, repo, projects_root)

    # Launch two isolated worktree coding sessions on the SAME repo
    db = JarvisDB(tmp_path / "jarvis.db")
    db.update_settings({
        "projects_root": str(projects_root),
        "default_coding_model": "qwen4-35b-c1",
        "orchestrator_mode": "supervised",
    })

    class FakeOpenCode:
        def __init__(self) -> None:
            self.created: list[tuple[str, str]] = []

        @staticmethod
        def resolve_project_dir(project: str, root: str) -> str:
            return str(Path(root) / project)

        async def ensure_running(self) -> bool:
            return True

        async def create_session(self, directory: str, title: str | None = None) -> dict:
            sid = f"ses_{len(self.created) + 1}"
            self.created.append((sid, directory))
            return {"id": sid, "title": title or sid}

        async def send_prompt(self, sid: str, prompt: str, *, directory=None, model_id=None, async_mode=True):
            return {"accepted": True}

        @staticmethod
        def external_session_url(sid: str, *, use_tailscale: bool = False) -> str:
            return f"http://127.0.0.1:4096/session/{sid}"

    oc = FakeOpenCode()
    s1 = asyncio.run(coding.open_coding_session(
        db, oc, {"project": "demo", "task": "add alpha", "worktree": True},
    ))
    s2 = asyncio.run(coding.open_coding_session(
        db, oc, {"project": "demo", "task": "add beta", "worktree": True},
    ))
    wt1 = Path(s1["worktree_dir"])
    wt2 = Path(s2["worktree_dir"])
    assert wt1 != wt2 and wt1.is_dir() and wt2.is_dir()
    assert s1["branch_name"].startswith("jarvis/")
    assert s2["branch_name"].startswith("jarvis/")

    # Worker 1 edits alpha.txt; Worker 2 edits shared.txt
    (wt1 / "alpha.txt").write_text("hello alpha\n")
    git("add", "-A", cwd=wt1)
    git("commit", "-m", "worker 1 alpha", cwd=wt1)

    (wt2 / "shared.txt").write_text("worker 2 version\n")
    git("add", "-A", cwd=wt2)
    git("commit", "-m", "worker 2 shared", cwd=wt2)

    # Inspect diff + conflict check on worker 1
    info1 = coding.inspect_worktree_diff(db, {"session_id": s1["session_id"]})
    assert info1["merge_check"]["clean"] is True
    assert len(info1["commits"]) == 1

    # Supervised mode blocks autonomous tool merge, returning requires_approval=True
    blocked = coding.merge_coding_worktree(db, {"session_id": s1["session_id"]}, allow_supervised=False)
    assert blocked["ok"] is False
    assert blocked["requires_approval"] is True

    # Autonomous mode allows merging worker 1 cleanly + cleaning up
    db.update_settings({"orchestrator_mode": "autonomous"})
    merged1 = coding.merge_coding_worktree(
        db, {"session_id": s1["session_id"], "cleanup": True}, allow_supervised=False,
    )
    assert merged1["ok"] is True
    assert merged1["cleaned_up"] is True
    assert (repo / "alpha.txt").read_text() == "hello alpha\n"
    assert not wt1.exists()

    # Now introduce a real conflict on main repo's shared.txt before merging worker 2
    (repo / "shared.txt").write_text("main conflicting version\n")
    git("add", "-A")
    git("commit", "-m", "main edit")

    info2 = coding.inspect_worktree_diff(db, {"session_id": s2["session_id"]})
    assert info2["merge_check"]["clean"] is False
    assert any("shared.txt" in c for c in info2["merge_check"]["conflicts"])

    with pytest.raises(WorktreeError, match="Merge conflicts"):
        coding.merge_coding_worktree(db, {"session_id": s2["session_id"]}, allow_supervised=True)

    # Cleanup worker 2 cleanly
    cleaned = coding.cleanup_coding_worktree(
        db, {"session_id": s2["session_id"], "delete_branch": True, "force": True},
    )
    assert cleaned["ok"] is True
    assert cleaned["removed_dir"] is True
    assert cleaned["deleted_branch"] is True
    assert not wt2.exists()


def test_mission_dag_scheduler_and_lifecycle(tmp_path: Path):
    import asyncio
    import subprocess

    from jarvis.server.missions import (
        MissionError,
        MissionManager,
        infer_target_tier,
        select_target_for_task,
        validate_task_dag,
    )

    # 1. DAG validation: cycles, unknown deps, duplicate roles
    with pytest.raises(MissionError, match="cycle"):
        validate_task_dag([
            {"role": "a", "prompt": "do a", "depends_on": ["b"]},
            {"role": "b", "prompt": "do b", "depends_on": ["a"]},
        ])
    with pytest.raises(MissionError, match="unknown role"):
        validate_task_dag([{"role": "a", "prompt": "do a", "depends_on": ["ghost"]}])
    with pytest.raises(MissionError, match="Duplicate"):
        validate_task_dag([
            {"role": "a", "prompt": "1"},
            {"role": "a", "prompt": "2"},
        ])

    # 2. Capability tier inference & complexity-aware fleet routing
    fleet_models = [
        {"id": "qwen4-35b-c0-low", "name": "Qwen4-35B Q4_K_XL · SYCL0", "engine": "llama.cpp",
         "modality": "text", "device": "SYCL0", "vram_gb": 29},
        {"id": "qwen4-35b-c1", "name": "Qwen4-35B Q4_K_XL · SYCL1", "engine": "llama.cpp",
         "modality": "text", "device": "SYCL1", "vram_gb": 29},
        {"id": "victus/qwen4-35b", "name": "Qwen4-35B Q4_K_XL · mark-Victus", "engine": "llama.cpp",
         "modality": "text", "device": "VICTUS", "peer": "victus", "vram_gb": 5.0},
        {"id": "hp/qwen4-35b", "name": "Qwen4-35B UD-IQ2_XXS · mark-HP", "engine": "llama.cpp",
         "modality": "text", "device": "HP", "peer": "hp", "vram_gb": 6.5},
    ]
    eff = {
        "SYCL0": "qwen4-35b-c0-low",
        "SYCL1": "qwen4-35b-c1",
        "VICTUS": "victus/qwen4-35b",
        "HP": "hp/qwen4-35b",
    }
    by_id = {m["id"]: m for m in fleet_models}
    assert infer_target_tier("SYCL1", by_id["qwen4-35b-c1"]) == 1
    assert infer_target_tier("VICTUS", by_id["victus/qwen4-35b"]) == 1
    assert infer_target_tier("HP", by_id["hp/qwen4-35b"]) == 2  # 2-bit quant -> helper tier

    online = {"VICTUS": True, "HP": True}
    # High complexity prefers SYCL1, then VICTUS, then queues instead of downgrading to Tier 2 HP
    assert select_target_for_task(
        "high", "auto", effective_targets=eff, models=fleet_models, online_peers=online, busy_targets=set(),
    ) == "SYCL1"
    assert select_target_for_task(
        "high", "auto", effective_targets=eff, models=fleet_models,
        online_peers=online, busy_targets={"SYCL1"},
    ) == "VICTUS"
    assert select_target_for_task(
        "high", "auto", effective_targets=eff, models=fleet_models, online_peers=online,
        busy_targets={"SYCL1", "VICTUS"},
    ) is None

    # Low complexity prefers HP first so Tier 1 stays free; overflows to VICTUS if HP is offline
    assert select_target_for_task(
        "low", "auto", effective_targets=eff, models=fleet_models, online_peers=online, busy_targets=set(),
    ) == "HP"
    assert select_target_for_task(
        "low", "auto", effective_targets=eff, models=fleet_models,
        online_peers={"VICTUS": True, "HP": False}, busy_targets=set(),
    ) == "VICTUS"

    # 3. End-to-end MissionManager with real git worktrees, DAG unlocking, and merge modes
    projects_root = tmp_path / "projects"
    repo = projects_root / "swarmdemo"
    repo.mkdir(parents=True)

    def git(*args: str, cwd: Path = repo) -> None:
        proc = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"git {args} failed: {proc.stderr}"

    git("init")
    git("config", "user.name", "Test User")
    git("config", "user.email", "test@example.com")
    (repo / "README.md").write_text("# demo\n")
    git("add", "-A")
    git("commit", "-m", "init")

    db = JarvisDB(tmp_path / "jarvis.db")
    db.update_settings({
        "projects_root": str(projects_root),
        "default_coding_model": "qwen4-35b-c1",
        "orchestrator_mode": "supervised",
    })

    class FakeTelemetry:
        def load_registry_models(self):
            return {"SYCL0": 31.0, "SYCL1": 32.0}, fleet_models

        def snapshot(self, include_services: bool = False):
            return {
                "swap_up": True,
                "loaded_models": [],
                "peers": [
                    {"key": "victus", "id": "VICTUS", "label": "mark-Victus", "up": True},
                    {"key": "hp", "id": "HP", "label": "mark-HP", "up": True},
                ],
            }

    class FakeOpenCode:
        def __init__(self) -> None:
            self.dispatches: list[dict] = []

        @staticmethod
        def resolve_project_dir(project: str, root: str) -> str:
            p = Path(project)
            return str(p) if p.is_absolute() else str(Path(root) / project)

        async def ensure_running(self) -> bool:
            return True

        async def create_session(self, directory: str, title: str | None = None) -> dict:
            return {"id": f"ses_{len(self.dispatches) + 1}", "title": title or "s"}

        async def send_prompt(self, sid: str, prompt: str, *, directory=None, model_id=None, async_mode=True):
            self.dispatches.append({"sid": sid, "dir": directory, "model": model_id, "prompt": prompt})
            return {"accepted": True}

        @staticmethod
        def external_session_url(sid: str, *, use_tailscale: bool = False) -> str:
            return f"http://127.0.0.1:4096/session/{sid}"

    oc = FakeOpenCode()
    mgr = MissionManager(db=db, opencode=oc, telemetry=FakeTelemetry())  # type: ignore[arg-type]

    created = asyncio.run(mgr.create_mission(
        project="swarmdemo",
        goal="Build feature X with tests and review",
        initial_note="API contract: expose /api/x",
        tasks=[
            {"role": "backend", "title": "Core API", "prompt": "Build backend", "complexity": "high"},
            {"role": "tests", "title": "Unit tests", "prompt": "Write tests", "complexity": "low"},
            {
                "role": "reviewer",
                "title": "Final check",
                "prompt": "Review outputs",
                "complexity": "medium",
                "depends_on": ["backend", "tests"],
                "worktree": False,
            },
        ],
    ))
    mission = created["mission"]
    by_role = {t["role"]: t for t in mission["tasks"]}
    assert by_role["backend"]["status"] == "running"
    assert by_role["backend"]["resolved_target"] == "SYCL1"
    assert by_role["tests"]["status"] == "running"
    assert by_role["tests"]["resolved_target"] == "HP"
    assert by_role["reviewer"]["status"] == "queued"

    # Simulate both workers committing changes on their isolated worktrees and finishing
    wt_be = Path(by_role["backend"]["worktree_dir"])
    (wt_be / "api.py").write_text("API = True\n")
    git("add", "-A", cwd=wt_be)
    git("commit", "-m", "backend api", cwd=wt_be)
    db.update_mission_task(
        by_role["backend"]["id"], status="done", result_summary="Added api.py", changed_files=["api.py"],
    )

    wt_ts = Path(by_role["tests"]["worktree_dir"])
    (wt_ts / "test_api.py").write_text("assert True\n")
    git("add", "-A", cwd=wt_ts)
    git("commit", "-m", "unit tests", cwd=wt_ts)
    db.update_mission_task(
        by_role["tests"]["id"],
        status="done",
        result_summary="Added test_api.py",
        changed_files=["test_api.py"],
    )

    # Dispatch unlocks reviewer and injects upstream summaries + mission note into prompt
    dispatched = asyncio.run(mgr.dispatch_ready(mission["id"]))
    assert len(dispatched) == 1
    assert dispatched[0]["role"] == "reviewer"
    rev_prompt = oc.dispatches[-1]["prompt"]
    assert "Added api.py" in rev_prompt
    assert "API contract: expose /api/x" in rev_prompt

    # Supervised mode blocks tool merge; switching Settings to autonomous unblocks it
    blocked = mgr.merge_mission(mission["id"], allow_supervised=False)
    assert blocked["ok"] is False and blocked["requires_approval"] is True

    db.update_settings({"orchestrator_mode": "autonomous"})
    try:
        merged = mgr.merge_mission(mission["id"], allow_supervised=False, cleanup=True)
    finally:
        db.update_settings({"orchestrator_mode": "supervised"})
    assert merged["ok"] is True
    assert len(merged["merged"]) == 2
    assert (repo / "api.py").is_file()
    assert (repo / "test_api.py").is_file()
    assert not wt_be.exists() and not wt_ts.exists()


def test_mission_orchestrator_event_loop_autonomous_merge_and_turn_cap(tmp_path: Path, monkeypatch):
    import asyncio
    import json
    import subprocess

    from jarvis.server.missions import MissionManager
    from jarvis.server.orchestrator import MissionOrchestrator
    from jarvis.server.tools import ToolRuntime

    projects_root = tmp_path / "projects"
    repo = projects_root / "orchdemo"
    repo.mkdir(parents=True)

    def git(*args: str, cwd: Path = repo) -> None:
        proc = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"git {args} failed: {proc.stderr}"

    git("init")
    git("config", "user.name", "Test User")
    git("config", "user.email", "test@example.com")
    (repo / "README.md").write_text("# orch\n")
    git("add", "-A")
    git("commit", "-m", "init")

    db = JarvisDB(tmp_path / "jarvis.db")
    db.update_settings({
        "projects_root": str(projects_root),
        "default_model": "qwen4-35b-c0-low",
        "default_coding_model": "qwen4-35b-c1",
        "orchestrator_mode": "autonomous",
    })
    thread = db.create_thread("Swarm Chat", "qwen4-35b-c0-low")

    fleet_models = [
        {"id": "qwen4-35b-c0-low", "name": "Qwen4-35B Q4_K_XL · SYCL0", "engine": "llama.cpp",
         "modality": "text", "device": "SYCL0", "vram_gb": 29},
        {"id": "qwen4-35b-c1", "name": "Qwen4-35B Q4_K_XL · SYCL1", "engine": "llama.cpp",
         "modality": "text", "device": "SYCL1", "vram_gb": 29},
    ]

    class FakeTelemetry:
        def load_registry_models(self):
            return {"SYCL0": 31.0, "SYCL1": 32.0}, fleet_models

        def snapshot(self, include_services: bool = False):
            return {"swap_up": True, "loaded_models": ["qwen4-35b-c0-low"], "peers": []}

    class FakeOpenCode:
        def __init__(self) -> None:
            self.n = 0

        @staticmethod
        def resolve_project_dir(project: str, root: str) -> str:
            p = Path(project)
            return str(p) if p.is_absolute() else str(Path(root) / project)

        async def ensure_running(self) -> bool:
            return True

        async def create_session(self, directory: str, title: str | None = None) -> dict:
            self.n += 1
            return {"id": f"ses_o{self.n}", "title": title or "s"}

        async def send_prompt(self, sid: str, prompt: str, *, directory=None, model_id=None, async_mode=True):
            return {"accepted": True}

        @staticmethod
        def external_session_url(sid: str, *, use_tailscale: bool = False) -> str:
            return f"http://127.0.0.1:4096/session/{sid}"

    events: list[tuple[str, dict]] = []

    def publish(ev: str, payload: dict) -> None:
        events.append((ev, payload))

    cfg = ServerConfig(
        host="127.0.0.1",
        port=3100,
        db_path=tmp_path / "jarvis.db",
        secret_file=tmp_path / "jarvis.secret",
        opencode_password_file=tmp_path / "opencode.password",
        swap_base_url="http://127.0.0.1:9090",
        speaches_url="http://127.0.0.1:8001",
        jarvis_tts_url="http://127.0.0.1:8003",
        chatterbox_url="http://127.0.0.1:8004",
        mcpo_url="http://127.0.0.1:8002",
        searxng_url="http://127.0.0.1:8888",
        opencode_url="http://127.0.0.1:4096",
        ldr_url="http://127.0.0.1:5000",
        webui_url="http://127.0.0.1:3000",
        web_dist_dir=tmp_path / "dist",
    )
    oc = FakeOpenCode()
    tel = FakeTelemetry()
    mgr = MissionManager(db=db, opencode=oc, telemetry=tel, publish=publish)  # type: ignore[arg-type]
    tools = ToolRuntime(cfg, db, oc, tel, publish=publish, missions=mgr)  # type: ignore[arg-type]
    orch = MissionOrchestrator(config=cfg, db=db, missions=mgr, tools=tools, publish=publish)
    # This test covers the flow without per-task review (test_review_* cover reviews).
    db.update_settings({"review_mission_tasks": False})

    # Create a 2-stage autonomous mission: builder -> verifier
    created = asyncio.run(mgr.create_mission(
        project="orchdemo",
        goal="Add module and verify",
        mode="autonomous",
        thread_id=thread["id"],
        tasks=[
            {"role": "builder", "title": "Build", "prompt": "Create mod.py", "complexity": "high"},
            {
                "role": "verifier",
                "title": "Verify",
                "prompt": "Check mod.py",
                "complexity": "low",
                "depends_on": ["builder"],
                "worktree": False,
            },
        ],
    ))
    mission_id = created["mission"]["id"]
    builder = next(t for t in created["mission"]["tasks"] if t["role"] == "builder")
    wt = Path(builder["worktree_dir"])
    (wt / "mod.py").write_text("VALUE = 42\n")
    git("add", "-A", cwd=wt)
    git("commit", "-m", "add mod.py", cwd=wt)

    # Mock coordinator LLM: round 1 calls merge_mission, round 2 returns final debrief
    llm_calls = 0
    coordinator_payloads: list[dict] = []

    class FakeResp:
        def __init__(self, body: dict) -> None:
            self.status_code = 200
            self._body = body

        def json(self) -> dict:
            return self._body

    async def fake_post(self, url: str, json: dict | None = None, **kwargs):
        nonlocal llm_calls
        llm_calls += 1
        coordinator_payloads.append(json or {})
        if llm_calls == 1:
            return FakeResp({
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "merge_mission",
                                "arguments": f'{{"mission_id": "{mission_id}", "cleanup": true}}',
                            },
                        }],
                    },
                }],
            })
        return FakeResp({
            "choices": [{
                "message": {"content": "Sir, the swarm finished cleanly and mod.py is merged."},
            }],
        })

    import httpx
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    async def complete(sid: str, **kw) -> bool:
        # Wakeups run in the background; wait for them so their effects are visible.
        handled = await orch.on_session_completed(sid, **kw)
        await orch.drain()
        return handled

    # Stage 1 completes -> unlocks verifier WITHOUT waking coordinator LLM yet
    handled1 = asyncio.run(complete(
        builder["opencode_session_id"],
        last_text="Created mod.py",
        changed_files=["mod.py"],
        tool_errors=[],
    ))
    assert handled1 is True
    assert llm_calls == 0

    mid_state = db.get_mission(mission_id)
    assert mid_state is not None
    verifier = next(t for t in mid_state["tasks"] if t["role"] == "verifier")
    assert verifier["status"] == "running"

    # Stage 2 completes -> all tasks terminal -> wakes coordinator -> auto-merges -> posts debrief!
    handled2 = asyncio.run(complete(
        verifier["opencode_session_id"],
        last_text="All checks passed",
        changed_files=[],
        tool_errors=[],
    ))
    assert handled2 is True
    assert llm_calls == 2
    # Every round carries the coordinator budget; the pinned -low model gets no effort kwargs.
    assert [p.get("max_tokens") for p in coordinator_payloads] == [4096, 4096]
    assert all("chat_template_kwargs" not in p for p in coordinator_payloads)
    assert (repo / "mod.py").read_text() == "VALUE = 42\n"
    assert not wt.exists()

    final_mission = db.get_mission(mission_id)
    assert final_mission is not None and final_mission["status"] == "completed"
    msgs = db.list_messages(thread["id"])
    assert any("mod.py is merged" in m["content"] for m in msgs)
    assert any(ev == "mission_completed" for ev, _ in events)

    # Verify hard max_turns cap prevents infinite coordinator loops
    m2 = db.create_mission(
        title="Capped", goal="Test cap", project="orchdemo", repo_dir=str(repo),
        mode="supervised", max_turns=1, thread_id=thread["id"],
    )
    t2 = db.add_mission_task(
        mission_id=m2["id"], role="solo", title="Solo", prompt="Work", use_worktree=False,
    )
    db.update_mission(m2["id"], coordinator_turns=1)
    db.update_mission_task(t2["id"], status="running", opencode_session_id="ses_cap")
    prev_calls = llm_calls
    asyncio.run(complete(
        "ses_cap", last_text="boom", changed_files=[], tool_errors=["syntax error"],
    ))
    assert llm_calls == prev_calls  # LLM was NOT invoked past max_turns
    capped_state = db.get_mission(m2["id"])
    assert capped_state is not None and capped_state["status"] == "failed"
    assert json.dumps(db.list_messages(thread["id"])).find("turn limit") != -1


def test_watcher_auto_dispatches_queued_mission_tasks_when_peer_recovers(tmp_path: Path):
    import asyncio
    import subprocess

    from jarvis.server.missions import MissionManager
    from jarvis.server.orchestrator import MissionOrchestrator
    from jarvis.server.tools import ToolRuntime
    from jarvis.server.watcher import CodingSessionWatcher

    projects_root = tmp_path / "projects"
    repo = projects_root / "autodisp"
    repo.mkdir(parents=True)
    for cmd in (
        ["git", "-C", str(repo), "init"],
        ["git", "-C", str(repo), "config", "user.name", "Test"],
        ["git", "-C", str(repo), "config", "user.email", "t@example.com"],
    ):
        subprocess.run(cmd, check=True, capture_output=True)
    (repo / "README.md").write_text("hi\n")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)

    db = JarvisDB(tmp_path / "jarvis.db")
    db.update_settings({"projects_root": str(projects_root), "default_coding_model": "qwen4-35b-c1"})

    fleet_models = [
        {"id": "qwen4-35b-c1", "name": "Qwen4-35B Q4_K_XL · SYCL1", "engine": "llama.cpp",
         "modality": "text", "device": "SYCL1", "vram_gb": 29},
        {"id": "victus/qwen4-35b", "name": "Qwen4-35B Q4_K_XL · mark-Victus", "engine": "llama.cpp",
         "modality": "text", "device": "VICTUS", "peer": "victus", "vram_gb": 5.0},
    ]
    victus_online = False

    class FlippingTelemetry:
        def load_registry_models(self):
            return {"SYCL1": 32.0}, fleet_models

        def snapshot(self, include_services: bool = False):
            return {
                "swap_up": True,
                "loaded_models": [],
                "peers": [{"key": "victus", "id": "VICTUS", "label": "mark-Victus", "up": victus_online}],
            }

    class FakeOpenCode:
        def __init__(self) -> None:
            self.n = 0

        @staticmethod
        def resolve_project_dir(project: str, root: str) -> str:
            p = Path(project)
            return str(p) if p.is_absolute() else str(Path(root) / project)

        async def healthy(self) -> bool:
            return False

        async def ensure_running(self) -> bool:
            return True

        async def create_session(self, directory: str, title: str | None = None) -> dict:
            self.n += 1
            return {"id": f"ses_ad{self.n}", "title": title or "s"}

        async def send_prompt(self, sid: str, prompt: str, *, directory=None, model_id=None, async_mode=True):
            return {"accepted": True}

        @staticmethod
        def external_session_url(sid: str, *, use_tailscale: bool = False) -> str:
            return f"http://127.0.0.1:4096/session/{sid}"

    cfg = ServerConfig(
        host="127.0.0.1", port=3100, db_path=tmp_path / "jarvis.db",
        secret_file=tmp_path / "s", opencode_password_file=tmp_path / "p",
        swap_base_url="http://127.0.0.1:9090", speaches_url="http://127.0.0.1:8001",
        jarvis_tts_url="http://127.0.0.1:8003", chatterbox_url="http://127.0.0.1:8004",
        mcpo_url="http://127.0.0.1:8002", searxng_url="http://127.0.0.1:8888",
        opencode_url="http://127.0.0.1:4096", ldr_url="http://127.0.0.1:5000",
        webui_url="http://127.0.0.1:3000", web_dist_dir=tmp_path / "dist",
    )
    oc = FakeOpenCode()
    tel = FlippingTelemetry()
    mgr = MissionManager(db=db, opencode=oc, telemetry=tel)  # type: ignore[arg-type]
    tools = ToolRuntime(cfg, db, oc, tel, missions=mgr)  # type: ignore[arg-type]
    orch = MissionOrchestrator(config=cfg, db=db, missions=mgr, tools=tools)
    watcher = CodingSessionWatcher(
        config=cfg, db=db, opencode=oc, telemetry=tel, publish=lambda *a: None,  # type: ignore[arg-type]
    )
    watcher.orchestrator = orch

    # Victus starts offline -> task 1 runs on SYCL1, task 2 stays queued
    res = asyncio.run(mgr.create_mission(
        project="autodisp",
        goal="Two parallel tasks",
        tasks=[
            {"role": "w1", "prompt": "p1", "complexity": "high"},
            {"role": "w2", "prompt": "p2", "complexity": "high"},
        ],
    ))
    by_role = {t["role"]: t for t in res["mission"]["tasks"]}
    assert by_role["w1"]["status"] == "running" and by_role["w1"]["resolved_target"] == "SYCL1"
    assert by_role["w2"]["status"] == "queued"

    # Victus comes back online -> watcher.poll_once() automatically dispatches w2 onto VICTUS!
    victus_online = True
    asyncio.run(watcher.poll_once())
    refreshed = db.get_mission(res["mission"]["id"])
    assert refreshed is not None
    by_role2 = {t["role"]: t for t in refreshed["tasks"]}
    assert by_role2["w2"]["status"] == "running"
    assert by_role2["w2"]["resolved_target"] == "VICTUS"


def test_voice_transcript_guard_and_extended_sanitizer():
    pytest.importorskip("httpx")
    from jarvis.server.voice import analyze_transcript, sanitize_for_speech

    # Silence phantoms and trailing YouTube outros are stripped cleanly
    # Phrases people really say go to review instead of vanishing; pure junk is dropped
    assert analyze_transcript("Thank you for watching.") == ("Thank you for watching.", True)
    assert analyze_transcript("Thank you.") == ("Thank you.", True)
    assert analyze_transcript("   you  ") == ("", False)
    assert analyze_transcript("...") == ("", False)
    assert analyze_transcript("Check SYCL1 temps. Thank you for watching.") == ("Check SYCL1 temps.", False)

    # Normal long multi-sentence dialogue is clean and NOT flagged suspicious
    normal = (
        "Hey Jarvis, let's think through how we want to refactor the model registry before making edits. "
        "Check models.py and get back to me with a couple options."
    )
    assert analyze_transcript(normal) == (normal, False)

    # Whisper repetition loops ARE flagged suspicious so the UI holds them for review
    loop_phrase = " ".join(["and then we should check the logs"] * 3)
    cleaned, suspicious = analyze_transcript(loop_phrase)
    assert cleaned == loop_phrase
    assert suspicious is True

    stuck_word = "yes yes yes yes yes"
    _, suspicious_word = analyze_transcript(stuck_word)
    assert suspicious_word is True

    # Extended speech sanitizer handles J.A.R.V.I.S., arrows, tok/s, percentages, and markdown tables
    spoken = sanitize_for_speech(
        "J.A.R.V.I.S. moved ~25% faster: 58 -> 74 tok/s.\n| Col | Val |\n|---|---|\n| a | 1 |"
    )
    assert "Jarvis" in spoken
    assert "about 25 percent" in spoken
    assert "58 to 74 tokens per second" in spoken
    assert "| Col |" not in spoken
    table_only = sanitize_for_speech("| Col | Val |\n|---|---|\n| a | 1 |")
    assert table_only == "I've displayed the details on screen, sir."


def test_chatterbox_fallback_to_piper_on_degraded_header(monkeypatch):
    import asyncio

    httpx = pytest.importorskip("httpx")
    from jarvis.server import voice

    seen_urls: list[str] = []

    class FakeAsyncClient:
        def __init__(self, **_kw) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def post(self, url: str, **_kw):
            seen_urls.append(url)
            req = httpx.Request("POST", url)
            if ":8004/" in url:
                return httpx.Response(
                    200,
                    request=req,
                    content=b"RIFF" + b"\x00" * 200,
                    headers={"content-type": "audio/wav", "x-tts-quality": "degraded"},
                )
            return httpx.Response(
                200,
                request=req,
                content=b"ID3-PIPER-FALLBACK",
                headers={"content-type": "audio/mpeg"},
            )

    monkeypatch.setattr(voice.httpx, "AsyncClient", FakeAsyncClient)
    audio, ctype = asyncio.run(
        voice.synthesize_speech(
            text="All systems nominal, sir.",
            engine="chatterbox",
            voice="jarvis",
            jarvis_tts_url="http://127.0.0.1:8003",
            speaches_url="http://127.0.0.1:8001",
            chatterbox_url="http://127.0.0.1:8004",
        ),
    )
    assert audio == b"ID3-PIPER-FALLBACK"
    assert ctype == "audio/mpeg"
    assert seen_urls == [
        "http://127.0.0.1:8004/v1/audio/speech",
        "http://127.0.0.1:8003/v1/audio/speech",
    ]


def test_chatterbox_chunk_splitter_and_degeneracy_check():
    import re as _re

    repo_root = Path(__file__).resolve().parent.parent
    src = (repo_root / "tts/chatterbox/server.py").read_text()
    re_start = src.index("_JARVIS_RE = ")
    re_end = src.index("\n_PUNCT_TABLE = ", re_start)
    fn_start = src.index("def _normalize_text")
    fn_end = src.index("\n\ndef _apply_repetition_penalty", fn_start)
    ns: dict = {
        "re": _re,
        "MAX_CHUNK_CHARS": 135,
        "_PUNCT_TABLE": str.maketrans({
            "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
            "\u2013": ", ", "\u2014": ", ", "\u2026": ".", "\u00a0": " ",
        }),
    }
    exec(src[re_start:re_end] + "\n" + src[fn_start:fn_end], ns)
    split_fn = ns["_split_for_chatterbox"]
    degen_fn = ns["_is_degenerate_tokens"]

    long_text = (
        "J.A.R.V.I.S. checked models.py on SYCL0 and verified that version 3.1 is healthy. "
        "We should split long explanations into short natural phrases so Chatterbox stays sharp "
        "and never wanders into garbled speech even on detailed multi-sentence responses."
    )
    chunks = split_fn(long_text, max_chars=120)
    assert len(chunks) >= 2
    assert all(len(c) <= 122 for c in chunks)
    assert any("models.py" in c for c in chunks)
    assert any("3.1" in c for c in chunks)
    assert all("J.A.R.V.I.S" not in c for c in chunks)

    assert degen_fn(120, 60, True, False) is False
    assert degen_fn(120, 60, False, False) is True
    assert degen_fn(120, 60, True, True) is True
    assert degen_fn(5, 80, True, False) is True
    assert degen_fn(400, 50, True, False) is True


def test_plan_act_mode_and_always_confirm_actions(tmp_path: Path):
    import asyncio

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from jarvis.server.app import create_app
    from jarvis.server.tools import is_read_only_tool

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
        searxng_url="http://127.0.0.1:1",
        opencode_url="http://127.0.0.1:1",
        ldr_url="http://127.0.0.1:1",
        webui_url="http://127.0.0.1:1",
        web_dist_dir=tmp_path / "dist",
    )
    app = create_app(cfg)
    token = cfg.secret_file.read_text().strip()
    headers = {"Authorization": f"Bearer {token}"}
    client = TestClient(app)

    # Defaults: Act mode, Always Confirm ON
    settings = client.get("/api/settings", headers=headers).json()
    assert settings["default_chat_mode"] == "act"
    assert settings["confirm_before_action"] is True

    # Thread inherits default_chat_mode and can toggle to Plan mode
    thread = client.post("/api/threads", headers=headers, json={"title": "Planning"}).json()
    assert thread["mode"] == "act"
    patched = client.patch(f"/api/threads/{thread['id']}", headers=headers, json={"mode": "plan"}).json()
    assert patched["mode"] == "plan"

    # Plan mode schema filter strictly omits all action/dispatch tools
    ro_schemas = asyncio.run(app.state.tools.all_tool_schemas(include_mcpo=False, read_only_only=True))
    ro_names = {s["function"]["name"] for s in ro_schemas}
    assert "read_project_file" in ro_names
    assert "propose_plan" in ro_names
    for blocked in (
        "open_coding_session",
        "create_mission",
        "upsert_todo",
        "generate_image",
        "load_model",
    ):
        assert blocked not in ro_names
        assert is_read_only_tool(blocked) is False

    # propose_plan with recommended_action creates a confirmable pending action
    plan_res = asyncio.run(
        app.state.tools.execute(
            "propose_plan",
            {
                "title": "Add voice tests",
                "goal": "Track voice follow-up task",
                "steps": ["Add TODO", "Review plan"],
                "questions": ["Should we prioritize STT or TTS?"],
                "recommended_action": {
                    "tool": "upsert_todo",
                    "arguments": {"title": "Benchmark distil-whisper-medium", "priority": "high"},
                },
            },
            thread_id=thread["id"],
        )
    )
    assert plan_res["status"] == "plan_proposed"
    assert plan_res["awaiting_confirmation"] is True
    action_id = plan_res["action_id"]

    # Nothing mutated yet before approval
    assert client.get("/api/todos", headers=headers).json() == []
    pending = client.get(
        "/api/actions/pending", headers=headers, params={"thread_id": thread["id"]}
    ).json()
    assert len(pending) == 1
    assert pending[0]["id"] == action_id

    # Approving executes the action and records the TODO + thread message
    approved = client.post(f"/api/actions/{action_id}/approve", headers=headers)
    assert approved.status_code == 200
    assert approved.json()["ok"] is True
    assert approved.json()["action"]["status"] == "executed"
    todos = client.get("/api/todos", headers=headers).json()
    assert len(todos) == 1
    assert todos[0]["title"] == "Benchmark distil-whisper-medium"
    assert client.post(f"/api/actions/{action_id}/approve", headers=headers).status_code == 409

    # Rejecting cancels without executing
    act2 = app.state.db.create_pending_action(
        thread_id=thread["id"],
        tool_name="upsert_todo",
        arguments={"title": "Should not be created"},
        summary="Save TODO: Should not be created",
    )
    rejected = client.post(f"/api/actions/{act2['id']}/reject", headers=headers)
    assert rejected.status_code == 200
    assert rejected.json()["action"]["status"] == "rejected"
    assert len(client.get("/api/todos", headers=headers).json()) == 1


def test_stream_chat_turn_enforces_always_confirm_and_plan_mode(tmp_path: Path, monkeypatch):
    import asyncio
    import json as _json

    httpx = pytest.importorskip("httpx")
    from jarvis.server import chat
    from jarvis.server.opencode import OpenCodeClient
    from jarvis.server.tools import ToolRuntime

    db = JarvisDB(tmp_path / "jarvis.db")
    thread = db.create_thread("Gate Test", mode="act")
    cfg = ServerConfig(
        host="127.0.0.1",
        port=3100,
        db_path=tmp_path / "jarvis.db",
        secret_file=tmp_path / "s",
        opencode_password_file=tmp_path / "p",
        swap_base_url="http://127.0.0.1:9090",
        speaches_url="http://127.0.0.1:8001",
        jarvis_tts_url="http://127.0.0.1:8003",
        chatterbox_url="http://127.0.0.1:8004",
        mcpo_url="http://127.0.0.1:8002",
        searxng_url="http://127.0.0.1:8888",
        opencode_url="http://127.0.0.1:4096",
        ldr_url="http://127.0.0.1:5000",
        webui_url="http://127.0.0.1:3000",
        web_dist_dir=tmp_path / "dist",
    )

    class FakeTelemetry:
        def load_registry_models(self):
            return {"SYCL0": 31.0}, [
                {
                    "id": "qwen4-35b-c0-low",
                    "device": "SYCL0",
                    "vision": False,
                    "tools": True,
                    "slot_context": 65536,
                }
            ]

        def snapshot(self, *, include_services: bool = False):
            return {"loaded_models": ["qwen4-35b-c0-low"]}

    tools_rt = ToolRuntime(cfg, db, OpenCodeClient("http://127.0.0.1:1"), FakeTelemetry())  # type: ignore[arg-type]

    seen_payloads: list[dict] = []
    turn_idx = 0

    class FakeStreamResp:
        status_code = 200

        def __init__(self, lines: list[str]) -> None:
            self._lines = lines

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def aiter_lines(self):
            for ln in self._lines:
                yield ln

    class FakeClient:
        def __init__(self, **_kw) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, *_a, **_kw):
            raise httpx.ConnectError("offline")

        def stream(self, _method: str, _url: str, *, json: dict):
            nonlocal turn_idx
            seen_payloads.append(json)
            turn_idx += 1
            if turn_idx % 2 == 1:
                tc_chunk = {
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": f"call_{turn_idx}",
                                "function": {
                                    "name": "upsert_todo",
                                    "arguments": _json.dumps({"title": "Intercepted task"}),
                                },
                            }]
                        }
                    }]
                }
                return FakeStreamResp([f"data: {_json.dumps(tc_chunk)}", "data: [DONE]"])
            txt_chunk = {"choices": [{"delta": {"content": "Queued for your approval, sir."}}]}
            return FakeStreamResp([f"data: {_json.dumps(txt_chunk)}", "data: [DONE]"])

    monkeypatch.setattr(chat.httpx, "AsyncClient", FakeClient)

    async def _run_turn(mode: str, confirm: bool) -> list[str]:
        events: list[str] = []
        async for ev in chat.stream_chat_turn(
            config=cfg,
            db=db,
            tools_runtime=tools_rt,
            telemetry=FakeTelemetry(),  # type: ignore[arg-type]
            thread_id=thread["id"],
            user_text="Add a todo for later",
            mode=mode,
            confirm_before_action=confirm,
        ):
            events.append(ev)
        return events

    # 1. Act mode + Always Confirm ON -> queues pending_action, does NOT create TODO
    ev_act = asyncio.run(_run_turn("act", True))
    assert any("awaiting_confirmation" in e for e in ev_act)
    assert db.list_todos() == []
    assert len(db.list_pending_actions(thread_id=thread["id"], status="pending")) == 1

    # 2. Plan mode -> upsert_todo is omitted from tool schemas AND blocked if hallucinated
    ev_plan = asyncio.run(_run_turn("plan", True))
    assert any("blocked_by_plan_mode" in e for e in ev_plan)
    plan_tool_names = {t["function"]["name"] for t in seen_payloads[2].get("tools", [])}
    assert "upsert_todo" not in plan_tool_names
    assert "propose_plan" in plan_tool_names
    assert db.list_todos() == []


def test_adaptive_reasoning_effort_resolution():
    pytest.importorskip("httpx")
    from jarvis.server.chat import resolve_reasoning_effort

    # Effort-free qwen4-35b-c0 adapts per turn with zero reload
    assert resolve_reasoning_effort(
        "qwen4-35b-c0", "auto", chat_mode="act", spoken=True, user_text="What time is it?"
    ) == "low"
    assert resolve_reasoning_effort(
        "qwen4-35b-c0", "auto", chat_mode="act", spoken=True, user_text="Help me design a plan for auth"
    ) == "high"
    assert resolve_reasoning_effort(
        "qwen4-35b-c0", "auto", chat_mode="plan", spoken=True, user_text="Hey"
    ) == "high"
    assert resolve_reasoning_effort(
        "qwen4-35b-c0", "auto", chat_mode="act", spoken=False, user_text="Quick question"
    ) == "high"
    assert resolve_reasoning_effort(
        "qwen4-35b-c0", "xhigh", chat_mode="act", spoken=True, user_text="Hi"
    ) == "xhigh"
    assert resolve_reasoning_effort(
        "qwen4-35b-c0", "off", chat_mode="plan", spoken=False, user_text="Plan it"
    ) == "off"

    # Pinned variants and non-Qwen4 models get None so we never clash with setParams/templates
    assert resolve_reasoning_effort(
        "qwen4-35b-c0-low", "high", chat_mode="plan", spoken=False, user_text="Plan it"
    ) is None
    assert resolve_reasoning_effort(
        "nanbeige43-3b-c0", "high", chat_mode="plan", spoken=False, user_text="Plan it"
    ) is None


def test_codebase_list_and_search_tools_with_confinement(tmp_path: Path):
    import asyncio

    pytest.importorskip("httpx")
    from jarvis.server.opencode import OpenCodeClient
    from jarvis.server.tools import ToolRuntime

    proj_root = tmp_path / "projects"
    demo = proj_root / "DemoRepo"
    (demo / "src").mkdir(parents=True)
    (demo / "src" / "alpha.py").write_text("def greet():\n    return 'hello_jarvis'\n")
    (demo / "src" / "beta.ts").write_text("export const MAGIC_TOKEN = 42;\n")
    (demo / "node_modules" / "pkg").mkdir(parents=True)
    (demo / "node_modules" / "pkg" / "ignored.js").write_text("hello_jarvis\n")
    (demo / ".git").mkdir()
    (demo / ".git" / "config").write_text("hello_jarvis\n")

    db = JarvisDB(tmp_path / "jarvis.db")
    db.update_settings({"projects_root": str(proj_root)})
    cfg = ServerConfig(
        host="127.0.0.1", port=3100, db_path=tmp_path / "jarvis.db",
        secret_file=tmp_path / "s", opencode_password_file=tmp_path / "p",
        swap_base_url="http://127.0.0.1:1", speaches_url="http://127.0.0.1:1",
        jarvis_tts_url="http://127.0.0.1:1", chatterbox_url="http://127.0.0.1:1",
        mcpo_url="http://127.0.0.1:1", searxng_url="http://127.0.0.1:1",
        opencode_url="http://127.0.0.1:1", ldr_url="http://127.0.0.1:1",
        webui_url="http://127.0.0.1:1", web_dist_dir=tmp_path / "dist",
    )
    rt = ToolRuntime(cfg, db, OpenCodeClient("http://127.0.0.1:1"), TelemetryCollector("http://127.0.0.1:1"))

    listed = asyncio.run(rt.execute("list_project_files", {"project": "DemoRepo"}))
    assert "src/alpha.py" in listed["entries"]
    assert "src/beta.ts" in listed["entries"]
    assert all("node_modules" not in e and ".git" not in e for e in listed["entries"])

    py_only = asyncio.run(rt.execute("list_project_files", {"project": "DemoRepo", "glob": "*.py"}))
    assert py_only["entries"] == ["src/alpha.py"]

    found = asyncio.run(rt.execute("search_project_code", {"project": "DemoRepo", "query": "hello_jarvis"}))
    assert found["count"] == 1
    assert found["matches"][0]["path"] == "src/alpha.py"
    assert found["matches"][0]["line"] == 2

    # Path traversal is rejected cleanly
    bad_list = asyncio.run(rt.execute("list_project_files", {"project": "DemoRepo", "path": "../.."}))
    assert "outside the project" in bad_list["error"]
    bad_search = asyncio.run(
        rt.execute("search_project_code", {"project": "DemoRepo", "path": "../..", "query": "x"})
    )
    assert "outside the project" in bad_search["error"]


def test_persistent_memories_tools_rest_and_context_injection(tmp_path: Path):
    import asyncio

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from jarvis.server.app import create_app
    from jarvis.server.chat import _build_api_messages

    cfg = ServerConfig(
        host="127.0.0.1", port=3100, db_path=tmp_path / "jarvis.db",
        secret_file=tmp_path / "s", opencode_password_file=tmp_path / "p",
        swap_base_url="http://127.0.0.1:1", speaches_url="http://127.0.0.1:1",
        jarvis_tts_url="http://127.0.0.1:1", chatterbox_url="http://127.0.0.1:1",
        mcpo_url="http://127.0.0.1:1", searxng_url="http://127.0.0.1:1",
        opencode_url="http://127.0.0.1:1", ldr_url="http://127.0.0.1:1",
        webui_url="http://127.0.0.1:1", web_dist_dir=tmp_path / "dist",
    )
    app = create_app(cfg)
    token = cfg.secret_file.read_text().strip()
    headers = {"Authorization": f"Bearer {token}"}
    client = TestClient(app)

    # Save via tool, then update same key in place (no duplicate)
    s1 = asyncio.run(
        app.state.tools.execute(
            "save_memory",
            {
                "category": "preference",
                "key": "tts_backend",
                "project": "LAI",
                "content": "Prefer Chatterbox Turbo q4 on CPU",
            },
        )
    )
    assert s1["ok"] is True
    s2 = asyncio.run(
        app.state.tools.execute(
            "save_memory",
            {
                "category": "preference",
                "key": "tts_backend",
                "project": "LAI",
                "content": "Prefer Chatterbox Turbo q4 with chunking",
            },
        )
    )
    assert s2["memory"]["id"] == s1["memory"]["id"]

    listed = client.get("/api/memories", headers=headers).json()
    assert len(listed) == 1
    assert "chunking" in listed[0]["content"]

    # Memory context is injected on latest user turn (system prompt stays immutable)
    msgs = _build_api_messages(
        "system",
        [{"role": "user", "content": "How is TTS configured?"}],
        model_supports_vision=False,
        memory_summary="- [preference/LAI] tts_backend: Prefer Chatterbox Turbo q4 with chunking",
    )
    assert "tts_backend" not in msgs[0]["content"]
    assert "tts_backend" in msgs[-1]["content"]

    # Delete via REST
    del_resp = client.delete(f"/api/memories/{listed[0]['id']}", headers=headers)
    assert del_resp.status_code == 200
    assert client.get("/api/memories", headers=headers).json() == []


def test_atomic_pending_action_claim_and_error_recovery(tmp_path: Path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from jarvis.server.app import create_app

    cfg = ServerConfig(
        host="127.0.0.1", port=3100, db_path=tmp_path / "jarvis.db",
        secret_file=tmp_path / "s", opencode_password_file=tmp_path / "p",
        swap_base_url="http://127.0.0.1:1", speaches_url="http://127.0.0.1:1",
        jarvis_tts_url="http://127.0.0.1:1", chatterbox_url="http://127.0.0.1:1",
        mcpo_url="http://127.0.0.1:1", searxng_url="http://127.0.0.1:1",
        opencode_url="http://127.0.0.1:1", ldr_url="http://127.0.0.1:1",
        webui_url="http://127.0.0.1:1", web_dist_dir=tmp_path / "dist",
    )
    app = create_app(cfg)
    token = cfg.secret_file.read_text().strip()
    headers = {"Authorization": f"Bearer {token}"}
    client = TestClient(app)

    th = app.state.db.create_thread("Action Race")
    act = app.state.db.create_pending_action(
        thread_id=th["id"],
        tool_name="upsert_todo",
        arguments={"title": "Verify atomic claim"},
        summary="Save TODO: Verify atomic claim",
    )

    # Direct atomic claim succeeds once and rejects subsequent claims
    claimed = app.state.db.claim_pending_action(act["id"], new_status="approved")
    assert claimed is not None and claimed["status"] == "approved"
    assert app.state.db.claim_pending_action(act["id"], new_status="approved") is None
    assert client.post(f"/api/actions/{act['id']}/approve", headers=headers).status_code == 409

    # Unexpected exception during execute transitions action to 'failed' instead of hanging in 'approved'
    act2 = app.state.db.create_pending_action(
        thread_id=th["id"],
        tool_name="upsert_todo",
        arguments={"title": "Boom"},
        summary="Save TODO: Boom",
    )

    async def boom_execute(*args, **kwargs):
        raise RuntimeError("simulated unexpected failure")

    monkeypatch.setattr(app.state.tools, "execute", boom_execute)
    resp = client.post(f"/api/actions/{act2['id']}/approve", headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is False
    assert body["action"]["status"] == "failed"
    assert "simulated unexpected failure" in body["action"]["error"]


def test_watcher_reconciles_completed_and_lost_mission_tasks_after_restart(tmp_path: Path):
    import asyncio

    import httpx

    from jarvis.server.missions import MissionManager
    from jarvis.server.orchestrator import MissionOrchestrator
    from jarvis.server.tools import ToolRuntime
    from jarvis.server.watcher import CodingSessionWatcher

    db = JarvisDB(tmp_path / "jarvis.db")
    thread = db.create_thread("Restart Recovery")
    m = db.create_mission(
        title="Restarted Mission",
        goal="Recover cleanly",
        project="demo",
        repo_dir=str(tmp_path),
        mode="supervised",
        max_turns=0,
        thread_id=thread["id"],
    )
    t_done = db.add_mission_task(
        mission_id=m["id"], role="done_worker", title="Done Worker", prompt="finish", use_worktree=False,
    )
    t_lost = db.add_mission_task(
        mission_id=m["id"], role="lost_worker", title="Lost Worker", prompt="vanish", use_worktree=False,
    )
    db.update_mission_task(t_done["id"], status="running", opencode_session_id="ses_done")
    db.update_mission_task(t_lost["id"], status="running", opencode_session_id="ses_lost")

    class RestartOpenCode:
        async def healthy(self) -> bool:
            return True

        async def get_all_statuses(self, dirs):
            return {}  # Both sessions already idle/gone when JARVIS came back up

        async def list_all_permissions(self, dirs):
            return []

        async def list_all_questions(self, directories: list) -> list:
            return []

        async def get_session_detail(self, sid: str, directory=None):
            if sid == "ses_lost":
                req = httpx.Request("GET", f"http://127.0.0.1:4096/session/{sid}")
                resp = httpx.Response(404, request=req)
                raise httpx.HTTPStatusError("Not Found", request=req, response=resp)
            return {
                "session": {"id": sid},
                "status": {"type": "idle"},
                "messages": [{
                    "info": {"role": "assistant"},
                    "parts": [{"type": "text", "text": "Finished refactoring cleanly."}],
                }],
                "diffs": [{"file": "app.py"}],
                "permissions": [],
            }

    class DummyTelemetry:
        def load_registry_models(self):
            return {}, []

        def snapshot(self, include_services: bool = False):
            return {"swap_up": True, "loaded_models": [], "peers": []}

    cfg = ServerConfig(
        host="127.0.0.1", port=3100, db_path=tmp_path / "jarvis.db",
        secret_file=tmp_path / "s", opencode_password_file=tmp_path / "p",
        swap_base_url="http://127.0.0.1:1", speaches_url="http://127.0.0.1:1",
        jarvis_tts_url="http://127.0.0.1:1", chatterbox_url="http://127.0.0.1:1",
        mcpo_url="http://127.0.0.1:1", searxng_url="http://127.0.0.1:1",
        opencode_url="http://127.0.0.1:1", ldr_url="http://127.0.0.1:1",
        webui_url="http://127.0.0.1:1", web_dist_dir=tmp_path / "dist",
    )
    oc = RestartOpenCode()
    tel = DummyTelemetry()
    mgr = MissionManager(db=db, opencode=oc, telemetry=tel)  # type: ignore[arg-type]
    tools = ToolRuntime(cfg, db, oc, tel, missions=mgr)  # type: ignore[arg-type]
    orch = MissionOrchestrator(config=cfg, db=db, missions=mgr, tools=tools)
    watcher = CodingSessionWatcher(
        config=cfg, db=db, opencode=oc, telemetry=tel, publish=lambda *a: None,  # type: ignore[arg-type]
    )
    watcher.orchestrator = orch

    # Fresh watcher has empty _active; single poll reconciles both running tasks!
    asyncio.run(watcher.poll_once())
    refreshed = db.get_mission(m["id"])
    assert refreshed is not None
    by_role = {t["role"]: t for t in refreshed["tasks"]}
    assert by_role["done_worker"]["status"] == "done"
    assert by_role["done_worker"]["changed_files"] == ["app.py"]
    assert by_role["lost_worker"]["status"] == "failed"
    assert "lost across restart" in by_role["lost_worker"]["error"].lower()


def test_chat_context_trimming_and_older_image_pruning():
    from jarvis.server.chat import _build_api_messages

    history = []
    for i in range(6):
        history.append({
            "role": "user",
            "content": f"Turn {i}: " + ("x" * 2400),
            "images": [f"data:image/png;base64,IMG{i}"],
        })
        history.append({"role": "assistant", "content": f"Reply {i}: " + ("y" * 2400)})
    history.append({"role": "user", "content": "Latest question?"})

    # Tight slot_context forces trimming while keeping system prompt and latest turn
    msgs = _build_api_messages(
        "SYS",
        history,
        model_supports_vision=True,
        slot_context=12000,
        max_image_turns=2,
    )
    assert msgs[0] == {"role": "system", "content": "SYS"}
    assert "Latest question?" in str(msgs[-1]["content"])
    assert any("earlier message(s) in this thread were omitted" in str(m["content"]) for m in msgs)

    # Large context keeps all turns, but prunes base64 payloads from older image turns (keeps latest 2)
    msgs_wide = _build_api_messages(
        "SYS",
        history,
        model_supports_vision=True,
        slot_context=131072,
        max_image_turns=2,
    )
    image_urls = [
        p["image_url"]["url"]
        for m in msgs_wide
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if isinstance(p, dict) and p.get("type") == "image_url"
    ]
    assert image_urls == ["data:image/png;base64,IMG4", "data:image/png;base64,IMG5"]
    assert any("earlier attached image(s) omitted" in str(m["content"]) for m in msgs_wide)


def test_tool_runtime_contains_unexpected_errors_and_worktree_timeout(tmp_path: Path, monkeypatch):
    import asyncio
    import subprocess

    from jarvis.server import worktrees
    from jarvis.server.tools import ToolRuntime

    # Worktree timeout converts to WorktreeError cleanly
    def fake_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=["git", "status"], timeout=20.0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(worktrees.WorktreeError, match="timed out"):
        worktrees._git(tmp_path, "status")

    # ToolRuntime catches unexpected exceptions instead of crashing callers
    db = JarvisDB(tmp_path / "jarvis.db")
    cfg = ServerConfig(
        host="127.0.0.1", port=3100, db_path=tmp_path / "jarvis.db",
        secret_file=tmp_path / "s", opencode_password_file=tmp_path / "p",
        swap_base_url="http://127.0.0.1:1", speaches_url="http://127.0.0.1:1",
        jarvis_tts_url="http://127.0.0.1:1", chatterbox_url="http://127.0.0.1:1",
        mcpo_url="http://127.0.0.1:1", searxng_url="http://127.0.0.1:1",
        opencode_url="http://127.0.0.1:1", ldr_url="http://127.0.0.1:1",
        webui_url="http://127.0.0.1:1", web_dist_dir=tmp_path / "dist",
    )

    class BrokenTelemetry:
        def snapshot(self, include_services: bool = False):
            raise RuntimeError("sysfs exploded")

    rt = ToolRuntime(cfg, db, None, BrokenTelemetry())  # type: ignore[arg-type]
    res = asyncio.run(rt.execute("get_system_status", {}))
    assert "Internal tool error" in res["error"]
    assert "sysfs exploded" in res["error"]


def test_flash_next_zero_reload_reasoning_kwargs_and_dual_card_peer_protection():
    from jarvis.server.chat import resolve_reasoning_kwargs
    from jarvis.server.missions import is_dual_card_loaded, select_target_for_task

    # Flash-Next uses enable_thinking=False for 'off' (never invalid reasoning_effort='off')
    assert resolve_reasoning_kwargs(
        "qwen38-flash-next", "off", chat_mode="act", spoken=True, user_text="hi"
    ) == ({"enable_thinking": False}, "off")
    assert resolve_reasoning_kwargs(
        "qwen38-flash-next", "low", chat_mode="act", spoken=True, user_text="hi"
    ) == ({"enable_thinking": True, "reasoning_effort": "low"}, "low")
    assert resolve_reasoning_kwargs(
        "qwen38-flash-next", "medium", chat_mode="act", spoken=False, user_text="hi"
    ) == ({"enable_thinking": True, "reasoning_effort": "medium"}, "medium")
    assert resolve_reasoning_kwargs(
        "qwen38-flash-next", "high", chat_mode="act", spoken=False, user_text="hi"
    ) == ({"enable_thinking": True, "reasoning_effort": "xhigh"}, "high")
    assert resolve_reasoning_kwargs(
        "qwen38-flash-next", "auto", chat_mode="act", spoken=True, user_text="What time is it?"
    ) == ({"enable_thinking": True, "reasoning_effort": "low"}, "low")
    assert resolve_reasoning_kwargs(
        "qwen38-flash-next", "auto", chat_mode="act", spoken=False, user_text="Explain this"
    ) == ({"enable_thinking": True, "reasoning_effort": "medium"}, "medium")
    assert resolve_reasoning_kwargs(
        "qwen38-flash-next", "auto", chat_mode="plan", spoken=False, user_text="Design it"
    ) == ({"enable_thinking": True, "reasoning_effort": "xhigh"}, "xhigh")

    # Qwen4 maps 'medium' cleanly to 'high'
    assert resolve_reasoning_kwargs(
        "qwen4-35b-c0", "medium", chat_mode="act", spoken=False, user_text="hi"
    ) == ({"reasoning_effort": "high"}, "high")

    # Co-residency protection: when Flash-Next (dual-card) is loaded, auto-scheduling prefers
    # remote peers (VICTUS / HP) over local SYCL1 so coding agents don't evict J.A.R.V.I.S.
    fleet_models = [
        {"id": "qwen38-flash-next", "name": "Flash-Next", "engine": "llama.cpp",
         "modality": "text", "device": None, "vram_gb": 52},
        {"id": "qwen4-35b-c1", "name": "Qwen4-35B · SYCL1", "engine": "llama.cpp",
         "modality": "text", "device": "SYCL1", "vram_gb": 29},
        {"id": "victus/qwen4-35b", "name": "Qwen4-35B · VICTUS", "engine": "llama.cpp",
         "modality": "text", "device": "VICTUS", "peer": "victus", "vram_gb": 5.0},
        {"id": "hp/qwen4-35b", "name": "Qwen4-35B IQ2 · HP", "engine": "llama.cpp",
         "modality": "text", "device": "HP", "peer": "hp", "vram_gb": 7.0},
    ]
    assert is_dual_card_loaded(["qwen38-flash-next"], fleet_models) is True
    assert is_dual_card_loaded(["qwen4-35b-c1"], fleet_models) is False

    eff = {
        "ALL": "qwen38-flash-next",
        "SYCL1": "qwen4-35b-c1",
        "VICTUS": "victus/qwen4-35b",
        "HP": "hp/qwen4-35b",
    }
    chosen_auto = select_target_for_task(
        "high", "auto",
        effective_targets=eff, models=fleet_models,
        online_peers={"VICTUS": True, "HP": True}, busy_targets=set(),
        avoid_local_gpu=True,
    )
    assert chosen_auto == "VICTUS"

    # Explicit target="SYCL1" still overrides co-residency protection when the user asks for it
    chosen_explicit = select_target_for_task(
        "high", "SYCL1",
        effective_targets=eff, models=fleet_models,
        online_peers={"VICTUS": True, "HP": True}, busy_targets=set(),
        avoid_local_gpu=True,
    )
    assert chosen_explicit == "SYCL1"


def test_delete_coding_session_and_mission_endpoints(tmp_path: Path, monkeypatch):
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
        searxng_url="http://127.0.0.1:1",
        opencode_url="http://127.0.0.1:1",
        ldr_url="http://127.0.0.1:1",
        webui_url="http://127.0.0.1:1",
        web_dist_dir=tmp_path / "dist",
    )
    app = create_app(cfg)
    token = cfg.secret_file.read_text().strip()
    headers = {"Authorization": f"Bearer {token}"}
    client = TestClient(app)

    db = app.state.db
    oc = app.state.opencode

    oc_calls: list[tuple[str, str, str | None]] = []

    async def fake_healthy() -> bool:
        return True

    async def fake_abort(sid: str, directory: str | None = None):
        oc_calls.append(("abort", sid, directory))
        return {"aborted": True, "session_id": sid}

    async def fake_delete(sid: str, directory: str | None = None, **_kw):
        oc_calls.append(("delete", sid, directory))
        return {"deleted": True, "session_id": sid}

    monkeypatch.setattr(oc, "healthy", fake_healthy)
    monkeypatch.setattr(oc, "abort_session", fake_abort)
    monkeypatch.setattr(oc, "delete_session", fake_delete)

    # 1. Seed a mission with a running worker session + note, and a solo coding session
    mission = db.create_mission(
        title="Cleanup Test Swarm",
        goal="Test removal",
        project="LAI",
        repo_dir=str(tmp_path),
    )
    task = db.add_mission_task(
        mission_id=mission["id"],
        role="worker-a",
        title="Worker A",
        prompt="Do A",
    )
    db.update_mission_task(task["id"], status="running", opencode_session_id="ses_worker_a")
    db.add_mission_note(mission["id"], "user", "Check cleanup")
    db.upsert_coding_session(
        opencode_session_id="ses_worker_a",
        title="Worker A",
        project_dir=str(tmp_path),
        model_id="qwen4-35b-c1",
        mission_id=mission["id"],
        role="worker-a",
    )
    db.upsert_coding_session(
        opencode_session_id="ses_solo",
        title="Solo Session",
        project_dir=str(tmp_path),
        model_id="qwen4-35b-c1",
    )

    # 2. Delete the swarm: aborts running worker, removes mission, unlinks coding_session
    del_m = client.delete(f"/api/missions/{mission['id']}", headers=headers)
    assert del_m.status_code == 200
    assert del_m.json()["ok"] is True
    assert "ses_worker_a" in del_m.json()["aborted_sessions"]
    assert db.get_mission(mission["id"]) is None
    # Worker coding session still exists cleanly without dangling mission_id
    worker_cs = db.get_coding_session("ses_worker_a")
    assert worker_cs is not None
    assert worker_cs["mission_id"] == ""
    assert worker_cs["role"] == ""
    # Second delete returns 404
    assert client.delete(f"/api/missions/{mission['id']}", headers=headers).status_code == 404

    # 3. Delete a coding session: aborts & deletes on OpenCode + removes DB row
    del_s = client.delete("/api/coding/sessions/ses_solo", headers=headers)
    assert del_s.status_code == 200
    body = del_s.json()
    assert body["ok"] is True
    assert body["deleted_opencode"] is True
    assert body["deleted_db"] is True
    assert db.get_coding_session("ses_solo") is None
    assert ("delete", "ses_solo", str(tmp_path)) in oc_calls

    # 3b. If OpenCode refuses the delete, keep the tracking row and surface the error
    from jarvis.server.opencode import OpenCodeError

    async def failing_delete(sid: str, directory: str | None = None, **_kw):
        raise OpenCodeError("nope")

    monkeypatch.setattr(oc, "delete_session", failing_delete)
    db.upsert_coding_session(
        opencode_session_id="ses_stuck",
        title="Stuck",
        project_dir=str(tmp_path),
        model_id="qwen4-35b-c1",
    )
    assert client.delete("/api/coding/sessions/ses_stuck", headers=headers).status_code == 502
    assert db.get_coding_session("ses_stuck") is not None
    monkeypatch.setattr(oc, "delete_session", fake_delete)

    # 4. Deleting a tracked session still succeeds when OpenCode is offline
    async def fake_unhealthy() -> bool:
        return False

    monkeypatch.setattr(oc, "healthy", fake_unhealthy)
    del_w = client.delete("/api/coding/sessions/ses_worker_a", headers=headers)
    assert del_w.status_code == 200
    assert del_w.json()["deleted_db"] is True
    assert del_w.json()["deleted_opencode"] is False
    assert db.get_coding_session("ses_worker_a") is None
    # Unknown session when OpenCode is offline -> idempotent success, nothing deleted
    gone = client.delete("/api/coding/sessions/ses_nonexistent", headers=headers)
    assert gone.status_code == 200
    assert gone.json()["deleted_db"] is False
    assert gone.json()["deleted_opencode"] is False


def test_opencode_delete_session_resolves_owning_directory():
    import asyncio

    httpx = pytest.importorskip("httpx")
    from jarvis.server.opencode import OpenCodeClient

    calls: list[tuple[str, str, str | None]] = []
    owning = "/home/mark/projects/LAI-wt/agent-a"

    def handler(request: httpx.Request) -> httpx.Response:
        d = request.url.params.get("directory")
        calls.append((request.method, request.url.path, d))
        if request.url.path != "/session/ses_x":
            return httpx.Response(404)
        if request.method == "GET":
            # Only visible from the default listing, reporting its own worktree directory
            if d is None:
                return httpx.Response(200, json={"id": "ses_x", "directory": owning})
            return httpx.Response(404, json={"name": "NotFoundError"})
        if request.method == "DELETE":
            if d == owning and request.headers.get("x-opencode-directory") == owning:
                return httpx.Response(200, json=True)
            return httpx.Response(404, json={"name": "NotFoundError"})
        return httpx.Response(405)

    oc = OpenCodeClient("http://oc.test", password_file=Path("/nonexistent"))
    oc._shared_client = httpx.AsyncClient(
        base_url="http://oc.test", transport=httpx.MockTransport(handler),
    )
    oc._shared_auth = None

    res = asyncio.run(oc.delete_session("ses_x", directory="/home/mark/projects/LAI"))
    assert res["deleted"] is True
    assert res["directory"] == owning
    assert ("DELETE", "/session/ses_x", owning) in calls

    # Session not visible anywhere -> not_found, no DELETE attempted
    calls.clear()
    res2 = asyncio.run(oc.delete_session("ses_missing", directory="/tmp"))
    assert res2["not_found"] is True
    assert not any(m == "DELETE" for m, _, _ in calls)















def _status_runtime(tmp_path: Path, snapshot: dict, models: list[dict]):
    from jarvis.server.tools import ToolRuntime

    cfg = ServerConfig(
        host="127.0.0.1", port=3100, db_path=tmp_path / "jarvis.db",
        secret_file=tmp_path / "s", opencode_password_file=tmp_path / "p",
        swap_base_url="http://127.0.0.1:1", speaches_url="http://127.0.0.1:1",
        jarvis_tts_url="http://127.0.0.1:1", chatterbox_url="http://127.0.0.1:1",
        mcpo_url="http://127.0.0.1:1", searxng_url="http://127.0.0.1:1",
        opencode_url="http://127.0.0.1:1", ldr_url="http://127.0.0.1:1",
        webui_url="http://127.0.0.1:1", web_dist_dir=tmp_path / "dist",
    )

    class FakeTelemetry:
        def snapshot(self, include_services: bool = False):
            return dict(snapshot)

        def load_registry_models(self):
            return {"SYCL0": 32.0, "SYCL1": 32.0}, models

    db = JarvisDB(tmp_path / "jarvis.db")
    return db, ToolRuntime(cfg, db, None, FakeTelemetry())  # type: ignore[arg-type]


def test_system_status_reports_own_model_and_live_coding_targets(tmp_path: Path):
    import asyncio

    models = [
        {"id": "qwen38-flash-next", "engine": "llama.cpp", "modality": "text", "device": "ALL"},
        {"id": "qwen4-35b-c1", "engine": "llama.cpp", "modality": "text", "device": "SYCL1"},
        {"id": "hp/qwen35-9b", "engine": "llama.cpp", "modality": "text", "device": "HP",
         "peer": "hp", "peer_label": "mark-HP"},
        {"id": "victus/qwen35-9b", "engine": "llama.cpp", "modality": "text", "device": "VICTUS",
         "peer": "victus", "peer_label": "mark-Victus"},
    ]
    snapshot = {
        "swap_up": True,
        "loaded_models": ["qwen38-flash-next"],
        "gpus": [
            {"id": "SYCL0", "model_id": "qwen38-flash-next"},
            {"id": "SYCL1", "model_id": "qwen38-flash-next"},
        ],
        "peers": [
            {"id": "HP", "up": True, "loaded_models": []},
            {"id": "VICTUS", "up": False, "loaded_models": []},
        ],
    }
    db, rt = _status_runtime(tmp_path, snapshot, models)
    db.update_settings({"default_model": "qwen38-flash-next", "default_coding_model": "qwen4-35b-c1"})

    res = asyncio.run(rt.execute("get_system_status", {}))
    assert res["jarvis"] == {
        "model_id": "qwen38-flash-next",
        "device": "ALL",
        "uses": "both local GPUs",
        "loaded": True,
    }
    targets = {t["target"]: t for t in res["coding_targets"]}
    # SYCL1 is reachable, but the dual-card J.A.R.V.I.S. model is resident on it
    assert targets["SYCL1"]["coding_model"] == "qwen4-35b-c1"
    assert targets["SYCL1"]["loaded_models"] == ["qwen38-flash-next"]
    assert targets["HP"]["reachable"] is True
    assert targets["VICTUS"]["reachable"] is False

    # A thread pinned to another model reports that model, not the default
    thread = db.create_thread("Pinned")
    db.update_thread(thread["id"], model_id="qwen4-35b-c1")
    res = asyncio.run(rt.execute("get_system_status", {}, thread_id=thread["id"]))
    assert res["jarvis"]["model_id"] == "qwen4-35b-c1"
    assert res["jarvis"]["loaded"] is False


def test_list_missions_tool_is_read_only_and_summarises(tmp_path: Path):
    import asyncio

    from jarvis.server.tools import is_read_only_tool

    assert is_read_only_tool("list_missions")
    _, rt = _status_runtime(tmp_path, {}, [])
    res = asyncio.run(rt.execute("list_missions", {"limit": "nonsense"}))
    assert res == {"ok": True, "count": 0, "missions": []}


def test_default_system_prompt_is_never_frozen_into_settings(tmp_path: Path):
    from jarvis.server.config import DEFAULT_SYSTEM_PROMPT

    db = JarvisDB(tmp_path / "jarvis.db")
    assert db.get_settings()["system_prompt_customized"] is False

    # The HUD saves the whole form; an unchanged default must not become an override
    db.update_settings({"system_prompt": DEFAULT_SYSTEM_PROMPT, "tts_enabled": False})
    with db._connect() as conn:
        keys = {r["key"] for r in conn.execute("SELECT key FROM settings")}
    assert "system_prompt" not in keys
    assert "tts_enabled" in keys

    db.update_settings({"system_prompt": "Be brief."})
    assert db.get_settings()["system_prompt"] == "Be brief."
    assert db.get_settings()["system_prompt_customized"] is True

    db.update_settings({"system_prompt": "   "})
    assert db.get_settings()["system_prompt"] == DEFAULT_SYSTEM_PROMPT
    assert db.get_settings()["system_prompt_customized"] is False


def test_default_system_prompt_states_no_live_machine_facts():
    from jarvis.server.config import DEFAULT_SYSTEM_PROMPT

    # Hardware layout changes with models.py; the prompt must defer to tools instead
    for stale in ("SYCL0 hosts you", "resident on SYCL0", "dual Intel Arc Pro B70"):
        assert stale not in DEFAULT_SYSTEM_PROMPT
    assert "get_system_status" in DEFAULT_SYSTEM_PROMPT


def test_stream_chat_turn_reports_silent_generation_without_capping_output(tmp_path: Path, monkeypatch):
    import asyncio
    import json as _json

    pytest.importorskip("httpx")
    from jarvis.server import chat
    from jarvis.server.tools import ToolRuntime

    db = JarvisDB(tmp_path / "jarvis.db")
    thread = db.create_thread("Cap Test", mode="act")
    cfg = ServerConfig(
        host="127.0.0.1", port=3100, db_path=tmp_path / "jarvis.db",
        secret_file=tmp_path / "s", opencode_password_file=tmp_path / "p",
        swap_base_url="http://127.0.0.1:1", speaches_url="http://127.0.0.1:1",
        jarvis_tts_url="http://127.0.0.1:1", chatterbox_url="http://127.0.0.1:1",
        mcpo_url="http://127.0.0.1:1", searxng_url="http://127.0.0.1:1",
        opencode_url="http://127.0.0.1:1", ldr_url="http://127.0.0.1:1",
        webui_url="http://127.0.0.1:1", web_dist_dir=tmp_path / "dist",
    )

    class FakeTelemetry:
        def load_registry_models(self):
            return {}, [{
                "id": "qwen38-flash-next", "device": "ALL", "vision": False, "tools": True,
                "slot_context": 131072, "max_output": 32768,
            }]

        def snapshot(self, *, include_services: bool = False):
            return {"loaded_models": ["qwen38-flash-next"]}

    executed: list[str] = []

    class SpyRuntime(ToolRuntime):
        async def execute(self, name, arguments, *, thread_id=None):
            executed.append(name)
            return {"ok": True}

    rt = SpyRuntime(cfg, db, None, FakeTelemetry())  # type: ignore[arg-type]
    payloads: list[dict] = []

    class FakeStreamResp:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def aiter_lines(self):
            # A long silent stretch after the stream started, then a tool call
            await asyncio.sleep(0.2)
            chunk = {"choices": [{
                "delta": {"tool_calls": [{
                    "index": 0, "id": "c1",
                    "function": {"name": "list_missions", "arguments": "{}"},
                }]},
            }]}
            yield f"data: {_json.dumps(chunk)}"
            yield "data: [DONE]"

    class FakeClient:
        def __init__(self, **_kw) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, *_a, **_kw):
            import httpx as _httpx

            raise _httpx.ConnectError("offline")

        def stream(self, _method: str, _url: str, *, json: dict):
            payloads.append(json)
            return FakeStreamResp()

    monkeypatch.setattr(chat.httpx, "AsyncClient", FakeClient)
    monkeypatch.setattr(chat, "_SILENT_POLL_S", 0.05)
    monkeypatch.setattr(chat, "_SILENT_NOTICE_AFTER_S", 0.05)

    async def _run() -> list[str]:
        return [
            ev async for ev in chat.stream_chat_turn(
                config=cfg, db=db, tools_runtime=rt, telemetry=FakeTelemetry(),  # type: ignore[arg-type]
                thread_id=thread["id"], user_text="Start a swarm", confirm_before_action=False,
            )
        ]

    events = asyncio.run(_run())
    assert "max_tokens" not in payloads[0]  # output is never capped
    assert any("No output for" in e and "after the model started" in e for e in events)
    assert executed and executed[0] == "list_missions"


def test_glm53_effort_maps_onto_its_low_high_template() -> None:
    from jarvis.server.chat import resolve_reasoning_kwargs

    def resolve(setting: str, *, mode: str = "chat", spoken: bool = True, text: str = "hi") -> tuple:
        return resolve_reasoning_kwargs(
            "glm53-flash", setting, chat_mode=mode, spoken=spoken, user_text=text,
        )

    # The template turns any other value into Max, so only low | high go on the wire.
    assert resolve("off") == ({"reasoning_effort": "low"}, "low")
    assert resolve("medium") == ({"reasoning_effort": "high"}, "high")
    assert resolve("xhigh") == ({"reasoning_effort": "high"}, "high")
    # Auto: quick voice turns stay low; typed, plan and complex voice turns go high.
    assert resolve("auto") == ({"reasoning_effort": "low"}, "low")
    assert resolve("auto", spoken=False) == ({"reasoning_effort": "high"}, "high")
    assert resolve("auto", mode="plan") == ({"reasoning_effort": "high"}, "high")
    assert resolve("auto", text="debug the watcher") == ({"reasoning_effort": "high"}, "high")


def test_coordinator_request_options_budget_and_effort_per_trigger() -> None:
    from jarvis.server.orchestrator import (
        COORDINATOR_MAX_TOKENS,
        COORDINATOR_TIMEOUT,
        coordinator_request_options,
    )

    # Judgement calls get high effort, in each template's own vocabulary.
    assert coordinator_request_options("glm53-flash", "task_failed") == {
        "max_tokens": COORDINATOR_MAX_TOKENS,
        "chat_template_kwargs": {"reasoning_effort": "high"},
    }
    assert coordinator_request_options("qwen38-flash-next", "all_tasks_finished")[
        "chat_template_kwargs"
    ] == {"enable_thinking": True, "reasoning_effort": "xhigh"}
    # Anything else is routine and stays low.
    assert coordinator_request_options("glm53-flash", "progress_check")[
        "chat_template_kwargs"
    ] == {"reasoning_effort": "low"}
    assert coordinator_request_options("qwen4-35b-c1", "progress_check")[
        "chat_template_kwargs"
    ] == {"reasoning_effort": "low"}
    # A pinned-effort entry gets no kwargs, but still the full budget.
    assert coordinator_request_options("qwen4-35b-c0-low", "task_failed") == {
        "max_tokens": COORDINATOR_MAX_TOKENS,
    }
    # Enough to reason before replying, and time for a cold prefill on a slow model.
    assert COORDINATOR_MAX_TOKENS >= 2048
    assert COORDINATOR_TIMEOUT.read is not None and COORDINATOR_TIMEOUT.read >= 300


def test_coordinator_wakeup_does_not_block_the_caller(monkeypatch) -> None:
    import asyncio

    from jarvis.server.orchestrator import MissionOrchestrator

    class FakeDB:
        def get_mission_task_by_session(self, sid: str) -> dict:
            return {"id": "t1", "mission_id": "m1", "role": "solo", "status": "running"}

        def get_mission(self, mid: str) -> dict:
            return {"id": mid, "status": "running", "tasks": [{"role": "solo", "status": "failed"}]}

        def update_mission_task(self, *a, **kw) -> None:
            pass

    class FakeMissions:
        async def dispatch_ready(self, mid: str) -> list:
            return []

    orch = MissionOrchestrator(
        config=None, db=FakeDB(), missions=FakeMissions(), tools=None,  # type: ignore[arg-type]
    )
    release = asyncio.Event()
    woke: list[str] = []

    async def slow_wake(mission_id: str, *, trigger: str, trigger_role: str, detail: str = "") -> None:
        await release.wait()  # stands in for minutes of a slow coordinator model
        woke.append(trigger)

    monkeypatch.setattr(orch, "_wake_coordinator", slow_wake)

    async def run() -> None:
        handled = await asyncio.wait_for(
            orch.on_session_completed("ses_x", last_text="", changed_files=[], tool_errors=["boom"]),
            timeout=1.0,
        )
        assert handled is True
        assert woke == []  # returned while the wakeup is still running
        release.set()
        await orch.drain()
        assert woke == ["task_failed"]

    asyncio.run(run())


_BALANCE_SID = "ses_d82c26094ffeHPn7c793EaJefE"
_BALANCE_QUESTION = {
    "id": "que_27d4f3730001GirCcAaSOSAFGV",
    "sessionID": _BALANCE_SID,
    "questions": [{
        "question": "test.sh is green (7/7) with two bug fixes uncommitted. How should I proceed?",
        "header": "Next step",
        "options": [
            {"label": "Commit bug fixes, done (Recommended)", "description": "Commit and finish."},
            {"label": "Tune surges first, then commit", "description": "Edit ELITES first."},
            {"label": "More balance tuning", "description": "Give targets."},
        ],
    }],
    "tool": {"messageID": "msg_1", "callID": "call_1"},
}


class _QuestionOpenCode:
    """OpenCode stand-in with one session blocked on its question tool."""

    def __init__(self) -> None:
        self.questions: list[dict] = [dict(_BALANCE_QUESTION)]
        self.replies: list[tuple[str, list]] = []
        self.rejected: list[str] = []
        self.prompts: list[str] = []

    async def ensure_running(self) -> bool:
        return True

    async def list_all_questions(self, directories: list) -> list:
        return list(self.questions)

    async def reply_question(self, qid: str, answers: list, *, directory=None) -> dict:
        self.replies.append((qid, answers))
        return {"ok": True, "question_id": qid, "answers": answers}

    async def reject_question(self, qid: str, *, directory=None) -> dict:
        self.rejected.append(qid)
        return {"ok": True, "question_id": qid, "rejected": True}

    async def get_session_detail(self, sid: str, directory=None) -> dict:
        return {"messages": []}

    async def send_prompt(self, sid: str, prompt: str, *, directory=None, model_id=None, async_mode=True):
        self.prompts.append(prompt)
        return {"accepted": True}


def test_send_to_a_session_blocked_on_a_question_is_refused(tmp_path: Path) -> None:
    import asyncio

    from jarvis.server.tools import coding

    db = JarvisDB(tmp_path / "jarvis.db")
    db.upsert_coding_session(
        opencode_session_id=_BALANCE_SID, title="[balance] Tuning pass",
        project_dir=str(tmp_path / "balance-ad7271"), model_id="hp/qwen4-35b",
    )
    oc = _QuestionOpenCode()

    # The shortened id JARVIS used resolves, and the send is refused instead of queued.
    res = asyncio.run(coding.send_to_coding_session(
        db, oc, {"session_id": "ses_d82c26", "prompt": "Commit and finish."},  # type: ignore[arg-type]
    ))
    assert res["ok"] is False and res["session_id"] == _BALANCE_SID
    assert "answer_coding_question" in res["error"]
    assert res["pending_questions"][0]["question_id"] == _BALANCE_QUESTION["id"]
    assert oc.prompts == []

    # Once the question is gone, the same send goes through.
    oc.questions = []
    res = asyncio.run(coding.send_to_coding_session(
        db, oc, {"session_id": _BALANCE_SID, "prompt": "Commit and finish."},  # type: ignore[arg-type]
    ))
    assert res["ok"] is True and oc.prompts == ["Commit and finish."]


def test_answer_coding_question_matches_labels_and_validates(tmp_path: Path) -> None:
    import asyncio

    from jarvis.server.tools import coding

    db = JarvisDB(tmp_path / "jarvis.db")
    db.upsert_coding_session(
        opencode_session_id=_BALANCE_SID, title="[balance] Tuning pass",
        project_dir=str(tmp_path / "balance-ad7271"), model_id="hp/qwen4-35b",
    )
    oc = _QuestionOpenCode()

    def answer(**args):
        return asyncio.run(coding.answer_coding_question(
            db, oc, {"session_id": _BALANCE_SID, **args},  # type: ignore[arg-type]
        ))

    # A label without its '(Recommended)' suffix still selects the option.
    res = answer(answers=["Commit bug fixes, done"])
    assert res["ok"] is True
    assert oc.replies[-1] == (_BALANCE_QUESTION["id"], [["Commit bug fixes, done (Recommended)"]])
    # Free text goes through as the answer.
    answer(answers=["Commit, and list the surge dips as a follow-up"])
    assert oc.replies[-1][1] == [["Commit, and list the surge dips as a follow-up"]]
    # One answer per question.
    res = answer(answers=["a", "b"])
    assert res["ok"] is False and "1 question" in res["error"]
    res = answer()
    assert res["ok"] is False and res["pending_question"]["questions"][0]["header"] == "Next step"
    # Dismissing.
    answer(reject=True)
    assert oc.rejected == [_BALANCE_QUESTION["id"]]
    # Nothing pending.
    oc.questions = []
    res = answer(answers=["x"])
    assert res["ok"] is False and "No pending question" in res["error"]


def test_watcher_holds_a_mission_task_while_its_worker_asks(tmp_path: Path, monkeypatch) -> None:
    import asyncio

    from jarvis.server.orchestrator import MissionOrchestrator
    from jarvis.server.watcher import CodingSessionWatcher

    db = JarvisDB(tmp_path / "jarvis.db")
    thread = db.create_thread("Swarm")
    mission = db.create_mission(
        title="Night Shift", goal="Balance pass", project="Monster Survival",
        repo_dir=str(tmp_path), mode="autonomous", thread_id=thread["id"],
    )
    task = db.add_mission_task(
        mission_id=mission["id"], role="balance", title="Balance", prompt="Tune", use_worktree=False,
    )
    db.update_mission_task(
        task["id"], status="running", opencode_session_id=_BALANCE_SID, resolved_target="HP",
    )

    class WatchOpenCode(_QuestionOpenCode):
        def __init__(self) -> None:
            super().__init__()
            self.statuses: dict = {_BALANCE_SID: {"type": "busy"}}

        async def healthy(self) -> bool:
            return True

        async def get_all_statuses(self, _dirs) -> dict:
            return dict(self.statuses)

        async def list_all_permissions(self, _dirs) -> list:
            return []

    class FakeTelemetry:
        def snapshot(self, *, include_services: bool = False) -> dict:
            return {"loaded_models": []}

    oc = WatchOpenCode()
    events: list[tuple[str, dict]] = []
    orch = MissionOrchestrator(config=None, db=db, missions=None, tools=None)  # type: ignore[arg-type]
    wakes: list[tuple[str, str]] = []

    async def record_wake(mission_id: str, *, trigger: str, trigger_role: str, detail: str = "") -> None:
        wakes.append((trigger, detail))

    monkeypatch.setattr(orch, "_wake_coordinator", record_wake)

    async def no_dispatch(*_a, **_kw) -> list:
        return []

    watcher = CodingSessionWatcher(
        config=None, db=db, opencode=oc, telemetry=FakeTelemetry(),  # type: ignore[arg-type]
        publish=lambda ev, data: events.append((ev, data)),
    )
    watcher.orchestrator = orch
    monkeypatch.setattr(orch, "missions", type("M", (), {"dispatch_ready": staticmethod(no_dispatch)})())

    def status() -> str:
        return next(t["status"] for t in (db.get_mission(mission["id"]) or {})["tasks"])

    async def scenario() -> None:
        # The worker asks: one alert, the task is held, the coordinator is woken with the question.
        await watcher.poll_once()
        await orch.drain()
        alerts = [d for ev, d in events if ev == "coding_question"]
        assert len(alerts) == 1 and "worker 'balance' on HP asks" in alerts[0]["summary"]
        assert "Commit bug fixes, done (Recommended)" in alerts[0]["summary"]
        assert status() == "waiting_input"
        assert wakes and wakes[0][0] == "worker_question"
        assert _BALANCE_QUESTION["id"] in wakes[0][1] and "answer_coding_question" in wakes[0][1]

        # Still busy and still asking: no second alert, and busy doesn't flip it back to running.
        await watcher.poll_once()
        assert len([1 for ev, _ in events if ev == "coding_question"]) == 1
        assert status() == "waiting_input"

        # Answered: the session keeps working, so the task is running again.
        oc.questions = []
        await watcher.poll_once()
        assert status() == "running"

    asyncio.run(scenario())
    assert any(m["meta"].get("kind") == "coding_question" for m in db.list_messages(thread["id"]))


def test_worktree_checks_detect_run_and_bound(tmp_path: Path) -> None:
    from jarvis.server import checks

    wt = tmp_path / "wt"
    wt.mkdir()
    # npm's placeholder test script is not a check
    (wt / "package.json").write_text('{"scripts": {"test": "echo \\"Error: no test specified\\" && exit 1"}}')
    assert checks.detect_check_commands(wt) == []
    res = checks.run_worktree_checks(wt, project="demo")
    assert res["ok"] and res["all_passed"] is None and "No checks found" in res["note"]

    (wt / "test.sh").write_text("echo 7/7 passed\n")
    res = checks.run_worktree_checks(wt, project="demo")
    assert res["commands"] == ["bash test.sh"] and res["source"] == "detected"
    assert res["all_passed"] is True and "7/7 passed" in res["results"][0]["output_tail"]

    (wt / "test.sh").write_text("echo 1 failed; exit 1\n")
    assert checks.run_worktree_checks(wt, project="demo")["all_passed"] is False

    # Settings override detection; a missing tool is reported, not counted as a failure.
    res = checks.run_worktree_checks(
        wt, project="demo", overrides={"demo": ["definitely-not-a-command-xyz", "true"]},
    )
    assert res["source"] == "settings"
    assert res["results"][0]["unavailable"] is True and res["all_passed"] is True

    # A hung check is killed at the timeout, child processes included.
    slow = checks.run_command(wt, "sleep 30 & sleep 30", timeout=1)
    assert slow["timed_out"] is True and slow["passed"] is False and slow["duration_s"] < 10


class _ReviewOpenCode:
    def __init__(self) -> None:
        self.prompts: list[tuple[str, str]] = []

    async def ensure_running(self) -> bool:
        return True

    async def list_all_questions(self, directories: list) -> list:
        return []

    async def get_session_detail(self, sid: str, directory=None) -> dict:
        return {"messages": []}

    async def send_prompt(self, sid: str, prompt: str, *, directory=None, model_id=None, async_mode=True):
        self.prompts.append((sid, prompt))
        return {"accepted": True}


class _ReviewTelemetry:
    def load_registry_models(self) -> tuple:
        return None, []


def _review_mission(tmp_path: Path) -> tuple:
    db = JarvisDB(tmp_path / "jarvis.db")
    thread = db.create_thread("Swarm")
    mission = db.create_mission(
        title="Night Shift", goal="Monsters then balance", project="Monster Survival",
        repo_dir=str(tmp_path), mode="autonomous", thread_id=thread["id"],
    )
    for role, deps in (("monsters", []), ("balance", ["monsters"])):
        db.add_mission_task(
            mission_id=mission["id"], role=role, title=role.capitalize(), prompt=f"Do {role}",
            depends_on=deps,
        )
    tasks = {t["role"]: t for t in (db.get_mission(mission["id"]) or {})["tasks"]}
    db.update_mission_task(
        tasks["monsters"]["id"], status="running", opencode_session_id="ses_monsters",
        worktree_dir=str(tmp_path / "wt-monsters"), branch_name="jarvis/monsters",
    )
    return db, mission["id"], thread["id"]


def _task(db, mission_id: str, role: str) -> dict:
    return next(t for t in (db.get_mission(mission_id) or {})["tasks"] if t["role"] == role)


def test_review_task_verdicts_and_revision_limit(tmp_path: Path, monkeypatch) -> None:
    import asyncio

    from jarvis.server.missions import MAX_REVIEW_ROUNDS, MissionManager

    db, mid, _ = _review_mission(tmp_path)
    oc = _ReviewOpenCode()
    mgr = MissionManager(db=db, opencode=oc, telemetry=_ReviewTelemetry())  # type: ignore[arg-type]
    dispatches: list[str] = []

    async def fake_dispatch(mission_id=None) -> list:
        dispatches.append(str(mission_id))
        return []

    monkeypatch.setattr(mgr, "dispatch_ready", fake_dispatch)
    monsters = _task(db, mid, "monsters")

    # Only a task in review can be settled.
    res = asyncio.run(mgr.review_task(mid, "monsters", "approve"))
    assert res["ok"] is False and "not in review" in res["error"]

    # Revise: the feedback goes to the same session, and the task runs again.
    db.update_mission_task(monsters["id"], status="in_review")
    res = asyncio.run(mgr.review_task(mid, "monsters", "revise", "Commit game.js; it is uncommitted."))
    assert res["ok"] is True
    assert oc.prompts[-1][0] == "ses_monsters" and "Commit game.js" in oc.prompts[-1][1]
    assert _task(db, mid, "monsters")["status"] == "running"
    assert _task(db, mid, "monsters")["review_rounds"] == 1
    # Revise needs feedback, and stops at the limit.
    db.update_mission_task(monsters["id"], status="in_review")
    assert "feedback is required" in asyncio.run(mgr.review_task(mid, "monsters", "revise"))["error"]
    db.update_mission_task(monsters["id"], review_rounds=MAX_REVIEW_ROUNDS)
    res = asyncio.run(mgr.review_task(mid, "monsters", "revise", "again"))
    assert res["ok"] is False and "the limit" in res["error"]

    # Approve: done, and dependents may start.
    res = asyncio.run(mgr.review_task(mid, "monsters", "approve", "Clean."))
    assert res["ok"] and _task(db, mid, "monsters")["status"] == "done"
    assert dispatches == [mid]
    assert any("Review of monsters: Clean." in n["content"] for n in (db.get_mission(mid) or {})["notes"])

    # Reject: the task fails with the reason.
    balance = _task(db, mid, "balance")
    db.update_mission_task(balance["id"], status="in_review")
    res = asyncio.run(mgr.review_task(mid, "balance", "reject", "Edited files outside its scope."))
    assert res["ok"] and _task(db, mid, "balance")["status"] == "failed"
    assert "outside its scope" in _task(db, mid, "balance")["error"]


def test_review_flow_holds_dependents_and_never_stalls(tmp_path: Path, monkeypatch) -> None:
    import asyncio

    from jarvis.server.missions import MissionManager
    from jarvis.server.orchestrator import MissionOrchestrator

    db, mid, _ = _review_mission(tmp_path)
    mgr = MissionManager(db=db, opencode=_ReviewOpenCode(), telemetry=_ReviewTelemetry())  # type: ignore[arg-type]

    async def no_dispatch(mission_id=None) -> list:
        return []

    monkeypatch.setattr(mgr, "dispatch_ready", no_dispatch)
    def status_bundle(mission_id: str) -> dict:
        return {"mission": db.get_mission(mission_id), "worktrees": {}}

    monkeypatch.setattr(mgr, "get_mission_status", status_bundle)
    orch = MissionOrchestrator(config=None, db=db, missions=mgr, tools=None)  # type: ignore[arg-type]
    calls: list[tuple[str, str]] = []

    async def silent_coordinator(**kw) -> None:
        # A coordinator that answers without calling review_mission_task.
        calls.append((kw["trigger"], kw["detail"]))
        return None

    monkeypatch.setattr(orch, "_run_coordinator_llm", silent_coordinator)

    async def scenario() -> None:
        handled = await orch.on_session_completed(
            "ses_monsters", last_text="Added 3 monsters", changed_files=["game.js"], tool_errors=[],
        )
        assert handled is True
        # Held in review until the coordinator has run: its dependent can't start yet.
        assert _task(db, mid, "monsters")["status"] == "in_review"
        await orch.drain()

    asyncio.run(scenario())
    # The coordinator got the review brief, with the dependent named.
    assert calls[0][0] == "task_review"
    assert "review_mission_task" in calls[0][1] and "Waiting on it: balance" in calls[0][1]
    # It gave no verdict, so the task was approved rather than left stuck.
    assert _task(db, mid, "monsters")["status"] == "done"
    # Reviews don't spend the mission's coordinator turns.
    assert (db.get_mission(mid) or {})["coordinator_turns"] == 0

    # The last task: after its review settles, the end-of-mission turn runs.
    balance = _task(db, mid, "balance")
    db.update_mission_task(
        balance["id"], status="running", opencode_session_id="ses_balance",
        worktree_dir=str(tmp_path / "wt-balance"), branch_name="jarvis/balance",
    )
    calls.clear()

    async def finish() -> None:
        await orch.on_session_completed(
            "ses_balance", last_text="Tuned", changed_files=["game.js"], tool_errors=[],
        )
        await orch.drain()

    asyncio.run(finish())
    assert [c[0] for c in calls] == ["task_review", "all_tasks_finished"]
    assert _task(db, mid, "balance")["status"] == "done"

    # A late duplicate completion for a settled task is ignored.
    asyncio.run(orch.on_session_completed(
        "ses_balance", last_text="again", changed_files=[], tool_errors=["boom"],
    ))
    assert _task(db, mid, "balance")["status"] == "done"


def test_split_text_tool_calls_reads_both_forms() -> None:
    from jarvis.server.text_tool_calls import split_text_tool_calls

    xml = (
        "Done checking.\n<tool_call> <function=review_mission_task> <parameter=mission_id> msn_1 "
        "</parameter> <parameter=verdict> approve </parameter> <parameter=feedback> Clean: "
        "18 passed, `if (!actx) return true` holds. </parameter> </function> </tool_call>"
    )
    calls, rest = split_text_tool_calls(xml)
    assert rest == "Done checking."
    assert [c["function"]["name"] for c in calls] == ["review_mission_task"]
    args = json.loads(calls[0]["function"]["arguments"])
    assert args == {
        "mission_id": "msn_1", "verdict": "approve",
        "feedback": "Clean: 18 passed, `if (!actx) return true` holds.",
    }

    # Hermes JSON form, and the XML form without its <tool_call> wrapper.
    calls, rest = split_text_tool_calls(
        '<tool_call>{"name": "get_mission_status", "arguments": {"mission_id": "m"}}</tool_call>'
    )
    assert rest == "" and json.loads(calls[0]["function"]["arguments"]) == {"mission_id": "m"}
    calls, _ = split_text_tool_calls("<function=merge_mission><parameter=cleanup>true</parameter></function>")
    assert json.loads(calls[0]["function"]["arguments"]) == {"cleanup": True}

    assert split_text_tool_calls("Sir, all clean.") == ([], "Sir, all clean.")


def test_review_verdict_survives_a_spent_tool_budget(tmp_path: Path, monkeypatch) -> None:
    """A review that spends every round on checks still records its verdict (seen 2026-12-17)."""
    import asyncio
    from types import SimpleNamespace

    import httpx

    from jarvis.server.orchestrator import MAX_COORDINATOR_TOOL_ROUNDS, MissionOrchestrator

    db, mid, _ = _review_mission(tmp_path)
    db.update_settings({"default_model": "qwen38-flash-next"})
    schemas = [
        {"type": "function", "function": {"name": n, "parameters": {}}}
        for n in ("inspect_worktree_diff", "run_worktree_checks", "review_mission_task", "merge_mission")
    ]
    executed: list[tuple[str, dict]] = []

    class Tools:
        async def all_tool_schemas(self, include_mcpo: bool = True) -> list:
            return schemas

        async def execute(self, name: str, args: dict, thread_id=None) -> dict:
            executed.append((name, args))
            return {"ok": True}

    payloads: list[dict] = []

    class Resp:
        status_code = 200

        def __init__(self, msg: dict) -> None:
            self._msg = msg

        def json(self) -> dict:
            return {"choices": [{"message": self._msg}]}

    async def fake_post(self, url: str, json: dict | None = None, **kwargs):
        payloads.append(json or {})
        if len(payloads) <= MAX_COORDINATOR_TOOL_ROUNDS:
            return Resp({"content": "", "tool_calls": [{
                "id": f"c{len(payloads)}", "type": "function",
                "function": {"name": "run_worktree_checks", "arguments": "{}"},
            }]})
        # Out of rounds: the verdict comes back as text, as it did live.
        return Resp({"content": (
            f"<tool_call><function=review_mission_task><parameter=mission_id>{mid}</parameter>"
            "<parameter=role>monsters</parameter><parameter=verdict>revise</parameter>"
            "<parameter=feedback>Commit game.js.</parameter></function></tool_call>"
        )})

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    config = SimpleNamespace(swap_base_url="http://swap.invalid")
    orch = MissionOrchestrator(config=config, db=db, missions=None, tools=Tools())  # type: ignore[arg-type]
    debrief = asyncio.run(orch._run_coordinator_llm(
        mission_id=mid,
        status_bundle={"mission": db.get_mission(mid), "worktrees": {}},
        trigger="task_review",
        trigger_role="monsters",
        detail="Review task 'monsters'.",
    ))

    # The last round offers only the verdict tool, and the text call ran with its feedback.
    final_tools = [t["function"]["name"] for t in payloads[-1]["tools"]]
    assert final_tools == ["review_mission_task"]
    assert executed[-1] == ("review_mission_task", {
        "mission_id": mid, "role": "monsters", "verdict": "revise", "feedback": "Commit game.js.",
    })
    # No markup is posted as a debrief.
    assert debrief is None

    # Other wakeups still end with no tools, and a text call there is dropped, not run.
    payloads.clear()
    executed.clear()
    debrief = asyncio.run(orch._run_coordinator_llm(
        mission_id=mid,
        status_bundle={"mission": db.get_mission(mid), "worktrees": {}},
        trigger="all_tasks_finished",
        trigger_role="monsters",
    ))
    assert "tools" not in payloads[-1]
    assert [n for n, _ in executed] == ["run_worktree_checks"] * MAX_COORDINATOR_TOOL_ROUNDS
    assert debrief is None


def test_topology_covers_every_probed_service() -> None:
    """A service added to `lai stack status` must also be drawn on the HUD's map."""
    from jarvis.server.topology import EDGES, SERVICES
    from lai import stack

    class _Down:
        def healthy(self, timeout: float = 2.0) -> bool:
            return False

        def running(self, timeout: float = 2.0):
            return None

    probed = {r.name for r in stack.collect_status(_Down(), probe=lambda url: False)}  # type: ignore[arg-type]
    assert probed == set(SERVICES)
    ends = {a for a, _, _ in EDGES} | {b for _, b, _ in EDGES}
    assert ends - {"clients"} <= set(SERVICES)
    assert all(meta["layer"] in ("frontend", "core") for meta in SERVICES.values())


def test_build_topology_places_models_and_status() -> None:
    from jarvis.server.topology import build_topology

    snapshot = {
        "swap_up": True,
        "tailscale_dns": "box.tail1234.ts.net",
        "services": [
            {"name": "llama-swap", "url": "http://127.0.0.1:9090", "up": True,
             "detail": "loaded: glm53-flash"},
            {"name": "opencode", "url": "http://127.0.0.1:4096", "up": False, "detail": ""},
        ],
        "gpus": [
            {"id": "SYCL0", "capacity_gb": 31.0, "vram_used_est_gb": 15.0, "model_id": "glm53-flash",
             "model_name": "GLM", "pkg_temp_c": 60, "power_w": 120},
            {"id": "SYCL1", "capacity_gb": 32.0, "vram_used_est_gb": 15.0, "model_id": "glm53-flash",
             "model_name": "GLM", "pkg_temp_c": 58, "power_w": 110},
        ],
        "peers": [
            {"key": "hp", "label": "mark-HP", "url": "https://hp:9443", "up": True,
             "loaded_models": ["hp/qwen4-35b"], "cards": {"CUDA0": 7.5},
             "host": {"ram_total_gb": 31.2, "ram_used_gb": 12.0, "cpu_pct": 40.0, "cpu_threads": 16,
                      "swap_total_gb": 2.0, "swap_used_gb": 0.1}},
            {"key": "victus", "label": "mark-Victus", "url": "https://victus:9443", "up": False,
             "loaded_models": [], "cards": {"CUDA0": 5.5}, "host": {"ram_total_gb": 15.4}},
        ],
        "host": {"cpu_model": "Ryzen 9 7900X", "cpu_pct": 12.0, "ram_used_gb": 40.0, "ram_total_gb": 60.0},
    }
    models = [{"id": "hp/qwen4-35b", "name": "Qwen4 35B · mark-HP", "vram_gb": 6.8}]
    topo = build_topology(snapshot, models, hostname="marks-desktop", jarvis_model="glm53-flash")

    svc = {s["id"]: s for s in topo["services"]}
    assert svc["jarvis"]["up"] is True  # the server answering is proof enough
    assert svc["opencode"]["up"] is False and svc["llama-swap"]["detail"] == "loaded: glm53-flash"
    assert svc["searxng"]["up"] is False  # probed set known, service missing from it: down
    assert svc["jarvis"]["remote_url"] == "https://box.tail1234.ts.net/"
    assert svc["opencode"]["remote_url"] == "https://box.tail1234.ts.net:8443/"
    assert svc["mcpo"]["remote_url"] is None

    local, hp, victus = topo["nodes"]
    assert local["label"] == "marks-desktop" and all(c["jarvis"] for c in local["cards"])
    assert local["ram_total_gb"] == 60.0
    assert hp["cards"] == [{
        "id": "CUDA0", "capacity_gb": 7.5, "used_gb": 6.8, "model_id": "hp/qwen4-35b",
        "model_name": "Qwen4 35B · mark-HP", "jarvis": False, "temp_c": None, "power_w": None,
    }]
    assert victus["up"] is False and victus["cards"][0]["model_id"] is None
    hp_host = (hp["ram_used_gb"], hp["ram_total_gb"], hp["cpu_pct"], hp["swap_total_gb"])
    assert hp_host == (12.0, 31.2, 40.0, 2.0)
    assert victus["ram_total_gb"] is None  # last numbers from an unreachable peer aren't shown
    node_edges = [e for e in topo["edges"] if e["to"].startswith("node:")]
    assert [e["to"] for e in node_edges] == ["node:local", "node:hp", "node:victus"]

    # Before the first full probe, status is unknown rather than down.
    early = build_topology({**snapshot, "services": []}, models, hostname="x")
    assert {s["id"]: s["up"] for s in early["services"]}["searxng"] is None


def test_voice_node_is_drawn_with_its_services() -> None:
    from jarvis.server.topology import build_topology

    services = [
        {"name": "Speaches", "port": 8001, "role": "Whisper STT, Kokoro", "up": True},
        {"name": "Piper", "port": 8003, "role": "J.A.R.V.I.S. voice", "up": True},
        {"name": "Chatterbox", "port": 8004, "role": "voice clone", "up": False},
    ]
    snapshot = {
        "swap_up": True,
        "services": [],
        "gpus": [],
        "peers": [{"key": "victus", "id": "VICTUS", "label": "mark-Victus",
                   "url": "https://mark-victus.tail1234.ts.net", "up": True, "loaded_models": [],
                   "cards": {}, "host": {}, "role": "voice", "voice_services": services}],
        "host": {},
    }
    topo = build_topology(snapshot, [], hostname="marks-desktop")
    _local, victus = topo["nodes"]
    assert victus["kind"] == "voice" and victus["role"] == "Voice node" and victus["up"] is True
    assert victus["label"] == "mark-Victus" and victus["cards"] == []
    assert victus["link"] == "tailscale :8001 :8003 :8004"
    assert victus["voice_services"] == services
    # J.A.R.V.I.S. calls it directly, not through llama-swap.
    assert {"from": "jarvis", "to": "node:victus", "label": "voice"} in topo["edges"]
    assert not any(e["from"] == "llama-swap" and e["to"] == "node:victus" for e in topo["edges"])


def test_voice_node_probe_reports_each_service(monkeypatch) -> None:
    from jarvis.server import telemetry as tm
    from lai.proxy import Response

    seen: list[str] = []

    def fake_request(self, path, **_kw):
        seen.append(self.base_url + path)
        return Response(502 if ":8004" in self.base_url else 200, "")

    monkeypatch.setattr(tm.Proxy, "request", fake_request)
    state, row = tm.TelemetryCollector._probe_voice_node("victus", "https://mark-victus.tail1234.ts.net")
    assert state["role"] == "voice" and state["up"] is True and state["loaded_models"] == []
    assert state["label"] == "mark-Victus"  # spelled as hosts/mark-Victus.py, not the lowercase DNS name
    assert {s["name"]: s["up"] for s in state["voice_services"]} == {
        "Speaches": True, "Piper": True, "Chatterbox": False,
    }
    assert sorted(seen) == [
        "https://mark-victus.tail1234.ts.net:8001/health",
        "https://mark-victus.tail1234.ts.net:8003/v1/models",
        "https://mark-victus.tail1234.ts.net:8004/health",
    ]
    assert row["name"] == "peer:victus" and "Chatterbox down" in row["detail"]


def test_traffic_from_slots_activity_and_jarvis_calls(monkeypatch) -> None:
    import asyncio
    import json as _json
    from datetime import UTC, datetime

    from jarvis.server import traffic as tr
    from lai.proxy import Proxy, Response

    now = datetime(2026, 12, 16, 7, 40, tzinfo=UTC).timestamp()

    def iso(seconds_ago: float) -> str:
        return datetime.fromtimestamp(now - seconds_ago, tz=UTC).astimezone().isoformat()

    def rec(model: str, ago: float, out: int, tps: float) -> dict:
        return {"timestamp": iso(ago), "model": model,
                "tokens": {"output_tokens": out, "tokens_per_second": tps}}

    def fake_request(self, path: str, *, method: str = "GET", body=None, timeout: float = 30):
        local = "127.0.0.1" in self.base_url
        if path == "/running":
            names = ["glm53-flash", "z-image"] if local else ["qwen4-35b"]
            run = [{"model": n, "state": "ready"} for n in names]
            return Response(200, _json.dumps({"running": run}))
        if path == "/upstream/glm53-flash/slots":
            return Response(200, '[{"id": 0, "is_processing": false}]')
        if path == "/upstream/qwen4-35b/slots":
            return Response(200, '[{"id": 0, "is_processing": true}, {"id": 1, "is_processing": false}]')
        if path == "/api/metrics/activity" and local:
            return Response(200, _json.dumps({"data": [
                rec("hp/qwen4-35b", 5, 700, 38.9),
                rec("hp/qwen4-35b", 30, 600, 40.2),
                rec("glm53-flash", 20, 300, 15.1),
                rec("glm53-flash", 600, 9999, 99.0),  # outside the window
            ]}))
        return Response(404, "404 page not found")  # z-image (sd.cpp) has no /slots

    monkeypatch.setattr(Proxy, "request", fake_request)
    monkeypatch.setattr(tr.time, "time", lambda: now)
    mon = tr.TrafficMonitor("http://127.0.0.1:9090", lambda: [("hp", "https://mark-hp:9443")])

    async def coordinator_call() -> dict:
        with tr.LLM_INFLIGHT.track("glm53-flash"):
            return mon._collect()

    t = asyncio.run(coordinator_call())
    assert t["models"]["hp/qwen4-35b"] == {"processing": 1, "slots": 2, "state": "ready", "node": "node:hp"}
    assert t["models"]["glm53-flash"]["processing"] == 0
    assert t["models"]["z-image"]["processing"] is None  # unknown, not idle
    assert t["nodes"]["node:hp"]["processing"] is True and t["nodes"]["node:local"]["processing"] is False
    assert t["nodes"]["node:hp"]["recent"] == {
        "requests": 2, "output_tokens": 1300, "last_tps": 38.9, "last_model": "hp/qwen4-35b",
    }
    assert t["nodes"]["node:local"]["recent"]["requests"] == 1
    assert t["jarvis_inflight"] == 1 and t["jarvis_models"] == ["glm53-flash"]
    # The counter drops back when the call ends, even if it raised.
    try:
        with tr.LLM_INFLIGHT.track("glm53-flash"):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert tr.LLM_INFLIGHT.snapshot() == {}
    # A model whose prefix isn't a peer key stays on the main node.
    assert tr.node_for_model("unsloth/foo", {"hp"}) == "node:local"


def test_jarvis_model_is_lent_to_one_agent_when_he_is_idle() -> None:
    import pytest

    from jarvis.server.missions import MissionError, select_target_for_task
    from jarvis.server.telemetry import (
        effective_target_models,
        jarvis_auto_placement,
        resolve_coding_model,
        resolve_target_key,
    )

    def models(parallel: int = 1) -> list[dict]:
        return [
            {"id": "flash-next", "name": "Flash-Next 125B", "device": "ALL", "peer": None,
             "modality": "text", "engine": "llama.cpp", "vram_gb": 60, "parallel": parallel},
            {"id": "c1", "name": "Coder c1", "device": "SYCL1", "peer": None,
             "modality": "text", "engine": "llama.cpp", "vram_gb": 20, "parallel": 1},
            {"id": "hp/q9", "name": "Q9 · mark-HP", "device": "HP", "peer": "hp",
             "modality": "text", "engine": "llama.cpp", "vram_gb": 6, "parallel": 1},
        ]

    base = {"default_model": "flash-next", "default_coding_model": "c1", "jarvis_idle_minutes": 20}
    m = models()
    eff = effective_target_models(base, m)

    # The target exists unless lending is off, and names resolve to it.
    assert eff["JARVIS"] == "flash-next"
    assert resolve_target_key("jarvis", m) == "JARVIS"
    assert resolve_coding_model(base, m, target="JARVIS") == ("flash-next", "JARVIS")
    off = {**base, "lend_jarvis_model": "off"}
    assert "JARVIS" not in effective_target_models(off, m)
    with pytest.raises(MissionError, match="lending"):
        select_target_for_task("medium", "jarvis", effective_targets=effective_target_models(off, m),
                               models=m, online_peers={}, busy_targets=set())
    # A peer model as his chat model is never lent.
    assert "JARVIS" not in effective_target_models({**base, "default_model": "hp/q9"}, m)

    # Automatic placement: only once he's been idle, unless "always" or a spare slot.
    now = 100_000.0
    assert jarvis_auto_placement(base, m, last_user_message_at=now - 5 * 60, now=now) is False
    assert jarvis_auto_placement(base, m, last_user_message_at=now - 25 * 60, now=now) is True
    assert jarvis_auto_placement(base, m, last_user_message_at=None, now=now) is True
    assert jarvis_auto_placement({**base, "lend_jarvis_model": "always"}, m,
                                 last_user_message_at=now, now=now) is True
    assert jarvis_auto_placement(base, models(parallel=2), last_user_message_at=now, now=now) is True
    assert jarvis_auto_placement(off, m, last_user_message_at=None, now=now) is False

    def pick(busy: set[str], *, auto: bool, complexity: str = "medium") -> str | None:
        return select_target_for_task(
            complexity, "auto", effective_targets=eff, models=m, online_peers={"HP": True},
            busy_targets=busy, avoid_local_gpu=True, jarvis_auto=auto,  # his model is resident
        )

    # Peers first; his model only when they're busy, and never while he's in use.
    assert pick(set(), auto=True) == "HP"
    assert pick({"HP"}, auto=True) == "JARVIS"
    assert pick({"HP"}, auto=False) is None
    # One agent at a time on his model.
    assert pick({"HP", "JARVIS"}, auto=True) is None
    # Asking for it by name works even while he's active.
    assert select_target_for_task("low", "JARVIS", effective_targets=eff, models=m,
                                  online_peers={}, busy_targets=set()) == "JARVIS"


def test_tool_call_missing_arguments_is_returned_to_the_model_not_queued(tmp_path: Path, monkeypatch) -> None:
    """Seen 2026-12-16: an approval card for open_coding_session had no task, so it failed after
    the user approved it. Now the model hears about it in the same turn and can retry."""
    import asyncio
    import json as _json

    from jarvis.server import chat
    from jarvis.server.opencode import OpenCodeClient
    from jarvis.server.tools import ToolRuntime, check_arguments, normalize_arguments

    # Unit level: aliases map onto the schema name; missing values are named.
    assert normalize_arguments("open_coding_session", {"project": "X", "prompt": "Fix it"}) == {
        "project": "X", "task": "Fix it",
    }
    problem = check_arguments("open_coding_session", {"project": "Monster Survival", "task": "  "})
    assert problem and "`task`" in problem and "got: project, task" in problem
    assert check_arguments("open_coding_session", {"project": "X", "task": "Fix it"}) is None
    assert check_arguments("some_mcpo_tool", {}) is None
    # send_to_coding_session's text really is `prompt`: it must survive untouched
    steer = {"project": "X", "prompt": "Also add tests"}
    assert normalize_arguments("send_to_coding_session", steer) == steer
    assert check_arguments("send_to_coding_session", steer) is None
    assert normalize_arguments("send_to_coding_session", {"message": "Hi"}) == {"prompt": "Hi"}
    # Every alias points at a real parameter, and no alias is itself a parameter
    from jarvis.server.tools import _ARGUMENT_ALIASES, _SCHEMA_BY_NAME, split_unknown_arguments

    for tool, table in _ARGUMENT_ALIASES.items():
        props = set(_SCHEMA_BY_NAME[tool]["properties"])
        for canonical, alts in table.items():
            assert canonical in props, (tool, canonical)
            assert not set(alts) & props, (tool, alts)
    kept, dropped = split_unknown_arguments(
        "open_coding_session", {"project": "X", "task": "t", "branch": "b"},
    )
    assert kept == {"project": "X", "task": "t"} and dropped == ["branch"]
    assert split_unknown_arguments("some_mcpo_tool", {"a": 1}) == ({"a": 1}, [])

    db = JarvisDB(tmp_path / "jarvis.db")
    thread = db.create_thread("Args", mode="act")
    cfg = ServerConfig(
        host="127.0.0.1", port=3100, db_path=tmp_path / "jarvis.db", secret_file=tmp_path / "s",
        opencode_password_file=tmp_path / "p", swap_base_url="http://127.0.0.1:9090",
        speaches_url="http://127.0.0.1:8001", jarvis_tts_url="http://127.0.0.1:8003",
        chatterbox_url="http://127.0.0.1:8004", mcpo_url="http://127.0.0.1:8002",
        searxng_url="http://127.0.0.1:8888", opencode_url="http://127.0.0.1:4096",
        ldr_url="http://127.0.0.1:5000", webui_url="http://127.0.0.1:3000", web_dist_dir=tmp_path / "dist",
    )

    class FakeTelemetry:
        def load_registry_models(self):
            return {"SYCL0": 31.0}, [{"id": "m", "device": "SYCL0", "vision": False, "tools": True,
                                      "slot_context": 65536}]

        def snapshot(self, *, include_services: bool = False):
            return {"loaded_models": ["m"]}

    tools_rt = ToolRuntime(cfg, db, OpenCodeClient("http://127.0.0.1:1"), FakeTelemetry())  # type: ignore[arg-type]
    calls = [
        {"project": "Monster Survival"},  # no task at all
        '{"project": "Monster Survival", "task": "Fix the spawn bug}',  # broken JSON
        # alias, plus an argument the tool doesn't have (seen 2026-12-16)
        {"project": "Monster Survival", "prompt": "Fix the spawn bug", "branch": "fix/spawn"},
    ]
    payloads: list[dict] = []

    class Resp:
        status_code = 200

        def __init__(self, lines: list[str]) -> None:
            self._lines = lines

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def aiter_lines(self):
            for ln in self._lines:
                yield ln

    class Client:
        def __init__(self, **_kw) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, *_a, **_kw):
            raise chat.httpx.ConnectError("offline")  # no MCP tools

        def stream(self, _method: str, _url: str, *, json: dict):
            payloads.append(json)
            i = len(payloads) - 1
            if i < len(calls):
                raw = calls[i] if isinstance(calls[i], str) else _json.dumps(calls[i])
                chunk = {"choices": [{"delta": {"tool_calls": [{
                    "index": 0, "id": f"call_{i}",
                    "function": {"name": "open_coding_session", "arguments": raw},
                }]}}]}
            else:
                chunk = {"choices": [{"delta": {"content": "Queued for your approval, sir."}}]}
            return Resp([f"data: {_json.dumps(chunk)}", "data: [DONE]"])

    monkeypatch.setattr(chat.httpx, "AsyncClient", Client)

    async def turn() -> None:
        async for _ in chat.stream_chat_turn(
            config=cfg, db=db, tools_runtime=tools_rt, telemetry=FakeTelemetry(),  # type: ignore[arg-type]
            thread_id=thread["id"], user_text="Go ahead with the plan", mode="act",
            confirm_before_action=True,
        ):
            pass

    asyncio.run(turn())
    tool_msgs = [m["content"] for m in payloads[-1]["messages"] if m.get("role") == "tool"]
    assert "needs `task`" in tool_msgs[0] and "got: project" in tool_msgs[0]
    assert "not valid JSON" in tool_msgs[1]
    assert "awaiting_confirmation" in tool_msgs[2]
    assert "has no `branch` argument" in tool_msgs[2]
    # Only the complete call became an approval card, with the task under its real name.
    pending = db.list_pending_actions(thread_id=thread["id"], status="pending")
    assert len(pending) == 1
    assert pending[0]["arguments"] == {"project": "Monster Survival", "task": "Fix the spawn bug"}
    assert pending[0]["summary"] == "Open coding session in Monster Survival: Fix the spawn bug"


def test_turn_status_messages() -> None:
    from jarvis.server.turn_status import describe_progress, describe_thinking, describe_wait, fmt_duration

    assert fmt_duration(42) == "42 s" and fmt_duration(125) == "2 min 05 s"
    loading = describe_wait("qwen38-flash-next", {"state": "loading"}, waited_s=70)
    assert loading["phase"] == "loading_model" and "Loading qwen38-flash-next" in loading["message"]
    queued = describe_wait("qwen38-flash-next", {"state": "ready", "busy": 1, "slots": 1}, waited_s=12)
    assert queued["phase"] == "queued" and "coding agent" in queued["message"] and "12 s" in queued["message"]
    own = describe_wait("m", {"state": "ready", "busy": 1, "slots": 1}, waited_s=3, own_other_requests=1)
    assert "my own background turns" in own["message"]
    assert describe_wait("hp/q9", {"state": "unknown"}, waited_s=5)["phase"] == "waiting"

    # Measured shape (llama-swap -> llama.cpp, return_progress): 4096-token batches.
    mid = describe_progress({"total": 34926, "cache": 0, "processed": 8192, "time_ms": 8412})
    assert mid and mid["phase"] == "reading" and mid["progress"] == {"done": 8192, "total": 34926}
    assert "8,192 of 34,926 new tokens" in mid["message"] and "27 s left" in mid["message"]
    cached = describe_progress({"total": 50000, "cache": 48000, "processed": 48000, "time_ms": 0})
    assert cached and "0 of 2,000 new tokens (48,000 already cached)" in cached["message"]
    done = describe_progress({"total": 100, "cache": 0, "processed": 100, "time_ms": 900})
    assert done and done["progress"]["done"] == 100
    assert describe_progress({"total": 0}) is None
    assert "1,200 tokens" in describe_thinking(1200, 30)["message"]


def test_chat_turn_reports_what_a_queued_request_waits_on(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    import json as _json

    from jarvis.server import chat
    from jarvis.server.opencode import OpenCodeClient
    from jarvis.server.tools import ToolRuntime

    monkeypatch.setattr(chat, "_WAIT_POLL_S", 0.05)
    db = JarvisDB(tmp_path / "jarvis.db")
    thread = db.create_thread("Wait", mode="act")
    cfg = ServerConfig(
        host="127.0.0.1", port=3100, db_path=tmp_path / "jarvis.db", secret_file=tmp_path / "s",
        opencode_password_file=tmp_path / "p", swap_base_url="http://127.0.0.1:9090",
        speaches_url="http://127.0.0.1:8001", jarvis_tts_url="http://127.0.0.1:8003",
        chatterbox_url="http://127.0.0.1:8004", mcpo_url="http://127.0.0.1:8002",
        searxng_url="http://127.0.0.1:8888", opencode_url="http://127.0.0.1:4096",
        ldr_url="http://127.0.0.1:5000", webui_url="http://127.0.0.1:3000", web_dist_dir=tmp_path / "dist",
    )

    class FakeTelemetry:
        def load_registry_models(self):
            return {"ALL": 63.0}, [{"id": "flash", "device": "ALL", "vision": False, "tools": False,
                                    "slot_context": 131072, "engine": "llama.cpp"}]

        def snapshot(self, *, include_services: bool = False):
            return {"loaded_models": ["flash"]}

    tools_rt = ToolRuntime(cfg, db, OpenCodeClient("http://127.0.0.1:1"), FakeTelemetry())  # type: ignore[arg-type]
    payloads: list[dict] = []

    class JsonResp:
        def __init__(self, data) -> None:
            self.status_code = 200
            self._data = data

        def json(self):
            return self._data

    class StreamResp:
        status_code = 200

        async def aiter_lines(self):
            chunks = [
                {"choices": [], "prompt_progress": {"total": 9000, "cache": 0, "processed": 0, "time_ms": 0}},
                {"choices": [], "prompt_progress": {"total": 9000, "cache": 0, "processed": 9000,
                                                    "time_ms": 9000}},
                {"choices": [{"delta": {"content": "Here's the plan, sir."}}]},
            ]
            for c in chunks:
                yield f"data: {_json.dumps(c)}"
            yield "data: [DONE]"

    class SlowStart:
        """Response headers arrive only once the busy slot frees up."""

        async def __aenter__(self):
            await asyncio.sleep(0.3)
            return StreamResp()

        async def __aexit__(self, *_a):
            return False

    class Client:
        def __init__(self, **_kw) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, url: str, **_kw):
            if url == "/running":
                return JsonResp({"running": [{"model": "flash", "state": "ready"}]})
            if url == "/upstream/flash/slots":
                return JsonResp([{"id": 0, "is_processing": True}])
            raise chat.httpx.ConnectError("offline")

        def stream(self, _method: str, _url: str, *, json: dict):
            payloads.append(json)
            return SlowStart()

    monkeypatch.setattr(chat.httpx, "AsyncClient", Client)

    async def turn() -> list[dict]:
        statuses = []
        async for ev in chat.stream_chat_turn(
            config=cfg, db=db, tools_runtime=tools_rt, telemetry=FakeTelemetry(),  # type: ignore[arg-type]
            thread_id=thread["id"], user_text="Plan the fixes", mode="act", model_id="flash",
        ):
            if ev.startswith("event: status"):
                statuses.append(_json.loads(ev.split("data: ", 1)[1]))
        return statuses

    statuses = asyncio.run(turn())
    phases = [s["phase"] for s in statuses]
    assert payloads[0]["return_progress"] is True
    assert "queued" in phases, phases
    assert "coding agent" in next(s for s in statuses if s["phase"] == "queued")["message"]
    assert phases.index("queued") < phases.index("reading") < phases.index("writing")

    # The reply keeps the timeline: one entry per stage, in order, ending "done"
    reply = db.list_messages(thread["id"])[-1]
    timeline = reply["meta"]["timeline"]
    stages = [e["phase"] for e in timeline]
    assert stages[0] == "queued" and stages[-1] == "done", stages
    assert stages.index("queued") < stages.index("reading") < stages.index("writing")
    assert len(stages) == len(set(stages))  # repeated updates in one stage are merged
    reading = next(e for e in timeline if e["phase"] == "reading")
    assert "Read the conversation" in reading["message"] and reading["until"] >= reading["at"]
    assert statuses[-1]["message"] == "" or statuses[-1]["phase"] != "queued"


def test_coordinator_turns_are_published_while_queued_and_running(tmp_path: Path) -> None:
    import asyncio

    from jarvis.server.orchestrator import MissionOrchestrator, describe_turn

    assert describe_turn("task_review", "monsters") == "Reviewing monsters"
    assert describe_turn("worker_question", "ui") == "Answering ui's question"
    assert "odd_trigger" in describe_turn("odd_trigger", "x")

    db = JarvisDB(tmp_path / "jarvis.db")
    events: list[tuple[str, dict]] = []
    orch = MissionOrchestrator(
        config=None, db=db, missions=None, tools=None,  # type: ignore[arg-type]
        publish=lambda ev, p: events.append((ev, p)),
    )
    release = asyncio.Event()
    seen_states: list[list[tuple[str, str]]] = []

    async def fake_wake(mission_id: str, *, trigger: str, trigger_role: str, detail: str = "") -> None:
        seen_states.append([(t["label"], t["state"]) for t in orch.active_turns()])
        await release.wait()

    orch._wake_coordinator = fake_wake  # type: ignore[method-assign]

    async def run() -> None:
        first = asyncio.create_task(
            orch._wake_coordinator_locked("m1", trigger="task_review", trigger_role="api"),
        )
        second = asyncio.create_task(
            orch._wake_coordinator_locked("m1", trigger="worker_question", trigger_role="ui"),
        )
        await asyncio.sleep(0.05)
        # One mission's turns are single-flight: the second waits its turn, visibly
        assert [(t["label"], t["state"]) for t in orch.active_turns()] == [
            ("Reviewing api", "running"), ("Answering ui's question", "queued"),
        ]
        release.set()
        await asyncio.gather(first, second)

    asyncio.run(run())
    assert orch.active_turns() == []
    turn_events = [p["turns"] for ev, p in events if ev == "coordinator_turns"]
    assert turn_events and turn_events[-1] == []
    assert seen_states[1] == [("Answering ui's question", "running")]


def test_chat_turn_stops_with_a_reason_after_the_wait_limit_and_can_be_retried(
    tmp_path: Path, monkeypatch,
) -> None:
    import asyncio
    import json as _json

    from jarvis.server import chat
    from jarvis.server.opencode import OpenCodeClient
    from jarvis.server.tools import ToolRuntime

    monkeypatch.setattr(chat, "_WAIT_POLL_S", 0.03)
    db = JarvisDB(tmp_path / "jarvis.db")
    db.update_settings({"chat_wait_limit_minutes": 0.002})  # ~0.12 s
    thread = db.create_thread("Limit", mode="act")
    cfg = ServerConfig(
        host="127.0.0.1", port=3100, db_path=tmp_path / "jarvis.db", secret_file=tmp_path / "s",
        opencode_password_file=tmp_path / "p", swap_base_url="http://127.0.0.1:9090",
        speaches_url="http://127.0.0.1:8001", jarvis_tts_url="http://127.0.0.1:8003",
        chatterbox_url="http://127.0.0.1:8004", mcpo_url="http://127.0.0.1:8002",
        searxng_url="http://127.0.0.1:8888", opencode_url="http://127.0.0.1:4096",
        ldr_url="http://127.0.0.1:5000", webui_url="http://127.0.0.1:3000", web_dist_dir=tmp_path / "dist",
    )

    class FakeTelemetry:
        def load_registry_models(self):
            return {"ALL": 63.0}, [{"id": "flash", "device": "ALL", "vision": False, "tools": False,
                                    "slot_context": 131072, "engine": "llama.cpp"}]

        def snapshot(self, *, include_services: bool = False):
            return {"loaded_models": ["flash"]}

    tools_rt = ToolRuntime(cfg, db, OpenCodeClient("http://127.0.0.1:1"), FakeTelemetry())  # type: ignore[arg-type]
    behaviour = {"hang": True}
    sent: list[list[dict]] = []

    class JsonResp:
        status_code = 200

        def __init__(self, data) -> None:
            self._data = data

        def json(self):
            return self._data

    class StreamResp:
        status_code = 200

        async def aiter_lines(self):
            yield 'data: {"choices": [{"delta": {"content": "Done, sir."}}]}'
            yield "data: [DONE]"

    class Opening:
        async def __aenter__(self):
            if behaviour["hang"]:
                await asyncio.sleep(30)
            return StreamResp()

        async def __aexit__(self, *_a):
            return False

    class Client:
        def __init__(self, **_kw) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, url: str, **_kw):
            if url == "/running":
                return JsonResp({"running": [{"model": "flash", "state": "ready"}]})
            return JsonResp([{"id": 0, "is_processing": True}])

        def stream(self, _method: str, _url: str, *, json: dict):
            sent.append(json["messages"])
            return Opening()

    monkeypatch.setattr(chat.httpx, "AsyncClient", Client)

    async def turn(**kw) -> list[tuple[str, dict]]:
        out = []
        async for ev in chat.stream_chat_turn(
            config=cfg, db=db, tools_runtime=tools_rt, telemetry=FakeTelemetry(),  # type: ignore[arg-type]
            thread_id=thread["id"], mode="act", model_id="flash", **kw,
        ):
            name = ev.split("\n", 1)[0].removeprefix("event: ")
            out.append((name, _json.loads(ev.split("data: ", 1)[1])))
        return out

    first = asyncio.run(turn(user_text="Plan the fixes"))
    stopped = [d for n, d in first if n == "stopped"]
    assert stopped and stopped[0]["retryable"] is True
    assert "Stopped after waiting" in stopped[0]["reason"]
    assert "busy with another request" in stopped[0]["reason"]
    msgs = db.list_messages(thread["id"])
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["meta"]["stop_reason"] == stopped[0]["reason"]

    # Retry: the same user message runs again, the stop notice goes, no duplicate user message
    behaviour["hang"] = False
    second = asyncio.run(turn(user_text="", retry=True))
    assert not any(n == "user_message" for n, _ in second)
    msgs = db.list_messages(thread["id"])
    assert [(m["role"], m["content"]) for m in msgs] == [
        ("user", "Plan the fixes"), ("assistant", "Done, sir."),
    ]
    assert sent[-1][-1]["role"] == "user" and "Plan the fixes" in str(sent[-1][-1]["content"])


def test_failed_approved_action_is_reported_to_jarvis_in_a_follow_up_turn(
    tmp_path: Path, monkeypatch,
) -> None:
    import asyncio

    from jarvis.server import chat
    from jarvis.server.opencode import OpenCodeClient
    from jarvis.server.tools import ToolRuntime

    db = JarvisDB(tmp_path / "jarvis.db")
    thread = db.create_thread("Follow", mode="act")
    other = db.create_thread("Other", mode="act")
    action = db.create_pending_action(
        thread_id=thread["id"], tool_name="open_coding_session",
        arguments={"project": "Monster Survival", "task": "Fix spawns"},
        summary="Open coding session in Monster Survival: Fix spawns",
    )
    db.update_pending_action(
        action["id"], status="failed", error="Project 'Monster Survival' has no git repo",
    )
    cfg = ServerConfig(
        host="127.0.0.1", port=3100, db_path=tmp_path / "jarvis.db", secret_file=tmp_path / "s",
        opencode_password_file=tmp_path / "p", swap_base_url="http://127.0.0.1:9090",
        speaches_url="http://127.0.0.1:8001", jarvis_tts_url="http://127.0.0.1:8003",
        chatterbox_url="http://127.0.0.1:8004", mcpo_url="http://127.0.0.1:8002",
        searxng_url="http://127.0.0.1:8888", opencode_url="http://127.0.0.1:4096",
        ldr_url="http://127.0.0.1:5000", webui_url="http://127.0.0.1:3000", web_dist_dir=tmp_path / "dist",
    )

    class FakeTelemetry:
        def load_registry_models(self):
            return {"SYCL0": 31.0}, [{"id": "m", "device": "SYCL0", "vision": False, "tools": False,
                                      "slot_context": 65536, "engine": "vllm"}]

        def snapshot(self, *, include_services: bool = False):
            return {"loaded_models": ["m"]}

    tools_rt = ToolRuntime(cfg, db, OpenCodeClient("http://127.0.0.1:1"), FakeTelemetry())  # type: ignore[arg-type]
    sent: list[list[dict]] = []

    class Resp:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def aiter_lines(self):
            yield 'data: {"choices": [{"delta": {"content": "That project has no git repo, sir."}}]}'
            yield "data: [DONE]"

    class Client:
        def __init__(self, **_kw) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, *_a, **_kw):
            raise chat.httpx.ConnectError("offline")

        def stream(self, _method: str, _url: str, *, json: dict):
            sent.append(json["messages"])
            return Resp()

    monkeypatch.setattr(chat.httpx, "AsyncClient", Client)

    async def turn(thread_id: str) -> None:
        async for _ in chat.stream_chat_turn(
            config=cfg, db=db, tools_runtime=tools_rt, telemetry=FakeTelemetry(),  # type: ignore[arg-type]
            thread_id=thread_id, user_text="", mode="act", follow_up_action_id=action["id"],
        ):
            pass

    asyncio.run(turn(thread["id"]))
    msgs = db.list_messages(thread["id"])
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    notice = msgs[0]
    assert notice["meta"] == {"kind": "action_followup", "action_id": action["id"]}
    expected = (
        "failed after I approved it", "open_coding_session", "has no git repo", '"task": "Fix spawns"',
    )
    for part in expected:
        assert part in notice["content"], part
    assert sent[-1][-1]["role"] == "user" and "has no git repo" in str(sent[-1][-1]["content"])

    # Only for a failed action in the same thread: otherwise it's an ordinary (here empty) turn
    asyncio.run(turn(other["id"]))
    kinds = [(m.get("meta") or {}).get("kind") for m in db.list_messages(other["id"])]
    assert "action_followup" not in kinds


def test_always_allowed_tools_skip_the_approval_card(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    import json as _json

    from jarvis.server import chat
    from jarvis.server.tools import ToolRuntime

    db = JarvisDB(tmp_path / "jarvis.db")
    db.update_settings({"auto_approve_tools": ["save_memory"]})
    thread = db.create_thread("Allow", mode="act")
    cfg = ServerConfig(
        host="127.0.0.1", port=3100, db_path=tmp_path / "jarvis.db", secret_file=tmp_path / "s",
        opencode_password_file=tmp_path / "p", swap_base_url="http://127.0.0.1:9090",
        speaches_url="http://127.0.0.1:8001", jarvis_tts_url="http://127.0.0.1:8003",
        chatterbox_url="http://127.0.0.1:8004", mcpo_url="http://127.0.0.1:8002",
        searxng_url="http://127.0.0.1:8888", opencode_url="http://127.0.0.1:4096",
        ldr_url="http://127.0.0.1:5000", webui_url="http://127.0.0.1:3000", web_dist_dir=tmp_path / "dist",
    )

    class FakeTelemetry:
        def load_registry_models(self):
            return {"SYCL0": 31.0}, [{"id": "m", "device": "SYCL0", "vision": False, "tools": True,
                                      "slot_context": 65536, "engine": "vllm"}]

        def snapshot(self, *, include_services: bool = False):
            return {"loaded_models": ["m"]}

    executed: list[str] = []

    class SpyRuntime(ToolRuntime):
        async def execute(self, name, arguments, *, thread_id=None):
            executed.append(name)
            return {"ok": True}

    rt = SpyRuntime(cfg, db, None, FakeTelemetry())  # type: ignore[arg-type]
    calls = [("save_memory", {"content": "Prefers dark mode"}), ("delete_memory", {"memory_id": "m1"})]
    n = {"i": 0}

    class Resp:
        status_code = 200

        def __init__(self, chunk: dict) -> None:
            self._chunk = chunk

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def aiter_lines(self):
            yield f"data: {_json.dumps(self._chunk)}"
            yield "data: [DONE]"

    class Client:
        def __init__(self, **_kw) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def get(self, *_a, **_kw):
            raise chat.httpx.ConnectError("offline")

        def stream(self, _method: str, _url: str, *, json: dict):
            i = n["i"]
            n["i"] += 1
            if i < len(calls):
                name, args = calls[i]
                return Resp({"choices": [{"delta": {"tool_calls": [{
                    "index": 0, "id": f"c{i}", "function": {"name": name, "arguments": _json.dumps(args)},
                }]}}]})
            return Resp({"choices": [{"delta": {"content": "Done, sir."}}]})

    monkeypatch.setattr(chat.httpx, "AsyncClient", Client)

    async def turn() -> None:
        async for _ in chat.stream_chat_turn(
            config=cfg, db=db, tools_runtime=rt, telemetry=FakeTelemetry(),  # type: ignore[arg-type]
            thread_id=thread["id"], user_text="Remember that, and forget m1", mode="act",
            confirm_before_action=True,
        ):
            pass

    asyncio.run(turn())
    assert executed == ["save_memory"]  # always allowed: ran
    pending = db.list_pending_actions(thread_id=thread["id"], status="pending")
    assert [a["tool_name"] for a in pending] == ["delete_memory"]  # still asks


def test_detect_unfulfilled_action() -> None:
    from jarvis.server.turn_status import detect_unfulfilled_action as detect

    announced = [
        "Understood, sir. I'll open a coding session in Monster Survival to fix the spawn bug.",
        "Launching the mission now. Expect results within the hour.",
        "Let me start the builder on HP.",
        "Right away, sir. Dispatching the builder to HP now.",
    ]
    fine = [
        "Shall I open a coding session for this?",
        "I'll open a coding session once you approve the plan.",
        "Here is the plan:\n1. Fix spawns\n2. Add tests\nWould you like me to start?",
        "I'll keep that in mind, sir.",
        "The session is running; I'll let you know when it finishes.",
        "Opening the file showed nothing unusual.",
        "I'll send you a summary when it finishes.",
        "Loading the model took three minutes.",
        "```\nI'll open it\n```\nThat's the snippet.",
    ]
    for text in announced:
        assert detect(text), text
    for text in fine:
        assert detect(text) is None, text
    assert detect(announced[0]) == "I'll open a coding session in Monster Survival to fix the spawn bug."


def test_mission_task_wait_reasons() -> None:
    import jarvis.server.tools  # noqa: F401  (import order: missions <-> tools)
    from jarvis.server.missions import dependency_wait_reason, no_machine_reason

    tasks = {
        "api": {"role": "api", "status": "running", "resolved_target": "HP"},
        "ui": {"role": "ui", "status": "in_review", "resolved_target": "VICTUS"},
        "db": {"role": "db", "status": "done"},
        "auth": {"role": "auth", "status": "failed"},
    }
    reason = dependency_wait_reason({"depends_on": ["api", "ui", "db"]}, tasks)
    assert reason == "Waiting for api to finish on HP; waiting for J.A.R.V.I.S. to review ui."
    assert dependency_wait_reason({"depends_on": ["auth"]}, tasks) == "Blocked: auth failed."
    assert dependency_wait_reason({"depends_on": ["db"]}, tasks) == ""
    assert "isn't in this mission" in dependency_wait_reason({"depends_on": ["ghost"]}, tasks)

    busy = {"HP": "api", "VICTUS": "ui"}
    assert no_machine_reason({"target": "auto"}, busy) == (
        "Ready, waiting for a free machine (busy: HP with api, VICTUS with ui)."
    )
    assert no_machine_reason({"target": "HP"}, busy) == "Ready, waiting for HP (busy with api)."
    assert "no suitable machine is online" in no_machine_reason({"target": "auto", "complexity": "high"}, {})


def test_dispatch_records_why_queued_tasks_wait(tmp_path: Path) -> None:
    import asyncio

    import jarvis.server.tools  # noqa: F401  (import order: missions <-> tools)
    from jarvis.server import missions as missions_mod

    db = JarvisDB(tmp_path / "jarvis.db")
    mission = db.create_mission(title="T", goal="g", project="P", repo_dir=str(tmp_path))
    db.update_mission(mission["id"], status="running")
    api_task = db.add_mission_task(mission_id=mission["id"], role="api", title="API", prompt="p")
    db.add_mission_task(mission_id=mission["id"], role="ui", title="UI", prompt="p", depends_on=["api"])
    db.update_mission_task(api_task["id"], status="running", resolved_target="HP")

    mgr = missions_mod.MissionManager.__new__(missions_mod.MissionManager)
    mgr.db = db
    mgr._dispatch_lock = asyncio.Lock()
    mgr._emit = lambda *_a, **_k: None  # type: ignore[method-assign]
    mgr._fleet_state = lambda: ({}, [], {}, set(), False)  # type: ignore[method-assign]
    asyncio.run(mgr.dispatch_ready(mission["id"]))
    ui = next(t for t in db.get_mission(mission["id"])["tasks"] if t["role"] == "ui")
    assert ui["wait_reason"] == "Waiting for api to finish on HP."

    # Once its dependency is done and no machine is free, the reason says so
    db.update_mission_task(api_task["id"], status="done")
    db.add_mission_task(mission_id=mission["id"], role="other", title="O", prompt="p")
    other = next(t for t in db.get_mission(mission["id"])["tasks"] if t["role"] == "other")
    db.update_mission_task(other["id"], status="running", resolved_target="VICTUS")
    asyncio.run(mgr.dispatch_ready(mission["id"]))
    ui = next(t for t in db.get_mission(mission["id"])["tasks"] if t["role"] == "ui")
    assert ui["status"] == "queued" and ui["wait_reason"].startswith("Ready, waiting for a free machine")


def test_plain_text_worker_question_holds_the_task_and_wakes_jarvis(tmp_path: Path) -> None:
    import asyncio

    import jarvis.server.tools  # noqa: F401  (import order: missions <-> tools)
    from jarvis.server.missions import compose_worker_prompt, extract_worker_question
    from jarvis.server.orchestrator import MissionOrchestrator

    asked = "Done the API.\n\nQUESTION: Use SQLite or Postgres?\n- SQLite\n- Postgres"
    assert extract_worker_question(asked) == "Use SQLite or Postgres?\n- SQLite\n- Postgres"
    assert extract_worker_question("**QUESTION:** Keep the old endpoint?") == "Keep the old endpoint?"
    assert extract_worker_question("All tests pass. No questions.") is None
    assert extract_worker_question("QUESTION:") is None

    db = JarvisDB(tmp_path / "jarvis.db")
    mission = db.create_mission(title="T", goal="g", project="P", repo_dir=str(tmp_path))
    db.update_mission(mission["id"], status="running")
    api_task = db.add_mission_task(mission_id=mission["id"], role="api", title="API", prompt="p")
    db.add_mission_task(mission_id=mission["id"], role="ui", title="UI", prompt="p", depends_on=["api"])
    db.update_mission_task(api_task["id"], status="running", opencode_session_id="ses_1")
    assert "QUESTION:" in compose_worker_prompt(db.get_mission(mission["id"]), api_task)

    orch = MissionOrchestrator(config=None, db=db, missions=None, tools=None)  # type: ignore[arg-type]
    wakeups: list[dict] = []
    orch._spawn_wakeup = lambda mid, **kw: wakeups.append({"mission_id": mid, **kw})  # type: ignore[method-assign]

    handled = asyncio.run(orch.on_session_completed(
        "ses_1", last_text="Schema drafted.\nQUESTION: SQLite or Postgres?", changed_files=[], tool_errors=[],
    ))
    assert handled
    tasks = {t["role"]: t for t in db.get_mission(mission["id"])["tasks"]}
    assert tasks["api"]["status"] == "waiting_input"  # not done: dependents stay locked
    assert tasks["ui"]["status"] == "queued"
    assert wakeups and wakeups[0]["trigger"] == "worker_question" and wakeups[0]["trigger_role"] == "api"
    assert "SQLite or Postgres?" in wakeups[0]["detail"] and '"role": "api"' in wakeups[0]["detail"]

    # The answer moves the session again: back to running
    orch.on_session_resumed("ses_1")
    assert {t["role"]: t for t in db.get_mission(mission["id"])["tasks"]}["api"]["status"] == "running"


def test_chat_turn_survives_the_client_leaving_and_stops_only_on_request(
    tmp_path: Path, monkeypatch,
) -> None:
    """A phone switching apps drops the stream: the turn must finish anyway (seen 2026-12-16)."""
    pytest.importorskip("fastapi")
    import asyncio
    import time as _time

    from fastapi.testclient import TestClient

    from jarvis.server import app as app_mod

    cfg = ServerConfig(
        host="127.0.0.1", port=3100, db_path=tmp_path / "jarvis.db", secret_file=tmp_path / "jarvis.secret",
        opencode_password_file=tmp_path / "opencode.password", swap_base_url="http://127.0.0.1:1",
        speaches_url="http://127.0.0.1:1", jarvis_tts_url="http://127.0.0.1:1",
        chatterbox_url="http://127.0.0.1:1", mcpo_url="http://127.0.0.1:1", searxng_url="http://127.0.0.1:1",
        opencode_url="http://127.0.0.1:1", ldr_url="http://127.0.0.1:1", webui_url="http://127.0.0.1:1",
        web_dist_dir=tmp_path / "dist",
    )
    outcome: dict[str, str] = {}

    async def fake_turn(*, thread_id: str, is_disconnected, **_kw):
        yield "event: status\ndata: {}\n\n"
        for _ in range(40):
            await asyncio.sleep(0.02)
            if await is_disconnected():
                outcome[thread_id] = "stopped"
                return
        outcome[thread_id] = "finished"
        yield "event: done\ndata: {}\n\n"

    monkeypatch.setattr(app_mod, "stream_chat_turn", fake_turn)
    app = app_mod.create_app(cfg)
    headers = {"Authorization": f"Bearer {cfg.secret_file.read_text().strip()}"}
    with TestClient(app) as client:
        left = client.post("/api/threads", json={"title": "Left"}, headers=headers).json()["id"]
        stopped = client.post("/api/threads", json={"title": "Stopped"}, headers=headers).json()["id"]

        # Client reads one event, then goes away: the turn still finishes
        def chat(tid: str):
            body = {"thread_id": tid, "message": "hi"}
            return client.stream("POST", "/api/chat", json=body, headers=headers)

        with chat(left) as r:
            next(r.iter_lines())
        deadline = _time.time() + 5
        while left not in outcome and _time.time() < deadline:
            _time.sleep(0.05)
        assert outcome.get(left) == "finished"
        assert client.get("/api/chat/active", headers=headers).json()["thread_ids"] == []

        # Stop is explicit
        with chat(stopped) as r:
            next(r.iter_lines())
            assert stopped in client.get("/api/chat/active", headers=headers).json()["thread_ids"]
            assert client.post("/api/chat/stop", json={"thread_id": stopped}, headers=headers).json()["ok"]
        deadline = _time.time() + 5
        while stopped not in outcome and _time.time() < deadline:
            _time.sleep(0.05)
        assert outcome.get(stopped) == "stopped"


def test_live_turn_snapshot_and_hub_backpressure() -> None:
    import asyncio
    import json as _json

    from jarvis.server.app import EventHub
    from jarvis.server.turn_status import LiveTurn

    def sse(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {_json.dumps(data)}\n\n"

    live = LiveTurn("t1", 100.0)
    assert live.apply(sse("status", {"phase": "reading", "message": "Reading...", "model_id": "m"}))
    assert live.apply(sse("reasoning_delta", {"delta": "Hmm. "}))
    assert live.apply(sse("tool_call", {"id": "c1", "name": "list_missions", "arguments": {}}))
    assert live.apply(sse("tool_result", {"id": "c1", "name": "list_missions", "result": {"ok": True}}))
    assert live.apply(sse("content_delta", {"delta": "Two missions"}))
    assert live.apply(sse("content_delta", {"delta": " are running, sir."}))
    assert not live.apply(sse("metrics", {"tokens_per_sec": 40}))
    snap = live.snapshot()
    assert snap["content"] == "Two missions are running, sir."
    assert snap["status"] == {"phase": "reading", "message": "Reading..."}
    assert snap["tools"] == [{"id": "c1", "name": "list_missions", "arguments": {}, "pending": False,
                              "result": {"ok": True}}]

    async def run() -> list[str]:
        hub = EventHub()
        sub = hub.subscribe()
        await sub.__anext__()  # connected
        for _ in range(200):
            hub.publish("chat_turn_live", {"thread_id": "t1"})
        hub.publish("message_added", {"thread_id": "t1"})
        q = next(iter(hub._subscribers))
        types = []
        while not q.empty():
            types.append(q.get_nowait()["type"])
        await sub.aclose()
        return types

    types = asyncio.run(run())
    # Live snapshots stop at half the queue; the message still gets through
    assert types.count("chat_turn_live") == 128 and types[-1] == "message_added"


def test_hud_subscribes_to_every_event_the_server_publishes() -> None:
    """EventSource only delivers named events the HUD binds (api.ts). Seen 2026-12-16:
    chat_turn_live and five others were published but never reached the HUD."""
    import re

    root = Path(__file__).resolve().parents[1] / "jarvis"
    api_ts = (root / "web/src/api.ts").read_text()
    start = api_ts.index("const EVENT_NAMES = [")
    block = api_ts[start:api_ts.index("];", start)]
    bound = set(re.findall(r'^\s+"([a-z_]+)",', block, re.MULTILINE))

    published: set[str] = set()
    for py in (root / "server").rglob("*.py"):
        published |= set(re.findall(r'(?:publish|_emit)\(\s*"([a-z_]+)"', py.read_text()))
    missing = sorted(published - bound)
    assert not missing, f"published but not bound in api.ts: {missing}"

    app_tsx = (root / "web/src/App.tsx").read_text()
    handled = set(re.findall(r'\bev === "([a-z_]+)"', app_tsx)) - {"plan"}
    assert not sorted(handled - bound), f"handled in App.tsx but never bound: {sorted(handled - bound)}"


def test_every_setting_has_a_described_control_in_the_hud() -> None:
    """Settings with no control (jarvis_idle_minutes, target_tiers...) were hard to find or change.
    Each server setting needs an entry in the HUD's settings registry, which the Settings window,
    its search and the command palette all read."""
    import re

    from jarvis.server.config import DEFAULT_USER_SETTINGS

    root = Path(__file__).resolve().parents[1] / "jarvis" / "web" / "src"
    registry = (root / "utils" / "settingsRegistry.ts").read_text()
    pattern = (
        r'id: "([a-z_]+)",\s*\n\s*tab: "[a-z]+",\s*\n\s*label: "[^"]+",\s*\n'
        r'\s*help:\s*"((?:[^"\\]|\\.)+)"'
    )
    entries = dict(re.findall(pattern, registry))
    # Set inside another setting's control: the voice picker, and the per-machine rows.
    covered_elsewhere = {"tts_engine", "target_tiers"}
    missing = sorted(set(DEFAULT_USER_SETTINGS) - set(entries) - covered_elsewhere)
    assert not missing, f"settings without a registry entry: {missing}"
    assert all(len(h) > 20 for h in entries.values())

    modal = (root / "components" / "SettingsModal.tsx").read_text()
    unrendered = sorted(k for k in entries if f'<Field id="{k}"' not in modal)
    assert not unrendered, f"registry entries with no control: {unrendered}"


def _hide_test_cfg(tmp_path: Path) -> ServerConfig:
    return ServerConfig(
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
        searxng_url="http://127.0.0.1:1",
        opencode_url="http://127.0.0.1:1",
        ldr_url="http://127.0.0.1:1",
        webui_url="http://127.0.0.1:1",
        web_dist_dir=tmp_path / "dist",
    )


def test_hiding_finished_work_from_the_chat(tmp_path: Path, monkeypatch) -> None:
    """A finished swarm stayed in the chat until merged. Hiding clears it from the chat
    only: the mission and its session are untouched, and every device hears about it."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from jarvis.server.app import create_app

    cfg = _hide_test_cfg(tmp_path)
    app = create_app(cfg)
    headers = {"Authorization": f"Bearer {cfg.secret_file.read_text().strip()}"}
    client = TestClient(app)
    db = app.state.db
    oc = app.state.opencode
    events: list[tuple[str, dict]] = []
    monkeypatch.setattr(app.state.hub, "publish", lambda ev, data: events.append((ev, data)))

    async def healthy() -> bool:
        return True

    async def statuses(_dirs) -> dict:
        return {"ses_busy": {"type": "busy"}}

    monkeypatch.setattr(oc, "healthy", healthy)
    monkeypatch.setattr(oc, "get_all_statuses", statuses)

    def mission(title: str, status: str, task_status: str = "done") -> dict:
        m = db.create_mission(title=title, goal="g", project="LAI", repo_dir=str(tmp_path))
        t = db.add_mission_task(mission_id=m["id"], role="worker", title="W", prompt="p")
        db.update_mission_task(t["id"], status=task_status)
        db.update_mission(m["id"], status=status)
        return m

    done = mission("Done swarm", "awaiting_user")
    running = mission("Running swarm", "running", "running")
    asking = mission("Asking swarm", "awaiting_user", "waiting_input")
    for sid in ("ses_idle", "ses_busy"):
        db.upsert_coding_session(
            opencode_session_id=sid, title=sid, project_dir=str(tmp_path), model_id="m",
        )

    # Hide and unhide one mission and one session.
    r = client.post(f"/api/missions/{done['id']}/hide", headers=headers)
    assert r.status_code == 200 and r.json()["hidden_at"]
    assert r.json()["status"] == "awaiting_user"  # nothing else changed
    assert ("mission_updated", {"mission": r.json()}) in events
    r = client.post(f"/api/missions/{done['id']}/unhide", headers=headers)
    assert r.json()["hidden_at"] is None
    r = client.post("/api/coding/sessions/ses_idle/hide", headers=headers)
    assert r.status_code == 200 and db.get_coding_session("ses_idle")["hidden_at"]
    assert any(ev == "coding_session_updated" and d["session_id"] == "ses_idle" for ev, d in events)
    client.post("/api/coding/sessions/ses_idle/unhide", headers=headers)
    assert db.get_coding_session("ses_idle")["hidden_at"] is None
    assert client.post("/api/coding/sessions/ses_unknown/hide", headers=headers).status_code == 404

    listed = client.get("/api/coding/sessions", headers=headers)
    assert listed.status_code == 200

    # "Hide all finished" leaves running work, a waiting question and a busy session alone.
    r = client.post("/api/missions/hide-finished", headers=headers)
    assert r.json() == {"ok": True, "missions_hidden": 1, "sessions_hidden": 1}
    assert db.get_mission(done["id"])["hidden_at"]
    assert not db.get_mission(running["id"])["hidden_at"]
    assert not db.get_mission(asking["id"])["hidden_at"]
    assert db.get_coding_session("ses_idle")["hidden_at"]
    assert not db.get_coding_session("ses_busy")["hidden_at"]

    # J.A.R.V.I.S. still sees a hidden mission, marked as such.
    found = {m["mission_id"]: m for m in app.state.tools._tool_list_missions({})["missions"]}
    assert found[done["id"]]["hidden"] is True
    assert found[running["id"]]["hidden"] is False


def test_hidden_mission_comes_back_only_when_work_restarts(tmp_path: Path) -> None:
    db = JarvisDB(tmp_path / "j.db")
    m = db.create_mission(title="T", goal="g", project="LAI", repo_dir=str(tmp_path))
    db.update_mission(m["id"], status="awaiting_user")
    db.update_mission(m["id"], hidden_at=123.0)
    # Retrying a task in a finished, hidden mission shows it again...
    assert db.update_mission(m["id"], status="running")["hidden_at"] is None
    # ...but hiding a mission that is still running sticks.
    db.update_mission(m["id"], hidden_at=456.0)
    assert db.update_mission(m["id"], status="running")["hidden_at"] == 456.0
    assert db.update_mission(m["id"], coordinator_turns=2)["hidden_at"] == 456.0
    # Hiding is display only: the dispatcher and watcher still find it as running work.
    assert [x["id"] for x in db.list_missions(status="running")] == [m["id"]]


def test_hidden_session_comes_back_when_it_starts_working_again(tmp_path: Path) -> None:
    import asyncio

    from jarvis.server.watcher import CodingSessionWatcher

    db = JarvisDB(tmp_path / "j.db")
    db.upsert_coding_session(opencode_session_id="ses_a", title="A", project_dir=str(tmp_path), model_id="m")

    class FakeOpenCode:
        def __init__(self) -> None:
            self.statuses: dict = {"ses_a": {"type": "busy"}}

        async def healthy(self) -> bool:
            return True

        async def get_all_statuses(self, _dirs) -> dict:
            return dict(self.statuses)

        async def list_all_permissions(self, _dirs) -> list:
            return []

        async def list_all_questions(self, _dirs) -> list:
            return []

        async def get_session_detail(self, _sid, directory=None) -> dict:
            return {"session": {"id": "ses_a"}, "status": {"type": "idle"}, "messages": [], "diffs": []}

    class FakeTelemetry:
        def snapshot(self, *, include_services: bool = False) -> dict:
            return {"loaded_models": []}

    events: list[tuple[str, dict]] = []
    oc = FakeOpenCode()
    watcher = CodingSessionWatcher(
        config=_hide_test_cfg(tmp_path),
        db=db,
        opencode=oc,  # type: ignore[arg-type]
        telemetry=FakeTelemetry(),  # type: ignore[arg-type]
        publish=lambda ev, data: events.append((ev, data)),
    )

    async def scenario() -> None:
        await watcher.poll_once()  # busy at the first look: nothing to compare with
        db.set_coding_session_hidden("ses_a", True)
        await watcher.poll_once()  # still busy: hiding a busy session sticks
        assert db.get_coding_session("ses_a")["hidden_at"]
        oc.statuses = {}
        await watcher.poll_once()  # idle
        assert db.get_coding_session("ses_a")["hidden_at"]
        oc.statuses = {"ses_a": {"type": "busy"}}
        await watcher.poll_once()  # working again: shown again
        assert db.get_coding_session("ses_a")["hidden_at"] is None
        assert ("coding_session_updated", {"session_id": "ses_a", "hidden_at": None}) in events

    asyncio.run(scenario())
