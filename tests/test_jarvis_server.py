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
    tagged = "Done, sir.\n[Coding session ses_abc123 (/tmp/oc_test)]"
    assert sanitize_for_speech(tagged) == "Done, sir."
    punct = "Clear skies, sir — 72°F today, 18°C tonight…"
    expected = "Clear skies, sir, 72 degrees Fahrenheit today, 18 degrees Celsius tonight."
    assert sanitize_for_speech(punct) == expected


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
    assert r.json()["default_model"] == "qwen4-35b-c0-low"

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

    class FakeAsyncClient:
        def __init__(self, **_kw) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def post(self, url: str, **_kw):
            calls.append(("POST", url))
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

    # Dynamic chat internal context carries target map without mutating system prompt
    msgs = _build_api_messages(
        "SYS",
        [{"role": "user", "content": "Run tests on HP"}],
        model_supports_vision=False,
        target_summary="SYCL1=qwen4-35b-c1, HP (mark-HP)=hp/qwen35-9b",
    )
    assert msgs[0]["content"] == "SYS"
    assert "HP (mark-HP)=hp/qwen35-9b" in msgs[1]["content"]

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



