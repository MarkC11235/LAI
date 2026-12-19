"""Deterministic failure injection. No model, service, or desktop database access."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

httpx = pytest.importorskip("httpx")
from jarvis.server.db import JarvisDB  # noqa: E402
from jarvis.server.orchestrator import MissionOrchestrator  # noqa: E402
from jarvis.server.watcher import CodingSessionWatcher, outcome  # noqa: E402


def assistant(text="ok", **info):
    return {"info": {"role": "assistant", **info}, "parts": [{"type": "text", "text": text}]}


@pytest.fixture
def fleet(tmp_path):
    db = JarvisDB(tmp_path / "test.db")
    thread = db.create_thread("test")["id"]
    mission = db.create_mission(
        title="test",
        goal="test",
        project="demo",
        repo_dir=str(tmp_path),
        mode="supervised",
        max_turns=8,
        thread_id=thread,
    )
    task = db.add_mission_task(
        mission_id=mission["id"], role="worker", title="a", prompt="test", use_worktree=False
    )
    db.update_mission_task(task["id"], status="running", opencode_session_id="s")
    oc = AsyncMock()
    oc.healthy.return_value = True
    oc.get_all_statuses.return_value = {}
    oc.list_all_permissions.return_value = []
    oc.list_all_questions.return_value = []
    oc.get_session_detail.return_value = {"messages": [assistant()]}
    mgr = Mock()
    mgr.dispatch_ready = AsyncMock(return_value=[])
    orch = MissionOrchestrator(config=Mock(), db=db, missions=mgr, tools=Mock())
    orch._spawn_wakeup = Mock()

    def start():
        w = CodingSessionWatcher(config=Mock(), db=db, opencode=oc, telemetry=Mock(), publish=Mock())
        w.orchestrator = orch
        return w

    return start, oc, db, thread


def tick(w):
    asyncio.run(w.poll_once())


def test_reconcile_retries_timeout_and_handler_failure(fleet):
    start, oc, db, _ = fleet
    w = start()
    oc.get_session_detail.side_effect = [
        httpx.ReadTimeout("test"),
        {"messages": [assistant()]},
        {"messages": [assistant()]},
    ]
    tick(w)
    assert w.snapshot()["sessions"]["s"]["state"].startswith("observation failed")
    original = w.orchestrator.on_session_completed
    w.orchestrator.on_session_completed = AsyncMock(side_effect=RuntimeError("test"))
    assert w.request_check("s")
    tick(w)
    assert db.get_mission_task_by_session("s")["status"] == "running"
    w.orchestrator.on_session_completed = original
    w = start()
    tick(w)
    assert db.get_mission_task_by_session("s")["status"] == "done"
    assert not db.watches()
    oc.send_prompt.assert_not_called()


@pytest.mark.parametrize("busy", [True, False])
def test_stall_alert_and_recovery(fleet, busy):
    start, oc, db, thread = fleet
    w = start()
    w.mark_dispatched(session_id="s", project_dir="", thread_id=thread)
    ws = w._active["s"]
    ws.dispatched_at -= 3600
    ws.progress -= 3600
    oc.get_all_statuses.return_value = {"s": {"type": "busy"}} if busy else {}
    oc.get_session_detail.return_value = {"messages": []}
    tick(w)
    assert w.snapshot()["sessions"]["s"]["alert"]
    w = start()
    tick(w)
    assert len(db.list_messages(thread)) == 1
    oc.get_all_statuses.return_value = {}
    oc.get_session_detail.return_value = {"messages": [assistant()]}
    w.request_check("s")
    tick(w)
    assert db.get_mission_task_by_session("s")["status"] == "done"
    assert len([m for m in db.list_messages(thread) if m["meta"]["kind"] == "agent_supervision"]) == 2


def test_conflicting_busy_and_provider_failure(fleet):
    start, oc, db, _ = fleet
    w = start()
    oc.get_session_detail.return_value = {"status": {"type": "busy"}, "messages": [assistant()]}
    tick(w)
    assert db.get_mission_task_by_session("s")["status"] == "running"
    oc.get_session_detail.return_value = {"messages": [assistant("", error={"name": "APIError"})]}
    tick(w)
    assert db.get_mission_task_by_session("s")["status"] == "failed"
    assert w.orchestrator._spawn_wakeup.call_args.kwargs["trigger"] == "task_failed"


def test_stale_and_partial_replies(fleet):
    start, oc, _db, _ = fleet
    w = start()
    w.mark_dispatched(session_id="solo", project_dir="", baseline_id="old", baseline_msg_count=1)
    w._active["solo"].dispatched_at -= 60
    oc.get_session_detail.return_value = {"messages": [assistant(id="old"), {"info": {"role": "user"}}]}
    tick(w)
    assert "solo" in start().snapshot()["sessions"]
    assert not outcome([assistant(finish="tool-calls")])
    assert not outcome([assistant(time={"created": 1})])
    assert outcome([assistant("", finish="stop")])[1]
    assert outcome([assistant(finish="length")])[1]


def test_one_failed_dispatch_does_not_block_observation(fleet):
    start, _oc, db, _ = fleet
    w = start()
    for _ in range(22):
        m = db.create_mission(
            title="q", goal="q", project="q", repo_dir="q", mode="supervised", max_turns=8, thread_id=None
        )
        if _ == 0:
            db.add_mission_task(mission_id=m["id"], role="a", title="a", prompt="q")
    w.orchestrator.missions.dispatch_ready.side_effect = [RuntimeError("peer unavailable"), []]
    tick(w)
    assert w.orchestrator.missions.dispatch_ready.await_count == 2
    assert db.get_mission_task_by_session("s")["status"] == "done"


def test_two_worker_disconnect_and_reconnect(fleet):
    start, oc, db, _ = fleet
    w = start()
    mid = db.get_mission_task_by_session("s")["mission_id"]
    task = db.add_mission_task(mission_id=mid, role="second", title="b", prompt="test", use_worktree=False)
    db.update_mission_task(task["id"], status="running", opencode_session_id="second")

    async def read(sid, directory):
        if sid == "s":
            raise httpx.ReadTimeout("worker offline")
        return {"messages": [assistant()]}

    oc.get_session_detail.side_effect = read
    tick(w)
    assert db.get_mission_task_by_session("second")["status"] == "done"
    assert db.get_mission_task_by_session("s")["status"] == "running"
    oc.get_session_detail.side_effect = None
    w = start()
    tick(w)
    assert db.get_mission_task_by_session("s")["status"] == "done"
    assert not db.watches()
    oc.send_prompt.assert_not_called()


def test_newer_attempt_survives_inflight_response(fleet):
    start, oc, db, _ = fleet
    w = start()

    async def replaced(sid, directory):
        w.mark_dispatched(session_id=sid, project_dir="", baseline_id="one")
        return {"messages": [assistant(id="one")]}

    oc.get_session_detail.side_effect = replaced
    tick(w)
    assert db.get_mission_task_by_session("s")["status"] == "running"
    assert db.watches()[0]["baseline_id"] == "one"


def test_lost_send_acknowledgement(fleet, monkeypatch, tmp_path):
    from jarvis.server.tools import coding

    start, _, db, thread = fleet
    w = start()
    oc = Mock()
    oc.ensure_running = AsyncMock()
    oc.resolve_project_dir.return_value = str(tmp_path)
    oc.create_session = AsyncMock(return_value={"id": "sent"})

    async def missing_ack(*args, **kwargs):
        assert db.watches()[0]["session_id"] == "sent"
        assert db.get_mission_task_by_session("sent")["status"] == "running"
        raise httpx.ReadTimeout("no acknowledgement")

    oc.send_prompt = AsyncMock(side_effect=missing_ack)
    task = db.get_mission_task_by_session("s")
    db.update_mission_task(task["id"], status="queued", opencode_session_id="")
    monkeypatch.setattr(coding, "resolve_coding_model", lambda *a, **k: ("local", "SYCL0"))
    with pytest.raises(httpx.ReadTimeout):
        asyncio.run(
            coding.open_coding_session(
                db,
                oc,
                {"project": "demo", "task": "test", "mission_id": task["mission_id"], "target": "SYCL0"},
                mission_task_id=task["id"],
                on_dispatched=w.mark_dispatched,
                thread_id=thread,
            )
        )
    assert "sent" in start().snapshot()["sessions"]
    oc.send_prompt.assert_awaited_once()


def test_coordinator_exception_is_visible(fleet):
    start, _, db, _ = fleet
    orch = start().orchestrator
    mid = db.get_mission_task_by_session("s")["mission_id"]
    orch._wake_coordinator = AsyncMock(side_effect=RuntimeError("interrupted"))
    asyncio.run(orch._wake_coordinator_locked(mid, trigger="task_review", trigger_role="worker"))
    mission = db.get_mission(mid)
    assert mission["status"] == "awaiting_user"
    assert "interrupted" in mission["summary"]
    assert not orch.active_turns()


def test_strict_observation_cannot_turn_failed_status_into_idle():
    from jarvis.server.opencode import OpenCodeClient, OpenCodeError

    async def run():
        oc = OpenCodeClient("http://test")

        def handler(request):
            path = request.url.path
            if path == "/session/status":
                return httpx.Response(503)
            return httpx.Response(200, json={"id": "s"} if path == "/session/s" else [])

        async with httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handler)
        ) as client:
            oc._get_client = lambda: client
            with pytest.raises(OpenCodeError):
                await oc.observe_session("s")

    asyncio.run(run())


def test_late_ack_cannot_overwrite_finished_task(fleet, monkeypatch):
    from jarvis.server import missions

    _, oc, db, _ = fleet
    task = db.get_mission_task_by_session("s")
    db.update_mission_task(task["id"], status="queued", opencode_session_id="")
    mgr = missions.MissionManager(db=db, opencode=oc, telemetry=Mock())
    monkeypatch.setattr(mgr, "_fleet_state", lambda: (db.get_settings(), [], {}, {}, False))
    monkeypatch.setattr(missions, "select_target_for_task", lambda *args, **kwargs: "SYCL0")

    async def delayed(*args, **kwargs):
        db.update_mission_task(task["id"], status="done", opencode_session_id="new")
        return {"session_id": "new"}

    monkeypatch.setattr(missions.coding, "open_coding_session", delayed)
    asyncio.run(mgr.dispatch_ready())
    assert db.get_mission_task_by_session("new")["status"] == "done"


def test_busy_tool_loop_is_visible_without_automatic_abort(fleet):
    start, oc, _, _ = fleet
    w = start()
    oc.get_all_statuses.return_value = {"s": {"type": "busy"}}
    part = {"type": "tool", "tool": "read", "state": {"input": {"name": "x"}, "status": "error"}}
    oc.get_session_detail.return_value = {"messages": [{"parts": [part] * 3}]}
    tick(w)
    assert w.snapshot()["sessions"]["s"]["state"] == "repeated tool failure"
    oc.abort_session.assert_not_called()
    oc.send_prompt.assert_not_called()


def test_provider_failure_during_persistent_dispatch(fleet, monkeypatch):
    from jarvis.server import missions

    _, oc, db, _ = fleet
    task = db.get_mission_task_by_session("s")
    db.update_mission_task(task["id"], status="queued", opencode_session_id="")
    mgr = missions.MissionManager(db=db, opencode=oc, telemetry=Mock())
    monkeypatch.setattr(mgr, "_fleet_state", lambda: (db.get_settings(), [], {}, {}, False))
    monkeypatch.setattr(missions, "select_target_for_task", lambda *args, **kwargs: "SYCL0")
    monkeypatch.setattr(
        missions.coding, "open_coding_session", AsyncMock(side_effect=httpx.ConnectError("down"))
    )
    asyncio.run(mgr.dispatch_ready())
    assert db.get_mission(task["mission_id"])["status"] == "awaiting_user"


def test_orphaned_coordinator_hold_has_one_notice(fleet):
    start, _, db, thread = fleet
    task = db.get_mission_task_by_session("s")
    db.update_mission_task(task["id"], status="done")
    db.update_mission(task["mission_id"], status="reviewing")
    tick(start())
    tick(start())
    assert db.get_mission(task["mission_id"])["status"] == "awaiting_user"
    assert len(db.list_messages(thread)) == 1


def test_slow_model_is_advisory_only(fleet):
    start, oc, db, _ = fleet
    w = start()
    w.traffic = Mock()
    w.traffic.get.return_value = {"models": {"model": {"processing": 1}}}
    w.mark_dispatched(session_id="s", project_dir="", model_id="model")
    w._active["s"].progress -= 400
    oc.get_all_statuses.return_value = {"s": {"type": "busy"}}
    oc.get_session_detail.return_value = {"messages": []}
    tick(w)
    assert "model processing" in w.snapshot()["sessions"]["s"]["state"]
    assert db.get_mission_task_by_session("s")["status"] == "running"
    oc.abort_session.assert_not_called()
    oc.send_prompt.assert_not_called()


@pytest.mark.parametrize("busy", [False, True])
def test_saved_prompts_without_assistant(fleet, busy):
    start, oc, db, thread = fleet
    w = start()
    w.mark_dispatched(session_id="s", project_dir="/work", thread_id=thread, model_id="deepseek")
    oc.get_session_detail.return_value = {
        "messages": [{"info": {"role": "user", "id": key}} for key in ("a", "b")],
        "status": {"type": "busy" if busy else "idle"},
    }
    oc.model_visibility.return_value = "model missing"
    w._active["s"].dispatched_at -= 3
    tick(w)
    ws = w._active["s"]
    assert not ws.alerted
    ws.progress -= 125
    ws.next_check = 0
    tick(w)
    if busy:
        assert not ws.alerted
        oc.model_visibility.assert_not_called()
    else:
        assert ws.alerted and "without an assistant reply" in ws.state
        assert "OpenCode model missing" in ws.state
        ws.next_check = 0
        tick(w)
        oc.model_visibility.assert_awaited_once_with("deepseek", directory="/work")
        assert len(db.list_messages(thread)) == 1
        oc.model_visibility.return_value = "connected"
        w.request_check("s")
        tick(w)
        assert ws.alerted and "missing" not in ws.state
    assert db.get_mission_task_by_session("s")["status"] == "running"
    oc.send_prompt.assert_not_called()


@pytest.mark.parametrize(("payload", "expected"), [
    ({"all": []}, "provider missing"),
    ({"all": [{"id": "llamacpp", "models": {}}]}, "model missing"),
    ({"all": [{"id": "llamacpp", "models": {"x": {}}}], "connected": []}, "provider disconnected"),
    ({"all": [{"id": "llamacpp", "models": {"x": {}}}], "connected": ["llamacpp"]}, "connected"),
    ({"all": [{}]}, "unknown"),
    (None, "unknown"),
])
def test_project_model_visibility(payload, expected):
    from jarvis.server.opencode import OpenCodeClient

    def handler(request):
        assert request.method == "GET" and request.url.path == "/provider"
        assert request.url.params["directory"] == "/work"
        return httpx.Response(200 if payload else 503, json=payload)

    async def run():
        oc = OpenCodeClient("http://test")
        async with httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handler)
        ) as client:
            oc._get_client = lambda: client
            assert await oc.model_visibility("x", "/work") == expected

    asyncio.run(run())


@pytest.mark.parametrize("visibility", ["model missing", "provider missing", "provider disconnected"])
def test_route_failure_precedes_session_and_watch(fleet, tmp_path, monkeypatch, visibility):
    from jarvis.server.opencode import OpenCodeClient, OpenCodeError
    from jarvis.server.tools import coding

    start, _, db, thread = fleet
    w = start()
    oc = OpenCodeClient("http://test")
    oc.ensure_running = AsyncMock()
    oc.resolve_project_dir = Mock(return_value=str(tmp_path))
    oc.model_visibility = AsyncMock(return_value=visibility)
    oc.create_session = AsyncMock()
    oc.send_prompt = AsyncMock()
    monkeypatch.setattr(coding, "resolve_coding_model", lambda *a, **k: ("deepseek", "ALL"))
    with pytest.raises(OpenCodeError, match="No prompt sent"):
        asyncio.run(coding.open_coding_session(
            db, oc, {"project": "demo", "task": "test"},
            thread_id=thread, on_dispatched=w.mark_dispatched,
        ))
    oc.model_visibility.assert_awaited_once_with("deepseek", directory=str(tmp_path))
    oc.create_session.assert_not_called()
    oc.send_prompt.assert_not_called()
    assert not db.watches()


def test_report_does_not_link_empty_mission_id(fleet, capsys):
    import runpy
    from pathlib import Path

    start, _, db, _ = fleet
    w = start()
    for sid, mid in [("solo", ""), ("old", "mission")]:
        db.upsert_coding_session(
            opencode_session_id=sid, title="test", project_dir="", model_id="x", mission_id=mid
        )
        w.mark_dispatched(session_id=sid, project_dir="")
    db.upsert_coding_session(
        opencode_session_id="previous", title="test", project_dir="", model_id="x",
        mission_id=db.get_mission_task_by_session("s")["mission_id"], role="worker",
    )
    w.mark_dispatched(session_id="previous", project_dir="")
    report = runpy.run_path(str(Path(__file__).parents[1] / "bin/lai-agent-report"))["report"]
    with db._connect() as conn:
        report(conn)
    output = capsys.readouterr().out
    assert output.count("role-reassigned ·") == 1
    assert output.count("no-mission ·") == output.count("mission-only ·") == 1


@pytest.mark.parametrize("visibility", ["model missing", "unknown", "connected"])
def test_followup_route_check_before_replacing_watch(fleet, visibility):
    from jarvis.server.opencode import OpenCodeClient, OpenCodeError
    from jarvis.server.tools import coding

    start, _, db, thread = fleet
    w = start()
    db.upsert_coding_session(opencode_session_id="s", title="test", project_dir="/work", model_id="x")
    w.mark_dispatched(session_id="s", project_dir="/work", thread_id=thread)
    original = db.watches()[0]["attempt"]
    oc = OpenCodeClient("http://test")
    oc.ensure_running = AsyncMock()
    oc.list_questions = AsyncMock(return_value=[])
    oc.model_visibility = AsyncMock(return_value=visibility)
    oc.observe_session = AsyncMock(return_value={"messages": []})
    oc.send_prompt = AsyncMock(return_value={"accepted": True})
    send = coding.send_to_coding_session(
        db, oc, {"session_id": "s", "prompt": "test"}, on_dispatched=w.mark_dispatched
    )
    if visibility == "model missing":
        with pytest.raises(OpenCodeError, match="No prompt sent"):
            asyncio.run(send)
        assert db.watches()[0]["attempt"] == original
        oc.send_prompt.assert_not_called()
    else:
        asyncio.run(send)
        oc.send_prompt.assert_awaited_once()
    oc.model_visibility.assert_awaited_once_with("x", directory="/work")


def test_restart_rechecks_cached_missing_model(fleet):
    start, oc, db, thread = fleet
    w = start()
    w.mark_dispatched(session_id="s", project_dir="/work", thread_id=thread, model_id="x")
    w._active["s"].dispatched_at -= 3
    oc.get_session_detail.return_value = {"messages": [{"info": {"role": "user"}}]}
    oc.model_visibility.return_value = "model missing"
    tick(w)
    w._active["s"].progress -= 150
    tick(w)
    assert "model missing" in w._active["s"].state
    oc.model_visibility.return_value = "connected"
    restored = start()
    tick(restored)
    assert restored._active["s"].visibility == "connected"
    assert "missing" not in restored._active["s"].state
    assert restored._active["s"].alerted
    assert len(db.list_messages(thread)) == 1
    oc.send_prompt.assert_not_called()


@pytest.mark.parametrize("case", ["retire", "busy", "changes", "unknown", "input", "later", "linked"])
def test_reassigned_watch_only_retires_untouched_idle_attempt(fleet, case):
    start, oc, db, thread = fleet
    task = db.get_mission_task_by_session("s")
    w = start()
    for sid in ("old", "s"):
        db.upsert_coding_session(
            opencode_session_id=sid, title="test", project_dir="/work", model_id="x",
            mission_id=task["mission_id"], role=task["role"],
        )
    if case == "linked":
        db.update_mission_task(task["id"], opencode_session_id="old")
    w.mark_dispatched(session_id="old", project_dir="/work", thread_id=thread)
    ws = w._active["old"]
    ws.dispatched_at -= 400
    detail = {"messages": [{"info": {"role": "user"}}], "diffs_available": True, "diffs": []}
    detail["status"] = {"type": "idle"}
    oc.get_session_detail.return_value = detail
    tick(w)
    ws.progress -= 400
    ws.alerted = True
    if case == "busy":
        detail["status"] = {"type": "busy"}
    elif case == "changes":
        detail["diffs"] = [{"file": "a"}]
    elif case == "unknown":
        detail["diffs_available"] = False
    elif case == "input":
        detail["questions"] = [{"id": "q"}]
    elif case == "later":
        with db._connect() as conn:
            conn.execute("UPDATE coding_sessions SET created_at=?", (ws.progress - 2,))
            conn.execute("UPDATE coding_sessions SET created_at=? WHERE opencode_session_id='s'",
                         (ws.progress - 1,))
    tick(w)
    assert ("old" not in w._active) == (case == "retire")
    assert ("old" not in start()._active) == (case == "retire")
    assert db.get_coding_session("old")
    assert db.get_mission_task(task["id"])["status"] == "running"
    oc.send_prompt.assert_not_called()
    oc.abort_session.assert_not_called()


def test_identical_successful_command_cycle_alerts_then_recovers(fleet):
    start, oc, _, thread = fleet
    w = start()
    w.mark_dispatched(session_id="s", project_dir="/work", thread_id=thread)
    oc.get_all_statuses.return_value = {"s": {"type": "busy"}}
    calls = [
        {"type": "tool", "tool": "bash", "state": {
            "status": "completed", "input": {"command": str(i % 2), "description": str(i)}, "output": "x"
        }}
        for i in range(6)
    ]
    oc.get_session_detail.return_value = {"messages": [{"parts": calls}]}
    tick(w)
    assert w._active["s"].alerted and "identical results" in w._active["s"].state
    calls[-1]["state"]["output"] = "new"
    w.request_check("s")
    tick(w)
    assert not w._active["s"].alerted
    oc.abort_session.assert_not_called()
    oc.send_prompt.assert_not_called()


def test_activity_respects_prompt_boundary_and_hides_arguments():
    from jarvis.server.agent_activity import activity_summary

    read = {"type": "tool", "tool": "read", "state": {
        "status": "completed", "input": {"filePath": "private"}, "output": "secret",
    }}
    edit = {"type": "tool", "tool": "edit", "state": {"status": "completed"}}
    messages = [{"parts": [read] * 10}, {"info": {"role": "user"}}, {"parts": [read] * 5 + [edit]}]
    summary = activity_summary(messages)
    assert not summary["repeating_results"]
    assert summary["calls"] == 6 and summary["completed_edit_calls"] == 1
    assert summary["reused_inputs"] == 4
    assert "private" not in str(summary) and "secret" not in str(summary)


def test_inspector_counts_git_changes_and_commits(tmp_path):
    import runpy
    import subprocess
    from pathlib import Path

    inspect = runpy.run_path(str(Path(__file__).parents[1] / "host-setup/inspect-agent.py"))
    snapshot = inspect["git_summary"]

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(tmp_path), "-c", "user.name=Test", "-c", "user.email=test@example.org",
             "-c", "commit.gpgsign=false", *args], text=True,
        ).strip()

    assert snapshot(tmp_path, "")["tracked_changes"] == "unknown"
    git("init", "-q")
    git("commit", "--allow-empty", "-qm", "start")
    base = git("rev-parse", "HEAD")
    (tmp_path / "file").write_text("one")
    git("add", "file")
    git("commit", "-qm", "change")
    (tmp_path / "file").write_text("two")
    (tmp_path / "new").touch()
    assert snapshot(tmp_path, base) == {"tracked_changes": 1, "untracked": 1, "commits_since_base": 1}
