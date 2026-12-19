"""J.A.R.V.I.S. HUD FastAPI server: unified local loopback API + mobile PWA host."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import socket
import subprocess
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from jarvis.server.chat import stream_chat_turn
from jarvis.server.config import DEFAULT_USER_SETTINGS, ServerConfig, load_config
from jarvis.server.db import JarvisDB
from jarvis.server.media import MediaError, MediaManager
from jarvis.server.metrics import collect_swap_activity
from jarvis.server.missions import MissionError, MissionManager
from jarvis.server.opencode import OpenCodeClient, OpenCodeError, check_model_route
from jarvis.server.orchestrator import MissionOrchestrator
from jarvis.server.telemetry import TelemetryCollector, resolve_coding_model, resolve_unload_target
from jarvis.server.tools import ToolRuntime, coding
from jarvis.server.topology import build_topology
from jarvis.server.traffic import TrafficMonitor
from jarvis.server.turn_status import LiveTurn
from jarvis.server.voice import analyze_transcript, build_routing, synthesize_routed, transcribe_with_failover
from jarvis.server.watcher import CodingSessionWatcher
from jarvis.server.worktrees import WorktreeError
from lai import diag, host, paths, registry, stack
from lai.proxy import Proxy

AUTH_COOKIE = "jarvis_token"
# Mission states where no work is running; "Hide all finished" clears these from the chat.
FINISHED_MISSION_STATUSES = ("awaiting_user", "completed", "failed", "aborted")
logger = logging.getLogger("jarvis.server")


class EventHub:
    """In-memory pub/sub fan-out for settings updates and coding session notifications."""

    DROPPABLE = frozenset({"chat_turn_live"})

    def __init__(self) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        msg = {"type": event_type, "ts": time.time(), **payload}
        # Live reply snapshots are frequent and superseded by the next one: never let them
        # crowd out events that matter (messages, approvals) for a slow or paused client.
        droppable = event_type in self.DROPPABLE
        for q in list(self._subscribers):
            if q.full() or (droppable and q.qsize() >= q.maxsize // 2):
                continue
            q.put_nowait(msg)

    async def subscribe(self) -> AsyncIterator[str]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._subscribers.add(q)
        try:
            yield f"event: connected\ndata: {json.dumps({'ts': time.time()})}\n\n"
            while True:
                try:
                    item = await asyncio.wait_for(q.get(), timeout=20.0)
                    yield f"event: {item['type']}\ndata: {json.dumps(item)}\n\n"
                except TimeoutError:
                    yield ": ping\n\n"
        finally:
            self._subscribers.discard(q)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)


def _served_over_https(request: Request) -> bool:
    """Whether the browser reached us over HTTPS, so the auth cookie can be Secure.

    Tailscale serve terminates TLS and proxies plain HTTP to 127.0.0.1, so the
    scheme uvicorn sees is always http. The browser's own Origin (sent on the
    login POST) or X-Forwarded-Proto says what the user is actually on. The
    desktop shell loads http://127.0.0.1:3100, where a Secure cookie could not
    be stored, so it stays non-Secure there.
    """
    origin = request.headers.get("origin", "").lower()
    forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return origin.startswith("https://") or forwarded == "https" or request.url.scheme == "https"


def _load_or_create_secret(secret_file: Path) -> str:
    if secret_file.exists():
        existing = secret_file.read_text().strip()
        if existing:
            return existing
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    secret_file.parent.chmod(0o700)
    token = secrets.token_urlsafe(24)
    fd = os.open(secret_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(token + "\n")
    return token


# --- Pydantic request schemas -------------------------------------------------


class LoginRequest(BaseModel):
    token: str


class CreateThreadRequest(BaseModel):
    title: str = "New Session"
    model_id: str | None = None
    mode: str | None = None


class UpdateThreadRequest(BaseModel):
    title: str | None = None
    model_id: str | None = None
    mode: str | None = None


class ChatRequest(BaseModel):
    thread_id: str
    message: str
    model_id: str | None = None
    mode: str | None = None
    reasoning_effort: str | None = None
    confirm_before_action: bool | None = None
    images: list[str] = []
    enable_tools: bool = True
    spoken: bool = False
    # Re-run the thread's last user message (after a stopped or failed turn) instead of adding one.
    retry: bool = False
    # Tell J.A.R.V.I.S. that this approved action (in this thread) failed, instead of a message.
    follow_up_action_id: str | None = None


class CreateMemoryRequest(BaseModel):
    content: str
    category: str = "general"
    key: str = ""
    project: str = ""


class UpdateMemoryRequest(BaseModel):
    content: str | None = None
    category: str | None = None
    key: str | None = None
    project: str | None = None


class TTSRequest(BaseModel):
    text: str
    engine: str | None = None
    voice: str | None = None


class CreateCodingSessionRequest(BaseModel):
    project: str
    task: str
    model_id: str | None = None
    target: str | None = None
    title: str | None = None
    thread_id: str | None = None
    worktree: bool = False


class MergeWorktreeRequest(BaseModel):
    commit_uncommitted: bool = False
    commit_message: str | None = None
    cleanup: bool = True


class CleanupWorktreeRequest(BaseModel):
    delete_branch: bool = False
    force: bool = False


class CreateMissionRequest(BaseModel):
    project: str
    goal: str
    tasks: list[dict[str, Any]]
    title: str | None = None
    mode: str | None = None
    initial_note: str | None = None
    thread_id: str | None = None


class MissionNoteRequest(BaseModel):
    content: str
    author: str = "user"


class MergeMissionRequest(BaseModel):
    commit_uncommitted: bool = True
    cleanup: bool = True


class CodingMessageRequest(BaseModel):
    prompt: str
    model_id: str | None = None
    target: str | None = None


class PermissionReplyRequest(BaseModel):
    decision: str


class CreateCalendarEventRequest(BaseModel):
    title: str
    start_time: str
    end_time: str = ""
    all_day: bool = False
    location: str = ""
    notes: str = ""
    category: str = "general"


class UpdateCalendarEventRequest(BaseModel):
    title: str | None = None
    start_time: str | None = None
    end_time: str | None = None
    all_day: bool | None = None
    location: str | None = None
    notes: str | None = None
    category: str | None = None


class CreateTodoRequest(BaseModel):
    title: str
    notes: str = ""
    status: str = "open"
    priority: str = "normal"
    due_date: str = ""
    project: str = ""
    assignee: str = "user"
    auto_eligible: bool = False


class UpdateTodoRequest(BaseModel):
    title: str | None = None
    notes: str | None = None
    status: str | None = None
    priority: str | None = None
    due_date: str | None = None
    project: str | None = None
    assignee: str | None = None
    auto_eligible: bool | None = None
    coding_session_id: str | None = None


class GenerateMediaRequest(BaseModel):
    kind: str = "image"
    prompt: str
    model_id: str | None = None
    negative_prompt: str = ""
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    cfg_scale: float | None = None
    seed: int | None = None
    video_frames: int | None = None
    fps: int | None = None
    thread_id: str | None = None


def create_app(config: ServerConfig | None = None) -> FastAPI:
    cfg = config or load_config()
    db = JarvisDB(cfg.db_path)
    telemetry = TelemetryCollector(cfg.swap_base_url, jarvis_port=cfg.port)

    peer_cache: dict[str, Any] = {"at": 0.0, "peers": []}

    def _peer_urls() -> list[tuple[str, str]]:
        # The registry rarely changes; re-read it at most every 30 s, not on every poll.
        if time.monotonic() - peer_cache["at"] > 30:
            try:
                peers = registry.load(paths.registry_file()).peers
                peer_cache["peers"] = [(pm.key, pm.peer.url) for pm in peers]
            except Exception:
                logger.debug("traffic: registry load failed", exc_info=True)
            peer_cache["at"] = time.monotonic()
        return peer_cache["peers"]

    traffic = TrafficMonitor(cfg.swap_base_url, _peer_urls)
    voice_routing = build_routing(
        cfg.voice_peers,
        speaches_url=cfg.speaches_url,
        jarvis_tts_url=cfg.jarvis_tts_url,
        chatterbox_url=cfg.chatterbox_url,
    )
    opencode = OpenCodeClient(cfg.opencode_url, cfg.opencode_password_file)
    hub = EventHub()
    watcher = CodingSessionWatcher(
        config=cfg,
        db=db,
        opencode=opencode,
        telemetry=telemetry,
        publish=hub.publish,
    )
    db.mark_interrupted_media_jobs()
    media = MediaManager(
        config=cfg,
        db=db,
        telemetry=telemetry,
        publish=hub.publish,
    )
    missions = MissionManager(
        db=db,
        opencode=opencode,
        telemetry=telemetry,
        on_session_dispatched=watcher.mark_dispatched,
        publish=hub.publish,
    )
    tools_runtime = ToolRuntime(
        cfg,
        db,
        opencode,
        telemetry,
        on_session_dispatched=watcher.mark_dispatched,
        publish=hub.publish,
        media=media,
        missions=missions,
    )
    orchestrator = MissionOrchestrator(
        config=cfg,
        db=db,
        missions=missions,
        tools=tools_runtime,
        publish=hub.publish,
    )
    watcher.orchestrator = orchestrator
    watcher.traffic = traffic
    access_token = _load_or_create_secret(cfg.secret_file)

    _refresh_task: asyncio.Task[None] | None = None
    _active_chat_threads: set[str] = set()

    def _schedule_telemetry_refresh() -> None:
        nonlocal _refresh_task
        if _refresh_task is not None and not _refresh_task.done():
            return

        async def _run() -> None:
            try:
                snap = await asyncio.to_thread(telemetry.snapshot, include_services=True)
                hub.publish("telemetry", snap)
            except Exception:
                logger.exception("Telemetry refresh task failed")

        _refresh_task = asyncio.create_task(_run())

    async def _telemetry_broadcaster() -> None:
        tick = 0
        consecutive_errors = 0
        while True:
            if hub.subscriber_count > 0:
                try:
                    snap = await asyncio.to_thread(
                        telemetry.snapshot, include_services=(tick % 3 == 0),
                    )
                    hub.publish("telemetry", snap)
                    consecutive_errors = 0
                except Exception:
                    consecutive_errors += 1
                    if consecutive_errors == 1 or consecutive_errors % 10 == 0:
                        logger.exception(
                            "Telemetry broadcaster failed (consecutive=%d)",
                            consecutive_errors,
                        )
                tick += 1
            await asyncio.sleep(2.0)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        _schedule_telemetry_refresh()
        telemetry_task = asyncio.create_task(_telemetry_broadcaster())
        watcher_task = asyncio.create_task(watcher.run_forever())
        try:
            yield
        finally:
            telemetry_task.cancel()
            watcher_task.cancel()
            await watcher.shutdown()
            orchestrator.cancel_pending()
            if _refresh_task is not None and not _refresh_task.done():
                _refresh_task.cancel()
            await media.shutdown()
            await opencode.aclose()
            with suppress(asyncio.CancelledError):
                await telemetry_task
            with suppress(asyncio.CancelledError):
                await watcher_task
            if _refresh_task is not None:
                with suppress(asyncio.CancelledError):
                    await _refresh_task

    app = FastAPI(title="LAI J.A.R.V.I.S. HUD", version="0.1.0", lifespan=_lifespan)
    app.state.config = cfg
    app.state.db = db
    app.state.telemetry = telemetry
    app.state.opencode = opencode
    app.state.tools = tools_runtime
    app.state.watcher = watcher
    app.state.media = media
    app.state.missions = missions
    app.state.orchestrator = orchestrator
    app.state.hub = hub
    app.state.access_token = access_token

    def _is_authenticated(request: Request) -> bool:
        # Cookie or Authorization header only. A ?token= query parameter would
        # leave the secret in browser history, proxy logs and Referer headers.
        cookie_tok = request.cookies.get(AUTH_COOKIE)
        if cookie_tok and secrets.compare_digest(cookie_tok, access_token):
            return True
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            cand = auth_header[7:].strip()
            if cand and secrets.compare_digest(cand, access_token):
                return True
        return False

    @app.middleware("http")
    async def auth_middleware(request: Request, call_next):
        path = request.url.path
        if (
            not path.startswith("/api/")
            or path in ("/api/health", "/api/auth/login", "/api/auth/status", "/api/auth/logout")
        ):
            return await call_next(request)
        if not _is_authenticated(request):
            return JSONResponse({"detail": "Authentication required"}, status_code=401)
        return await call_next(request)

    # --- Auth & Health --------------------------------------------------------

    @app.get("/api/health")
    async def health(registry: bool = False) -> dict[str, Any]:
        result = {"ok": True, "service": "jarvis", "ts": time.time()}
        if registry:
            try:
                _, models = await asyncio.to_thread(telemetry.load_registry_models)
                result["registry_ok"] = bool(models)
            except Exception:
                # Public health response must never expose local paths or configuration.
                result["registry_ok"] = False
        return result

    @app.get("/api/auth/status")
    async def auth_status(request: Request) -> dict[str, Any]:
        return {"authenticated": _is_authenticated(request)}

    @app.post("/api/auth/login")
    async def auth_login(
        body: LoginRequest, request: Request, response: Response,
    ) -> dict[str, Any]:
        if not secrets.compare_digest(body.token.strip(), access_token):
            raise HTTPException(status_code=401, detail="Invalid access token")
        response.set_cookie(
            key=AUTH_COOKIE,
            value=access_token,
            httponly=True,
            samesite="lax",
            secure=_served_over_https(request),
            max_age=60 * 60 * 24 * 30,
        )
        return {"ok": True}

    @app.post("/api/auth/logout")
    async def auth_logout(response: Response) -> dict[str, Any]:
        response.delete_cookie(AUTH_COOKIE)
        return {"ok": True}

    # --- Settings -------------------------------------------------------------

    @app.get("/api/settings")
    async def get_settings() -> dict[str, Any]:
        return db.get_settings()

    @app.patch("/api/settings")
    async def patch_settings(patch: dict[str, Any]) -> dict[str, Any]:
        updated = db.update_settings(patch)
        hub.publish("settings_updated", {"settings": updated})
        return updated

    # --- Telemetry, Models & Stack --------------------------------------------

    @app.get("/api/models")
    async def list_models() -> dict[str, Any]:
        cards, models = telemetry.load_registry_models()
        snap = await asyncio.to_thread(telemetry.snapshot, include_services=False)
        return {
            "cards": cards,
            "models": models,
            "loaded": snap["loaded_models"],
        }

    @app.post("/api/models/{model_id:path}/load")
    async def load_model(model_id: str) -> dict[str, Any]:
        proxy = Proxy(cfg.swap_base_url)
        _, reg_models = telemetry.load_registry_models()
        entry = next((m for m in reg_models if m["id"] == model_id), None)
        started = time.monotonic()
        if entry and entry.get("engine") == "sd.cpp":
            resp = await asyncio.to_thread(proxy.upstream, model_id, "/", timeout=600)
        else:
            resp = await asyncio.to_thread(
                proxy.chat, model_id, [{"role": "user", "content": "hi"}], max_tokens=1, timeout=600,
            )
        elapsed = time.monotonic() - started
        if not resp.ok:
            detail = f"HTTP {resp.status}: {resp.text[:300]}"
            diag.record_event(
                "model_load_fail",
                model_id,
                ok=False,
                duration_s=elapsed,
                summary=detail,
                memory_mib=host.memory_snapshot(),
            )
            raise HTTPException(status_code=502, detail=detail)
        diag.record_event(
            "model_load_ok",
            model_id,
            ok=True,
            duration_s=elapsed,
            summary="loaded",
            memory_mib=host.memory_snapshot(),
        )
        snap = await asyncio.to_thread(telemetry.snapshot, include_services=True)
        hub.publish("telemetry", snap)
        return {"ok": True, "model_id": model_id}

    @app.post("/api/models/unload")
    async def unload_models(model_id: str | None = None) -> dict[str, Any]:
        _, reg_models = telemetry.load_registry_models()
        proxy_url, proxy_mid = resolve_unload_target(cfg.swap_base_url, reg_models, model_id)
        proxy = Proxy(proxy_url)
        resp = await asyncio.to_thread(proxy.unload, proxy_mid)
        if resp.status not in (200, 204):
            detail = f"HTTP {resp.status}: {resp.text[:300]}"
            diag.record_event("model_unload", model_id or "all", ok=False, summary=detail)
            raise HTTPException(status_code=502, detail=detail)
        diag.record_event("model_unload", model_id or "all", ok=True, summary="unloaded")
        snap = await asyncio.to_thread(telemetry.snapshot, include_services=True)
        hub.publish("telemetry", snap)
        return {"ok": True, "unloaded": model_id or "all"}

    @app.get("/api/telemetry")
    async def get_telemetry(fresh: bool = False) -> dict[str, Any]:
        if fresh:
            return await asyncio.to_thread(telemetry.snapshot, include_services=True)
        snap = await asyncio.to_thread(telemetry.snapshot, include_services=False)
        if not telemetry.has_cached_services():
            _schedule_telemetry_refresh()
        return snap

    @app.get("/api/topology")
    async def get_topology() -> dict[str, Any]:
        snap = await asyncio.to_thread(telemetry.snapshot, include_services=False)
        if not telemetry.has_cached_services():
            _schedule_telemetry_refresh()
        _, models = telemetry.load_registry_models()
        jarvis_model = str(db.get_settings().get("default_model") or "")
        return build_topology(snap, models, hostname=socket.gethostname(), jarvis_model=jarvis_model)

    @app.get("/api/coordinator/turns")
    async def get_coordinator_turns() -> dict[str, Any]:
        """Background coordinator turns queued or running (also pushed as `coordinator_turns`)."""
        return {"turns": orchestrator.active_turns()}

    @app.get("/api/topology/traffic")
    async def get_topology_traffic() -> dict[str, Any]:
        return await asyncio.to_thread(traffic.get)

    @app.get("/api/swap/activity")
    async def get_swap_activity(limit: int = 200, model: str | None = None) -> dict[str, Any]:
        bounded = max(1, min(limit, 500))
        return await asyncio.to_thread(
            collect_swap_activity, cfg.swap_base_url, db, limit=bounded, model_filter=model,
        )

    def _collect_diagnostics(
        since: str = "2h", limit: int = 50, failures: bool = False, target: str | None = None,
    ) -> dict[str, Any]:
        from types import SimpleNamespace

        from lai.host import Host

        try:
            since_s = diag.parse_since(since) if since else None
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        reg = registry.load(paths.registry_file())
        diag_app = SimpleNamespace(
            registry=reg,
            host=Host(reg.settings, paths.ENV_WRAPPER),
            proxy=Proxy(cfg.swap_base_url),
            gen_dir=paths.GEN_DIR,
        )
        return diag.collect_bundle(
            diag_app,
            since_s=since_s,
            limit=max(1, min(limit, 200)),
            target=target or None,
            failures_only=failures,
        )

    @app.get("/api/diagnostics")
    async def get_diagnostics(
        since: str = "2h", limit: int = 50, failures: bool = False, target: str | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(_collect_diagnostics, since, limit, failures, target)

    @app.get("/api/diagnostics/markdown")
    async def get_diagnostics_markdown(
        since: str = "2h", limit: int = 50, failures: bool = False, target: str | None = None,
    ) -> dict[str, Any]:
        bundle = await asyncio.to_thread(_collect_diagnostics, since, limit, failures, target)
        return {"generated_at": bundle["generated_at"], "markdown": diag.format_markdown(bundle)}

    @app.get("/api/logs/snapshot")
    async def get_logs_snapshot(source: str = "all", lines: int = 120) -> dict[str, Any]:
        bounded = max(10, min(lines, 500))
        systemd_sources = {
            "jarvis": "lai-jarvis",
            "opencode": "lai-opencode",
            "mcpo": "lai-mcpo",
        }
        compose_sources = {"searxng", "open-webui", "speaches", "jarvis-tts"}
        valid_sources = {"all", "events", "llama-swap", *systemd_sources, *compose_sources}
        if source not in valid_sources:
            raise HTTPException(
                status_code=400,
                detail=f"unknown log source {source!r}; valid: {', '.join(sorted(valid_sources))}",
            )

        def _fetch_one(name: str, limit: int) -> list[str]:
            if name == "events":
                evs = diag.read_events(limit=limit)
                if not evs:
                    return ["(no events recorded yet in ~/.local/state/lai/events.jsonl)"]
                out = []
                for ev in evs:
                    st = "ok" if ev.get("ok", True) else "FAIL"
                    dur = f" ({ev['duration_s']}s)" if ev.get("duration_s") is not None else ""
                    summary = f" — {ev['summary']}" if ev.get("summary") else ""
                    out.append(
                        f"[{ev.get('at', '')}] [{st}] {ev.get('kind')} {ev.get('target')}{dur}{summary}"
                    )
                return out
            if name == "llama-swap":
                try:
                    snap = Proxy(cfg.swap_base_url).request("/logs", timeout=5)
                    if snap.ok and snap.text:
                        return [diag.scrub_text(ln) for ln in snap.text.splitlines()[-limit:] if ln.strip()]
                    return [f"[llama-swap /logs returned HTTP {snap.status}]"]
                except Exception as exc:
                    return [f"[llama-swap offline: {diag.scrub_text(str(exc))}]"]
            if name in systemd_sources:
                unit = systemd_sources[name]
                try:
                    proc = subprocess.run(
                        [
                            "journalctl", "--user", "-u", unit,
                            "-n", str(limit), "--no-pager", "-o", "short-iso",
                        ],
                        capture_output=True, text=True, timeout=5, check=False,
                    )
                    if proc.returncode == 0 and proc.stdout.strip():
                        return [diag.scrub_text(ln) for ln in proc.stdout.splitlines()[-limit:]]
                    return [f"[{unit}: {(proc.stderr or 'no log lines').strip()}]"]
                except (OSError, subprocess.SubprocessError) as exc:
                    return [f"[{unit} unavailable: {diag.scrub_text(str(exc))}]"]
            if name in compose_sources:
                if not paths.COMPOSE_FILE.exists():
                    return [f"[compose file missing: {paths.COMPOSE_FILE}]"]
                try:
                    env = stack.compose_env(paths.OPEN_WEBUI_SECRET_FILE)
                    proc = subprocess.run(
                        [
                            "docker", "compose", "-f", str(paths.COMPOSE_FILE),
                            "logs", "--no-color", "--tail", str(limit), name,
                        ],
                        env=env, capture_output=True, text=True, timeout=8, check=False,
                    )
                    text = proc.stdout or proc.stderr
                    if text.strip():
                        return [diag.scrub_text(ln) for ln in text.splitlines()[-limit:]]
                    return [f"[{name}: no log lines]"]
                except (OSError, subprocess.SubprocessError) as exc:
                    return [f"[{name} unavailable: {diag.scrub_text(str(exc))}]"]
            return []

        def _collect() -> dict[str, Any]:
            from datetime import UTC, datetime

            if source == "all":
                per = max(15, min(60, bounded // 2))
                order = ["events", "llama-swap", "jarvis", "opencode", "mcpo", *sorted(compose_sources)]
                sections: list[str] = []
                for name in order:
                    chunk = _fetch_one(name, per)
                    sections.append(f"===== {name} =====")
                    sections.extend(chunk)
                    sections.append("")
                out_lines = sections
            else:
                out_lines = _fetch_one(source, bounded)
            return {
                "source": source,
                "lines": out_lines,
                "text": "\n".join(out_lines).rstrip(),
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            }

        return await asyncio.to_thread(_collect)

    @app.get("/api/logs/stream")
    async def stream_logs(request: Request) -> StreamingResponse:
        async def gen() -> AsyncIterator[str]:
            try:
                async with httpx.AsyncClient(base_url=cfg.swap_base_url, timeout=10.0) as client:
                    snap = await client.get("/logs")
                    if snap.status_code == 200 and snap.text:
                        tail = snap.text.splitlines()[-80:]
                        for line in tail:
                            if line.strip():
                                yield f"event: log\ndata: {json.dumps({'line': line})}\n\n"
                    else:
                        msg = f"[llama-swap /logs returned HTTP {snap.status_code}]"
                        yield f"event: log\ndata: {json.dumps({'line': msg})}\n\n"
            except httpx.HTTPError as exc:
                yield f"event: log\ndata: {json.dumps({'line': f'[llama-swap offline: {exc}]'})}\n\n"
                return

            try:
                async with (
                    httpx.AsyncClient(base_url=cfg.swap_base_url, timeout=None) as client,
                    client.stream("GET", "/logs/stream") as resp,
                ):
                    async for raw_line in resp.aiter_lines():
                        if await request.is_disconnected():
                            break
                        line = raw_line[5:].strip() if raw_line.startswith("data:") else raw_line
                        if line:
                            yield f"event: log\ndata: {json.dumps({'line': line})}\n\n"
            except httpx.HTTPError as exc:
                yield f"event: error\ndata: {json.dumps({'message': str(exc)})}\n\n"

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/stack/service/{name}/{action}")
    async def control_service(name: str, action: str) -> dict[str, Any]:
        if action not in ("start", "stop", "restart"):
            raise HTTPException(status_code=400, detail="action must be start, stop, or restart")
        unit_map = {
            "llama-swap": "llama-swap",
            "opencode": "lai-opencode",
            "mcpo": "lai-mcpo",
        }
        compose_services = {"searxng", "open-webui", "speaches", "jarvis-tts"}

        async def _push_refresh() -> None:
            await asyncio.sleep(0.5)
            snap = await asyncio.to_thread(telemetry.snapshot, include_services=True)
            hub.publish("telemetry", snap)

        if name in unit_map:
            proc = await asyncio.to_thread(
                subprocess.run,
                ["systemctl", "--user", action, unit_map[name]],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                msg = proc.stderr.strip() or f"systemctl {action} failed"
                diag.record_event(
                    "service_action", name, ok=False, summary=f"{action}: {msg}", log_tail=proc.stderr,
                )
                raise HTTPException(status_code=500, detail=msg)
            diag.record_event("service_action", name, ok=True, summary=action)
            await _push_refresh()
            return {"ok": True, "service": name, "action": action}

        if name in compose_services:
            cmd = ["up", "-d", name] if action == "start" else [action, name]
            await asyncio.to_thread(stack.compose_run, paths.COMPOSE_FILE, paths.OPEN_WEBUI_SECRET_FILE, cmd)
            await _push_refresh()
            return {"ok": True, "service": name, "action": action}

        if name == "chatterbox":
            cmd = (
                ["--profile", "chatterbox", "up", "-d", "jarvis-chatterbox"]
                if action == "start"
                else ["--profile", "chatterbox", action, "jarvis-chatterbox"]
            )
            await asyncio.to_thread(stack.compose_run, paths.COMPOSE_FILE, paths.OPEN_WEBUI_SECRET_FILE, cmd)
            await _push_refresh()
            return {"ok": True, "service": name, "action": action}

        if name == "ldr":
            if action == "start":
                if not os.access(paths.LDR_SCRIPT, os.X_OK):
                    raise HTTPException(status_code=404, detail="bin/ldr not found")
                subprocess.Popen(
                    [str(paths.LDR_SCRIPT)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            elif action == "stop":
                await asyncio.to_thread(
                    subprocess.run,
                    ["pkill", "-f", "local_deep_research"],
                    capture_output=True,
                    check=False,
                )
            await _push_refresh()
            return {"ok": True, "service": "ldr", "action": action}

        raise HTTPException(status_code=400, detail=f"Unsupported service/action: {name}/{action}")

    # --- Threads & Streaming Chat ---------------------------------------------

    @app.get("/api/threads")
    async def list_threads() -> list[dict[str, Any]]:
        return db.list_threads()

    @app.post("/api/threads")
    async def create_thread(body: CreateThreadRequest) -> dict[str, Any]:
        created = db.create_thread(title=body.title, model_id=body.model_id, mode=body.mode)
        hub.publish("thread_created", {"thread": created})
        return created

    @app.patch("/api/threads/{thread_id}")
    async def update_thread(thread_id: str, body: UpdateThreadRequest) -> dict[str, Any]:
        updated = db.update_thread(thread_id, title=body.title, model_id=body.model_id, mode=body.mode)
        if not updated:
            raise HTTPException(status_code=404, detail="Thread not found")
        hub.publish("thread_updated", updated)
        return updated

    @app.delete("/api/threads/{thread_id}")
    async def delete_thread(thread_id: str) -> dict[str, Any]:
        if not db.delete_thread(thread_id):
            raise HTTPException(status_code=404, detail="Thread not found")
        hub.publish("thread_deleted", {"id": thread_id})
        return {"ok": True}

    @app.get("/api/threads/{thread_id}/messages")
    async def list_messages(thread_id: str) -> list[dict[str, Any]]:
        if not db.get_thread(thread_id):
            raise HTTPException(status_code=404, detail="Thread not found")
        return db.list_messages(thread_id)

    # A chat turn runs to completion on the server even if the client goes away (a phone
    # switching apps drops the connection). Only an explicit stop ends it early.
    _turn_stops: dict[str, asyncio.Event] = {}
    _turn_tasks: set[asyncio.Task[None]] = set()
    # Live view of each running turn, broadcast as `chat_turn_live` to every device.
    _live_turns: dict[str, LiveTurn] = {}
    live_every_s = 0.4

    @app.post("/api/chat")
    async def chat_stream(body: ChatRequest, request: Request) -> StreamingResponse:
        if body.thread_id in _active_chat_threads:
            raise HTTPException(
                status_code=409,
                detail="A response is already streaming in this thread. Wait for it or click Stop.",
            )
        _active_chat_threads.add(body.thread_id)
        stop = asyncio.Event()
        _turn_stops[body.thread_id] = stop
        queue: asyncio.Queue[str | None] = asyncio.Queue()
        listener = {"gone": False}

        async def _should_stop() -> bool:
            return stop.is_set()

        live = LiveTurn(body.thread_id, time.time())
        _live_turns[body.thread_id] = live

        async def _run_turn() -> None:
            hub.publish("chat_turn_started", {"thread_id": body.thread_id})
            last_live = 0.0
            try:
                async for chunk in stream_chat_turn(
                    config=cfg,
                    db=db,
                    tools_runtime=tools_runtime,
                    telemetry=telemetry,
                    thread_id=body.thread_id,
                    user_text=body.message,
                    model_id=body.model_id,
                    mode=body.mode,
                    reasoning_effort=body.reasoning_effort,
                    confirm_before_action=body.confirm_before_action,
                    images=body.images,
                    enable_tools=body.enable_tools,
                    spoken=body.spoken,
                    retry=body.retry,
                    follow_up_action_id=body.follow_up_action_id,
                    publish=hub.publish,
                    is_disconnected=_should_stop,
                ):
                    if not listener["gone"]:
                        queue.put_nowait(chunk)
                    if live.apply(chunk):
                        now = time.monotonic()
                        if now - last_live >= live_every_s:
                            last_live = now
                            hub.publish("chat_turn_live", live.snapshot())
            except Exception:
                logger.exception("Chat turn failed on thread %s", body.thread_id)
            finally:
                _active_chat_threads.discard(body.thread_id)
                if _turn_stops.get(body.thread_id) is stop:
                    _turn_stops.pop(body.thread_id, None)
                if _live_turns.get(body.thread_id) is live:
                    _live_turns.pop(body.thread_id, None)
                queue.put_nowait(None)
                hub.publish("chat_turn_finished", {"thread_id": body.thread_id})

        task = asyncio.create_task(_run_turn(), name=f"chat-{body.thread_id}")
        _turn_tasks.add(task)
        task.add_done_callback(_turn_tasks.discard)

        async def _relay() -> AsyncIterator[str]:
            try:
                while True:
                    chunk = await queue.get()
                    if chunk is None:
                        return
                    yield chunk
            finally:
                # The client left: the turn carries on, its reply is saved and published.
                listener["gone"] = True

        return StreamingResponse(
            _relay(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/chat/stop")
    async def stop_chat(body: dict[str, Any]) -> dict[str, Any]:
        """Stop the turn running in a thread (the Stop button; leaving the page does not stop it)."""
        stop = _turn_stops.get(str(body.get("thread_id") or ""))
        if stop is None:
            return {"ok": False, "running": False}
        stop.set()
        return {"ok": True, "running": True}

    @app.get("/api/chat/live/{thread_id}")
    async def live_chat(thread_id: str) -> dict[str, Any]:
        """What the running turn in a thread has produced so far (null if none is running)."""
        live = _live_turns.get(thread_id)
        return {"live": live.snapshot() if live else None}

    @app.get("/api/chat/active")
    async def active_chats() -> dict[str, Any]:
        """Threads with a turn running now (e.g. one this device lost the connection to)."""
        return {"thread_ids": sorted(_active_chat_threads)}

    # --- Long-Term Memories ---------------------------------------------------

    @app.get("/api/memories")
    async def api_list_memories(
        category: str | None = None,
        project: str | None = None,
        q: str | None = None,
    ) -> list[dict[str, Any]]:
        return db.list_memories(category=category, project=project, query=q)

    @app.post("/api/memories")
    async def api_create_memory(body: CreateMemoryRequest) -> dict[str, Any]:
        if not body.content.strip():
            raise HTTPException(status_code=400, detail="content is required")
        created = db.upsert_memory(
            content=body.content,
            category=body.category,
            key=body.key,
            project=body.project,
            source="user",
        )
        hub.publish("memories_updated", {"action": "saved", "memory": created})
        return created

    @app.patch("/api/memories/{memory_id}")
    async def api_update_memory(memory_id: str, body: UpdateMemoryRequest) -> dict[str, Any]:
        existing = db.get_memory(memory_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Memory not found")
        updated = db.upsert_memory(
            memory_id=memory_id,
            content=body.content if body.content is not None else str(existing["content"]),
            category=body.category if body.category is not None else str(existing["category"]),
            key=body.key if body.key is not None else str(existing["key"]),
            project=body.project if body.project is not None else str(existing["project"]),
            source=str(existing.get("source") or "user"),
        )
        hub.publish("memories_updated", {"action": "updated", "memory": updated})
        return updated

    @app.delete("/api/memories/{memory_id}")
    async def api_delete_memory(memory_id: str) -> dict[str, Any]:
        if not db.delete_memory(memory_id):
            raise HTTPException(status_code=404, detail="Memory not found")
        hub.publish("memories_updated", {"action": "deleted", "id": memory_id})
        return {"ok": True}

    # --- Pending Action Confirmations (Always Confirm / Plan Proposals) -------

    @app.get("/api/actions/pending")
    async def list_pending_actions(
        thread_id: str | None = None,
        status: str | None = "pending",
    ) -> list[dict[str, Any]]:
        return db.list_pending_actions(thread_id=thread_id, status=status)

    @app.post("/api/actions/{action_id}/approve")
    async def approve_pending_action(action_id: str) -> dict[str, Any]:
        action = db.claim_pending_action(action_id, new_status="approved")
        if not action:
            existing = db.get_pending_action(action_id)
            if not existing:
                raise HTTPException(status_code=404, detail="Pending action not found")
            raise HTTPException(
                status_code=409,
                detail=f"Action is already {existing['status']}",
            )
        try:
            result = await tools_runtime.execute(
                str(action["tool_name"]),
                dict(action.get("arguments") or {}),
                thread_id=action.get("thread_id"),
            )
        except Exception as exc:
            logger.exception("Unexpected error approving pending action %s", action_id)
            result = {"ok": False, "error": f"Internal error ({type(exc).__name__}): {exc}"}
        ui_event = result.pop("_ui_event", None) if isinstance(result, dict) else None
        failed = isinstance(result, dict) and bool(result.get("error")) and not result.get("ok")
        final_status = "failed" if failed else "executed"
        updated = db.update_pending_action(
            action_id,
            status=final_status,
            result=result if isinstance(result, dict) else {"value": result},
            error=str(result.get("error") or "") if failed and isinstance(result, dict) else "",
        )
        if updated:
            hub.publish("action_updated", {"action": updated})
        if ui_event and isinstance(ui_event, dict) and ui_event.get("type"):
            hub.publish(str(ui_event["type"]), ui_event)
        tid = action.get("thread_id")
        if tid and db.get_thread(tid):
            note = (
                f"Action failed ({action['summary']}): {result.get('error')}"
                if failed and isinstance(result, dict)
                else f"Approved and executed: {action['summary']}."
            )
            msg = db.add_message(
                tid,
                "assistant",
                note,
                tool_calls=[{
                    "id": f"approved_{action_id}",
                    "name": action["tool_name"],
                    "arguments": action.get("arguments") or {},
                    "result": result,
                }],
                meta={
                    "proactive": True,
                    "kind": "action_executed",
                    "action_id": action_id,
                    "session_id": result.get("session_id") if isinstance(result, dict) else None,
                },
            )
            hub.publish("message_added", {"thread_id": tid, "message": msg})
        # The HUD follows a failure up with a chat turn (follow_up_action_id) so he hears of it.
        return {"ok": not failed, "action": updated, "result": result, "follow_up": failed}

    @app.post("/api/actions/{action_id}/reject")
    async def reject_pending_action(action_id: str) -> dict[str, Any]:
        updated = db.claim_pending_action(action_id, new_status="rejected")
        if not updated:
            existing = db.get_pending_action(action_id)
            if not existing:
                raise HTTPException(status_code=404, detail="Pending action not found")
            raise HTTPException(
                status_code=409,
                detail=f"Action is already {existing['status']}",
            )
        hub.publish("action_updated", {"action": updated})
        return {"ok": True, "action": updated}

    # --- Voice (STT & TTS) & Live Events --------------------------------------

    @app.post("/api/voice/stt")
    async def voice_stt(
        file: UploadFile = File(...),  # noqa: B008
        model: str | None = Form(None),
    ) -> dict[str, Any]:
        raw = await file.read()
        if not raw:
            return {"text": "", "suspicious": False, "elapsed_ms": 0}
        settings = db.get_settings()
        chosen_model = (model or "").strip() or str(
            settings.get("stt_model") or DEFAULT_USER_SETTINGS["stt_model"],
        )
        t0 = time.monotonic()
        try:
            raw_text, node, used_model = await transcribe_with_failover(
                voice_routing.speaches,
                raw,
                filename=file.filename or "audio.wav",
                content_type=file.content_type or "audio/wav",
                model=chosen_model,
            )
            text, suspicious = analyze_transcript(raw_text)
            elapsed_ms = round((time.monotonic() - t0) * 1000)
            return {
                "text": text,
                "suspicious": suspicious,
                "model": used_model,
                "node": node,
                "elapsed_ms": elapsed_ms,
            }
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Speaches STT failed: {exc}") from exc

    @app.post("/api/voice/tts")
    async def voice_tts(body: TTSRequest) -> Response:
        settings = db.get_settings()
        engine = body.engine or str(settings.get("tts_engine", "jarvis"))
        voice = body.voice or str(settings.get("tts_voice", "jarvis"))
        try:
            audio, content_type, node = await synthesize_routed(
                text=body.text, engine=engine, voice=voice, routing=voice_routing,
            )
            return Response(content=audio, media_type=content_type, headers={"X-Voice-Node": node})
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"TTS failed: {exc}") from exc

    @app.get("/api/events/stream")
    async def events_stream() -> StreamingResponse:
        return StreamingResponse(
            hub.subscribe(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # --- Local Calendar & TODOs (Shared Human + J.A.R.V.I.S.) -----------------

    @app.get("/api/calendar")
    async def api_list_calendar(
        start: str | None = None,
        end: str | None = None,
        q: str | None = None,
    ) -> list[dict[str, Any]]:
        return db.list_calendar_events(start=start, end=end, query=q)

    @app.post("/api/calendar")
    async def api_create_calendar(body: CreateCalendarEventRequest) -> dict[str, Any]:
        if not body.title.strip() or not body.start_time.strip():
            raise HTTPException(status_code=400, detail="title and start_time are required")
        created = db.create_calendar_event(
            title=body.title,
            start_time=body.start_time,
            end_time=body.end_time,
            all_day=body.all_day,
            location=body.location,
            notes=body.notes,
            category=body.category,
        )
        hub.publish("calendar_updated", {"action": "created", "event": created})
        return created

    @app.patch("/api/calendar/{event_id}")
    async def api_update_calendar(event_id: str, body: UpdateCalendarEventRequest) -> dict[str, Any]:
        updated = db.update_calendar_event(event_id, body.model_dump(exclude_none=True))
        if not updated:
            raise HTTPException(status_code=404, detail="Calendar event not found")
        hub.publish("calendar_updated", {"action": "updated", "event": updated})
        return updated

    @app.delete("/api/calendar/{event_id}")
    async def api_delete_calendar(event_id: str) -> dict[str, Any]:
        if not db.delete_calendar_event(event_id):
            raise HTTPException(status_code=404, detail="Calendar event not found")
        hub.publish("calendar_updated", {"action": "deleted", "id": event_id})
        return {"ok": True}

    @app.get("/api/todos")
    async def api_list_todos(
        status: str | None = None,
        assignee: str | None = None,
        project: str | None = None,
        include_done: bool = True,
    ) -> list[dict[str, Any]]:
        return db.list_todos(
            status=status,
            assignee=assignee,
            project=project,
            include_done=include_done,
        )

    @app.post("/api/todos")
    async def api_create_todo(body: CreateTodoRequest) -> dict[str, Any]:
        if not body.title.strip():
            raise HTTPException(status_code=400, detail="title is required")
        created = db.create_todo(
            title=body.title,
            notes=body.notes,
            status=body.status,
            priority=body.priority,
            due_date=body.due_date,
            project=body.project,
            assignee=body.assignee,
            auto_eligible=body.auto_eligible,
        )
        hub.publish("todos_updated", {"action": "created", "todo": created})
        return created

    @app.patch("/api/todos/{todo_id}")
    async def api_update_todo(todo_id: str, body: UpdateTodoRequest) -> dict[str, Any]:
        updated = db.update_todo(todo_id, body.model_dump(exclude_none=True))
        if not updated:
            raise HTTPException(status_code=404, detail="TODO not found")
        hub.publish("todos_updated", {"action": "updated", "todo": updated})
        return updated

    @app.delete("/api/todos/{todo_id}")
    async def api_delete_todo(todo_id: str) -> dict[str, Any]:
        if not db.delete_todo(todo_id):
            raise HTTPException(status_code=404, detail="TODO not found")
        hub.publish("todos_updated", {"action": "deleted", "id": todo_id})
        return {"ok": True}

    # --- Shared Human + JARVIS OpenCode Coding Sessions -----------------------

    @app.get("/api/coding/projects")
    async def coding_projects() -> dict[str, Any]:
        settings = db.get_settings()
        root = str(settings["projects_root"])
        return {"projects_root": root, "projects": opencode.list_projects(root)}

    @app.get("/api/supervision")
    async def supervision():
        return watcher.snapshot()

    @app.post("/api/supervision/{sid}/check")
    async def check_agent(sid: str):
        if not watcher.request_check(sid):
            raise HTTPException(status_code=404, detail="No active watch")
        return {"ok": True}

    @app.get("/api/coding/sessions")
    async def coding_list_sessions() -> dict[str, Any]:
        tracked = db.list_coding_sessions(limit=-1)
        watches = watcher.snapshot()["sessions"]
        tracked = [t for i,t in enumerate(tracked) if i < 50 or t["opencode_session_id"] in watches]
        up = await opencode.healthy()
        if not up:
            for t in tracked:
                t["id"] = t["opencode_session_id"]
                t["status"] = {"type": "unknown"}
                t["watch"] = watches.get(t["id"])
            return {"opencode_up": False, "sessions": tracked, "permissions": []}
        dirs = [str(r["project_dir"]) for r in tracked if r.get("project_dir")]
        statuses = await opencode.get_all_statuses(dirs)
        live = await opencode.list_all_sessions(dirs)
        permissions = await opencode.list_all_permissions(dirs)

        by_id: dict[str, dict[str, Any]] = {}
        for t in tracked:
            sid = t["opencode_session_id"]
            by_id[sid] = {
                "id": sid,
                "watch": watches.get(sid),
                "title": t["title"],
                "project_dir": t["project_dir"],
                "repo_dir": t.get("repo_dir") or "",
                "worktree_dir": t.get("worktree_dir") or "",
                "branch_name": t.get("branch_name") or "",
                "base_commit": t.get("base_commit") or "",
                "target": t.get("target") or "",
                "mission_id": t.get("mission_id") or "",
                "role": t.get("role") or "",
                "hidden_at": t.get("hidden_at"),
                "model_id": t["model_id"],
                "thread_id": t["thread_id"],
                "updated_at": t["updated_at"],
                "status": statuses.get(sid, {"type": "idle"}),
                "tracked": True,
                "local_url": opencode.external_session_url(sid, use_tailscale=False),
                "tailscale_url": opencode.external_session_url(sid, use_tailscale=True),
            }
        for s in live:
            sid = str(s.get("id") or "")
            if not sid:
                continue
            if sid in by_id:
                by_id[sid]["title"] = s.get("title") or by_id[sid]["title"]
                by_id[sid]["status"] = statuses.get(sid, by_id[sid]["status"])
            else:
                by_id[sid] = {
                    "id": sid,
                    "title": s.get("title") or sid,
                    "project_dir": s.get("directory") or "",
                    "model_id": "",
                    "thread_id": None,
                    "updated_at": (s.get("time") or {}).get("updated", 0) / 1000.0,
                    "status": statuses.get(sid, {"type": "idle"}),
                    "tracked": False,
                    "local_url": opencode.external_session_url(sid, use_tailscale=False),
                    "tailscale_url": opencode.external_session_url(sid, use_tailscale=True),
                }

        sessions = sorted(by_id.values(), key=lambda item: item.get("updated_at") or 0, reverse=True)
        return {"opencode_up": True, "sessions": sessions, "permissions": permissions}

    @app.post("/api/coding/sessions")
    async def coding_create_session(body: CreateCodingSessionRequest) -> dict[str, Any]:
        result = await tools_runtime.execute(
            "open_coding_session",
            {
                "project": body.project,
                "task": body.task,
                "model": body.model_id,
                "target": body.target,
                "title": body.title,
                "worktree": body.worktree,
            },
            thread_id=body.thread_id,
        )
        if "error" in result:
            raise HTTPException(status_code=502, detail=result["error"])
        result.pop("_ui_event", None)
        hub.publish("coding_session_opened", {"session": result})
        return result

    @app.get("/api/coding/sessions/{session_id}")
    async def coding_get_session(session_id: str) -> dict[str, Any]:
        tracked = db.get_coding_session(session_id)
        directory = tracked["project_dir"] if tracked else None
        try:
            detail = await opencode.get_session_detail(session_id, directory=directory)
        except (OpenCodeError, httpx.HTTPError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {
            "id": session_id,
            "tracked": tracked,
            "local_url": opencode.external_session_url(session_id, use_tailscale=False),
            "tailscale_url": opencode.external_session_url(session_id, use_tailscale=True),
            **detail,
        }

    @app.post("/api/coding/sessions/{session_id}/message")
    async def coding_send_message(session_id: str, body: CodingMessageRequest) -> dict[str, Any]:
        tracked = db.get_coding_session(session_id)
        directory = tracked["project_dir"] if tracked else None
        if body.model_id or body.target:
            _, reg_models = telemetry.load_registry_models()
            try:
                model_id, _ = resolve_coding_model(
                    db.get_settings(), reg_models, model=body.model_id, target=body.target,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            model_id = tracked["model_id"] if tracked else None
        try:
            await opencode.ensure_running()
            await check_model_route(opencode, model_id, directory)
            detail = await opencode.observe_session(session_id, directory=directory)
            messages = detail["messages"]
            accepted = watcher.mark_dispatched(
                session_id=session_id,
                project_dir=directory or "",
                thread_id=tracked.get("thread_id") if tracked else None,
                title=str((tracked or {}).get("title") or session_id),
                model_id=str(model_id or ""),
                baseline_msg_count=len(messages),
                baseline_id=messages[-1].get("info", {}).get("id", "") if messages else "",
            )
            res = await opencode.send_prompt(
                session_id, body.prompt, directory=directory, model_id=model_id, async_mode=True,
            )
            accepted()
            return {"ok": True, "response": res}
        except (OpenCodeError, httpx.HTTPError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/coding/sessions/{session_id}/abort")
    async def coding_abort(session_id: str) -> dict[str, Any]:
        tracked = db.get_coding_session(session_id)
        directory = tracked["project_dir"] if tracked else None
        try:
            return await opencode.abort_session(session_id, directory=directory)
        except (OpenCodeError, httpx.HTTPError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.delete("/api/coding/sessions/{session_id}")
    async def coding_delete_session(
        session_id: str,
        directory: str | None = None,
    ) -> dict[str, Any]:
        tracked = db.get_coding_session(session_id)
        target_dir = (tracked["project_dir"] if tracked else None) or directory
        watcher.unwatch(session_id)

        deleted_oc = False
        if await opencode.healthy():
            with suppress(OpenCodeError, httpx.HTTPError):
                await opencode.abort_session(session_id, directory=target_dir)
            try:
                tracked_dirs = [
                    str(r["project_dir"]) for r in db.list_coding_sessions(limit=200)
                    if r.get("project_dir")
                ]
                res = await opencode.delete_session(
                    session_id,
                    directory=target_dir,
                    extra_directories=[d for d in [directory, *tracked_dirs] if d],
                )
                deleted_oc = bool(res.get("deleted"))
            except (OpenCodeError, httpx.HTTPError) as exc:
                # Keep our tracking row: dropping it while OpenCode still has the session
                # would make it reappear as an untracked session on the next poll.
                logger.warning("OpenCode refused to delete session %s: %s", session_id, exc)
                raise HTTPException(
                    status_code=502, detail=f"OpenCode could not delete the session: {exc}",
                ) from exc

        deleted_db = db.delete_coding_session(session_id) is not None
        # Deleting is idempotent: a session that's already gone everywhere is a success,
        # so the HUD can drop a stale card instead of showing "not found".

        hub.publish("coding_session_deleted", {"id": session_id})
        return {
            "ok": True,
            "id": session_id,
            "deleted_opencode": deleted_oc,
            "deleted_db": deleted_db,
        }

    @app.post("/api/coding/sessions/{session_id}/permissions/{permission_id}")
    async def coding_reply_permission(
        session_id: str, permission_id: str, body: PermissionReplyRequest,
    ) -> dict[str, Any]:
        tracked = db.get_coding_session(session_id)
        directory = tracked["project_dir"] if tracked else None
        try:
            return await opencode.reply_permission(
                session_id, permission_id, body.decision, directory=directory,
            )
        except (OpenCodeError, httpx.HTTPError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/coding/sessions/{session_id}/worktree")
    async def coding_get_worktree(session_id: str) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                coding.inspect_worktree_diff, db, {"session_id": session_id},
            )
        except (WorktreeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/coding/sessions/{session_id}/worktree/merge")
    async def coding_merge_worktree(session_id: str, body: MergeWorktreeRequest) -> dict[str, Any]:
        try:
            res = await asyncio.to_thread(
                coding.merge_coding_worktree,
                db,
                {
                    "session_id": session_id,
                    "commit_uncommitted": body.commit_uncommitted,
                    "commit_message": body.commit_message,
                    "cleanup": body.cleanup,
                },
                allow_supervised=True,
            )
            return res
        except (WorktreeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/coding/sessions/{session_id}/worktree/cleanup")
    async def coding_cleanup_worktree(session_id: str, body: CleanupWorktreeRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                coding.cleanup_coding_worktree,
                db,
                {
                    "session_id": session_id,
                    "delete_branch": body.delete_branch,
                    "force": body.force,
                },
            )
        except (WorktreeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # --- Multi-Agent Missions (Mini-Swarms) -----------------------------------

    @app.get("/api/missions")
    async def api_list_missions(status: str | None = None, limit: int = 30) -> list[dict[str, Any]]:
        return db.list_missions(status=status, limit=max(1, min(limit, 100)))

    @app.post("/api/missions")
    async def api_create_mission(body: CreateMissionRequest) -> dict[str, Any]:
        try:
            return await missions.create_mission(
                project=body.project,
                goal=body.goal,
                tasks=body.tasks,
                title=body.title,
                mode=body.mode,
                initial_note=body.initial_note,
                thread_id=body.thread_id,
            )
        except (MissionError, OpenCodeError, WorktreeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/missions/{mission_id}")
    async def api_get_mission(mission_id: str) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(missions.get_mission_status, mission_id)
        except MissionError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/missions/{mission_id}/dispatch")
    async def api_dispatch_mission(mission_id: str) -> dict[str, Any]:
        dispatched = await missions.dispatch_ready(mission_id)
        return {"ok": True, "dispatched": dispatched}

    @app.post("/api/missions/{mission_id}/notes")
    async def api_add_mission_note(mission_id: str, body: MissionNoteRequest) -> dict[str, Any]:
        if not db.get_mission(mission_id):
            raise HTTPException(status_code=404, detail="Mission not found")
        if not body.content.strip():
            raise HTTPException(status_code=400, detail="content cannot be empty")
        note = db.add_mission_note(mission_id, body.author, body.content)
        mission = db.get_mission(mission_id)
        if mission:
            hub.publish("mission_updated", {"mission": mission})
        return note

    @app.post("/api/missions/{mission_id}/merge")
    async def api_merge_mission(mission_id: str, body: MergeMissionRequest) -> dict[str, Any]:
        try:
            return await asyncio.to_thread(
                missions.merge_mission,
                mission_id,
                commit_uncommitted=body.commit_uncommitted,
                cleanup=body.cleanup,
                allow_supervised=True,
            )
        except (MissionError, WorktreeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/missions/{mission_id}/abort")
    async def api_abort_mission(mission_id: str) -> dict[str, Any]:
        try:
            result = await missions.abort_mission(mission_id)
            for sid in result.get("aborted_sessions", []):
                watcher.unwatch(sid)
            return result
        except MissionError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.delete("/api/missions/{mission_id}")
    async def api_delete_mission(mission_id: str) -> dict[str, Any]:
        try:
            res = await missions.delete_mission(mission_id)
        except MissionError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        for sid in res.get("aborted_sessions") or []:
            watcher.unwatch(str(sid))
        return res

    # --- Hiding finished work from the chat (display only) --------------------
    # Hiding never stops, merges or deletes anything; it only keeps the chat tidy.

    def _set_mission_hidden(mission_id: str, hidden: bool) -> dict[str, Any]:
        if not db.get_mission(mission_id):
            raise HTTPException(status_code=404, detail="Mission not found")
        mission = db.update_mission(mission_id, hidden_at=time.time() if hidden else None)
        hub.publish("mission_updated", {"mission": mission})
        return mission or {}

    def _set_session_hidden(session_id: str, hidden: bool) -> dict[str, Any]:
        rec = db.set_coding_session_hidden(session_id, hidden)
        if not rec:
            raise HTTPException(status_code=404, detail="Only sessions J.A.R.V.I.S. tracks can be hidden")
        hub.publish("coding_session_updated", {"session_id": session_id, "hidden_at": rec.get("hidden_at")})
        return rec

    @app.post("/api/missions/{mission_id}/mode")
    async def api_set_mission_mode(mission_id: str, request: Request) -> dict[str, Any]:
        payload = await request.json()
        mode = str((payload if isinstance(payload, dict) else {}).get("mode") or "").strip().lower()
        if mode not in ("supervised", "autonomous"):
            raise HTTPException(status_code=400, detail="mode must be 'supervised' or 'autonomous'")
        mission = db.update_mission(mission_id, mode=mode)
        if not mission:
            raise HTTPException(status_code=404, detail="Mission not found")
        hub.publish("mission_updated", mission)
        return mission

    @app.post("/api/missions/{mission_id}/hide")
    async def api_hide_mission(mission_id: str) -> dict[str, Any]:
        return _set_mission_hidden(mission_id, True)

    @app.post("/api/missions/{mission_id}/unhide")
    async def api_unhide_mission(mission_id: str) -> dict[str, Any]:
        return _set_mission_hidden(mission_id, False)

    @app.post("/api/coding/sessions/{session_id}/hide")
    async def api_hide_session(session_id: str) -> dict[str, Any]:
        return _set_session_hidden(session_id, True)

    @app.post("/api/coding/sessions/{session_id}/unhide")
    async def api_unhide_session(session_id: str) -> dict[str, Any]:
        return _set_session_hidden(session_id, False)

    @app.post("/api/missions/hide-finished")
    async def api_hide_finished() -> dict[str, Any]:
        """Hide every finished mission, and every idle session that isn't part of live work."""
        missions_hidden = 0
        for m in db.list_missions(limit=100):
            if m.get("hidden_at") or m.get("status") not in FINISHED_MISSION_STATUSES:
                continue
            if any(t.get("status") in ("waiting_permission", "waiting_input") for t in m.get("tasks") or []):
                continue  # still needs the user
            _set_mission_hidden(str(m["id"]), True)
            missions_hidden += 1
        live_missions = {
            str(m["id"])
            for m in db.list_missions(limit=100)
            if m.get("status") not in FINISHED_MISSION_STATUSES
        }
        statuses: dict[str, Any] = {}
        tracked = db.list_coding_sessions(limit=200)
        if await opencode.healthy():
            dirs = [str(r["project_dir"]) for r in tracked if r.get("project_dir")]
            statuses = await opencode.get_all_statuses(dirs)
        sessions_hidden = 0
        for rec in tracked:
            sid = str(rec["opencode_session_id"])
            st = statuses.get(sid) or {"type": "idle"}
            st_type = st.get("type") if isinstance(st, dict) else str(st)
            if rec.get("hidden_at") or st_type not in (None, "idle"):
                continue
            if rec.get("mission_id") and str(rec["mission_id"]) in live_missions:
                continue
            _set_session_hidden(sid, True)
            sessions_hidden += 1
        return {"ok": True, "missions_hidden": missions_hidden, "sessions_hidden": sessions_hidden}

    @app.get("/api/coding/events")
    async def coding_events(directory: str | None = None) -> StreamingResponse:
        async def gen() -> AsyncIterator[str]:
            try:
                async for line in opencode.stream_events(directory=directory):
                    yield line
            except httpx.HTTPError as exc:
                yield f"event: error\ndata: {json.dumps({'message': str(exc)})}\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    # --- Media Generation (Image & Video via llama-swap + sd-server) ----------

    @app.get("/api/media")
    async def list_media(kind: str | None = None, limit: int = 80) -> dict[str, Any]:
        return {
            "jobs": db.list_media_jobs(kind=kind, limit=limit),
            "image_models": media.available_models("image"),
            "video_models": media.available_models("video"),
        }

    @app.post("/api/media/generate", status_code=202)
    async def generate_media(body: GenerateMediaRequest) -> dict[str, Any]:
        try:
            return await media.start_job(
                kind=body.kind,
                prompt=body.prompt,
                model_id=body.model_id,
                negative_prompt=body.negative_prompt,
                width=body.width,
                height=body.height,
                steps=body.steps,
                cfg_scale=body.cfg_scale,
                seed=body.seed,
                video_frames=body.video_frames,
                fps=body.fps,
                thread_id=body.thread_id,
                wait=False,
            )
        except MediaError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/media/{job_id}")
    async def get_media_job(job_id: str) -> dict[str, Any]:
        job = db.get_media_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Media job not found")
        return job

    @app.get("/api/media/{job_id}/file")
    async def get_media_file(job_id: str) -> FileResponse:
        job = db.get_media_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Media job not found")
        file_path = media.resolve_file_path(job)
        if not file_path:
            raise HTTPException(status_code=404, detail="Generated media file not found")
        return FileResponse(
            file_path,
            media_type=job.get("mime_type") or "application/octet-stream",
            filename=file_path.name,
        )

    @app.post("/api/media/{job_id}/cancel")
    async def cancel_media_job(job_id: str) -> dict[str, Any]:
        job = await media.cancel_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Media job not found")
        return job

    @app.delete("/api/media/{job_id}")
    async def delete_media_job(job_id: str) -> dict[str, Any]:
        ok = await media.delete_job(job_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Media job not found")
        return {"ok": True}

    # --- Static React PWA -----------------------------------------------------

    if (cfg.web_dist_dir / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=cfg.web_dist_dir / "assets"), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str) -> Response:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = cfg.web_dist_dir / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        index = cfg.web_dist_dir / "index.html"
        if index.is_file():
            return FileResponse(index, headers={"Cache-Control": "no-store, must-revalidate"})
        return JSONResponse(
            {"detail": "JARVIS web frontend not built yet. Run `npm --prefix jarvis/web run build`."},
            status_code=503,
        )

    return app


app = create_app()
