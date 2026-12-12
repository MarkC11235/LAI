"""Unit tests for lai.stack: companion probes, Compose wiring, and unit toggles."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from lai import LaiError, stack
from lai.proxy import Response


class StubProxy:
    def __init__(self, *, healthy: bool, running_models: list[str] | None = None) -> None:
        self._healthy = healthy
        self._models = running_models or []

    def healthy(self) -> bool:
        return self._healthy

    def running(self) -> Response:
        return Response(200, json.dumps({"running": [{"model": m} for m in self._models]}))


def _proc(returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


def test_collect_status_reports_all_services_and_loaded_models():
    up_urls = {
        "http://127.0.0.1:8888/search?q=test&format=json",
        "http://127.0.0.1:3000/health",
        "http://127.0.0.1:8001/health",
    }
    rows = stack.collect_status(
        StubProxy(healthy=True, running_models=["qwen38-27b-c1-mtp"]),
        probe=lambda url: url in up_urls,
    )
    by_name = {r.name: r for r in rows}
    assert by_name["llama-swap"].up and "qwen38-27b-c1-mtp" in by_name["llama-swap"].detail
    assert not by_name["jarvis"].up
    assert by_name["searxng"].up and by_name["open-webui"].up and by_name["speaches"].up
    assert not by_name["jarvis-tts"].up and not by_name["mcpo"].up
    assert not by_name["opencode"].up and not by_name["ldr"].up


def test_compose_env_requires_secret_file(tmp_path: Path):
    secret = tmp_path / "open-webui.secret"
    with pytest.raises(LaiError, match="missing"):
        stack.compose_env(secret, base_env={})

    secret.write_text("  \n")
    with pytest.raises(LaiError, match="empty"):
        stack.compose_env(secret, base_env={})

    secret.write_text("deadbeef\n")
    env = stack.compose_env(secret, base_env={"PATH": "/usr/bin"})
    assert env["WEBUI_SECRET_KEY"] == "deadbeef"
    assert env["OPEN_WEBUI_ENABLE_SIGNUP"] == "false"


def test_compose_run_invokes_docker_compose_and_surfaces_failures(tmp_path: Path):
    compose_file = tmp_path / "compose.yaml"
    compose_file.write_text("services: {}\n")
    secret = tmp_path / "open-webui.secret"
    secret.write_text("secret-key\n")

    seen: list[tuple[list[str], str]] = []

    def ok_runner(cmd, *, env, check):
        seen.append((cmd, env["WEBUI_SECRET_KEY"]))
        return _proc(0)

    stack.compose_run(compose_file, secret, ["up", "-d"], runner=ok_runner)
    assert seen == [(["docker", "compose", "-f", str(compose_file), "up", "-d"], "secret-key")]

    with pytest.raises(LaiError, match="exited with status 1"):
        stack.compose_run(compose_file, secret, ["up", "-d"], runner=lambda *a, **kw: _proc(1))


def test_tailscale_dns_name_parses_running_node():
    payload = json.dumps({"BackendState": "Running", "Self": {"DNSName": "marks-desktop.tail1.ts.net."}})
    dns = stack.tailscale_dns_name(
        runner=lambda *a, **kw: _proc(0, stdout=payload),
        which=lambda _: "/usr/bin/tailscale",
    )
    assert dns == "marks-desktop.tail1.ts.net"

    stopped = json.dumps({"BackendState": "Stopped", "Self": {"DNSName": "marks-desktop.tail1.ts.net."}})
    assert stack.tailscale_dns_name(
        runner=lambda *a, **kw: _proc(0, stdout=stopped),
        which=lambda _: "/usr/bin/tailscale",
    ) is None
    assert stack.tailscale_dns_name(which=lambda _: None) is None


def test_toggle_user_unit_starts_stops_and_notifies(tmp_path: Path):
    unit = tmp_path / "lai-opencode.service"
    toasts: list[tuple[str, str]] = []

    with pytest.raises(LaiError, match="not installed"):
        stack.toggle_user_unit("lai-opencode", "OpenCode", unit, notifier=lambda t, b: toasts.append((t, b)))
    assert len(toasts) == 1

    unit.write_text("[Unit]\n")
    calls: list[list[str]] = []

    def runner_stopped(cmd, **kw):
        calls.append(cmd)
        return _proc(3 if "is-active" in cmd else 0)

    opened: list[str] = []
    assert stack.toggle_user_unit(
        "lai-opencode", "OpenCode", unit,
        open_on_start="http://127.0.0.1:4096/",
        ready_url="http://127.0.0.1:4096/",
        runner=runner_stopped,
        notifier=lambda t, b: toasts.append((t, b)),
        probe=lambda _url: True,
        opener=lambda u: (opened.append(u), True)[1],
    ) is True
    assert ["systemctl", "--user", "start", "lai-opencode"] in calls
    assert opened == ["http://127.0.0.1:4096/"]
    assert toasts[-1] == ("LAI OpenCode", "Started (http://127.0.0.1:4096/)")

    calls.clear()
    opened.clear()

    def runner_active(cmd, **kw):
        calls.append(cmd)
        return _proc(0)

    assert stack.toggle_user_unit(
        "lai-opencode", "OpenCode", unit,
        open_on_start="http://127.0.0.1:4096/",
        runner=runner_active,
        notifier=lambda t, b: toasts.append((t, b)),
        opener=lambda u: (opened.append(u), True)[1],
    ) is False
    assert ["systemctl", "--user", "stop", "lai-opencode"] in calls
    assert opened == []
    assert toasts[-1] == ("LAI OpenCode", "Stopped")
