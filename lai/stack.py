"""Unified companion stack control: Compose lifecycle, health probes, and user-unit toggles.

Kept separate from `lai/render.py` (which stays pure) and `lai/proxy.py`
(which talks only to llama-swap). Every external probe and subprocess runner
is injectable so tests run without Docker, systemd, Tailscale, or a network.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lai import LaiError
from lai.proxy import Proxy, parse_running


@dataclass(frozen=True)
class ServiceStatus:
    name: str
    url: str
    up: bool
    detail: str = ""


def probe_http(url: str, *, timeout: float = 2.0) -> bool:
    """True if `url` answers with 2xx/3xx or 401 (Basic Auth protected, e.g. OpenCode)."""
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as reply:
            return 200 <= reply.status < 400
    except urllib.error.HTTPError as exc:
        return exc.code == 401
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def collect_status(
    proxy: Proxy,
    *,
    host: str = "127.0.0.1",
    listen_port: int = 9090,
    opencode_port: int = 4096,
    mcpo_port: int = 8002,
    jarvis_port: int = 3100,
    peers: Sequence[Any] = (),
    probe: Callable[[str], bool] = probe_http,
) -> list[ServiceStatus]:
    """Probe llama-swap and every companion loopback service."""
    swap_up = proxy.healthy()
    loaded = [item.get("model", "?") for item in parse_running(proxy.running())] if swap_up else []
    swap_detail = f"loaded: {', '.join(loaded)}" if loaded else ("idle" if swap_up else "")

    checks = [
        ("jarvis",     f"http://{host}:{jarvis_port}",    f"http://{host}:{jarvis_port}/api/health"),
        ("searxng",    f"http://{host}:8888",             f"http://{host}:8888/healthz"),
        ("open-webui", f"http://{host}:3000",             f"http://{host}:3000/health"),
        ("speaches",   f"http://{host}:8001",             f"http://{host}:8001/health"),
        ("jarvis-tts", f"http://{host}:8003",             f"http://{host}:8003/v1/models"),
        ("chatterbox", f"http://{host}:8004",             f"http://{host}:8004/health"),
        ("mcpo",       f"http://{host}:{mcpo_port}",      f"http://{host}:{mcpo_port}/openapi.json"),
        ("opencode",   f"http://{host}:{opencode_port}",  f"http://{host}:{opencode_port}/"),
        ("ldr",        f"http://{host}:5000",             f"http://{host}:5000/"),
    ]
    rows = [ServiceStatus("llama-swap", f"http://{host}:{listen_port}", swap_up, swap_detail)]
    for name, display_url, health_url in checks:
        rows.append(ServiceStatus(name, display_url, probe(health_url)))
    for pm in peers:
        peer_url = pm.peer.url.rstrip("/")
        peer_proxy = Proxy(peer_url)
        up = probe(f"{peer_url}/health")
        if up:
            peer_loaded = [item.get("model", "?") for item in parse_running(peer_proxy.running())]
            detail = f"loaded: {', '.join(peer_loaded)}" if peer_loaded else "idle"
        else:
            detail = "unreachable"
        rows.append(ServiceStatus(f"peer:{pm.key}", peer_url, up, detail))
    return rows


def compose_env(secret_file: Path, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for `docker compose`, reading WEBUI_SECRET_KEY out of git."""
    if not secret_file.exists():
        raise LaiError(
            f"missing {secret_file}; run `bash host-setup/06-migrate-to-compose.sh` first"
        )
    secret = secret_file.read_text().strip()
    if not secret:
        raise LaiError(f"{secret_file} is empty; regenerate it via host-setup/06-migrate-to-compose.sh")
    env = dict(os.environ if base_env is None else base_env)
    env["WEBUI_SECRET_KEY"] = secret
    env.setdefault("OPEN_WEBUI_ENABLE_SIGNUP", "false")
    return env


def compose_run(
    compose_file: Path,
    secret_file: Path,
    compose_args: list[str],
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> None:
    """Invoke `docker compose -f <compose_file> ...` with the loaded secret env."""
    if not compose_file.exists():
        raise LaiError(f"missing {compose_file}")
    env = compose_env(secret_file)
    cmd = ["docker", "compose", "-f", str(compose_file), *compose_args]
    try:
        result = runner(cmd, env=env, check=False)
    except FileNotFoundError as exc:
        raise LaiError("docker not found on PATH") from exc
    if result.returncode != 0:
        raise LaiError(f"`{' '.join(cmd)}` exited with status {result.returncode}")


def tailscale_dns_name(
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> str | None:
    """Return this node's Tailscale MagicDNS FQDN when connected, else None."""
    if not which("tailscale"):
        return None
    try:
        result = runner(["tailscale", "status", "--json"], capture_output=True, text=True, check=False)
    except OSError:
        return None
    if result.returncode != 0:
        return None
    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None
    if data.get("BackendState") != "Running":
        return None
    name = ((data.get("Self") or {}).get("DNSName") or "").rstrip(".")
    return name or None


def notify(
    title: str,
    body: str,
    *,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> None:
    """Best-effort desktop toast for hotkey toggles (silent no-op when headless)."""
    if not which("notify-send"):
        return
    with contextlib.suppress(OSError):
        runner(["notify-send", title, body], capture_output=True, check=False)


def wait_http(
    url: str,
    *,
    timeout_s: float = 10.0,
    interval_s: float = 0.25,
    probe: Callable[[str], bool] = probe_http,
) -> bool:
    """Poll `url` until it answers or `timeout_s` elapses."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if probe(url):
            return True
        time.sleep(interval_s)
    return probe(url)


def open_url(
    url: str,
    *,
    which: Callable[[str], str | None] = shutil.which,
) -> bool:
    """Open `url` in the desktop browser (detached; no-op if xdg-open is absent)."""
    opener = which("xdg-open")
    if not opener:
        return False
    with contextlib.suppress(OSError):
        subprocess.Popen(
            [opener, url],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return True
    return False


def toggle_user_unit(
    unit_name: str,
    label: str,
    unit_path: Path,
    *,
    open_on_start: str | None = None,
    ready_url: str | None = None,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    notifier: Callable[[str, str], None] = notify,
    probe: Callable[[str], bool] = probe_http,
    opener: Callable[[str], bool] = open_url,
) -> bool:
    """Toggle a systemd --user unit on or off; returns True if now active.

    When starting and `open_on_start` is set, waits briefly for `ready_url`
    (if given) so the browser opens to a live UI rather than connection refused.
    """
    if not unit_path.exists():
        msg = f"unit not installed ({unit_path}); run `lai {label.lower()} --install-service` once"
        notifier(f"LAI {label}", msg)
        raise LaiError(msg)
    probe_unit = runner(
        ["systemctl", "--user", "is-active", "--quiet", unit_name],
        capture_output=True, check=False,
    )
    if probe_unit.returncode == 0:
        stop = runner(
            ["systemctl", "--user", "stop", unit_name],
            capture_output=True, text=True, check=False,
        )
        if stop.returncode != 0:
            raise LaiError(f"failed to stop {unit_name}: {stop.stderr.strip()}")
        notifier(f"LAI {label}", "Stopped")
        return False
    start = runner(
        ["systemctl", "--user", "start", unit_name],
        capture_output=True, text=True, check=False,
    )
    if start.returncode != 0:
        raise LaiError(f"failed to start {unit_name}: {start.stderr.strip()}")
    if open_on_start:
        if ready_url:
            wait_http(ready_url, probe=probe)
        notifier(f"LAI {label}", f"Started ({open_on_start})")
        opener(open_on_start)
    else:
        notifier(f"LAI {label}", "Started")
    return True
