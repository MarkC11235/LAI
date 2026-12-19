"""Desktop health checks and explicit, bounded recovery for LAI."""

import argparse
import json
import re
import subprocess
import time

from lai import LaiError, paths, stack
from lai.proxy import Proxy

HUD = "http://127.0.0.1:3100"
UNITS = ("lai-mcpo", "lai-opencode", "lai-jarvis")
CORE = ("llama-swap", "jarvis", "HUD", "HUD assets")


def hud_checks():
    client = Proxy(HUD)
    response = client.request("/api/health?registry=true", timeout=5)
    try:
        data = response.json() if response.ok else {}
    except ValueError:
        data = {}
    api = isinstance(data, dict) and data.get("ok") is True and data.get("service") == "jarvis"
    if api and "registry_ok" not in data:
        print("JARVIS is running an older health endpoint. Restart lai-jarvis to check registry loading.")
    if api and data.get("registry_ok") is False:
        print("JARVIS cannot load models. Check bin/lai check and restart lai-jarvis.")
        api = False
    page = client.request("/", timeout=3)
    assets = re.findall(r'(?:src|href)="(/assets/[\w.-]+\.(?:js|css))"', page.text)
    html = page.ok and 'id="root"' in page.text
    ready = html and any(path.endswith(".js") for path in assets)
    for path in assets:
        asset = client.request(path, timeout=4)
        ready = ready and asset.ok and bool(asset.text.strip()) and not asset.text.lstrip().startswith("<")
    return {"jarvis": api, "HUD": html, "HUD assets": ready}


def health(app):
    rows = stack.collect_status(app.proxy, listen_port=app.registry.settings.listen_port)
    status = {row.name: row.up for row in rows}
    status.update(hud_checks())
    for name, up in status.items():
        detail = next((r.detail for r in rows if r.name == name), "")
        print(f"{name:16} {'ok' if up else 'unavailable':12} {detail}".rstrip())
    if status["jarvis"] and not (status["HUD"] and status["HUD assets"]):
        print("Check jarvis/web/dist and rebuild with npm --prefix jarvis/web run build")
    return status


def check_idle(proxy):
    reply = proxy.running(timeout=3)
    try:
        if reply.ok and reply.json() in ([], {"running": []}):
            return
    except json.JSONDecodeError:
        pass
    raise LaiError("Models loaded or idle state unknown. Full restart requires --allow-interruption.")


def restart_unit(unit):
    if subprocess.run(["systemctl", "--user", "restart", unit], check=False).returncode:
        raise LaiError(f"Could not restart {unit}. Check systemctl --user status {unit}")


def recover(app, status, full, apply, allow, force_jarvis=False):
    if not full and not force_jarvis and all(status[k] for k in CORE[1:]):
        print(f"JARVIS is serving the HUD at {HUD}/. Try bin/lai jarvis --desktop")
        return []
    units = [u for u in UNITS[:-1] if (paths.SYSTEMD_USER_DIR / f"{u}.service").exists()] if full else []
    units.append("lai-jarvis")
    plan = (["llama-swap", "Compose"] if full else []) + units
    print("Restart plan:", ", ".join(plan))
    if not apply:
        print("Preview only. Add --apply to run.")
        return []
    if full:
        if not allow:
            check_idle(app.proxy)
        app.service.stop()
        app.service.start()
        stack.compose_run(paths.COMPOSE_FILE, paths.OPEN_WEBUI_SECRET_FILE, ["restart"])
        stack.compose_run(paths.COMPOSE_FILE, paths.OPEN_WEBUI_SECRET_FILE, ["up", "-d"])
    for unit in units:
        restart_unit(unit)
    targets = list(CORE[1:])
    if full:
        targets.extend(["llama-swap", "searxng", "open-webui", "speaches", "jarvis-tts"])
        targets.extend(u.removeprefix("lai-") for u in units[:-1])
    return targets


def main(app, repair=False):
    parser = argparse.ArgumentParser(description=__doc__)
    if repair:
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--jarvis", action="store_true", help="restart JARVIS even if HTTP probes pass")
        mode.add_argument("--full", action="store_true", help="restart the managed stack even if healthy")
        parser.add_argument("--apply", action="store_true", help="execute the previewed actions")
        parser.add_argument(
            "--allow-interruption", action="store_true", help="permit loaded or unreachable proxy"
        )
    args = parser.parse_args()
    try:
        status = health(app)
        if not repair:
            return int(not all(status[k] for k in CORE))
        targets = recover(app, status, args.full, args.apply, args.allow_interruption, args.jarvis)
        if targets:
            deadline = time.monotonic() + 120
            while True:
                status = health(app)
                missing = [k for k in targets if not status[k]]
                if not missing:
                    break
                if time.monotonic() >= deadline:
                    raise LaiError("Still unavailable: " + ", ".join(missing))
                time.sleep(4)
        return 0
    except (LaiError, OSError) as exc:
        print(f"Recovery error: {exc}")
        return 1
