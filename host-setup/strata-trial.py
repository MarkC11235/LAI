#!/usr/bin/env python3
"""Host-only trial. Generate private artifacts, serve, or exercise the isolated proxy."""

import os
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lai import LaiError, bench, cli, smoke
from lai.proxy import Proxy, ProxyService
from models import QWEN38_FLASH_NEXT as BASE
from models import QWEN38_FLASH_NEXT_STRATA as CANDIDATE
from models import SETTINGS as DESKTOP

STATE = Path.home() / ".local/state/lai/strata-trial"
SETTINGS = replace(
    DESKTOP,
    listen_port=19090,
    backend_start_port=19101,
    activity_db=STATE / "activity.db",
    default_model=BASE.id,
    small_model=BASE.id,
    peers={},
    opencode_extra={},
    opencode_config=STATE / "opencode.json",
)
MODELS = [BASE, CANDIDATE]


def require_free_production():
    # A separate proxy cannot see production's GPU reservations.
    response = Proxy(DESKTOP.base_url).running()
    if not response.ok or response.json() not in ({"running": []}, []):
        raise LaiError("Check production on :9090. It must be reachable and empty before the trial.")


def verify(app):
    """Run a synthetic history replay and tool round trip on the private listener."""
    app.require_proxy()
    proxy = app.proxy
    if proxy.running().json() not in ({"running": []}, []):
        raise LaiError("Start with an empty trial proxy")
    messages = [
        {"role": "user", "content": "Remember the color blue."},
        {"role": "assistant", "content": "OK."},
        {"role": "user", "content": "Which color? Reply with just that word."},
    ]
    failures = []
    for model in (BASE, CANDIDATE, BASE):
        require_free_production()
        started = time.monotonic()
        response = proxy.request(
            "/v1/chat/completions",
            method="POST",
            timeout=SETTINGS.health_timeout_s,
            body=dict(
                model=model.id,
                messages=messages,
                temperature=0,
                max_tokens=512,
                chat_template_kwargs={"enable_thinking": False},
            ),
        )
        if not response.ok:
            raise LaiError(f"{model.id} chat failed (HTTP {response.status})")
        reply = response.json()
        answer = reply["choices"][0]["message"].get("content") or ""
        if reply.get("model") != model.id:
            raise LaiError(f"Unexpected response model for {model.id}: {reply.get('model')!r}")
        if answer.strip().lower().rstrip(".") != "blue":
            reason = reply["choices"][0].get("finish_reason")
            failures.append(
                f"{model.id} history replay failed ({reason}), expected blue, got {answer[:60]!r}"
            )
            print(failures[-1], file=sys.stderr)
        if not bench.check_idle(proxy, model.id):
            raise LaiError(f"{model.id} did not stay resident")
        if not proxy.upstream(model.id, "/health", timeout=5).ok:
            raise LaiError(f"{model.id} backend health failed")
        print(f"{model.id} loaded and replied in {time.monotonic() - started:.1f}s", flush=True)
        ctx = smoke.SmokeContext(model, SETTINGS, proxy, 300)
        print(model.id, smoke.context_matches_client(ctx), flush=True)
        if model is CANDIDATE:
            checks = {}
            bench.acceptance(proxy, dict(model=model.id, timeout=300, thinking="off", profile="full"), checks)
            print(checks, flush=True)
            if not all(checks.values()):
                failures.append("Strata did not pass the agent checks")
            if not bench.check_idle(proxy, model.id):
                raise LaiError("Strata exited before the return swap")
    if not bench.check_idle(proxy, BASE.id) or not proxy.unload(BASE.id).ok:
        raise LaiError("Could not unload the trial baseline")
    if failures:
        raise LaiError(f"{len(failures)} verification failure(s), see results above")
    print("Trial passed and baseline unloaded")
    return 0


def main():
    app = cli.App(registry_file=Path(__file__).resolve(), gen_dir=STATE)
    args = sys.argv[1:]
    if args == ["serve"]:
        require_free_production()
        config = STATE / "llama-swap.yaml"
        if not config.exists():
            raise LaiError("Run strata-trial.py gen first")
        binary = ProxyService.binary()
        os.execv(binary, [binary, "--config", str(config), "--listen", app.service.listen])
    if args == ["verify"]:
        return verify(app)
    if args == ["gen"]:
        parsed = cli.build_parser().parse_args(["gen", "--no-opencode"])
        return cli.cmd_gen(app, parsed, restart_hint=False)
    if not args or args[0] not in {"check", "smoke", "bench", "unload"}:
        raise LaiError("Use check, gen, serve, verify, smoke <id>, bench <id> or unload <id>")
    if args[0] in {"smoke", "bench"}:
        require_free_production()
    parsed = cli.build_parser().parse_args(args)
    return parsed.handler(app, parsed)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (LaiError, OSError, ValueError, smoke.RungFailed, smoke.RungSkipped) as exc:
        sys.exit(str(exc))
