"""`lai`: command-line entry point.

Handlers are thin: they load what they need from `App`, call into the modules
that do the work (checks, render, proxy, smoke), and format the result. Each
handler returns an exit status. Anything that should stop the command with a
message raises `LaiError`.

Adding a command: write `cmd_<name>(app, args) -> int`, then register it in
`build_parser()`. The parser's help text is the command's documentation, and
docs/operations.md is the place for when and why to use it.
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import getpass
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
from functools import cached_property
from pathlib import Path

from lai import LaiError, checks, paths, registry, render, smoke, stack, term
from lai.host import Host
from lai.proxy import Proxy, ProxyService, parse_running
from lai.registry import Registry
from lai.schema import Model

DEFAULT_RUN_PORT = 8080  # kept free on this machine for foreground debugging
DEFAULT_OPENCODE_PORT = 4096  # matched by host-setup/05-enable-tailscale-serve.sh (:8443 -> :4096)
DEFAULT_MCPO_PORT = 8002  # MCP-to-HTTP bridge for Open WebUI (gen/mcpo.json)
DEFAULT_WEBUI_PORT = 3000  # Open WebUI in compose.yaml (loopback-only)
DEFAULT_JARVIS_PORT = 3100  # J.A.R.V.I.S. HUD server & PWA (loopback-only)


class App:
    """Lazily built collaborators, so `lai ui` never imports the registry and
    `lai check` never opens a socket."""

    def __init__(self, registry_file: Path | None = None, gen_dir: Path = paths.GEN_DIR) -> None:
        self.registry_file = registry_file or paths.registry_file()
        self.gen_dir = gen_dir

    @cached_property
    def registry(self) -> Registry:
        return registry.load(self.registry_file)

    @cached_property
    def host(self) -> Host:
        return Host(self.registry.settings, paths.wrapper_path(self.gen_dir))

    @cached_property
    def proxy(self) -> Proxy:
        return Proxy(self.registry.settings.base_url)

    @cached_property
    def service(self) -> ProxyService:
        return ProxyService(
            self.registry.settings,
            self.proxy,
            config=self.gen_dir / "llama-swap.yaml",
            pidfile=self.gen_dir / "llama-swap.pid",
            logfile=self.gen_dir / "llama-swap.log",
            unit=paths.SYSTEMD_UNIT,
        )

    def require_proxy(self) -> None:
        if not self.proxy.healthy():
            raise LaiError(f"llama-swap is not answering on {self.proxy.base_url}. Start it: lai up")


# ===========================================================================
# Registry and generation
# ===========================================================================


def cmd_ls(app: App, args: argparse.Namespace) -> int:
    """Every registered model: file present, card, state, per-request context."""
    reg = app.registry
    loaded = {item.get("model") for item in parse_running(app.proxy.running())}
    width = max(
        [len(m.id) for m in reg.models]
        + [len(pm.qualified_id(m)) for pm in reg.peers for m in pm.models]
        + [2]
    ) + 2

    header = f"{'ID':<{width}}{'CTX':>8}{'VRAM':>7}  {'CARD':<7}{'FILE':<6}{'STATE':<8}NAME"
    print(f"{term.BOLD}{header}{term.RESET}")
    for model in reg.models:
        present = app.host.find(model.weights) is not None
        if not model.enabled:
            state, colour = "off", term.DIM
        elif model.id in loaded:
            state, colour = "LOADED", term.GREEN
        else:
            state, colour = "idle", term.DIM
        file_cell = _cell("ok" if present else "--", 6, term.GREEN if present else term.RED)
        ctx_label = model.modality if model.engine == "sd.cpp" else str(model.slot_context)
        print(
            f"{model.id:<{width}}{ctx_label:>8}{model.vram_gb:>6.0f}G  "
            f"{model.device or 'all':<7}{file_cell}{_cell(state, 8, colour)}{model.name}"
        )

    groups = [(card, [m.id for m in reg.pinned_to(card)]) for card in reg.settings.cards]
    populated = [(card, ids) for card, ids in groups if ids]
    print()
    if len(populated) > 1:
        print(term.DIM + "co-resident: " + " + ".join(f"one of {card} [{', '.join(ids)}]"
                                                      for card, ids in populated) + term.RESET)
    print(f"{term.DIM}models on 'all' cards run alone{term.RESET}")

    if reg.peers:
        print(f"\n{term.BOLD}PEERS{term.RESET}")
        for pm in reg.peers:
            peer_url = pm.peer.url.rstrip("/")
            peer_proxy = Proxy(peer_url)
            up = peer_proxy.healthy()
            peer_loaded = {
                item.get("model") for item in parse_running(peer_proxy.running())
            } if up else set()
            badge = _cell("up", 6, term.GREEN) if up else _cell("down", 6, term.RED)
            print(f"  {term.BOLD}{pm.key}{term.RESET} ({pm.label})  {badge} {term.DIM}{peer_url}{term.RESET}")
            for model in pm.models:
                qid = pm.qualified_id(model)
                if not up:
                    state, colour = "down", term.RED
                elif model.id in peer_loaded:
                    state, colour = "LOADED", term.GREEN
                else:
                    state, colour = "idle", term.DIM
                print(
                    f"  {qid:<{width}}{model.slot_context:>8}{model.vram_gb:>6.0f}G  "
                    f"{pm.key:<7}{_cell('peer', 6, term.DIM)}{_cell(state, 8, colour)}"
                    f"{model.name} · {pm.label}"
                )
    return 0

def _say_registry(app: App) -> None:
    # Which file was picked is now a per-machine decision; show it, since the
    # wrong one fails in confusing ways (every model "missing", wrong devices).
    print(f"{term.DIM}registry: {app.registry_file}{term.RESET}")

def cmd_check(app: App, args: argparse.Namespace) -> int:
    _say_registry(app)
    findings = checks.run(app.registry, app.host)
    _print_findings(findings, len(app.registry.active()))
    return 1 if checks.has_errors(findings) else 0


def cmd_gen(app: App, args: argparse.Namespace, *, restart_hint: bool = True) -> int:
    _say_registry(app)
    findings = checks.run(app.registry, app.host)
    _print_findings(findings, len(app.registry.active()))
    if checks.has_errors(findings) and not args.force:
        raise LaiError("check failed: fix models.py, or re-run with --force")

    artifacts = render.artifacts(app.registry, app.host, app.gen_dir)
    opencode_dest = app.registry.settings.opencode_config
    opencode_text = next(a.content for a in artifacts if a.path.name == "opencode.json")

    if args.dry_run:
        changed = sum(_print_diff(a.path, a.content) for a in artifacts)
        if not args.no_opencode:
            changed += _print_diff(opencode_dest, opencode_text)
        print(f"\n{changed} file(s) would change")
        return 0

    app.gen_dir.mkdir(parents=True, exist_ok=True)
    swap_config_changed = False
    for artifact in artifacts:
        if _write_if_changed(artifact.path, artifact.content, executable=artifact.executable):
            term.info(f"wrote {artifact.path}")
            swap_config_changed |= artifact.path.name not in ("opencode.json", "mcpo.json")
    _remove_stale_launchers(app.gen_dir, {a.path for a in artifacts})

    if args.no_opencode:
        term.info(f"not installing {opencode_dest} (--no-opencode)")
    else:
        _install_opencode(opencode_dest, opencode_text)

    if swap_config_changed and restart_hint:
        print()
        term.info("proxy config changed: `lai restart` to apply")
    return 0


# ===========================================================================
# Proxy lifecycle
# ===========================================================================


def cmd_up(app: App, args: argparse.Namespace) -> int:
    app.service.start()
    return cmd_status(app, args) if app.service.uses_systemd() else 0


def cmd_down(app: App, args: argparse.Namespace) -> int:
    app.service.stop()
    return 0


def cmd_restart(app: App, args: argparse.Namespace) -> int:
    app.service.stop()
    time.sleep(1)
    return cmd_up(app, args)


def cmd_status(app: App, args: argparse.Namespace) -> int:
    if not app.proxy.healthy():
        print(f"{term.RED}down{term.RESET} {app.proxy.base_url}")
        return 1
    print(f"{term.GREEN}up{term.RESET}   {app.proxy.base_url}  ({app.service.manager()})")
    rc = cmd_ps(app, args)
    for pm in app.registry.peers:
        peer_url = pm.peer.url.rstrip("/")
        peer_proxy = Proxy(peer_url)
        if peer_proxy.healthy():
            loaded = [item.get("model", "?") for item in parse_running(peer_proxy.running())]
            detail = f"loaded: {', '.join(loaded)}" if loaded else "idle"
            print(f"{term.GREEN}peer{term.RESET} {pm.key:<8} {peer_url}  {term.DIM}({detail}){term.RESET}")
        else:
            print(f"{term.RED}peer{term.RESET} {pm.key:<8} {peer_url}  {term.DIM}(unreachable){term.RESET}")
    return rc


def cmd_ps(app: App, args: argparse.Namespace) -> int:
    response = app.proxy.running()
    if response.status == 404:
        term.warn("/running returned 404: this llama-swap predates that endpoint")
        return 1
    if not response.ok:
        return 1
    items = parse_running(response)
    if not items:
        print(f"{term.DIM}no models loaded{term.RESET}")
    for item in items:
        detail = {k: v for k, v in item.items() if k != "model"}
        print(f"  {term.GREEN}*{term.RESET} {item.get('model')}  {term.DIM}{json.dumps(detail)}{term.RESET}")
    return 0


def cmd_service(app: App, args: argparse.Namespace) -> int:
    """Install and start the systemd --user unit, so the proxy survives logout and reboot."""
    config = app.gen_dir / "llama-swap.yaml"
    if not config.exists():
        raise LaiError("no generated config. Run `lai gen` first.")
    unit = paths.SYSTEMD_UNIT
    unit.parent.mkdir(parents=True, exist_ok=True)
    unit.write_text(render.systemd_unit(app.registry.settings, app.service.binary(), config))
    term.info(f"wrote {unit}")
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    subprocess.run(["systemctl", "--user", "enable", "--now", "llama-swap"], check=False)
    print()
    term.info("enable lingering so the user manager runs without a login session:")
    print(f"    sudo loginctl enable-linger {os.environ.get('USER', '$USER')}")
    return 0


def cmd_ui(app: App, args: argparse.Namespace) -> int:
    print(f"{app.proxy.base_url}/ui/")
    return 0


def cmd_logs(app: App, args: argparse.Namespace) -> int:
    app.require_proxy()
    if not args.follow:
        print(app.proxy.request("/logs", timeout=10).text)
        return 0
    try:
        for line in app.proxy.stream_logs():
            sys.stdout.write(line)
            sys.stdout.flush()
    except OSError as exc:
        raise LaiError(f"log stream failed: {exc}") from exc
    return 0


# ===========================================================================
# One model
# ===========================================================================


def cmd_load(app: App, args: argparse.Namespace) -> int:
    app.require_proxy()
    model, _peer = app.registry.resolve(args.model)
    term.info(f"loading {model.id} ({model.vram_gb:.0f} GB): a cold load takes a while")
    started = time.monotonic()
    if model.engine == "sd.cpp":
        response = app.proxy.upstream(
            model.id,
            model.sd_check_endpoint or "/",
            timeout=app.registry.settings.health_timeout_s,
        )
    else:
        response = app.proxy.chat(model.id, [{"role": "user", "content": "hi"}], max_tokens=1,
                                  timeout=app.registry.settings.health_timeout_s)
    if not response.ok:
        raise LaiError(f"HTTP {response.status}: {response.text[:400]}")
    term.info(f"{model.id} resident after {time.monotonic() - started:.0f}s")
    return 0


def cmd_unload(app: App, args: argparse.Namespace) -> int:
    app.require_proxy()
    if args.model:
        _model, peer = app.registry.resolve(args.model)
        if peer is not None:
            raw_id = args.model.split("/", 1)[1]
            response = Proxy(peer.peer.url.rstrip("/")).unload(raw_id)
        else:
            response = app.proxy.unload(args.model)
    else:
        response = app.proxy.unload(None)
    if response.status in (200, 204):
        term.info(f"unloaded {args.model or 'all models'}")
        return 0
    if response.status == 404:
        raise LaiError("unload endpoint returned 404: it has moved between llama-swap releases")
    raise LaiError(f"HTTP {response.status}: {response.text[:400]}")


def cmd_run(app: App, args: argparse.Namespace) -> int:
    """Run one model's generated command in the foreground.

    When a backend dies during startup llama-swap can only say "upstream command
    exited prematurely". This is the same command with nothing redirected, so
    the real error reaches the terminal.
    """
    model, peer = app.registry.resolve(args.model)
    if peer is not None:
        raise LaiError(
            f"{args.model} is a remote peer model on {peer.label}; run `lai run` on that node instead"
        )
    if args.port == app.registry.settings.listen_port:
        raise LaiError(f"port {args.port} is llama-swap's own listen port")
    argv = foreground_argv(app, model, args.port)
    env = dict(os.environ)
    env.update(render.effective_env(model, app.registry.settings))
    print(f"{term.DIM}{render.shell_join(argv)}{term.RESET}\n", flush=True)
    os.execve(argv[0], argv, env)
    return 0  # not reached


def foreground_argv(app: App, model: Model, port: int) -> list[str]:
    if model.engine == "nemo":
        return render.nemo_argv(model, app.registry.settings, app.gen_dir, str(port))
    if model.engine == "xe-serve":
        return render.xe_argv(model, app.registry.settings, str(port))
    if model.engine == "strata":
        return render.strata_argv(model, app.gen_dir, str(port))
    if model.engine == "vllm":
        launcher = paths.vllm_launcher(app.gen_dir, model.id)
        if not launcher.exists():
            raise LaiError("no generated launcher. Run `lai gen` first.")
        return [str(launcher), str(port)]

    if model.engine == "sd.cpp":
        wrapper = render.sd_model_wrapper(app.gen_dir, model)
        if not os.access(wrapper, os.X_OK):
            raise LaiError(f"{wrapper} is missing or not executable. Run `lai gen` first.")
        if app.host.find(model.weights) is None:
            raise LaiError(f"no file matches {app.registry.settings.model_dir / model.weights}")
        groups = render.sd_server_args(model, app.registry.settings, app.host)
        return [str(wrapper)] + [token.replace("${PORT}", str(port)) for group in groups for token in group]

    wrapper = render.model_wrapper(app.gen_dir, model)
    if not os.access(wrapper, os.X_OK):
        raise LaiError(f"{wrapper} is missing or not executable. Run `lai gen` first.")
    weights = app.host.find(model.weights)
    if weights is None:
        raise LaiError(f"no file matches {app.registry.settings.model_dir / model.weights}")
    mmproj = app.host.find(model.mmproj) if model.mmproj else None
    ple = app.host.find(model.ple) if model.ple else None
    if model.ple and ple is None:
        raise LaiError(f"no file matches {app.registry.settings.model_dir / model.ple}")
    groups = render.llama_server_args(model, app.registry.settings, weights, mmproj, ple)
    return [str(wrapper)] + [token.replace("${PORT}", str(port)) for group in groups for token in group]


def cmd_env(app: App, args: argparse.Namespace) -> int:
    """Run the environment wrapper with --version: the fastest bisect available.

    A version string means the environment is fine and the problem is one model's
    arguments. Anything else means no model can start.
    """
    own = {render.model_wrapper(app.gen_dir, m)
          for m in app.registry.active() if m.engine == "llama.cpp" and m.llama_server}
    wrappers = [paths.wrapper_path(app.gen_dir), *sorted(own)]
    for wrapper in wrappers:
       if not wrapper.exists():
           raise LaiError(f"{wrapper} was not generated. Run `lai gen` first.")
       print(f"{term.DIM}{wrapper} --version{term.RESET}")
       result = subprocess.run([str(wrapper), "--version"], capture_output=True, text=True)
       output = (result.stdout + result.stderr).strip()
       print(output or "(no output at all)")
       # bash prefixes its own errors with the script path, so the path appearing in
       # the output means the wrapper failed rather than llama-server answering.
       if result.returncode != 0 or not output or str(wrapper) in output:
           shared = wrapper == wrappers[0]
           scope = ("the shared environment is broken, not any one model. Nothing will start"
                    if shared else "only the models using this wrapper are affected")
           raise LaiError(f"wrapper exited {result.returncode}: {scope}.")

    toolchain = "oneAPI resolves and " if app.registry.settings.oneapi_setvars else ""
    term.info(f"{len(wrappers)} wrapper(s) ok: {toolchain}llama-server runs")
    return 0


def cmd_bench(app: App, args: argparse.Namespace) -> int:
    from lai import bench

    try:
        if args.target in ("history", "compare"):
            if len(args.ids) != (2 if args.target == "compare" else 0):
                raise LaiError("use bench history or bench compare <run-a> <run-b>")
            bench.history(args.ids)
            return 0
        if args.ids or args.runs < 1 or args.timeout < 1:
            raise LaiError("expected one model and positive runs and timeout")
        config = dict(model=args.target, runs=args.runs, profile=args.profile,
                      timeout=args.timeout, thinking=args.thinking)
        if args.switch_to and (args.url or args.profile != "full"):
            raise LaiError("--switch-to requires a full registry benchmark")
        if not args.url and (args.revision or args.context is not None):
            raise LaiError("--context and --revision require --url")
        if args.url:
            from urllib.parse import urlsplit
            url = urlsplit(args.url)
            if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost", "::1")
                    or url.username is not None or url.path.strip("/") or url.query or url.fragment):
                raise LaiError("use a loopback HTTP root URL without credentials")
            if not url.port:
                raise LaiError("specify a loopback HTTP port")
            proxy = Proxy(args.url.rstrip("/"))
            config.update(engine=args.revision or "unknown", direct=True,
                          context=4096 if args.context is None else args.context)
        else:
            model = app.registry.get(args.target)
            if not model.enabled or model.modality != "text":
                raise LaiError("benchmark requires an enabled text model")
            proxy = app.proxy
            resident = bench.check_idle(proxy, model.id)
            if args.switch_to:
                other = app.registry.get(args.switch_to)
                if (other.id == model.id or not other.enabled or other.modality != "text"
                        or other.engine != "llama.cpp" or model.engine != "llama.cpp"):
                    raise LaiError("switch requires two different enabled llama.cpp text models")
                config["switch_to"] = other.id
            config.update(engine=model.engine, context=model.slot_context, weights=model.weights,
                          device=model.device, direct=False, resident=resident,
                          cards=app.registry.settings.cards, ubatch=model.ubatch,
                          load_mode=model.load_mode, kv_type=model.kv_type)
            if model.engine == "llama.cpp":
                wrapper = paths.wrapper_path(app.gen_dir, model.id if model.llama_server else None)
                config["build"] = app.host.llama_build(model.llama_server, wrapper)
        if config["context"] < 4096:
            raise LaiError("need at least 4096 tokens of context")
        return bench.run(proxy, config)
    except (OSError, ValueError) as exc:
        raise LaiError(f"benchmark: {exc}") from exc


def cmd_smoke(app: App, args: argparse.Namespace) -> int:
    from lai import diag, host

    app.require_proxy()
    model, peer = app.registry.resolve(args.model)
    context = smoke.SmokeContext(
        model=model,
        settings=app.registry.settings,
        proxy=app.proxy,
        prefill_timeout_s=args.timeout,
        is_peer=peer is not None,
    )
    started = time.monotonic()
    ok = smoke.run(context)
    diag.record_event(
        "smoke_result",
        args.model,
        ok=ok,
        duration_s=time.monotonic() - started,
        summary="passed" if ok else "failed",
        memory_mib=host.memory_snapshot(),
    )
    return 0 if ok else 1


def cmd_diag(app: App, args: argparse.Namespace) -> int:
    from lai import diag

    since_s = diag.parse_since(args.since) if args.since else None
    bundle = diag.collect_bundle(
        app,
        since_s=since_s,
        limit=args.limit,
        target=args.target,
        failures_only=args.failures,
        include_journal=not args.no_journal,
    )
    if args.save:
        saved = diag.save_bundle(bundle)
        term.info(f"saved {saved}")
    if args.json:
        print(json.dumps(bundle, indent=2))
    else:
        print(diag.format_markdown(bundle), end="")
    return 0


# ===========================================================================
# Companion web apps (Local Deep Research, remote OpenCode)
# ===========================================================================


def cmd_ldr(app: App, args: argparse.Namespace) -> int:
    """Start the Local Deep Research web UI via bin/ldr (loopback-only)."""
    script = paths.LDR_SCRIPT
    if not os.access(script, os.X_OK):
        raise LaiError(f"{script} is missing or not executable")
    extra = args.ldr_args[1:] if args.ldr_args[:1] == ["--"] else args.ldr_args
    argv = [str(script), *extra]
    os.execv(argv[0], argv)
    return 0  # not reached


def _find_opencode() -> str:
    candidates = [
        shutil.which("opencode"),
        str(Path.home() / ".opencode/bin/opencode"),
        str(Path.home() / ".local/bin/opencode"),
    ]
    for candidate in candidates:
        if candidate and os.access(candidate, os.X_OK):
            return candidate
    raise LaiError("opencode not found on PATH (or in ~/.opencode/bin, ~/.local/bin)")


def _write_opencode_password(path: Path, password: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(password + "\n")


def _ensure_opencode_password(path: Path, *, reset: bool = False) -> tuple[str, bool]:
    """Read or generate the Basic Auth password at `path` (0600, out of git).

    Returns (password, created_or_rotated).
    """
    if not reset and path.exists():
        existing = path.read_text().strip()
        if existing:
            path.chmod(0o600)
            return existing, False
    password = secrets.token_urlsafe(18)
    _write_opencode_password(path, password)
    return password, True


def opencode_argv(binary: str, *, host: str, port: int, serve_only: bool = False) -> list[str]:
    subcommand = "serve" if serve_only else "web"
    return [binary, subcommand, "--hostname", host, "--port", str(port)]


def cmd_opencode(app: App, args: argparse.Namespace) -> int:
    """Start the OpenCode web/API server on loopback with managed Basic Auth."""
    pw_file = paths.OPENCODE_PASSWORD_FILE
    if args.show_password:
        if not pw_file.exists() or not pw_file.read_text().strip():
            raise LaiError(f"no saved password at {pw_file}; run `lai opencode` once to generate one")
        print(pw_file.read_text().strip())
        return 0
    if args.reset_password:
        pw, _ = _ensure_opencode_password(pw_file, reset=True)
        term.info(f"rotated password in {pw_file} (username: opencode):")
        print(f"    {pw}")
        return 0
    if args.set_password:
        pw = getpass.getpass("New OpenCode password (username: opencode): ").strip()
        if not pw:
            raise LaiError("password cannot be empty")
        confirm = getpass.getpass("Confirm password: ").strip()
        if pw != confirm:
            raise LaiError("passwords did not match")
        _write_opencode_password(pw_file, pw)
        term.info(f"saved password in {pw_file} (restart lai-opencode if running)")
        return 0
    if args.toggle:
        settings = app.registry.settings
        url = f"http://{settings.listen_host}:{args.port}/"
        active = stack.toggle_user_unit(
            "lai-opencode", "OpenCode", paths.OPENCODE_SYSTEMD_UNIT,
            open_on_start=None if args.no_open else url,
            ready_url=url,
        )
        term.info(f"lai-opencode {'started' if active else 'stopped'}")
        return 0

    settings = app.registry.settings
    if args.port == settings.listen_port:
        raise LaiError(f"port {args.port} is llama-swap's own listen port")

    target_dir = Path(args.dir).expanduser().resolve()
    if not target_dir.is_dir():
        raise LaiError(f"not a directory: {target_dir}")

    if args.install_service:
        if not args.no_auth:
            pw, created = _ensure_opencode_password(pw_file)
            if created:
                term.info(f"generated password in {pw_file} (username: opencode):")
                print(f"    {pw}")
        unit_text = render.opencode_systemd_unit(
            paths.LAI_BIN, target_dir, args.port,
            serve_only=args.serve, no_auth=args.no_auth,
            path_env=os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        )
        _install_user_unit(paths.OPENCODE_SYSTEMD_UNIT, "lai-opencode", unit_text)
        term.info("toggle on demand (or bind to a hotkey): `lai opencode --toggle`")
        term.info("or enable at login: `systemctl --user enable --now lai-opencode`")
        return 0

    binary = _find_opencode()
    env = dict(os.environ)
    if args.no_auth:
        env.pop("OPENCODE_SERVER_PASSWORD", None)
        term.warn("running OpenCode without authentication (--no-auth)")
    elif env.get("OPENCODE_SERVER_PASSWORD"):
        term.info("using OPENCODE_SERVER_PASSWORD from environment (username: opencode)")
    else:
        pw, created = _ensure_opencode_password(pw_file)
        env["OPENCODE_SERVER_PASSWORD"] = pw
        if created:
            term.info(f"generated password in {pw_file} (username: opencode):")
            print(f"    {pw}")
            term.info("save it in your password manager; view later with `lai opencode --show-password`")
        else:
            term.info(f"auth enabled from {pw_file} (username: opencode; `--show-password` to view)")

    if not app.proxy.healthy():
        term.warn(f"llama-swap is not answering on {app.proxy.base_url}; start it with `lai up`")

    argv = opencode_argv(binary, host=settings.listen_host, port=args.port, serve_only=args.serve)
    # `opencode web` auto-launches the system browser via `xdg-open` with no built-in
    # flag to disable it. Suppress that under systemd (INVOCATION_ID) or --no-open so
    # waking OpenCode from J.A.R.V.I.S. stays inside the HUD instead of opening a browser tab.
    if getattr(args, "no_open", False) or "INVOCATION_ID" in env:
        existing_path = env.get("PATH", "/usr/local/bin:/usr/bin:/bin")
        env["PATH"] = f"{paths.NO_OPEN_BIN_DIR}:{existing_path}"
        env["BROWSER"] = "/bin/true"
    term.info(f"starting OpenCode in {target_dir} on http://{settings.listen_host}:{args.port}")
    print(f"{term.DIM}{render.shell_join(argv)}{term.RESET}\n", flush=True)
    os.chdir(target_dir)
    os.execve(argv[0], argv, env)
    return 0  # not reached


def _find_mcpo() -> str:
    venv_bin = paths.MCPO_VENV / "bin/mcpo"
    if os.access(venv_bin, os.X_OK):
        return str(venv_bin)
    found = shutil.which("mcpo")
    if found and os.access(found, os.X_OK):
        return found
    raise LaiError("mcpo not installed; run `bash host-setup/07-install-mcpo.sh`")


def cmd_mcpo(app: App, args: argparse.Namespace) -> int:
    """Start the mcpo MCP-to-HTTP bridge for Open WebUI from gen/mcpo.json."""
    if args.toggle:
        settings = app.registry.settings
        base = f"http://{settings.listen_host}:{args.port}"
        active = stack.toggle_user_unit(
            "lai-mcpo", "mcpo", paths.MCPO_SYSTEMD_UNIT,
            open_on_start=None if args.no_open else f"{base}/docs",
            ready_url=f"{base}/openapi.json",
        )
        term.info(f"lai-mcpo {'started' if active else 'stopped'}")
        return 0

    settings = app.registry.settings
    if args.port == settings.listen_port:
        raise LaiError(f"port {args.port} is llama-swap's own listen port")

    config = app.gen_dir / "mcpo.json"
    if not config.exists():
        raise LaiError(f"{config} not found; run `lai gen` first")

    if args.install_service:
        unit_text = render.mcpo_systemd_unit(
            paths.LAI_BIN, args.port,
            path_env=os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        )
        _install_user_unit(paths.MCPO_SYSTEMD_UNIT, "lai-mcpo", unit_text)
        term.info("toggle on demand (or bind to a hotkey): `lai mcpo --toggle`")
        term.info("or enable at login: `systemctl --user enable --now lai-mcpo`")
        return 0

    binary = _find_mcpo()
    argv = [
        binary,
        "--host", settings.listen_host,
        "--port", str(args.port),
        "--config", str(config),
        "--hot-reload",
    ]
    servers = list(json.loads(config.read_text()).get("mcpServers", {}))
    term.info(f"starting mcpo on http://{settings.listen_host}:{args.port}")
    for name in servers:
        print(f"  {term.DIM}http://{settings.listen_host}:{args.port}/{name}{term.RESET}")
    print(f"{term.DIM}{render.shell_join(argv)}{term.RESET}\n", flush=True)
    os.execv(argv[0], argv)
    return 0  # not reached


def _find_jarvis_python() -> str:
    venv_py = paths.JARVIS_VENV / "bin/python"
    if os.access(venv_py, os.X_OK):
        return str(venv_py)
    raise LaiError("J.A.R.V.I.S. venv not installed; run `bash host-setup/10-install-jarvis.sh`")


def cmd_jarvis(app: App, args: argparse.Namespace) -> int:
    """Start the J.A.R.V.I.S. HUD server or Electron desktop shell."""
    secret_file = paths.JARVIS_SECRET_FILE
    if args.show_secret:
        if not secret_file.exists() or not secret_file.read_text().strip():
            raise LaiError(f"no saved secret at {secret_file}; run `lai jarvis` once to generate one")
        print(secret_file.read_text().strip())
        return 0
    if args.reset_secret:
        secret, _ = _ensure_opencode_password(secret_file, reset=True)
        term.info(f"rotated secret in {secret_file}:")
        print(f"    {secret}")
        return 0
    if args.toggle:
        settings = app.registry.settings
        url = f"http://{settings.listen_host}:{args.port}/"
        active = stack.toggle_user_unit(
            "lai-jarvis", "JARVIS", paths.JARVIS_SYSTEMD_UNIT,
            open_on_start=None if args.no_open else url,
            ready_url=f"http://{settings.listen_host}:{args.port}/api/health",
        )
        term.info(f"lai-jarvis {'started' if active else 'stopped'}")
        return 0

    settings = app.registry.settings
    if args.port == settings.listen_port:
        raise LaiError(f"port {args.port} is llama-swap's own listen port")

    if args.install_service:
        secret, created = _ensure_opencode_password(secret_file)
        if created:
            term.info(f"generated JARVIS access token in {secret_file}:")
            print(f"    {secret}")
        unit_text = render.jarvis_systemd_unit(
            paths.LAI_BIN, args.port,
            path_env=os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        )
        _install_user_unit(paths.JARVIS_SYSTEMD_UNIT, "lai-jarvis", unit_text)
        term.info("toggle on demand: `lai jarvis --toggle`")
        term.info("or enable at login: `systemctl --user enable --now lai-jarvis`")
        return 0

    if args.desktop_toggle:
        pidfile = paths.JARVIS_DESKTOP_PIDFILE
        pid: int | None = None
        if pidfile.exists():
            try:
                cand = int(pidfile.read_text().strip())
                os.kill(cand, 0)
                pid = cand
            except (OSError, ValueError):
                pidfile.unlink(missing_ok=True)
        if pid is not None:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGTERM)
            pidfile.unlink(missing_ok=True)
            stack.notify("J.A.R.V.I.S.", "Closed")
            term.info(f"closed J.A.R.V.I.S. desktop HUD (pid {pid})")
            return 0
        # Not running -> launch detached so GNOME hotkey returns cleanly
        args.desktop = True
        args._detach_desktop = True

    if args.desktop:
        desktop_dir = paths.JARVIS_DIR / "desktop"
        electron_bin = desktop_dir / "node_modules/.bin/electron"
        if not os.access(electron_bin, os.X_OK):
            raise LaiError(
                f"Electron shell not installed at {desktop_dir}; "
                "run `bash host-setup/10-install-jarvis.sh`"
            )
        sandbox = desktop_dir / "node_modules/electron/dist/chrome-sandbox"
        apparmor_profile = Path("/etc/apparmor.d/lai-jarvis-electron")
        userns_restricted = Path("/proc/sys/kernel/apparmor_restrict_unprivileged_userns")
        if sandbox.exists() and userns_restricted.exists() and not apparmor_profile.exists():
            try:
                restricted = userns_restricted.read_text().strip() == "1"
            except OSError:
                restricted = False
            st = sandbox.stat()
            if restricted and (st.st_uid != 0 or (st.st_mode & 0o4777) != 0o4755):
                script = paths.REPO_ROOT / "host-setup/11-apparmor-jarvis-electron.sh"
                raise LaiError(
                    "Ubuntu restricts unprivileged user namespaces for Electron. "
                    "Install the AppArmor userns profile once (no SUID-root binary):\n"
                    f"    sudo bash {script}"
                )
        health = f"http://{settings.listen_host}:{args.port}/api/health"
        if not stack.probe_http(health):
            if paths.JARVIS_SYSTEMD_UNIT.exists():
                term.info("starting lai-jarvis.service...")
                subprocess.run(["systemctl", "--user", "start", "lai-jarvis"], check=False)
                stack.wait_http(health, timeout_s=10.0)
            else:
                term.warn(
                    f"J.A.R.V.I.S. server is not answering on {health}; "
                    "run `lai jarvis` in another terminal or `lai jarvis --install-service`"
                )
        env = dict(os.environ)
        env["LAI_JARVIS_PORT"] = str(args.port)
        env["LAI_REPO_ROOT"] = str(paths.REPO_ROOT)
        env["LAI_JARVIS_DESKTOP_PIDFILE"] = str(paths.JARVIS_DESKTOP_PIDFILE)
        argv = [str(electron_bin), str(desktop_dir)]
        if getattr(args, "_detach_desktop", False):
            subprocess.Popen(
                argv, env=env,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            term.info(f"launched J.A.R.V.I.S. desktop HUD ({desktop_dir})")
            return 0
        term.info(f"launching J.A.R.V.I.S. desktop HUD ({desktop_dir})")
        os.execve(argv[0], argv, env)
        return 0  # not reached

    py = _find_jarvis_python()
    secret, created = _ensure_opencode_password(secret_file)
    if created:
        term.info(f"generated JARVIS access token in {secret_file}:")
        print(f"    {secret}")

    env = dict(os.environ)
    existing_py = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{paths.REPO_ROOT}:{existing_py}" if existing_py else str(paths.REPO_ROOT)
    env["LAI_JARVIS_PORT"] = str(args.port)
    env["LAI_JARVIS_HOST"] = settings.listen_host

    argv = [
        py, "-m", "uvicorn", "jarvis.server.app:app",
        "--host", settings.listen_host,
        "--port", str(args.port),
    ]
    term.info(f"starting J.A.R.V.I.S. HUD server on http://{settings.listen_host}:{args.port}")
    print(f"{term.DIM}{render.shell_join(argv)}{term.RESET}\n", flush=True)
    os.execve(argv[0], argv, env)
    return 0  # not reached


def cmd_webui(app: App, args: argparse.Namespace) -> int:
    """Open Open WebUI in the desktop browser, starting it via Compose if down."""
    host = app.registry.settings.listen_host
    url = f"http://{host}:{args.port}/"
    health = f"http://{host}:{args.port}/health"
    if args.url_only:
        print(url)
        return 0
    if not stack.probe_http(health):
        stack.notify("LAI Chat", "Starting Open WebUI...")
        stack.compose_run(paths.COMPOSE_FILE, paths.OPEN_WEBUI_SECRET_FILE, ["up", "-d", "open-webui"])
        stack.wait_http(health, timeout_s=60.0)
    if not stack.open_url(url):
        print(url)
    return 0


def cmd_stack(app: App, args: argparse.Namespace) -> int:
    """Manage the full local AI stack: llama-swap + Docker Compose companions."""
    action = args.stack_action
    if action == "up":
        if not app.proxy.healthy():
            app.service.start()
        stack.compose_run(paths.COMPOSE_FILE, paths.OPEN_WEBUI_SECRET_FILE, ["up", "-d"])
        return _print_stack_status(app)
    if action == "down":
        stack.compose_run(paths.COMPOSE_FILE, paths.OPEN_WEBUI_SECRET_FILE, ["stop"])
        if not args.keep_proxy:
            app.service.stop()
        return 0
    if action == "restart":
        stack.compose_run(paths.COMPOSE_FILE, paths.OPEN_WEBUI_SECRET_FILE, ["restart"])
        app.service.stop()
        time.sleep(1)
        app.service.start()
        return _print_stack_status(app)
    return _print_stack_status(app)


def _print_stack_status(app: App) -> int:
    settings = app.registry.settings
    rows = stack.collect_status(
        app.proxy,
        host=settings.listen_host,
        listen_port=settings.listen_port,
        opencode_port=DEFAULT_OPENCODE_PORT,
        mcpo_port=DEFAULT_MCPO_PORT,
        jarvis_port=DEFAULT_JARVIS_PORT,
        peers=app.registry.peers,
    )
    print(f"{term.BOLD}{'SERVICE':<14}{'STATE':<8}{'LOCAL URL':<26}DETAIL{term.RESET}")
    for row in rows:
        if row.up:
            state = _cell("up", 8, term.GREEN)
        else:
            colour = term.RED if row.name == "llama-swap" else term.DIM
            state = _cell("down", 8, colour)
        detail = f"{term.DIM}{row.detail}{term.RESET}" if row.detail else ""
        print(f"{row.name:<14}{state}{row.url:<26}{detail}")

    dns = stack.tailscale_dns_name()
    if dns:
        print(f"\n{term.DIM}tailscale ({dns}):{term.RESET}")
        print(f"  {term.DIM}jarvis: https://{dns}/   webui: https://{dns}:3443/   "
              f"code: https://{dns}:8443/   ldr: https://{dns}:5443/   swap: https://{dns}:9443/ui{term.RESET}")
    return 0 if rows[0].up else 1


# ===========================================================================
# Parser and main
# ===========================================================================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lai",
        description="Local AI control: generate, validate, run and test the inference stack.",
        epilog="Workflow after editing models.py: lai check && lai gen && lai restart && lai smoke <id>",
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name: str, handler, help_text: str, aliases: tuple[str, ...] = ()) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text, description=help_text, aliases=list(aliases))
        sub.set_defaults(handler=handler)
        return sub

    add("ls", cmd_ls, "list models: file present, card, loaded state", aliases=("list",))
    add("check", cmd_check, "validate models.py against known failures")

    gen = add("gen", cmd_gen, "generate gen/* and install opencode.json")
    gen.add_argument("--dry-run", action="store_true", help="show a diff of what would change; write nothing")
    gen.add_argument("--no-opencode", action="store_true", help="do not install the opencode config")
    gen.add_argument("--force", action="store_true", help="generate despite check failures")

    add("up", cmd_up, "start llama-swap")
    add("down", cmd_down, "stop llama-swap and every backend")
    add("restart", cmd_restart, "stop, then start llama-swap")
    add("status", cmd_status, "is the proxy up, and what is loaded")
    add("ps", cmd_ps, "models loaded right now")
    add("service", cmd_service, "install the systemd --user unit")
    add("ui", cmd_ui, "print the llama-swap web UI URL")

    logs = add("logs", cmd_logs, "proxy and backend logs")
    logs.add_argument("-f", "--follow", action="store_true", help="stream until interrupted")

    load = add("load", cmd_load, "load a model now instead of on first request")
    load.add_argument("model")

    unload = add("unload", cmd_unload, "free VRAM now (all models when no id is given)")
    unload.add_argument("model", nargs="?")

    run = add("run", cmd_run, "run one model in the foreground, bypassing the proxy (debugging)")
    run.add_argument("model")
    run.add_argument("--port", type=int, default=DEFAULT_RUN_PORT)

    add("env", cmd_env, "test the oneAPI/conda environment wrapper on its own")

    bench_cmd = add("bench", cmd_bench, "measure chat performance, list history or compare runs")
    bench_cmd.add_argument("target", metavar="MODEL|history|compare")
    bench_cmd.add_argument("ids", nargs="*", metavar="RUN")
    bench_cmd.add_argument("--profile", choices=("quick", "agent", "full"), default="quick")
    bench_cmd.add_argument("--runs", type=int, default=3)
    bench_cmd.add_argument("--timeout", type=int, default=900)
    bench_cmd.add_argument("--thinking", choices=("off", "default"), default="off")
    bench_cmd.add_argument("--url", help="standalone loopback HTTP server root")
    bench_cmd.add_argument("--context", type=int, help="standalone context limit")
    bench_cmd.add_argument("--switch-to", help="full only: unload, try another idle model, then return")
    bench_cmd.add_argument("--revision", help="standalone engine and weight revision")

    smoke_cmd = add("smoke", cmd_smoke, "acceptance ladder; run before any client uses a model")
    smoke_cmd.add_argument("model")
    smoke_cmd.add_argument("--timeout", type=int, default=300, help="seconds for the long-prefill rung")

    diag_cmd = add("diag", cmd_diag, "collect a read-only diagnostic bundle (services, VRAM, logs, events)")
    diag_cmd.add_argument("--since", default="2h", help="event window, e.g. 30m, 2h, 1d (default: 2h)")
    diag_cmd.add_argument("--limit", type=int, default=50, help="max recent events to include")
    diag_cmd.add_argument("--target", help="filter events to one model id or unit")
    diag_cmd.add_argument("--failures", action="store_true", help="include only failed events")
    diag_cmd.add_argument("--no-journal", action="store_true", help="skip journalctl tails for down units")
    diag_cmd.add_argument("--json", action="store_true", help="emit JSON instead of Markdown")
    diag_cmd.add_argument("--save", action="store_true", help="also write a timestamped JSON bundle")

    ldr = add("ldr", cmd_ldr, "start Local Deep Research web UI on loopback (via bin/ldr)")
    ldr.add_argument("ldr_args", nargs=argparse.REMAINDER, help="extra arguments passed through to LDR")

    oc = add("opencode", cmd_opencode, "start OpenCode web server on loopback for remote/phone access")
    oc.add_argument("dir", nargs="?", default=".", help="project directory to serve (default: current dir)")
    oc.add_argument("--port", type=int, default=DEFAULT_OPENCODE_PORT, help="loopback port (default: 4096)")
    oc.add_argument("--serve", action="store_true", help="use `opencode serve` instead of `opencode web`")
    oc.add_argument("--no-auth", action="store_true", help="disable HTTP Basic Auth (not recommended)")
    oc.add_argument("--show-password", action="store_true", help="print saved OpenCode password and exit")
    oc.add_argument("--set-password", action="store_true", help="prompt for a custom password and exit")
    oc.add_argument("--reset-password", action="store_true", help="rotate saved OpenCode password and exit")
    oc.add_argument("--install-service", action="store_true", help="install systemd --user unit and exit")
    oc.add_argument("--toggle", action="store_true", help="start/stop systemd --user unit (opens UI)")
    oc.add_argument("--no-open", action="store_true", help="with --toggle, do not open the UI in a browser")

    mcpo = add("mcpo", cmd_mcpo, "start mcpo MCP-to-HTTP bridge for Open WebUI (gen/mcpo.json)")
    mcpo.add_argument("--port", type=int, default=DEFAULT_MCPO_PORT, help="loopback port (default: 8002)")
    mcpo.add_argument("--install-service", action="store_true", help="install systemd --user unit and exit")
    mcpo.add_argument("--toggle", action="store_true", help="start/stop systemd --user unit (opens UI)")
    mcpo.add_argument("--no-open", action="store_true", help="with --toggle, do not open /docs in a browser")

    jv = add("jarvis", cmd_jarvis, "start J.A.R.V.I.S. HUD server or Electron desktop shell")
    jv.add_argument("--port", type=int, default=DEFAULT_JARVIS_PORT, help="loopback port (default: 3100)")
    jv.add_argument("--desktop", action="store_true", help="launch the Electron desktop HUD window")
    jv.add_argument(
        "--desktop-toggle", action="store_true",
        help="open or close the Electron desktop HUD window (for Super+Alt+J hotkey)",
    )
    jv.add_argument("--show-secret", action="store_true", help="print saved JARVIS access token and exit")
    jv.add_argument("--reset-secret", action="store_true", help="rotate saved JARVIS access token and exit")
    jv.add_argument("--install-service", action="store_true", help="install systemd --user unit and exit")
    jv.add_argument("--toggle", action="store_true", help="start/stop systemd --user unit (opens HUD)")
    jv.add_argument("--no-open", action="store_true", help="with --toggle, do not open the HUD in a browser")

    webui = add("webui", cmd_webui, "open Open WebUI in your browser (starts Compose if down)",
                aliases=("chat",))
    webui.add_argument("--port", type=int, default=DEFAULT_WEBUI_PORT, help="loopback port (default: 3000)")
    webui.add_argument("--url-only", action="store_true", help="print the local URL without opening browser")

    st = add("stack", cmd_stack, "manage full stack: llama-swap + Compose (SearXNG, Open WebUI, Speaches)")
    st.add_argument("stack_action", nargs="?", default="status", choices=("status", "up", "down", "restart"))
    st.add_argument("--keep-proxy", action="store_true", help="with `down`, leave llama-swap running")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)  # `lai ls | head` is not an error
    try:
        return args.handler(App(), args)
    except LaiError as exc:
        term.error(str(exc))
        return 1
    except KeyboardInterrupt:
        return 130


# ===========================================================================
# Helpers
# ===========================================================================


def _cell(text: str, width: int, colour: str) -> str:
    """Pad to the visible width before colouring, so escape codes don't skew columns."""
    return f"{colour}{text:<{width}}{term.RESET if colour else ''}"


def _print_findings(findings: list[checks.Finding], model_count: int) -> None:
    for finding in findings:
        colour = term.RED if finding.severity is checks.Severity.ERROR else term.YELLOW
        print(f"{colour}{finding.severity.value}{term.RESET} {finding}")
    if not checks.has_errors(findings):
        print(f"{term.GREEN}ok{term.RESET} {model_count} enabled models, no blocking problems")


def _print_diff(path: Path, new: str) -> bool:
    old = path.read_text() if path.exists() else ""
    if old == new:
        return False
    diff = difflib.unified_diff(
        old.splitlines(keepends=True), new.splitlines(keepends=True),
        fromfile=str(path) if old else "/dev/null", tofile=str(path),
    )
    sys.stdout.writelines(diff)
    return True


def _write_if_changed(path: Path, content: str, *, executable: bool) -> bool:
    changed = not path.exists() or path.read_text() != content
    if changed:
        path.write_text(content)
    if executable:
        path.chmod(0o755)
    return changed


def _remove_stale_launchers(gen_dir: Path, current: set[Path]) -> None:
    for launcher in [
        *gen_dir.glob("vllm-*.sh"),
        *gen_dir.glob("strata-*.json"),
        *gen_dir.glob("llama-env-*.sh"),
        *gen_dir.glob("nemo-env-*.sh"),
        *gen_dir.glob("sd-env*.sh"),
    ]:
        if launcher not in current:
            launcher.unlink()
            term.info(f"removed {launcher} (model no longer enabled)")


def _install_user_unit(unit_path: Path, unit_name: str, content: str) -> None:
    unit_path.parent.mkdir(parents=True, exist_ok=True)
    unit_path.write_text(content)
    term.info(f"wrote {unit_path}")
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)


def _install_opencode(dest: Path, content: str) -> None:
    if dest.exists() and dest.read_text() == content:
        term.info(f"{dest} unchanged")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        # Back up only when something would be lost: hand edits made since the
        # last `lai gen` belong in Settings.opencode_extra instead.
        backup = dest.with_name(f"{dest.name}.bak.{int(time.time())}")
        shutil.copy2(dest, backup)
        term.info(f"backed up the previous config to {backup}")
    dest.write_text(content)
    term.info(f"installed {dest} (restart opencode if a model was added)")


if __name__ == "__main__":
    sys.exit(main())
