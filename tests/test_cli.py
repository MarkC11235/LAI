"""Command wiring against a temporary registry and gen directory."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pytest

from lai import LaiError, cli

REGISTRY = '''
from pathlib import Path
from lai.schema import Model, Settings

ROOT = Path({root!r})
SETTINGS = Settings(
    llama_server=ROOT / "bin/llama-server",
    oneapi_setvars=ROOT / "setvars.sh",
    cards={{"SYCL0": 31.0, "SYCL1": 32.0}},
    model_dir=ROOT / "models",
    opencode_config=ROOT / "config/opencode.json",
    default_model="a",
    small_model="a",
)
MODELS = [
    Model(id="a", name="A", weights="a.gguf", context=65536, vram_gb=20, device="SYCL1"),
    Model(id="v", name="V", weights="v/config.json", context=32768, vram_gb=28, device="SYCL0",
          engine="vllm", launcher='vllm serve --max-model-len "$CONTEXT" --served-model-name "$MODEL_ID"'),
]
'''


@pytest.fixture
def app(tmp_path: Path) -> cli.App:
    for relative in ("bin/llama-server", "setvars.sh", "models/a.gguf", "models/v/config.json"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    (tmp_path / "models.py").write_text(REGISTRY.format(root=str(tmp_path)))
    return cli.App(registry_file=tmp_path / "models.py", gen_dir=tmp_path / "gen")


def gen_args(**overrides) -> argparse.Namespace:
    return argparse.Namespace(**{"dry_run": False, "no_opencode": False, "force": False, **overrides})


def test_gen_writes_artifacts_and_installs_opencode(app, capsys):
    assert cli.cmd_gen(app, gen_args()) == 0
    assert sorted(p.name for p in app.gen_dir.iterdir()) == [
        "llama-env.sh", "llama-swap.yaml", "opencode.json", "vllm-v.sh"]
    assert os.access(app.gen_dir / "vllm-v.sh", os.X_OK)
    installed = app.registry.settings.opencode_config
    assert installed.read_text() == (app.gen_dir / "opencode.json").read_text()
    assert "lai restart" in capsys.readouterr().out


def test_second_gen_changes_nothing_and_makes_no_backup(app, capsys):
    cli.cmd_gen(app, gen_args())
    capsys.readouterr()
    cli.cmd_gen(app, gen_args())
    out = capsys.readouterr().out
    assert "wrote" not in out and "lai restart" not in out and "unchanged" in out
    assert not list(app.registry.settings.opencode_config.parent.glob("*.bak.*"))


def test_hand_edited_opencode_config_is_backed_up(app):
    cli.cmd_gen(app, gen_args())
    installed = app.registry.settings.opencode_config
    installed.write_text("{}\n")
    cli.cmd_gen(app, gen_args())
    backups = list(installed.parent.glob("opencode.json.bak.*"))
    assert len(backups) == 1 and backups[0].read_text() == "{}\n"


def test_dry_run_writes_nothing(app, capsys):
    assert cli.cmd_gen(app, gen_args(dry_run=True)) == 0
    assert not app.gen_dir.exists()
    assert "+++ " in capsys.readouterr().out


def test_gen_refuses_on_check_errors_unless_forced(app):
    (app.registry.settings.model_dir / "a.gguf").unlink()
    with pytest.raises(LaiError, match="check failed"):
        cli.cmd_gen(app, gen_args())
    assert cli.cmd_gen(app, gen_args(force=True)) == 0


def test_stale_vllm_launchers_are_removed(app):
    app.gen_dir.mkdir()
    stale = app.gen_dir / "vllm-removed-model.sh"
    stale.write_text("")
    cli.cmd_gen(app, gen_args(no_opencode=True))
    assert not stale.exists()

def test_stale_model_wrappers_are_removed(app):
    app.gen_dir.mkdir()
    stale = app.gen_dir / "llama-env-no-longer-forked.sh"
    stale.write_text("")
    cli.cmd_gen(app, gen_args(no_opencode=True))
    assert not stale.exists()
    assert (app.gen_dir / "llama-env.sh").exists()  # the shared wrapper matches no stale glob

def test_foreground_argv_substitutes_the_port(app):
    cli.cmd_gen(app, gen_args(no_opencode=True))
    argv = cli.foreground_argv(app, app.registry.get("a"), 8080)
    assert argv[0].endswith("gen/llama-env.sh")
    assert argv[argv.index("--port") + 1] == "8080"
    assert cli.foreground_argv(app, app.registry.get("v"), 8081)[1] == "8081"


def test_run_refuses_the_proxy_port(app):
    args = argparse.Namespace(model="a", port=9090)
    with pytest.raises(LaiError, match="listen port"):
        cli.cmd_run(app, args)


def test_parser_knows_every_command():
    parser = cli.build_parser()
    for argv in (["ls"], ["list"], ["check"], ["gen", "--dry-run"], ["up"], ["down"], ["restart"],
                 ["status"], ["ps"], ["service"], ["ui"], ["logs", "-f"], ["load", "a"], ["unload"],
                 ["run", "a", "--port", "8081"], ["env"], ["smoke", "a", "--timeout", "600"],
                 ["bench", "a"], ["bench", "history"], ["bench", "compare", "a", "b"],
                 ["ldr"], ["ldr", "--", "--debug"],
                 ["opencode"], ["opencode", "/tmp", "--port", "4097", "--serve", "--no-auth"],
                 ["opencode", "--show-password"], ["opencode", "--set-password"],
                 ["opencode", "--reset-password"],
                 ["opencode", "--install-service"], ["opencode", "--toggle", "--no-open"],
                 ["mcpo"], ["mcpo", "--port", "8003"], ["mcpo", "--install-service"],
                 ["mcpo", "--toggle", "--no-open"],
                 ["jarvis"], ["jarvis", "--port", "3101"], ["jarvis", "--desktop"],
                 ["jarvis", "--desktop-toggle"],
                 ["jarvis", "--show-secret"], ["jarvis", "--reset-secret"],
                 ["jarvis", "--install-service"], ["jarvis", "--toggle", "--no-open"],
                 ["webui"], ["chat", "--url-only"],
                 ["stack"], ["stack", "status"], ["stack", "up"], ["stack", "down", "--keep-proxy"],
                 ["stack", "restart"]):
        assert callable(parser.parse_args(argv).handler)


# --- ldr & opencode subcommands --------------------------------------------------


def test_ldr_execs_script_with_passthrough_args(app, tmp_path, monkeypatch):
    fake_ldr = tmp_path / "ldr"
    fake_ldr.write_text("#!/bin/sh\n")
    fake_ldr.chmod(0o755)
    monkeypatch.setattr(cli.paths, "LDR_SCRIPT", fake_ldr)
    captured: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(os, "execv", lambda path, argv: captured.append((path, argv)))

    cli.cmd_ldr(app, argparse.Namespace(ldr_args=["--", "--debug"]))
    assert captured == [(str(fake_ldr), [str(fake_ldr), "--debug"])]


def test_ldr_errors_when_script_missing(app, tmp_path, monkeypatch):
    monkeypatch.setattr(cli.paths, "LDR_SCRIPT", tmp_path / "missing-ldr")
    with pytest.raises(LaiError, match="missing or not executable"):
        cli.cmd_ldr(app, argparse.Namespace(ldr_args=[]))


def test_opencode_password_created_0600_reused_and_rotated(tmp_path):
    pw_file = tmp_path / "cfg/opencode.password"
    pw1, created1 = cli._ensure_opencode_password(pw_file)
    assert created1 and len(pw1) >= 16
    assert (pw_file.stat().st_mode & 0o777) == 0o600
    assert (pw_file.parent.stat().st_mode & 0o777) == 0o700

    pw2, created2 = cli._ensure_opencode_password(pw_file)
    assert not created2 and pw2 == pw1

    pw3, created3 = cli._ensure_opencode_password(pw_file, reset=True)
    assert created3 and pw3 != pw1
    assert pw_file.read_text().strip() == pw3


def test_opencode_show_and_reset_password(app, tmp_path, monkeypatch, capsys):
    pw_file = tmp_path / "opencode.password"
    monkeypatch.setattr(cli.paths, "OPENCODE_PASSWORD_FILE", pw_file)

    show_args = argparse.Namespace(
        show_password=True, set_password=False, reset_password=False, toggle=False,
    )
    with pytest.raises(LaiError, match="no saved password"):
        cli.cmd_opencode(app, show_args)

    reset_args = argparse.Namespace(
        show_password=False, set_password=False, reset_password=True, toggle=False,
    )
    assert cli.cmd_opencode(app, reset_args) == 0
    saved = pw_file.read_text().strip()
    assert saved in capsys.readouterr().out

    assert cli.cmd_opencode(app, show_args) == 0
    assert capsys.readouterr().out.strip() == saved

    answers = iter(["my-custom-pw", "my-custom-pw"])
    monkeypatch.setattr(cli.getpass, "getpass", lambda _prompt: next(answers))
    set_args = argparse.Namespace(
        show_password=False, set_password=True, reset_password=False, toggle=False,
    )
    assert cli.cmd_opencode(app, set_args) == 0
    assert pw_file.read_text().strip() == "my-custom-pw"
    assert (pw_file.stat().st_mode & 0o777) == 0o600


def test_opencode_execs_with_saved_password_and_loopback(app, tmp_path, monkeypatch):
    pw_file = tmp_path / "opencode.password"
    fake_bin = tmp_path / "opencode"
    fake_bin.write_text("#!/bin/sh\n")
    fake_bin.chmod(0o755)
    project = tmp_path / "proj"
    project.mkdir()

    monkeypatch.setattr(cli.paths, "OPENCODE_PASSWORD_FILE", pw_file)
    monkeypatch.setattr(cli, "_find_opencode", lambda: str(fake_bin))
    monkeypatch.setattr(app.proxy, "healthy", lambda: True)
    monkeypatch.delenv("OPENCODE_SERVER_PASSWORD", raising=False)

    chdir_to: list[Path] = []
    exec_call: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.setattr(os, "chdir", lambda p: chdir_to.append(Path(p)))
    monkeypatch.setattr(os, "execve", lambda path, argv, env: exec_call.append((path, argv, env)))

    args = argparse.Namespace(
        dir=str(project), port=4096, serve=False, no_auth=False,
        show_password=False, set_password=False, reset_password=False,
        install_service=False, toggle=False,
    )
    cli.cmd_opencode(app, args)

    assert chdir_to == [project.resolve()]
    assert len(exec_call) == 1
    path, argv, env = exec_call[0]
    assert path == str(fake_bin)
    assert argv == [str(fake_bin), "web", "--hostname", "127.0.0.1", "--port", "4096"]
    assert env["OPENCODE_SERVER_PASSWORD"] == pw_file.read_text().strip()


def test_opencode_no_auth_strips_password_and_serve_flag(app, tmp_path, monkeypatch):
    fake_bin = tmp_path / "opencode"
    fake_bin.write_text("#!/bin/sh\n")
    fake_bin.chmod(0o755)
    monkeypatch.setattr(cli, "_find_opencode", lambda: str(fake_bin))
    monkeypatch.setattr(app.proxy, "healthy", lambda: True)
    monkeypatch.setenv("OPENCODE_SERVER_PASSWORD", "from-env")

    exec_call: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.setattr(os, "chdir", lambda _p: None)
    monkeypatch.setattr(os, "execve", lambda path, argv, env: exec_call.append((path, argv, env)))

    args = argparse.Namespace(
        dir=str(tmp_path), port=4097, serve=True, no_auth=True,
        show_password=False, set_password=False, reset_password=False,
        install_service=False, toggle=False, no_open=True,
    )
    cli.cmd_opencode(app, args)
    _, argv, env = exec_call[0]
    assert argv == [str(fake_bin), "serve", "--hostname", "127.0.0.1", "--port", "4097"]
    assert "OPENCODE_SERVER_PASSWORD" not in env
    assert env["PATH"].startswith(str(cli.paths.NO_OPEN_BIN_DIR) + ":")
    assert env["BROWSER"] == "/bin/true"


def test_opencode_refuses_proxy_port_and_missing_dir(app, tmp_path):
    base = dict(
        serve=False, no_auth=False, show_password=False, set_password=False,
        reset_password=False, install_service=False, toggle=False,
    )
    with pytest.raises(LaiError, match="listen port"):
        cli.cmd_opencode(app, argparse.Namespace(dir=str(tmp_path), port=9090, **base))
    with pytest.raises(LaiError, match="not a directory"):
        cli.cmd_opencode(app, argparse.Namespace(dir=str(tmp_path / "nope"), port=4096, **base))


def test_opencode_install_service_and_toggle(app, tmp_path, monkeypatch):
    unit = tmp_path / "systemd/lai-opencode.service"
    pw_file = tmp_path / "cfg/opencode.password"
    monkeypatch.setattr(cli.paths, "OPENCODE_SYSTEMD_UNIT", unit)
    monkeypatch.setattr(cli.paths, "OPENCODE_PASSWORD_FILE", pw_file)
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **kw: None)

    args = argparse.Namespace(
        dir=str(tmp_path), port=4096, serve=False, no_auth=False,
        show_password=False, set_password=False, reset_password=False,
        install_service=True, toggle=False,
    )
    assert cli.cmd_opencode(app, args) == 0
    assert unit.exists() and "opencode --port 4096" in unit.read_text()
    assert pw_file.exists()

    toggled: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        cli.stack, "toggle_user_unit",
        lambda name, label, path, **kw: (toggled.append((name, kw.get("open_on_start"))), True)[1],
    )
    toggle_args = argparse.Namespace(
        **{**vars(args), "install_service": False, "toggle": True, "no_open": False},
    )
    assert cli.cmd_opencode(app, toggle_args) == 0
    assert toggled == [("lai-opencode", "http://127.0.0.1:4096/")]


def test_mcpo_execs_and_validates(app, tmp_path, monkeypatch):
    with pytest.raises(LaiError, match="listen port"):
        cli.cmd_mcpo(app, argparse.Namespace(port=9090, install_service=False, toggle=False))
    with pytest.raises(LaiError, match=r"mcpo\.json"):
        cli.cmd_mcpo(app, argparse.Namespace(port=8002, install_service=False, toggle=False))

    app.gen_dir.mkdir(parents=True, exist_ok=True)
    (app.gen_dir / "mcpo.json").write_text('{"mcpServers": {"ldr": {"command": "/bin/true", "args": []}}}\n')
    fake_bin = tmp_path / "mcpo"
    fake_bin.write_text("#!/bin/sh\n")
    fake_bin.chmod(0o755)
    monkeypatch.setattr(cli, "_find_mcpo", lambda: str(fake_bin))

    seen: list[list[str]] = []
    monkeypatch.setattr(os, "execv", lambda _path, argv: seen.append(argv))
    cli.cmd_mcpo(app, argparse.Namespace(port=8002, install_service=False, toggle=False))
    assert seen == [[
        str(fake_bin), "--host", "127.0.0.1", "--port", "8002",
        "--config", str(app.gen_dir / "mcpo.json"), "--hot-reload",
    ]]


def test_jarvis_execs_server_and_installs_service(app, tmp_path, monkeypatch):
    secret_file = tmp_path / "cfg/jarvis.secret"
    unit = tmp_path / "systemd/lai-jarvis.service"
    fake_py = tmp_path / "venv/bin/python"
    fake_py.parent.mkdir(parents=True)
    fake_py.write_text("#!/bin/sh\n")
    fake_py.chmod(0o755)

    monkeypatch.setattr(cli.paths, "JARVIS_SECRET_FILE", secret_file)
    monkeypatch.setattr(cli.paths, "JARVIS_SYSTEMD_UNIT", unit)
    monkeypatch.setattr(cli, "_find_jarvis_python", lambda: str(fake_py))
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **kw: None)

    base = dict(
        port=3100, desktop=False, desktop_toggle=False, show_secret=False,
        reset_secret=False, install_service=False, toggle=False, no_open=False,
    )
    assert cli.cmd_jarvis(app, argparse.Namespace(**{**base, "install_service": True})) == 0
    assert unit.exists() and "jarvis --port 3100" in unit.read_text()
    assert secret_file.exists()

    seen: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.setattr(os, "execve", lambda path, argv, env: seen.append((path, argv, env)))
    cli.cmd_jarvis(app, argparse.Namespace(**base))
    assert seen[0][0] == str(fake_py)
    assert seen[0][1][:4] == [str(fake_py), "-m", "uvicorn", "jarvis.server.app:app"]
    assert seen[0][2]["LAI_JARVIS_PORT"] == "3100"


def test_webui_opens_or_starts_compose(app, monkeypatch, capsys):
    assert cli.cmd_webui(app, argparse.Namespace(port=3000, url_only=True)) == 0
    assert capsys.readouterr().out.strip() == "http://127.0.0.1:3000/"

    started: list[list[str]] = []
    opened: list[str] = []
    monkeypatch.setattr(cli.stack, "probe_http", lambda _url: False)
    monkeypatch.setattr(cli.stack, "notify", lambda _t, _b: None)
    monkeypatch.setattr(cli.stack, "compose_run", lambda _cf, _sf, args: started.append(args))
    monkeypatch.setattr(cli.stack, "wait_http", lambda _url, **kw: True)
    monkeypatch.setattr(cli.stack, "open_url", lambda u: (opened.append(u), True)[1])

    assert cli.cmd_webui(app, argparse.Namespace(port=3000, url_only=False)) == 0
    assert started == [["up", "-d", "open-webui"]]
    assert opened == ["http://127.0.0.1:3000/"]


def test_stack_status_and_down_keep_proxy(app, monkeypatch, capsys):
    rows = [
        cli.stack.ServiceStatus("llama-swap", "http://127.0.0.1:9090", True, "idle"),
        cli.stack.ServiceStatus("open-webui", "http://127.0.0.1:3000", True),
    ]
    monkeypatch.setattr(cli.stack, "collect_status", lambda *a, **kw: rows)
    monkeypatch.setattr(cli.stack, "tailscale_dns_name", lambda: "box.tail.ts.net")

    assert cli.cmd_stack(app, argparse.Namespace(stack_action="status", keep_proxy=False)) == 0
    out = capsys.readouterr().out
    assert "llama-swap" in out and "open-webui" in out and "https://box.tail.ts.net/" in out

    compose_calls: list[list[str]] = []
    stopped: list[bool] = []
    monkeypatch.setattr(cli.stack, "compose_run", lambda _cf, _sf, args: compose_calls.append(args))
    monkeypatch.setattr(app.service, "stop", lambda: stopped.append(True))

    assert cli.cmd_stack(app, argparse.Namespace(stack_action="down", keep_proxy=True)) == 0
    assert compose_calls == [["stop"]] and stopped == []


def test_sd_cpp_gen_and_foreground_argv(tmp_path):
    for rel in ("bin/llama-server", "bin/sd-server", "setvars.sh", "models/a.gguf", "models/z/z.gguf"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("")
    (tmp_path / "models.py").write_text(
        f"""
from pathlib import Path
from lai.schema import Model, Settings

ROOT = Path({str(tmp_path)!r})
SETTINGS = Settings(
    llama_server=ROOT / "bin/llama-server",
    sd_server=ROOT / "bin/sd-server",
    oneapi_setvars=ROOT / "setvars.sh",
    cards={{"SYCL0": 31.0, "SYCL1": 32.0}},
    model_dir=ROOT / "models",
    opencode_config=ROOT / "config/opencode.json",
    default_model="a",
    small_model="a",
)
MODELS = [
    Model(id="a", name="A", weights="a.gguf", context=65536, vram_gb=20, device="SYCL0"),
    Model(id="z", name="Z", weights="z/z.gguf", context=0, tools=False, vram_gb=14,
          device="SYCL1", engine="sd.cpp", modality="image"),
]
"""
    )
    sd_app = cli.App(registry_file=tmp_path / "models.py", gen_dir=tmp_path / "gen")
    assert cli.cmd_gen(sd_app, gen_args(no_opencode=True)) == 0
    assert (sd_app.gen_dir / "sd-env.sh").exists()
    argv = cli.foreground_argv(sd_app, sd_app.registry.get("z"), 8082)
    assert argv[0].endswith("gen/sd-env.sh")
    assert argv[argv.index("--listen-port") + 1] == "8082"



def test_bench_registry_configuration(app, monkeypatch):
    from lai import bench
    from lai.proxy import Response

    monkeypatch.setattr(app.proxy, "running", lambda: Response(200, '{"running":[]}'))
    monkeypatch.setattr(app.host, "llama_build", lambda *args: 12974)

    def run(proxy, config):
        assert proxy is app.proxy
        assert config["weights"] == "a.gguf"
        assert config["context"] == 65536
        assert config["device"] == "SYCL1"
        assert config["build"] == 12974
        assert not config["resident"]
        return 0

    monkeypatch.setattr(bench, "run", run)
    args = cli.build_parser().parse_args(["bench", "a"])
    assert args.handler(app, args) == 0
