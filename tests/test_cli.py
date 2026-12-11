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
                 ["ldr"], ["ldr", "--", "--debug"],
                 ["opencode"], ["opencode", "/tmp", "--port", "4097", "--serve", "--no-auth"],
                 ["opencode", "--show-password"], ["opencode", "--reset-password"]):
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

    show_args = argparse.Namespace(show_password=True, reset_password=False)
    with pytest.raises(LaiError, match="no saved password"):
        cli.cmd_opencode(app, show_args)

    reset_args = argparse.Namespace(show_password=False, reset_password=True)
    assert cli.cmd_opencode(app, reset_args) == 0
    saved = pw_file.read_text().strip()
    assert saved in capsys.readouterr().out

    assert cli.cmd_opencode(app, show_args) == 0
    assert capsys.readouterr().out.strip() == saved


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
        show_password=False, reset_password=False,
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
        show_password=False, reset_password=False,
    )
    cli.cmd_opencode(app, args)
    _, argv, env = exec_call[0]
    assert argv == [str(fake_bin), "serve", "--hostname", "127.0.0.1", "--port", "4097"]
    assert "OPENCODE_SERVER_PASSWORD" not in env


def test_opencode_refuses_proxy_port_and_missing_dir(app, tmp_path):
    base = dict(serve=False, no_auth=False, show_password=False, reset_password=False)
    with pytest.raises(LaiError, match="listen port"):
        cli.cmd_opencode(app, argparse.Namespace(dir=str(tmp_path), port=9090, **base))
    with pytest.raises(LaiError, match="not a directory"):
        cli.cmd_opencode(app, argparse.Namespace(dir=str(tmp_path / "nope"), port=4096, **base))
