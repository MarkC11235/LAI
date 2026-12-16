"""Run a project's own tests and lint in a mission worktree, for J.A.R.V.I.S.'s reviews.

The commands come from settings (`worktree_check_commands`, per project) or are
detected from files in the worktree; the model never supplies a command. They
run the worker's code, as the worker itself already did through OpenCode's bash
tool, so this adds no capability the agent lacked. CPU only, bounded by a
timeout, with the whole process group killed on expiry.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

CHECK_TIMEOUT_S = 300
_OUTPUT_TAIL_CHARS = 2500
# Exit codes meaning the command itself is missing, not that a check failed.
_UNAVAILABLE_CODES = (126, 127)


def detect_check_commands(worktree: Path) -> list[str]:
    """Guess a project's checks from its files, most specific first."""
    commands: list[str] = []
    if (worktree / "test.sh").is_file():
        commands.append("bash test.sh")
    makefile = worktree / "Makefile"
    if not commands and makefile.is_file():
        text = makefile.read_text(errors="replace")
        if any(line.startswith("test:") for line in text.splitlines()):
            commands.append("make test")
    package = worktree / "package.json"
    if not commands and package.is_file():
        try:
            scripts = json.loads(package.read_text()).get("scripts") or {}
        except (ValueError, OSError):
            scripts = {}
        test_script = str(scripts.get("test") or "")
        # npm init's placeholder only prints an error and exits 1
        if test_script and "no test specified" not in test_script:
            commands.append("npm test --silent")
    pyproject = worktree / "pyproject.toml"
    py_text = pyproject.read_text(errors="replace") if pyproject.is_file() else ""
    if not commands and (
        "[tool.pytest" in py_text
        or (worktree / "pytest.ini").is_file()
        or any((worktree / "tests").glob("test_*.py"))
    ):
        commands.append("python3 -m pytest -q")
    if "[tool.ruff" in py_text or (worktree / "ruff.toml").is_file():
        commands.append("ruff check .")
    return commands


def _tail(text: str) -> str:
    return text if len(text) <= _OUTPUT_TAIL_CHARS else "…" + text[-_OUTPUT_TAIL_CHARS:]


def run_command(worktree: Path, command: str, *, timeout: int = CHECK_TIMEOUT_S) -> dict[str, Any]:
    start = time.monotonic()
    # Commands come from settings or detection, never from the model.
    proc = subprocess.Popen(
        ["bash", "-c", command],
        cwd=worktree,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        output, _ = proc.communicate(timeout=timeout)
        code = proc.returncode
        timed_out = False
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        output, _ = proc.communicate()
        code = None
        timed_out = True
    return {
        "command": command,
        "exit_code": code,
        "passed": code == 0,
        "unavailable": code in _UNAVAILABLE_CODES,
        "timed_out": timed_out,
        "duration_s": round(time.monotonic() - start, 1),
        "output_tail": _tail(output or ""),
    }


def run_worktree_checks(
    worktree: Path,
    *,
    project: str,
    overrides: dict[str, Any] | None = None,
    timeout: int = CHECK_TIMEOUT_S,
) -> dict[str, Any]:
    """Run the configured or detected checks in a worktree and summarise the results."""
    if not worktree.is_dir():
        return {"ok": False, "error": f"Worktree not found: {worktree}"}
    configured = (overrides or {}).get(project)
    if isinstance(configured, str):
        configured = [configured]
    commands = [str(c) for c in configured] if configured else detect_check_commands(worktree)
    if not commands:
        return {
            "ok": True,
            "worktree": str(worktree),
            "commands": [],
            "results": [],
            "all_passed": None,
            "note": (
                "No checks found (no test.sh, Makefile test target, npm test script, pytest or ruff "
                "config). Review the diff on its own, or set worktree_check_commands for this project."
            ),
        }
    results = [run_command(worktree, cmd, timeout=timeout) for cmd in commands]
    ran = [r for r in results if not r["unavailable"]]
    return {
        "ok": True,
        "worktree": str(worktree),
        "source": "settings" if configured else "detected",
        "commands": commands,
        "results": results,
        "all_passed": all(r["passed"] for r in ran) if ran else None,
    }
