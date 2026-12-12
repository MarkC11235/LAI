"""Read-only project file and git inspection tools for direct J.A.R.V.I.S. Q&A."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from jarvis.server.db import JarvisDB
from jarvis.server.opencode import OpenCodeClient


def read_project_file(
    db: JarvisDB,
    opencode: OpenCodeClient,
    args: dict[str, Any],
) -> dict[str, Any]:
    settings = db.get_settings()
    project_dir = Path(
        opencode.resolve_project_dir(
            str(args.get("project", "")),
            str(settings["projects_root"]),
        )
    ).resolve()
    rel = str(args.get("path", "")).strip()
    if not rel:
        raise ValueError("path cannot be empty")
    target = (project_dir / rel).resolve()
    if not target.is_relative_to(project_dir):
        raise ValueError("Refusing to read path outside the project directory.")
    if not target.is_file():
        raise ValueError(f"File not found: {rel}")

    start_line = max(1, int(args.get("start_line") or 1))
    max_lines = max(1, min(int(args.get("max_lines") or 160), 300))
    raw = target.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    total = len(lines)
    sliced = lines[start_line - 1 : start_line - 1 + max_lines]
    numbered = "\n".join(f"{start_line + i}: {line}" for i, line in enumerate(sliced))
    if len(numbered) > 10000:
        numbered = numbered[:10000] + "\n...[truncated]"
    return {
        "project": project_dir.name,
        "path": str(target.relative_to(project_dir)),
        "start_line": start_line,
        "end_line": min(total, start_line + len(sliced) - 1),
        "total_lines": total,
        "content": numbered,
    }


def inspect_project_git(
    db: JarvisDB,
    opencode: OpenCodeClient,
    args: dict[str, Any],
) -> dict[str, Any]:
    settings = db.get_settings()
    project_dir = Path(
        opencode.resolve_project_dir(
            str(args.get("project", "")),
            str(settings["projects_root"]),
        )
    ).resolve()

    def _git(*git_args: str) -> str:
        proc = subprocess.run(
            ["git", "-C", str(project_dir), *git_args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else proc.stderr.strip()

    diff_file = str(args.get("diff_file") or "").strip()
    if diff_file:
        target = (project_dir / diff_file).resolve()
        if not target.is_relative_to(project_dir):
            raise ValueError("diff_file must stay inside the project directory.")
        diff_text = _git("diff", "--", str(target.relative_to(project_dir)))[:6000]
    else:
        full_diff = _git("diff")
        suffix = "\n...[truncated; pass diff_file for full diff]" if len(full_diff) > 4000 else ""
        diff_text = full_diff[:4000] + suffix

    return {
        "project": project_dir.name,
        "project_dir": str(project_dir),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "status": _git("status", "--short") or "(clean working tree)",
        "recent_commits": _git("log", "-n", "5", "--oneline"),
        "diff_stat": _git("diff", "--stat"),
        "diff": diff_text,
    }
