"""Read-only project file and git inspection tools for direct J.A.R.V.I.S. Q&A."""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from jarvis.server.db import JarvisDB
from jarvis.server.opencode import OpenCodeClient

_IGNORED_DIRS = frozenset({
    ".git",
    "node_modules",
    "__pycache__",
    "dist",
    "build",
    "gen",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    ".next",
    ".cache",
})


def _is_ignored_dir(name: str) -> bool:
    return name in _IGNORED_DIRS or name.startswith(".venv")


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


def list_project_files(
    db: JarvisDB,
    opencode: OpenCodeClient,
    args: dict[str, Any],
) -> dict[str, Any]:
    """List files and subdirectories inside a project (read-only, skips build/venv noise)."""
    settings = db.get_settings()
    project_dir = Path(
        opencode.resolve_project_dir(
            str(args.get("project", "")),
            str(settings["projects_root"]),
        )
    ).resolve()
    rel = str(args.get("path") or "").strip()
    root = (project_dir / rel).resolve() if rel else project_dir
    if not root.is_relative_to(project_dir):
        raise ValueError("Refusing to list path outside the project directory.")
    if not root.is_dir():
        raise ValueError(f"Directory not found: {rel or '.'}")

    pattern = str(args.get("glob") or "").strip()
    max_depth = max(1, min(int(args.get("max_depth") or 3), 6))
    max_entries = max(1, min(int(args.get("max_entries") or 120), 300))

    entries: list[str] = []
    truncated = False
    base_depth = len(root.parts)

    for dirpath, dirnames, filenames in os.walk(root):
        cur = Path(dirpath)
        depth = len(cur.parts) - base_depth
        dirnames[:] = sorted(d for d in dirnames if not _is_ignored_dir(d))
        if depth >= max_depth:
            dirnames[:] = []

        if not pattern:
            for d in dirnames:
                rel_d = str((cur / d).relative_to(project_dir)) + "/"
                entries.append(rel_d)
                if len(entries) >= max_entries:
                    truncated = True
                    break
            if truncated:
                break

        for f in sorted(filenames):
            if pattern and not fnmatch.fnmatch(f, pattern):
                continue
            rel_f = str((cur / f).relative_to(project_dir))
            entries.append(rel_f)
            if len(entries) >= max_entries:
                truncated = True
                break
        if truncated:
            break

    return {
        "project": project_dir.name,
        "path": str(root.relative_to(project_dir)) if root != project_dir else ".",
        "glob": pattern or None,
        "count": len(entries),
        "truncated": truncated,
        "entries": entries,
    }


def search_project_code(
    db: JarvisDB,
    opencode: OpenCodeClient,
    args: dict[str, Any],
) -> dict[str, Any]:
    """Search code across a project directory (read-only regex/literal search via rg or Python)."""
    settings = db.get_settings()
    project_dir = Path(
        opencode.resolve_project_dir(
            str(args.get("project", "")),
            str(settings["projects_root"]),
        )
    ).resolve()
    query = str(args.get("query") or "").strip()
    if not query:
        raise ValueError("query cannot be empty")
    rel = str(args.get("path") or "").strip()
    target = (project_dir / rel).resolve() if rel else project_dir
    if not target.is_relative_to(project_dir):
        raise ValueError("Refusing to search path outside the project directory.")
    if not target.exists():
        raise ValueError(f"Path not found: {rel or '.'}")

    file_glob = str(args.get("glob") or "").strip()
    case_sensitive = bool(args.get("case_sensitive", False))
    max_matches = max(1, min(int(args.get("max_matches") or 40), 100))

    matches: list[dict[str, Any]] = []
    truncated = False

    rg_bin = shutil.which("rg")
    if rg_bin:
        cmd = [
            rg_bin,
            "--no-heading",
            "--line-number",
            "--color", "never",
            "--max-filesize", "512K",
            "--glob", "!**/.git/**",
            "--glob", "!**/node_modules/**",
            "--glob", "!**/.venv*/**",
            "--glob", "!**/__pycache__/**",
            "--glob", "!**/dist/**",
            "--glob", "!**/gen/**",
        ]
        if not case_sensitive:
            cmd.append("--ignore-case")
        if file_glob:
            cmd.extend(["--glob", file_glob])
        cmd.extend(["--", query, str(target)])
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=12, check=False)
        for line in proc.stdout.splitlines():
            parts = line.split(":", 2)
            if len(parts) < 3:
                continue
            fpath, lineno_s, snippet = parts
            try:
                rel_p = str(Path(fpath).resolve().relative_to(project_dir))
                lineno = int(lineno_s)
            except (ValueError, OSError):
                continue
            matches.append({"path": rel_p, "line": lineno, "text": snippet.strip()[:240]})
            if len(matches) >= max_matches:
                truncated = True
                break
    else:
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            rx = re.compile(query, flags)
        except re.error:
            rx = re.compile(re.escape(query), flags)

        files_to_scan: list[Path] = []
        if target.is_file():
            files_to_scan.append(target)
        else:
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(d for d in dirnames if not _is_ignored_dir(d))
                for fname in sorted(filenames):
                    if file_glob and not fnmatch.fnmatch(fname, file_glob):
                        continue
                    files_to_scan.append(Path(dirpath) / fname)

        for fpath in files_to_scan:
            try:
                if fpath.stat().st_size > 512 * 1024:
                    continue
                raw = fpath.read_bytes()
                if b"\x00" in raw[:4096]:
                    continue
                text = raw.decode("utf-8", errors="replace")
            except OSError:
                continue
            rel_p = str(fpath.relative_to(project_dir))
            for idx, ln in enumerate(text.splitlines(), start=1):
                if rx.search(ln):
                    matches.append({"path": rel_p, "line": idx, "text": ln.strip()[:240]})
                    if len(matches) >= max_matches:
                        truncated = True
                        break
            if truncated:
                break

    return {
        "project": project_dir.name,
        "query": query,
        "path": str(target.relative_to(project_dir)) if target != project_dir else ".",
        "glob": file_glob or None,
        "count": len(matches),
        "truncated": truncated,
        "matches": matches,
    }
