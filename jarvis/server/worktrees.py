"""Isolated git worktree lifecycle for concurrent J.A.R.V.I.S. coding agents.

All worktrees live under ``<projects_root>/.jarvis-worktrees/<repo>/<slug>-<id>`` so
they stay inside ``projects_root`` (preserving OpenCode and read-only tool confinement)
while keeping hidden from ``list_projects()``.
"""

from __future__ import annotations

import re
import subprocess
import uuid
from pathlib import Path
from typing import Any

WORKTREE_ROOT_NAME = ".jarvis-worktrees"
_SLUG_RE = re.compile(r"[^a-z0-9]+")


class WorktreeError(RuntimeError):
    """Raised when a git worktree operation cannot be completed safely."""


def _git(cwd: Path, *args: str, timeout: float = 20.0) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        subcmd = args[0] if args else "command"
        raise WorktreeError(f"git {subcmd} timed out after {timeout:.0f}s in '{cwd}'") from exc


def _slugify(raw: str, max_len: int = 28) -> str:
    cleaned = _SLUG_RE.sub("-", raw.strip().lower()).strip("-")
    return (cleaned[:max_len].strip("-") or "task")


def is_git_repo(repo_dir: Path) -> bool:
    if not repo_dir.is_dir():
        return False
    res = _git(repo_dir, "rev-parse", "--is-inside-work-tree")
    return res.returncode == 0 and res.stdout.strip() == "true"


def worktrees_root(projects_root: Path) -> Path:
    return projects_root.expanduser().resolve() / WORKTREE_ROOT_NAME


def _assert_managed_worktree(worktree_dir: Path, projects_root: Path) -> Path:
    root = worktrees_root(projects_root)
    resolved = worktree_dir.expanduser().resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise WorktreeError(
            f"Refusing to modify unmanaged path '{worktree_dir}' (outside {root})."
        )
    return resolved


def create_worktree(
    repo_dir: Path,
    projects_root: Path,
    slug: str,
    *,
    base_ref: str | None = None,
) -> dict[str, str]:
    """Create an isolated git branch + worktree for a coding agent."""
    repo = repo_dir.expanduser().resolve()
    if not is_git_repo(repo):
        raise WorktreeError(f"'{repo}' is not a git repository; cannot create an isolated worktree.")

    head = _git(repo, "rev-parse", "--verify", base_ref or "HEAD")
    if head.returncode != 0:
        raise WorktreeError(
            f"Repository '{repo.name}' has no resolvable commit for '{base_ref or 'HEAD'}': "
            f"{head.stderr.strip()}"
        )
    base_commit = head.stdout.strip()

    branch_res = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    base_branch = branch_res.stdout.strip() if branch_res.returncode == 0 else "HEAD"

    tag = f"{_slugify(slug)}-{uuid.uuid4().hex[:6]}"
    branch_name = f"jarvis/{tag}"
    wt_dir = worktrees_root(projects_root) / repo.name / tag
    wt_dir.parent.mkdir(parents=True, exist_ok=True)

    add = _git(repo, "worktree", "add", "-b", branch_name, str(wt_dir), base_commit)
    if add.returncode != 0:
        raise WorktreeError(f"git worktree add failed: {add.stderr.strip() or add.stdout.strip()}")

    return {
        "repo_dir": str(repo),
        "worktree_dir": str(wt_dir.resolve()),
        "branch_name": branch_name,
        "base_branch": base_branch,
        "base_commit": base_commit,
    }


def check_merge_conflicts(
    repo_dir: Path,
    branch_name: str,
    *,
    target_ref: str = "HEAD",
) -> dict[str, Any]:
    """Run a zero-side-effect merge conflict dry-run via `git merge-tree --write-tree`."""
    repo = repo_dir.expanduser().resolve()
    res = _git(repo, "merge-tree", "--write-tree", "--name-only", target_ref, branch_name)
    if res.returncode == 0:
        return {"clean": True, "conflicts": []}

    # git merge-tree prints tree OID on line 1, then conflicting paths, then blank line + messages
    conflicts: list[str] = []
    lines = [ln.strip() for ln in res.stdout.splitlines()]
    for ln in lines[1:]:
        if not ln:
            break
        if not ln.startswith("CONFLICT") and not ln.startswith("Auto-merging"):
            conflicts.append(ln)
    if not conflicts:
        for ln in lines:
            if "CONFLICT" in ln:
                conflicts.append(ln)
    return {
        "clean": False,
        "conflicts": conflicts or [res.stderr.strip() or "merge conflict detected"],
    }


def inspect_worktree(
    repo_dir: Path,
    worktree_dir: Path,
    branch_name: str,
    base_commit: str,
    *,
    target_ref: str = "HEAD",
) -> dict[str, Any]:
    """Return commit log, uncommitted status, diff stat, preview, and merge-conflict dry-run."""
    repo = repo_dir.expanduser().resolve()
    wt = worktree_dir.expanduser().resolve()
    exists = wt.is_dir()

    branch_check = _git(repo, "rev-parse", "--verify", f"refs/heads/{branch_name}")
    branch_exists = branch_check.returncode == 0

    uncommitted_lines: list[str] = []
    commits: list[str] = []
    diff_stat = ""
    diff_preview = ""

    if exists:
        st = _git(wt, "status", "--porcelain")
        if st.returncode == 0 and st.stdout.strip():
            uncommitted_lines = [ln for ln in st.stdout.splitlines() if ln.strip()]
        if base_commit:
            log = _git(wt, "log", "--oneline", f"{base_commit}..HEAD")
            if log.returncode == 0 and log.stdout.strip():
                commits = [ln.strip() for ln in log.stdout.splitlines() if ln.strip()]
            stat = _git(wt, "diff", "--stat", base_commit)
            if stat.returncode == 0:
                diff_stat = stat.stdout.strip()
            diff = _git(wt, "diff", base_commit)
            if diff.returncode == 0:
                raw = diff.stdout
                diff_preview = raw[:5000] + ("\n...[truncated]" if len(raw) > 5000 else "")
    elif branch_exists and base_commit:
        log = _git(repo, "log", "--oneline", f"{base_commit}..{branch_name}")
        if log.returncode == 0 and log.stdout.strip():
            commits = [ln.strip() for ln in log.stdout.splitlines() if ln.strip()]
        stat = _git(repo, "diff", "--stat", f"{base_commit}..{branch_name}")
        if stat.returncode == 0:
            diff_stat = stat.stdout.strip()

    merge_check: dict[str, Any] = {"clean": True, "conflicts": []}
    if branch_exists and commits:
        merge_check = check_merge_conflicts(repo, branch_name, target_ref=target_ref)

    main_st = _git(repo, "status", "--porcelain")
    main_clean = main_st.returncode == 0 and not main_st.stdout.strip()

    return {
        "repo_dir": str(repo),
        "worktree_dir": str(wt),
        "branch_name": branch_name,
        "base_commit": base_commit,
        "exists": exists,
        "branch_exists": branch_exists,
        "main_repo_clean": main_clean,
        "commits": commits,
        "uncommitted_files": uncommitted_lines,
        "has_changes": bool(commits or uncommitted_lines),
        "diff_stat": diff_stat,
        "diff_preview": diff_preview,
        "merge_check": merge_check,
    }


def merge_worktree(
    repo_dir: Path,
    worktree_dir: Path,
    projects_root: Path,
    branch_name: str,
    *,
    commit_uncommitted: bool = False,
    commit_message: str | None = None,
    cleanup: bool = False,
) -> dict[str, Any]:
    """Safely merge an isolated agent worktree branch back into `repo_dir`'s current branch."""
    repo = repo_dir.expanduser().resolve()
    wt = _assert_managed_worktree(worktree_dir, projects_root)

    if not is_git_repo(repo):
        raise WorktreeError(f"'{repo}' is not a git repository.")

    main_st = _git(repo, "status", "--porcelain")
    if main_st.returncode != 0:
        raise WorktreeError(f"Failed to check repo status: {main_st.stderr.strip()}")
    if main_st.stdout.strip():
        raise WorktreeError(
            f"Main repo '{repo.name}' has uncommitted changes; commit or stash them before "
            f"merging '{branch_name}'."
        )

    auto_committed = False
    if wt.is_dir():
        wt_st = _git(wt, "status", "--porcelain")
        if wt_st.returncode == 0 and wt_st.stdout.strip():
            if not commit_uncommitted:
                raise WorktreeError(
                    f"Worktree '{branch_name}' has uncommitted changes. Commit them inside the session "
                    "or pass commit_uncommitted=True."
                )
            add = _git(wt, "add", "-A")
            if add.returncode != 0:
                raise WorktreeError(f"Failed to stage worktree changes: {add.stderr.strip()}")
            msg = (commit_message or f"JARVIS agent changes on {branch_name}").strip()
            cm = _git(wt, "commit", "-m", msg)
            if cm.returncode != 0:
                detail = cm.stderr.strip() or cm.stdout.strip()
                raise WorktreeError(f"Failed to commit worktree changes: {detail}")
            auto_committed = True

    branch_ok = _git(repo, "rev-parse", "--verify", f"refs/heads/{branch_name}")
    if branch_ok.returncode != 0:
        raise WorktreeError(f"Branch '{branch_name}' does not exist in '{repo.name}'.")

    # Zero-side-effect conflict check before touching the main working copy
    dry = check_merge_conflicts(repo, branch_name, target_ref="HEAD")
    if not dry["clean"]:
        raise WorktreeError(
            f"Merge conflicts detected merging '{branch_name}': {', '.join(dry['conflicts'][:10])}"
        )

    merge = _git(repo, "merge", "--no-ff", branch_name, "-m", f"Merge {branch_name}")
    if merge.returncode != 0:
        _git(repo, "merge", "--abort")
        raise WorktreeError(f"git merge failed: {merge.stderr.strip() or merge.stdout.strip()}")

    head_sha = _git(repo, "rev-parse", "--short", "HEAD").stdout.strip()
    cleaned = False
    if cleanup:
        remove_worktree(repo, wt, projects_root, branch_name, delete_branch=True)
        cleaned = True

    return {
        "ok": True,
        "repo_dir": str(repo),
        "branch_name": branch_name,
        "merged_commit": head_sha,
        "auto_committed": auto_committed,
        "cleaned_up": cleaned,
    }


def remove_worktree(
    repo_dir: Path,
    worktree_dir: Path,
    projects_root: Path,
    branch_name: str = "",
    *,
    delete_branch: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Remove a managed worktree directory and optionally delete its `jarvis/*` branch."""
    repo = repo_dir.expanduser().resolve()
    wt = _assert_managed_worktree(worktree_dir, projects_root)

    removed_dir = False
    if wt.exists():
        cmd = ["worktree", "remove"]
        if force:
            cmd.append("--force")
        cmd.append(str(wt))
        rem = _git(repo, *cmd)
        if rem.returncode != 0:
            raise WorktreeError(
                f"git worktree remove failed (pass force=True if uncommitted edits exist): "
                f"{rem.stderr.strip() or rem.stdout.strip()}"
            )
        removed_dir = True
    _git(repo, "worktree", "prune")

    deleted_branch = False
    if delete_branch and branch_name:
        if not branch_name.startswith("jarvis/"):
            raise WorktreeError(f"Refusing to delete non-JARVIS branch '{branch_name}'.")
        flag = "-D" if force else "-d"
        br = _git(repo, "branch", flag, branch_name)
        if br.returncode == 0:
            deleted_branch = True

    return {
        "ok": True,
        "worktree_dir": str(wt),
        "removed_dir": removed_dir,
        "branch_name": branch_name,
        "deleted_branch": deleted_branch,
    }
