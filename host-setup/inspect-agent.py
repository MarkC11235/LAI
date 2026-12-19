"""Read a tracked desktop OpenCode session without starting services or printing message bodies."""

import argparse
import asyncio
import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jarvis.server.agent_activity import activity_summary
from jarvis.server.config import load_config
from jarvis.server.opencode import OpenCodeClient, OpenCodeError
from lai.render import OPENCODE_PROVIDER
from models import SETTINGS


def installed_model(model_id):
    try:
        config = json.loads(SETTINGS.opencode_config.read_text())
        models = config["provider"][OPENCODE_PROVIDER]["models"]
    except (OSError, ValueError, TypeError, KeyError):
        return "unknown"
    return model_id in models if isinstance(models, dict) else "unknown"


async def proxy_model(base_url, model_id):
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            response = await client.get(base_url.rstrip("/") + "/v1/models")
            response.raise_for_status()
            entries = response.json()["data"]
            if isinstance(entries, list) and all(isinstance(item["id"], str) for item in entries):
                return any(item["id"] == model_id for item in entries)
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        pass
    return "unknown"


def git_summary(directory, base):
    """Measure the recorded checkout even when OpenCode skips busy-session diffs."""
    result = {"tracked_changes": "unknown", "untracked": "unknown", "commits_since_base": "unknown"}
    if not directory or not Path(directory).is_dir():
        return result

    def git(*args):
        return subprocess.run(
            ["git", "--no-optional-locks", "-C", directory, *args],
            capture_output=True, timeout=8, check=True,
        ).stdout

    try:
        status = git("status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all")
        entries = [entry for entry in status.split(b"\0") if entry]
        result["untracked"] = sum(entry.startswith(b"?? ") for entry in entries)
        result["tracked_changes"] = len(entries) - result["untracked"]
        if re.fullmatch(r"[a-fA-F0-9]{40}|[a-fA-F0-9]{64}", base or ""):
            result["commits_since_base"] = int(git("rev-list", "--count", f"{base}..HEAD"))
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return result


async def inspect(sid):
    cfg = load_config()
    with sqlite3.connect(cfg.db_path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        row = db.execute(
            "SELECT project_dir,model_id,mission_id,base_commit FROM coding_sessions "
            "WHERE opencode_session_id=?", (sid,)
        ).fetchone()
        if not row:
            raise SystemExit("No exact match in the JARVIS database.")
        print("Tracked model", row[1], "mission linked", bool(row[2]))
        for task in db.execute("SELECT status FROM mission_tasks WHERE opencode_session_id=?", (sid,)):
            print("Mission task", task[0])
    oc = OpenCodeClient(cfg.opencode_url, cfg.opencode_password_file)
    try:
        detail = await oc.observe_session(sid, directory=row[0])
        print("Project directory exists", bool(row[0] and Path(row[0]).is_dir()))
        print("Expected provider", OPENCODE_PROVIDER, "installed model", installed_model(row[1]))
        print("Live OpenCode route", await oc.model_visibility(row[1], directory=row[0]))
        print("Proxy lists model", await proxy_model(cfg.swap_base_url, row[1]))
    finally:
        await oc.aclose()
    print(
        "OpenCode",
        detail["status"]["type"],
        "permissions",
        len(detail["permissions"]),
        "questions",
        len(detail["questions"]),
        "diffs",
        len(detail["diffs"]) if detail["diffs_available"] else "unknown",
    )
    print("Git snapshot", git_summary(row[0], row[3]))
    print("Since last prompt (* repeated input, ! error)", activity_summary(detail["messages"]))
    print("Messages", len(detail["messages"]))
    for msg in detail["messages"][-6:]:
        info = msg.get("info") or {}
        parts = msg.get("parts") or []
        error = info.get("error") or {}
        name = error.get("name") if isinstance(error, dict) else "unknown"
        data = error.get("data") if isinstance(error, dict) else None
        code = data.get("statusCode") if isinstance(data, dict) else None
        print(
            info.get("role"),
            "provider",
            info.get("providerID") or (info.get("model") or {}).get("providerID"),
            "model",
            info.get("modelID") or (info.get("model") or {}).get("modelID"),
            "finish",
            info.get("finish"),
            "error",
            name,
            "HTTP",
            code,
            "tools",
            sum(p.get("type") == "tool" for p in parts),
            "DSML",
            any("<｜DSML｜" in (p.get("text") or "") for p in parts),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_id")
    sid = parser.parse_args().session_id
    if not re.fullmatch("ses_[A-Za-z0-9_-]+", sid):
        parser.error("Expected an exact ses_ ID")
    try:
        asyncio.run(inspect(sid))
    except (sqlite3.Error, httpx.HTTPError, OpenCodeError, ValueError) as exc:
        print(
            "Observation failed",
            type(exc).__name__,
            getattr(getattr(exc, "response", None), "status_code", ""),
        )
        sys.exit(1)
