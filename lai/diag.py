"""Structured diagnostic event log and one-shot bundles for AI triage.

Runtime is stdlib-only. Events are appended to `~/.local/state/lai/events.jsonl`
(rotated at 5 MiB x 3 backups) with secrets scrubbed and no prompt contents.
`lai diag` collects a single read-only snapshot (services, peers, RAM/VRAM,
registry drift, `lai check` findings, recent logs, journal tails for down units,
known-error hints, and the event timeline).
"""

from __future__ import annotations

import contextlib
import json
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lai import LaiError, checks, host, paths, recovery, stack

STATE_DIR = Path.home() / ".local" / "state" / "lai"
EVENTS_FILE = STATE_DIR / "events.jsonl"
DIAG_DIR = STATE_DIR / "diag"

MAX_EVENT_BYTES = 5 * 1024 * 1024
MAX_BACKUP_FILES = 3
MAX_LOG_LINES = 60

_UNIT_BY_SERVICE = {
    "llama-swap": "llama-swap",
    "jarvis": "lai-jarvis",
    "opencode": "lai-opencode",
    "mcpo": "lai-mcpo",
}

_SCRUB_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.I), r"\1[REDACTED]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"), "[REDACTED]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"), "[REDACTED]"),
    (
        re.compile(r"((?:api[_-]?key|password|passwd|secret|token)\s*[:=]\s*[\"']?)[^\s\"',;&]+", re.I),
        r"\1[REDACTED]",
    ),
)

_KNOWN_ERRORS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (
        re.compile(r"unknown pre-tokenizer type|unknown model architecture", re.I),
        "llama.cpp build is too old for this model architecture or tokenizer",
        "Pin a newer llama_server binary in models.py (and ARCH_MIN_BUILD in lai/checks.py).",
    ),
    (
        re.compile(r"unknown projector type", re.I),
        "llama.cpp build does not support this model's vision projector (mmproj)",
        "Remove mmproj / set vision=False until llama.cpp adds support, or upgrade the build.",
    ),
    (
        re.compile(r"KV pool exhausted", re.I),
        "Shared KV pool ran out of pages under concurrent sessions",
        "Raise --kv-gb or ensure --swap-gb is enabled in models.py, or lower concurrency.",
    ),
    (
        re.compile(r"out of device memory|out of memory|insufficient space for all experts", re.I),
        "Insufficient GPU VRAM (another model may still be resident, or context/KV is too large)",
        "Check memory_mib, run `bin/lai unload`, or lower context/kv/vram budget.",
    ),
    (
        re.compile(r"connection refused|ECONNREFUSED|unreachable", re.I),
        "A local service or proxy endpoint is not accepting connections",
        "Run `bin/lai-health` and restart the down unit (e.g. `systemctl --user restart <unit>`).",
    ),
    (
        re.compile(r"upstream command exited prematurely", re.I),
        "llama-swap started the backend process, but it exited before becoming healthy",
        "Inspect the swap_log_tail above or run `bin/lai run <model>` to see full stderr.",
    ),
)

_SINCE_RE = re.compile(r"^(\d+)\s*([smhd])$", re.I)
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_since(spec: str) -> float:
    """Parse a duration like '30m', '2h', '1d', or '90s' into seconds."""
    m = _SINCE_RE.match(spec.strip())
    if not m:
        raise LaiError(f"invalid --since duration {spec!r}; use e.g. 30m, 2h, 1d, 90s")
    return float(int(m.group(1)) * _UNIT_SECONDS[m.group(2).lower()])


def scrub_text(text: str) -> str:
    """Redact common API keys, bearer tokens, and passwords from log lines."""
    out = text
    for pat, repl in _SCRUB_PATTERNS:
        out = pat.sub(repl, out)
    return out


def _cap_tail(text: str | None, max_lines: int = MAX_LOG_LINES) -> list[str] | None:
    if not text:
        return None
    lines = [scrub_text(ln.rstrip()) for ln in text.splitlines() if ln.strip()]
    return lines[-max_lines:] if lines else None


def _rotate_if_needed(path: Path) -> None:
    try:
        if not path.exists() or path.stat().st_size < MAX_EVENT_BYTES:
            return
        for idx in range(MAX_BACKUP_FILES, 0, -1):
            src = path if idx == 1 else path.with_suffix(f"{path.suffix}.{idx - 1}")
            dst = path.with_suffix(f"{path.suffix}.{idx}")
            if src.exists():
                src.replace(dst)
    except OSError:
        pass


def append_event(
    kind: str,
    target: str,
    *,
    ok: bool = True,
    summary: str = "",
    duration_s: float | None = None,
    memory_mib: dict[str, int] | None = None,
    log_tail: str | list[str] | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Append one scrubbed diagnostic event to the JSONL log."""
    dest = path or EVENTS_FILE
    event: dict[str, Any] = {
        "ts": round(time.time(), 3),
        "at": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "kind": kind,
        "target": target,
        "ok": bool(ok),
        "summary": scrub_text(summary)[:400],
    }
    if duration_s is not None:
        event["duration_s"] = round(float(duration_s), 2)
    if memory_mib is not None:
        event["memory_mib"] = dict(memory_mib)
    if log_tail is not None:
        joined = "\n".join(log_tail) if isinstance(log_tail, list) else log_tail
        capped = _cap_tail(joined)
        if capped:
            event["log_tail"] = capped
    dest.parent.mkdir(parents=True, exist_ok=True)
    _rotate_if_needed(dest)
    with dest.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, separators=(",", ":")) + "\n")
    return event


def record_event(kind: str, target: str, **kwargs: Any) -> None:
    """Best-effort wrapper around append_event that never breaks the caller."""
    with contextlib.suppress(OSError):
        append_event(kind, target, **kwargs)


def _event_files(path: Path) -> list[Path]:
    files = [path.with_suffix(f"{path.suffix}.{i}") for i in range(MAX_BACKUP_FILES, 0, -1)]
    files.append(path)
    return [p for p in files if p.is_file()]


def read_events(
    path: Path | None = None,
    *,
    since_s: float | None = None,
    target: str | None = None,
    failures_only: bool = False,
    limit: int = 50,
    now: float | None = None,
) -> list[dict[str, Any]]:
    """Read filtered events from JSONL (oldest to newest), capped to `limit`."""
    dest = path or EVENTS_FILE
    cutoff = ((now if now is not None else time.time()) - since_s) if since_s is not None else None
    out: list[dict[str, Any]] = []
    for file in _event_files(dest):
        try:
            lines = file.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            if not line.strip():
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            if cutoff is not None and float(ev.get("ts") or 0.0) < cutoff:
                continue
            if target and ev.get("target") != target:
                continue
            if failures_only and ev.get("ok", True):
                continue
            out.append(ev)
    return out[-max(1, limit):] if limit > 0 else out


def match_known_errors(text: str) -> list[dict[str, str]]:
    """Return deduplicated plain-English hints for recognized failure strings."""
    if not text:
        return []
    hits: list[dict[str, str]] = []
    for pat, cause, fix in _KNOWN_ERRORS:
        m = pat.search(text)
        if m:
            hits.append({"match": m.group(0), "cause": cause, "fix": fix})
    return hits


def _journal_tail(unit: str, lines: int = 40) -> list[str] | None:
    try:
        proc = subprocess.run(
            ["journalctl", "--user", "-u", unit, "-n", str(lines), "--no-pager", "-o", "short-iso"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    return _cap_tail(proc.stdout, max_lines=lines)


def _registry_summary(app: Any) -> dict[str, Any]:
    findings = checks.run(app.registry, app.host)
    errors = [str(f) for f in findings if f.severity is checks.Severity.ERROR]
    warnings = [str(f) for f in findings if f.severity is checks.Severity.WARN]
    gen_yaml = app.gen_dir / "llama-swap.yaml"
    reg_file = paths.REGISTRY_FILE
    stale_gen = False
    try:
        if reg_file.is_file():
            stale_gen = not gen_yaml.is_file() or gen_yaml.stat().st_mtime < reg_file.stat().st_mtime
    except OSError:
        pass
    return {
        "errors": errors,
        "warnings": warnings,
        "stale_gen": stale_gen,
        "active_models": len(app.registry.active()),
    }


def collect_bundle(
    app: Any,
    *,
    since_s: float | None = 7200,
    limit: int = 50,
    target: str | None = None,
    failures_only: bool = False,
    events_path: Path | None = None,
    include_journal: bool = True,
) -> dict[str, Any]:
    """Collect a single read-only diagnostic snapshot suitable for AI inspection."""
    rows = stack.collect_status(app.proxy, listen_port=app.registry.settings.listen_port)
    services = [{"name": r.name, "up": r.up, "detail": r.detail} for r in rows]
    try:
        hud = recovery.hud_checks()
        for name, up in hud.items():
            services.append({"name": name, "up": up, "detail": ""})
    except Exception as exc:
        services.append({"name": "jarvis", "up": False, "detail": scrub_text(str(exc))})

    memory_mib = host.memory_snapshot()
    reg = _registry_summary(app)

    swap_log_tail: list[str] = []
    try:
        snap = app.proxy.request("/logs", timeout=5)
        if snap.ok and snap.text:
            swap_log_tail = _cap_tail(snap.text, max_lines=MAX_LOG_LINES) or []
        elif not snap.ok:
            swap_log_tail = [f"[llama-swap /logs returned HTTP {snap.status}]"]
    except Exception as exc:
        swap_log_tail = [f"[llama-swap /logs unavailable: {scrub_text(str(exc))}]"]

    journal_tails: dict[str, list[str]] = {}
    if include_journal:
        down_units = {
            _UNIT_BY_SERVICE[s["name"]]
            for s in services
            if not s["up"] and s["name"] in _UNIT_BY_SERVICE
        }
        for unit in sorted(down_units):
            tail = _journal_tail(unit)
            if tail:
                journal_tails[unit] = tail

    events = read_events(
        events_path,
        since_s=since_s,
        target=target,
        failures_only=failures_only,
        limit=limit,
    )

    failed_text = [
        str(ev.get("summary") or "") + "\n" + "\n".join(ev.get("log_tail") or [])
        for ev in events
        if not ev.get("ok", True)
    ]
    hint_corpus = "\n".join(
        swap_log_tail
        + [ln for tail in journal_tails.values() for ln in tail]
        + failed_text
        + reg["errors"]
    )
    hints = match_known_errors(hint_corpus)
    if reg["stale_gen"]:
        hints.append({
            "match": "stale gen/llama-swap.yaml",
            "cause": "models.py is newer than generated gen/llama-swap.yaml",
            "fix": "Run `bin/lai gen && bin/lai restart` to apply registry changes.",
        })

    return {
        "schema": 1,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "services": services,
        "memory_mib": memory_mib,
        "registry": reg,
        "hints": hints,
        "swap_log_tail": swap_log_tail,
        "journal_tails": journal_tails,
        "events": events,
    }


def format_markdown(bundle: dict[str, Any]) -> str:
    """Format a diagnostic bundle as compact Markdown for humans and AI agents."""
    lines = [f"# LAI Diagnostics ({bundle['generated_at']})", ""]

    lines.append("## Services")
    for s in bundle["services"]:
        state = "OK" if s["up"] else "DOWN"
        detail = f" — {s['detail']}" if s.get("detail") else ""
        lines.append(f"- **{s['name']}**: {state}{detail}")
    lines.append("")

    mem = bundle.get("memory_mib") or {}
    if mem:
        parts = [f"{k}={v} MiB" for k, v in sorted(mem.items())]
        lines.append("## Memory")
        lines.append(", ".join(parts))
        lines.append("")

    reg = bundle.get("registry") or {}
    lines.append("## Registry")
    lines.append(
        f"- Active models: {reg.get('active_models', '?')}, "
        f"stale_gen: {reg.get('stale_gen', False)}, "
        f"errors: {len(reg.get('errors') or [])}, "
        f"warnings: {len(reg.get('warnings') or [])}"
    )
    for err in reg.get("errors") or []:
        lines.append(f"  - ERROR: {err}")
    lines.append("")

    hints = bundle.get("hints") or []
    if hints:
        lines.append("## Likely causes & fixes")
        for h in hints:
            lines.append(f"- **{h['cause']}** (`{h['match']}`) → {h['fix']}")
        lines.append("")

    events = bundle.get("events") or []
    lines.append(f"## Recent events ({len(events)})")
    if not events:
        lines.append("- (none recorded)")
    for ev in events:
        status = "ok" if ev.get("ok", True) else "FAIL"
        dur = f" ({ev['duration_s']}s)" if ev.get("duration_s") is not None else ""
        summary = f" — {ev['summary']}" if ev.get("summary") else ""
        lines.append(f"- `{ev.get('at', '')}` [{status}] {ev.get('kind')} `{ev.get('target')}`{dur}{summary}")
    lines.append("")

    swap_tail = bundle.get("swap_log_tail") or []
    if swap_tail:
        lines.append("## llama-swap log tail")
        lines.append("```")
        lines.extend(swap_tail)
        lines.append("```")
        lines.append("")

    for unit, tail in (bundle.get("journal_tails") or {}).items():
        lines.append(f"## journalctl --user -u {unit}")
        lines.append("```")
        lines.extend(tail)
        lines.append("```")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def save_bundle(bundle: dict[str, Any], directory: Path | None = None) -> Path:
    """Write a diagnostic bundle as a timestamped JSON file."""
    dest_dir = directory or DIAG_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = dest_dir / f"diag-{stamp}.json"
    out.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    return out
