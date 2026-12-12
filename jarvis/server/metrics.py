"""Collect run history and token performance stats from llama-swap and J.A.R.V.I.S.

Reads machine-wide inference runs from:
  1. llama-swap HTTP API (`/api/metrics`, `/api/metrics/activity`)
  2. llama-swap SQLite activity database (`Settings.activity_db`, read-only)
  3. J.A.R.V.I.S. SQLite message metrics (`jarvis.db`, fallback/companion)
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from jarvis.server.db import JarvisDB
from lai import paths, registry


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        num = float(val)
        return num if num == num else None  # guard NaN
    except (TypeError, ValueError):
        return None


def _to_int(val: Any) -> int:
    num = _to_float(val)
    return max(0, round(num)) if num is not None else 0


def _parse_ts(val: Any) -> float:
    if isinstance(val, (int, float)):
        # Normalize millisecond / nanosecond timestamps to unix seconds
        if val > 1e15:
            return float(val) / 1e9
        if val > 1e12:
            return float(val) / 1e3
        return float(val)
    if isinstance(val, str) and val.strip():
        s = val.strip()
        try:
            return _parse_ts(float(s))
        except ValueError:
            pass
        try:
            return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
        except ValueError:
            return 0.0
    return 0.0


def _pick(row: dict[str, Any], *keys: str) -> Any:
    lower = {k.lower(): v for k, v in row.items()}
    for k in keys:
        if k in row and row[k] is not None:
            return row[k]
        lk = k.lower()
        if lk in lower and lower[lk] is not None:
            return lower[lk]
    return None


def _normalize_run(raw: dict[str, Any], source: str) -> dict[str, Any] | None:
    model_id = _pick(raw, "model", "model_id", "modelName", "model_name")
    if not model_id:
        return None

    prompt_tokens = _to_int(_pick(raw, "input_tokens", "prompt_tokens", "promptTokens", "input"))
    output_tokens = _to_int(_pick(raw, "output_tokens", "completion_tokens", "outputTokens", "output"))
    cached_tokens = _to_int(_pick(raw, "cached_tokens", "cache_tokens", "cachedTokens"))

    decode_tps = _to_float(
        _pick(
            raw,
            "tokens_per_second",
            "decode_tok_s",
            "decode_tps",
            "tokensPerSecond",
            "predicted_per_second",
            "eval_tps",
        )
    )
    prefill_tps = _to_float(
        _pick(
            raw,
            "prompt_per_second",
            "prefill_tok_s",
            "prefill_tps",
            "promptPerSecond",
        )
    )

    dur_ms = _to_float(_pick(raw, "duration_ms", "durationMs", "total_duration_ms"))
    dur_s = _to_float(_pick(raw, "duration_s", "elapsed_s", "duration"))
    if dur_ms is not None:
        duration_s = round(dur_ms / 1000.0, 2)
    elif dur_s is not None:
        duration_s = round(dur_s / 1000.0 if dur_s > 3600 else dur_s, 2)
    else:
        duration_s = None

    # Derive decode speed if tokens & duration exist without explicit tok/s
    if decode_tps is None and output_tokens > 0 and duration_s and duration_s > 0.05:
        decode_tps = round(output_tokens / duration_s, 1)

    ts = _parse_ts(_pick(raw, "timestamp", "created_at", "createdAt", "time", "ts"))
    run_id = str(_pick(raw, "id", "request_id", "requestId") or f"{source}-{int(ts * 1000)}-{model_id}")
    status = _pick(raw, "status", "status_code", "statusCode")

    return {
        "id": run_id,
        "ts": ts,
        "model_id": str(model_id),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "cached_tokens": cached_tokens,
        "prefill_tps": round(prefill_tps, 1) if prefill_tps is not None else None,
        "decode_tps": round(decode_tps, 1) if decode_tps is not None else None,
        "duration_s": duration_s,
        "status": int(status) if isinstance(status, int) else (200 if status is None else str(status)),
        "source": source,
    }


def _read_swap_http(swap_base_url: str) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    with httpx.Client(base_url=swap_base_url, timeout=3.0) as client:
        for path in ("/api/metrics", "/api/metrics/activity"):
            try:
                resp = client.get(path)
                if resp.status_code != 200:
                    continue
                payload = resp.json()
            except (httpx.HTTPError, ValueError):
                continue

            items = (
                payload
                if isinstance(payload, list)
                else payload.get("metrics") or payload.get("activity") or payload.get("data") or []
                if isinstance(payload, dict)
                else []
            )
            if isinstance(items, list) and items:
                for item in items:
                    if isinstance(item, dict):
                        norm = _normalize_run(item, "llama-swap")
                        if norm:
                            runs.append(norm)
                if runs:
                    break
    return runs


def _read_swap_sqlite(db_path: Path, limit: int) -> list[dict[str, Any]]:
    if not db_path.is_file():
        return []
    runs: list[dict[str, Any]] = []
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=3.0)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error:
        return []

    try:
        tables = [
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            if not str(r[0]).startswith("sqlite_")
        ]
        for table in tables:
            cols = [r[1] for r in conn.execute(f'PRAGMA table_info("{table}")').fetchall()]
            col_set = {c.lower() for c in cols}
            if not (col_set & {"model", "model_id", "modelname"}):
                continue
            rows = conn.execute(f'SELECT * FROM "{table}" ORDER BY rowid DESC LIMIT ?', (limit,)).fetchall()
            for r in rows:
                norm = _normalize_run(dict(r), "llama-swap")
                if norm:
                    runs.append(norm)
            if runs:
                break
    except sqlite3.Error:
        pass
    finally:
        conn.close()
    return runs


def _read_jarvis_db_runs(db: JarvisDB, limit: int) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    try:
        with db._connect() as conn:
            rows = conn.execute(
                "SELECT id, meta_json, created_at FROM messages "
                "WHERE role = 'assistant' AND meta_json != '{}' "
                "ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
    except sqlite3.Error:
        return []

    for r in rows:
        try:
            meta = json.loads(r["meta_json"] or "{}")
        except json.JSONDecodeError:
            continue
        if not isinstance(meta, dict) or not meta.get("model_id"):
            continue
        norm = _normalize_run({**meta, "id": r["id"], "ts": r["created_at"]}, "jarvis")
        if norm:
            runs.append(norm)
    return runs


def collect_swap_activity(
    swap_base_url: str,
    db: JarvisDB,
    *,
    activity_db: Path | None = None,
    limit: int = 200,
    model_filter: str | None = None,
) -> dict[str, Any]:
    """Return summary KPIs, per-model aggregates, and recent run history."""
    if activity_db is None:
        try:
            activity_db = registry.load(paths.registry_file()).settings.activity_db
        except Exception:
            activity_db = Path.home() / ".local/state/llama-swap/activity.db"

    runs = _read_swap_http(swap_base_url)
    source = "llama-swap"
    if not runs:
        runs = _read_swap_sqlite(activity_db, limit=limit)
    if not runs:
        runs = _read_jarvis_db_runs(db, limit=limit)
        source = "jarvis" if runs else "none"

    runs.sort(key=lambda item: item["ts"], reverse=True)
    if model_filter:
        runs = [r for r in runs if r["model_id"] == model_filter]
    runs = runs[:limit]

    total_prompt = sum(r["prompt_tokens"] for r in runs)
    total_output = sum(r["output_tokens"] for r in runs)
    decode_vals = [r["decode_tps"] for r in runs if r["decode_tps"] is not None and r["decode_tps"] > 0]
    prefill_vals = [r["prefill_tps"] for r in runs if r["prefill_tps"] is not None and r["prefill_tps"] > 0]

    by_model_acc: dict[str, dict[str, Any]] = {}
    for r in runs:
        mid = r["model_id"]
        slot = by_model_acc.setdefault(
            mid,
            {
                "model_id": mid,
                "runs": 0,
                "prompt_tokens": 0,
                "output_tokens": 0,
                "decode_vals": [],
                "prefill_vals": [],
                "durations": [],
                "last_ts": 0.0,
            },
        )
        slot["runs"] += 1
        slot["prompt_tokens"] += r["prompt_tokens"]
        slot["output_tokens"] += r["output_tokens"]
        if r["decode_tps"] is not None and r["decode_tps"] > 0:
            slot["decode_vals"].append(r["decode_tps"])
        if r["prefill_tps"] is not None and r["prefill_tps"] > 0:
            slot["prefill_vals"].append(r["prefill_tps"])
        if r["duration_s"] is not None:
            slot["durations"].append(r["duration_s"])
        slot["last_ts"] = max(slot["last_ts"], r["ts"])

    by_model = []
    for slot in sorted(by_model_acc.values(), key=lambda x: (x["runs"], x["last_ts"]), reverse=True):
        d_vals = slot["decode_vals"]
        p_vals = slot["prefill_vals"]
        t_vals = slot["durations"]
        by_model.append({
            "model_id": slot["model_id"],
            "runs": slot["runs"],
            "prompt_tokens": slot["prompt_tokens"],
            "output_tokens": slot["output_tokens"],
            "avg_decode_tps": round(sum(d_vals) / len(d_vals), 1) if d_vals else None,
            "peak_decode_tps": round(max(d_vals), 1) if d_vals else None,
            "avg_prefill_tps": round(sum(p_vals) / len(p_vals), 1) if p_vals else None,
            "avg_duration_s": round(sum(t_vals) / len(t_vals), 2) if t_vals else None,
            "last_ts": slot["last_ts"],
        })

    return {
        "source": source,
        "summary": {
            "total_runs": len(runs),
            "total_prompt_tokens": total_prompt,
            "total_output_tokens": total_output,
            "total_tokens": total_prompt + total_output,
            "avg_decode_tps": round(sum(decode_vals) / len(decode_vals), 1) if decode_vals else None,
            "peak_decode_tps": round(max(decode_vals), 1) if decode_vals else None,
            "avg_prefill_tps": round(sum(prefill_vals) / len(prefill_vals), 1) if prefill_vals else None,
        },
        "by_model": by_model,
        "runs": runs,
    }
