"""Live request traffic for the HUD's architecture map.

Two sources, both cheap enough to poll every couple of seconds while the map is open:

- llama.cpp's `/slots` (through llama-swap's `/upstream/<model>/slots`, on the main
  node and on each peer): whether a loaded model is generating right now.
  llama-swap logs a request only once it finishes, so this is the only view of
  work in progress. Engines without `/slots` (vLLM, sd.cpp) report unknown.
- llama-swap's `/api/metrics/activity` (newest 25 requests): what finished in the
  last minute, per model, with its decode speed. Requests to peer models pass
  through the main llama-swap, so they appear here too.

llama-swap doesn't record which client sent a request, so the only caller this
knows for certain is J.A.R.V.I.S. itself: `LLM_INFLIGHT` counts its own calls.
"""

from __future__ import annotations

import contextlib
import threading
import time
import urllib.parse
from collections.abc import AsyncIterator, Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

from lai.proxy import Proxy, parse_running

RECENT_WINDOW_S = 60.0
CACHE_S = 1.5
PROBE_TIMEOUT_S = 2.0


class InflightCounter:
    """Counts J.A.R.V.I.S.'s own model calls that are in progress, by model."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {}

    @contextlib.contextmanager
    def track(self, model: str) -> Iterator[None]:
        with self._lock:
            self._counts[model] = self._counts.get(model, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                left = self._counts.get(model, 1) - 1
                if left > 0:
                    self._counts[model] = left
                else:
                    self._counts.pop(model, None)

    @contextlib.asynccontextmanager
    async def track_async(self, model: str) -> AsyncIterator[None]:
        with self.track(model):
            yield

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counts)


LLM_INFLIGHT = InflightCounter()


def node_for_model(model_id: str, peer_keys: set[str]) -> str:
    """`hp/qwen4-35b` runs on node:hp; anything else on the main node."""
    head, sep, _ = model_id.partition("/")
    return f"node:{head}" if sep and head in peer_keys else "node:local"


def _slots_busy(proxy: Proxy, model: str) -> tuple[int, int] | None:
    """(slots generating, slots) for a loaded model, or None if it has no /slots."""
    resp = proxy.request(f"/upstream/{urllib.parse.quote(model, safe='')}/slots", timeout=PROBE_TIMEOUT_S)
    if not resp.ok:
        return None
    try:
        slots = resp.json()
    except ValueError:
        return None
    if not isinstance(slots, list):
        return None
    return sum(1 for s in slots if isinstance(s, dict) and s.get("is_processing")), len(slots)


def _probe_node(base_url: str, prefix: str) -> dict[str, dict[str, Any]]:
    """Loaded models on one llama-swap and whether each is generating."""
    proxy = Proxy(base_url)
    out: dict[str, dict[str, Any]] = {}
    for item in parse_running(proxy.running(timeout=PROBE_TIMEOUT_S)):
        bare = str(item.get("model") or "")
        if not bare:
            continue
        busy = _slots_busy(proxy, bare) if item.get("state", "ready") == "ready" else None
        out[f"{prefix}{bare}"] = {
            "processing": busy[0] if busy else None,
            "slots": busy[1] if busy else None,
            "state": item.get("state") or "ready",
        }
    return out


def _parse_ts(raw: Any) -> float | None:
    if not isinstance(raw, str):
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def summarize_activity(
    records: list[dict[str, Any]], peer_keys: set[str], *, now: float, window: float = RECENT_WINDOW_S,
) -> dict[str, dict[str, Any]]:
    """Per node: requests finished in the window, their output tokens, the latest decode speed."""
    nodes: dict[str, dict[str, Any]] = {}
    latest: dict[str, float] = {}
    for rec in records:
        ts = _parse_ts(rec.get("timestamp"))
        model = str(rec.get("model") or "")
        if ts is None or not model or now - ts > window:
            continue
        node = node_for_model(model, peer_keys)
        entry = nodes.setdefault(
            node, {"requests": 0, "output_tokens": 0, "last_tps": None, "last_model": None},
        )
        tokens = rec.get("tokens") or {}
        entry["requests"] += 1
        entry["output_tokens"] += max(0, int(tokens.get("output_tokens") or 0))
        tps = tokens.get("tokens_per_second")
        if ts >= latest.get(node, 0.0) and isinstance(tps, (int, float)) and tps > 0:
            latest[node] = ts
            entry["last_tps"] = round(float(tps), 1)
            entry["last_model"] = model
    return nodes


class TrafficMonitor:
    """Collects live traffic, cached briefly so several open HUDs share one probe."""

    def __init__(self, swap_base_url: str, peers: Callable[[], list[tuple[str, str]]]) -> None:
        self.swap_base_url = swap_base_url.rstrip("/")
        self._peers = peers  # () -> [(key, url)]
        self._lock = threading.Lock()
        self._cached: dict[str, Any] | None = None
        self._cached_at = 0.0

    def get(self) -> dict[str, Any]:
        with self._lock:
            if self._cached is not None and time.monotonic() - self._cached_at < CACHE_S:
                return self._cached
            self._cached = self._collect()
            self._cached_at = time.monotonic()
            return self._cached

    def _collect(self) -> dict[str, Any]:
        peers = self._peers()
        peer_keys = {k for k, _ in peers}
        with ThreadPoolExecutor(max_workers=len(peers) + 2) as pool:
            local_fut = pool.submit(_probe_node, self.swap_base_url, "")
            peer_futs = {k: pool.submit(_probe_node, url.rstrip("/"), f"{k}/") for k, url in peers}
            act_fut = pool.submit(
                Proxy(self.swap_base_url).request, "/api/metrics/activity", timeout=PROBE_TIMEOUT_S,
            )
            models: dict[str, dict[str, Any]] = {}
            with contextlib.suppress(Exception):
                models.update(local_fut.result())
            for fut in peer_futs.values():
                with contextlib.suppress(Exception):
                    models.update(fut.result())
            records: list[dict[str, Any]] = []
            with contextlib.suppress(Exception):
                resp = act_fut.result()
                if resp.ok:
                    payload = resp.json()
                    data = payload.get("data") if isinstance(payload, dict) else payload
                    records = [r for r in data or [] if isinstance(r, dict)]
        return build_traffic(models, records, peer_keys, LLM_INFLIGHT.snapshot(), now=time.time())


def build_traffic(
    models: dict[str, dict[str, Any]],
    records: list[dict[str, Any]],
    peer_keys: set[str],
    jarvis_inflight: dict[str, int],
    *,
    now: float,
) -> dict[str, Any]:
    recent = summarize_activity(records, peer_keys, now=now)
    nodes: dict[str, dict[str, Any]] = {}
    for model, info in models.items():
        info["node"] = node_for_model(model, peer_keys)
        node = nodes.setdefault(info["node"], {"processing": False, "models": []})
        node["models"].append(model)
        if info.get("processing"):
            node["processing"] = True
    for node_id, stats in recent.items():
        nodes.setdefault(node_id, {"processing": False, "models": []})["recent"] = stats
    return {
        "ts": now,
        "window_s": RECENT_WINDOW_S,
        "models": models,
        "nodes": nodes,
        "jarvis_inflight": sum(jarvis_inflight.values()),
        "jarvis_models": sorted(jarvis_inflight),
    }
