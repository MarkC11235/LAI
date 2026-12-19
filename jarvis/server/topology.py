"""The LAI stack as a graph: clients, services, cluster nodes, and who calls whom.

`build_topology` is pure: it turns a telemetry snapshot and the registry's model
list into the structure the HUD's architecture map draws. Live state (up/down,
loaded models, VRAM) comes from the snapshot; the wiring between services is not
recorded in any config, so it lives in `SERVICES` and `EDGES` below.
"""

from __future__ import annotations

from typing import Any

CLIENTS_ID = "clients"

# name -> display metadata. `layer` is the map column; `tailscale` is the HTTPS
# port `host-setup/05-enable-tailscale-serve.sh` exposes it on (None: loopback only);
# `control` says whether /api/services/{name}/{action} can start and stop it.
SERVICES: dict[str, dict[str, Any]] = {
    "jarvis":     {"label": "J.A.R.V.I.S.", "role": "HUD, voice, agent orchestrator",
                   "port": 3100, "layer": "frontend", "tailscale": 443, "control": False},
    "open-webui": {"label": "Open WebUI", "role": "Backup chat, vision, voice",
                   "port": 3000, "layer": "frontend", "tailscale": 3443, "control": True},
    "opencode":   {"label": "OpenCode", "role": "Coding agent server",
                   "port": 4096, "layer": "frontend", "tailscale": 8443, "control": True},
    "ldr":        {"label": "Deep Research", "role": "Local Deep Research UI",
                   "port": 5000, "layer": "frontend", "tailscale": 5443, "control": True},
    "llama-swap": {"label": "llama-swap", "role": "LLM router, peer proxy",
                   "port": 9090, "layer": "core", "tailscale": 9443, "control": True},
    "mcpo":       {"label": "mcpo", "role": "MCP-to-HTTP tool bridge",
                   "port": 8002, "layer": "core", "tailscale": None, "control": True},
    "searxng":    {"label": "SearXNG", "role": "Meta-search",
                   "port": 8888, "layer": "core", "tailscale": None, "control": True},
    "speaches":   {"label": "Speaches", "role": "Whisper STT, Kokoro TTS",
                   "port": 8001, "layer": "core", "tailscale": None, "control": True},
    "jarvis-tts": {"label": "Piper TTS", "role": "J.A.R.V.I.S. voice",
                   "port": 8003, "layer": "core", "tailscale": None, "control": True},
    "chatterbox": {"label": "Chatterbox", "role": "Expressive TTS (optional)",
                   "port": 8004, "layer": "core", "tailscale": None, "control": True},
}

# (from, to, label). Clients reach frontends over Tailscale HTTPS; llama-swap
# edges to nodes are added per node in build_topology.
EDGES: list[tuple[str, str, str]] = [
    (CLIENTS_ID, "jarvis", ":443"),
    (CLIENTS_ID, "open-webui", ":3443"),
    (CLIENTS_ID, "opencode", ":8443"),
    (CLIENTS_ID, "ldr", ":5443"),
    (CLIENTS_ID, "llama-swap", ":9443 /ui"),
    ("jarvis", "llama-swap", "chat, coordinator"),
    ("jarvis", "opencode", "coding sessions"),
    ("jarvis", "speaches", "STT"),
    ("jarvis", "jarvis-tts", "TTS"),
    ("jarvis", "chatterbox", "TTS"),
    ("jarvis", "searxng", "web search"),
    ("jarvis", "mcpo", "tools"),
    ("open-webui", "llama-swap", "chat"),
    ("open-webui", "speaches", "STT"),
    ("open-webui", "jarvis-tts", "TTS"),
    ("open-webui", "searxng", "web search"),
    ("open-webui", "mcpo", "tools"),
    ("opencode", "llama-swap", "agents"),
    ("opencode", "searxng", "MCP"),
    ("ldr", "llama-swap", "research"),
    ("ldr", "searxng", "search"),
    ("mcpo", "searxng", "MCP"),
]


def _service_up(name: str, live: dict[str, Any] | None, *, known: bool) -> bool | None:
    """True/False from the probe; None (unknown) before the first probe has run."""
    if name == "jarvis":
        return True  # this server is answering
    if live is not None:
        return bool(live["up"])
    return False if known else None


def _node_id(key: str) -> str:
    return f"node:{key}"


def _voice_node(peer: dict[str, Any]) -> dict[str, Any]:
    """A voice node (Settings.voice_peers): no LLM cards, its voice services instead."""
    services = list(peer.get("voice_services") or [])
    ports = " ".join(f":{svc['port']}" for svc in services)
    return {
        "id": _node_id(peer["key"]),
        "key": peer["key"],
        "kind": "voice",
        "label": peer.get("label") or peer["key"],
        "role": "Voice node",
        "up": bool(peer.get("up")),
        "link": f"tailscale {ports}".strip(),
        "url": peer.get("url"),
        "cpu": None,
        "cpu_pct": None,
        "cpu_threads": None,
        "ram_used_gb": None,
        "ram_total_gb": None,
        "swap_used_gb": None,
        "swap_total_gb": None,
        "cards": [],
        "extra_models": [],
        "voice_services": services,
    }


def build_topology(
    snapshot: dict[str, Any],
    models: list[dict[str, Any]],
    *,
    hostname: str,
    jarvis_model: str = "",
) -> dict[str, Any]:
    """Assemble the map: services with live status, nodes with GPUs, and edges."""
    by_name = {s["name"]: s for s in snapshot.get("services") or []}
    model_by_id = {m["id"]: m for m in models}
    tailscale_dns = snapshot.get("tailscale_dns")
    known = bool(by_name)  # False until the first full service probe has finished

    services: list[dict[str, Any]] = []
    for name, meta in SERVICES.items():
        live = by_name.get(name)
        ts_port = meta["tailscale"]
        remote = None
        if tailscale_dns and ts_port:
            remote = f"https://{tailscale_dns}" + ("" if ts_port == 443 else f":{ts_port}") + "/"
        services.append({
            "id": name,
            "label": meta["label"],
            "role": meta["role"],
            "layer": meta["layer"],
            "port": meta["port"],
            "url": live["url"] if live else f"http://127.0.0.1:{meta['port']}",
            "remote_url": remote,
            "up": _service_up(name, live, known=known),
            "detail": (live or {}).get("detail", ""),
            "controllable": meta["control"],
        })

    host = snapshot.get("host") or {}
    local_cards = []
    for g in snapshot.get("gpus") or []:
        mid = g.get("model_id")
        local_cards.append({
            "id": g["id"],
            "capacity_gb": g.get("capacity_gb"),
            "used_gb": g.get("vram_used_est_gb") or 0.0,
            "model_id": mid,
            "model_name": g.get("model_name"),
            "jarvis": bool(mid and mid == jarvis_model),
            "temp_c": g.get("pkg_temp_c"),
            "power_w": g.get("power_w"),
        })
    nodes: list[dict[str, Any]] = [{
        "id": _node_id("local"),
        "key": "local",
        "kind": "main",
        "label": hostname,
        "role": "Main node",
        "up": snapshot.get("swap_up", False),
        "link": "loopback",
        "url": None,
        "cpu": host.get("cpu_model"),
        "cpu_pct": host.get("cpu_pct"),
        "ram_used_gb": host.get("ram_used_gb"),
        "ram_total_gb": host.get("ram_total_gb"),
        "swap_used_gb": host.get("swap_used_gb"),
        "swap_total_gb": host.get("swap_total_gb"),
        "cards": local_cards,
    }]

    for peer in snapshot.get("peers") or []:
        if peer.get("role") == "voice":
            nodes.append(_voice_node(peer))
            continue
        loaded = list(peer.get("loaded_models") or [])
        # Stale numbers from an unreachable peer would mislead: show none.
        peer_host = (peer.get("host") or {}) if peer.get("up") else {}
        cards = []
        remaining = list(loaded)
        for card_id, cap in (peer.get("cards") or {}).items():
            mid = remaining.pop(0) if remaining else None
            m = model_by_id.get(mid or "")
            cards.append({
                "id": card_id,
                "capacity_gb": cap,
                "used_gb": float(m["vram_gb"]) if m else 0.0,
                "model_id": mid,
                "model_name": m["name"] if m else mid,
                "jarvis": bool(mid and mid == jarvis_model),
                "temp_c": None,
                "power_w": None,
            })
        nodes.append({
            "id": _node_id(peer["key"]),
            "key": peer["key"],
            "kind": "compute",
            "label": peer.get("label") or peer["key"],
            "role": "Compute peer",
            "up": bool(peer.get("up")),
            "link": "tailscale :9443",
            "url": peer.get("url"),
            "cpu": None,
            "cpu_pct": peer_host.get("cpu_pct"),
            "cpu_threads": peer_host.get("cpu_threads"),
            "ram_used_gb": peer_host.get("ram_used_gb"),
            "ram_total_gb": peer_host.get("ram_total_gb"),
            "swap_used_gb": peer_host.get("swap_used_gb"),
            "swap_total_gb": peer_host.get("swap_total_gb"),
            "cards": cards,
            # Loaded models the peer has no card entry for (e.g. CPU-only).
            "extra_models": remaining,
        })

    edges = [{"from": a, "to": b, "label": label} for a, b, label in EDGES]
    for node in nodes:
        if node.get("kind") == "voice":
            # J.A.R.V.I.S. calls a voice node directly; llama-swap isn't involved.
            edges.append({"from": "jarvis", "to": node["id"], "label": "voice"})
            continue
        edges.append({
            "from": "llama-swap",
            "to": node["id"],
            "label": "local" if node["key"] == "local" else "peer proxy",
        })

    return {
        "tailscale_dns": tailscale_dns,
        "clients": {
            "id": CLIENTS_ID,
            "label": "Phone & Desktop",
            "detail": "Private Tailscale HTTPS (tailscale serve, never funnel)",
        },
        "services": services,
        "nodes": nodes,
        "edges": edges,
        "jarvis_model": jarvis_model,
    }
