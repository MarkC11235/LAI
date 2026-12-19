"""Live hardware + stack + model registry telemetry for the J.A.R.V.I.S. HUD.

Reads real Intel Arc Pro B70 sensors directly from Linux `xe` DRM sysfs
(no root, no subprocess overhead), combines them with `models.py`,
`llama-swap /running`, and `lai.stack.collect_status()`.
"""

from __future__ import annotations

import contextlib
import os
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from jarvis.server.voice import CHATTERBOX_PORT, PIPER_PORT, SPEACHES_PORT, peer_service_url
from lai import paths, registry, stack
from lai.proxy import Proxy, parse_running

# What a voice node (Settings.voice_peers) serves, probed directly: it runs no
# llama-swap, so there is no /running or /metrics to read.
VOICE_SERVICES = (
    ("Speaches", SPEACHES_PORT, "/health", "Whisper STT, Kokoro"),
    ("Piper", PIPER_PORT, "/v1/models", "J.A.R.V.I.S. voice"),
    ("Chatterbox", CHATTERBOX_PORT, "/health", "voice clone"),
)


def voice_node_label(name: str, url: str) -> str:
    """'mark-Victus' for https://mark-victus.<tailnet>: the hosts/ registry's spelling
    (MagicDNS names are lowercase), else the bare hostname, else the voice-peer name."""
    host = (urllib.parse.urlparse(url).hostname or "").split(".")[0]
    for registry_file in sorted(paths.HOSTS_DIR.glob("*.py")):
        if host and registry_file.stem.lower() == host.lower():
            return registry_file.stem
    return host or name


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _read_str(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def is_text_model(model: dict[str, Any]) -> bool:
    """Return True for chat/coding LLMs (excludes sd.cpp image/video generators)."""
    return model.get("engine") != "sd.cpp" and model.get("modality") not in ("image", "video")


def _norm_token(value: str) -> str:
    return "".join(ch for ch in value.strip().lower() if ch.isalnum())


JARVIS_TARGET = "JARVIS"
JARVIS_TARGET_ALIASES = {"jarvis", "self", "ownmodel", "jarvismodel"}


def jarvis_worker_model(settings: dict[str, Any], models: list[dict[str, Any]]) -> str | None:
    """J.A.R.V.I.S.'s own chat model, if he may lend it to a coding agent.

    Agents on it use the model that is already resident, so nothing is evicted; his own
    requests queue behind the agent's (one slot) or share decode (two). Then the
    `JARVIS` target exists. When automatic placement may use it is decided by
    `jarvis_auto_placement`.
    """
    if str(settings.get("lend_jarvis_model") or "when_idle").strip().lower() == "off":
        return None
    mid = str(settings.get("default_model") or "").strip()
    meta = next((m for m in models if str(m.get("id")) == mid), None)
    if not meta or meta.get("peer") or not is_text_model(meta):
        return None
    return mid


def jarvis_auto_placement(
    settings: dict[str, Any],
    models: list[dict[str, Any]],
    *,
    last_user_message_at: float | None,
    now: float,
) -> bool:
    """May automatic task placement put an agent on J.A.R.V.I.S.'s model right now?

    "always", or "when_idle" and the user hasn't chatted for `jarvis_idle_minutes`. A
    model with a spare slot (`parallel >= 2`) never makes him wait, so it is always allowed.
    """
    mid = jarvis_worker_model(settings, models)
    if not mid:
        return False
    policy = str(settings.get("lend_jarvis_model") or "when_idle").strip().lower()
    meta = next((m for m in models if str(m.get("id")) == mid), {})
    if policy == "always" or int(meta.get("parallel") or 1) >= 2:
        return True
    idle_s = float(settings.get("jarvis_idle_minutes") or 20) * 60
    return last_user_message_at is None or now - last_user_message_at >= idle_s


def effective_target_models(
    settings: dict[str, Any],
    models: list[dict[str, Any]],
) -> dict[str, str]:
    """Return the effective coding-agent model ID for every compute target with text models.

    Keys are canonical target IDs (e.g. ``"SYCL0"``, ``"SYCL1"``, ``"ALL"``, ``"HP"``).
    Saved overrides in ``settings["agent_models_by_target"]`` win when they point to an
    enabled text model on that target; otherwise ``default_coding_model`` (if on that target)
    or the target's first enabled text model is used.
    """
    text_models = [m for m in models if is_text_model(m)]
    by_target: dict[str, list[dict[str, Any]]] = {}
    for m in text_models:
        dev = str(m.get("device") or "ALL").upper()
        by_target.setdefault(dev, []).append(m)

    raw_overrides = settings.get("agent_models_by_target")
    overrides: dict[str, str] = {}
    if isinstance(raw_overrides, dict):
        for k, v in raw_overrides.items():
            if isinstance(k, str) and isinstance(v, str) and v.strip():
                overrides[k.strip().upper()] = v.strip()

    default_coding = str(settings.get("default_coding_model") or "").strip()
    result: dict[str, str] = {}
    for target_key, candidates in by_target.items():
        candidate_ids = {str(m["id"]) for m in candidates}
        chosen = overrides.get(target_key)
        if chosen in candidate_ids:
            result[target_key] = chosen
        elif default_coding in candidate_ids:
            result[target_key] = default_coding
        else:
            result[target_key] = str(candidates[0]["id"])
    jarvis_model = jarvis_worker_model(settings, models)
    if jarvis_model:
        result[JARVIS_TARGET] = jarvis_model
    return result


def resolve_target_key(raw_target: str, models: list[dict[str, Any]]) -> str | None:
    """Resolve a machine or GPU hint (e.g. 'hp', 'mark-HP', 'sycl1', 'c1') to a target ID."""
    norm = _norm_token(raw_target)
    if not norm:
        return None

    text_models = [m for m in models if is_text_model(m)]
    available_targets = {str(m.get("device") or "ALL").upper() for m in text_models}

    local_aliases = {
        "sycl0": "SYCL0",
        "c0": "SYCL0",
        "gpu0": "SYCL0",
        "card0": "SYCL0",
        "b700": "SYCL0",
        "sycl1": "SYCL1",
        "c1": "SYCL1",
        "gpu1": "SYCL1",
        "card1": "SYCL1",
        "b701": "SYCL1",
        "local": "SYCL1",
        "desktop": "SYCL1",
        "marksdesktop": "SYCL1",
        "all": "ALL",
        "both": "ALL",
        "dual": "ALL",
        "dualcard": "ALL",
    }
    if norm in local_aliases and local_aliases[norm] in available_targets:
        return local_aliases[norm]
    if norm in JARVIS_TARGET_ALIASES:
        return JARVIS_TARGET

    # Exact match against device / peer key / peer label
    for m in text_models:
        dev = str(m.get("device") or "ALL").upper()
        tokens = {_norm_token(dev)}
        if m.get("peer"):
            tokens.add(_norm_token(str(m["peer"])))
        if m.get("peer_label"):
            tokens.add(_norm_token(str(m["peer_label"])))
        if norm in tokens:
            return dev

    # Prefix / substring match (e.g. "hpnode" or "mark" -> HP)
    for m in text_models:
        dev = str(m.get("device") or "ALL").upper()
        for candidate in (dev, str(m.get("peer") or ""), str(m.get("peer_label") or "")):
            cn = _norm_token(candidate)
            if cn and (norm in cn or cn in norm):
                return dev
    return None


def resolve_coding_model(
    settings: dict[str, Any],
    models: list[dict[str, Any]],
    *,
    model: str | None = None,
    target: str | None = None,
) -> tuple[str, str | None]:
    """Resolve (model_id, target_key) for a coding session from explicit model, target, or defaults."""
    text_models = [m for m in models if is_text_model(m)]
    by_id = {str(m["id"]): m for m in text_models}
    eff_targets = effective_target_models(settings, models)

    raw_model = str(model or "").strip()
    raw_target = str(target or "").strip()

    if raw_model:
        # Exact match first
        if raw_model in by_id:
            dev = str(by_id[raw_model].get("device") or "ALL").upper()
            return raw_model, dev
        # If target was also given and raw_model is a bare peer model id, try "<peer>/<model>"
        if raw_target:
            resolved_target = resolve_target_key(raw_target, models)
            if resolved_target:
                for m in text_models:
                    dev = str(m.get("device") or "").upper()
                    if dev == resolved_target and str(m["id"]).endswith(f"/{raw_model}"):
                        return str(m["id"]), resolved_target
        # Case-insensitive or bare-suffix unique match on peer models
        low = raw_model.lower()
        for mid, m in by_id.items():
            if mid.lower() == low:
                return mid, str(m.get("device") or "ALL").upper()
        suffix_matches = [m for mid, m in by_id.items() if mid.lower().endswith(f"/{low}")]
        if len(suffix_matches) == 1:
            m = suffix_matches[0]
            return str(m["id"]), str(m.get("device") or "ALL").upper()
        # Preserve unknown explicit model IDs (tests or custom llama-swap entries)
        return raw_model, (resolve_target_key(raw_target, models) if raw_target else None)

    if raw_target:
        resolved_target = resolve_target_key(raw_target, models)
        if not resolved_target or resolved_target not in eff_targets:
            known = ", ".join(f"{k} ({v})" for k, v in eff_targets.items()) or "none"
            raise ValueError(f"Unknown compute target '{raw_target}'. Available targets: {known}")
        return eff_targets[resolved_target], resolved_target

    default_model = str(settings.get("default_coding_model") or "")
    if default_model in by_id:
        return default_model, str(by_id[default_model].get("device") or "ALL").upper()
    return default_model, None


_GIB = 1024**3


def parse_host_metrics(text: str) -> dict[str, Any]:
    """Host RAM, swap, CPU and load from llama-swap's Prometheus `/metrics` text.

    Returns the same keys as the local host sample, or {} when the text has no
    memory gauges (an older llama-swap, or an error page).
    """
    values: dict[str, float] = {}
    cores: list[float] = []
    for line in text.splitlines():
        if not line.startswith("llamaswap_"):
            continue
        name_labels, _, raw = line.rpartition(" ")
        try:
            value = float(raw)
        except ValueError:
            continue
        if name_labels.startswith("llamaswap_cpu_util_percent{"):
            cores.append(value)
        elif name_labels == 'llamaswap_load_average{interval="1m"}':
            values["load_1m"] = value
        elif "{" not in name_labels:
            values[name_labels.removeprefix("llamaswap_")] = value
    total = values.get("memory_total_bytes")
    if not total:
        return {}
    used = values.get("memory_used_bytes", 0.0)
    swap_total = values.get("swap_total_bytes") or 0.0
    return {
        "ram_total_gb": round(total / _GIB, 1),
        "ram_used_gb": round(used / _GIB, 1),
        "ram_pct": round(100.0 * used / total, 1),
        "swap_total_gb": round(swap_total / _GIB, 1) if swap_total else None,
        "swap_used_gb": round(values.get("swap_used_bytes", 0.0) / _GIB, 1) if swap_total else None,
        "cpu_pct": round(sum(cores) / len(cores), 1) if cores else None,
        "cpu_threads": len(cores) or None,
        "load_1m": values.get("load_1m"),
    }


def resolve_unload_target(
    swap_base_url: str,
    models: list[dict[str, Any]],
    model_id: str | None,
) -> tuple[str, str | None]:
    """Return ``(proxy_url, model_id_for_proxy)`` for unloading a local or peer model."""
    if not model_id:
        return swap_base_url, None
    entry = next((m for m in models if m["id"] == model_id), None)
    if entry and entry.get("peer") and entry.get("peer_url"):
        bare = model_id.split("/", 1)[1] if "/" in model_id else model_id
        return str(entry["peer_url"]).rstrip("/"), bare
    return swap_base_url, model_id


class TelemetryCollector:
    """Samples dual Intel Arc B70 sysfs sensors, host CPU/RAM, and LAI stack state."""

    def __init__(self, swap_base_url: str, *, jarvis_port: int = 3100, drm_root: Path | None = None) -> None:
        self.swap_base_url = swap_base_url
        self.jarvis_port = jarvis_port
        self.drm_root = drm_root or Path("/sys/class/drm")
        self._energy_prev: dict[str, tuple[float, int]] = {}
        self._cpu_prev: tuple[int, int] | None = None
        self._cached_services: list[dict[str, Any]] = []
        self._cached_peers: list[dict[str, Any]] = []
        self._peer_fail_counts: dict[str, int] = {}
        self._cached_tailscale_dns: str | None = None
        self._services_lock = threading.Lock()

    def load_registry_models(self) -> tuple[dict[str, float], list[dict[str, Any]]]:
        reg = registry.load(paths.registry_file())
        models = [
            {
                "id": m.id,
                "name": m.name,
                "engine": m.engine,
                "modality": m.modality,
                "device": m.device or "ALL",
                "peer": None,
                "peer_label": None,
                "peer_url": None,
                "vram_gb": m.vram_gb,
                "context": m.context,
                "slot_context": m.slot_context,
                "max_output": m.max_output,
                "vision": m.vision,
                "tools": m.tools,
                "reasoning_field": m.reasoning_field,
                "ttl": m.ttl if m.ttl is not None else reg.settings.idle_ttl_s,
                "parallel": m.parallel,
                "notes": m.notes,
            }
            for m in reg.active()
        ]
        for pm in reg.peers:
            for m in pm.models:
                models.append({
                    "id": pm.qualified_id(m),
                    "name": f"{m.name} · {pm.label}",
                    "engine": m.engine,
                    "modality": m.modality,
                    "device": pm.key.upper(),
                    "peer": pm.key,
                    "peer_label": pm.label,
                    "peer_url": pm.peer.url.rstrip("/"),
                    "vram_gb": m.vram_gb,
                    "context": m.context,
                    "slot_context": m.slot_context,
                    "max_output": m.max_output,
                    "vision": m.vision,
                    "tools": m.tools,
                    "reasoning_field": m.reasoning_field,
                    "ttl": m.ttl if m.ttl is not None else reg.settings.idle_ttl_s,
                "parallel": m.parallel,
                    "notes": m.notes,
                })
        return dict(reg.settings.cards), models

    def _discover_intel_cards(self) -> list[Path]:
        if not self.drm_root.exists():
            return []
        cards: list[tuple[int, Path]] = []
        for entry in self.drm_root.iterdir():
            name = entry.name
            if not name.startswith("card") or not name[4:].isdigit():
                continue
            vendor = _read_str(entry / "device/vendor")
            if vendor and vendor.lower() == "0x8086":
                cards.append((int(name[4:]), entry))
        cards.sort(key=lambda pair: pair[0])
        return [p for _, p in cards]

    def _sample_card_hw(self, card_name: str, card_dir: Path | None, now: float) -> dict[str, Any]:
        info: dict[str, Any] = {
            "drm": card_dir.name if card_dir else None,
            "pkg_temp_c": None,
            "vram_temp_c": None,
            "fan_rpm": None,
            "power_w": None,
            "freq_mhz": None,
            "max_freq_mhz": None,
        }
        if not card_dir:
            return info

        dev = card_dir / "device"
        info["freq_mhz"] = _read_int(dev / "tile0/gt0/freq0/act_freq")
        info["max_freq_mhz"] = _read_int(dev / "tile0/gt0/freq0/max_freq")

        hwmon_root = dev / "hwmon"
        if hwmon_root.exists():
            for hw in sorted(hwmon_root.iterdir()):
                labels: dict[str, str] = {}
                for lbl in hw.glob("*_label"):
                    val = _read_str(lbl)
                    if val:
                        labels[val] = lbl.name[: -len("_label")]
                pkg_prefix = labels.get("pkg", "temp2")
                vram_prefix = labels.get("vram", "temp3")
                pkg_mc = _read_int(hw / f"{pkg_prefix}_input")
                vram_mc = _read_int(hw / f"{vram_prefix}_input")
                if pkg_mc is not None:
                    info["pkg_temp_c"] = round(pkg_mc / 1000.0, 1)
                if vram_mc is not None:
                    info["vram_temp_c"] = round(vram_mc / 1000.0, 1)
                fan = _read_int(hw / "fan1_input")
                if fan is not None:
                    info["fan_rpm"] = fan

                energy_prefix = labels.get("card", "energy1")
                energy_uj = _read_int(hw / f"{energy_prefix}_input")
                if energy_uj is not None:
                    prev = self._energy_prev.get(card_name)
                    self._energy_prev[card_name] = (now, energy_uj)
                    if prev is not None:
                        dt = now - prev[0]
                        delta_uj = energy_uj - prev[1]
                        if dt > 0.05 and delta_uj >= 0:
                            info["power_w"] = round(delta_uj / (dt * 1_000_000.0), 1)
                break
        return info

    def _sample_cpu_hwmon(self) -> dict[str, Any]:
        """Read AMD k10temp (Tctl/Tccd1/Tccd2) and DDR5 spd5118 temps from /sys/class/hwmon."""
        info: dict[str, Any] = {
            "cpu_temp_c": None,
            "ccd1_temp_c": None,
            "ccd2_temp_c": None,
            "ram_temp_c": None,
        }
        hwmon_root = Path("/sys/class/hwmon")
        if not hwmon_root.exists():
            return info
        ram_temps: list[float] = []
        for hw in sorted(hwmon_root.iterdir()):
            name = _read_str(hw / "name")
            if name in ("k10temp", "zenpower", "coretemp"):
                labels: dict[str, str] = {}
                for lbl in hw.glob("temp*_label"):
                    val = _read_str(lbl)
                    if val:
                        labels[val.lower()] = lbl.name[: -len("_label")]
                tctl = labels.get("tctl") or labels.get("tdie") or labels.get("package id 0") or "temp1"
                val_mc = _read_int(hw / f"{tctl}_input")
                if val_mc is not None:
                    info["cpu_temp_c"] = round(val_mc / 1000.0, 1)
                for key, label in (("ccd1_temp_c", "tccd1"), ("ccd2_temp_c", "tccd2")):
                    if label in labels:
                        mc = _read_int(hw / f"{labels[label]}_input")
                        if mc is not None:
                            info[key] = round(mc / 1000.0, 1)
            elif name == "spd5118":
                mc = _read_int(hw / "temp1_input")
                if mc is not None:
                    ram_temps.append(round(mc / 1000.0, 1))
        if ram_temps:
            info["ram_temp_c"] = max(ram_temps)
        return info

    def _sample_cpu_freq(self) -> tuple[float | None, float | None]:
        """Average active CPU frequency and max boost frequency in GHz."""
        cur_vals: list[int] = []
        max_khz: int | None = None
        cpu_root = Path("/sys/devices/system/cpu")
        if cpu_root.exists():
            for entry in cpu_root.glob("cpu[0-9]*/cpufreq"):
                cur = _read_int(entry / "scaling_cur_freq")
                if cur is not None:
                    cur_vals.append(cur)
                if max_khz is None:
                    max_khz = _read_int(entry / "cpuinfo_max_freq")
        cur_ghz = round((sum(cur_vals) / len(cur_vals)) / 1_000_000.0, 2) if cur_vals else None
        max_ghz = round(max_khz / 1_000_000.0, 2) if max_khz else None
        return cur_ghz, max_ghz

    def _sample_cpu_model(self) -> tuple[str | None, int | None]:
        model: str | None = None
        threads = os.cpu_count()
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    model = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
        return model, threads

    def _sample_host(self) -> dict[str, Any]:
        mem_total_kb = 0
        mem_avail_kb = 0
        swap_total_kb = 0
        swap_free_kb = 0
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    mem_total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_avail_kb = int(line.split()[1])
                elif line.startswith("SwapTotal:"):
                    swap_total_kb = int(line.split()[1])
                elif line.startswith("SwapFree:"):
                    swap_free_kb = int(line.split()[1])
        except (OSError, ValueError):
            pass

        cpu_pct: float | None = None
        try:
            first = Path("/proc/stat").read_text().splitlines()[0].split()
            if first[0] == "cpu":
                vals = [int(v) for v in first[1:8]]
                idle = vals[3] + vals[4]
                total = sum(vals)
                if self._cpu_prev is not None:
                    prev_idle, prev_total = self._cpu_prev
                    dt = total - prev_total
                    if dt > 0:
                        cpu_pct = round(100.0 * (1.0 - (idle - prev_idle) / dt), 1)
                self._cpu_prev = (idle, total)
        except (OSError, ValueError, IndexError):
            pass

        load_1m = load_5m = load_15m = None
        with contextlib.suppress(OSError):
            l1, l5, l15 = os.getloadavg()
            load_1m, load_5m, load_15m = round(l1, 2), round(l5, 2), round(l15, 2)

        total_gb = round(mem_total_kb / (1024 * 1024), 1) if mem_total_kb else None
        used_gb = (
            round((mem_total_kb - mem_avail_kb) / (1024 * 1024), 1)
            if mem_total_kb and mem_avail_kb
            else None
        )
        ram_pct = round(100.0 * used_gb / total_gb, 1) if used_gb is not None and total_gb else None
        cpu_model, cpu_threads = self._sample_cpu_model()
        cur_ghz, max_ghz = self._sample_cpu_freq()
        temps = self._sample_cpu_hwmon()
        return {
            "cpu_model": cpu_model,
            "cpu_threads": cpu_threads,
            "cpu_pct": cpu_pct,
            "cpu_ghz": cur_ghz,
            "cpu_max_ghz": max_ghz,
            "load_1m": load_1m,
            "load_5m": load_5m,
            "load_15m": load_15m,
            "ram_used_gb": used_gb,
            "ram_total_gb": total_gb,
            "ram_pct": ram_pct,
            "swap_total_gb": round(swap_total_kb / (1024 * 1024), 1) if swap_total_kb else None,
            "swap_used_gb": (
                round((swap_total_kb - swap_free_kb) / (1024 * 1024), 1) if swap_total_kb else None
            ),
            **temps,
        }

    @staticmethod
    def _probe_peer(pm: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        peer_url = pm.peer.url.rstrip("/")
        peer_proxy = Proxy(peer_url)
        # Background thread only — 3s accommodates Wi-Fi power-save + fresh TLS 1.3 handshake
        peer_up = peer_proxy.healthy(timeout=3.0)
        peer_loaded: list[str] = []
        bare_loaded: list[str] = []
        if peer_up:
            for item in parse_running(peer_proxy.running(timeout=3.0)):
                bare = str(item.get("model") or "")
                if bare:
                    bare_loaded.append(bare)
                    peer_loaded.append(f"{pm.key}/{bare}")
        peer_host: dict[str, Any] = {}
        if peer_up:
            resp = peer_proxy.request("/metrics", timeout=3.0)
            if resp.ok:
                peer_host = parse_host_metrics(resp.text)
        peer_state = {
            "key": pm.key,
            "id": pm.key.upper(),
            "label": pm.label,
            "url": peer_url,
            "up": peer_up,
            "loaded_models": peer_loaded,
            "cards": dict(getattr(pm, "cards", {}) or {}),
            # RAM/CPU from the peer llama-swap's /metrics; empty if it has none.
            "host": peer_host,
            "role": "compute",
        }
        service_row = {
            "name": f"peer:{pm.key}",
            "url": peer_url,
            "up": peer_up,
            "detail": (
                f"{pm.label} · loaded: {', '.join(bare_loaded)}"
                if peer_up and bare_loaded
                else f"{pm.label} · idle"
                if peer_up
                else f"{pm.label} · unreachable"
            ),
        }
        return peer_state, service_row

    @staticmethod
    def _probe_voice_node(name: str, url: str) -> tuple[dict[str, Any], dict[str, Any]]:
        label = voice_node_label(name, url)

        def probe(service: tuple[str, int, str, str]) -> dict[str, Any]:
            svc_name, port, path, role = service
            ok = Proxy(peer_service_url(url, port)).request(path, timeout=3.0).ok
            return {"name": svc_name, "port": port, "role": role, "up": ok}

        with ThreadPoolExecutor(max_workers=len(VOICE_SERVICES)) as pool:
            services = list(pool.map(probe, VOICE_SERVICES))
        up = any(svc["up"] for svc in services)
        peer_state = {
            "key": name,
            "id": name.upper(),
            "label": label,
            "url": url.rstrip("/"),
            "up": up,
            "loaded_models": [],  # serves no LLMs
            "cards": {},
            "host": {},
            "role": "voice",
            "voice_services": services,
        }
        listed = ", ".join(f"{svc['name']} {'up' if svc['up'] else 'down'}" for svc in services)
        service_row = {
            "name": f"peer:{name}",
            "url": url.rstrip("/"),
            "up": up,
            "detail": f"{label} · voice node · {listed}",
        }
        return peer_state, service_row

    def has_cached_services(self) -> bool:
        return bool(self._cached_services)

    def snapshot(self, *, include_services: bool = True) -> dict[str, Any]:
        now = time.monotonic()
        cards_cap, models = self.load_registry_models()
        model_by_id = {m["id"]: m for m in models}

        proxy = Proxy(self.swap_base_url)
        swap_up = proxy.healthy()
        running_items = parse_running(proxy.running()) if swap_up else []
        loaded_ids = [item.get("model", "") for item in running_items if item.get("model")]
        running_meta = {item.get("model", ""): item for item in running_items}

        intel_dirs = self._discover_intel_cards()
        gpu_cards: list[dict[str, Any]] = []
        for idx, (card_name, cap_gb) in enumerate(cards_cap.items()):
            card_dir = intel_dirs[idx] if idx < len(intel_dirs) else None
            hw = self._sample_card_hw(card_name, card_dir, now)

            resident_model = None
            used_vram_gb = 0.0
            for mid in loaded_ids:
                m = model_by_id.get(mid)
                if not m:
                    continue
                if m["device"] == card_name:
                    resident_model = mid
                    used_vram_gb = float(m["vram_gb"])
                    break
                if m["device"] == "ALL":
                    resident_model = mid
                    used_vram_gb = round(float(m["vram_gb"]) / max(1, len(cards_cap)), 1)
                    break

            gpu_cards.append({
                "id": card_name,
                "capacity_gb": cap_gb,
                "vram_used_est_gb": used_vram_gb,
                "model_id": resident_model,
                "model_name": model_by_id[resident_model]["name"] if resident_model in model_by_id else None,
                "runtime": running_meta.get(resident_model, {}) if resident_model else {},
                **hw,
            })

        if include_services:
            with self._services_lock:
                reg = registry.load(paths.registry_file())
                reg_peers = reg.peers
                compute_keys = {pm.key for pm in reg_peers}
                # A name in both maps is shown once, as the compute peer.
                voice_nodes = [
                    (name, url) for name, url in reg.settings.voice_peers.items()
                    if name not in compute_keys
                ]
                max_workers = max(2, len(reg_peers) + len(voice_nodes) + 2)
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    rows_fut = pool.submit(stack.collect_status, proxy, jarvis_port=self.jarvis_port)
                    dns_fut = pool.submit(stack.tailscale_dns_name)
                    peer_futs = [pool.submit(self._probe_peer, pm) for pm in reg_peers]
                    peer_futs += [pool.submit(self._probe_voice_node, n, u) for n, u in voice_nodes]

                    rows = rows_fut.result()
                    dns_name = dns_fut.result()
                    peer_results = [f.result() for f in peer_futs]

                services_list = [
                    {
                        "name": r.name,
                        "url": r.url,
                        "up": True if r.name == "jarvis" else r.up,
                        "detail": r.detail,
                    }
                    for r in rows
                ]
                prev_by_key = {p["key"]: p for p in self._cached_peers}
                peer_states: list[dict[str, Any]] = []
                for peer_state, service_row in peer_results:
                    key = peer_state["key"]
                    if peer_state["up"]:
                        self._peer_fail_counts[key] = 0
                    else:
                        fails = self._peer_fail_counts.get(key, 0) + 1
                        self._peer_fail_counts[key] = fails
                        prev = prev_by_key.get(key)
                        # Tolerate a single transient Wi-Fi/TLS timeout when previously online
                        if prev and prev.get("up") and fails < 2:
                            peer_state = dict(prev)
                            service_row = {
                                **service_row,
                                "up": True,
                                "detail": f"{peer_state['label']} · idle",
                            }
                    peer_states.append(peer_state)
                    services_list.append(service_row)
                if services_list:
                    self._cached_services = services_list
                self._cached_peers = peer_states
                self._cached_tailscale_dns = dns_name

        all_loaded = list(loaded_ids)
        for peer_info in self._cached_peers:
            for mid in peer_info.get("loaded_models", []):
                if mid not in all_loaded:
                    all_loaded.append(mid)

        return {
            "ts": time.time(),
            "swap_up": swap_up,
            "loaded_models": all_loaded,
            "gpus": gpu_cards,
            "peers": list(self._cached_peers),
            "host": self._sample_host(),
            "services": list(self._cached_services),
            "tailscale_dns": self._cached_tailscale_dns,
        }
