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
from pathlib import Path
from typing import Any

from lai import paths, registry, stack
from lai.proxy import Proxy, parse_running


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


class TelemetryCollector:
    """Samples dual Intel Arc B70 sysfs sensors, host CPU/RAM, and LAI stack state."""

    def __init__(self, swap_base_url: str, *, jarvis_port: int = 3100, drm_root: Path | None = None) -> None:
        self.swap_base_url = swap_base_url
        self.jarvis_port = jarvis_port
        self.drm_root = drm_root or Path("/sys/class/drm")
        self._energy_prev: dict[str, tuple[float, int]] = {}
        self._cpu_prev: tuple[int, int] | None = None
        self._cached_services: list[dict[str, Any]] = []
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
                "vram_gb": m.vram_gb,
                "context": m.context,
                "slot_context": m.slot_context,
                "max_output": m.max_output,
                "vision": m.vision,
                "tools": m.tools,
                "reasoning_field": m.reasoning_field,
                "ttl": m.ttl if m.ttl is not None else reg.settings.idle_ttl_s,
                "notes": m.notes,
            }
            for m in reg.active()
        ]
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
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    mem_total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    mem_avail_kb = int(line.split()[1])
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
            **temps,
        }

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

        if include_services or not self._cached_services:
            with self._services_lock:
                rows = stack.collect_status(proxy, jarvis_port=self.jarvis_port)
                if rows:
                    self._cached_services = [
                        {
                            "name": r.name,
                            "url": r.url,
                            "up": True if r.name == "jarvis" else r.up,
                            "detail": r.detail,
                        }
                        for r in rows
                    ]
                self._cached_tailscale_dns = stack.tailscale_dns_name()

        return {
            "ts": time.time(),
            "swap_up": swap_up,
            "loaded_models": loaded_ids,
            "gpus": gpu_cards,
            "host": self._sample_host(),
            "services": list(self._cached_services),
            "tailscale_dns": self._cached_tailscale_dns,
        }
