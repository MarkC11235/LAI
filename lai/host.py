"""Everything lai reads from the machine, behind one seam.

Checks and rendering take a `Host` instead of touching the filesystem directly,
so tests substitute a fake and the rules stay pure functions of the registry.
"""

from __future__ import annotations

import glob
import json
import os
import re
import subprocess
from pathlib import Path

from lai.schema import Settings

# Newer builds print "version: 0.5.0-dev (build 11259, commit ...)"; older ones
# printed "version: 10729 (1e5ad35d5)". The trailing \s stops the old form
# matching the 0 in 0.5.0.
_BUILD_NUMBER = re.compile(r"\(build (\d+)|version:\s*(\d+)\s")


def build_number(version_output: str) -> int | None:
    """The build number in `llama-server --version` output, or None."""
    match = _BUILD_NUMBER.search(version_output)
    return int(match.group(1) or match.group(2)) if match else None


class Host:
    def __init__(self, settings: Settings, env_wrapper: Path) -> None:
        self.settings = settings
        self.env_wrapper = env_wrapper
        self._builds: dict[Path, int | None] = {}

    def find(self, relative_pattern: str) -> str | None:
        """First match (sorted) of a glob under the model directory, or None."""
        matches = sorted(glob.glob(str(self.settings.model_dir / relative_pattern)))
        return matches[0] if matches else None

    def exists(self, path: Path) -> bool:
        return path.exists()

    def read_text(self, path: Path) -> str | None:
        try:
            return path.read_text()
        except OSError:
            return None

    def llama_build(self, server: Path | None = None, wrapper: Path | None = None) -> int | None:
        """The build number (e.g. 10729) of a llama-server binary, or None if it
        can't be read. Defaults to Settings.llama_server and the shared wrapper.

        Tried through the generated wrapper first: a bare llama-server built with
        icpx (SYCL) dies without oneAPI on the library path. Probed once per
        binary, then cached.
        """
        server = server or self.settings.llama_server
        if server not in self._builds:
            self._builds[server] = self._probe_build(server, wrapper or self.env_wrapper)
        return self._builds[server]

    def _probe_build(self, server: Path, wrapper: Path) -> int | None:
        candidates = []
        if wrapper.exists() and os.access(wrapper, os.X_OK):
            candidates.append([str(wrapper), "--version"])
        candidates.append([str(server), "--version"])
        for argv in candidates:
            try:
                result = subprocess.run(argv, capture_output=True, text=True, timeout=30)
            except (OSError, subprocess.SubprocessError):
                continue
            build = build_number(result.stdout + result.stderr)
            if build is not None:
                return build
        return None


def _xe_memory(node: Path) -> tuple[int, int]:
    """Return total and used bytes across local VRAM regions (Linux xe_drm.h)."""
    import array
    import fcntl
    import struct

    # DRM_IOCTL_XE_DEVICE_QUERY, query 1 (MEM_REGIONS), x86-64 Linux.
    query = struct.Struct("=QIIQQQ")
    with node.open("rb") as device:
        def regions(size=0, address=0):
            request = query.pack(0, 1, size, address, 0, 0)
            return query.unpack(fcntl.ioctl(device, 0xC0286440, request))[2]

        size = regions()
        data = array.array("B", [0]) * size
        regions(size, data.buffer_info()[0])
    # Eight-byte header followed by drm_xe_mem_region entries.
    total = used = 0
    for kind, capacity, allocated in struct.iter_unpack("=H6xQQ64x", data[8:]):
        if kind == 1:
            total += capacity
            used += allocated
    return total, used


def memory_snapshot() -> dict[str, int]:
    """System-wide memory in MiB, keyed by PCI address rather than mutable SYCL order."""
    import struct

    result = {}
    try:
        fields = {s.split(":")[0]: int(s.split()[1]) for s in Path("/proc/meminfo").read_text().splitlines()}
        result["ram"] = (fields["MemTotal"] - fields["MemAvailable"]) // 1024
    except (OSError, KeyError, ValueError):
        pass
    for node in Path("/sys/class/drm").glob("renderD*"):
        device = node / "device"
        try:
            if (device / "driver").resolve().name == "xe":
                total, used = _xe_memory(Path("/dev/dri") / node.name)
                if total:
                    result[device.resolve().name] = used // 2**20
        except (OSError, struct.error):
            continue
    return result

def save_benchmark(directory: Path, report: dict) -> None:
    """Keep the last complete checkpoint readable during a long benchmark."""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (report["id"] + ".json")
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(target)


def benchmark_history(directory: Path, ids: list[str]):
    from lai import LaiError

    paths = {p.stem: p for p in directory.glob("*.json")}
    for key in ids or sorted(paths, reverse=True):
        if key not in paths:
            raise LaiError(f"unknown benchmark {key}")
        report = json.loads(paths[key].read_text())
        if not isinstance(report, dict) or report.get("schema") != 1 or report.get("id") != key:
            raise LaiError(f"unsupported benchmark file {key}")
        yield report
