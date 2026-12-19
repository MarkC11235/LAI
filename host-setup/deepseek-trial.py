#!/usr/bin/env python3
"""Local DeepSeek 1214 preflight and isolated smoke test."""

import argparse
import fcntl
import hashlib
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from lai import bench, host  # noqa: E402
from lai.proxy import Proxy  # noqa: E402

ROOT = Path.home() / "models/DeepSeek-V4.1-Flash-1214"
OUT = REPO / ".lai-local/ds1214"
MODEL = "deepseek-v41-flash-1214"
PORT = 18241
URL = f"http://127.0.0.1:{PORT}"
META = "engram_meta.safetensors"
DIGEST = "c619d2ecf7e02bff105c96c7ef9e2e1ef02c1cfb7d55369045d5da672561d88e"


def stage(root, out):
    sizes = json.loads((out / "sizes.json").read_text())
    if len(sizes) != 50:
        raise SystemExit("Incomplete manifest")
    pending = []
    for name, size in sizes.items():
        path = root / name
        if not path.is_file() or path.stat().st_size != size:
            pending.append(name)
    print(f"{50 - len(pending)}/50 files at expected size")
    if pending:
        raise SystemExit(f"Download incomplete or wrong size, first pending file {pending[0]}")
    if hashlib.sha256((out / META).read_bytes()).hexdigest() != DIGEST:
        raise SystemExit("Unexpected Engram metadata")
    model = out / MODEL
    model.mkdir(exist_ok=True)
    sources = [root / name for name in sizes if name.startswith("exl3-2.5/")]
    for src in [*sources, out / META]:
        dest = model / src.name
        if not dest.is_symlink() or dest.readlink() != src:
            if dest.is_symlink():
                dest.unlink()
            dest.symlink_to(src)
    return model


def guard(initial=False):
    available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    if available < (36 if initial else 8) * 1024**2:
        raise SystemExit("Insufficient available RAM")
    reply = Proxy("http://127.0.0.1:9090").running(timeout=2)
    if not reply.ok or reply.json().get("running") != []:
        raise SystemExit("Production proxy busy or unavailable")
    if initial:
        usage = [v for k, v in host.memory_snapshot().items() if k != "ram"]
        if len(usage) != 2 or max(usage) > 3072:
            raise SystemExit("Expected two idle Xe GPUs")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", PORT))


def probe():
    proxy = Proxy(URL)
    models = proxy.list_models().json()["data"]
    if [m["id"] for m in models] != [MODEL]:
        raise SystemExit("Unexpected model ID")
    config = dict(model=MODEL, profile="quick", thinking="off", timeout=300)
    row, answer, _ = bench.request(
        proxy, config, [dict(role="user", content="What is 17 + 25? Reply with digits only.")], 64
    )
    checks = {"chat": answer.strip().rstrip(".") == "42"}
    report = dict(model=MODEL, chat=row, checks=checks)
    try:
        bench.acceptance(proxy, config, checks)
    finally:
        (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        print(report)
    if not all(checks.values()):
        raise SystemExit("Smoke test failed")


def stop(child):
    if child and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=20)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def verify(model):
    guard(True)
    cmd = [
        OUT / "xe-serve",
        "serve",
        "--model",
        model,
        "--engram-dir",
        ROOT / "engram",
        "--kernels",
        OUT / "kernels",
        "--served-model-name",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--no-update-check",
        "--vram-reserve-mb",
        "1536",
        "--pp",
        "auto",
        "--devices",
        "all",
        "--moe-host-gb",
        "20",
        "--max-seq",
        "32768",
        "--dspark",
        "5",
        "--moe-hot-profile",
        OUT / "hot.xeh1",
    ]
    with (OUT / "server.log").open("w") as log:
        print("Loading on both GPUs. See", log.name, flush=True)
        server = subprocess.Popen(cmd, stdout=log, stderr=log)
        test = None
        try:
            deadline = time.monotonic() + 900
            while server.poll() is None:
                guard()
                if time.monotonic() > deadline:
                    raise SystemExit("Trial timed out")
                if test is None and Proxy(URL).healthy(timeout=1):
                    test = subprocess.Popen([sys.executable, __file__, "_probe"])
                    deadline = time.monotonic() + 1200
                if test and test.poll() is not None:
                    raise SystemExit(test.returncode)
                time.sleep(2)
            raise SystemExit(f"Server exited, inspect {log.name}")
        finally:
            stop(test)
            stop(server)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "verify", "_probe"], metavar="check|verify")
    action = parser.parse_args().action
    if action == "_probe":
        return probe()
    if not (OUT / "xe-serve").is_file():
        raise SystemExit("Run host-setup/16-prepare-deepseek.sh first")
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.run([OUT / "xe-serve", "--version"], check=True)
        subprocess.run([OUT / "xe-serve", "--list-devices"], check=True)
        model = stage(ROOT, OUT)
        if action == "verify":
            verify(model)


if __name__ == "__main__":
    main()
