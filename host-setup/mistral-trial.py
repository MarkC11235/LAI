"""Isolated Mistral 5 Nano trial. Invoke through 17-mistral-nano.sh for the SYCL runtime."""

import argparse
import ast
import fcntl
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lai import bench, host  # noqa: E402
from lai.proxy import Proxy  # noqa: E402

MODEL = "mistral-5-nano"
WEIGHTS = Path.home() / "models" / MODEL
BUILD = ROOT / ".lai-local/nemo-src/build-native"
TRIAL = ROOT / ".lai-local" / MODEL
FULL = os.environ.get("NEMO_FULL_VRAM") == "1"
SERVER = ROOT / ".lai-local" / ("nemo-full" if FULL else "nemo-src") / "build-aot/nemo_serve"
OUT = TRIAL / ("full" if FULL else "stock")
PORT = int(os.environ.get("NEMO_TRIAL_PORT", "18252" if FULL else "18251"))
URL = f"http://127.0.0.1:{PORT}"
SIZES = (19998636842, 19978548978, 19998712196, 3314684526)


def check(ctx=32768):
    for i, size in enumerate(SIZES, 1):
        file = WEIGHTS / f"consolidated-{i:05}-of-00004.safetensors"
        if not file.is_file() or file.stat().st_size != size:
            raise SystemExit(f"Missing or unexpected shard size: {file}")
    for path in (SERVER, BUILD / "nemo_plan", WEIGHTS / "tekken.json", WEIGHTS / "params.json"):
        if not path.is_file():
            raise SystemExit(f"Missing {path}")
    subprocess.run(
        [
            BUILD / "nemo_plan",
            "--model",
            WEIGHTS,
            "--gpus",
            "31,32",
            "--no-vision",
            "--ctx",
            str(ctx),
            "--kv",
            "fp8",
            "--w8",
            *(["--full-vram"] if FULL else []),
        ],
        check=True,
    )


def guard(initial=False):
    reply = Proxy("http://127.0.0.1:9090").running(timeout=2)
    if not reply.ok or reply.json().get("running") != []:
        raise SystemExit("Production proxy busy or unavailable. No models were unloaded.")
    available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) / 1024**2
    minimum = (12 if FULL else 52) if initial else 3
    if available < minimum:
        raise SystemExit(f"Available RAM {available:.1f} GiB below trial threshold {minimum} GiB")
    if initial:
        gpu = [v for k, v in host.memory_snapshot().items() if k != "ram"]
        if len(gpu) != 2 or max(gpu) > 3072:
            raise SystemExit(f"Expected two idle Xe GPUs, usage in MiB {gpu}")
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", PORT))
            sock.listen()


class NanoProxy(Proxy):
    def chat_events(self, body, timeout):
        # Give reasoning and the visible answer enough room, including the tool result turn.
        return super().chat_events(
            dict(body, reasoning_effort="low", max_tokens=max(body["max_tokens"], 512)), timeout
        )


def probe():
    proxy = NanoProxy(URL)
    if [m["id"] for m in proxy.list_models().json()["data"]] != [MODEL]:
        raise SystemExit("Unexpected model on trial port")
    config = dict(model=MODEL, profile="full", thinking="low", timeout=300)
    checks = {}
    report = dict(model=MODEL, full_vram=FULL, checks=checks)
    try:
        for name in ("cold", "warm"):
            row, answer, _ = bench.request(
                proxy, config, [dict(role="user", content="What is 17 + 25? Reply with digits only.")], 512
            )
            report[name] = row
            checks[name] = answer.strip().rstrip(".") == "42"
        report["decode"] = []
        for i in range(3):
            prompt = (
                f"List integers {100 + i} to {400 + i} in order, separated by commas. Output only numbers."
            )
            row, answer, _ = bench.request(proxy, config, [dict(role="user", content=prompt)], 512)
            row["answer_sha256"] = hashlib.sha256(answer.encode()).hexdigest()
            report["decode"].append(row)
            print("Decode", row["decode_tps"], flush=True)
        report["code_generation"] = []
        for name, task in (
            ("merge_intervals", "merge overlapping integer intervals from a list of start/end pairs"),
            (
                "toposort",
                "sort a dependency graph given as a dict of node to prerequisites and reject cycles",
            ),
            ("parse_csv", "parse a CSV string into dictionaries, rejecting duplicate headers and short rows"),
        ):
            prompt = (
                f"Write a complete Python function named {name} to {task}. "
                "Include a docstring and three assert examples. Return only Python without Markdown."
            )
            row, answer, _ = bench.request(proxy, config, [dict(role="user", content=prompt)], 4096)
            row["answer_sha256"] = hashlib.sha256(answer.encode()).hexdigest()
            row["name"] = name
            try:
                nodes = ast.parse(answer.strip()).body
                row["named_function"] = any(isinstance(n, ast.FunctionDef) and n.name == name for n in nodes)
            except SyntaxError:
                row["named_function"] = False
            report["code_generation"].append(row)
            print(name, row["decode_tps"], row["named_function"], flush=True)
        bench.acceptance(proxy, config, checks)
    finally:
        (OUT / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        print(report, flush=True)
    if not all(checks.values()):
        raise SystemExit("Mistral smoke test failed")


def stop(child):
    if child is not None and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def verify(ctx=32768, sessions=2, kv=1, probe_args=None):
    guard(initial=True)
    cmd = [
        SERVER,
        "--model",
        WEIGHTS,
        "--served-name",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--gpus",
        "2",
        "--sessions",
        str(sessions),
        "--ctx",
        str(ctx),
        "--no-vision",
        "--kv-gb",
        str(kv),
        "--vram-gb",
        os.environ.get("NEMO_VRAM_GB", "31"),
        "--prefix-cache-gb",
        os.environ.get("NEMO_PREFIX_GB", "0.25"),
        "--swap-gb",
        os.environ.get("NEMO_SWAP_GB", "0"),
    ]
    if os.environ.get("NEMO_NO_MTP") == "1":
        cmd.append("--no-mtp")
    if FULL:
        cmd.append("--full-vram")
    with (OUT / "server.log").open("w") as log:
        print("Starting isolated trial. Log:", log.name, flush=True)
        base = host.memory_snapshot()
        peak = dict(base)
        child = subprocess.Popen(cmd, stdout=log, stderr=log)
        test = None
        ready = None
        try:
            start = time.monotonic()
            deadline = start + 900
            while child.poll() is None:
                usage = host.memory_snapshot()
                for key, value in usage.items():
                    peak[key] = max(value, peak.get(key, 0))
                guard()
                if time.monotonic() >= deadline:
                    raise SystemExit("Mistral trial timed out")
                if test is None and Proxy(URL).healthy(timeout=1):
                    ready = time.monotonic() - start
                    print(f"Server ready in {time.monotonic() - start:.1f}s", flush=True)
                    test = subprocess.Popen([sys.executable, __file__, "_probe", *(probe_args or [])])
                    deadline = time.monotonic() + 1200
                if test and test.poll() is not None:
                    raise SystemExit(test.returncode)
                time.sleep(1)
            raise SystemExit(f"Server exited. See {log.name}")
        finally:
            stop(test)
            stop(child)
            stats = dict(
                ready_s=ready,
                before_mib=base,
                peak_mib=peak,
                elapsed_s=time.monotonic() - start,
                command=[str(part) for part in cmd],
            )
            (OUT / "memory.json").write_text(json.dumps(stats, indent=2) + "\n")
            print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "verify", "bench", "_probe"])
    parser.add_argument("--case", choices=["context", "parallel", "compare", "agents"])
    parser.add_argument("--sessions", type=int, choices=[2, 4, 8, 12, 16], default=2)
    parser.add_argument("--kv", type=float, choices=[1, 2, 3, 4, 6], default=1)
    parser.add_argument("--agent-ctx", type=int, choices=[8192, 16384, 32768], default=16384)
    args = parser.parse_args()
    if args.action == "bench" and (not FULL or not args.case):
        parser.error("Use bench-full --case context|parallel|compare|agents")
    if args.action == "bench" and args.case != "parallel" and not (BUILD / "nemo_tokenize").is_file():
        parser.error("Missing nemo_tokenize. Run host-setup/17-mistral-nano.sh build-full first.")
    if args.case and args.action == "bench":
        agent_ctx = f"-{args.agent_ctx // 1024}k" if args.case == "agents" else ""
        os.environ["NEMO_REPORT"] = str(
            TRIAL / f"{args.case}-{args.sessions}s-{args.kv:g}gb{agent_ctx}-{time.time_ns()}"
        )
    if args.action == "_probe":
        if args.case:
            import nano_bench

            nano_bench.run(NanoProxy(URL), MODEL, BUILD, WEIGHTS, Path(os.environ["NEMO_REPORT"]), args)
        else:
            probe()
    elif args.action == "bench":
        OUT = Path(os.environ["NEMO_REPORT"])
        check(131072)
        OUT.mkdir(parents=True)
        with (TRIAL / "trial.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            verify(131072, args.sessions, args.kv, sys.argv[2:])
    else:
        check()
        if args.action == "verify":
            OUT.mkdir(parents=True, exist_ok=True)
            with (TRIAL / "trial.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                verify()
