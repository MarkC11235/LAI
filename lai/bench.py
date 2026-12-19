"""Reproducible, single-client chat benchmarks. Never persist prompts or completions."""

from __future__ import annotations

import json
import random
import statistics
import threading
import time
import uuid
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path

from lai import LaiError
from lai.host import benchmark_history, memory_snapshot, save_benchmark
from lai.proxy import Proxy

DIRECTORY = Path.home() / ".local/share/lai/bench"
METRICS = ("ttft_s", "prefill_tps", "decode_tps", "elapsed_s", "prompt", "cached", "output")


@contextmanager
def monitor(peaks):
    stop = threading.Event()

    def sample():
        while True:
            for key, used in memory_snapshot().items():
                peaks[key] = max(peaks.get(key, 0), used)
            if stop.wait(0.5):
                break

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join()


def workload(size, repeat, tag):
    """Change the first user tokens to avoid reusing a prior run's prefill."""
    rng = random.Random(str((size, repeat)))
    words = ["red", "blue", "green", "black", "white", "gold", "pink", "brown", "gray", "orange"]
    text = " ".join(rng.choices(words, k=size - 80))
    return [
        {
            "role": "user",
            "content": f"{tag} Data: {text}\n"
            "Write an extended numbered list of 500 different color combinations with a sentence "
            "describing each. Start at 1 and keep going until the list is complete.",
        }
    ]


def request(proxy, config, messages, limit, *, tools=None, cancel=False):
    body = dict(
        model=config["model"],
        messages=messages,
        max_tokens=limit,
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
    )
    if config["thinking"] == "off":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    if tools:
        body.update(tools=tools, tool_choice="auto")
    usage, timing, calls = {}, {}, {}
    first = last = finish = None
    content = ""
    start = time.monotonic()
    with closing(proxy.chat_events(body, config["timeout"])) as events:
        for event in events:
            now = time.monotonic()
            if "error" in event:
                raise LaiError("server returned a streaming error")
            if event.get("model") and event["model"] != config["model"]:
                raise LaiError("unexpected response model")
            usage.update(event.get("usage") or {})
            timing.update(event.get("timings") or {})
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta", {})
                content += delta.get("content") or ""
                for part in delta.get("tool_calls") or []:
                    call = calls.setdefault(
                        part["index"], dict(id="", type="function", function=dict(name="", arguments=""))
                    )
                    call["id"] = part.get("id") or call["id"]
                    for key in ("name", "arguments"):
                        call["function"][key] += part.get("function", {}).get(key) or ""
                if any(delta.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls")):
                    first = first or now
                    last = now
            if cancel and first:
                break
    if not cancel and finish in ("error", "content_filter"):
        raise LaiError("server did not complete generation")
    if first is None:
        raise LaiError("no generated tokens")
    elapsed = time.monotonic() - start
    prompt = usage.get("prompt_tokens")
    output = usage.get("completion_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", timing.get("cache_n"))
    fresh = timing.get("prompt_n")
    if fresh is None and prompt is not None and cached is not None:
        fresh = prompt - cached
    prefill = timing.get("prompt_per_second") if timing.get("prompt_n") else None
    decode = timing.get("predicted_per_second")
    source = "server" if decode is not None else None
    if decode is None and output and output > 1 and last > first:
        decode = (output - 1) / (last - first)
        source = "stream estimate"
    row = dict(
        prompt=prompt,
        output=output,
        cached=cached,
        fresh=fresh,
        finish=finish,
        ttft_s=first - start,
        elapsed_s=elapsed,
        prefill_tps=prefill,
        decode_tps=decode,
        decode_source=source,
    )
    return row, content, list(calls.values())


def summary(report):
    groups = {}
    for row in report["samples"]:
        groups.setdefault(row["case"], []).append(row)
    for case, rows in groups.items():
        values = []
        for key in METRICS:
            nums = [r[key] for r in rows if r.get(key) is not None]
            values.append(f"{statistics.median(nums):.2f}" if nums else "-")
        yield f"{case:<14} {len(rows):>2} " + " ".join(f"{v:>9}" for v in values)


def show(report):
    print(report["id"], report["model"], report["profile"], report["status"])
    print(
        report["engine"],
        report.get("build") or "-",
        "thinking",
        report["thinking"],
        "load seconds",
        round(report["load_s"], 2) if "load_s" in report else "-",
    )
    if any(row.get("decode_source") == "stream estimate" for row in report["samples"]):
        print("Includes decode estimates from streamed chunks.")
    print("case            n      TTFT   prefill    decode   seconds    prompt    cached    output")
    print(*summary(report), sep="\n")
    if report.get("switch_s"):
        print("Load and reply seconds", report["switch_s"])
    print("Peak MiB", report["peak_mib"], "Checks", report["checks"])
    if report.get("error"):
        print(report.get("phase", ""), report["error"])


def history(ids):
    reports = list(benchmark_history(DIRECTORY, ids))
    for report in reports:
        if ids:
            show(report)
        else:
            print(report["id"], report["model"], report["profile"], report["status"])
    if len(reports) == 2:
        a, b = reports
        for key in ("profile", "thinking", "model", "weights", "context", "device", "build", "runs"):
            if a.get(key) != b.get(key):
                print(f"Different {key}: {a.get(key)} -> {b.get(key)}")
        if a["status"] == b["status"] == "ok":
            for case in dict.fromkeys(r["case"] for r in a["samples"]):
                medians = []
                for report in reports:
                    times = [r["elapsed_s"] for r in report["samples"] if r["case"] == case]
                    if times:
                        medians.append(statistics.median(times))
                if len(medians) == 2 and medians[0]:
                    print(f"{case} elapsed change {medians[1] / medians[0] - 1:+.1%}")
    if not reports:
        print("No saved runs.")


def check_idle(proxy, model):
    state = proxy.running()
    if not state.ok:
        raise LaiError("cannot check llama-swap state")
    items = state.json()
    if isinstance(items, dict):
        items = items.get("running")
    if not isinstance(items, list):
        raise LaiError("unrecognized llama-swap state")
    if not items:
        return False
    if len(items) != 1 or not isinstance(items[0], dict) or items[0].get("model") != model:
        raise LaiError("other models resident; unload them before benchmarking")
    reply = proxy.upstream(model, "/slots", timeout=5)
    slots = reply.json() if reply.ok else None
    if (
        not isinstance(slots, list)
        or not slots
        or any(not isinstance(s, dict) or s.get("is_processing") is not False for s in slots)
    ):
        raise LaiError("model busy or cannot verify idle slots")
    return True


def switch_test(proxy, config, report):
    """Explicitly opt in to unloading the two models and replaying synthetic history."""
    primary, other = config["model"], config["switch_to"]
    history = [dict(role="user", content="Remember the color teal. Say OK.")]
    _, reply, _ = request(proxy, config, history, 32)
    history.extend(
        [
            dict(role="assistant", content=reply),
            dict(role="user", content="What color? Reply with just the color."),
        ]
    )
    for old, new in ((primary, other), (other, primary)):
        if not check_idle(proxy, old) or not proxy.unload(old).ok or check_idle(proxy, old):
            raise LaiError("could not confirm model unload")
        messages = history if new == primary else [dict(role="user", content="Say OK.")]
        begin = time.monotonic()
        _, answer, _ = request(proxy, dict(config, model=new), messages, 32)
        report.setdefault("switch_s", {})[new] = time.monotonic() - begin
    report["checks"]["history_after_swap"] = answer.strip().lower().rstrip(".") == "teal"


def run(proxy: Proxy, config: dict):
    tag = uuid.uuid4().hex[:8]
    report = dict(
        config,
        schema=1,
        id=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-") + tag,
        samples=[],
        checks={},
        peak_mib={},
        status="running",
    )
    save_benchmark(DIRECTORY, report)
    print("Run", report["id"], flush=True)
    try:
        with monitor(report["peak_mib"]):
            report["phase"] = "load"
            if not config["direct"] and not config["resident"] and config["engine"] == "llama.cpp":
                start = time.monotonic()
                ready = proxy.upstream(config["model"], "/health", timeout=config["timeout"])
                if not ready.ok:
                    raise LaiError(f"load failed (HTTP {ready.status})")
                report["load_s"] = time.monotonic() - start
            report["phase"] = "warmup"
            warm, _, _ = request(proxy, config, [{"role": "user", "content": "Say hello."}], 8)
            report["warmup"] = warm
            save_benchmark(DIRECTORY, report)
            sizes = [4096]
            if config["profile"] != "quick":
                sizes.append(32768)
            if config["profile"] == "full":
                sizes.append(131072)
            for size in sizes:
                if size > config["context"]:
                    report["checks"][f"{size // 1024}K"] = "skipped (context)"
                    continue
                for i in range(config["runs"]):
                    messages = workload(min(size, config["context"] - 640), i, f"{tag}-{i}-{size}")
                    for case in [f"{size // 1024}K", "follow-up"] if size == 32768 else [f"{size // 1024}K"]:
                        report["phase"] = f"{case} {i + 1}"
                        print(case, i + 1, flush=True)
                        row, _, _ = request(proxy, config, messages, 512)
                        report["samples"].append(dict(row, case=case))
                        save_benchmark(DIRECTORY, report)
                        messages[-1]["content"] += " Begin at number 100 instead."
            if config["profile"] != "quick":
                report["phase"] = "acceptance"
                acceptance(proxy, config, report["checks"])
            if config.get("switch_to"):
                report["phase"] = "switch"
                switch_test(proxy, config, report)
            report["phase"] = "complete"
            report["status"] = "failed" if False in report["checks"].values() else "ok"
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        raise
    except (LaiError, OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError) as exc:
        detail = str(exc) if isinstance(exc, LaiError) else type(exc).__name__
        if hasattr(exc, "code"):
            detail += f" HTTP {exc.code}"
        report.update(status="failed", error=detail)
    finally:
        save_benchmark(DIRECTORY, report)
        show(report)
    return int(report["status"] != "ok")


def coding_passed(answer: str) -> bool:
    """Test a small expression against unseen examples without executing generated code."""
    import ast
    import operator

    operations = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv,
        ast.Mult: operator.mul,
    }

    def evaluate(node, n):
        if isinstance(node, ast.Name) and node.id == "n":
            return n
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 1000:
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](evaluate(node.left, n), evaluate(node.right, n))
        raise ValueError

    if len(answer) > 128:
        return False
    try:
        expr = ast.parse(answer.strip().strip("`"), mode="eval").body
        return all(evaluate(expr, n) == (n + 6) // 7 for n in (0, 1, 6, 7, 8, 14, 20, 71, 999))
    except (SyntaxError, ValueError, ArithmeticError):
        return False


def acceptance(proxy, config, checks):
    tool = dict(
        type="function",
        function=dict(
            name="lookup_color",
            description="Look up a color",
            parameters=dict(type="object", properties={"item": {"type": "string"}}, required=["item"]),
        ),
    )
    messages = [
        dict(role="user", content="Call lookup_color for item prism. Reply with only the returned color.")
    ]
    _, _, calls = request(proxy, config, messages, 128, tools=[tool])
    checks["tool"] = False
    if len(calls) == 1 and calls[0]["id"]:
        fn = calls[0]["function"]
        try:
            valid = fn["name"] == "lookup_color" and json.loads(fn["arguments"]) == {"item": "prism"}
        except ValueError:
            valid = False
        if valid:
            messages.extend(
                [
                    dict(role="assistant", content="", tool_calls=calls),
                    dict(role="tool", tool_call_id=calls[0]["id"], content="turquoise"),
                ]
            )
            _, answer, _ = request(proxy, config, messages, 64, tools=[tool])
            checks["tool"] = answer.strip().lower().rstrip(".") == "turquoise"
    problem = (
        "Write a single Python expression for the minimum number of boxes of capacity 7 needed "
        "for n items (n >= 0). Use only n, integers, parentheses and + - * // %. Output only the expression."
    )
    _, code, _ = request(proxy, config, [dict(role="user", content=problem)], 128)
    checks["coding"] = coding_passed(code)
    if config["profile"] == "full":
        request(proxy, config, workload(256, 0, "cancel"), 512, cancel=True)
        _, answer, _ = request(
            proxy, config, [dict(role="user", content="Reply with only the word blue.")], 32
        )
        checks["recovery_after_disconnect"] = answer.strip().lower().rstrip(".") == "blue"
