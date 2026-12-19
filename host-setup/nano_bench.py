"""Deterministic Mistral Nano workloads for 17-mistral-nano.sh bench-full."""

import json
import random
import re
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from lai import bench, host


def context_prompt(size, build, weights, out):
    rng = random.Random(size)
    codes = rng.sample(range(100000, 999999), 3)
    parts = [f"Audit {size}. Find the three marked release codes in this inventory.\n"]
    for i in range(size // 12):
        item = rng.choice(["lamp", "chair", "desk", "shelf"])
        parts.append(f"Item {i}: {item}, aisle {rng.randrange(100)}, stock {rng.randrange(1000)}.\n")
    source = out / "tokenizer-input.json"
    source.write_text(json.dumps(parts))
    try:
        ids = json.loads(
            subprocess.check_output(
                [build / "nemo_tokenize", "--tekken", weights / "tekken.json", "--json-in", source]
            )
        )
    finally:
        source.unlink(missing_ok=True)
    budget = size - 720
    lines = []
    for part, tokens in zip(parts, ids, strict=True):
        if budget < len(tokens):
            break
        lines.append(part)
        budget -= len(tokens)
    for i in (2, 1, 0):
        lines.insert(int(len(lines) * (0.1 + 0.4 * i)), f"RELEASE CODE {i + 1} = {codes[i]}\n")
    lines.append("Return release codes 1, 2 and 3 in order as three comma-separated numbers, no other text.")
    return "".join(lines), codes


def fit(parts, size, build, weights, out):
    """The leading parts that fit in size tokens, by the model's own tokenizer."""
    source = out / "tokenizer-input.json"
    source.write_text(json.dumps(parts))
    try:
        ids = json.loads(
            subprocess.check_output(
                [build / "nemo_tokenize", "--tekken", weights / "tekken.json", "--json-in", source]
            )
        )
    finally:
        source.unlink(missing_ok=True)
    kept = []
    for part, tokens in zip(parts, ids, strict=True):
        if size < len(tokens):
            break
        kept.append(part)
        size -= len(tokens)
    return kept


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the repository.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Repository path"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run pytest on a path and return the summary.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]


def agent_system():
    """One system prompt shared by every agent, like a coding client's, about 2.5K tokens."""
    rng = random.Random(7)
    verbs = ["prefer", "avoid", "check", "document", "test", "name", "split", "log"]
    nouns = ["functions", "imports", "errors", "fixtures", "modules", "paths", "constants", "types"]
    rules = [
        f"Rule {i}: {rng.choice(verbs)} {rng.choice(nouns)} as the style guide says." for i in range(220)
    ]
    return "You are a coding agent working in a Python repository. Use the tools.\n" + "\n".join(rules)


def agent_task(key, size, build, weights, out):
    """A repository listing of about size tokens, the task, and the file the tool returns."""
    rng = random.Random(key)
    target = f"src/pkg_{key}/target.py"
    value = rng.randrange(100000, 999999)
    parts = [f"Repository index for ticket {key}:\n"]
    for k in range(size // 18):
        parts.append(
            f"src/pkg_{rng.randrange(400)}/mod_{k}.py: "
            f"def f_{k}(x): return x * {rng.randrange(97)} + {rng.randrange(997)}\n"
        )
    lines = fit(parts, size - 300, build, weights, out)
    lines.insert(len(lines) // 2, f"{target}: defines CONSTANT used by the billing check\n")
    task = (
        "".join(lines)
        + f"Task {key}: call read_file on {target}, then reply with the value of CONSTANT, digits only."
    )
    body = "\n".join(f"# helper {i}: returns {rng.randrange(10**6)}" for i in range(120))
    file = f'"""Billing constants."""\n{body}\nCONSTANT = {value}\n'
    return task, target, file, value


def agents(proxy, config, args, build, weights, out, save):
    """Coding agents started together: a tool call, its result, then a follow-up turn each."""
    system = agent_system()
    size = args.agent_ctx

    def agent(prepared, barrier):
        task, target, file, value = prepared
        messages = [dict(role="system", content=system), dict(role="user", content=task)]
        barrier.wait()
        start = time.monotonic()
        turns = []
        row, answer, calls = bench.request(proxy, config, messages, 512, tools=TOOLS)
        call = next((c for c in calls if c["function"]["name"] == "read_file"), None)
        try:
            path = json.loads(call["function"]["arguments"]).get("path") if call else None
        except ValueError:
            path = None
        turns.append(dict(row, turn="tool_call", tool_call=path == target))
        correct = False
        if call:
            messages += [
                dict(role="assistant", content=answer, tool_calls=[call]),
                dict(role="tool", tool_call_id=call["id"], content=file),
            ]
            row, answer, _ = bench.request(proxy, config, messages, 512, tools=TOOLS)
            correct = str(value) in answer
            turns.append(dict(row, turn="tool_result", correct=correct))
        messages += [
            dict(role="assistant", content=answer),
            dict(role="user", content="Now write a pytest module for this constant with two edge cases."),
        ]
        # Clients send their tools every turn; the template renders them into the
        # first user message, so leaving them out would miss the cached prefix.
        row, _, _ = bench.request(proxy, config, messages, 512, tools=TOOLS)
        turns.append(dict(row, turn="followup"))
        return start, time.monotonic(), turns, correct

    for width in (4, 8, 16):
        if width > args.sessions:
            continue
        # Prompts are built (and tokenized) first, so the barrier only times the start.
        prepared = [agent_task(200000 + 1000 * width + i, size, build, weights, out) for i in range(width)]
        barrier = threading.Barrier(width, timeout=60)
        with ThreadPoolExecutor(max_workers=width) as pool:
            results = list(pool.map(agent, prepared, [barrier] * width))
        start = min(r[0] for r in results)
        wall = max(r[1] for r in results) - start
        turns = [t for r in results for t in r[2]]

        def per(name, key, fn, turns=turns):
            values = [t[key] for t in turns if t["turn"] == name and t.get(key) is not None]
            return fn(values) if values else None

        save(
            dict(
                case="agents",
                width=width,
                agent_ctx=size,
                elapsed_s=wall,
                total_tps=sum(t["output"] or 0 for t in turns) / wall,
                tool_calls=sum(t.get("tool_call", False) for t in turns),
                correct=sum(r[3] for r in results),
                first_ttft_max=per("tool_call", "ttft_s", max),
                first_ttft_median=per("tool_call", "ttft_s", statistics.median),
                first_cached_median=per("tool_call", "cached", statistics.median),
                result_ttft_max=per("tool_result", "ttft_s", max),
                followup_ttft_max=per("followup", "ttft_s", max),
                followup_cached_median=per("followup", "cached", statistics.median),
                followup_decode_median=per("followup", "decode_tps", statistics.median),
                clients=turns,
            )
        )


def run(proxy, model, build, weights, out, args):
    config = dict(model=model, thinking="low", timeout=600)
    (info,) = proxy.list_models().json()["data"]
    if info["id"] != model or info["max_model_len"] < 131072:
        raise RuntimeError("Unexpected trial server or context")
    initial = proxy.request("/stats").json()
    if initial["expert_cache_coverage"] != 1:
        raise RuntimeError("Incomplete GPU placement")
    report = dict(settings=vars(args), model=info, initial_stats=initial, rows=[], complete=False)

    def checkpoint():
        temp = out / "result.json.tmp"
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(out / "result.json")

    def save(row):
        row["stats"] = proxy.request("/stats").json()
        row["memory_mib"] = host.memory_snapshot()
        report["rows"].append(row)
        checkpoint()
        print(
            json.dumps({k: v for k, v in row.items() if k not in ("clients", "stats", "memory_mib")}),
            flush=True,
        )

    bench.request(proxy, config, [dict(role="user", content="Reply OK.")], 512)
    if args.case in ("compare", "context"):
        for size in [8192, 16384, 32768, 65536, 131072] if args.case == "context" else [32768, 131072]:
            text, codes = context_prompt(size, build, weights, out)
            messages = [dict(role="user", content=text)]
            row, answer, _ = bench.request(proxy, config, messages, 512)
            found = [int(x) for x in re.findall(r"\b[0-9]{6}\b", answer)]
            save(dict(row, case="retrieval", target=size, correct=found == codes))
            messages.extend(
                [
                    dict(role="assistant", content=answer),
                    dict(
                        role="user",
                        content="Write a Python CSV inventory validator with detailed tests and docstrings.",
                    ),
                ]
            )
            row, _, _ = bench.request(proxy, config, messages, 512)
            save(dict(row, case="followup", target=size))
    if args.case == "compare":
        # The last turn above used 128K. Process a distinct 64K request, then
        # revisit the original history. These prefixes together need >1 GB.
        original, expected = messages[0], codes
        text, codes = context_prompt(65536, build, weights, out)
        for label, message, values in (
            ("interleave", {"role": "user", "content": text}, codes),
            ("revisit", original, expected),
        ):
            row, answer, _ = bench.request(proxy, config, [message], 512)
            found = [int(x) for x in re.findall(r"\b[0-9]{6}\b", answer)]
            save(dict(row, case=label, correct=found == values))
    if args.case == "parallel":
        parallel(proxy, config, args, save)
    if args.case == "agents":
        agents(proxy, config, args, build, weights, out, save)
    report["complete"] = True
    checkpoint()


def parallel(proxy, config, args, save):

    def wave(width, repeat):
        barrier = threading.Barrier(width, timeout=15)

        def client(i):
            key = 100000 + 1000 * width + 100 * repeat + i
            text = (
                f"Ticket {key}. Write a Python CSV validator for inventory rows, "
                "with detailed docstrings, error handling and a full pytest suite. "
                "Give the module and then the tests."
            )
            if repeat == 2:
                rng = random.Random(key)
                code = rng.randrange(100000, 999999)
                words = rng.choices(
                    ["red", "green", "blue", "brown", "gray", "pink", "black", "white"], k=4000
                )
                words.insert(1750, f"\nThe release code is {code}.\n")
                text = f"Ticket {key}. Inventory: " + " ".join(words) + "\nReply only with the release code."
            barrier.wait()
            start = time.monotonic()
            row, answer, _ = bench.request(proxy, config, [dict(role="user", content=text)], 512)
            if repeat == 2:
                row["correct"] = answer.strip().rstrip(".") == str(code)
            return start, row

        with ThreadPoolExecutor(max_workers=width) as pool:
            results = list(pool.map(client, range(width)))
        start = min(s for s, _ in results)
        wall = max(s + r["elapsed_s"] for s, r in results) - start
        rows = [r for _, r in results]
        save(
            dict(
                case="parallel" if repeat < 2 else "recall",
                width=width,
                repeat=repeat,
                elapsed_s=wall,
                total_tps=sum(r["output"] for r in rows) / wall,
                median_decode=statistics.median(r["decode_tps"] for r in rows)
                if all(r["decode_tps"] is not None for r in rows)
                else None,
                max_ttft=max(r["ttft_s"] for r in rows),
                correct=sum(r.get("correct", False) for r in rows) if repeat == 2 else None,
                clients=rows,
            )
        )

    for width in (1, 2, 4, 8, 12, 16):
        if width <= args.sessions:
            for repeat in range(3):
                wave(width, repeat)
