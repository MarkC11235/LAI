#!/usr/bin/env python3
"""Stage DeepSeek 1214 for xe-serve. Run on the host. Undo by retiring the new model folder."""

import argparse
import fcntl
import hashlib
import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path.home() / "models/DeepSeek-V4.1-Flash-1214"
PACK = "Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-2xRTX-PRO-6000"
BASE = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
GIB = 2**30


def manifest(repo, rev, directory, names):
    url = f"https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as reply:
        data = json.load(reply)
    if data["sha"] != rev:
        raise SystemExit("Unexpected revision")
    files = {x["rfilename"]: x for x in data["siblings"]}
    for name in names:
        info = files[name]
        yield ROOT / directory / name, f"https://huggingface.co/{repo}/resolve/{rev}/{name}", info


def valid(path, info):
    if not path.exists() or path.stat().st_size != info["size"]:
        return False
    if "lfs" in info:
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest() == info["lfs"]["sha256"]
    blob = f"blob {info['size']}\0".encode() + path.read_bytes()
    return hashlib.sha1(blob, usedforsecurity=False).hexdigest() == info["blobId"]


def download(path, url, info):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if valid(path, info):
            return
        raise SystemExit(f"Existing file failed verification: {path}")
    part = path.with_suffix(path.suffix + ".part")
    for attempt in range(10):
        if not part.exists() or part.stat().st_size < info["size"]:
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--connect-timeout",
                    "30",
                    "--speed-limit",
                    "1024",
                    "--speed-time",
                    "120",
                    "-C",
                    "-",
                    "-o",
                    str(part),
                    url,
                ],
                check=False,
            )
        if valid(part, info):
            part.rename(path)
            return
        if part.exists() and part.stat().st_size >= info["size"]:
            raise SystemExit(f"Checksum mismatch: {part}")
        time.sleep(min(60, 5 * (attempt + 1)))
    raise SystemExit(f"Transfer interrupted. Rerun to resume {part}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--sizes", type=Path, help="Save pinned file sizes for offline preflight")
    args = parser.parse_args()
    names = [
        "LICENSE",
        "config.json",
        "chat_template.jinja",
        "tokenizer.json",
        "tokenizer_config.json",
        "quantization_config.json",
        "model.safetensors.index.json",
    ]
    names += [f"model-{i:05}-of-00041.safetensors" for i in range(1, 42)]
    files = list(manifest(PACK, "49a6c3634382ef9d707419d9491aefce83f7256e", "exl3-2.5", names))
    files.extend(
        manifest(
            BASE,
            "1589ebaad349c28fa53ee02584ff0b48c1728522",
            "engram",
            [f"model-000{i}-of-00048.safetensors" for i in (47, 48)],
        )
    )
    size = sum(info["size"] for _, _, info in files)
    print(f"{len(files)} files, {size / GIB:.2f} GiB total in {ROOT}", flush=True)
    if args.sizes:
        sizes = {str(path.relative_to(ROOT)): info["size"] for path, _, info in files}
        args.sizes.write_text(json.dumps(sizes, indent=2) + "\n")
    if not args.download:
        return
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for path, _, info in files:
            for candidate in (path, path.with_suffix(path.suffix + ".part")):
                if candidate.exists():
                    size -= min(candidate.stat().st_size, info["size"])
                    break
        if shutil.disk_usage(ROOT).free < size + 5 * GIB:
            raise SystemExit("Insufficient free space. Check the model SSD mount.")
        for i, (path, url, info) in enumerate(files, 1):
            print(f"{i}/{len(files)} {path.name}", flush=True)
            download(path, url, info)
        print("All files verified.")


if __name__ == "__main__":
    main()
