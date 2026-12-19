#!/usr/bin/env bash
# Recreate the shared trial bundle without installing system packages or downloading weights.
set -euo pipefail
cd "$(dirname "$0")/.."
out="$PWD/.lai-local/ds1214"
work="$HOME/.local/share/lai/ds1214"
src="$HOME/.local/share/lai/xe-serve"
rev=af54ae12c44184c882c3675c7eaee80c9848268b
mkdir -p "$out/kernels" "$work/level_zero"
fetch() {
    if ! echo "$1  $2" | sha256sum --check --status 2>/dev/null; then
        curl -fsSL --retry 3 "$3" -o "$2.part"
        echo "$1  $2.part" | sha256sum --check
        mv "$2.part" "$2"
    fi
}
if [[ ! -d "$src" ]]; then
    git init "$src"
    git -C "$src" fetch --depth=1 https://github.com/SergiioB/xe-serve.git "$rev"
    git -C "$src" checkout --detach FETCH_HEAD
fi
[[ $(git -C "$src" rev-parse HEAD) == "$rev" ]] && git -C "$src" diff --quiet HEAD || {
    echo "Expected clean xe-serve $rev at $src" >&2
    exit 1
}
fetch cef108e4bf5817c5190887aa3f343c3495530d12e717ef321b6f1962b114a01f "$work/level_zero/ze_api.h" \
    https://raw.githubusercontent.com/oneapi-src/level-zero/v1.24.2/include/ze_api.h
ln -sfn /usr/lib/x86_64-linux-gnu/libze_loader.so.1 "$work/libze_loader.so"
export CPATH="$work${CPATH:+:$CPATH}" LIBRARY_PATH="$work${LIBRARY_PATH:+:$LIBRARY_PATH}"
cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$src/build" --target xe-serve -j8
fetch 426ad7a28fdb664b4c0fe4d127547a80afb25260ee2089e45d018fa33d60a899 "$work/kernels.tgz" \
    https://github.com/SergiioB/xe-serve/releases/download/v0.16.0/xe-serve-kernels-v0.16.0.tar.gz
tar xzf "$work/kernels.tgz" -C "$out/kernels"
install -m755 "$src/build/xe-serve" "$out/xe-serve"
"$out/xe-serve" --version
"$out/xe-serve" --list-devices
fetch 11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897 "$work/engram.py" \
    https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/engram.py
model="$HOME/models/DeepSeek-V4.1-Flash-1214/exl3-2.5"
HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/.venv-ldr/lib/python3.14/site-packages" \
    python3 "$src/tools/dsv41_engram_meta.py" --inference-dir "$work" --config "$model/config.json" \
    --tokenizer "$model" --out "$out/engram_meta.safetensors"
python3 host-setup/15-download-deepseek.py --sizes "$out/sizes.json"
