#!/usr/bin/env bash
# One-off: put the patched llama.cpp for Qwen4 at ~/llama.cpp-qwen4 and build it,
# where models.py expects it (build-host/bin/llama-server). A clone, not a move:
# the binaries record absolute library paths, so a moved build cannot find them.
# Source: the committed PLE-conv fix (70b9b7359) on top of b12973. Delete this file afterwards.
set -euo pipefail

WORK="$HOME/.local/share/ai-box/home/llama.cpp-qwen4"
DEST="$HOME/llama.cpp-qwen4"

if [[ -e "$DEST" ]]; then
  echo "FATAL: $DEST already exists; not touching it" >&2
  exit 1
fi

git clone --branch qwen4-ple-conv-elementwise "$WORK" "$DEST"
cd "$DEST"
git log --oneline -2

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh --force >/dev/null
set -u

cmake -B build-host -DGGML_SYCL=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DGGML_SYCL_F16=ON -DGGML_SYCL_DEVICE_ARCH=bmg \
  -DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON -DGGML_SYCL_DNN=OFF -DGGML_NATIVE=ON \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build-host --target llama-server -j 20 2>&1 | grep -E "error|Linking|Built target" || true

ls -la build-host/bin/llama-server
build-host/bin/llama-server --version 2>&1 | tail -2
