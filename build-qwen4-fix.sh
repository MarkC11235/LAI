#!/usr/bin/env bash
# One-off: build the patched llama.cpp (Qwen4 fixes, current branch) on the host, where
# ocloc exists for the Battlemage AOT step. Same flags as build-inkling.
# Delete this file afterwards.
set -euo pipefail

SRC="$HOME/.local/share/ai-box/home/llama.cpp-qwen4"
cd "$SRC"
git branch --show-current
git log --oneline -3
git diff --stat

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh --force >/dev/null
set -u

cmake -B build-host -DGGML_SYCL=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DGGML_SYCL_F16=ON -DGGML_SYCL_DEVICE_ARCH=bmg \
  -DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON -DGGML_SYCL_DNN=OFF -DGGML_NATIVE=ON \
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build build-host --target llama-server test-backend-ops -j 20 2>&1 | grep -E "error|Linking|Built target" || true

ls -la build-host/bin/llama-server build-host/bin/test-backend-ops
