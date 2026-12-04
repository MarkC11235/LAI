#!/usr/bin/env bash
# One-off: bring the live Qwen4 build (~/llama.cpp-qwen4) up to the sycl-top-k-mask
# branch (PLE-conv fix + SYCL TOP_K_MASK kernel) and rebuild it in place.
# The running server keeps its loaded copy until `lai restart`.
set -euo pipefail

WORK="$HOME/.local/share/ai-box/home/llama.cpp-qwen4"
DEST="$HOME/llama.cpp-qwen4"
cd "$DEST"

if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "FATAL: $DEST has local changes; not touching it" >&2
  exit 1
fi

git fetch "$WORK" sycl-top-k-mask
git checkout -B sycl-top-k-mask FETCH_HEAD
git log --oneline -3

set +u
# shellcheck disable=SC1091
source /opt/intel/oneapi/setvars.sh --force >/dev/null
set -u

cmake --build build-host --target llama-server -j 20 2>&1 | grep -E "error|Linking|Built target" || true

ls -la build-host/bin/llama-server
