#!/usr/bin/env bash
# 01-build-llama-inkling.sh: build llama.cpp (SYCL, Battlemage) into
# ~/llama.cpp-master/build-inkling, for Inkling 2 Mini (arch inkling2_loop).
#
# Changes:  deletes and rebuilds ~/llama.cpp-master/build-inkling only. The source
#           checkout is left at whatever commit it is on (check out first), and
#           build/ (what ~/llama.cpp-bin points at) is not touched, so the
#           existing models keep the binary they were measured with.
# Why:      the current build (b11783, 339f3242c) predates inkling2_loop
#           support (llama.cpp PR #32694, 2026-11-20).
# Undo:     rm -rf ~/llama.cpp-master/build-inkling
#
# Run from a plain shell:  conda deactivate; bash ~/projects/LAI/host-setup/01-build-llama-inkling.sh

set -eo pipefail   # no -u yet: oneAPI's setvars.sh reads unset variables

SRC="$HOME/llama.cpp-master"
BUILD="$SRC/build-inkling"

if [[ -n "${CONDA_PREFIX:-}" ]]; then
  echo "conda is active ($CONDA_PREFIX); it has broken SYCL builds here. Run 'conda deactivate' first." >&2
  exit 1
fi

if ! grep -q inkling2_loop "$SRC/src/llama-arch.cpp"; then
  echo "$SRC has no inkling2_loop support. Update it first:" >&2
  echo "  cd $SRC && git fetch origin && git checkout --detach origin/master" >&2
  exit 1
fi

# setvars.sh exits non-zero when it has already run in this environment.
if [[ -z "${SETVARS_COMPLETED:-}" ]]; then
  # shellcheck disable=SC1091
  source /opt/intel/oneapi/setvars.sh >/dev/null || true
fi
set -u

if ! command -v icpx >/dev/null; then
  echo "icpx not found after sourcing oneAPI; check /opt/intel/oneapi/setvars.sh" >&2
  exit 1
fi

cd "$SRC"
echo "== source: $(git log -1 --format='%h %cd')"

# Always configure from scratch: a reused cache keeps whatever an earlier,
# broken configure left behind (a first attempt here ended up CPU-only).
rm -rf "$BUILD"

# GGML_SYCL_DNN=OFF: oneDNN isn't installed, and every measured build ran without it.
# LLAMA_USE_PREBUILT_UI=OFF: clients use llama-swap, and the prebuilt UI fails validation.
cmake -B "$BUILD" -DGGML_SYCL=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DGGML_SYCL_F16=ON -DGGML_SYCL_DEVICE_ARCH=bmg \
  -DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON -DGGML_SYCL_DNN=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF

if ! grep -q '^GGML_SYCL:BOOL=ON$' "$BUILD/CMakeCache.txt"; then
  echo "configure finished with SYCL disabled; see the cmake output above" >&2
  exit 1
fi

cmake --build "$BUILD" --config Release -j "$(nproc)" \
  --target llama-server llama-bench llama-cli llama-completion llama-mtmd-cli

echo "== built:"
"$BUILD/bin/llama-server" --version

# A CPU-only build also prints a version; only the device list proves SYCL.
echo "== devices:"
devices="$(ZES_ENABLE_SYSMAN=1 "$BUILD/bin/llama-server" --list-devices 2>&1)"
grep -E '^\s+SYCL[0-9]' <<<"$devices" || true
if [[ "$(grep -cE '^\s+SYCL[0-9]' <<<"$devices")" -lt 2 ]]; then
  echo "FAIL: expected SYCL0 and SYCL1, got:" >&2
  echo "$devices" | tail -5 >&2
  exit 1
fi
echo "== OK: SYCL build with both cards"
