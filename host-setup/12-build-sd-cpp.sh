#!/usr/bin/env bash
# 12-build-sd-cpp.sh: clone and build leejet/stable-diffusion.cpp (`sd-server`
# and `sd-cli`) with Intel oneAPI SYCL for Arc Pro B70 (Battlemage).
#
# Changes:  ensures Ubuntu's libwebm-dev and libwebp-dev are installed (used via
#           -DSD_USE_SYSTEM_WEBM=ON so thirdparty/libwebm's -std=c++11 check
#           doesn't collide with icpx -fsycl), clones
#           https://github.com/leejet/stable-diffusion.cpp into
#           ~/stable-diffusion.cpp (or pulls updates with --update), and builds
#           into ~/stable-diffusion.cpp/build-sycl/bin/{sd-server,sd-cli},
#           symlinking ~/sd.cpp-bin -> ~/stable-diffusion.cpp/build-sycl/bin.
# Why:      provides a single lightweight SYCL HTTP server (`sd-server`) behind
#           llama-swap for both image generation (/v1/images/generations) and
#           async video generation (/sdcpp/v1/vid_gen), without PyTorch/CUDA
#           extension friction.
# Undo:     rm -rf ~/stable-diffusion.cpp ~/sd.cpp-bin
#
# Run:  bash ~/projects/LAI/host-setup/12-build-sd-cpp.sh [--update] [--arch bmg]
# Safe to re-run (idempotent).

set -euo pipefail

SRC_DIR="$HOME/stable-diffusion.cpp"
BUILD_DIR="$SRC_DIR/build-sycl"
BIN_LINK="$HOME/sd.cpp-bin"
ONEAPI_SETVARS="/opt/intel/oneapi/setvars.sh"
SYCL_ARCH="bmg"
DO_UPDATE=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --update) DO_UPDATE=true; shift ;;
    --arch)   SYCL_ARCH="${2:?missing arch}"; shift 2 ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *)
      echo "usage: $0 [--update] [--arch bmg]" >&2
      exit 2
      ;;
  esac
done

if [[ ! -r "$ONEAPI_SETVARS" ]]; then
  echo "FATAL: $ONEAPI_SETVARS not found; install intel-deep-learning-essentials first (docs/setup.md §3)." >&2
  exit 1
fi

# Scrub conda from PATH / LD_LIBRARY_PATH so it cannot shadow system libstdc++/libsycl.
strip_path() {
  local out="" p
  local IFS=:
  for p in ${1:-}; do
    case "$p" in
      *conda*|*mamba*|*miniforge*|"") continue ;;
    esac
    out="${out:+$out:}$p"
  done
  printf '%s' "$out"
}
unset CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_PYTHON_EXE CONDA_SHLVL
unset PYTHONHOME PYTHONPATH
PATH="$(strip_path "${PATH:-}")"
LD_LIBRARY_PATH="$(strip_path "${LD_LIBRARY_PATH:-}")"
export PATH LD_LIBRARY_PATH

if [[ ! -d "$SRC_DIR/.git" ]]; then
  echo "== cloning stable-diffusion.cpp into $SRC_DIR"
  git clone --recursive https://github.com/leejet/stable-diffusion.cpp "$SRC_DIR"
elif [[ "$DO_UPDATE" == true ]]; then
  echo "== updating $SRC_DIR"
  git -C "$SRC_DIR" pull --ff-only
  git -C "$SRC_DIR" submodule update --init --recursive
else
  echo "== using existing checkout at $SRC_DIR (pass --update to pull)"
  git -C "$SRC_DIR" submodule update --init --recursive
fi

echo "== checking system libwebm-dev / libwebp-dev (avoids icpx -fsycl vs libwebm -std=c++11)"
if ! dpkg -s libwebm-dev libwebp-dev >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y libwebm-dev libwebp-dev
fi

# Ubuntu's libwebm-dev installs headers under /usr/include/webm/ and libwebm.so
# without a pkg-config .pc file, while stable-diffusion.cpp queries `libwebm`
# via pkg_check_modules(). Synthesize a local .pc file inside the build dir.
WEBM_PC_DIR=""
if ! pkg-config --exists libwebm 2>/dev/null; then
  WEBM_PC_DIR="$BUILD_DIR/pkgconfig"
  mkdir -p "$WEBM_PC_DIR"
  WEBM_LIBDIR="$(dirname "$(dpkg -L libwebm-dev | grep -m1 'libwebm\.so$')" 2>/dev/null || echo /usr/lib/x86_64-linux-gnu)"
  cat > "$WEBM_PC_DIR/libwebm.pc" <<EOF
prefix=/usr
exec_prefix=\${prefix}
libdir=${WEBM_LIBDIR}
includedir=/usr/include/webm

Name: libwebm
Description: WebM parser and muxer library (Ubuntu libwebm-dev shim)
Version: 1.0.0
Libs: -L\${libdir} -lwebm
Cflags: -I\${includedir}
EOF
fi

echo "== sourcing Intel oneAPI ($ONEAPI_SETVARS)"
set +u
# shellcheck disable=SC1090,SC1091
source "$ONEAPI_SETVARS" --force >/dev/null
set -u
export ZES_ENABLE_SYSMAN=1
if [[ -n "$WEBM_PC_DIR" ]]; then
  export PKG_CONFIG_PATH="$WEBM_PC_DIR${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
fi

# Switching between static and shared SYCL builds needs a clean cache/archives:
# Intel oneAPI 2026.2 `icpx` + AOT `spir64_gen` segfaults in
# DeviceKernelInfo::setCompileTimeInfoIfNeeded when libggml-sycl is statically
# archived (.a). stable-diffusion.cpp forces BUILD_SHARED_LIBS=OFF for ggml
# unless SD_BUILD_SHARED_GGML_LIB=ON is also set.
if [[ -f "$BUILD_DIR/CMakeCache.txt" ]] && ! grep -q '^SD_BUILD_SHARED_GGML_LIB:BOOL=ON' "$BUILD_DIR/CMakeCache.txt"; then
  echo "== wiping previous build dir before switching to SD_BUILD_SHARED_GGML_LIB=ON"
  rm -rf "$BUILD_DIR"
  if [[ -n "$WEBM_PC_DIR" ]]; then
    mkdir -p "$WEBM_PC_DIR"
    cat > "$WEBM_PC_DIR/libwebm.pc" <<EOF
prefix=/usr
exec_prefix=\${prefix}
libdir=${WEBM_LIBDIR}
includedir=/usr/include/webm

Name: libwebm
Description: WebM parser and muxer library (Ubuntu libwebm-dev shim)
Version: 1.0.0
Libs: -L\${libdir} -lwebm
Cflags: -I\${includedir}
EOF
  fi
else
  rm -f "$BUILD_DIR/CMakeCache.txt"
fi

echo "== configuring CMake (SD_SYCL=ON, shared ggml-sycl, arch=${SYCL_ARCH}, system libwebm/libwebp)"
cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
  -DBUILD_SHARED_LIBS=ON \
  -DSD_BUILD_SHARED_LIBS=ON \
  -DSD_BUILD_SHARED_GGML_LIB=ON \
  -DSD_SYCL=ON \
  -DSD_WEBM=ON \
  -DSD_USE_SYSTEM_WEBM=ON \
  -DSD_WEBP=ON \
  -DSD_USE_SYSTEM_WEBP=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icpx \
  -DGGML_SYCL_F16=ON \
  -DGGML_SYCL_DEVICE_ARCH="$SYCL_ARCH" \
  -DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON \
  -DGGML_SYCL_DNN=OFF

echo "== building sd-server and sd-cli"
cmake --build "$BUILD_DIR" --config Release -j "$(nproc)" --target sd-server sd-cli

SD_SERVER="$BUILD_DIR/bin/sd-server"
if [[ ! -x "$SD_SERVER" ]]; then
  echo "FATAL: expected $SD_SERVER after build" >&2
  exit 1
fi

ln -sfn "$BUILD_DIR/bin" "$BIN_LINK"
echo "== linked $BIN_LINK -> $BUILD_DIR/bin"

echo "== verifying sd-server runs"
"$SD_SERVER" --help >/dev/null

echo "== checking llama-swap binary"
if command -v llama-swap >/dev/null 2>&1; then
  llama-swap --version || true
else
  echo "WARN: llama-swap not found on PATH; ensure ~/bin/llama-swap is current for /v1/images/generations & /upstream/ routing." >&2
fi

cat <<'EOF'

== OK: sd-server and sd-cli built with SYCL and linked at ~/sd.cpp-bin/.

Next steps:
  1. Download weights into ~/models/ for the entries you want to enable in models.py:
       - z-image-turbo  (fast 8-step daily driver: diffusion GGUF + Qwen3-4B LLM + ae.safetensors)
       - flux1-dev      (high-quality image: FLUX.1-dev GGUF + clip_l + t5xxl + ae.safetensors)
       - wan22-t2v      (Wan 2.2 video: LowNoise + HighNoise GGUFs + wan_2.1_vae + umt5-xxl)
  2. Flip `enabled=True` on the matching entries in ~/projects/LAI/models.py.
  3. Validate, regenerate, restart, and smoke-test:
       lai check && lai gen && lai restart
       lai smoke z-image-turbo
EOF
