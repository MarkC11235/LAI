#!/usr/bin/env bash
# Isolated, native Linux NemoChonkXe2 trial. No weight downloads or service changes.
set -eo pipefail
cd "$(dirname "$0")/.."
action=${1:-check}
src="$PWD/.lai-local/nemo-src"
build="$src/build-native"
rev=dcbb3461e6db5fc525a0512e2121c3019c1e27f0
if [[ $action == build* && ! -d "$src" ]]; then
    git init "$src"
    git -C "$src" fetch --depth=1 https://github.com/wiesion/NemoChonkXe2.git "$rev"
    git -C "$src" checkout --detach FETCH_HEAD
fi
[[ $(git -C "$src" rev-parse HEAD) == "$rev" ]] && git -C "$src" diff --quiet HEAD || {
    echo "Expected clean NemoChonkXe2 $rev at $src" >&2
    exit 1
}
source /opt/intel/oneapi/setvars.sh --force >/dev/null
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
ulimit -c 0
export NEMO_FULL_VRAM=0
case "$action" in
    build-full|verify-full|check-full|bench-full)
        export NEMO_FULL_VRAM=1
        action=${action%-full}
        fork="$PWD/.lai-local/nemo-full"
        patch="$PWD/host-setup/nemo-full-vram.patch"
        if [[ $action == build && ! -d "$fork" ]]; then
            git clone --no-local "$src" "$fork"
            git -C "$fork" apply "$patch"
        fi
        [[ $(git -C "$fork" rev-parse HEAD) == "$rev" ]] &&
            git -C "$fork" diff --no-color --abbrev=7 HEAD | sed 's/^ $//' | cmp -s - "$patch" || {
                echo "Unexpected full-VRAM source at $fork. Check local changes first." >&2
                exit 1
            }
        ;;
esac
case "$action" in
    build)
        cmake -S "$src" -B "$build" -DCMAKE_CXX_COMPILER=icpx -DNEMO_AOT=OFF
        cmake --build "$build" -j4 --target nemo_plan nemo_tokenize test_core test_layout
        ctest --test-dir "$build" --output-on-failure
        # Use a local BMG-G31 compiler without changing the driver or installing system packages.
        oc="$PWD/.lai-local/nano-compiler"
        mkdir -p "$oc"
        compiler_package() {
            local sum=$1 url=https://github.com/intel/$2 file="$oc/${2##*/}"
            if ! echo "$sum  $file" | sha256sum --check --status 2>/dev/null; then
                curl -fsSL --retry 3 "$url" -o "$file.part"
                echo "$sum  $file.part" | sha256sum --check
                mv "$file.part" "$file"
            fi
            dpkg-deb -x "$file" "$oc"
        }
        igc=intel-graphics-compiler/releases/download/v2.44.5
        compiler_package 8e8edc7e6dfcbe3bb31505a1d99b2690e2a07a4c8577cc43116ffc0c482349e8 \
            "$igc/intel-igc-core-2_2.44.5+23801_amd64.deb"
        compiler_package c52f3f14eb90ea4aeed16006f6a2e7f17cb1ffde2adc4e215177004712eed377 \
            "$igc/intel-igc-opencl-2_2.44.5+23801_amd64.deb"
        compiler_package fc73b67627c85682c2f9c47266f30fe20922801a65e62f863923af07fd67617e \
            compute-runtime/releases/download/26.44.40734.8/intel-ocloc_26.44.40734.8-0_amd64.deb
        ln -sfn ocloc-26.44.1 "$oc/usr/bin/ocloc"
        (
            export PATH="$oc/usr/bin:$PATH"
            export LD_LIBRARY_PATH="$oc/usr/local/lib:$oc/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
            if [[ $NEMO_FULL_VRAM == 1 ]]; then src="$fork"; fi
            cmake -S "$src" -B "$src/build-aot" -DCMAKE_CXX_COMPILER=icpx -DNEMO_AOT_DEVICES=bmg-g31
            cmake --build "$src/build-aot" -j4 --target nemo_serve
        )
        action=check
        ;;
    bench) [[ $NEMO_FULL_VRAM == 1 ]] || exit 2; shift; exec python3 host-setup/mistral-trial.py bench "$@" ;;
    check|verify) ;;
    *) echo "Specify build, check or verify with optional -full suffix" >&2; exit 2 ;;
esac
exec python3 host-setup/mistral-trial.py "$action"
