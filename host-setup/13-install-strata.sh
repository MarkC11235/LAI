#!/usr/bin/env bash
# Build the tested native SYCL engine and a private Python environment on the host.
# Undo by retiring ~/strata/4f07a6b182 after stopping the trial. No services change.
set -euo pipefail

root="${STRATA_ROOT:-$HOME/strata/4f07a6b182}"
trial="${STRATA_TRIAL:-$HOME/.local/share/ai-box/home/.local/share/lai/strata-trial}"
revision=4f07a6b1821ddb9f367ed113d68341d7761b1ceb
digest=7fe701ff81c254aa616a9f12262c1633c029bf895a93c17b93ef1d3d76292556
[[ -r /opt/intel/oneapi/setvars.sh ]] || { echo "Install Intel oneAPI compiler and MKL first" >&2; exit 1; }
mkdir -p "$root"
if [[ ! -d "$root/src" ]]; then
    archive="$trial/source.tar.gz"
    if [[ ! -f "$archive" ]]; then
        archive="$root/source.tar.gz"
        curl -fSL "https://codeload.github.com/Niko1221/Strata/tar.gz/$revision" -o "$archive"
    fi
    printf '%s  %s\n' "$digest" "$archive" | sha256sum --check
    stage=$(mktemp -d "$root/.source.XXXXXX")
    tar -xzf "$archive" --strip-components=1 -C "$stage"
    echo "$revision" > "$stage/.lai-revision"
    mv -T "$stage" "$root/src"
fi
grep -Fxq "$revision" "$root/src/.lai-revision" || { echo "Unexpected Strata source in $root" >&2; exit 1; }
python3 -m venv "$root/env"
"$root/env/bin/python" -m pip install -r "$root/src/terminal/requirements.txt"
(
    set +u
    # shellcheck disable=SC1091
    source /opt/intel/oneapi/setvars.sh --force >/dev/null
    cmake -S "$root/src/engine/sycl" -B "$root/build" -G Ninja \
        -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DSTRATA_SYCL_PARITY=OFF
    cmake --build "$root/build" --target strata -j "${JOBS:-4}"
)
test -x "$root/build/strata"
"$root/env/bin/python" "$root/src/terminal/serve/server.py" --help >/dev/null
echo "Strata $revision installed in $root"
