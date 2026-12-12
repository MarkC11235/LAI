#!/usr/bin/env bash
# @BANNER@
#
# Every sd-server process starts through this wrapper. It scrubs conda from
# PATH / LD_LIBRARY_PATH and sources Intel oneAPI before exec'ing sd-server,
# matching gen/llama-env.sh.
#
# Deliberately NOT `bash -l`: a login shell re-runs .bashrc and re-activates the
# conda env this script removes.

set -o pipefail

@ONEAPI_LINE@
SD_SERVER=@SD_SERVER@

strip_path() {
  local out="" p
  local IFS=:
  for p in ${1:-}; do
    case "$p" in
      *conda*|*mamba*|*miniforge*) continue ;;
      "") continue ;;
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

@ONEAPI_BLOCK@

if [[ ! -x "$SD_SERVER" ]]; then
  echo "FATAL: $SD_SERVER missing or not executable" >&2
  exit 1
fi

exec "$SD_SERVER" "$@"
