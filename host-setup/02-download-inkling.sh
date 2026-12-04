#!/usr/bin/env bash
# 02-download-inkling.sh: download Inkling 2 Mini Q5_K_M and its vision
# projector into ~/models/Inkling-2-Mini.
#
# Changes:  creates ~/models/Inkling-2-Mini (~22 GB). Moves the projector that a
#           mangled paste downloaded into host-setup/│/ instead of fetching it
#           again, then deletes that stray folder.
# Why:      Q5_K_M (21.2 GB) fits one 32 GB B70 with 64k of f16 KV, like the
#           Qwen3.8-27B Q5_K_XL entries.
# Undo:     rm -rf ~/models/Inkling-2-Mini
#
# Run:  bash ~/projects/LAI/host-setup/02-download-inkling.sh
# Safe to re-run: hf resumes a partial download and skips finished files.

set -euo pipefail

REPO=bartowski/Inkling-2-Mini-GGUF
DEST="$HOME/models/Inkling-2-Mini"
STRAY="$(cd "$(dirname "$0")" && pwd)/│"
MMPROJ=mmproj-Inkling-2-Mini-f16.gguf
WEIGHTS=Inkling-2-Mini-Q5_K_M.gguf

mkdir -p "$DEST"

if [[ -f "$STRAY/$MMPROJ" && ! -f "$DEST/$MMPROJ" ]]; then
  echo "== moving the already-downloaded projector into $DEST"
  mv "$STRAY/$MMPROJ" "$DEST/"
fi
if [[ -d "$STRAY" ]]; then
  echo "== removing stray folder $STRAY"
  rm -rf -- "$STRAY"
fi

# Filenames as positional arguments: this hf (1.2.x) ignores --include when
# more than one pattern follows it.
cd "$DEST"
hf download "$REPO" "$WEIGHTS" "$MMPROJ" --local-dir .

echo "== done:"
ls -la "$DEST"
