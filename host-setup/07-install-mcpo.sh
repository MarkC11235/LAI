#!/usr/bin/env bash
# 07-install-mcpo.sh: install Open WebUI's `mcpo` MCP-to-HTTP bridge into an
# isolated virtualenv at ~/projects/LAI/.venv-mcpo.
#
# Changes:  creates ~/projects/LAI/.venv-mcpo (gitignored) and installs `mcpo`.
# Why:      bridges the local stdio MCP servers already defined in models.py
#           (searxng, playwright, ldr) into Open WebUI via `gen/mcpo.json` on
#           127.0.0.1:8002, without touching host Python/conda or duplicating
#           Node/Chromium/LDR inside another Docker container.
# Undo:     rm -rf ~/projects/LAI/.venv-mcpo
#
# Run:  bash ~/projects/LAI/host-setup/07-install-mcpo.sh
# Safe to re-run (idempotent).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$REPO_ROOT/.venv-mcpo"

if [[ -n "${CONDA_PREFIX:-}" ]]; then
  echo "WARN: conda is active ($CONDA_PREFIX); prefer running after 'conda deactivate' so the venv uses system python3." >&2
fi

if [[ ! -x "$VENV/bin/python" ]]; then
  echo "== creating virtualenv at $VENV"
  /usr/bin/python3 -m venv "$VENV"
fi

echo "== installing/upgrading mcpo in $VENV"
"$VENV/bin/pip" install --upgrade pip mcpo

echo "== installed:"
"$VENV/bin/mcpo" --help | head -n 5

cat <<'EOF'

Next steps:
  1. Regenerate configs so gen/mcpo.json and opencode.json pick up `ldr`:
       lai check && lai gen
  2. Start the MCP bridge (in a terminal, or install as a service for hotkey toggle):
       lai mcpo                     # foreground on 127.0.0.1:8002
       lai mcpo --install-service   # optional systemd --user service (for hotkey/auto-start)
  3. In Open WebUI -> Admin Panel -> Settings -> External Tools:
     Click '+' and add OpenAPI connections (mcpo translates stdio MCP -> OpenAPI):
       http://127.0.0.1:8002/ldr
       http://127.0.0.1:8002/searxng
       http://127.0.0.1:8002/playwright
EOF
