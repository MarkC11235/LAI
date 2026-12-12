#!/usr/bin/env bash
# 11-apparmor-jarvis-electron.sh: install a minimal AppArmor profile granting
# Electron's binary unprivileged userns access on Ubuntu 24.04+/26.04 so
# Chromium uses its modern user-namespace sandbox without an SUID-root binary.
#
# Undo:  sudo rm -f /etc/apparmor.d/lai-jarvis-electron && sudo systemctl reload apparmor
# Run:   sudo bash ~/projects/LAI/host-setup/11-apparmor-jarvis-electron.sh
# Safe to re-run (idempotent).

set -euo pipefail

if [[ "$EUID" -ne 0 ]]; then
  echo "Run with sudo: sudo bash $0" >&2
  exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ELECTRON_BIN="$REPO_ROOT/jarvis/desktop/node_modules/electron/dist/electron"
PROFILE="/etc/apparmor.d/lai-jarvis-electron"

if [[ ! -x "$ELECTRON_BIN" ]]; then
  echo "FATAL: Electron binary not found at $ELECTRON_BIN; run host-setup/10-install-jarvis.sh first." >&2
  exit 1
fi

cat >"$PROFILE" <<EOF
abi <abi/4.0>,
include <tunables/global>

profile lai-jarvis-electron "$ELECTRON_BIN" flags=(unconfined) {
  userns,
}
EOF

chmod 0644 "$PROFILE"
apparmor_parser -r "$PROFILE"
echo "== loaded AppArmor profile: $PROFILE -> $ELECTRON_BIN"
