#!/usr/bin/env bash
# 10-install-jarvis.sh: install the J.A.R.V.I.S. HUD server (.venv-jarvis),
# build the React PWA (jarvis/web/dist), and install the Electron desktop shell.
#
# Optional flags:
#   --service    install & enable lai-jarvis.service (systemd --user)
#
# Run:  bash ~/projects/LAI/host-setup/10-install-jarvis.sh [--service]
# Safe to re-run (idempotent).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$REPO_ROOT/.venv-jarvis"
INSTALL_SERVICE=false

for arg in "$@"; do
  case "$arg" in
    --service) INSTALL_SERVICE=true ;;
    *)
      echo "Unknown flag: $arg (supported: --service)" >&2
      exit 2
      ;;
  esac
done

echo "== 1/3 Python server environment ($VENV)"
if [[ ! -d "$VENV" ]]; then
  python3 -m venv "$VENV"
fi
"$VENV/bin/pip" install --upgrade pip
"$VENV/bin/pip" install -r "$REPO_ROOT/jarvis/server/requirements.txt"

echo "== 2/3 Building J.A.R.V.I.S. Web PWA ($REPO_ROOT/jarvis/web)"
npm --prefix "$REPO_ROOT/jarvis/web" install
npm --prefix "$REPO_ROOT/jarvis/web" run build

echo "== 3/3 Installing Electron desktop HUD shell ($REPO_ROOT/jarvis/desktop)"
npm --prefix "$REPO_ROOT/jarvis/desktop" install

if [[ "$(cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns 2>/dev/null || echo 0)" == "1" ]] \
   && [[ ! -f /etc/apparmor.d/lai-jarvis-electron ]]; then
  echo
  echo "NOTE: Ubuntu restricts unprivileged user namespaces for Electron."
  echo "Install the AppArmor userns profile once (no SUID-root binary):"
  echo "  sudo bash \"$REPO_ROOT/host-setup/11-apparmor-jarvis-electron.sh\""
fi

if [[ "$INSTALL_SERVICE" == true ]]; then
  echo "== installing systemd --user unit (lai-jarvis.service)"
  "$REPO_ROOT/bin/lai" jarvis --install-service
  systemctl --user enable --now lai-jarvis
fi

cat <<EOF

Done. Next steps:
  1. Generate & activate qwen4-35b-c0 on SYCL0:
       lai check && lai gen && lai restart
       lai smoke qwen4-35b-c0
  2. Start the J.A.R.V.I.S. HUD server (or install service):
       lai jarvis --install-service && systemctl --user enable --now lai-jarvis
  3. Launch the unified desktop app:
       lai jarvis --desktop
  4. Optional phone PWA over Tailscale HTTPS:
       bash ~/projects/LAI/host-setup/05-enable-tailscale-serve.sh
EOF
