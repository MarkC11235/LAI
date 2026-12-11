#!/usr/bin/env bash
# 03-install-tailscale.sh: install Tailscale on Ubuntu via its signed APT repo.
#
# Changes:  adds /usr/share/keyrings/tailscale-archive-keyring.gpg,
#           /etc/apt/sources.list.d/tailscale.list, installs the `tailscale`
#           package, and enables the `tailscaled` systemd service.
# Why:      gives this workstation private, encrypted, HTTPS-backed access from
#           your phone via `tailscale serve` while every LAI service stays bound
#           strictly to 127.0.0.1.
# Undo:     sudo tailscale logout || true
#           sudo apt-get remove --purge -y tailscale
#           sudo rm -f /etc/apt/sources.list.d/tailscale.list \
#                      /usr/share/keyrings/tailscale-archive-keyring.gpg
#
# Run:  bash ~/projects/LAI/host-setup/03-install-tailscale.sh
# Safe to re-run (idempotent).

set -euo pipefail

KEYRING=/usr/share/keyrings/tailscale-archive-keyring.gpg
LIST=/etc/apt/sources.list.d/tailscale.list

if [[ ! -r /etc/os-release ]]; then
  echo "FATAL: /etc/os-release not found" >&2
  exit 1
fi
# shellcheck source=/dev/null
source /etc/os-release
codename="${VERSION_CODENAME:-noble}"

# Check whether Tailscale publishes a repo for this Ubuntu codename; fall back
# to noble (24.04 LTS) if a brand-new release (e.g. resolute / 26.04) lags.
repo_codename="$codename"
if ! curl -fsSI "https://pkgs.tailscale.com/stable/ubuntu/${repo_codename}.noarmor.gpg" >/dev/null 2>&1; then
  echo "== note: no Tailscale apt repo for '${codename}' yet; falling back to 'noble'"
  repo_codename="noble"
fi

echo "== configuring Tailscale APT repo (ubuntu/${repo_codename})"
sudo mkdir -p --mode=0755 /usr/share/keyrings
curl -fsSL "https://pkgs.tailscale.com/stable/ubuntu/${repo_codename}.noarmor.gpg" \
  | sudo tee "$KEYRING" >/dev/null
sudo chmod 0644 "$KEYRING"

printf 'deb [signed-by=%s] https://pkgs.tailscale.com/stable/ubuntu %s main\n' \
  "$KEYRING" "$repo_codename" \
  | sudo tee "$LIST" >/dev/null

echo "== installing tailscale"
sudo apt-get update
sudo apt-get install -y tailscale
sudo systemctl enable --now tailscaled

echo "== installed:"
tailscale version

cat <<'EOF'

Next steps (one-time):
  1. Connect this workstation to your tailnet:
       sudo tailscale up
     (Open the printed URL in a browser and sign in with MFA enabled.)
  2. Allow your user to manage `tailscale serve` without sudo (optional, handy):
       sudo tailscale set --operator="$USER"
  3. In the Tailscale Admin Console -> DNS:
       - Enable MagicDNS
       - Enable HTTPS Certificates
  4. Install the Tailscale app on your phone and sign in to the same account.
  5. Then run:
       bash ~/projects/LAI/host-setup/04-setup-open-webui.sh
       bash ~/projects/LAI/host-setup/05-enable-tailscale-serve.sh
EOF
