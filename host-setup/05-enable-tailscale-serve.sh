#!/usr/bin/env bash
# 05-enable-tailscale-serve.sh: publish LAI's loopback web UIs over
# private Tailscale HTTPS (`tailscale serve`, NEVER public `funnel`).
#
# Changes:  configures persistent `tailscale serve` HTTPS proxies on this node:
#             https://<host>.<tailnet>.ts.net/        -> 127.0.0.1:3100  (J.A.R.V.I.S. HUD PWA)
#             https://<host>.<tailnet>.ts.net:3443/   -> 127.0.0.1:3000  (Open WebUI backup)
#             https://<host>.<tailnet>.ts.net:8443/   -> 127.0.0.1:4096  (OpenCode remote)
#             https://<host>.<tailnet>.ts.net:5443/   -> 127.0.0.1:5000  (Local Deep Research)
#             https://<host>.<tailnet>.ts.net:9443/   -> 127.0.0.1:9090  (llama-swap UI)
# Why:      reaches every UI from your phone with valid Let's Encrypt HTTPS
#           (required for PWA install, mic, and camera) while every service
#           stays bound strictly to 127.0.0.1 and unreachable from the LAN or
#           public internet.
# Undo:     tailscale serve reset   (or: sudo tailscale serve reset)
#
# Run:  bash ~/projects/LAI/host-setup/05-enable-tailscale-serve.sh
# Safe to re-run (idempotent).

set -euo pipefail

if ! command -v tailscale >/dev/null 2>&1; then
  echo "FATAL: tailscale not installed. Run host-setup/03-install-tailscale.sh first." >&2
  exit 1
fi

status_json="$(tailscale status --json)"
read -r backend_state dns_name <<<"$(python3 -c '
import json, sys
d = json.load(sys.stdin)
print(d.get("BackendState", ""), (d.get("Self") or {}).get("DNSName", "").rstrip("."))
' <<<"$status_json")"

if [[ "$backend_state" != "Running" ]]; then
  echo "FATAL: tailscale BackendState is '${backend_state:-unknown}'. Run: sudo tailscale up" >&2
  exit 1
fi
if [[ -z "$dns_name" ]]; then
  echo "FATAL: Tailscale MagicDNS name is empty. Enable MagicDNS and HTTPS Certificates in the Tailscale Admin Console -> DNS." >&2
  exit 1
fi

# Use plain `tailscale` if this user is the configured operator, otherwise `sudo`.
ts=(tailscale)
if ! tailscale serve status >/dev/null 2>&1; then
  ts=(sudo tailscale)
fi

echo "== auditing local listeners (expecting 127.0.0.1 only)"
non_loopback=false
for port in 3000 3100 4096 5000 8001 8002 8003 8888 9090; do
  lines="$(ss -tlnH "sport = :${port}" || true)"
  local_addrs="$(awk '{print $4}' <<<"$lines")"
  if [[ -n "$local_addrs" ]] && grep -qvE '^(127\.0\.0\.1|\[::1\]):' <<<"$local_addrs"; then
    echo "WARN: port ${port} is listening on a non-loopback address:" >&2
    echo "$lines" >&2
    non_loopback=true
  fi
done
if [[ "$non_loopback" == true ]]; then
  echo "WARN: fix the non-loopback listener(s) above so LAN clients cannot bypass Tailscale." >&2
fi

echo "== configuring private tailscale serve rules (tailnet-only, NOT funnel)"
"${ts[@]}" serve --bg --https=443  http://127.0.0.1:3100
"${ts[@]}" serve --bg --https=3443 http://127.0.0.1:3000
"${ts[@]}" serve --bg --https=8443 http://127.0.0.1:4096
"${ts[@]}" serve --bg --https=5443 http://127.0.0.1:5000
"${ts[@]}" serve --bg --https=9443 http://127.0.0.1:9090

echo
echo "== active tailscale serve config:"
"${ts[@]}" serve status

cat <<EOF

== phone URLs (tailnet-only HTTPS):
  J.A.R.V.I.S. HUD PWA:    https://${dns_name}/
  Open WebUI (backup):     https://${dns_name}:3443/
  Coding (OpenCode):       https://${dns_name}:8443/
  Deep Research (LDR):     https://${dns_name}:5443/
  llama-swap ops UI:       https://${dns_name}:9443/ui

Note: if a URL shows a TLS error on first visit, wait ~10 s for Tailscale to
provision the Let's Encrypt cert, and confirm HTTPS Certificates are enabled in
Tailscale Admin Console -> DNS.
EOF
