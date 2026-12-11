#!/usr/bin/env bash
# 04-setup-open-webui.sh: run Open WebUI in Docker bound strictly to 127.0.0.1:3000,
# wired to LAI's llama-swap (:9090) and SearXNG (:8888).
#
# Changes:  creates ~/.config/lai/open-webui.secret (chmod 600, out of git),
#           pulls ghcr.io/open-webui/open-webui:main, and starts container
#           `open-webui` with persistent Docker volume `open-webui`.
# Why:      provides a phone-friendly ChatGPT-style PWA (vision uploads, thinking
#           blocks, synced history, SearXNG web search) without exposing any
#           service off loopback. Uses --network=host with HOST=127.0.0.1 so the
#           container can reach loopback-only llama-swap and SearXNG while
#           staying unreachable from the LAN and leaving :8080 free for `lai run`.
# Undo:     docker rm -f open-webui
#           # Optional, deletes chat history & accounts:
#           # docker volume rm open-webui && rm -f ~/.config/lai/open-webui.secret
#
# Run:
#   First install (allows creating your initial admin account):
#     bash ~/projects/LAI/host-setup/04-setup-open-webui.sh
#   After creating your admin account (recommended, disables new signups):
#     bash ~/projects/LAI/host-setup/04-setup-open-webui.sh --lock-signups
#   Update image (preserves volume and secret):
#     bash ~/projects/LAI/host-setup/04-setup-open-webui.sh --update --lock-signups

set -euo pipefail

IMAGE="ghcr.io/open-webui/open-webui:main"
CONTAINER="open-webui"
VOLUME="open-webui"
PORT=3000
SECRET_DIR="$HOME/.config/lai"
SECRET_FILE="$SECRET_DIR/open-webui.secret"

lock_signups=false
do_pull=false
for arg in "$@"; do
  case "$arg" in
    --lock-signups) lock_signups=true ;;
    --update)       do_pull=true ;;
    -h|--help)
      sed -n '2,25p' "$0"
      exit 0
      ;;
    *)
      echo "usage: $0 [--lock-signups] [--update]" >&2
      exit 2
      ;;
  esac
done

if ! docker info >/dev/null 2>&1; then
  echo "FATAL: cannot reach Docker as $USER (is your user in the docker group?)" >&2
  exit 1
fi

if ! curl -fsS -m 3 http://127.0.0.1:9090/health >/dev/null 2>&1; then
  echo "WARN: llama-swap is not answering on 127.0.0.1:9090 (start it with: lai up)" >&2
fi
if ! curl -fsS -m 5 'http://127.0.0.1:8888/search?q=test&format=json' 2>/dev/null | grep -q '"results"'; then
  echo "WARN: SearXNG is not returning JSON on 127.0.0.1:8888 (start it with: docker start searxng)" >&2
fi

mkdir -p "$SECRET_DIR"
chmod 700 "$SECRET_DIR"
if [[ ! -f "$SECRET_FILE" ]]; then
  echo "== generating persistent WEBUI_SECRET_KEY at $SECRET_FILE"
  umask 077
  openssl rand -hex 32 > "$SECRET_FILE"
fi
chmod 600 "$SECRET_FILE"
webui_secret="$(<"$SECRET_FILE")"

if [[ "$do_pull" == true ]] || ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "== pulling $IMAGE"
  docker pull "$IMAGE"
fi

if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER"; then
  echo "== recreating container $CONTAINER (preserving volume '$VOLUME')"
  docker rm -f "$CONTAINER" >/dev/null
fi

enable_signup="true"
if [[ "$lock_signups" == true ]]; then
  enable_signup="false"
fi

echo "== starting $CONTAINER on 127.0.0.1:${PORT} (ENABLE_SIGNUP=${enable_signup})"
# Notes on env vars:
# - --network=host + HOST=127.0.0.1: reaches loopback-only llama-swap (:9090)
#   and SearXNG (:8888) without binding 0.0.0.0 or punching through UFW.
# - AIOHTTP_CLIENT_TIMEOUT=900: matches Settings.health_timeout_s so cold loads
#   of 82 GB models (Flash-Next) or cold vLLM compiles do not time out.
# - ENABLE_OLLAMA_API=false: LAI has no Ollama server; avoids connection spam.
docker run -d \
  --name "$CONTAINER" \
  --restart unless-stopped \
  --network host \
  -v "${VOLUME}:/app/backend/data" \
  -e HOST=127.0.0.1 \
  -e PORT="$PORT" \
  -e WEBUI_SECRET_KEY="$webui_secret" \
  -e ENABLE_SIGNUP="$enable_signup" \
  -e ENABLE_OLLAMA_API=false \
  -e ENABLE_OPENAI_API=true \
  -e OPENAI_API_BASE_URL=http://127.0.0.1:9090/v1 \
  -e OPENAI_API_KEY=dummy \
  -e AIOHTTP_CLIENT_TIMEOUT=900 \
  -e ENABLE_WEB_SEARCH=true \
  -e WEB_SEARCH_ENGINE=searxng \
  -e 'SEARXNG_QUERY_URL=http://127.0.0.1:8888/search?q=<query>&format=json' \
  "$IMAGE" >/dev/null

echo "== waiting for http://127.0.0.1:${PORT}/health"
ready=false
for _ in $(seq 1 60); do
  if curl -fsS -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    ready=true
    break
  fi
  sleep 2
done

if [[ "$ready" != true ]]; then
  echo "FAIL: Open WebUI did not become healthy within 120 s. Recent logs:" >&2
  docker logs --tail 40 "$CONTAINER" >&2 || true
  exit 1
fi

echo "== verifying loopback-only bind on port ${PORT}"
listeners="$(ss -tlnH "sport = :${PORT}")"
echo "$listeners"
local_addrs="$(awk '{print $4}' <<<"$listeners")"
if [[ -z "$local_addrs" ]] || grep -qvE '^(127\.0\.0\.1|\[::1\]):' <<<"$local_addrs"; then
  echo "FAIL: port ${PORT} is exposed on a non-loopback interface! Stopping container." >&2
  docker stop "$CONTAINER" >/dev/null
  exit 1
fi

echo "== OK: Open WebUI is up on http://127.0.0.1:${PORT}"
if [[ "$lock_signups" != true ]]; then
  cat <<'EOF'

Next step (important):
  1. Open Open WebUI (locally at http://127.0.0.1:3000 or via Tailscale HTTPS)
     and create your initial admin account.
  2. Then disable new signups by re-running:
       bash ~/projects/LAI/host-setup/04-setup-open-webui.sh --lock-signups
     (and verify Admin Panel -> Settings -> Authentication -> Enable New Sign Ups is off).
EOF
fi
