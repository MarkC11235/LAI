#!/usr/bin/env bash
# 06-migrate-to-compose.sh: migrate standalone searxng/open-webui containers to
# LAI's unified compose.yaml and bring up Speaches (CPU AVX-512 STT + TTS).
#
# Changes:  replaces standalone `searxng` and `open-webui` Docker containers
#           with Compose-managed containers while preserving ./searxng/ and the
#           existing `open-webui` Docker volume (admin account & chats kept).
#           Creates ~/.config/lai/open-webui.secret (chmod 600) if missing and
#           pulls `ghcr.io/speaches-ai/speaches:latest-cpu` + Whisper/Kokoro weights.
# Why:      replaces ad-hoc `docker run` commands with one declarative loopback-
#           only Compose stack managed by `lai stack up|down|status`.
# Undo:     docker compose -f ~/projects/LAI/compose.yaml down
#           (Volumes `open-webui` and `speaches-cache` and ./searxng/ remain intact.)
#
# Run:  bash ~/projects/LAI/host-setup/06-migrate-to-compose.sh
# Safe to re-run (idempotent).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMPOSE_FILE="$REPO_ROOT/compose.yaml"
SECRET_DIR="$HOME/.config/lai"
SECRET_FILE="$SECRET_DIR/open-webui.secret"

if ! docker info >/dev/null 2>&1; then
  echo "FATAL: cannot reach Docker as $USER (is your user in the docker group?)" >&2
  exit 1
fi
if ! docker compose version >/dev/null 2>&1; then
  echo "FATAL: 'docker compose' plugin is not installed (run: sudo apt install docker-compose-v2)" >&2
  exit 1
fi
if [[ ! -f "$REPO_ROOT/searxng/settings.yml" ]]; then
  echo "FATAL: $REPO_ROOT/searxng/settings.yml missing; see docs/deep-research.md" >&2
  exit 1
fi

mkdir -p "$SECRET_DIR"
chmod 700 "$SECRET_DIR"
if [[ ! -f "$SECRET_FILE" ]]; then
  echo "== generating persistent WEBUI_SECRET_KEY at $SECRET_FILE"
  umask 077
  openssl rand -hex 32 > "$SECRET_FILE"
fi
chmod 600 "$SECRET_FILE"
export WEBUI_SECRET_KEY
WEBUI_SECRET_KEY="$(<"$SECRET_FILE")"

# Default to signups locked if an existing open-webui volume is already initialized.
if docker volume inspect open-webui >/dev/null 2>&1; then
  export OPEN_WEBUI_ENABLE_SIGNUP="${OPEN_WEBUI_ENABLE_SIGNUP:-false}"
else
  export OPEN_WEBUI_ENABLE_SIGNUP="${OPEN_WEBUI_ENABLE_SIGNUP:-true}"
fi

# Remove standalone (non-Compose) containers with matching names so Compose can adopt them.
for name in searxng open-webui speaches; do
  if docker ps -a --format '{{.Names}}' | grep -qx "$name"; then
    proj="$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' "$name" 2>/dev/null || true)"
    if [[ -z "$proj" ]]; then
      echo "== removing standalone container '$name' (data/volumes preserved)"
      docker rm -f "$name" >/dev/null
    fi
  fi
done

echo "== starting Compose stack ($COMPOSE_FILE)"
docker compose -f "$COMPOSE_FILE" up -d

wait_http() {
  local label="$1" url="$2" attempts="$3"
  echo "== waiting for ${label} (${url})"
  for _ in $(seq 1 "$attempts"); do
    if curl -fsS -m 3 "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  echo "FAIL: ${label} did not respond at ${url}" >&2
  return 1
}

wait_http "SearXNG"    "http://127.0.0.1:8888/search?q=test&format=json" 30
wait_http "Speaches"   "http://127.0.0.1:8001/health"                    150
wait_http "Open WebUI" "http://127.0.0.1:3000/health"                    60

echo "== ensuring Speaches STT + TTS models are downloaded into speaches-cache"
curl -fsS -X POST "http://127.0.0.1:8001/v1/models/Systran/faster-distil-whisper-large-v3" >/dev/null
curl -fsS -X POST "http://127.0.0.1:8001/v1/models/speaches-ai/Kokoro-82M-v1.0-ONNX" >/dev/null

echo "== verifying loopback-only binds on ports 3000, 8001, 8888"
for port in 3000 8001 8888; do
  listeners="$(ss -tlnH "sport = :${port}")"
  echo "$listeners"
  local_addrs="$(awk '{print $4}' <<<"$listeners")"
  if [[ -z "$local_addrs" ]] || grep -qvE '^(127\.0\.0\.1|\[::1\]):' <<<"$local_addrs"; then
    echo "FAIL: port ${port} is exposed on a non-loopback interface! Stopping stack." >&2
    docker compose -f "$COMPOSE_FILE" stop >/dev/null
    exit 1
  fi
done

cat <<'EOF'

== OK: SearXNG (:8888), Speaches (:8001), and Open WebUI (:3000) are up on 127.0.0.1.

One-time check in Open WebUI (Admin Panel -> Settings -> Audio) for existing volumes:
  Speech-to-Text (STT):
    Engine:   OpenAI
    Base URL: http://127.0.0.1:8001/v1
    API Key:  dummy
    Model:    Systran/faster-distil-whisper-large-v3
  Text-to-Speech (TTS):
    Engine:   OpenAI
    Base URL: http://127.0.0.1:8001/v1
    API Key:  dummy
    Model:    speaches-ai/Kokoro-82M-v1.0-ONNX
    Voice:    af_heart

Check full stack health anytime with:  lai stack status
EOF
