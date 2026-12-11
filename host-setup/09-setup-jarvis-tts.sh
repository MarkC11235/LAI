#!/usr/bin/env bash
# 09-setup-jarvis-tts.sh: download the Piper J.A.R.V.I.S. ONNX voice weights
# into tts/voices/ and start/reload the loopback-only `jarvis-tts` container
# (openedai-speech-min) in compose.yaml on 127.0.0.1:8003.
#
# Voices installed:
#   - jarvis    (default): Laso244/jarvis-piper-checkpoints (20.6h F5-TTS distilled)
#   - jarvis-v1 (backup):  jgkawell/jarvis (high)
#
# Changes:  downloads ONNX + .onnx.json files into ~/projects/LAI/tts/voices/
#           (gitignored), starts/restarts `jarvis-tts` via docker compose,
#           verifies loopback-only binding, and runs a smoke synthesis check.
# Why:      gives Open WebUI a fast, zero-VRAM, CPU-local J.A.R.V.I.S. TTS
#           voice over an OpenAI-compatible /v1/audio/speech endpoint.
# Undo:     docker compose -f ~/projects/LAI/compose.yaml stop jarvis-tts
#           rm -rf ~/projects/LAI/tts/voices
#
# Run:  bash ~/projects/LAI/host-setup/09-setup-jarvis-tts.sh
# Safe to re-run (idempotent).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VOICES_DIR="$REPO_ROOT/tts/voices"
COMPOSE_FILE="$REPO_ROOT/compose.yaml"
SECRET_FILE="$HOME/.config/lai/open-webui.secret"

LASO_URL="https://huggingface.co/datasets/Laso244/jarvis-piper-checkpoints/resolve/main/onnx"
JGKAWELL_URL="https://huggingface.co/jgkawell/jarvis/resolve/main/en/en_GB/jarvis/high"

mkdir -p "$VOICES_DIR"

fetch() {
  local url="$1" fname="$2"
  local dest="$VOICES_DIR/$fname"
  if [[ -s "$dest" ]]; then
    echo "== already downloaded: $dest"
  else
    echo "== downloading $fname"
    curl -fL --progress-bar "${url}/${fname}" -o "${dest}.tmp"
    mv "${dest}.tmp" "$dest"
  fi
}

fetch "$LASO_URL"     "en_GB-jarvis-medium.onnx"
fetch "$LASO_URL"     "en_GB-jarvis-medium.onnx.json"
fetch "$JGKAWELL_URL" "jarvis-high.onnx"
fetch "$JGKAWELL_URL" "jarvis-high.onnx.json"

if [[ ! -f "$SECRET_FILE" ]]; then
  echo "FATAL: missing $SECRET_FILE; run host-setup/06-migrate-to-compose.sh first" >&2
  exit 1
fi
export WEBUI_SECRET_KEY
WEBUI_SECRET_KEY="$(<"$SECRET_FILE")"

echo "== starting/reloading jarvis-tts via Compose (127.0.0.1:8003)"
docker compose -f "$COMPOSE_FILE" up -d jarvis-tts
docker compose -f "$COMPOSE_FILE" restart jarvis-tts

echo "== waiting for http://127.0.0.1:8003/v1/models"
ready=false
for _ in $(seq 1 45); do
  if curl -fsS -m 2 http://127.0.0.1:8003/v1/models >/dev/null 2>&1; then
    ready=true
    break
  fi
  sleep 2
done
if [[ "$ready" != true ]]; then
  echo "FAIL: jarvis-tts did not answer on 127.0.0.1:8003. Recent logs:" >&2
  docker logs --tail 30 jarvis-tts >&2 || true
  exit 1
fi

echo "== verifying loopback-only bind on port 8003"
listeners="$(ss -tlnH 'sport = :8003')"
echo "$listeners"
local_addrs="$(awk '{print $4}' <<<"$listeners")"
if [[ -z "$local_addrs" ]] || grep -qvE '^(127\.0\.0\.1|\[::1\]):' <<<"$local_addrs"; then
  echo "FAIL: port 8003 is exposed on a non-loopback interface! Stopping jarvis-tts." >&2
  docker compose -f "$COMPOSE_FILE" stop jarvis-tts >/dev/null
  exit 1
fi

echo "== smoke-testing J.A.R.V.I.S. speech synthesis (Laso244 F5-distilled)"
tmp_mp3="$(mktemp --suffix=.mp3)"
trap 'rm -f "$tmp_mp3"' EXIT
curl -fsS -X POST http://127.0.0.1:8003/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts-1","voice":"jarvis","input":"Systems online, sir."}' \
  -o "$tmp_mp3"
bytes="$(stat -c %s "$tmp_mp3")"
if [[ "$bytes" -lt 1000 ]]; then
  echo "FAIL: synthesized audio unexpectedly small (${bytes} bytes)" >&2
  exit 1
fi
echo "== OK: synthesized ${bytes} bytes of J.A.R.V.I.S. audio on 127.0.0.1:8003"

cat <<'EOF'

Open WebUI Text-to-Speech settings (Settings -> search "Audio" -> admin Audio tab):
  Text-to-Speech Engine: OpenAI
  API Base URL:          http://127.0.0.1:8003/v1
  API Key:               dummy
  TTS Model:             tts-1
  TTS Voice:             jarvis      (Laso244 F5-distilled; or `jarvis-v1` for jgkawell)
  (Keep Speech-to-Text on http://127.0.0.1:8001/v1 for Whisper!)
EOF
