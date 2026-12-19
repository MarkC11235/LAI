#!/usr/bin/env bash
# 18-voice-node.sh: make this peer (mark-Victus) J.A.R.V.I.S.'s first-choice
# voice node: Speaches (Whisper STT + Kokoro TTS) on CUDA and Piper TTS, on the
# same loopback ports as the main box, published to the tailnet over HTTPS.
#
# Run ON the voice node (not the main box), from its LAI checkout:
#   bash ~/projects/LAI/host-setup/18-voice-node.sh               # Speaches + Piper
#   bash ~/projects/LAI/host-setup/18-voice-node.sh --chatterbox  # also Chatterbox (CPU)
#
# Changes:  downloads the two Piper J.A.R.V.I.S. voices into tts/voices/ (gitignored)
#           if missing; starts compose.voice-node.yaml (project `lai-voice`);
#           pulls Whisper distil-medium.en + Kokoro into its volume; adds
#           `tailscale serve --https=8001|8003[|8004]` rules (tailnet-only, never funnel).
# Why:      takes STT/TTS off the main box's CPU. The main box's J.A.R.V.I.S. tries
#           this node first (Settings.voice_peers) and falls back to its own containers.
# Undo:     docker compose -f ~/projects/LAI/compose.voice-node.yaml --profile chatterbox down
#           tailscale serve --https=8001 off; tailscale serve --https=8003 off;
#           tailscale serve --https=8004 off
# Needs:    Docker + compose plugin, NVIDIA driver, NVIDIA Container Toolkit, Tailscale
#           (host-setup/03-install-tailscale.sh), and `tailscale set --operator=$USER`.
#
# Safe to re-run (idempotent).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMPOSE_FILE="$REPO_ROOT/compose.voice-node.yaml"
VOICES_DIR="$REPO_ROOT/tts/voices"
LASO_URL="https://huggingface.co/datasets/Laso244/jarvis-piper-checkpoints/resolve/main/onnx"
JGKAWELL_URL="https://huggingface.co/jgkawell/jarvis/resolve/main/en/en_GB/jarvis/high"
STT_MODEL="Systran/faster-distil-whisper-medium.en"
KOKORO_MODEL="speaches-ai/Kokoro-82M-v1.0-ONNX"

chatterbox=false
for arg in "$@"; do
  case "$arg" in
    --chatterbox) chatterbox=true ;;
    *) echo "usage: $0 [--chatterbox]" >&2; exit 2 ;;
  esac
done
compose=(docker compose -f "$COMPOSE_FILE")
ports=(8001 8003)
if [[ "$chatterbox" == true ]]; then
  compose+=(--profile chatterbox)
  ports+=(8004)
fi

echo "== checking prerequisites"
docker info >/dev/null 2>&1 || { echo "FATAL: cannot reach Docker as $USER (docker group?)" >&2; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "FATAL: install the compose plugin (docker-compose-v2)" >&2; exit 1; }
nvidia-smi >/dev/null 2>&1 || { echo "FATAL: nvidia-smi fails; fix the NVIDIA driver first" >&2; exit 1; }
if ! command -v nvidia-ctk >/dev/null 2>&1; then
  echo "FATAL: NVIDIA Container Toolkit missing. Install it, then:" >&2
  echo "  sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker" >&2
  exit 1
fi
command -v tailscale >/dev/null 2>&1 || { echo "FATAL: run host-setup/03-install-tailscale.sh first" >&2; exit 1; }

echo "== Piper voices in $VOICES_DIR"
mkdir -p "$VOICES_DIR"
fetch() {
  local url="$1" fname="$2" dest="$VOICES_DIR/$2"
  if [[ -s "$dest" ]]; then
    echo "   have $fname"
  else
    echo "   downloading $fname"
    curl -fL --progress-bar "${url}/${fname}" -o "${dest}.tmp"
    mv "${dest}.tmp" "$dest"
  fi
}
fetch "$LASO_URL"     "en_GB-jarvis-medium.onnx"
fetch "$LASO_URL"     "en_GB-jarvis-medium.onnx.json"
fetch "$JGKAWELL_URL" "jarvis-high.onnx"
fetch "$JGKAWELL_URL" "jarvis-high.onnx.json"
if [[ "$chatterbox" == true && ! -s "$VOICES_DIR/jarvis_ref.wav" ]]; then
  echo "FATAL: Chatterbox needs tts/voices/jarvis_ref.wav, which is only on the main box." >&2
  echo "  Copy it here first, e.g. from the main box:" >&2
  echo "  tailscale file cp ~/projects/LAI/tts/voices/jarvis_ref.wav mark-victus:" >&2
  echo "  then on this node: tailscale file get $VOICES_DIR" >&2
  exit 1
fi

echo "== starting ${compose[*]} up -d"
"${compose[@]}" up -d

wait_http() {
  local name="$1" url="$2" tries="$3"
  for _ in $(seq 1 "$tries"); do
    if curl -fsS -m 3 "$url" >/dev/null 2>&1; then
      echo "   $name ready"
      return 0
    fi
    sleep 2
  done
  echo "FAIL: $name did not answer at $url. Recent logs:" >&2
  docker logs --tail 30 "$4" >&2 || true
  exit 1
}
echo "== waiting for the services"
wait_http "Speaches" "http://127.0.0.1:8001/health" 150 speaches
wait_http "Piper" "http://127.0.0.1:8003/v1/models" 45 jarvis-tts
if [[ "$chatterbox" == true ]]; then
  wait_http "Chatterbox" "http://127.0.0.1:8004/health" 300 jarvis-chatterbox
fi

echo "== pulling Speaches models (same as the main box, so failover keeps the same voice)"
curl -fsS -X POST "http://127.0.0.1:8001/v1/models/$STT_MODEL" >/dev/null
curl -fsS -X POST "http://127.0.0.1:8001/v1/models/$KOKORO_MODEL" >/dev/null

echo "== verifying loopback-only binds"
for port in "${ports[@]}"; do
  addrs="$(ss -tlnH "sport = :${port}" | awk '{print $4}')"
  if [[ -z "$addrs" ]] || grep -qvE '^(127\.0\.0\.1|\[::1\]):' <<<"$addrs"; then
    echo "FAIL: port $port is not loopback-only ($addrs). Stopping the voice stack." >&2
    "${compose[@]}" stop >/dev/null
    exit 1
  fi
done

echo "== smoke test: Piper speaks, Whisper on CUDA transcribes it back"
tmp_mp3="$(mktemp --suffix=.mp3)"
trap 'rm -f "$tmp_mp3"' EXIT
curl -fsS -X POST http://127.0.0.1:8003/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts-1","voice":"jarvis","input":"All systems are online, sir.","response_format":"mp3"}' \
  -o "$tmp_mp3"
# Warm-up call first: the first transcription pays the model load.
curl -fsS -m 120 http://127.0.0.1:8001/v1/audio/transcriptions \
  -F "file=@$tmp_mp3" --form-string "model=$STT_MODEL" --form-string language=en >/dev/null
start=$(date +%s.%N)
transcript="$(curl -fsS -m 60 http://127.0.0.1:8001/v1/audio/transcriptions \
  -F "file=@$tmp_mp3" --form-string "model=$STT_MODEL" --form-string language=en)"
end=$(date +%s.%N)
echo "   transcript: $transcript"
echo "   warm STT: $(awk "BEGIN {printf \"%.2f\", $end - $start}") s"

echo "== GPU memory with the voice stack loaded (hosts/mark-Victus.py reserves ~1.1 GB; run voice-compare.sh for a peak)"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true

echo "== publishing to the tailnet (HTTPS, tailnet-only)"
ts=(tailscale)
if ! tailscale serve status >/dev/null 2>&1; then
  ts=(sudo tailscale)
fi
for port in "${ports[@]}"; do
  "${ts[@]}" serve --bg --https="$port" "http://127.0.0.1:$port"
done
"${ts[@]}" serve status

cat <<EOF

== OK. On the main box:
  curl -s https://$(hostname | tr '[:upper:]' '[:lower:]').<tailnet>.ts.net:8001/health
  then restart lai-jarvis so it rereads Settings.voice_peers. Each STT reply's
  "node" field and each TTS reply's X-Voice-Node header says which node answered.
EOF
