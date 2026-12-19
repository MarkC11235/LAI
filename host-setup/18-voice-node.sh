#!/usr/bin/env bash
# 18-voice-node.sh: make this machine (mark-Victus) J.A.R.V.I.S.'s first-choice
# voice node: Speaches (Whisper large-v3-turbo + Kokoro) and Chatterbox Turbo fp16
# on CUDA, plus Piper, on the same loopback ports as the main box, published to
# the tailnet over HTTPS.
#
# Run ON the voice node (not the main box), from its LAI checkout:
#   bash ~/projects/LAI/host-setup/18-voice-node.sh
#
# Changes:  downloads the two Piper J.A.R.V.I.S. voices into tts/voices/ (gitignored)
#           if missing; builds lai-jarvis-chatterbox:onnx-cuda; starts
#           compose.voice-node.yaml (project `lai-voice`); pulls Whisper
#           large-v3-turbo + Kokoro into its volume; adds `tailscale serve
#           --https=8001|8003|8004` rules (tailnet-only, never funnel).
# Why:      better, faster voice for J.A.R.V.I.S. without the main box's CPU. The
#           main box tries this node first (Settings.voice_peers) and falls back to
#           its own containers.
# Undo:     docker compose -f ~/projects/LAI/compose.voice-node.yaml down
#           tailscale serve --https=8001 off; tailscale serve --https=8003 off;
#           tailscale serve --https=8004 off
# Needs:    Docker + compose plugin, NVIDIA driver, NVIDIA Container Toolkit, Tailscale
#           (host-setup/03-install-tailscale.sh), `tailscale set --operator=$USER`, and
#           tts/voices/jarvis_ref.wav copied from the main box (the Chatterbox voice).
#
# Safe to re-run (idempotent).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMPOSE_FILE="$REPO_ROOT/compose.voice-node.yaml"
VOICES_DIR="$REPO_ROOT/tts/voices"
LASO_URL="https://huggingface.co/datasets/Laso244/jarvis-piper-checkpoints/resolve/main/onnx"
JGKAWELL_URL="https://huggingface.co/jgkawell/jarvis/resolve/main/en/en_GB/jarvis/high"
STT_MODEL="deepdml/faster-whisper-large-v3-turbo-ct2"
KOKORO_MODEL="speaches-ai/Kokoro-82M-v1.0-ONNX"
PORTS=(8001 8003 8004)
compose=(docker compose -f "$COMPOSE_FILE")

[[ $# -eq 0 ]] || { echo "usage: $0   (no arguments; Chatterbox is always on)" >&2; exit 2; }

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
if [[ ! -s "$VOICES_DIR/jarvis_ref.wav" ]]; then
  echo "FATAL: Chatterbox needs tts/voices/jarvis_ref.wav, which is only on the main box." >&2
  echo "  From the main box:  scp ~/projects/LAI/tts/voices/jarvis_ref.wav $(hostname):projects/LAI/tts/voices/" >&2
  exit 1
fi
if systemctl --user is-active --quiet llama-swap 2>/dev/null; then
  echo "WARN: llama-swap is running here. This node is voice-only now: an LLM loaded on this"
  echo "      card would not fit beside the voice stack. Stop it with:"
  echo "      systemctl --user disable --now llama-swap"
fi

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

echo "== building Chatterbox (CUDA) and starting the voice stack"
"${compose[@]}" build jarvis-chatterbox
# --remove-orphans: an earlier run may have started Chatterbox under its old profile.
"${compose[@]}" up -d --remove-orphans

wait_http() {  # name url tries container
  local name="$1" url="$2" tries="$3"
  for _ in $(seq 1 "$tries"); do
    if curl -fsS -m 3 "$url" >/dev/null 2>&1; then
      echo "   $name ready"
      return 0
    fi
    sleep 2
  done
  echo "FAIL: $name did not answer at $url. Recent logs:" >&2
  docker logs --tail 40 "$4" >&2 || true
  exit 1
}
echo "== waiting for Speaches and Piper"
wait_http "Speaches" "http://127.0.0.1:8001/health" 150 speaches
wait_http "Piper" "http://127.0.0.1:8003/v1/models" 45 jarvis-tts

# Before waiting on Chatterbox, so a Chatterbox problem can't leave Whisper uninstalled.
echo "== installing Speaches models (Whisper turbo is ~1.6 GB the first time)"
for model in "$STT_MODEL" "$KOKORO_MODEL"; do
  reply="$(curl -sS -m 1800 -w ' HTTP %{http_code}' -X POST "http://127.0.0.1:8001/v1/models/$model")"
  case "$reply" in
    *" HTTP 200"|*" HTTP 201") echo "   $model: installed" ;;
    *) echo "FAIL: Speaches would not install $model: $reply" >&2; exit 1 ;;
  esac
done

echo "== waiting for Chatterbox (first start downloads ~2.1 GB of weights)"
wait_http "Chatterbox" "http://127.0.0.1:8004/health" 600 jarvis-chatterbox
cb_health="$(curl -fsS http://127.0.0.1:8004/health)"
echo "   chatterbox: $cb_health"
if ! grep -q '"backend":"onnxruntime-cuda"' <<<"${cb_health// /}"; then
  echo "WARN: Chatterbox is not on CUDA. Check: docker logs jarvis-chatterbox | grep -i cuda"
fi

echo "== verifying the containers publish on loopback only"
# Ask Docker what each container publishes, rather than listing every socket on the
# port: `tailscale serve` itself listens on the tailnet address (tailscale0), which
# is the intended, tailnet-only exposure.
for container in speaches jarvis-tts jarvis-chatterbox; do
  published="$(docker port "$container" 8000/tcp 2>/dev/null || true)"
  if [[ -z "$published" ]] || grep -qvE '^(127\.0\.0\.1|\[::1\]):' <<<"$published"; then
    echo "FAIL: $container publishes on a non-loopback address: ${published:-nothing}." >&2
    echo "      Stopping the voice stack." >&2
    "${compose[@]}" stop >/dev/null
    exit 1
  fi
  echo "   $container: $published"
done

echo "== smoke test: Chatterbox speaks, Whisper turbo transcribes it back"
tmp_wav="$(mktemp --suffix=.wav)"
headers="$(mktemp)"
trap 'rm -f "$tmp_wav" "$headers"' EXIT
LINE="All systems are online, sir. Shall I begin the review?"
say() {
  curl -fsS -D "$headers" -o "$tmp_wav" -w '%{time_total}' http://127.0.0.1:8004/v1/audio/speech \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"chatterbox-turbo\",\"voice\":\"jarvis\",\"input\":\"$LINE\",\"response_format\":\"wav\"}"
}
say >/dev/null  # warm-up: the first call pays CUDA/cuDNN initialisation
tts_s="$(say)"
quality="$(grep -i '^x-tts-quality:' "$headers" | tr -d '\r' | awk '{print $2}')"
echo "   Chatterbox: ${tts_s} s, $(stat -c %s "$tmp_wav") bytes, quality=${quality:-ok}"
transcribe() {
  curl -fsS -m 120 http://127.0.0.1:8001/v1/audio/transcriptions \
    -F "file=@$tmp_wav" --form-string "model=$STT_MODEL" --form-string language=en
}
transcribe >/dev/null  # warm-up
start=$(date +%s.%N)
transcript="$(transcribe)"
end=$(date +%s.%N)
echo "   transcript: $transcript"
echo "   warm STT (turbo): $(awk "BEGIN {printf \"%.2f\", $end - $start}") s"

echo "== GPU memory with the whole voice stack loaded"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true

echo "== publishing to the tailnet (HTTPS, tailnet-only)"
ts=(tailscale)
if ! tailscale serve status >/dev/null 2>&1; then
  ts=(sudo tailscale)
fi
for port in "${PORTS[@]}"; do
  "${ts[@]}" serve --bg --https="$port" "http://127.0.0.1:$port"
done
"${ts[@]}" serve status

cat <<EOF

== OK. On the main box:
  bash ~/projects/LAI/host-setup/voice-compare.sh     # timings + A/B clips to listen to
  systemctl --user restart lai-jarvis                 # rereads Settings.voice_peers
Each STT reply's "node" field and each TTS reply's X-Voice-Node header says which
node answered.
EOF
