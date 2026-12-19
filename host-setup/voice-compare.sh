#!/usr/bin/env bash
# voice-compare.sh: time Whisper STT on the local Speaches and on each voice
# peer with the same clip, then check Kokoro on the peers and their VRAM.
#
# Changes:  nothing (reads only; writes a temp clip that it deletes).
# Run on the main box:  bash ~/projects/LAI/host-setup/voice-compare.sh [peer-host ...]
#   default peer: mark-victus.tail2503b4.ts.net
# The peer's VRAM line needs `ssh <peer>` to work; it is skipped otherwise.

set -uo pipefail

PEERS=("$@")
[[ ${#PEERS[@]} -eq 0 ]] && PEERS=(mark-victus.tail2503b4.ts.net)
MODEL="Systran/faster-distil-whisper-medium.en"
KOKORO="speaches-ai/Kokoro-82M-v1.0-ONNX"
TEXT="All systems are online, sir. The swarm has finished its review, and three tasks are waiting for your approval before they merge."
RUNS=3

clip="$(mktemp --suffix=.mp3)"
trap 'rm -f "$clip"' EXIT

echo "== making the clip with the local Piper (:8003)"
code=$(curl -sS -o "$clip" -w '%{http_code}' http://127.0.0.1:8003/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"tts-1\",\"voice\":\"jarvis\",\"input\":\"$TEXT\",\"response_format\":\"mp3\"}")
if [[ "$code" != 200 ]]; then
  echo "FAIL: Piper answered HTTP $code: $(head -c 300 "$clip")" >&2
  exit 1
fi
echo "   $(stat -c %s "$clip") bytes"

transcribe() {  # url -> prints "<seconds> <http code>", body to $out
  curl -sS -o "$out" -w '%{time_total} %{http_code}' "$1/v1/audio/transcriptions" \
    -F "file=@$clip" --form-string "model=$MODEL" --form-string language=en
}

stt() {  # label url
  local label="$1" url="$2" times=() t code
  out="$(mktemp)"
  read -r t code < <(transcribe "$url")  # warm-up; pays any model load
  if [[ "$code" != 200 ]]; then
    echo "   $label: HTTP $code: $(head -c 300 "$out")"
    rm -f "$out"
    return
  fi
  for _ in $(seq "$RUNS"); do
    read -r t code < <(transcribe "$url")
    times+=("$t")
  done
  local sorted median
  sorted="$(printf '%s\n' "${times[@]}" | sort -n | tr '\n' ' ')"
  median="$(printf '%s\n' "${times[@]}" | sort -n | sed -n "$(( (RUNS + 1) / 2 ))p")"
  echo "   $label: median ${median} s (runs: ${sorted% })"
  echo "     text: $(head -c 300 "$out")"
  rm -f "$out"
}

echo "== STT, warm, $RUNS runs each (peer times include the tailnet round trip)"
stt "local CPU  " http://127.0.0.1:8001
for host in "${PEERS[@]}"; do
  stt "$host" "https://$host:8001"
done

echo "== Kokoro on each peer, then its GPU memory"
for host in "${PEERS[@]}"; do
  body="$(mktemp)"
  read -r t code < <(curl -sS -o "$body" -w '%{time_total} %{http_code}' "https://$host:8001/v1/audio/speech" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"$KOKORO\",\"voice\":\"bm_george\",\"input\":\"Kokoro check, sir.\",\"response_format\":\"mp3\"}")
  if [[ "$code" == 200 ]]; then
    echo "   $host: Kokoro OK, ${t} s, $(stat -c %s "$body") bytes"
  else
    echo "   $host: Kokoro HTTP $code: $(head -c 300 "$body")"
  fi
  rm -f "$body"
  short="${host%%.*}"
  if ssh -o BatchMode=yes -o ConnectTimeout=5 "$short" true 2>/dev/null; then
    ssh "$short" 'nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader;
                  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader' | sed 's/^/   /'
  else
    echo "   (skipped VRAM: ssh $short needs interactive auth; run it by hand)"
  fi
done
