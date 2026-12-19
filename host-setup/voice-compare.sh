#!/usr/bin/env bash
# voice-compare.sh: compare J.A.R.V.I.S.'s voice nodes from the main box.
#   1. STT: the same clip on the local Speaches and on each voice peer, each with
#      the Whisper model that node uses (median of 3 warm runs).
#   2. TTS: the same lines from every voice, timed, saved for listening:
#      Piper (local), Chatterbox q4 on the local CPU (if running), and Chatterbox
#      fp16 + Kokoro on each peer.
#   3. The peers' GPU memory (needs `ssh <peer>` without a prompt; skipped otherwise).
#
# Changes:  writes the A/B clips to $AB_DIR (default ~/voice-ab); nothing else.
# Run on the main box:  bash ~/projects/LAI/host-setup/voice-compare.sh [peer-host ...]
#   default peer: mark-victus.tail2503b4.ts.net

set -uo pipefail

PEERS=("$@")
[[ ${#PEERS[@]} -eq 0 ]] && PEERS=(mark-victus.tail2503b4.ts.net)
LOCAL_MODEL="Systran/faster-distil-whisper-medium.en"      # jarvis voice.LOCAL_STT_MODEL
PEER_MODEL="${PEER_MODEL:-deepdml/faster-whisper-large-v3-turbo-ct2}"
KOKORO="speaches-ai/Kokoro-82M-v1.0-ONNX"
AB_DIR="${AB_DIR:-$HOME/voice-ab}"
RUNS=3
STT_TEXT="All systems are online, sir. The swarm has finished its review, and three tasks are waiting for your approval before they merge."
LINES=(
  "Good evening, sir. All systems are online, and the swarm is idle."
  "I've reviewed the pull request. Two tests fail, both in the scheduler, and I'd suggest we not merge it yet."
  "Victus is handling my voice now, which frees the desktop for rather more important work."
)

mkdir -p "$AB_DIR"
clip="$(mktemp --suffix=.mp3)"
out="$(mktemp)"
trap 'rm -f "$clip" "$out"' EXIT

json_input() { printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g'; }

# speak <url> <json body> <dest> -> prints "<seconds> <http code>"
# curl prints http_code 000 itself when it can't connect.
speak() {
  curl -sS -o "$3" -w '%{time_total} %{http_code}' "$1/v1/audio/speech" \
    -H 'Content-Type: application/json' -d "$2" 2>/dev/null
}
body_of() { [[ -s "$1" ]] && head -c 200 "$1"; }

echo "== making the STT clip with the local Piper (:8003)"
read -r _ code < <(speak http://127.0.0.1:8003 \
  "{\"model\":\"tts-1\",\"voice\":\"jarvis\",\"input\":\"$(json_input "$STT_TEXT")\",\"response_format\":\"mp3\"}" "$clip")
if [[ "$code" != 200 ]]; then
  echo "FAIL: Piper answered HTTP $code: $(head -c 300 "$clip")" >&2
  exit 1
fi

transcribe() {  # url model -> "<seconds> <http code>", body in $out
  curl -sS -o "$out" -w '%{time_total} %{http_code}' "$1/v1/audio/transcriptions" \
    -F "file=@$clip" --form-string "model=$2" --form-string language=en 2>/dev/null
}

stt() {  # label url model
  local label="$1" url="$2" model="$3" times=() t code
  read -r t code < <(transcribe "$url" "$model")  # warm-up; pays any model load
  if [[ "$code" != 200 ]]; then
    echo "   $label: HTTP $code: $(body_of "$out")"
    return
  fi
  for _ in $(seq "$RUNS"); do
    read -r t code < <(transcribe "$url" "$model")
    times+=("$t")
  done
  local median
  median="$(printf '%s\n' "${times[@]}" | sort -n | sed -n "$(( (RUNS + 1) / 2 ))p")"
  echo "   $label (${model##*/}): median ${median} s (runs: ${times[*]})"
  echo "     text: $(head -c 300 "$out")"
}

echo "== STT, warm, $RUNS runs each (peer times include the tailnet round trip)"
stt "local CPU" http://127.0.0.1:8001 "$LOCAL_MODEL"
for host in "${PEERS[@]}"; do
  stt "${host%%.*}" "https://$host:8001" "$PEER_MODEL"
done

# tts <label> <url> <engine> <voice> <ext>: every line, timed, saved as <label>-<n>.<ext>
tts() {
  local label="$1" url="$2" engine="$3" voice="$4" ext="$5" i=0 line body t code
  for line in "${LINES[@]}"; do
    i=$((i + 1))
    case "$engine" in
      piper)      body="{\"model\":\"tts-1\",\"voice\":\"$voice\",\"input\":\"$(json_input "$line")\",\"response_format\":\"mp3\"}" ;;
      chatterbox) body="{\"model\":\"chatterbox-turbo\",\"voice\":\"$voice\",\"input\":\"$(json_input "$line")\",\"response_format\":\"wav\"}" ;;
      kokoro)     body="{\"model\":\"$KOKORO\",\"voice\":\"$voice\",\"input\":\"$(json_input "$line")\",\"response_format\":\"mp3\"}" ;;
    esac
    [[ $i -eq 1 ]] && speak "$url" "$body" /dev/null >/dev/null  # warm-up
    read -r t code < <(speak "$url" "$body" "$AB_DIR/$label-$i.$ext")
    if [[ "$code" != 200 ]]; then
      echo "   $label: HTTP $code on line $i: $(body_of "$AB_DIR/$label-$i.$ext")"
      rm -f "$AB_DIR/$label-$i.$ext"
      return
    fi
    printf '   %-24s line %d: %6.2f s\n' "$label" "$i" "$t"
  done
}

echo "== TTS, same ${#LINES[@]} lines from each voice (first call per voice is a warm-up)"
tts piper-local http://127.0.0.1:8003 piper jarvis mp3
if curl -fsS -m 3 http://127.0.0.1:8004/health >/dev/null 2>&1; then
  tts chatterbox-cpu-q4-local http://127.0.0.1:8004 chatterbox jarvis wav
else
  echo "   (local Chatterbox :8004 not running; skipped)"
fi
for host in "${PEERS[@]}"; do
  short="${host%%.*}"
  tts "chatterbox-gpu-$short" "https://$host:8004" chatterbox jarvis wav
  tts "kokoro-$short" "https://$host:8001" kokoro bm_george mp3
done
echo "   clips: $AB_DIR  (e.g. xdg-open $AB_DIR, or play them in order with ffplay -autoexit)"

echo "== peer GPU memory"
for host in "${PEERS[@]}"; do
  short="${host%%.*}"
  if ssh -o BatchMode=yes -o ConnectTimeout=5 "$short" true 2>/dev/null; then
    ssh "$short" 'nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader;
                  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader' | sed "s/^/   $short: /"
  else
    echo "   $short: skipped (ssh needs interactive auth). Run: ssh $short nvidia-smi"
  fi
done
