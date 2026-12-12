#!/usr/bin/env bash
# 12-setup-jarvis-chatterbox.sh: build a clean ~12s dry J.A.R.V.I.S. reference
# WAV from Hugging Face (`lucasjin/jarvis_voice`) into gitignored
# `tts/voices/jarvis_ref.wav`, then build & start the loopback-only
# Chatterbox Turbo CPU container on 127.0.0.1:8004 (0 GB GPU VRAM).
#
# Undo:  docker compose -f ~/projects/LAI/compose.yaml --profile chatterbox stop jarvis-chatterbox
# Run:   bash ~/projects/LAI/host-setup/12-setup-jarvis-chatterbox.sh
# Safe to re-run (idempotent; keeps an existing tts/voices/jarvis_ref.wav unless --rebuild-ref).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VOICES_DIR="$REPO_ROOT/tts/voices"
REF_WAV="$VOICES_DIR/jarvis_ref.wav"
COMPOSE_FILE="$REPO_ROOT/compose.yaml"
SECRET_FILE="$HOME/.config/lai/open-webui.secret"
DATASET_ZIP_URL="https://huggingface.co/datasets/lucasjin/jarvis_voice/resolve/main/drive-download-20240711T090211Z-001-jarvis.zip"

REBUILD_REF=false
for arg in "$@"; do
  case "$arg" in
    --rebuild-ref) REBUILD_REF=true ;;
    *)
      echo "Unknown flag: $arg (supported: --rebuild-ref)" >&2
      exit 2
      ;;
  esac
done

mkdir -p "$VOICES_DIR"

if [[ ! -s "$REF_WAV" ]] || [[ "$REBUILD_REF" == true ]]; then
  echo "== building clean reference clip ($REF_WAV) from lucasjin/jarvis_voice"
  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "$tmp_dir"' EXIT
  zip_path="$tmp_dir/jarvis_voice.zip"
  curl -fL --progress-bar "$DATASET_ZIP_URL" -o "$zip_path"

  python3 - "$zip_path" "$REF_WAV" <<'PY'
import io
import math
import re
import struct
import sys
import wave
import zipfile

zip_path, out_wav = sys.argv[1], sys.argv[2]
SFX_RE = re.compile(r"(beep|alarm|charge|charging|fx|sound|click|hum|ring|tone|alert|chime|boot|power_down)", re.I)

candidates = []
with zipfile.ZipFile(zip_path) as zf:
    for info in zf.infolist():
        name = info.filename
        if not name.lower().endswith(".wav") or "__MACOSX" in name:
            continue
        base = name.rsplit("/", 1)[-1]
        if SFX_RE.search(base):
            continue
        raw = zf.read(info)
        try:
            with wave.open(io.BytesIO(raw), "rb") as w:
                ch, sw, sr, nframes = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
                if sw != 2 or nframes == 0:
                    continue
                dur = nframes / sr
                if not (2.2 <= dur <= 7.0):
                    continue
                pcm = w.readframes(nframes)
        except wave.Error:
            continue

        # Convert stereo to mono if needed and score speech energy (avoid near-silence or clipped files)
        samples = struct.unpack(f"<{len(pcm)//2}h", pcm)
        if ch == 2:
            samples = tuple((samples[i] + samples[i + 1]) // 2 for i in range(0, len(samples) - 1, 2))
        elif ch != 1:
            continue

        rms = math.sqrt(sum(s * s for s in samples) / max(1, len(samples))) / 32768.0
        peak = max(abs(s) for s in samples) / 32768.0
        if rms < 0.03 or peak > 0.99:
            continue
        candidates.append((sr, dur, rms, base, samples))

if not candidates:
    raise SystemExit("FATAL: no suitable dry speech WAV clips found in dataset archive")

# Pick the most common sample rate and select clean 3-6s spoken clips totaling ~11-13s
sr_counts = {}
for sr, *_ in candidates:
    sr_counts[sr] = sr_counts.get(sr, 0) + 1
best_sr = max(sr_counts, key=sr_counts.get)
pool = [c for c in candidates if c[0] == best_sr]
# Prefer steady conversational length (~3.5-5s) and clear RMS
pool.sort(key=lambda c: (abs(c[1] - 4.2), -c[2]))

selected = []
total_dur = 0.0
gap_samples = (0,) * int(best_sr * 0.25)
out_samples = []
for sr, dur, rms, base, samples in pool:
    if total_dur + dur > 14.0 and total_dur >= 9.5:
        break
    selected.append((base, dur))
    if out_samples:
        out_samples.extend(gap_samples)
    out_samples.extend(samples)
    total_dur += dur
    if total_dur >= 11.5:
        break

with wave.open(out_wav, "wb") as out:
    out.setnchannels(1)
    out.setsampwidth(2)
    out.setframerate(best_sr)
    out.writeframes(struct.pack(f"<{len(out_samples)}h", *out_samples))

print(f"== wrote {out_wav} ({total_dur:.1f}s @ {best_sr} Hz mono) from:")
for base, dur in selected:
    print(f"   - {base} ({dur:.1f}s)")
PY
else
  echo "== keeping existing reference clip: $REF_WAV (pass --rebuild-ref to regenerate)"
fi

if [[ ! -f "$SECRET_FILE" ]]; then
  echo "FATAL: missing $SECRET_FILE; run host-setup/06-migrate-to-compose.sh first" >&2
  exit 1
fi
export WEBUI_SECRET_KEY
WEBUI_SECRET_KEY="$(<"$SECRET_FILE")"

echo "== building & starting jarvis-chatterbox (127.0.0.1:8004, CPU 0 GB VRAM)"
docker compose -f "$COMPOSE_FILE" --profile chatterbox up -d --build jarvis-chatterbox

echo "== waiting for http://127.0.0.1:8004/health (first start downloads Chatterbox Turbo weights)"
ready=false
for _ in $(seq 1 120); do
  if curl -fsS -m 3 http://127.0.0.1:8004/health 2>/dev/null | grep -q '"ok":true'; then
    ready=true
    break
  fi
  sleep 3
done
if [[ "$ready" != true ]]; then
  echo "FAIL: jarvis-chatterbox did not become ready on 127.0.0.1:8004. Recent logs:" >&2
  docker logs --tail 40 jarvis-chatterbox >&2 || true
  exit 1
fi

echo "== verifying loopback-only bind on port 8004"
listeners="$(ss -tlnH 'sport = :8004')"
echo "$listeners"
local_addrs="$(awk '{print $4}' <<<"$listeners")"
if [[ -z "$local_addrs" ]] || grep -qvE '^(127\.0\.0\.1|\[::1\]):' <<<"$local_addrs"; then
  echo "FAIL: port 8004 is exposed on a non-loopback interface! Stopping jarvis-chatterbox." >&2
  docker compose -f "$COMPOSE_FILE" --profile chatterbox stop jarvis-chatterbox >/dev/null
  exit 1
fi

echo "== smoke-testing Chatterbox Turbo CPU synthesis & timing"
tmp_wav="$(mktemp --suffix=.wav)"
trap 'rm -f "$tmp_wav"' EXIT
t_start="$(date +%s.%N)"
curl -fsS -X POST http://127.0.0.1:8004/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"chatterbox-turbo","voice":"jarvis","input":"All systems are online and operating at peak efficiency, sir."}' \
  -o "$tmp_wav"
t_end="$(date +%s.%N)"
bytes="$(stat -c %s "$tmp_wav")"
elapsed="$(python3 -c "print(f'{float(${t_end}) - float(${t_start}):.2f}')")"
if [[ "$bytes" -lt 4000 ]]; then
  echo "FAIL: synthesized WAV unexpectedly small (${bytes} bytes)" >&2
  exit 1
fi
echo "== OK: synthesized ${bytes} bytes in ${elapsed}s on 127.0.0.1:8004"
echo
echo "Switch to it inside J.A.R.V.I.S. HUD -> Settings -> TTS Voice:"
echo "  J.A.R.V.I.S. Chatterbox Turbo (CPU Clone · :8004)"
