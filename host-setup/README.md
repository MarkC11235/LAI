# host-setup/

Scripts here are written by the agent (inside the container) for **you** to
review and run on the **host**. The agent can't run anything on the host itself.

Convention:

- One script per change, numbered: `01-install-xpu-smi.sh`, `02-...`.
- Header comment says what it changes, why, and how to undo it.
- `set -euo pipefail`, idempotent where possible, no `curl | bash`.
- Anything that needs root uses `sudo` on the specific lines, not the whole script.

After running one: `ai-box snapshot` so HARDWARE.md reflects the new state,
then tell the agent what happened (paste output if it failed).

## Flash-Next Strata trial

Run from the LAI checkout on **marks-desktop** as the normal user. The build
needs Python with venv support, CMake, Ninja, oneAPI compiler and MKL (tested
with 2026.2). The two setup scripts leave the proxy and GPU workloads alone.

```bash
bash host-setup/13-install-strata.sh &&
bash host-setup/14-prepare-strata-model.sh &&
python3 host-setup/strata-trial.py gen
```

1. Script 13 builds the pinned SYCL source under `~/strata/4f07a6b182`
   with four build jobs (override with `JOBS`). It verifies the local archive,
   fetching the same source from GitHub only when absent. Pip installs
   Strata's pinned dependencies into a private environment.
2. Script 14 reads the existing four UD-IQ4_XS shards on the model SSD.
   It verifies and copies the 786 MiB prepared draft and generates a 1.4 GiB
   compatibility pack in `~/models/strata/flash-next-iq4-xs`. It downloads
   no weights. Both scripts use the AI box's backing folder
   `~/.local/share/ai-box/home/.local/share/lai/strata-trial`. If it moved,
   export `STRATA_TRIAL` pointing to the folder with `source.tar.gz` and
   `draft/rt/`. Keep the existing draft until setup succeeds.
3. The Python helper generates a standalone config, model JSON, baseline
   launcher and OpenCode file under `~/.local/state/lai/strata-trial/`.
   It uses a two-model registry without remote peers. The LDR warning
   about its usual Qwen4 model is expected in this limited registry.
   Production configuration and the installed OpenCode file are untouched.

Use the [isolated trial procedure](../docs/operations.md#isolated-strata-trial)
during a quiet window. To undo, stop the trial and retire just the three
trial-specific directories above. Keep the original GGUFs.

## DeepSeek V4.1 Flash 1214 trial

Run from the shared LAI checkout. The workstation bundle lives in
`.lai-local/ds1214`. With the bundle prepared and the download finished,
run `python3 host-setup/deepseek-trial.py verify`. Use `check` for a
file-size and metadata preflight without loading the model.

For a rebuild, the host downloader `python3 host-setup/15-download-deepseek.py --download`
resumes the 360.49 GiB transfer and verifies files before renaming them.
Run `bash host-setup/16-prepare-deepseek.sh` once the tokenizer and config
are present. It uses git, CMake, g++, the system Level Zero loader and the
workstation's Python 3.14 LDR packages (torch, numpy, sympy, transformers,
safetensors). It builds xe-serve af54ae12c441, checks the kernel archive,
generates the matching 1214 metadata and saves an offline size manifest.
The trial links the weights into the bundle, leaving the SSD files unchanged.

The isolated test uses port 18241 on loopback, both B70s, 32K context,
DSpark 5, 1536 MiB VRAM reserve and 20 GiB of host cache. It requires an
idle production proxy on 9090, at least 36 GiB available RAM and two idle
GPUs. It stops its own server on completion, production activity or low
memory. See `server.log` and `result.json` in the bundle. A failed startup
may leave a previous result in place. No registry or default changes.

## 17. Isolated Mistral 5 Nano trial

Use the original four Mistral safetensors shards, params.json, index and
tekken.json in `~/models/mistral-5-nano`. Run from LAI on Linux with oneAPI
2026.2, CMake 3.24+, Git, curl and dpkg-deb. The build fetches pinned
NemoChonkXe2 source and checksum-verified Intel compiler packages into
`.lai-local`. It compiles the server ahead of time for BMG-G31. No system
package installation, Docker, service changes or further weight downloads.

For the two B70s use the full-VRAM variant.

```bash
host-setup/17-mistral-nano.sh build-full
host-setup/17-mistral-nano.sh check-full
host-setup/17-mistral-nano.sh verify-full
```

The build keeps the pinned stock source intact and applies
`host-setup/nemo-full-vram.patch` in a separate local clone. Changes to that
clone must match the patch. The engine streams 32 packed experts at a time
into GPU memory. The buffer is released after the transfer. Every layer,
including MTP, must fit. Insufficient GPU capacity fails startup without
switching to the stock pinned store. The offline planner simulates 31/32
GiB and estimates a different buffer size. Actual server allocations are in
the log. Use the same commands without the `-full` suffix to select stock.
Stock failed on first inference here and leaves very little available RAM.

`check-full` reads sizes and runs the planner without loading weights onto
the cards. `verify-full` runs a single client against a two-slot server on
localhost port 18252 (stock 18251). Leave llama-swap up, with no models
loaded or active agents. The initial checks require 12 GiB available host
RAM (52 GiB stock) and two Xe GPUs using at most 3 GiB each. The trial
stops if available memory falls below 3 GiB or the proxy becomes busy or
unavailable. It stops its own server on exit.

Runs use a 32768-token context, text only, low reasoning, 1 GB KV pool,
0.25 GB prefix cache and no host session swapping. See
`.lai-local/mistral-5-nano/full/` or `stock/` for server.log, memory.json
and result.json. Copy reports before reruns. A failed startup may leave a
previous result.json. Code samples are parsed without executing generated
Python. The separate coding smoke check evaluates a restricted arithmetic
expression against test cases. See [measurements](../docs/findings.md).

### Mistral context and concurrency benchmarks

Run `build-full` first to build the pinned server and its matching
`nemo_tokenize` utility. Leave the proxy running and idle as for
`verify-full`. Each of these runs starts and stops its own server.

```bash
host-setup/17-mistral-nano.sh bench-full --case context --sessions 2 --kv 1
host-setup/17-mistral-nano.sh bench-full --case compare --sessions 2 --kv 2
host-setup/17-mistral-nano.sh bench-full --case compare --sessions 2 --kv 1
host-setup/17-mistral-nano.sh bench-full --case parallel --sessions 16 --kv 1
```

The benchmark requests a 131072-token context, a shared FP8 KV pool in
decimal GB and the indicated number of scheduler slots. Slot count includes
all clients. The effective pool can be smaller than the requested budget.
Check the server's reported pages (64 tokens each) before planning concurrent
long prompts. Keep the 31 GB per-card budget and leave memory for the display.
If a port is still in use, choose an unused local port with
`NEMO_TRIAL_PORT=18263` before the command.

- `context` retrieves three codes at approximately 10%, 50% and 90% of five
  inventory prompts. It follows each retrieval with a 512-token coding
  request in the same history. The matching tokenizer sizes the prompts
  with room left for the response. Use the server's actual prompt counts.
- `compare` repeats the 32K and 128K cases with the same inputs,
  inserts an unrelated 64K conversation and then revisits the 128K prompt.
- `parallel` synchronizes 1, 2, 4, 8, 12 and 16 clients up to the slot
  limit. Two short-prompt waves measure throughput on capped code generation.
  A third wave checks a different release code per client in ~4K tokens.
  No generated code runs, and no OpenCode or JARVIS workers are created.

Each timestamped directory under `.lai-local/mistral-5-nano/` contains
server.log, memory.json and incremental result.json when requests succeed.
Inspect correctness fields, finish reasons and expected row count alongside
the process exit status. Timing includes local HTTP and streaming. Prefix
cache hits in direct requests may differ from agent sessions that modify
earlier messages or tool definitions. See [measured results](../docs/mistral-nano-benchmarks.md).

## 18. Voice node (run on mark-Victus)

Makes Victus J.A.R.V.I.S.'s voice node: Whisper large-v3-turbo, Kokoro and
Chatterbox fp16 on its GPU, plus Piper. Needs Docker, the NVIDIA driver, the
NVIDIA Container Toolkit and Tailscale on Victus, and the Chatterbox reference
voice copied over from the main box:

```bash
scp ~/projects/LAI/tts/voices/jarvis_ref.wav mark-victus:projects/LAI/tts/voices/   # on the main box
bash host-setup/18-voice-node.sh                                                   # on Victus
bash host-setup/voice-compare.sh                                                   # back on the main box
```

Paste back both scripts' output so the timings and GPU memory can go into
`docs/findings.md`. `voice-compare.sh` also saves the same lines from every voice
to `~/voice-ab/` for listening. Then restart `lai-jarvis` on the main box.
Details: [operations: voice node](../docs/operations.md#voice-node-mark-victus).
