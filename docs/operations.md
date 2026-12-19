# Operations

Daily use, changing models, benchmarking, and troubleshooting. Setup from
scratch is in [setup.md](setup.md); the evidence behind the rules here is in
[findings.md](findings.md).

## Rules that keep this working

1. **`models.py` is the only place a model is defined.** The proxy and client
   configs are generated from it, so a routing key cannot drift between them.
2. **Never edit `gen/` or the installed `opencode.json`.** The next `lai gen`
   overwrites both. Client settings belong in `Settings.opencode_extra`.
3. **`lai smoke` before a client uses a new or changed model.** Every rung
   except the last has passed on configurations that then failed in real use.
4. **A `lai check` failure is a prior injury.** Each rule is something that
   already cost time on this machine. Override with `lai gen --force` only after
   re-measuring.
5. **Nothing hardcodes a backend port.** llama-swap assigns them.

## Ports

| Port | Service | Notes |
|---|---|---|
| **9090** | llama-swap | The only inference URL any client uses |
| 10001+ | backends | Assigned per start by llama-swap (`${PORT}`) |
| **8888** | SearXNG (Docker) | 8888 rather than 8080, which stays free |
| **5000** | Local Deep Research UI | Pinned to `127.0.0.1` in `ldr.env` |
| **3100** | J.A.R.V.I.S. HUD (`lai jarvis`) | Primary desktop & phone PWA chat, voice, dual-GPU telemetry, OpenCode orchestrator |
| **3000** | Open WebUI (Docker Compose) | Backup chat + vision + voice PWA; loopback-only |
| **8001** | Speaches (Docker Compose) | CPU AVX-512 Whisper STT + Kokoro TTS (0 GB GPU VRAM) |
| **8003** | `jarvis-tts` (Docker Compose) | Piper CPU J.A.R.V.I.S. TTS (`tts/config/voice_to_speaker.yaml`) |
| **8004** | `jarvis-chatterbox` (Compose profile `chatterbox`) | Chatterbox Turbo CPU zero-shot J.A.R.V.I.S. clone (`tts/voices/jarvis_ref.wav`, 0 GB VRAM) |
| **8002** | `mcpo` (host venv) | Bridges local MCP tools (`gen/mcpo.json`) to Open WebUI |
| **4096** | OpenCode server | Remote coding agent (`lai opencode` / hotkey toggle) |
| 8080 | *kept free* | Default port for `lai run` |

All loopback-only. llama-swap has no authentication; do not bind it to
`0.0.0.0` or expose it with a tunnel (see [remote access](#remote-access)).

## After a boot

llama-swap runs under `systemd --user` with lingering, so it is already up.
Models load on first request, not at boot.

```bash
lai status
docker start searxng                               # if it didn't autostart
curl -s http://127.0.0.1:8888/healthz              # instant health check (no external search)
bin/ldr                                            # only when doing research
```

## Commands

| Command | Does | Notes |
|---|---|---|
| `lai ls` | Every registered model: per-request context, VRAM, card, weights present, state | Also prints which models can co-reside |
| `lai status` | Proxy health, how it was started, what is loaded | Exit status 1 when down |
| `lai ps` | Loaded models only | |
| `lai check` | Validate the registry and the host | `FAIL` blocks `gen`; `NOTE` is advisory |
| `lai gen` | Write `gen/*`, install `opencode.json` | Only writes files whose content changed; backs up a differing `opencode.json` |
| `lai gen --dry-run` | Unified diff of what `gen` would change | Review before a restart |
| `lai gen --no-opencode` | Generate without touching the opencode config | |
| `lai up` / `down` / `restart` | Proxy lifecycle | Uses the systemd unit when installed; `down` warns about orphaned `llama-server` processes |
| `lai service` | Install and enable the systemd `--user` unit | Then `sudo loginctl enable-linger $USER` |
| `lai load <id>` | Load a model now | Waits up to `health_timeout_s` |
| `lai unload [id]` | Free VRAM now, instead of after the idle TTL | Always before `llama-bench` |
| `lai logs [-f]` | Proxy and backend output | |
| `lai bench <id>` | Live synthetic chat benchmark | Loads the model. See [profiles](#benchmarking) |
| `lai bench history` / `lai bench compare <a> <b>` | Read saved results | Offline |
| `lai smoke <id> [--timeout S]` | Acceptance ladder | Raise `--timeout` for CPU-offloaded models |
| `lai env` | Run the environment wrapper with `--version` | Fails → no llama.cpp model can start |
| `lai run <id> [--port P]` | Run one model's generated command in the foreground | Bypasses the proxy; errors reach the terminal |
| `lai ui` | Print the llama-swap web UI URL | |
| `lai jarvis` | Start the J.A.R.V.I.S. HUD server (`127.0.0.1:3100`) or Electron shell (`--desktop`, `--desktop-toggle`) | Supports `--install-service`, `--toggle`, `--show-secret`, `--reset-secret`; `Super+Alt+J` opens/closes HUD |
| `lai webui` (`lai chat`) | Open Open WebUI in your browser (`127.0.0.1:3000`) | Starts `open-webui` via Compose if down; bound to `Super+Alt+W` |
| `lai ldr` | Start the Local Deep Research web UI on `127.0.0.1:5000` | Wraps `bin/ldr` (checks llama-swap + SearXNG) |
| `lai opencode [dir]` | Start OpenCode web UI on `127.0.0.1:4096` | Managed Basic Auth in `~/.config/lai/opencode.password`; supports `--install-service`, `--toggle` (hotkeys), `--show-password`, `--reset-password`, `--serve`, `--no-auth` |
| `lai mcpo` | Start `mcpo` MCP-to-HTTP bridge on `127.0.0.1:8002` | Reads `gen/mcpo.json`; supports `--install-service`, `--toggle` (hotkeys) |
| `lai stack [status\|up\|down\|restart]` | Full stack view & lifecycle | Manages `llama-swap` + `compose.yaml` (`searxng`, `open-webui`, `speaches`) and probes all loopback services + Tailscale URLs |

In opencode, `/models` switches models; llama-swap follows. Restart opencode
only after `lai gen` adds or removes a model.

## Changing models

### The loop

```bash
$EDITOR models.py
lai check && lai gen --dry-run     # read the diff
lai gen && lai restart
lai smoke <id>
```

### Anatomy of an entry

Fields are documented where they are defined, in `lai/schema.py`. A typical
single-card llama.cpp entry:

```python
Model(
    id="qwen36-moe-c1-mtp",          # routing key everywhere; clients store it
    name="Qwen3.6-35B-A3B Q4_K_XL · SYCL1 · MTP",
    weights="Qwen3.6-35B-A3B-MTP/UD-Q4_K_XL/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
    context=32768,                    # -c; opencode is told context // parallel
    max_output=16384,
    vram_gb=21,                       # checked against the pinned card's size
    device="SYCL1",                   # pinned: may co-reside with a SYCL0 model
    reasoning_field="reasoning_content",
    sampler=QWEN_THINKING_SAMPLER,    # server-side defaults, --temp etc.
    request_params=effort("medium"),  # merged into every request by llama-swap
    extra_args=MTP_ARGS,              # one argv token per list item
)
```

Things that are easy to get wrong:

- **`device`** decides co-residency. Pin a model only if it fits on one card
  (SYCL0 has ~1 GiB less, because it drives the display). `None` means the
  model needs both cards and evicts everything else when it loads.
- **Reasoning effort variants are separate entries** that share weights, so
  switching between them reloads the model. One process with several aliases
  (llama-swap `setParamsByID`) failed under the matrix router with
  `no router found for model`.
- **`extra_args` cannot repeat a flag a field controls** (`--mmproj`, `-c`,
  sampler keys, ...). llama.cpp keeps the last occurrence, so the field would be
  silently ignored; `lai check` rejects it.
- **Chat template arguments go in `request_params`**, not
  `--chat-template-kwargs` on the command line.
- **vLLM entries** put the whole container invocation in `launcher` and must use
  `$MODEL_ID` and `$CONTEXT` for `--served-model-name` and `--max-model-len`, so
  the registry and the server cannot disagree.

### Bringing up a model the stack has never run

`lai check` only knows failures that already happened. For a new architecture or
a model that needs CPU offload, find a working configuration by hand first:

1. **Prefer maturity.** An architecture merged into llama.cpp months ago is a
   safer bet than one merged last week, whatever the benchmarks say.
2. **Count active parameters.** MoE models with few active parameters tolerate
   offloading experts to host RAM; dense models pay for every offloaded layer on
   every token.
3. **Size it:** weights + KV cache + compute buffers against ~31 GB per card or
   ~63 GB for both.
4. **First run small**, with `lai run <id>` (or the command it prints): small
   `context`, `load_mode="none"` if anything lives on the CPU.
5. **Read the load log** for `resolve_fused_ops`. If ops are disabled on SYCL,
   stop: the fallback graph may be untested and crash on first decode.
6. **Tune `cpu_moe_layers` down** until it fails to load, then back off by 2.
7. **Walk `context` up**, trading offloaded layers for context.
8. **Distrust a successful load.** SYCL can satisfy an allocation from host
   memory instead of failing, so a config that loads may be running attention
   over PCIe. Compare throughput against smaller contexts.
9. **Measure on the real workload shape** (long prompts), then `lai smoke`.

## The smoke ladder

Rungs run in order and stop at the first failure.

| Rung | Checks | A failure means |
|---|---|---|
| Registered | The id is in `/v1/models` | Registry not regenerated, or the proxy wasn't restarted |
| Loads and completes | Cold load plus a 50-token answer | Backend died: `lai env`, then `lai run <id>` |
| Context matches | Server `n_ctx` per slot equals opencode's `limit.context` (llama.cpp only) | opencode would compact at the wrong point while the server truncates |
| Tool call | `tool_calls` present with arguments that parse as JSON | Missing: template or tool parser mismatch. Unparseable: KV quantization too aggressive |
| Image input (vision models) | Solid red and solid blue images are each named, and not the other colour | Projector missing, or the client stripped the image |
| ~18k-token prefill | Completes within `--timeout`, prints prefill rate | Hang: collect the printed evidence before killing anything |

The last rung is the reason the ladder exists: it crosses every ubatch boundary
and attention budget that short prompts stay under. On a hang, collect
`xpu-smi dump`, `free -h` and a `gdb` backtrace first. A pegged GPU means a stuck
compute kernel; an idle GPU means the host is blocked on a lock or socket.

For `engine="sd.cpp"` image and video models, `lai smoke <id>` runs a 3-rung
media ladder: registered in `/v1/models`, cold load via
`/upstream/<id>/sdcpp/v1/capabilities`, and either a `256x256` smoke image
(`/v1/images/generations`) or a short async video job
(`/upstream/<id>/sdcpp/v1/vid_gen`).

## Which model

| Model | Use | Notes |
|---|---|---|
| `qwen4-35b-c0-low` | Default J.A.R.V.I.S. voice & chat (`SYCL0`) | 35B-A3B MoE, low reasoning effort for snappy replies (~73 t/s, 128k ctx, vision) |
| `qwen4-35b-c0` | Deeper J.A.R.V.I.S. reasoning (`SYCL0`) | Same weights, full thinking effort; co-resides with `SYCL1` |
| `qwen4-35b-c1` | Default OpenCode coding agent (`SYCL1`) | 35B-A3B MoE, 128k context, vision; co-resides with `SYCL0` J.A.R.V.I.S. |
| `qwen4-35b-c1-low` | Fast/lightweight coding agent (`SYCL1`) | Low reasoning effort on `SYCL1` |
| `nanbeige43-3b-c0` | Ultra-lightweight fallback (`SYCL0`) | Small 3B model for low-VRAM experiments |
| `qwen38-flash-next-*` | Largest model (both cards + host RAM) | 125B-A6B across both cards; evicts `SYCL0` + `SYCL1`; 82 GB cold load |
| `z-image-turbo` | Fast daily-driver image generation (`SYCL1`, `sd.cpp`) | 8-step GGUF via `sd-server`; disabled in `models.py` until built & downloaded |
| `flux1-dev` | Higher-quality image generation (`SYCL1`, `sd.cpp`) | FLUX.1-dev GGUF via `sd-server`; disabled in `models.py` until built & downloaded |
| `wan22-t2v` | Wan 2.2 video generation (`SYCL1`, `sd.cpp`) | Dual-stage A14B via `sd-server` (`/upstream/wan22-t2v/sdcpp/v1/vid_gen`); runs resident on `SYCL1` |
| `hp/qwen35-9b`, `hp/lfm25-24b` | Remote CUDA compute node (`mark-HP`) | Proxied via `llama-swap` `peers:` over Tailscale HTTPS (`:9443`); 3rd concurrent GPU while `SYCL0`/`SYCL1` are busy |

### Adding a compute node (peer)

To add another PC as a remote `llama-swap` peer (see [compute-nodes-plan.md](compute-nodes-plan.md)):

1. Set up the node's own `hosts/<hostname>.py` registry, `lai check && lai gen && lai service`, mask sleep targets, and publish `:9090` over private Tailscale HTTPS (`tailscale serve --bg --https=9443 http://127.0.0.1:9090`).
2. Add a `Peer(...)` entry under `Settings.peers` in `models.py` pointing at the node's Tailscale URL and its `hosts/<hostname>.py` registry.
3. Run `lai check && lai gen --dry-run && lai gen && lai restart`, then `lai smoke <peer>/<model-id>`.

Models on a peer are addressed as `<peer>/<model-id>` (e.g. `hp/qwen35-9b`), and peer reachability appears in `lai ls`, `lai status`, `lai stack status`, and J.A.R.V.I.S. **Systems** (the **Architecture** map shows each node's cards, loaded models, RAM, running agents, and live request traffic).

### Voice node (mark-Victus)

J.A.R.V.I.S. tries STT and TTS on each node in `Settings.voice_peers` (name →
tailnet URL), in order, then on the local containers. Today that's only
`victus`. Victus is voice-only: it is not in `Settings.peers`, so it serves no
LLMs and isn't a mission target. Its RTX 4050 runs:

| Service | Port (loopback, and tailnet HTTPS) | On Victus | Local fallback |
|---|---|---|---|
| Speaches STT | 8001 | Whisper large-v3-turbo, CUDA | distil-medium.en, CPU |
| Speaches Kokoro | 8001 | CUDA | CPU |
| Piper | 8003 | CPU | CPU |
| Chatterbox Turbo | 8004 | fp16, CUDA | q4, CPU (profile `chatterbox`) |

1. On Victus: `bash host-setup/18-voice-node.sh`. It needs
   `tts/voices/jarvis_ref.wav` copied from the main box first. It builds the
   CUDA Chatterbox image, starts `compose.voice-node.yaml`, runs a Chatterbox →
   Whisper round trip, prints GPU memory, and adds the `tailscale serve` rules.
   Stop Victus's llama-swap (`systemctl --user disable --now llama-swap`): an
   LLM wouldn't fit beside the voice stack.
2. On the main box: `bash host-setup/voice-compare.sh`. It prints STT medians
   per node and TTS timings for every voice, saves the same lines from each
   voice to `~/voice-ab/` for listening, and reads the peer's GPU memory.
3. Restart `lai-jarvis` so it rereads the registry. Pick the voice in HUD
   Settings → Voice. Each `/api/voice/stt` reply has `node` and `model` fields,
   and each `/api/voice/tts` reply an `X-Voice-Node` header (`victus` or `local`).

**In the HUD:** a voice node shows as its own machine, labelled with its
`hosts/` registry name (mark-Victus). It appears in the title bar dots, Systems →
Machines and the Architecture map, with Speaches, Piper and Chatterbox each
marked up or down. J.A.R.V.I.S. probes each service directly every telemetry
refresh; the map draws the link from J.A.R.V.I.S., since llama-swap isn't involved.

**Failover:** a connection failure, a timeout or a 502/503/504 moves on to the
next node. A failed node is skipped for 60 s, so a sleeping laptop adds at most
one 3 s connect timeout a minute, not one per request. Any other HTTP error
comes back as is. The STT model in Settings applies to voice nodes; the local
fallback always uses distil-medium.en (`voice.LOCAL_STT_MODEL`), which its
container preloads. Keep the main box's `compose.yaml` voice containers
running: they're the last fallback.

## Benchmarking

Use a quiet workstation with enough available RAM and VRAM. Registry benchmarks
load the requested model through llama-swap and leave it subject to its normal
TTL. A different resident model or unverifiable idle slots block the run.
This check does not reserve the GPUs against clients connecting later.

```bash
lai bench qwen4-35b-c1
lai bench qwen38-flash-next --profile agent --runs 1
lai bench history
lai bench compare <earlier-run-id> <later-run-id>
```

| Profile | Work per run |
|---|---|
| `quick` (default) | Approximately 4K prompt tokens and up to 512 generated tokens |
| `agent` | Quick plus 32K and a changed final instruction on the same prefix. Once per profile, assemble a mock tool call, replay its result and test a generated arithmetic expression without executing arbitrary code. |
| `full` | Agent plus a near-128K request and a disconnect followed by a fresh request. Optionally use `--switch-to <other-id>` to unload the primary, try another local llama.cpp model, unload it and replay conversation history on the primary. |

There are three measured repetitions by default after one short warmup.
Unsupported context sizes are skipped. Allow room for output at the context
limit. Tokenization varies by server, so check actual counts. The prompt uses
seeded color words and a changing tag to limit reuse across samples.
Temperature is zero. The default requests `enable_thinking=false` through
`chat_template_kwargs`. Use `--thinking default` to omit this extension.
A server can ignore or override request settings. The socket timeout is
`--timeout 900` seconds. A failed switch can leave the second model resident.

For a standalone local server, pass its exact model ID and loopback HTTP
root, without `/v1`. Start and stop the server separately. This path sends
no credentials and does not query llama-swap or manage other processes.

```bash
lai bench candidate --url http://127.0.0.1:18080 --context 131072 --revision "engine build, quant, draft settings"
```

Reports under `~/.local/share/lai/bench/` belong to the current home directory
(the AI box and host may have different homes). Versioned JSON contains
measurements, settings and check outcomes. Prompts and answers stay in memory.
Load time measures a nonresident llama.cpp backend reaching upstream health,
with no attempt to flush filesystem caches. TTFT includes reasoning or tool
output. Elapsed seconds end at the final SSE marker. Rates are tokens/s.
Prefill uses server timings for evaluated tokens. Decode falls back to a
stream estimate when possible. Missing values show as `-`. Inspect actual
output lengths and cache hits before interpreting median elapsed changes.
Peak memory samples every half second cover the whole machine, with RAM
based on MemAvailable and Intel xe VRAM keyed by PCI address when accessible.
Short spikes can be missed. Compare reports from similar background loads.

### Standalone llama.cpp microbenchmarks

Free the cards first, then run `llama-bench` through oneAPI:

```bash
lai unload
source /opt/intel/oneapi/setvars.sh
ZES_ENABLE_SYSMAN=1 ~/llama.cpp/build-new/bin/llama-bench \
  -m ~/models/<path>.gguf -ngl 99 -sm layer -dev SYCL1 \
  -ub 4096 -b 8192 -p 4096 -n 128 -r 3 -o md
```

- **Measure the prompt length you will serve.** `pp512` is one ubatch and says
  nothing about an 18k-token agent prompt; it once made `-sm tensor` look 53%
  faster on a configuration that then hung on every long prompt.
- `-dev SYCL0/SYCL1` (slash) combines both cards in one run; a comma sweeps them
  as separate runs. `-mg` conflicts with `-dev` naming a single device.
- `llama-cli` on current builds rejects `-no-cnv`; use `llama-completion` for
  one-shot runs.
- For vLLM, time a fixed prompt against the backend with a warm prefix, and
  confirm the reported prompt token count before trusting a number: an empty
  prompt variable and cold prefill leaking into the timed request both produced
  bad measurements. llama-swap's UI shows no speed for vLLM backends (it reads
  llama.cpp's `timings` field); use the container's `/metrics`.

Record results with build number and flags in [findings.md](findings.md).

## Rebuilding llama.cpp

Build into a new directory so the working build remains a rollback, and recover
the existing flags rather than guessing them:

```bash
cd ~/llama.cpp
grep -E 'GGML_SYCL|CMAKE_BUILD_TYPE|CMAKE_C(XX)?_COMPILER' build-new/CMakeCache.txt
git pull
conda deactivate 2>/dev/null || true
source /opt/intel/oneapi/setvars.sh
cmake -B build-next <flags from the cache>
cmake --build build-next --config Release -j "$(nproc)" \
  --target llama-server llama-bench llama-cli llama-completion llama-mtmd-cli
```

Then point `Settings.llama_server` at `build-next`, and regression-test:

```bash
lai check                # also re-reads the build number for architecture minimums
lai gen && lai env && lai restart
lai smoke qwen36-moe-c1-mtp
lai smoke <each model you use>
```

Rollback is one line in `models.py`.

## Updating the vLLM image

The launcher pins the image by digest because the MTP patches target that
build. To move to a newer image: pull it, change the digest in `models.py`,
re-check that the patches still apply (the startup log shows a populated
`speculative_config=`), and re-measure acceptance rate and decode speed. The
first start after any engine-config change pays the full `torch.compile`
(~52 s) once.

## Remote access

Keep every service on loopback (`127.0.0.1`). For phone and remote access over
private Tailscale HTTPS (`tailscale serve`, never `funnel`)—covering Open WebUI
chat PWA, remote OpenCode (host or `ai-box`), Local Deep Research, and the
llama-swap UI—see [remote-access.md](remote-access.md).

For plain terminal access from a laptop, you can also SSH/mosh over Tailscale
and run opencode on the desktop inside tmux, keeping the single generated
`opencode.json` valid. Suspend on the desktop ends everything.

## Troubleshooting

### Backends

| Symptom | Cause | Fix |
|---|---|---|
| `upstream command exited prematurely` | Backend died before logging anything | `lai env`, then `lai run <id>` |
| `lai env` prints nothing or exits 127 | Wrapper broken: oneAPI path, or `setvars.sh` failing | Fix `Settings.oneapi_setvars`; run the wrapper by hand |
| `libsvml.so: cannot open shared object file` | oneAPI not sourced | Start through `gen/llama-env.sh`; by hand, `source /opt/intel/oneapi/setvars.sh` |
| Works in one terminal, fails in a fresh one | A launcher relied on the parent shell's environment | Always retest launchers from a new terminal |
| Answers fluently but it's the wrong model | Routing key mismatch | `curl -s localhost:9090/v1/models`; keys come from `models.py` only |
| Loads, then segfaults on first decode | Ops disabled on SYCL for this architecture | `grep -i resolve_fused_ops` in the load log; newer build or different model |
| Segfault at load | `-sm row` | `split_mode="layer"` (`lai check` blocks row) |
| Model larger than VRAM hangs at load | `-sm tensor` disables memory auto-fit | `split_mode="layer"` |
| `UR_RESULT_ERROR_OUT_OF_RESOURCES` at warmup | Out of VRAM in the first matrix multiply | Raise `cpu_moe_layers`, or lower `ubatch`/`context` |
| `UR_RESULT_ERROR_DEVICE_LOST` on qwen4exp | `ubatch` above 2048 | `ubatch=2048` (`lai check` enforces it) |
| Throughput ~0.1 t/s with offloaded weights | mmap paging weights from disk | `load_mode="none"` (not for qwen4exp; see findings) |
| Loads at a context that shouldn't fit, then crawls | SYCL satisfied the allocation from host memory | Treat as not fitting; lower `context` |
| Host OOM on load | Weights in host RAM exceed 64 GB | Lower `context`, then `kv_type="q8_0"`, then offload less |
| VRAM still held after `lai down` | Orphaned `llama-server` | `pkill -x llama-server` |
| `lai unload`/`ps` return 404 | llama-swap endpoint moved | Check the installed release's API |

### vLLM backend

| Symptom | Cause | Fix |
|---|---|---|
| Dies in `ze_fd_manager` | `/dev/dri` passed as a device but not bind-mounted | Launcher needs both `--device /dev/dri` and `-v /dev/dri:/dev/dri:ro` |
| Name conflict on start | Previous container survived a SIGKILL | Launcher removes it; by hand, `docker rm -f vllm-qwen38-vllm` |
| Works at half the expected speed | GPTQ integer kernel not selected | Startup log must show `XPUwNa16LinearKernel for AutoGPTQLinearMethod` |
| Tool calls left in `content` | Wrong tool parser | `--tool-call-parser qwen3_coder` (Qwen3.8 emits XML calls) |
| Reasoning-only turns render blank in opencode | Wrong reasoning field | `reasoning_field="reasoning"` for vLLM |
| `speculative_config=None` in the log | MTP patches not applied | Check `vendor/vllm-xpu-mtp/` and `B70_MTP_BF16_DRAFT=1` |
| Every start takes ~90 s | No compile cache mount | `~/.cache/vllm-xpu` mounted at `/cache` with `VLLM_CACHE_ROOT=/cache` |

### Clients

| Symptom | Cause | Fix |
|---|---|---|
| opencode compacts too early, or the server truncates | `limit.context` ≠ server `n_ctx` per slot | Generated as `context // parallel`; `lai smoke` rung 3 verifies |
| Tool calls appear as text in `reasoning_content` | Chat template not parsing | `--jinja` (always generated); check build age |
| `tool_calls` present, arguments not JSON | 4-bit KV cache | `kv_type="q8_0"` or f16 (`lai check` blocks q4) |
| Blank responses, server looks idle | Output only in the reasoning field | Set `reasoning_field`; check raw JSON with curl |
| Model says it cannot see images | opencode stripped the image | Registry `vision=True` generates the undocumented `modalities` block |
| Requests go to `undefined/chat/completions` | `baseURL` outside `options` | Generated correctly; don't hand-edit |
| Everything queues, web UI unresponsive | One wedged request holds the only slot (`parallel=1`) | Unload the model; find the stuck client |
| Session titles slow the first reply | `small_model` shares the one slot with the real request | Point `small_model` at a model on the other card |
| MCP tools missing | `mcp-searxng` not at the path in `models.py`, or opencode not restarted | `opencode mcp list`; `opencode mcp debug searxng` |

Search and research failures are covered in
[deep-research.md](deep-research.md#failure-modes).

### Environment

| Symptom | Cause | Fix |
|---|---|---|
| Build fails inexplicably | conda shadowing system libraries | Build from a shell with `conda deactivate` |
| `clinfo` empty, `sudo clinfo` works | Render group not in the session | Log out and back in |
| Nothing printed after `newgrp` | The subshell swallowed the pasted line | Run commands separately |
| `check_tensor_dims: tensor 'token_embd.weight' not found` | A vocab test fixture, not a model | Download real weights |
| Log shows no progress | `| tee` block-buffers | Use llama-server's `--log-file` |
| Memory slower than rated | XMP reset to 4800 MT/s after a CMOS clear | Re-enable XMP; check `dmidecode -t 17` |

## Where things live

```
~/projects/lai/                      this repository
  gen/llama-swap.yaml                proxy config (generated)
  gen/llama-env.sh                   environment wrapper for every llama-server (generated)
  gen/vllm-<id>.sh                   container launchers (generated)
  gen/opencode.json                  copy of what was installed (generated)
  gen/mcpo.json                      mcpo MCP bridge config (generated)
  gen/llama-swap.{pid,log}           only when started without systemd
  compose.yaml                       SearXNG, Open WebUI, and Speaches (loopback-only)
  ldr-data/  .venv-ldr/  .venv-mcpo/  searxng/    companion state (not committed)
~/.config/lai/                       local secrets (chmod 600, out of git)
~/.config/opencode/opencode.json     installed by `lai gen`
~/.config/opencode/AGENTS.md         personal model instructions (not managed)
~/.config/systemd/user/llama-swap.service   installed by `lai service`
~/.local/state/llama-swap/activity.db       llama-swap activity store
~/.cache/vllm-xpu/                   vLLM compile cache
~/models/                            weights
~/llama.cpp/build-new/bin/           llama-server, llama-bench, llama-cli
~/bin/llama-swap, ~/bin/lai          binaries on PATH
```

## Flash-Next on Strata

The desktop registry includes `qwen38-flash-next-strata` alongside
`qwen38-flash-next` (llama.cpp). Strata uses both B70s, text and tools,
FP16 KV and serial MTP depth 4. Use the llama.cpp ID for images.
Switching back requires a reload. Existing client defaults stay unchanged.

After [host setup](../host-setup/README.md#flash-next-strata-trial), stop
the trial proxy and check that production clients are idle. Run on the host:

```bash
bin/lai check && bin/lai gen && bin/lai restart && bin/lai smoke qwen38-flash-next-strata
```

After smoke passes, select the Strata ID in JARVIS or
`llamacpp/qwen38-flash-next-strata` in a fresh OpenCode session.
To withdraw the route, remove the `QWEN38_FLASH_NEXT_STRATA,` line from
the desktop `MODELS` list (keep its definition for the trial),
then regenerate and restart during an idle window.

## Isolated Strata trial

Run [host setup 13 and 14](../host-setup/README.md#flash-next-strata-trial)
first. Use the dedicated helper from the checkout. Its `gen` command writes
only the trial directory. Leave `LAI_REGISTRY` unset for this procedure.

| Command | Effect |
|---|---|
| `python3 host-setup/strata-trial.py check` | Check only the trial registry and prerequisites |
| `python3 host-setup/strata-trial.py gen` | Generate private artifacts without installing a client config |
| `python3 host-setup/strata-trial.py serve` | Run llama-swap in the foreground on 127.0.0.1 port 19090 |
| `python3 host-setup/strata-trial.py verify` | Exercise baseline → Strata → baseline and unload the last model on success |
| `python3 host-setup/strata-trial.py smoke qwen38-flash-next-strata` | Run the acceptance ladder against the test proxy |
| `python3 host-setup/strata-trial.py bench qwen38-flash-next-strata --profile agent` | Benchmark the candidate through the test proxy |
| `python3 host-setup/strata-trial.py unload qwen38-flash-next-strata` | Release the idle candidate on the test proxy |

Pause JARVIS, OpenCode and other GPU clients for the whole trial. The host
proxy on 9090 must be reachable with no models loaded. The helper checks
this at startup and before test workloads. The two proxies cannot reserve
GPUs against each other. Check that 19090 and backend ports starting at
19101 are free. Use the same llama-swap version as production (tested v249).

Start `serve` in one terminal and run `verify` in a second. Verification
uses a short synthetic history, validates the responding ID, health and
context, then exercises streamed tool arguments, arithmetic and cancellation
recovery. It can take several minutes. Start with the trial proxy empty.
The candidate serves text only and occupies both B70s. Its context limit is
131072 with 32768 resident KV cells. The trial client endpoint is
`http://127.0.0.1:19090/v1`. The baseline ID is `qwen38-flash-next`.

Stop the foreground trial with Ctrl-C, including after a failed check.
Confirm the children have exited and GPU memory is free before resuming
production traffic. There is no production restart or default change.

## DeepSeek on xe-serve

The optional text and tools route `deepseek-v41-flash-1214` uses both B70s,
a 28 GiB host cache, DSpark 5 and NVMe offload. It runs alone under
llama-swap. Selecting it evicts other local models. Qwen defaults stay unchanged.

After [host preparation](../host-setup/README.md#deepseek-v41-flash-1214-trial),
wait for the desktop proxy to be idle. From the host checkout run

```bash
python3 host-setup/deepseek-trial.py check &&
  bin/lai check && bin/lai gen && bin/lai restart &&
  bin/lai smoke deepseek-v41-flash-1214
```

Select `deepseek-v41-flash-1214` in JARVIS or
`llamacpp/deepseek-v41-flash-1214` in a new OpenCode session. The smoke test
compares the upstream model ID and effective context with the registry.
The engine writes its own expert profiles under
`.lai-local/ds1214/deepseek-v41-flash-1214.xeh1.s{0,1}`. Keep profiles separate
when switching between drafting enabled and disabled. The 10-minute idle
timeout lets the engine release memory. The standalone trial's memory
watchdog only runs in the trial. Check available RAM before using the route
alongside memory-heavy applications.

To withdraw this route, remove the `DEEPSEEK_FLASH_1214,` entry in
`MODELS`, regenerate and restart during an idle window.

### Isolated DeepSeek trial

From the LAI checkout, run `python3 host-setup/deepseek-trial.py check` to
check the prepared bundle and download. With production idle, use
`python3 host-setup/deepseek-trial.py verify` for model identity, streaming
chat, tool use and coding. See [host setup](../host-setup/README.md#deepseek-v41-flash-1214-trial)
for prerequisites, limits and logs.

## Mistral 5 Nano on NemoChonkXe2

`mistral-5-nano` (engine `nemo`) runs NemoChonkXe2 with the full-VRAM patch:
every expert on both B70s, text and tools, MTP, 16 sessions that each get the
full 128K context and share one KV pool. It runs alone under llama-swap, so
selecting it evicts other local models. Defaults stay unchanged.

Build and check it with `host-setup/17-mistral-nano.sh build-full` and
`check-full`. With production idle, run on the host:

```bash
host-setup/17-mistral-nano.sh check-full &&
  bin/lai check && bin/lai gen && bin/lai restart &&
  bin/lai smoke mistral-5-nano
```

The smoke test compares the served model ID and `max_model_len` with the
registry. In OpenCode use `llamacpp/mistral-5-nano`.

**Several agents at once.** J.A.R.V.I.S. puts one mission task per session on
a target whose model is a `nemo` model, up to its `parallel` (16); other
targets keep one task each. The model uses both cards, so it is the `ALL`
target: choose it for `ALL` under Settings → Models, then give tasks the target
`all` (automatic placement leaves `ALL` out because it evicts his model).
Long prompts that arrive together are read one after another, so agents that
start together wait for each other's first prefill.

To withdraw the route, remove `MISTRAL_5_NANO,` from `MODELS`, regenerate and
restart during an idle window.

### Isolated Mistral trial

`host-setup/17-mistral-nano.sh verify-full` runs the smoke checks on a private
port while production is idle. `bench-full --case context|compare|parallel|agents`
runs the workloads in `host-setup/nano_bench.py`; `agents` starts 4, 8 and 16
coding agents together (`--agent-ctx 8192|16384|32768`, `--sessions`, `--kv`).
`NEMO_VRAM_GB` (default 31) and `NEMO_PREFIX_GB` (default 0.25) override the
per-card budget and prefix cache. Reports go to
`.lai-local/mistral-5-nano/<case>-*/` with the server command in `memory.json`.
The trial stops if the production proxy loads a model.

## Desktop health and recovery

Run these on the desktop. AI Box can have different loopback listeners.

- `bin/lai-health` reports local services and exits nonzero for a failed proxy,
  JARVIS API, registry loading, HUD page or linked JS/CSS check. The optional
  `/api/health?registry=true` probe returns a boolean without listing models.
  It cannot verify the browser login or JavaScript execution.
- `bin/lai-recover --jarvis --apply` restarts only the HUD server even when
  HTTP checks pass. Use after updating Python schema fields so the running
  process can load the updated registry. Refresh the browser afterward.
- `bin/lai-recover` previews a JARVIS restart if a HUD check fails.
  Add `--apply` to restart `lai-jarvis.service` and recheck. The proxy stays up.
- `bin/lai-recover --full` previews a managed stack restart. Add `--apply`
  to cycle llama-swap, restart and bring up default Compose services, restart
  locally installed lai-mcpo and lai-opencode units and restart lai-jarvis.
  This can interrupt sessions. If a model is loaded or proxy state is unknown,
  the command stops unless you explicitly add `--allow-interruption`.
  Recovery checks readiness for approximately two minutes. The desktop OS,
  Electron window, optional Compose profiles and standalone LDR are outside its scope.

If checks pass, open http://127.0.0.1:3100/ or run `bin/lai jarvis --desktop`.
Inspect the user unit with `systemctl --user status lai-jarvis --no-pager`.

### AI-readable diagnostic bundles (`lai diag`)

`bin/lai diag` collects a single read-only snapshot (services, peers, RAM/VRAM
by PCI address, registry drift and `lai check` findings, `llama-swap` log tail,
`journalctl --user` tails for down units, known-error hints, and recent events
from `~/.local/state/lai/events.jsonl`):

```bash
bin/lai diag                      # Markdown summary (last 2h of events)
bin/lai diag --json --save        # JSON to stdout + saved timestamped file
bin/lai diag --failures --since 1d
```

Secrets (Bearer tokens, `hf_...`, `sk-...`, `api_key=...`, `password=...`) are
redacted before writing or printing, and prompt contents are never logged.

### Investigate stalled missions

Run `bin/lai-agent-report` on the desktop under the JARVIS user. Set
`LAI_JARVIS_DB` if the service uses a custom database. This read-only snapshot
groups tasks by temporary mission number. The last five columns flag a
session ID, matching coding record, stored error, wait reason, and literal
`Completed.` summary. A flag is 1 when present. Record age is not a worker
heartbeat. See [supervision investigation](jarvis-stalls.md).

### Agent supervision

See [the rollout checklist](jarvis-supervision-implementation.md). After the
JARVIS-only restart, the Agents panel shows watcher health and per-session
progress. **Check now** requests an observation on the next poll. Alerts are
advisory. Check the worker before sending another instruction. Lack of visible
progress can also mean a long tool call or prompt processing.

`bin/lai-agent-report` now appends a wait category inferred from the queued
task's stored reason. On upgraded databases it also prints watch states,
observation age and alert flags. HTTP health alone does not verify agent
progress. The authenticated HUD reads `/api/supervision` and can request
a check with `POST /api/supervision/{sid}/check`.

For one session, run the following on the desktop with its exact OpenCode ID.

```bash
.venv-jarvis/bin/python host-setup/inspect-agent.py ses_EXACT_ID
```

This reads JARVIS ownership and OpenCode observations without starting services
or sending prompts. It prints message metadata, provider error types, tool
counts and indicators for raw DeepSeek markup. Missing diff data is unknown.
A user message alone does not establish why generation stopped.

The inspector compares the recorded provider and model with the installed
LAI config, the worktree's live OpenCode provider catalogue and the proxy's
model list. An unavailable or malformed catalogue yields `unknown`. A listed
model can still fail during generation. If the installed config includes the
model but the live catalogue omits it, check for stale service configuration
or project overrides before retrying.

After two minutes without progress, an idle worker with only user messages
since dispatch triggers an alert and a live catalogue check. The HUD check
button refreshes that check. Busy sessions retain the five-minute threshold.
The report labels watches with a matching task as `task-linked`. A
`mission-only` watch has a mission reference but no matching task. This can
happen after reassignment. Neither label establishes whether a worker is busy.

JARVIS checks the live OpenCode catalogue before creating a coding session
or sending a follow-up with an explicit or tracked model. A confirmed missing
model, missing provider or disconnected provider blocks the send. An unknown
catalogue allows the send for compatibility with older servers.

When the installed config and proxy both list a model missing from live
OpenCode, wait until other OpenCode work is idle. On the desktop run
`systemctl --user restart lai-opencode.service` and repeat the exact session
inspection above. This affects all OpenCode sessions. It does not restart
llama-swap or replay the saved prompts. Check service and project config if
the route is still missing. Before resuming work, verify the worker remains
idle and no assistant turn has arrived.

The report uses `role-reassigned` when a watch has no matching task and
another session owns the same role in the same mission. This label alone
does not authorize closing the old session. JARVIS rechecks cached model
visibility on startup. Use the current mission task's direct coding session
composer for a single follow-up after confirming the route and idle state.

For a stalled, reassigned watch JARVIS checks whether a newer tracked worker
took over the same mission role after the last observed progress. It stops
monitoring the previous attempt only if no task still owns it, the session
is idle with only user messages, no pending questions or approvals, and
OpenCode returns an empty diff. JARVIS records the transition in agent events
and leaves the session and worktree intact.

While OpenCode is busy, the inspector reads Git status in the recorded
project directory and counts commits since the recorded worktree base when
available. Counts describe that checkout and cannot identify the author.
A clean status can coexist with committed work. The tool summary starts at
the latest user prompt. An asterisk marks a reused input and an exclamation
mark marks a tool error. Shell commands can also edit files.

JARVIS warns about a repeated sequence of one to four completed reads or
shell commands with identical inputs and outputs. The detector requires at
least six calls and three cycles. It ignores changes to shell descriptions.
Repeated polling can be intentional. The warning never stops a worker or
sends a prompt.
