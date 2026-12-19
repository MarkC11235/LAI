# TODO

## Dedicated roles for HP and Victus (docs/peer-roles-plan.md)

As coding workers the peers add ~12% to the swarm's decode and are slow on long prompts. Move
them to jobs that take load off the desktop instead.

- [ ] Phase 0: bring both peers up; baseline title latency on `qwen4-35b-c0`, Speaches/Chatterbox
      latency, and desktop CPU/RAM while review checks run.
- [ ] Phase 1: free SYCL0 from session titles (try `nanbeige43-3b-c0` as `small_model` first);
      always-loaded thinking-off helper on HP (`qwen35-9b-fast`); J.A.R.V.I.S. `helper_model`
      setting with fallback for debriefs and other short calls.
- [x] (2026-12-19, code only) Phase 2: J.A.R.V.I.S. voice failover Victus → local
      (`Settings.voice_peers`), `compose.voice-node.yaml`, `host-setup/18-voice-node.sh`.
- [x] (2026-12-19) Voice node live on Victus: 0.40 s STT vs 1.76 s on the desktop CPU; Speaches
      1,130 MiB VRAM, so `CUDA0` is now 4.45 in `hosts/mark-Victus.py`.
- [x] (2026-12-19, code only) Victus voice-only: Chatterbox fp16 + Whisper large-v3-turbo on its GPU;
      Victus out of `Settings.peers`; `voice_peers` is a name → URL map.
- [x] (2026-12-19) Voice stack live on Victus: Chatterbox fp16 on CUDA, Whisper turbo 0.61 s over
      the tailnet vs 1.85 s desktop CPU; 4.2 / 6.1 GB VRAM (docs/findings.md).
- [ ] Listen to `~/voice-ab/` and pick the HUD voice (Settings → Voice).
- [ ] Chatterbox on the GPU is only ~15% faster than q4 on the CPU: try ONNX Runtime IOBinding to keep
      the KV cache on the GPU between tokens.
- [ ] Stop llama-swap on Victus; restart `lai-jarvis`; `lai gen && lai restart`; confirm `node: victus`.
- [x] (2026-12-19) Voice node in the HUD (title bar, Machines, Architecture map).
- [ ] Voice-node health in `lai stack status`.
- [ ] Phase 3: design spike for running review checks on Victus (sandboxing, round-trip cost);
      only if Phase 0 shows checks compete with the swarm.
- [ ] Phase 4: per-target scheduling mode (off / overflow); decide what happens to automatic tasks
      when a dual-card model is loaded and the peers are off.

## Coding agents asking J.A.R.V.I.S. questions

Tool-based questions are handled (docs/jarvis-supervision-plan.md, Phase C).

- [x] (2026-12-16, needs live testing) Agents that ask in plain text and end their turn are still counted as done: add a
      `QUESTION:` marker to `compose_worker_prompt` and detect it on completion.

## J.A.R.V.I.S. shares Flash-Next with his own coding agents

Flash-Next runs `--parallel 1`, so when an agent J.A.R.V.I.S. starts uses his model, his chat turns
queue behind it and he looks stuck "thinking" with an empty trace (seen 2026-12-15, after a swarm
start; he came unstuck overnight once the agent's ~29.5k-token request finished).

- [x] (2026-12-16: slower in total, didn't fix the stall; kept 1 slot, agents borrow the model when he's idle) Measure `--parallel 2` on `qwen38-flash-next` with the same `-c 131072` (two ~65k slots, should
      need no extra VRAM): load fit, long-prefill smoke rung, decode speed with both slots busy.
      Record in `docs/findings.md`, then change `models.py` if it holds up.
- [ ] Decide whether 65k per request is enough for chats and coding sessions; if not, keep agents off
      Flash-Next and route hard tasks to the strongest worker (Victus Q4) instead.

## 3-Node Distributed Inference (`llama.cpp` RPC) & Larger Models

### Usable 3-Node Memory Pool

| Node | Usable GPU VRAM | Usable Host RAM | Notes |
|---|---|---|---|
| `marks-desktop` | 63.0 GiB (2× Arc Pro B70) | ~52–56 GB (of 64 GB DDR5) | ~75 GB/s RAM |
| `mark-HP` | 7.5 GiB (RTX 2060 Super) | ~10–11 GB (of 14 GiB visible) | Ryzen 7 5700G, DDR4 |
| `mark-Victus` | 5.6 GiB (RTX 4050 Laptop) | ~24–25 GB (of 30 GiB visible) | 6-core laptop CPU |
| **Combined** | **~76.1 GiB VRAM** | **~88–92 GB RAM** | **~130 GB** (GPU-only RPC + desktop RAM) · **~165–168 GB** (full VRAM + RAM) |

### Prerequisites

- [ ] Free NVMe space on `/home/mark/models` (only ~99 GB free after downloading the 21.8 GB Qwen4 `Q8_0` engram; need ~120–160 GB free or a secondary drive).
- [ ] Build `llama.cpp` with `-DGGML_RPC=ON` on `marks-desktop`, `mark-HP`, and `mark-Victus`.
- [ ] Run `rpc-server` bound strictly to LAN/Tailscale (`rpc-server` has no built-in auth) and test `--cache` on peers to avoid ~6+ minute cold weight transfers over 1GbE.
- [ ] Keep RPC traffic on wired Ethernet and split by **whole layers** rather than putting only MoE experts in remote RAM (per-layer network round trips kill token speed).

### Candidate Models to Test

- [ ] **DeepSeek-V4-Flash-0731 (`UD-IQ3_XXS`, ~104 GB — 284B total / 13B active)** *(top pick)*
  - SYCL support is already proven on the dual B70s (see [docs/findings.md](docs/findings.md) — `UD-IQ2_XXS` ran ~10 t/s on desktop alone, retired only because 2-bit quality was ~78% and 3-bit didn't fit).
  - Fits in **~76 GiB pooled VRAM + ~40 GB local desktop DDR5** (~130 GB) with **no remote CPU RAM required**.
  - Expected decode: **~7–11 t/s** on wired LAN.
  - Optional step up: **`UD-Q3_K_XL` (~128 GB)** by also exposing ~20 GB of `mark-Victus` RAM via `rpc-server -d CPU -m <MB>` (expected **~4–7 t/s**).
  - `UD-Q4_K_XL` (~155 GB) is borderline on ~165 GB total memory (minimal headroom for KV/OS).

- [ ] **GLM-5.3-Flash 3-bit (`UD-IQ3` / `UD-Q3_K_XL`, ~128–148 GB — 320B total / 18B active)** *(runner-up)*
  - Fits across the full **~165 GB** 3-node VRAM + RAM pool (`marks-desktop` + `mark-Victus` + `mark-HP` RAM).
  - Expected decode: **~3–6 t/s** on wired LAN (heavier 18B active + remote CPU RAM in the loop).
  - Verify SYCL fused-op support (`grep -i resolve_fused_ops` on startup log) before relying on it.
  - `UD-Q4_K_XL` (~186–200 GB) exceeds the 3-node pool.

### Evaluated & Ruled Out (Current Hardware)

- **DeepSeek-V4.1-Flash-1017** (~748–763B total = 552B MoE + ~196B Engram, 8B prefill / 16B active decode):
  - Even 1-bit (`UD-IQ1_S`) is ~233 GB on disk (~123 GB backbone + ~110 GB SSD-streamed Engram) → only ~2–5 t/s at degraded 1-bit quality with full 3-node RAM pooling.
  - 2-bit (`UD-IQ2_XXS`, ~190+ GB backbone) still spills to SSD (<1 t/s). Built for 256–512 GB unified memory.
- **GLM-5.2 flagship** (~744–754B total, **40B active**; note Z.ai did not release a `GLM-5.2-Flash`):
  - Even 1-bit (`UD-IQ1_S`) is ~176–223 GB, and 40B active on CPU offload crawls (~1–2 t/s).

### Hardware Upgrade Alternative

- [ ] Consider upgrading `marks-desktop` from **64 GB → 128 GB DDR5**: delivers more usable RAM than both peer machines combined, at full local DDR5 bandwidth, with zero network latency, zero cold-load transfers, and no dependency on keeping `mark-HP` / `mark-Victus` awake.

## Test: lending J.A.R.V.I.S.'s model to agents (built 2026-12-16, untested)

- [ ] Overnight mission: a third task lands on target `JARVIS` only after 20 min without chat and
      while HP and Victus are busy; Flash-Next is not evicted; his reviews still run.
- [ ] Coming back: a chat waits at most one agent request; no new task is placed on his model.
- [ ] Settings → Models → "Lend J.A.R.V.I.S.'s Model to a Coding Agent" saves and takes effect.
