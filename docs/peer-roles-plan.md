# Plan: dedicated roles for mark-HP and mark-Victus

Status: **plan only, nothing implemented** (written 2026-12-19). Both peers
showed `down` in `lai ls` from aibox-lai when this was written. The container
can't reach the tailnet, so that doesn't prove the machines were off.

## Why change what the peers do

Today the peers are overflow coding workers. The mission scheduler tries
SYCL1, then VICTUS, then HP (`jarvis/server/missions.py`). When a dual-card
model is loaded, it sends automatic agents to the peers first
(`avoid_local_gpu`). As swarm workers they add little:

| | Decode per stream | Prefill, long agent prompt |
|---|---|---|
| Mistral 5 Nano, dual B70, 16 sessions | ~30 t/s (~490 t/s total) | B70 class |
| Qwen4-35B on one B70 (`qwen4-35b-c1`) | 78 t/s | ~2,000 t/s at 32K |
| `victus/qwen4-35b` | 30 t/s | 556 t/s at 20K |
| `hp/qwen4-35b` (2-bit) | 38 t/s | 787 t/s at 20K |

(docs/findings.md: "Remote CUDA peer nodes" and "First proxied chat
benchmarks"; the Nano row is its registry description, not a findings row.)

Two peers add about 12% to the swarm's total decode. On a 30K-token agent
turn they wait 40–55 s for the first token. They're more useful taking work
off the desktop that competes with the swarm:

- **SYCL0 holds a 29 GB model just for session titles:**
  `small_model="qwen4-35b-c0"` in `models.py`.
- **The desktop CPU does voice:** Speaches (Whisper + Kokoro, 8 threads) and
  Chatterbox TTS run on it.
- **Desktop RAM is tight:** GLM was deferred on 2026-12-18 with swap full.
  Agents' tests and builds compete for the same CPU and RAM.

## Target roles

| Node | Role | Why this node |
|---|---|---|
| **mark-HP** (RTX 2060S 8 GB, 14 GiB RAM, 5700G, desktop) | Always-loaded helper LLM. Not a voice backup (decided 2026-12-19) | Always on and wired. 8 GB holds a 9B (5.2 GB) with room left over |
| **mark-Victus** (RTX 4050 6 GB, 30 GiB RAM, 6 cores, laptop) | Voice only on the GPU (decided 2026-12-19), then the test and build runner on its CPU | 30 GiB RAM suits builds and Playwright. Voice models fit in 6 GB; a 9B helper and voice together don't (5.2 + ~1.5 GB > 5.6 GB usable) |

This swaps the first suggestion in chat (helper on Victus). Victus can't hold
the helper and voice together, and HP's RAM is too small for test runs.

Both nodes leave the automatic worker pool except as a last resort (Phase 4).

## Phase 0: preconditions

1. Both peers up, and `lai smoke` passing on each node itself (compute-nodes
   plan, Part A).
2. Find out whether Victus is on Wi-Fi or wired. That affects voice latency
   and the cost of moving worktrees around.
3. Baseline on the desktop, recorded in `docs/findings.md`:
   - How long a session-title request takes on `qwen4-35b-c0`, and how often
     SYCL0 swaps between `qwen4-35b-c0` and `nanbeige43-3b-c0`.
   - Speaches STT latency at `distil-medium.en` int8 (config claims ~0.4 s)
     and Chatterbox time to first audio.
   - CPU and RAM peak while a mission's review checks run
     (`worktree_check_commands`). This decides whether Phase 3 is worth it.

## Phase 1: helper LLM on HP

**Goal:** short, latency-sensitive calls go to a model that is always loaded
and never competes with the swarm.

1. **Registry (`hosts/mark-HP.py`).** Add a helper entry that shares
   `qwen35-9b`'s weights, with thinking off, e.g. id `qwen35-9b-fast`:
   - `request_params={"chat_template_kwargs": {"enable_thinking": False}}`.
     Check the template key against the GGUF's chat template first.
   - Keep it loaded with a long `ttl`. A ttl means never-unload only if
     llama-swap accepts that value: check before relying on it.
   - Keep the existing `qwen35-9b` routing key unchanged. The new id is an
     addition.
2. **Measure on HP:** first token and total time for a title-sized and a
   debrief-sized prompt, direct and through the main proxy. Record them in
   findings.
3. **opencode `small_model`.** Choose one of:
   - **a)** `small_model="hp/qwen35-9b-fast"`. `lai check` already warns
     (`client_defaults_enabled`): if HP is off, opencode can't start a session.
   - **b)** A local small model instead: `nanbeige43-3b-c0` (9 GB on SYCL0).
     This frees most of SYCL0 without depending on HP. It shares SYCL0's
     co-residency set with `qwen4-35b-c0`, so check what else expects c0 to be
     loaded.
   - Recommendation: try **b** first, since it needs no peer. Use **a** only if
     the 3B's titles are poor.
4. **J.A.R.V.I.S. helper setting.** Add a `helper_model` user setting
   (default empty = today's behaviour) in `jarvis/server/config.py`. In
   `watcher._summarize_with_warm_model`, use the helper when its peer is
   online, else keep the current warm-default-model path. Then check other
   short calls (thread titles in `chat.py`, mission triage) and move the ones
   that fit.
5. **Tests:** unit tests for the fallback order (helper online, helper
   offline, neither). Finish with `pytest && ruff check .`

## Phase 2: voice on Victus (deployed 2026-12-19)

**Goal:** faster STT/TTS, a bigger Whisper if it's free, and 8 CPU threads back
on the desktop.

Decided 2026-12-19: **voice first on Victus**, then **voice-only** (below), and
**no HP backup**: Victus, then the desktop's own containers.

Built:
- `Settings.voice_peers` in `models.py`, with a `lai check` warning for a URL
  that isn't tailnet HTTPS.
- `jarvis/server/voice.py`: ordered endpoints per service with failover on
  connection errors, timeouts and 502/503/504, plus a 60 s cooldown for a failed
  node. STT replies carry `node`, TTS replies `X-Voice-Node`.
- `compose.voice-node.yaml` and `host-setup/18-voice-node.sh` for Victus.
- `hosts/mark-Victus.py`: ~1.1 GB reserved for Speaches (`CUDA0: 4.45`, measured),
  `qwen4-35b` at 32k, other models `enabled=False`. Superseded by voice-only.

Done: 0.40 s STT over the tailnet vs 1.76 s on the desktop CPU, 1,130 MiB VRAM
(docs/findings.md).

**Better voice (decided 2026-12-19): Victus is voice-only.** Chatterbox fp16 on
the GPU and Victus's Qwen4 can't share 5.6 GB, so Victus left `Settings.peers`
(no LLM routes, no `VICTUS` mission target) and `voice_peers` became its own
name → URL map. Built:
- Chatterbox CUDA image (`ORT_PACKAGE` build arg, `CHATTERBOX_PROVIDER=cuda`),
  LM and decoder at fp16, speech encoder at fp32 on the CPU at startup; `_run`
  casts between fp16 and fp32 files.
- Whisper large-v3-turbo on Victus. The local fallback always uses its own
  distil-medium.en (`voice.LOCAL_STT_MODEL`), so failing over never pulls a
  GPU-sized model onto the CPU.
- `host-setup/voice-compare.sh` saves the same lines from every voice to
  `~/voice-ab/` for an A/B listen.

Still to do:
1. Rerun script 18 on Victus (after copying `jarvis_ref.wav`), then
   `voice-compare.sh`. Record GPU memory with the whole stack, Chatterbox
   fp16 timings and STT turbo timings.
2. Listen to `~/voice-ab/`; if Chatterbox fp16 wins, make it the HUD voice
   (Settings → Voice) and consider it the default `tts_engine`.
3. Stop llama-swap on Victus. Restart `lai-jarvis`, run `lai gen && lai restart`
   on the main box, and confirm a HUD push-to-talk reports `node: victus`.
4. Show voice-node health in `lai stack status` and the Architecture map (not
   built yet).

## Phase 3: test and build runner on Victus (design spike first)

**Goal:** move agents' review checks off the desktop. Do this only if Phase 0
shows the checks compete with the swarm.

- **Shape:** the reviewer ships the worktree (rsync or `git bundle` over
  Tailscale SSH) to Victus. It runs the project's check commands in a
  throwaway container and returns the exit codes and output. The existing
  `worktree_check_commands` keep defining what runs.
- **Security:** agents write code that this would execute on Victus. Use a
  container with no network by default and no host secrets, as a dedicated
  user. Decide this before writing code.
- **Fallback:** run the check locally as today when Victus is unreachable.
- **Deliverable of the spike:** a short design note plus a measured
  round-trip overhead for one real project, then a go/no-go.

## Phase 4: scheduler changes

1. Add a setting that removes a target from automatic scheduling, e.g.
   `agent_targets_mode: {"HP": "off", "VICTUS": "overflow"}`. Here
   "overflow" means only `low` complexity tasks, and only when no local
   target is idle. `target_tiers` already exists for tier overrides; this is
   separate.
2. **Watch out:** with a dual-card model loaded (Flash-Next, Mistral 5 Nano),
   `avoid_local_gpu` currently makes the peers the *only* automatic workers
   besides J.A.R.V.I.S.'s own model. Turning them off means those tasks queue
   instead. Decide whether that's acceptable, or whether the dual-card swarm
   engine should take them (its 16 sessions are the better worker anyway).
3. Tests for `select_target_for_task` with each mode, with and without
   `avoid_local_gpu`.

## Deferred

- **Embeddings / reranker** on a peer for Local Deep Research and future code
  search or swarm memory. Little uses this yet.
- **Reviewer from a different model family** on a peer.
- **Faster coding-worker engines** (Strata CUDA, larger `-ub`) only matter if
  the peers stay coding workers. See the chat notes in `TODO.md`.

## Done when

- Each phase's measurements are in `docs/findings.md`, with before and after.
- SYCL0 is free for swarm sessions most of the time (Phase 1).
- Voice and debriefs keep working when a peer is off (fallbacks tested).
- `pytest && ruff check .` pass. Schema fields are documented in
  `lai/schema.py`, and commands in `docs/operations.md`.
