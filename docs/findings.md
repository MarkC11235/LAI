# Findings

Measurements and failure modes from running this stack, with enough context to
judge whether each still applies. This is the evidence behind the rules in
`lai check`, the defaults in `models.py`, and the troubleshooting tables in
[operations.md](operations.md).

**How to read it.** Each finding gives the date and llama.cpp build where
known. Results on SYCL change quickly between builds, and several findings here
were reversed by later ones; superseded conclusions are kept, marked, because
the reason they were wrong is usually the useful part. Hardware for everything
below: 2 × Arc Pro B70 at PCIe x8/x8 with no GPU interconnect, Ryzen 9 7900X,
64 GB DDR5, Ubuntu 26.04, oneAPI 2026.1.

**Adding a finding.** Record what was run (model, quantization, build, flags,
prompt length), the numbers, and what it changed. If it becomes a `lai check`
rule, say so here and quote the number in the rule's message.

---

## Split mode

**Current rule: `split_mode="layer"`; pin to one card when the model fits.**
`lai check` blocks `tensor` and `row`.

The conclusion changed twice.

| When | Model and setup | Result | Conclusion at the time |
|---|---|---|---|
| Aug 2026 | gpt-oss-120b, `-ncmoe 6`, `-ub 512 -b 2048`, `llama-bench` pp512 / tg128 | layer 201.9 ± 54.5 / 31.5; **tensor 309.0 ± 7.6 / 32.8** | "Use `-sm tensor`, always": +53% prefill, and layer split was erratic (27% std dev) |
| 2026-08-11 | Same model in the server, 18,000-token prompt | **Tensor hangs indefinitely** (>5 min; once >4 hours). 30-token prompts with tools finished in 2.6 s | Tensor for short prompts only; layer for agents |
| Sept 2026, b10729 | Qwen3.6-35B-A3B Q4_K_XL, `-b 8192 -ub 4096` | one card 2545 / **84.5**; layer across both 2494 / 84.1; tensor 1900 / **56.7** (pp4096 / tg, t/s) | Tensor no longer hangs, but costs a third of decode. Layer across both cards is ~2% slower than one card |

Why the first benchmark misled: a 512-token prompt at `-ub 512` is **one
ubatch**, a single pass with no repeated cross-GPU synchronisation. An
18,000-token prompt is 36 ubatches, each with an all-reduce between the cards.
The benchmark measured a code path agent workloads never use.

Evidence collected during the August hang: host memory fine (45 GiB available,
no swap); backtrace top frame `__GI_sched_yield()` (host busy-polling a sync
primitive); server log showed `launch_slot_` but never `prompt eval time`. A
livelock in tensor-split synchronisation, not a crash or OOM. llama.cpp's own
multi-GPU documentation calls tensor split experimental and CUDA-oriented.

Why tensor is slow here even when it works: it all-reduces activations every
layer, and the only path between the cards is PCIe through the CPU, with no
NCCL equivalent on SYCL. Decode is bandwidth-bound on exactly that path.

Tensor split also **disables memory auto-fit** (every launch logs
`llama_params_fit is not implemented for SPLIT_MODE_TENSOR`), so there is no
guard against overcommitting VRAM; a model larger than VRAM (Flash-Next) hangs at
load under tensor split.

**Row split** (`-sm row`) segfaults at model load on dual-B70 SYCL.

Not measured: tensor split for a model that needs both cards but fits entirely
in VRAM, and any of this on a platform with x16 links.

---

## Batch size

**Measured on Qwen3.6-35B-A3B Q4_K_XL, one card, b10729 (Sept 2026).**

| Flags | pp4096 | Decode |
|---|---|---|
| `-ub 1024` | 1797 t/s | ~84 t/s |
| `-ub 4096 -b 8192` | **2546 t/s** (+42%) | ~84 t/s |

Larger ubatches help prefill substantially and do nothing for decode, at the
cost of larger compute buffers. The registry still uses the schema default
(`-ub 2048 -b 4096`) for every llama.cpp model, and qwen4exp cannot exceed 2048
at all ([Flash-Next](#qwen38-flash-next-125b-a6b)); applying 4096 to single-card
entries is an open item.

---

## KV cache type

**f16 (the default, `kv_type=None`) is fastest when it fits.** On the same
Qwen3.6 MoE at b10729, f16 beat `q8_0` and `q4_1` in every cell, by ~3% on
prefill and ~2% on decode. Quantized KV is only worth it for context headroom.

**4-bit KV corrupts tool calls.** With `q4_0`, the model still produced
`tool_calls`, but the argument strings were not valid JSON, which defeats an
agent model entirely. `lai check` blocks `q4_0` and `q4_1`; `q8_0` is the safe
quantization. qwen4exp needs f16 regardless.

---

## Loading and host memory

### mmap with offloaded weights

DeepSeek V4-Flash 2-bit (91 GB, weights larger than RAM), same flags, only the
load mode changed: `--load-mode mmap` **0.1 t/s**, `--load-mode none` **10 t/s**.
With CPU-resident weights mapped from disk, every token pages them back in. The
loader warns (`tensor overrides to CPU are used with mmap enabled`); take it
seriously. `lai check` warns when `cpu_moe_layers` is set without
`load_mode="none"`.

The exception is a tensor that is too large to pin: Flash-Next's 29 GB n-gram
table must stay memory-mapped, because `load_mode="none"` makes it non-pageable
and exceeds 64 GB of host RAM.

`-ngl 0` combined with `--load-mode none` fails with `insufficient memory`:
that combination needs every weight in RAM.

### A successful load does not prove a fit

gpt-oss-120b's offload requirement measured linear with context: 32k needed
`-ncmoe 6`, 64k needed 12. Running 131,072 at `-ncmoe 6` did **not** fail: SYCL
satisfied the allocation from host memory, the server loaded, reported the full
context, accepted work, and ran attention over PCIe. On SYCL, an over-committed
config can look like a working one. Compare throughput against a smaller context
before trusting a new maximum.

### Out-of-memory in disguise

`UR_RESULT_ERROR_OUT_OF_RESOURCES` during the warmup matrix multiply is VRAM
exhaustion (seen with gpt-oss at `-ncmoe 0`).

### No cgroup memory cap on the proxy

A `MemoryMax=40G` / `MemorySwapMax=0` drop-in was added to the llama-swap unit
after a runaway backend OOM-killed the desktop session. It was removed: the cap
starved models that legitimately keep weights in host RAM. The generated unit
documents the decision.

---

## SYCL backend behaviour

**Check for disabled fused ops first.** New architectures land CUDA-first, and
SYCL coverage can lag enough that ops are *disabled*, not just slow, leaving
fallback graphs nobody has run on SYCL. DeepSeek V4 loaded and served, then
segfaulted on first decode with four ops disabled. `grep -i resolve_fused_ops`
on the load log before anything else. Corollary: an architecture merged months
ago is safer than one merged last week.

**Gated-DeltaNet on older builds.** Qwen3.5 (GDN layers) hung at slot init
unless flash attention was off, and went unstable after a few responses even
then (llama.cpp #20423). A Qwen3.8-27B canary (`qwen3_5` architecture) on a fresh
build in mid-August ran cleanly with no CPU fallback, so the current Qwen3.8
entries run with flash attention on.

**The display costs ~1 GiB on SYCL0.** `--list-devices` shows 31,521 vs
32,602 MiB free. `Settings.cards` records 31 and 32 GiB usable.

**MoE tolerates offload; dense does not.** Active parameters drive the offload
penalty: gpt-oss-120b (5.1B active) lost little from six expert layers in host
RAM, while DeepSeek V4 (13B active) paid for every offloaded layer. This is
about models that don't fit in VRAM; a dense model that fits one card (the 27B)
is a different trade-off.

**Quantization sensitivity is model-specific.** gpt-oss-120b's expert tensors
are natively MXFP4 at every quantization rung (the whole ladder spans
62.6–64.4 GB), so a lower rung saves almost nothing. DeepSeek V4 at 2-bit
measured ~78% top-token agreement with the reference, too low for agentic work.

**Renamed flags.**

| Old | Current |
|---|---|
| `--no-mmap` / `--mmap` | `--load-mode none` / `--load-mode mmap` (also `mlock`, `mmap+mlock`, `dio`) |
| `--reasoning none` | `--reasoning off` |
| `llama-cli -no-cnv` for one-shot runs | `llama-completion` |

**Tool quirks.** In `llama-bench`, `-dev SYCL0/SYCL1` combines devices in one
run and a comma sweeps them separately; `-mg` conflicts with `-dev` naming one
device. The `models/ggml-vocab-*.gguf` files in the llama.cpp repository are
tokenizer fixtures (`tensor 'token_embd.weight' not found`).

**MKL warning.** oneAPI 2026.1 prints `Incompatible OpenCL driver version. GPU
performance may be reduced.` against the PPA compute runtime. Untested whether a
different runtime changes throughput; oneMKL GEMM is on the prefill path, so
that is where it would show.

---

## Environment and process pitfalls

**conda** auto-activates its base environment and shadows the system
`libstdc++`/`libsycl`. It has broken builds and backend starts. llama-swap
inherits the environment of whatever started it, so `gen/llama-env.sh` strips
conda paths unconditionally and deliberately avoids a login shell (which would
re-activate conda).

**The first wrapper failed silently.** It ran `setvars.sh` under `set -u` with
stderr discarded. Intel's script references unset variables, so the shell
exited 127 before llama-server started, and llama-swap could only report
`upstream command exited prematurely`. The template now omits `set -u` around
`setvars.sh` and keeps stderr.

**`source` glued to a comment.** An old launcher contained
`# ...tools call.source /opt/intel/oneapi/setvars.sh`. `source` never ran; the
launcher worked only because the parent shell was already sourced. Retest any
launcher change from a fresh terminal.

**`| tee` block-buffers** llama-server's output (4–8 KB), so progress lines sit
in the buffer and a quiet log is not evidence of a hang. Use `--log-file`.

**One slot, one wedged request.** With `--parallel 1`, a stuck request holds
the only slot and every later request queues behind it, including the built-in
web UI and opencode's session-title request. "The UI stopped working" is a
symptom of the wedged slot, not a second failure.

**Memory speed.** The DDR5 kit ran at 4800 MT/s for a long time because it has only
an XMP profile, which the AMD board doesn't apply by default.

---

## Models

### Qwen3.8-27B on vLLM XPU (`qwen38-vllm`)

**2026-09-13.** SergiioB's GPTQ-Int4 checkpoint with the `mtp.*` head kept at
BF16 (rev `9d189a60`), image `vllm/vllm-openai-xpu@sha256:f01e24f6…`, single card
via `ZE_AFFINITY_MASK=0`, `--kv-cache-dtype fp8`. A GGUF can't be used for MTP:
llama.cpp's converter strips the head.

Speculative decoding sweep, 18k-token context, 512 generated tokens:

| Draft tokens | Decode | Acceptance |
|---|---|---|
| none | 31.1 t/s | – |
| 1 | 47.3 t/s | 89.7% |
| **2** | **56.1 t/s** | **84.7%** |
| 4 | ~51 t/s, unstable | 54.4% |

MTP2 was chosen. A single MTP layer run repeatedly loses accuracy with depth,
as vLLM's startup warning says, and at 4 drafts nearly half the work is thrown
away. The cookbook this setup follows reports 93–96% acceptance at 4 drafts;
the gap is unexplained (candidates: its sampling presets versus temperature 0
here, and its 230 W power cap).

Other measurements: prefill ~1,627 tok/s; cold time-to-first-token ~11 s at 18k;
no-speculation decode 33.0 t/s at a 560-token context. Start time ~93 s without
a persistent compile cache, of which ~52 s is `torch.compile`; **12.7 s** with
`VLLM_CACHE_ROOT` mounted. The cache keys on engine configuration, so changing
context or batch settings costs one slow start. For comparison, the same model
as a GGUF on llama.cpp decoded ~21.8 t/s in an August canary (different
quantization and build, no speculative decoding; not a controlled comparison).

Configuration facts, each found by failing without it:

- **MTP needs two patches** to the nightly image plus `B70_MTP_BF16_DRAFT=1`,
  and `--gpu-memory-utilization 0.88` instead of 0.90 to fit the draft buffers.
  The patches are vendored in `vendor/vllm-xpu-mtp/`. Confirm
  `speculative_config=` is populated in the startup log; if it says `None`, any
  measured speedup is something else.
- **`--device /dev/dri` alone is not enough.** oneCCL opens the device by path
  and dies in `ze_fd_manager` without `-v /dev/dri:/dev/dri:ro`, even at tensor
  parallel size 1.
- **Confirm `XPUwNa16LinearKernel for AutoGPTQLinearMethod`** in the startup
  log. Without the integer XMX path the server works at half speed with no error.
- **Tool calls are XML** (`<function=…>`), so the parser is `qwen3_coder`; the
  `hermes` parser leaves calls in `content` with `tool_calls` absent.
- **Reasoning parser `qwen3`**, and vLLM names the response field `reasoning`,
  not `reasoning_content`.
- **vLLM claims `gpu-memory-utilization` of the card at load and holds it**, so
  its `vram_gb` in the registry is the claim, not the 16.6 GB of weights. It is
  pinned to SYCL0 so the SYCL1 models stay co-residable.
- **Sampling rides in the request** (`request_params`), since there is no
  server flag to map it to.

Not attempted: tensor parallelism across both cards (an open vLLM issue covers
dual B70). **Unverified: GPTQ-Int4 output quality versus the GGUF.**

### Qwen3.8-27B GGUF (`qwen38-27b-*`)

UD-Q5_K_XL, one card, 65k context, vision. Use Unsloth `UD-*` quantizations:
the plain ones shipped a chat template that throws `System message must be at
the beginning`. The GGUF keeps the nextn layers, so llama.cpp's
`--spec-type draft-mtp` works; draft length 2 (reference tests found longer
drafts slower). Decode with MTP on llama.cpp has not been recorded here, and
MTP combined with image input is untested.

Registry bugs found in the rewrite: the entries set `mmproj` to a BF16 file that
wasn't downloaded while `extra` passed `--mmproj` for the F16 file, and llama.cpp
silently used the last one. `lai check` now rejects any `extra_args` flag that a
field controls. Sampler keys also mixed `top-p` and `top_p` spellings; the
generator now normalises them.

### Qwen3.8 Flash-Next 125B-A6B

Architecture `qwen4exp`, **requires b10664+**. UD-IQ3_XXS in three shards,
76.3 GiB (shard 1 is ~11 MB; that is normal for this split). About 52 GB of
weights on the two cards and a 29 GB per-layer n-gram embedding table in host
RAM via `-ot per_layer_token_embd\.weight=CPU`. Combining that override with
`--n-cpu-moe` wastes ~11 GB of VRAM, because `--n-cpu-moe` already places the
tensor. Vision works on b10729 with Unsloth's `mmproj-F16.gguf`.

Structure: three of every four layers are gated delta-net; the fourth is Qwen
Sparse Attention with a 2048-token budget. Below that budget sparse attention is
dense by construction, so **short prompts pass whether or not the sparse path
works**; only the long-prefill smoke rung exercises it.

Hard constraints (all enforced by `lai check`):

| Constraint | Evidence |
|---|---|
| `ubatch ≤ 2048` | 2048 runs; 2049 aborts with `UR_RESULT_ERROR_DEVICE_LOST`. `-fa 0` only moves the abort from `FLASH_ATTN_EXT` to `MUL_MAT` |
| f16 KV only | Quantized KV corrupts or crashes the sparse-attention path (separate from the q4 tool-call bug) |
| stay memory-mapped | `load_mode="none"` pins the n-gram table and exceeds 64 GB of RAM |
| layer split | tensor split disables auto-fit; the model exceeds VRAM and hangs at load |

Also: `--slot-save-path` is accepted and never reused, so every request silently
re-prefills. Its default reasoning effort ran away on the first test: 32,389
tokens over 28 minutes, reaching the context limit with no visible output. Every
entry now sets effort per request. MTP is not available: the converter drops the
MTP tensors for this architecture (llama.cpp PR #27836 was still a draft).

Performance (old `b10729` / `b11783`, dense FA): decode ~25 t/s at low depth and ~19.5 t/s at 32k;
139 t/s prefill on a 379-token prompt (and ~431 t/s pp4096 in `llama-bench`).

**Upgraded to patched `b12973` + `GGML_SYCL_SPARSE_FA=1` (2026-12-15):** switching `qwen38-flash-next`
from `~/llama.cpp-bin` (`b11783`) to `~/llama.cpp-qwen4/build-host/bin/llama-server` (`b12973` with the
PLE-conv fix and SYCL `TOP_K_MASK` kernel), enabling `GGML_SYCL_SPARSE_FA=1` and `--no-mmproj-offload`,
and collapsing to a single adaptive entry (`--chat-template-kwargs '{"reasoning_effort":"medium"}'` as
the server default, overridden per request with zero reload via `chat_template_kwargs`) delivered a
**1.74×–2.10× decode speedup** and **~1,540–1,605 tok/s prefill** on `UD-IQ3_XXS` (`-ub 2048 -b 4096`,
65,536 ctx, f16 KV, 256-token decode, `enable_thinking=False`):

| Prompt depth | `UD-IQ3_XXS` (48/48 GPU) | `UD-IQ4_XS` (44/48 GPU, `-ts 47,53`) | Old `b11783` `IQ3_XXS` |
|---|---|---|---|
| 195 tokens | 353.2 pp / **43.4** tg | 230.9 pp / **39.1** tg | ~25.0 tg |
| 8,122 tokens | 1,428.6 pp / **42.1** tg | 942.4 pp / **38.3** tg | — |
| 20,229 tokens | 1,604.7 pp / **41.6** tg | 877.6 pp / **37.8** tg | — |
| 32,339 tokens | 1,541.7 pp / **40.9** tg | 809.2 pp / **37.3** tg | ~19.5 tg |

For **`UD-IQ4_XS`** (87.24 GiB total = 60.41 GiB backbone + 26.82 GiB CPU engram), all 48 layers missed
VRAM by ~1 GiB (`SYCL0` loses ~1.2 GiB to the display). Offloading 4 balanced MoE expert layers
(`blk.20, 21, 46, 47`) plus `-ts 47,53` fits cleanly at 64k, and offloading **5 MoE expert layers**
(`-ot 'per_layer_token_embd\.weight=CPU,blk\.(20|21|45|46|47)\.ffn_.*_exps\.weight=CPU'`, single comma-separated
`-ot` because repeated `-ot` keeps only the last value) fits **`131,072` context** cleanly with zero SYCL
host-memory spill (verified out to 80k prompt tokens, `enable_thinking=False`, 256-token decode):

| `UD-IQ4_XS` @ 131k (`5/48` CPU MoE) | Prefill | Decode |
|---|---|---|
| 171 tokens | 193.5 tok/s | **39.2 tok/s** |
| 26,693 tokens | **825.0 tok/s** | **37.2 tok/s** |
| 53,323 tokens | **694.1 tok/s** | **36.1 tok/s** |
| 79,957 tokens | **607.6 tok/s** | **35.2 tok/s** |

Zero-reload effort sweep on the same loaded instance confirmed `enable_thinking: false` (`off`: 0 thinking
chars, ~2.0 s total) and `low` / `medium` / `xhigh` all switch cleanly with no model reload (`39.1–39.4 tok/s`
on `UD-IQ4_XS`; `42.8–43.5 tok/s` on `UD-IQ3_XXS`). Because neither `off` nor `medium` prepends a
`reasoning_instructions` block to the system prompt, switching between `off` and `medium` also preserves
the KV prompt cache.

Context headroom: only 12 of 48 layers carry a KV cache (the rest hold fixed-size recurrent state), at
~24 KB per token in f16 (~1.5 GiB at 64k, ~3.0 GiB at 131k). `262,144` is architecturally blocked (a
grid-dimension overflow in `rms_norm` at exactly that size; the practical ceiling is `261,888`). The
registry now runs **`131,072`** cleanly on `UD-IQ4_XS`.

**Two slots (`--parallel 2`) don't pay on this build (2026-12-16).** Tried so one coding agent could
share J.A.R.V.I.S.'s model (the `JARVIS` coding target) without his chat queueing behind it. `UD-IQ4_XS`,
`-c 131072` split into two 65,536 slots, same placement; it loaded, passed `lai smoke`, and used no
visible extra memory (host 4.3 GiB free afterwards). Streaming via llama-swap, `enable_thinking=false`,
256-token decodes:

| Case | `--parallel 1` | `--parallel 2` |
|---|---|---|
| One request | 39.1 tok/s | 38.6 tok/s |
| Two requests at once | 38.8 each, run one after the other (second waits ~7 s); 37.7 aggregate | **16.1 each, 31.7 aggregate** |
| Short chat 3 s after a cold 44.6k-token prompt starts | first token after 60.4 s | first token after **58.5 s**, then 25.6 tok/s |

Batching two sequences is slower in total than running them in turn (-16% aggregate), unlike the ~1.4x
expected for an A6B MoE; the hybrid gated delta-net / sparse-attention path on SYCL evidently doesn't
batch. And it doesn't fix the reason for trying: the second slot's 27-token prompt still waited for the
whole 44.6k prefill (its prompt ran at 3.7 tok/s), so a chat behind an agent's long prompt stalls just as
long. Kept at `parallel=1`. Instead, J.A.R.V.I.S. lends his whole model to one coding agent while the
user is away (the `JARVIS` target, setting `lend_jarvis_model`): a lone worker gets the full ~39 tok/s,
and his own coordinator turns wait behind at most one agent request.

### Qwen3.6-35B-A3B (`qwen36-moe-c1-mtp`)

The batch-size, KV-type and split-mode measurements above. Cold load ~16.6 s,
which makes it the fastest model for plumbing tests.

### Qwen4-35B-A3B (`qwen4-35b-c1*`)

Diagram of the architecture and of where the speedups below came from, with the
overnight numbers: [`qwen4-architecture.html`](qwen4-architecture.html) (open it in a browser).

Added 2026-12-04, the day the GGUFs were published. Architecture `qwen4exp`, the same as Flash-Next: 40 layers in
blocks of three gated delta-net layers and one Qwen Sparse Attention layer, 256
experts (8 routed + 1 shared), 3B active, a 10M-entry n-gram ("engram")
embedding, and 1M native context. Support is llama.cpp PR #33626 (74e7f4465,
2026-12-03): b11783 lacks it, b12973 has it. The entries use a patched b12973
(`~/llama.cpp-qwen4`, below). `ARCH_MIN_BUILD` can't enforce this, because Flash-Next
shares the arch and runs on b11783.

Unsloth UD-Q4_K_XL in two shards: 24.7 GB of model on the card, plus the
bundled 11.5 GB `IQ4_NL` engram in shard 2 (relative RMSE `0.0758` vs BF16 per
Unsloth's `engram/README.md`). On this 64 GB RAM workstation, `models.py`
overrides shard 2 via `Model.ple` (`--ple`, supported in `b12973`, PR #31185)
with Unsloth's 21.76 GB `Qwen4-35B-A3B-engram-Q8_0.gguf_file` (relative RMSE
`0.0053`, 14× lower quantization error than `IQ4_NL`, 0 GB VRAM cost), held in
host RAM by `-ot per_layer_token_embd\.weight=CPU` and shared across `SYCL0` /
`SYCL1` via OS mmap page cache (`load_mode=None`). Verified 2026-12-13 via
`lai smoke qwen4-35b-c1` (6/6 rungs passed): 7 s cold load, 20,023-token
prefill in 9 s (~2,227 tok/s — identical to `IQ4_NL`). Projector
`mmproj-F16.gguf`. Only the 10 sparse-attention layers keep a KV cache, so 64k
of f16 KV is estimated at ~1.3 GB; `vram_gb=29` is an estimate.

The model card's thinking preset is temp 1.0, top-p 0.95, top-k 20, min-p 0,
with no separate coding preset. Reasoning efforts are `xhigh`, `high` (the
default), `low` and `off`, and any other value raises in the template. Tool calls
go through llama.cpp's `qwen3-coder` parser, which the Qwen4 PR extended.

**MTP head is embedded.** Shard 1's header has `nextn_predict_layers = 1` and
six `blk.40.nextn.*` tensors, so `--spec-type draft-mtp` needs no `-md`.
Unsloth's separate `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` and ggml-org's sidecars
are for other files. The entries no longer use it (see the decode comparison below).

**A ubatch of 1024 or more crashes it (2026-12-04, b12973).** Any batch of
1024 tokens or more killed llama-server with `The kernel was compiled with
-fsycl-id-queries-range=int, but the provided range/offset exceeds the maximum
value storable in an int`, caught in the batched f16 `mul_mat`
(`ggml-sycl.cpp:4352`). It is not context-dependent: `-ub 1024` crashed at both
65,536 and 32,768 context, and without MTP. At the default `-ub 2048`, the first
prompt over ~1024 new tokens crashed (1015 passed, ~1027 failed). The smoke
ladder's image rung was simply the first prompt that large. Text-only, 14.9k-token
prompt, 64k context, no MTP:

| `-ub` / `-b` | Prefill |
|---|---|
| 512 | 1809 tok/s |
| 768 | 1973 tok/s |
| **1016** | **2042 tok/s** |
| 1024 / 2048 | crash |

This is not an arch-wide `lai check` rule, because Flash-Next (same arch, b11783)
runs at 2048.

**Cause and fix: the engram (PLE) conv.** A run with `GGML_SYCL_DEBUG=1` put the
crash in the `MUL_MAT` of `blk.1.ple_conv1d.weight` (f16 `[4, 1, 8192]` against
`[4, n_tokens, 8192]`). That is the engram's 4-tap depthwise conv, built as
`im2col` plus a `mul_mat` batched over 8192 channels, which SYCL sends to a
oneMKL batched GEMM of 8192 tiny matrices. The fix computes the same formula as
four shifted views times their weight column, summed (llama.cpp commit
`70b9b7359`, branch `qwen4-ple-conv-elementwise`, in `~/llama.cpp-qwen4`).
Validation: on CPU and SYCL, outputs match the old path within the spread the
old path itself shows between CPU and SYCL. A first version transposed the
`[4, 1, 8192]` weight as if it were 2D and read the wrong taps, while still
producing fluent text; only the CPU comparison caught it.

| Prefill, SYCL0, no MTP | Old, `-ub 1016` | Fixed, `-ub 1016` | Fixed, `-ub 2048` |
|---|---|---|---|
| 3.4k tokens | 2108 tok/s | 2221 | 2293 |
| 14.9k tokens | 2101 tok/s | 2202 | 2229 |

Decode did not change. The entries use the fixed build at the default `-ub 2048`.

**The SYCL vision encoder gives wrong answers (b12973).** With
`mmproj-F16.gguf` on SYCL1, at temp 0, a solid red image was read correctly
but blue came back as "White", green as "Pink", and yellow as empty, consistently.
`--no-mmproj-offload` (encoder on CPU) answered all five correctly, at about 5 s
per image. The same projector type (`qwen3vl_merger`) passes on b11783 with
Qwen3.8-27B, so it is probably a b12973 SYCL regression; #32109 ("optimize mtmd
image processing") is a candidate, not confirmed. The entries run the encoder
on CPU.

**Sparse attention on, MTP off (2026-12-04).** llama.cpp runs QSA as dense flash
attention under a mask, reading the whole cache for ~2k selected cells. SYCL has
an opt-in path (`GGML_SYCL_SPARSE_FA=1`, off by default) that gathers only the
selected cells for decode. It takes single-row batches only, and MTP verify
batches have 3 rows, so it never applied with MTP on. Coding-agent prompts
(LAI's own sources and a task, the entry's sampler, 1500 tokens generated, two
seeds each), SYCL0, fixed build, `-ub 2048`, decode in tok/s:

| | ~22k context | ~44k context |
|---|---|---|
| MTP2, dense (the previous config) | 58.5 / 58.5 | 50.9 / 49.0 |
| MTP2, sparse (multi-row patch, not in the build used) | 64.1 / 62.8 | 62.1 / 57.2 |
| No MTP, dense | 65.9 / 66.0 | 58.4 / 58.4 |
| **No MTP, sparse** | **72.3 / 72.4** | **70.1 / 69.6** |

MTP accepted 46–53% of drafts here and was slower than no MTP with either
attention. Live opencode requests on the previous config accepted 59–66% and
decoded 57–71 tok/s averaged over requests ending at 21k–54k context: about the
no-MTP dense figures, still below no-MTP sparse. Confirm on live traffic after
the switch. Sparse decode holds nearly flat with depth because it reads a fixed
selection. Outputs differ from dense at temp 0 from near-ties onward (the
single-row path, which is unchanged code, does too); the op tests below are the
correctness check.

`test-backend-ops -o FLASH_ATTN_EXT` on SYCL0 with sparse on: all sparse cases
pass except two with head sizes 72 and 80, which fail with sparse **off** as well
(a dense SYCL flash-attention bug, not Qwen4's head size 256). A multi-row
extension of the sparse path (branch `sycl-sparse-fa-multirow`, uncommitted)
passes the existing and new 2–4-row cases; it is only needed with MTP.

Other measurements: decode 74–83 tok/s with MTP2 on short chat prompts (draft
acceptance 60–73%); cold load ~4–8 s.

**SYCL `TOP_K_MASK` kernel (2026-12-04).** b12973 has no SYCL kernel for the
fused top-k mask, so llama.cpp disabled it (`resolve_fused_ops: ... fused top-k
mask is assigned to device CPU`) and built each QSA layer's mask from generic
ops. A port of the CUDA kernel (llama.cpp commit `e701fdb22`, branch
`sycl-top-k-mask`, on top of the conv fix) passes all 38 `TOP_K_MASK` op tests on
SYCL0, and the warning is gone. Same agent benchmark, no MTP, sparse on: prefill
2028 → 2150 tok/s (21.6k new tokens) and 1411 → 1463 (24.6k on a 19.5k cache);
decode 72.3 → 74.0 tok/s at ~22k and 69.9 → 71.1 at ~44k (means of two seeds).
The baseline is the earlier run, since llama.cpp has no switch to disable the op.

### Inkling 2 Mini (`inkling2-mini-c1`)

Architecture `inkling2_loop`, **requires a build newer than b11783**. b11783
(339f3242c, 2026-10-20) has no `inkling2_loop` in `src/llama-arch.cpp` and no
Inkling symbols in `libllama`; upstream added the model in llama.cpp PR #32694
(2026-11-20). b12973 (59b716523, 2026-12-03) has both, and is the build
`ARCH_MIN_BUILD` names. It is a per-model binary
(`~/llama.cpp-master/build-inkling`), so the other models stay on the build
they were measured with.

bartowski's Q5_K_M (21.2 GB) plus `mmproj-Inkling-2-Mini-f16.gguf`. MoE, 128
experts with 8 routed, 24 layers with layers 6–17 looped three times. One layer
in six is full attention; the others slide over 1024 tokens, so f16 KV at 64k is
estimated at ~2 GiB.

The chat template takes `reasoning_effort` as a name (`none` 0.0, `minimal` 0.1,
`low` 0.2, `medium` 0.7, `high` 0.9 = default, `xhigh`/`max` 0.99) or a number in
[0, 0.99]. The model card warns of repetitive reasoning loops and publishes no
sampler; the GGUF sets only `temp 1.0`.

Building it on b12973 took two flags the documented build lacked (now in
[setup](setup.md#4-llamacpp-sycl)): `-DGGML_SYCL_DNN=OFF`, because configure now
fails without oneDNN instead of skipping it, and `-DLLAMA_USE_PREBUILT_UI=OFF`,
because the downloaded web UI failed the source's asset validation.

**Parked (2026-12-04): too slow on B70.** It passes every smoke rung (tool
calls, image input, 24k prefill), but on SYCL1 with b12973:

| Context | Prefill | Decode |
|---|---|---|
| ~2.8k (`tokrate.py`, 2 runs, 256 out) | 217 tok/s | 10.9 tok/s |
| 24k (smoke long-prefill rung) | 167 tok/s | ~6 tok/s (20 tokens only) |

Qwen3.8-27B Q5_K_XL on the same card and setup: ~300 tok/s prefill at 20k and
39 tok/s decode. With 3.4B active parameters (5.4B effective with the loop),
Inkling should be faster, so its looped or relative-attention ops are probably
not on a fast SYCL path yet. Not profiled. Worth retrying after llama.cpp
updates: re-enable the entry and run `tokrate.py`.

### GLM-5.3-Flash 320B-A18B (`glm53-flash`, 2026-12-16)

Unsloth `UD-IQ2_XXS` (94.8 GiB of tensors, 4 shards), arch `glm5-next`. It is
a hybrid: 34 KDA linear-attention layers, 12 DSA layers with an MLA K-only
cache (64 query heads on one KV head), 43 MoE layers of 288 experts (8 used),
and a NextN block (blk.45) that decode doesn't use. Runs on the patched b12973
(`~/llama.cpp-qwen4`): mainline support is #27773 (b11279). The SYCL top-k
mask kernel there covers its indexer. The load log showed no disabled fused ops.

Placement: both cards (`-ts 50,50`), `--load-mode none`, with the experts of
blk 3–11 and 35–45 (~42 GiB) in host RAM via `-ot`. Getting there:

1. With the experts of blk 3–10 and 35–45 on CPU, SYCL0 held 30.2 GiB after the
   weights (~3 GiB over the tensor-table estimate) and the KV cache allocation
   failed with 261 MiB free.
2. Moving blk 11's experts (2.64 GiB) to CPU let it load (49 s cold), but the
   ~18k smoke prefill aborted in `ggml_sycl_flash_attn_ext_mkl` when growing the
   VMM pool (`phys.emplace`). With one KV head, the MKL path handles
   ubatch × 64 query rows per call, and its full-size buffers scale with that.
3. `-ub 1024` plus `GGML_SYCL_MKL_FA_Q_TILE=2048` (score tile 8192 → 2048 rows)
   passed every smoke rung: tool call JSON valid, 20k prefill in 69 s.

`tokrate.py`, 256 tokens out, 2 runs each, reasoning effort `high`:

| Context | TTFT | Prefill | Decode |
|---|---|---|---|
| ~3.9k, fresh prompt | 18.8 s | 206 tok/s | **15.1 tok/s** |
| ~23k, fresh prompt | 104.6 s | 195 tok/s | **11.6 tok/s** |
| ~3.9k, prefix cache hit | 0.22 s | – | 15.1 tok/s |

The smoke rung reported ~291 tok/s on its own prompt; the table is the
`tokrate.py` clock. Decode was about twice the estimate scaled from DeepSeek
V4-Flash (~10 t/s at 13B active with a third of the weights in RAM).

Host RAM is the constraint: with the model resident, `free -g` showed 52–56 of
60 GiB used, 3–8 GiB available, and the 7 GiB of swap full. Not measured yet:
quality against a reference, and behaviour as J.A.R.V.I.S.'s driver.

### Nanbeige4.3-3B (`nanbeige43-3b-c0`)

Official `Nanbeige/Nanbeige4.3-3B-GGUF` Q8_0 (4.43 GB). Dense, 3B
non-embedding parameters, a looped transformer distilled from Nanbeige4.3-33B.
Text only. Architecture `nanbeige`. The card's "llama.cpp >= v0.4.0"
matches no llama.cpp version scheme, but **the shared b11783 build
(339f3242c) loads it** and passes every smoke rung (2026-12-09), so no
per-model binary is needed.

The card's agentic preset is temp 1.0, top_p 0.95, top_k 20, with the
template kwarg `preserve_thinking=True`. The card suggests a q8_0/q5_1 KV
cache. The entry keeps f16 (see the 4-bit KV finding above), so the q8_0 KV
cache is not measured here.

SYCL0, b11783, `-ub 2048 -b 4096`, f16 KV, 131,072 context, from the
smoke run's server log:

| Prompt | Prefill | Decode |
|---|---|---|
| 40 tokens | 222 tok/s | 62.4 tok/s (50 out) |
| 291 tokens | 854 tok/s | 61.4 tok/s (64 out) |
| 20,010 tokens (long-prefill rung) | 646 tok/s (31.0 s) | 24.2 tok/s (20 tokens only) |

For a 3B model this is slow. Qwen3.6-35B-A3B reaches ~2500 tok/s prefill on
one card. Decode falls from 61 to 24 tok/s between 0.3k and 20k context. The
looped layers repeat attention over the whole cache, so the likely cause is
attention work multiplied by the loop count. Not profiled. VRAM was not
read: `vram_gb=9` is still an estimate (4.4 GB weights + f16 KV + buffers).

### `stable-diffusion.cpp` (`sd-server`) on SYCL (2026-12-12)

Built `leejet/stable-diffusion.cpp` commit `571e42f` (ggml `5db9ef67`) with
Intel oneAPI 2026.2 (`icpx`, `-DSD_SYCL=ON`, `-DGGML_SYCL_DEVICE_ARCH=bmg`,
`-DGGML_SYCL_F16=ON`, `-DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON`,
`-DGGML_SYCL_DNN=OFF`), supervised by `llama-swap` v249 (`f94c94a`) on `SYCL1`
via `ONEAPI_DEVICE_SELECTOR=level_zero:1` and
`UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1` (`host-setup/12-build-sd-cpp.sh`).

Two build traps specific to Intel SYCL on Ubuntu 26.04:

1. **Static `libggml-sycl.a` segfaults on the first SYCL kernel launch.**
   `stable-diffusion.cpp` forces `BUILD_SHARED_LIBS=OFF` for its bundled `ggml`
   unless **`-DSD_BUILD_SHARED_GGML_LIB=ON`** is passed alongside
   `-DBUILD_SHARED_LIBS=ON -DSD_BUILD_SHARED_LIBS=ON`. With a static archive,
   `sd-server` starts and loads weights cleanly, then immediately `SIGSEGV`s in
   `sycl::_V1::detail::DeviceKernelInfo::setCompileTimeInfoIfNeeded` ←
   `ProgramManager::getDeviceKernelInfo` ← `get_rows_sycl` on the first
   inference request. Linking `libggml-sycl.so` dynamically fixes it completely.
2. **Bundled `thirdparty/libwebm` rejects `icpx -fsycl`.** `libwebm`'s CMake
   requires `-std=c++11`, which `icpx -fsycl` rejects (SYCL 2020 requires
   C++17+). Use Ubuntu's `libwebm-dev` + `libwebp-dev` with
   `-DSD_USE_SYSTEM_WEBM=ON -DSD_USE_SYSTEM_WEBP=ON`. Because Ubuntu's
   `libwebm-dev` ships headers under `/usr/include/webm` without a `.pc` file,
   `host-setup/12-build-sd-cpp.sh` synthesizes a local `libwebm.pc` inside the
   build dir and prepends it to `PKG_CONFIG_PATH`.

3. **Untiled 1024×1024 VAE decode overflows SYCL's 32-bit kernel range.**
   Z-Image Turbo completed all 8 denoising steps at 1024×1024 in **24.16 s**
   (**2.90 s/it**), then aborted during VAE decode (`ae.safetensors`) with
   `The kernel was compiled with -fsycl-id-queries-range=int, but the provided
   range/offset exceeds the maximum value storable in an int` in `Error OP
   IM2COL` (`ggml-sycl.cpp:6445`). Enabling `--vae-tiling` (`Model.sd_vae_tiling
   = True`, on by default for `engine="sd.cpp"`) keeps each VAE tile well under
   the 32-bit range limit and cuts peak decode VRAM.

First smoke results on `SYCL1` (`lai smoke`, 256×256 PNG including lazy weight load):

| Model | Cold load + 256×256 PNG | Output bytes | Notes |
|---|---|---|---|
| `z-image-turbo` (Q8_0 + Qwen3-4B Q8_0 + `ae.safetensors`) | **3.8 s** | 135,731 | 8 steps, `--cfg-scale 1.0`; 1024×1024 denoises in 24.2 s (`2.90 s/it`) |
| `qwen-image-21` (Q8_0 + Qwen3VL-8B Q8_0 + mmproj F16 + VAE) | **9.2 s** | 187,528 | 20 steps, `--cfg-scale 2.5`, `--flow-shift 3.0`, supports `/v1/images/edits` |
| `wan22-t2v` (Wan 2.2 A14B High+Low Q4_K_M + UMT5-XXL Q8_0) | passed smoke | — | With `--offload-to-cpu`, 832×480×33 took **1860 s** (sample 1076 s + VAE 55 s) streaming 9 GB experts over PCIe x8; switched to `sd_offload_cpu=False` on 32 GB `SYCL1` |

### Retired or parked configurations

**gpt-oss-120b** (117B, 5.1B active, UD-Q8_K_XL, 60 GiB). 31–33 t/s decode at
32k with `-ncmoe 6`, 28 t/s at 64k with `-ncmoe 12`; needs `--jinja` and
`--temp 1.0 --top-p 1.0 --top-k 0`. It puts every word in `reasoning_content`
with `content` empty, so a turn without a tool call renders blank in a client
that reads only `content`. Unusable with opencode under tensor split (the
long-prefill hang); whether layer split fixes it was never tested. No longer
used.

**DeepSeek V4-Flash** (284B, 13B active, 2-bit, 91 GB). ~10 t/s. Needed PRs
#26515 and #26568 at the time (segfault on first decode otherwise); later
mainline builds (b10448) load it unpatched. `--load-mode none` and `-ncmoe 30`
were hard floors; the 3-bit build (103 GB) doesn't fit. Quality too low for
agentic work.

**Qwen3-Coder-Next 80B-A3B Q4** was the first working opencode model (August),
before the Qwen3.8 models. **Qwen3.5-122B** was parked over the Gated-DeltaNet
gap, which may no longer apply.

---

## opencode

- **`baseURL` must be inside `options`.** At the provider root it is silently
  ignored and requests go to `undefined/chat/completions`. `apiKey` is nominally
  optional, but the AI SDK can throw without one.
- **`limit.context` must equal what one request gets** (`n_ctx` per slot, which
  is `-c` divided by `--parallel`), because opencode compacts based on it.
- **The model key must equal the server's alias.** Without `-a`, llama.cpp
  reports the GGUF path as the model id.
- **Image input needs `modalities`.** opencode 1.18.27 silently strips image
  parts for custom OpenAI-compatible providers unless the model declares
  `modalities: {input: [text, image], output: [text]}`. Undocumented;
  `attachment: true` alone is not enough.
- **Reasoning models need `reasoning: true` and `interleaved.field`**, or
  reasoning-only turns render blank.
- **`small_model`** defaults to a hosted model for session titles; pointing it at
  a local model keeps everything on the machine.
- **MCP:** opencode names tools `{server}_{tool}`; match them with a wildcard
  such as `searxng*` rather than exact names. The `mcp-searxng` entry point is
  `dist/cli.js` (not `index.js`) as of 1.16, and runs via absolute paths so it
  doesn't depend on PATH or conda. Two URL readers (built-in `webfetch` and
  `web_url_read`) made a local model pick the wrong one; `webfetch` is disabled
  because `web_url_read` has length and section controls. Local models don't
  search unprompted, so `~/.config/opencode/AGENTS.md` tells them when to.
- **Permissions:** a catch-all `"*": "allow"` overrides more specific `edit` deny
  rules, so keep explicit rules alongside it if the write boundary matters. The
  clarifying-question tool is a separate permission (`"question": "deny"`).
  Neither is currently in `Settings.opencode_extra`.

---

## Remote CUDA peer nodes (`mark-HP`, `mark-Victus`)

**2026-12-12, llama.cpp CUDA b13229, Tailscale Serve HTTPS `:9443`.** Both peers run
`Qwen4-35B-A3B` (`qwen4exp`) at 65,536 context with f16 KV (`kv_type=None`, only 10 of 40 layers
keep KV: +804 MiB moving 32k → 64k), `-ub 512 -b 2048`, and `load_mode=None` (engram mmap'd on NVMe)
and pass all 5/5 `lai smoke` rungs over Tailscale:

| Peer | Hardware | Quant & offload | Context | VRAM | Cold load | Prefill @ 20k | Decode @ 20k |
|---|---|---|---|---|---|---|---|
| `victus/qwen4-35b` | RTX 4050 (6 GB) + 30 GiB RAM (`-t 6`) | `UD-Q4_K_XL`, `cpu_moe_layers=39` | 65,536 | 5,164 / 6,141 MiB | 6 s | 556 tok/s | 30.2 tok/s (31.6 short) |
| `hp/qwen4-35b` | RTX 2060 Super (8 GB) + 14 GiB RAM (`-t 8`) | `UD-IQ2_XXS`, `cpu_moe_layers=28` | 65,536 | 7,122 / 8,192 MiB | 5 s | 787 tok/s | 37.6 tok/s (measured @ 32k) |

Notes:
- On `mark-Victus`, `cpu_moe_layers=36` OOM'd by 436 MiB on the compute buffer; `38` used 4,918 MiB
  at 32k (508 tok/s prefill @ 20k); `39` freed ~553 MiB and landed 64k cleanly at 5,164 MiB.
- On `mark-HP`, `32k` used 6,318 MiB (814 tok/s prefill, 37.6 tok/s decode) and `64k` used 7,122 MiB.
  Because `UD-IQ2_XXS` is a 2-bit quant, J.A.R.V.I.S.'s fleet scheduler classifies `hp/qwen4-35b` as
  Tier 2 (helper) while `SYCL1` and `VICTUS` Q4_K_XL are Tier 1.

### Voice node on `mark-Victus` (2026-12-19)

`compose.voice-node.yaml` via `host-setup/18-voice-node.sh`: Speaches `latest-cuda`
(`WHISPER__COMPUTE_TYPE=int8_float16`, `faster-distil-whisper-medium.en` + Kokoro preloaded),
Docker 29.1.3 (Ubuntu package), NVIDIA Container Toolkit 1.20.3, RTX 4050 Laptop.

- Piper said "All systems are online, sir." and Whisper on CUDA transcribed it back exactly.
  Warm STT took **0.27 s** for the ~2 s clip, measured on Victus itself (no network).
- Speaches held 582 MiB of VRAM after one short transcription, before Kokoro had run. After an
  ~8 s clip and one Kokoro line it held **1,130 MiB** (1,150 / 6,141 MiB on the card), more than
  the ~1 GB first reserved. `hosts/mark-Victus.py` now leaves 4.45 GiB for LLMs
  (5,724 MiB usable − 1,150).
- `host-setup/voice-compare.sh` from the main box, same Piper clip (~8 s, 22 words), warm,
  median of 3:

  | Speaches | STT median | Runs |
  |---|---:|---|
  | Desktop, CPU (`int8`, 8 threads) | 1.76 s | 1.73 / 1.76 / 1.79 |
  | Victus, CUDA, over tailnet HTTPS | **0.40 s** | 0.40 / 0.40 / 0.40 |

  Identical transcripts. Desktop load during the run wasn't recorded; the compose comment's
  ~0.2–0.4 s for the CPU path is unexplained against 1.76 s here. Kokoro on Victus: 0.80 s for
  "Kokoro check, sir." (first call, may include load).
- Superseded the same day: Victus became voice-only (Chatterbox fp16 + Whisper large-v3-turbo
  on its GPU, no LLMs), so `victus/qwen4-35b` beside Speaches was never measured.
- Desktop CPU baseline for the voice-only comparison (`voice-compare.sh`, warm, main box):
  STT distil-medium.en median 1.62 s on the same ~8 s clip; three J.A.R.V.I.S. lines (65–104
  chars) took 0.62 / 0.82 / 0.70 s with Piper and 0.72 / 2.89 / 2.04 s with Chatterbox q4 on
  the CPU. The Victus side of that run failed: the first `18-voice-node.sh` treated
  Tailscale Serve's own tailnet listener as an exposed port and stopped the stack (fixed:
  the check now asks `docker port`).

### Voice-only Victus: Chatterbox fp16 + Whisper turbo on the GPU (2026-12-19)

Chatterbox Turbo ONNX on `onnxruntime-gpu[cuda,cudnn]` (`/health`: `onnxruntime-cuda`, LM and
decoder fp16, speech encoder fp32 on the CPU), Speaches with `deepdml/faster-whisper-large-v3-turbo-ct2`
(`int8_float16`) + Kokoro. Needed two fixes first: graph and `_data` files co-located for newer
ONNX Runtime ("External data path escapes model directory"), and the Whisper install moved ahead of
the Chatterbox wait.

- **VRAM, whole stack loaded:** 4,193 / 6,141 MiB on the card. Speaches (turbo + Kokoro)
  2,214 MiB, Chatterbox fp16 1,954 MiB. About 1.9 GB free; still no room for Qwen4 (4.4 GB est.).
- **Round trip on Victus:** Chatterbox said "All systems are online, sir. Shall I begin the
  review?" in 1.75 s (warm, `quality=ok`); turbo transcribed it exactly in 0.39 s.
- `voice-compare.sh` from the main box (warm; Victus times include tailnet HTTPS):

  | | Line 1 (65 ch) | Line 2 (104 ch) | Line 3 (91 ch) |
  |---|---:|---:|---:|
  | Piper, desktop CPU | 0.67 s | 0.87 s | 0.76 s |
  | Chatterbox q4, desktop CPU | 0.79 s | 2.70 s | 2.13 s |
  | Chatterbox fp16, Victus GPU | 0.78 s | 2.29 s | 1.82 s |
  | Kokoro, Victus GPU | 0.20 s | 0.41 s | 0.27 s |

  | STT, same ~8 s clip | Median of 3 |
  |---|---:|
  | distil-medium.en, desktop CPU | 1.85 s |
  | large-v3-turbo, Victus GPU | 0.61 s (0.50 / 0.61 / 0.61) |

- Chatterbox on the GPU is only ~15% faster than q4 on the CPU: fp16 buys quality, not speed.
  The generation loop copies the KV cache between host and GPU through numpy on every token
  (no ONNX Runtime IOBinding), which likely dominates. Untested.
- Turbo over the tailnet is ~0.2 s slower than distil-medium was on Victus (0.61 vs 0.40 s), and
  3× faster than the desktop CPU. Its transcript had the punctuation and casing right where
  distil-medium did not ("swarm has finished its review, and").
- Which voice sounds better is a listening call: the clips are in `~/voice-ab/` on the main box.

---

## Methodology lessons

- **A benchmark measures the configuration you benchmarked.** Reproduce the
  workload's shape, especially prompt length, before trusting a tuned config.
- **A successful load does not prove a fit** on SYCL.
- **Short tests pass on broken long paths** (tensor-split synchronisation,
  sparse attention). Every acceptance test ends with a long prefill.
- **Absence of log output is not evidence of a hang** when output is piped.
- **Check the sources before blaming the model** in research workloads
  ([deep-research.md](deep-research.md)).

---

## Open questions

| Question | Why it matters |
|---|---|
| Newer llama.cpp (around b10819: sparse flash attention, peer-to-peer copy, oneMKL flash-attention refactor) | Rewrites the code paths behind several findings; re-measure before tuning environment variables |
| `-ub 4096 -b 8192` on the other single-card entries | +42% prefill on the MoE; costs compute-buffer VRAM |
| Flash-Next prefill at `-ub 2048`, and 131,072 context | Resolves the conflicting figures; doubles usable context |
| `GGML_SYCL_USM_SYSTEM=1` for Flash-Next's host spill | Needs `CONFIG_DRM_XE_GPUSVM` in the kernel |
| MTP decode on llama.cpp for the 27B GGUF, and MTP with images | Neither recorded |
| GPTQ-Int4 output quality versus the GGUF | Unverified |
| vLLM acceptance at 4 drafts versus the cookbook's 93–96% | Unexplained gap |
| Tensor split for a model that needs both cards but fits in VRAM | Never measured |
| The oneAPI/OpenCL version warning | Possible prefill cost |

## 2026-12-18 — First proxied chat benchmarks

Dual B70 desktop, llama-swap v249, configured llama.cpp b12974 (70b9b7359).
Use the unchanged registry settings for Qwen4 UD-Q4_K_XL with Q8_0 Engram
on SYCL1 and Flash-Next UD-IQ4_XS on both cards. Each model ran alone.
Run `lai bench <id>` then `lai bench <id> --profile agent --runs 1` with
the model unloaded before each profile. Requested thinking off, temperature
zero, one stream, one warmup. All measured generations reached 512 tokens.

| Quick profile, median of three | Prompt / cached | Fresh prefill t/s | Decode t/s | First token s | Total s |
|---|---:|---:|---:|---:|---:|
| qwen4-35b-c1 | 4088 / 13 | 2700.23 | 81.61 | 1.55 | 7.85 |
| qwen38-flash-next | 4078 / 0 | 1173.22 | 36.79 | 3.53 | 17.42 |

| Agent profile, single pair | Prompt / cached | Fresh prefill t/s | Decode t/s | First token s | Total s |
|---|---:|---:|---:|---:|---:|
| Qwen4 32K | 32762 / 13 | 2023.46 | 77.65 | 16.23 | 22.81 |
| Qwen4 follow-up | 32771 / 30710 | 1410.71 | 77.67 | 1.47 | 8.05 |
| Flash-Next 32K | 32751 / 0 | 967.74 | 35.31 | 33.92 | 48.39 |
| Flash-Next follow-up | 32760 / 30699 | 674.79 | 35.75 | 14.07 | 28.37 |

Both follow-ups evaluated 2,061 fresh tokens. Flash-Next reported about
3.05 s of prefill against 14.07 s until the first streamed token. The
cause of that gap is unknown. Repeat this pair before tuning cache policy.
The older IQ3_XXS result in the handoff used different weights and unknown
prompts, so no speedup can be inferred.

Agent profile load to health was 10.27 s for Qwen4 and 45.31 s for
Flash-Next. The OS page cache was left intact. GLM was deferred with
43.6 GiB available RAM and swap full given its roughly 42 GiB of host
experts alone.

Both agent runs passed the mock tool round trip and arithmetic coding tests.
Peak system-wide MiB (RAM / PCI 03:00.0 / PCI 07:00.0) were
21,523 / 1,118 / 27,904 for Qwen4 and 26,770 / 32,180 / 32,339 for
Flash-Next. An active slot was observed immediately after the Flash-Next
agent run, so concurrent client traffic cannot be excluded.

## 2026-12-18 — Strata, Flash-Next UD-IQ4_XS on both B70s

Isolated native SYCL [Strata 4f07a6b182](https://github.com/Niko1221/Strata/tree/4f07a6b1821ddb9f367ed113d68341d7761b1ceb)
with IntelLLVM 2026.2, JIT, text only. Four existing 87.24 GiB GGUF
shards in total. The native pack requires `iq_pack.py --compat-bf16` for
195 tensors. Across all conversions 264 were exact and 196 rounded.
Expert and PLE bytes stayed unchanged. The separate Qwen Flash-Next MTP
layer (31 tensors, 5,214,301,696 bytes) verified against the pinned
de4b8e4d43b917e7706784d8bb445c9af86a3540 checkpoint. Only the drafter
uses Q2_0 expert packing.

Direct loopback server, one slot, automatic layer split, streaming experts
with the SYCL profile, 4096 prefill chunk, 1024 MiB VRAM reserve and
`--spec-min-p 0.5`. Use `--pipeline-windows 0` to vary draft depth in
serial mode. [Upstream explains why](https://github.com/Niko1221/Strata/blob/4f07a6b1821ddb9f367ed113d68341d7761b1ceb/terminal/strata_control/intel_spec.py)
the two-card pipeline effectively uses depth 2. All three initial runs
passed non-streaming chat, the streamed mock tool round trip and arithmetic.
Each reached upstream health in 36–38 s. The first generation can incur
additional JIT time. All three processes exited cleanly and released VRAM.

Reproduce in the AI box with the isolated trial files under
`~/.local/share/lai/strata-trial/` (see `REPRODUCE.md` there). In an idle
window run `python3 trial.py spec4-p0 3`, substituting `spec2-p0` or
`spec2-p2` for the other settings. Each invokes `lai bench flash-next-strata`
with a standalone loopback URL. Same seeded workload as the proxied
llama.cpp baseline, requested thinking off and temperature zero. Medians
of three 512-token outputs, no reported cache hits.

| Draft depth / pipeline | Context / KV | Prompt | Prefill t/s | Decode t/s | First token s | Total s |
|---|---|---:|---:|---:|---:|---:|
| 2 serial | 32K int8 | 4076 | 1584.9 | 54.8 | 2.60 | 11.91 |
| 4 serial | 32K int8 | 4078 | 1652.3 | 61.1 | 2.50 | 10.82 |
| 2 pipelined | 32K int8 | 4076 | 1629.4 | 57.6 | 2.53 | 11.39 |

With `python3 trial.py spec4-p0-long 3` the context limit and FP16 KV
match the baseline. Strata kept 32,768 KV cells resident. No 128K prompt
was tested. Cold load to health was 40.02 s. The server recorded stream
cancellation and answered the next request correctly. Both the tool and
coding checks passed, including after the long pair.

| Workload | Prompt / cached | Output | Prefill t/s | Decode t/s | First token s | Total s |
|---|---:|---:|---:|---:|---:|---:|
| 4K quick, median of three | 4078 / 0 | 457, 512, 512 | 1004.4 | 63.8 | 4.09 | 12.02 |
| 4K agent | 4078 / 0 | 455 | 999.4 | 65.1 | 4.11 | 11.07 |
| 32K agent | 32751 / 0 | 512 | 1879.4 | 62.4 | 17.47 | 25.64 |
| Follow-up | 32760 / 16384 | 512 | 1666.0 | 65.3 | 9.87 | 17.69 |

Peak system RAM / PCI 03:00.0 / PCI 07:00.0 during the agent profile
was 25,691 / 31,918 / 31,846 MiB. Strata warned about tight host RAM at
startup. Shutdown returned GPU usage to 814 / 40 MiB. The 4K median
first token was slower than llama.cpp despite faster decode. Two short
outputs ended early. The long pair is a single observation, with less
prefix reuse than llama.cpp. The servers have different templates and
defaults, and the llama.cpp run used the proxy. No general quality or
real-client conclusion follows from these synthetic checks.

## 2026-12-18 — Isolated Strata proxy swap in aibox-lai

Tested host setup scripts 13 and 14 in a temporary home inside the AI box,
with the real read-only IQ4_XS shards, a clean Strata build at 4f07a6b182,
and llama-swap v249 f94c94a on 127.0.0.1 port 19090. The proxy assigned
19101 to llama.cpp and 19102 to Strata. Both passed backend health and
reported 131072 via /props. The Strata route returned the expected color
for a direct question and replayed history, passed the streamed mock tool
and arithmetic checks, and recovered after disconnection. Both engines
exited. GPU usage returned to the starting 1098 and 311 MiB.

**The return-swap correctness test failed on the AI box's llama.cpp copy.**
It returned repeated 3s on both sides of the swap, even for the direct
question. The 512-token retry ended at the length limit. The failure was
present before loading Strata. This was the container-local build-host
binary with its bin directory on LD_LIBRARY_PATH. The desktop proxy had
answered correctly in the earlier baseline test. Cause unresolved.
The verifier reports incorrect content even when health, model ID and
context agree.

### Host verification on marks-desktop

Mark ran `python3 host-setup/strata-trial.py verify` against the isolated
host proxy. The baseline answered the synthetic history replay correctly
both before and after Strata. Load through first completed reply took
47.1 s for llama.cpp, 46.3 s for Strata and 49.1 s for llama.cpp on return.
All three reported 131072 context tokens. Strata passed the streamed tool
round trip, coding check and recovery after disconnect. The verifier unloaded
the baseline successfully. The repeated digits seen inside the AI box did
not recur on the host. This run did not exercise real JARVIS or OpenCode
sessions or send a 128K prompt.

## DeepSeek V4.1 Flash 1214 on xe-serve (2026-12-18)

Two B70s, xe-serve 0.16.1 af54ae12c441, Mia-AiLab 2.5 bpw EXL3 with
bundled DSpark, matching 1214 FP8 Engram on NVMe, automatic pipeline
split and 1536 MiB VRAM reserve. Single samples with thinking off.
Each coding run generated 80 warm-up tokens then 512 FIFO queue tokens.
The six 32K configurations produced identical output hashes.

| Host cache GiB | DSpark | Decode tok/s | Minimum available RAM GiB |
|---:|---:|---:|---:|
| 20 | 5 | 14.61 | 22.85 |
| 28 | 3 | 15.54 | 14.88 |
| 28 | 5 | 16.71 | 14.04 |
| 28 | 7 | 15.40 | 13.99 |
| 28 | 9 | 14.38 | 14.05 |
| 32 | 5 | 17.92 | 10.09 |

With 28 GiB and DSpark 5, saving the coding expert profile and restarting
improved the repeated task to 30.83 tok/s. A new CSV coding task rose
from 13.11 to 17.51 tok/s with the same output hash. Expert loading took
about 13 seconds longer. Disabling DSpark with the same saved stage 1
profile failed on a size mismatch. Use separate profiles for that test.

The saved coding profile, 28 GiB cache and DSpark 5 handled the following
uncached synthetic prompts at the indicated context limits. Times exclude
model loading. These are capacity tests. The model questioned the request
for a 500-item list and generation was capped at 96 tokens.

| Limit | Prompt tokens | First token s | Prefill tok/s | Decode tok/s | Total s |
|---:|---:|---:|---:|---:|---:|
| 32768 | 4055 | 7.45 | 544.58 | 5.65 | 24.28 |
| 32768 | 32599 | 27.79 | 1173.21 | 11.55 | 36.04 |
| 65536 | 65239 | 50.06 | 1303.38 | 6.03 | 65.84 |
| 131072 | 130775 | 85.22 | 1534.88 | 6.12 | 100.77 |

Minimum sampled MemAvailable was 11.19 GiB at 64K and 9.36 GiB at 128K.
Keep the 28 GiB cache for the 128K route. The 32 GiB cache was only
tested at 32K. Concurrent desktop memory use can reduce this margin.

The isolated llama-swap v249 route confirmed the model ID and effective
131072-token context, parsed tool calls, passed a synthetic tool round trip
and coding check, and completed 20031 input tokens in 22 seconds. The
default high reasoning effort left the initial 50-token greeting empty
despite HTTP 200. The xe-serve smoke rung now requires visible content and
allows 512 tokens. A fresh load returned a greeting in 43 seconds.

## 2026-12-19 — Mistral 5 Nano offline preparation

The four original Mistral shards at snapshot
`8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07` matched local Hugging Face SHA-256
metadata. [NemoChonkXe2](https://github.com/wiesion/NemoChonkXe2/tree/dcbb3461e6db5fc525a0512e2121c3019c1e27f0)
built with oneAPI 2026.2 and AOT disabled in AI Box. Both core and layout
tests passed. The planner accepted the 63.284 GB tensor catalogue. With
simulated 31/32 GiB cards, 32768 context, no vision, W8 dense weights, FP8
KV and MTP it estimated 49.63 GB pinned plus 2.68 GB other host allocations.
The live server has a separate KV pool and memory limits. At this stage GPU kernel
compatibility, peak memory, performance and tool behavior were unmeasured.

## 2026-12-19 — Mistral 5 Nano stock and full-VRAM trials

Same pinned engine revision and weights as above. Server model ID
`mistral-5-nano` is local to the trial. Both variants used two B70s,
31 decimal GB per card as the engine budget, 32K configured context, MTP,
two scheduler slots and one active client. The scheduler rejected one
slot. Requests used temperature zero and low reasoning. The prompts were
short. This does not establish 32K retrieval or multi-client performance.

The JIT server failed during inference. Ahead-of-time compilation for
BMG-G31 hit vISA errors with ocloc 26.05 and succeeded with ocloc 26.44
and IGC 2.44.5. The compiler packages were extracted locally. The main
comparison used the installed Level Zero GPU runtime 26.05.37020.3.

| Run | Ready | System RAM before → peak (MiB) | Increase | Result |
| --- | ---: | ---: | ---: | --- |
| Stock AOT | 27.1 s | 6361 → 56148 | 48.62 GiB | First inference failed |
| Full VRAM AOT | 28.0 s | 5806 → 9841 | 3.94 GiB | All five smoke checks passed |
| Full VRAM repeat | 29.0 s | 5734 → 9972 | 4.14 GiB | All five smoke checks passed |

Sampled system-wide memory each second using total minus available.
This includes unrelated processes and excludes reclaimable cache. The
difference between the first two increases was 44.68 GiB. The engine
reported 100% expert coverage on both variants, 29.22 and 28.21 GB of
device allocations. The patch replaces the 49.63 GB pinned expert mirror
with one 106.95 MB temporary buffer. Other host allocations remain.

A trace of the stock failure reported out of device memory launching
`embed_wide`. Disabling MTP and lowering the card budget to 27 GB still
failed on first inference. A separate stock test with local compute
runtime 26.44 tripped the low host memory guard during load. No successful
stock decode rate or stock output was available for comparison. These
observations do not isolate the exact driver failure.

Full-VRAM trials passed cold and warm replies, a streamed tool call with a
follow-up result, a restricted Python expression test and disconnect recovery.
All three 512-token counting prompts had matching answer hashes across the
first two runs. Server decode was 102.9–119.7 tokens/s on these repetitive
prompts. Two of three longer code prompts reached the initial 1024-token cap.

The third full-VRAM run reached readiness in 29.1 s. System RAM went from
5768 to 9944 MiB. The short benchmark hashes matched both previous runs.
At a 4096-token limit, all three code requests finished normally and parsed
as Python with the requested function name. No generated programs were
executed. Rates below are server-reported and include reasoning tokens.
The separate arithmetic coding check passed on all three starts.

| Python task | Generated tokens | First token | Decode tokens/s | Client elapsed |
| --- | ---: | ---: | ---: | ---: |
| Merge intervals | 696 | 82 ms | 103.9 | 6.77 s |
| Topological sort | 2263 | 87 ms | 100.0 | 22.75 s |
| CSV parsing | 1100 | 90 ms | 100.1 | 11.10 s |

A negative trial capped at 22 decimal GB per card rejected placement on
GPU 0 before serving. It did not fall back to pinning the expert mirror.
No production integration or live OpenCode task was attempted in this trial.

## 2026-12-19 — Mistral 5 Nano: 128K context, prefix cache and parallel clients

Same pinned engine with the full-VRAM patch, two B70s, 31 decimal GB per card,
131072-token context per session, MTP on, prefix cache 0.25 GB, swap 0, low
reasoning, temperature 0. `host-setup/17-mistral-nano.sh bench-full`; reports
in `.lai-local/mistral-5-nano/<case>-*/result.json`. Ready in 27–29 s each time;
peak system RAM 9.9–10.7 GiB. Rates are server-reported and include reasoning
tokens. One run per setting.

Long prompts (`--case context`, 2 sessions, 1 GB KV). Each prompt hides three
six-digit codes at 10%, 50% and 90% depth; all five sizes returned all three in
order. The follow-up adds one turn to the same conversation.

| Prompt tokens | First token | Decode tok/s | Follow-up first token | Follow-up decode |
| ---: | ---: | ---: | ---: | ---: |
| 7538 | 1.93 s | 91.2 | 0.10 s | 84.3 |
| 15723 | 3.98 s | 108.9 | 0.09 s | 88.7 |
| 32107 | 7.98 s | 99.7 | 0.10 s | 86.5 |
| 64875 | 17.02 s | 104.3 | 0.10 s | 82.8 |
| 130411 | 37.26 s | 95.8 | 0.11 s | 83.4 |

Fresh prefill is about 3,500–3,900 tok/s, and decode does not fall off at
128K. The run wrote every row but not its `complete` flag.

KV pool size (`--case compare`, 1 GB vs 2 GB). After a 128K conversation, a
different 64K prompt, then the 128K conversation again: with 1 GB the second
visit re-read all 130411 tokens (36.96 s to first token); with 2 GB it was
cached (0.05 s, 130410 cached). Other rows matched within noise, and all
retrieval answers were correct in both. Sessions that take turns need a pool
that holds all of their contexts (about 5.2 KB per token).

Parallel clients (`--case parallel`, 16 sessions, 1 GB KV). Each client sends
a short coding prompt with a 512-token cap, all released together; two waves
per width.

| Clients | Total tok/s | Median per client | Slowest first token |
| ---: | ---: | ---: | ---: |
| 1 | 89–90 | 91–92 | 0.11 s |
| 2 | 134–136 | 68–69 | 0.11–0.15 s |
| 4 | 233–242 | 59–61 | 0.14–0.17 s |
| 8 | 380 | 48 | 0.22–0.25 s |
| 12 | 464–467 | 39–40 | 0.28 s |
| 16 | 489–492 | 31 | 0.33–0.35 s |

A third wave per width sent fresh ~4,040-token prompts that each hide one
code. Every answer was correct at every width, but simultaneous long prompts
are read one after another: the slowest first token was 1.0 s with one client,
7.3 s with 8 and 16.2 s with 16.

## 2026-12-19 — Mistral 5 Nano: concurrent coding agents (incomplete)

`bench-full --case agents`: each agent has the same ~2.7K-token system prompt
and tools, its own ~32K-token repository listing, then three turns: a
`read_file` tool call, the tool result (answer checked), and a 512-token
follow-up. All agents start together. 16 sessions, `--vram-gb 32`.

- `--kv-gb 3` and `4` did not fit every expert on GPU 0 at the default
  31 GB per card. `--kv-gb 3` fits at 32 GB.
- With `--kv-gb 3`, prefix cache 0.25 GB and swap 0: 4 agents took 85 s
  (first token up to 37.6 s, follow-up decode median 29.5 tok/s) and 8
  agents 169 s (first token up to 77 s, follow-up decode median 14 tok/s).
  Every tool call and answer was correct (12 of 12). The follow-up turn
  omitted the tools, which the template renders into the first user message,
  so it reused only the system prompt; this inflates those follow-up times.
  The harness now sends tools on every turn.
- With prefix cache 4 GB and swap 0 the server aborted with `KV pool
  exhausted` during the 8-agent wave. The production entry enables
  `--swap-gb 8`, which is not yet measured under this load.
- The next start after that abort hung after layout for the full 15-minute
  trial timeout; the retry loaded normally in 15 s.

The 16-agent wave and the corrected follow-up remain unmeasured.

## 2026-12-19 — Muse Glimmer 1.5 30B on one Arc Pro B70

Official Meta QAT INT4 GGUF (`meta-models/Muse-Glimmer-1.5-30B-GGUF`,
`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`).
Single card (`SYCL1` / `0000:07:00.0`), `-c 131072 --parallel 1 -ngl 99 --jinja`,
temperature 1.0, top_p 0.95, top_k 64.

- `llama.cpp` `b11783` (`SETTINGS.llama_server`) failed to load with
  `unknown pre-tokenizer type: 'inkling2'`. Pinned to `b12973`
  (`~/llama.cpp-master/build-inkling/bin/llama-server`).
- `b12973` loaded the text model cleanly but rejected the vision projector
  (`unknown projector type: muse-glimmer-1.5`), so `vision=False` for now.

| Config (165-token prompt) | Cold load | VRAM (`0000:07:00.0`) | Decode | Prefill | Draft acceptance |
| --- | ---: | ---: | ---: | ---: | --- |
| Text-only, no DFlash (256 gen) | 3.7 s | 16,565 MiB | 32.7 tok/s | 455 tok/s | — |
| Text-only + DFlash (512 gen) | 4.8 s | 19,184 MiB | **72.3 tok/s** | 435 tok/s | 65.3% (338/518, mean 2.95) |

Both `muse-glimmer-15-30b-c0` and `muse-glimmer-15-30b-c1` are enabled with
DFlash and `vram_gb=20`, giving two independent 128K-context instances across
the two B70s. `bin/lai smoke muse-glimmer-15-30b-c1` passed.
