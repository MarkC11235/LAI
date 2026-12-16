# Setup

From a bare Ubuntu 26.04 install to a working stack. Each step ends with a
verification; do not start the next step until it passes, because every later
failure looks the same ("the model won't start") no matter which step broke.

Step labels mark what is specific to this machine, so the guide can be adapted:
**[UNIVERSAL]** any Intel discrete GPU · **[OS]** Ubuntu 26.04 · **[GPU]**
Battlemage · **[COUNT]** two GPUs · **[PLATFORM]** consumer AM5 board.

## Fresh-machine order at a glance

1. **Firmware & OS prerequisites** (§1–§2): ReBAR, XMP, `xe` driver, Intel compute runtime, `render`/`video` groups, base packages (Docker, Node/npm, Python venv).
2. **SYCL toolchain & inference engine** (§3–§5): Intel oneAPI, `llama.cpp` SYCL build, `llama-swap`.
3. **Models & LAI core** (§6–§7): download GGUF weights, clone `~/projects/LAI`, `lai check && lai gen && lai service && lai smoke`.
4. **Clients & MCP tools** (§9): install `opencode`, `mcp-searxng`, and `@playwright/mcp` (+ Chromium).
5. **Companion services** (§10): `searxng/settings.yml` → Compose stack (`06-migrate-to-compose.sh`) → J.A.R.V.I.S. Piper TTS (`09-setup-jarvis-tts.sh`) → `.venv-ldr` → `mcpo` (`07-install-mcpo.sh`).
6. **J.A.R.V.I.S. HUD, hotkeys & Tailscale** (§11): `10-install-jarvis.sh` → `11-apparmor-jarvis-electron.sh` → `08-bind-hotkeys.sh` → optional `03`/`05` Tailscale Serve.

---

## 1. Firmware

### 1.1 Resizable BAR **[GPU]**

Enable **Above 4G Decoding**, then **Re-Size BAR Support** (usually greyed out
until the first is on). Arc depends on ReBAR far more than NVIDIA or AMD cards
do: without it the cards underperform badly or fail to enumerate.

### 1.2 Memory profile **[PLATFORM]**

The Corsair `CMK64GX5M2B6000C30` kit has an Intel XMP profile and no AMD EXPO
profile, so the board silently runs it at 4800 MT/s. Enable XMP in the MSI OC
menu. A CMOS clear reverts this, so after any BIOS reset check:

```bash
sudo dmidecode -t 17 | grep -i 'configured memory speed'    # expect 6000 MT/s
```

### 1.3 Slots and power **[PLATFORM]** **[COUNT]**

AM5 gives the CPU 16 graphics lanes. On the X670E Carbon both cards run at
x8/x8, and there is no NVLink-style interconnect: every cross-card transfer
goes over PCIe. This is why layer split, not tensor split, is the default here
([findings](findings.md#split-mode)).

```bash
sudo lspci -vv | grep -A3 -i 'vga\|display' | grep LnkSta
```

The B70 is 230 W TBP (160–290 W configurable). Two cards and a Ryzen 9 need a
1000 W+ supply with two independent 12V-2x6 feeds; no daisy-chained adapters.

---

## 2. Drivers, runtime, and base packages

### 2.1 Kernel driver: nothing to install **[OS]** **[GPU]**

Linux 7.0 includes the mainline `xe` driver for Battlemage. Do not install DKMS
packages or out-of-tree modules.

```bash
lspci -nn | grep -i vga          # two 8086:e223
sudo dmesg | grep -i xe          # xe bound to both
ls -l /dev/dri/renderD*          # renderD128 and renderD129
```

One render node means a firmware, slot, or power problem, not a driver problem.

### 2.2 Compute runtime **[OS]** **[GPU]**

The stock archive's compute-runtime predates the B70, so use the Intel graphics
PPA. `libze-dev` and `intel-ocloc` are needed for the ahead-of-time build in
step 4.

```bash
sudo apt install -y software-properties-common
sudo add-apt-repository -y ppa:kobuk-team/intel-graphics
sudo apt install -y libze-intel-gpu1 libze1 intel-metrics-discovery \
                    intel-opencl-icd clinfo intel-gsc libze-dev intel-ocloc
```

### 2.3 Base packages for the full stack **[OS]**

LAI's core CLI is stdlib-only, but the build, companion containers, MCP servers,
and J.A.R.V.I.S. HUD need these host tools:

```bash
sudo apt install -y git curl cmake build-essential python3-venv \
                    docker.io docker-compose-v2 nodejs npm
```

*(Install `xpu-smi` too if you want GPU telemetry in J.A.R.V.I.S. and for
debugging hangs. For downloading weights in §6, install the Hugging Face CLI
and fast transfer helper, e.g. `pipx install huggingface_hub` + `hf_transfer`.)*

### 2.4 Permissions **[UNIVERSAL]**

```bash
sudo gpasswd -a "$USER" render
sudo usermod -aG video,docker "$USER"
```

**Log out and back in.** `newgrp render` only patches one shell, and when
several lines are pasted its subshell swallows the next command, which looks
like a silent failure.

```bash
clinfo -l        # two Intel devices
docker ps        # succeeds without sudo
```

If `sudo clinfo -l` lists both cards and plain `clinfo -l` lists nothing, the
problem is group membership and nothing else.

---

## 3. oneAPI **[UNIVERSAL]**

Intel Deep Learning Essentials contains the compiler, oneDPL, oneDNN and oneMKL
that the SYCL backend needs, and is much smaller than the Base Toolkit.

```bash
wget -O- https://apt.repos.intel.com/intel-gpg-keys/GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB \
  | gpg --dearmor | sudo tee /usr/share/keyrings/oneapi-archive-keyring.gpg > /dev/null
echo "deb [signed-by=/usr/share/keyrings/oneapi-archive-keyring.gpg] https://apt.repos.intel.com/oneapi all main" \
  | sudo tee /etc/apt/sources.list.d/oneAPI.list
sudo apt update
sudo apt install -y intel-deep-learning-essentials
```

Keep the default `/opt/intel/oneapi`. Do **not** source `setvars.sh` from
`.bashrc`: it shadows the system compilers and fights conda. LAI sources it per
backend process instead (`gen/llama-env.sh`).

```bash
source /opt/intel/oneapi/setvars.sh && sycl-ls    # two [level_zero:gpu] B70 entries
```

oneAPI 2026.1 is newer than llama.cpp's verified list and prints
`MKL Warning: Incompatible OpenCL driver version` against the PPA runtime. It
works; whether it costs throughput is an open question.

---

## 4. llama.cpp (SYCL)

Build in a fresh shell with conda deactivated: conda has shadowed
`libstdc++`/`libsycl` and broken SYCL builds on this machine.

```bash
git clone https://github.com/ggml-org/llama.cpp ~/llama.cpp
cd ~/llama.cpp
conda deactivate 2>/dev/null || true
source /opt/intel/oneapi/setvars.sh

cmake -B build-new -DGGML_SYCL=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DGGML_SYCL_F16=ON -DGGML_SYCL_DEVICE_ARCH=bmg \
  -DGGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON -DGGML_SYCL_DNN=OFF \
  -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build-new --config Release -j "$(nproc)" \
  --target llama-server llama-bench llama-cli llama-completion llama-mtmd-cli
```

`GGML_SYCL_DNN=OFF` matches every build measured here: oneDNN isn't installed,
older llama.cpp skipped it silently, and newer llama.cpp stops at configure time
without the flag.

`LLAMA_USE_PREBUILT_UI=OFF` skips llama-server's own web UI. Every client goes
through llama-swap (whose UI is `lai ui`), and the prebuilt UI download has
failed validation when its version didn't match the source.

`GGML_SYCL_DEVICE_ARCH=bmg` compiles kernels ahead of time for Battlemage
**[GPU]**; without it the first start of every model spends minutes JIT
compiling. `GGML_SYCL_F16` changes kernels at compile time, so toggling it
needs a full rebuild.

`Settings.llama_server` in `models.py` points at `~/llama.cpp-bin/llama-server`
(symlink `ln -s ~/llama.cpp/build-new/bin ~/llama.cpp-bin`, or edit
`Settings.llama_server` directly). Building into a new directory keeps the
previous build as a rollback ([operations](operations.md#rebuilding-llamacpp)).

> **Note on local Qwen4 patches (`~/llama.cpp-qwen4`):** The `qwen4-35b-*`
> entries in `models.py` currently override `llama_server` to a local patched
> build (`~/llama.cpp-qwen4/build-host/bin/llama-server`, based on b12973 with
> a local PLE-conv fix and SYCL `TOP_K_MASK` kernel; see
> [findings.md](findings.md)). Those patches are **local-only and not pushed
> upstream**. On a fresh machine, remove the per-model `llama_server=` override
> in `models.py` to use your shared upstream `llama.cpp` build (and if upstream
> still hits the SYCL ubatch ≥ 1024 crash on Qwen4, set `ubatch=1016` until
> fixed upstream).

```bash
./build-new/bin/llama-server --version                       # prints "version: NNNNN"
ZES_ENABLE_SYSMAN=1 ./build-new/bin/llama-cli --list-devices  # SYCL0 and SYCL1, ~31.5 and ~32.6 GiB free
```

Qwen3.8 Flash-Next (architecture `qwen4exp`) needs build b10664 or newer
(`lai check` enforces that); Qwen4-35B-A3B needs b12973+ (PR #33626).

---

## 5. llama-swap

Download the Linux amd64 binary from the
[releases page](https://github.com/mostlygeek/llama-swap/releases):

```bash
mkdir -p ~/bin
mv ~/Downloads/llama-swap ~/bin/ && chmod +x ~/bin/llama-swap
grep -q 'HOME/bin' ~/.bashrc || echo 'export PATH="$HOME/bin:$PATH"' >> ~/.bashrc
exec bash
command -v llama-swap       # ~/bin/llama-swap
```

LAI calls `GET /health`, `GET /running`, `GET /logs[/stream]` and
`POST /api/models/unload[/<id>]`. These have moved between releases; a 404 from
`lai ps` or `lai unload` means the binary is older or newer than LAI expects.

---

## 6. Models

Weights live under `~/models/<name>/` (`Settings.model_dir`), and each registry
entry's `weights` path is relative to it. Download with an `--include` pattern
for one quantization, never a whole repository:

```bash
export HF_HUB_ENABLE_HF_TRANSFER=1

# Default coding & J.A.R.V.I.S. model (Qwen4-35B-A3B, 2 shards + vision projector)
hf download unsloth/Qwen4-35B-A3B-GGUF --local-dir ~/models/Qwen4-35B-A3B --include "*UD-Q4_K_XL*"
hf download unsloth/Qwen4-35B-A3B-GGUF --local-dir ~/models/Qwen4-35B-A3B --include "*mmproj-F16*"

# Lightweight SYCL0 fallback (Nanbeige4.3-3B)
hf download Nanbeige/Nanbeige4.3-3B-GGUF --local-dir ~/models/Nanbeige4.3-3B --include "*Q8_0*"

# Trial J.A.R.V.I.S. driver (GLM-5.3-Flash UD-IQ2_XXS, 4 shards, ~102 GB, both cards + RAM)
hf download unsloth/GLM-5.3-Flash-GGUF --local-dir ~/models/GLM-5.3-Flash --include "UD-IQ2_XXS/*"
```

Separate calls for weights and projector, so one failure doesn't discard the
other. One `--include` per pattern: several values after a single flag are
ignored with `Ignoring --include since filenames set`. If a download fetches
zero files, the pattern didn't match; list the repository's files first.

The active registry in `models.py` expects:

| Directory under `~/models` | Used by |
|---|---|
| `Qwen4-35B-A3B/UD-Q4_K_XL/` (2 shards) + `Qwen4-35B-A3B/mmproj-F16.gguf` | `qwen4-35b-c0*`, `qwen4-35b-c1*` (defaults) |
| `Qwen3.8-Flash-Next/UD-IQ3_XXS/` (3 shards) + `Qwen3.8-Flash-Next/mmproj-F16.gguf` | `qwen38-flash-next-*` (both cards + host RAM) |
| `Nanbeige4.3-3B/Nanbeige4.3-3B-Q8_0.gguf` | `nanbeige43-3b-c0` |

*(Optional / disabled in `models.py`: `Inkling-2-Mini/` for `inkling2-mini-c1`.)*

Use Unsloth `UD-*` quantizations of Qwen3.8/Qwen4: earlier plain quants shipped
a chat template that throws `System message must be at the beginning`, and
opencode always sends a system message. A split GGUF whose first shard is only
a few MB is normal. The `ggml-vocab-*.gguf` files inside the llama.cpp
repository are tokenizer test fixtures with no weights.

`lai ls` shows `--` in the FILE column for anything missing.

---

## 7. LAI

Clone into `~/projects/LAI` (the `host-setup/` scripts and docs use this path;
LAI itself resolves its repo root dynamically):

```bash
mkdir -p ~/projects ~/bin
git clone <this repo> ~/projects/LAI
ln -s ~/projects/LAI/bin/lai ~/bin/lai

cd ~/projects/LAI
$EDITOR models.py          # Settings: llama_server path, card sizes, default model
lai check                  # every FAIL must be fixed; NOTEs are advisory
lai gen                    # writes gen/*, backs up and installs ~/.config/opencode/opencode.json
lai env                    # the environment wrapper alone: must print a llama.cpp version
```

Run it as a user service, so it survives logout and reboot:

```bash
lai service
sudo loginctl enable-linger "$USER"
lai status                 # up, http://127.0.0.1:9090 (systemd --user)
```

Prove the whole path on your default coding model (or `nanbeige43-3b-c0` first
for a quick check), then on each model you intend to use:

```bash
lai smoke qwen4-35b-c1
```

---

## 8. vLLM engine (optional) **[GPU]**

No vLLM model is currently enabled in `models.py`. If you re-add a vLLM entry
(e.g. `qwen38-vllm`), it runs in Docker via `gen/vllm-<id>.sh` and needs:

1. **Docker Engine**, with your user in the `docker` group (§2.4).
2. **The pinned image.** Pull the digest named in the model's `launcher` before
   first load so it doesn't time out inside llama-swap's health check.
3. **The MTP patches** in `vendor/vllm-xpu-mtp/`; see
   [its README](../vendor/vllm-xpu-mtp/README.md).
4. **A compile cache directory:** `mkdir -p ~/.cache/vllm-xpu`. Without it every
   start recompiles (~93 s instead of ~12.7 s).

Confirm in `lai logs` that the startup log contains
`XPUwNa16LinearKernel for AutoGPTQLinearMethod` (the integer XMX path) and a
populated `speculative_config=` (MTP is live).

---

## 9. opencode

Install opencode per its documentation. LAI owns the global config: `lai gen`
writes `~/.config/opencode/opencode.json` with one provider (`llamacpp`) pointed
at `http://127.0.0.1:9090/v1`, one model entry per enabled registry model, and
everything in `Settings.opencode_extra` (`searxng`, `playwright`, and `ldr` MCP
servers, plus the `webfetch` override). Never edit the installed file; `lai gen`
replaces it (keeping a timestamped backup when it differs).

Install the Node-based MCP servers at the `~/.npm-global` paths `models.py`
names (and install `.venv-ldr` in §10 for the `ldr` MCP server):

```bash
npm config set prefix ~/.npm-global
npm install -g mcp-searxng @playwright/mcp
node ~/.npm-global/lib/node_modules/@playwright/mcp/node_modules/playwright/cli.js install chromium
```

Verify after §10 (once `.venv-ldr` and SearXNG are up):

```bash
opencode mcp list          # searxng, playwright, ldr
```

Personal instructions for the model go in `~/.config/opencode/AGENTS.md`,
which LAI does not touch. Include a section telling the model when to use
`searxng_web_search`: local models will not reach for search unprompted.

Switch models inside opencode with `/models`. Restart opencode only after
`lai gen` adds a model.

---

## 10. Companion stack (Docker Compose, TTS, Deep Research, mcpo)

Run these in order — each script checks prerequisites created by the previous one:

1. **Create `searxng/settings.yml`** (gitignored, holds a generated secret).
   Follow the SearXNG config block in [deep-research.md](deep-research.md#searxng)
   (you don't need the standalone `docker run` command — Compose starts it next).
2. **Bring up the Compose stack** (SearXNG `:8888`, Speaches CPU STT/TTS `:8001`,
   Open WebUI `:3000`; generates `~/.config/lai/open-webui.secret`):
   ```bash
   bash ~/projects/LAI/host-setup/06-migrate-to-compose.sh
   ```
3. **Install J.A.R.V.I.S. Piper TTS** (downloads ONNX voices into `tts/voices/`
   and starts `jarvis-tts` on `:8003`):
   ```bash
   bash ~/projects/LAI/host-setup/09-setup-jarvis-tts.sh
   ```
   *(Optional: the `chatterbox` profile in `compose.yaml` on `:8004` expects a
   gitignored reference clip at `tts/voices/jarvis_ref.wav` that you supply
   yourself.)*
4. **Install Local Deep Research** in `.venv-ldr` (also powers the `ldr` MCP
   server in OpenCode and Open WebUI; details in
   [deep-research.md](deep-research.md#local-deep-research)):
   ```bash
   cd ~/projects/LAI
   python3 -m venv .venv-ldr
   .venv-ldr/bin/pip install local-deep-research
   ```
5. **Install `mcpo`** (bridges `searxng`, `playwright`, and `ldr` MCP tools to
   Open WebUI on `:8002`):
   ```bash
   bash ~/projects/LAI/host-setup/07-install-mcpo.sh
   lai check && lai gen
   lai mcpo --install-service
   ```

---

## 11. J.A.R.V.I.S. HUD, hotkeys, and remote access

1. **Install the J.A.R.V.I.S. HUD** (`.venv-jarvis`, React PWA build, Electron
   desktop shell, and `lai-jarvis.service` on `:3100`):
   ```bash
   bash ~/projects/LAI/host-setup/10-install-jarvis.sh --service
   sudo bash ~/projects/LAI/host-setup/11-apparmor-jarvis-electron.sh
   ```
2. **Optional background OpenCode server + GNOME hotkeys** (`Super+Alt+J/W/O/M`):
   ```bash
   lai opencode --install-service ~/projects
   bash ~/projects/LAI/host-setup/08-bind-hotkeys.sh
   ```
3. **Optional phone / remote HTTPS over Tailscale** (private `tailscale serve`,
   never `funnel`; full details in [remote-access.md](remote-access.md)):
   ```bash
   bash ~/projects/LAI/host-setup/03-install-tailscale.sh
   sudo tailscale up
   sudo tailscale set --operator="$USER"
   # Enable MagicDNS and HTTPS Certificates in the Tailscale Admin Console -> DNS
   bash ~/projects/LAI/host-setup/05-enable-tailscale-serve.sh
   ```
4. **Verify the full stack:**
   ```bash
   lai stack status
   lai jarvis --desktop
   ```

---

## 12. Adding a remote compute node (optional)

Any secondary Linux PC (e.g. `mark-HP` with NVIDIA CUDA, or `mark-Victus`) can
join as a compute-only peer proxied behind the main box's `llama-swap` (`:9090`):

1. Clone `~/projects/LAI`, build `llama-server` for that host's GPU, install
   `llama-swap` (v249+ with `peers:` support), and download weights matching
   `hosts/<hostname>.py`.
2. Bring up the node's proxy and verify it locally:
   ```bash
   lai check && lai gen && lai service
   sudo loginctl enable-linger "$USER"
   lai smoke <model-id>
   ```
3. Publish loopback `:9090` over private Tailscale HTTPS (never `funnel`) and
   mask sleep targets so the node stays awake:
   ```bash
   bash ~/projects/LAI/host-setup/03-install-tailscale.sh
   sudo tailscale up && sudo tailscale set --operator="$USER"
   tailscale serve --bg --https=9443 http://127.0.0.1:9090
   sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target
   ```
4. Register the node in `Settings.peers` in `models.py` on the main box, then
   run `lai check && lai gen && lai restart && lai smoke <peer>/<model-id>`.

---

## What changes on different hardware

**Another Intel GPU generation:** change `GGML_SYCL_DEVICE_ARCH`. Alchemist and
older use the `i915` driver, and the stock compute runtime is sufficient without
the PPA.

**One GPU:** set `Settings.cards` to a single entry. Nothing can co-reside, and
the split-mode findings no longer apply.

**Workstation or server platform (Threadripper, EPYC, Xeon):** full x16 links
change the tensor-split trade-off; re-measure rather than inheriting
`lai check`'s block on `split_mode="tensor"`.

**Another distribution or older Ubuntu:** the kernel step stops being free and
the PPA is Ubuntu-only.
