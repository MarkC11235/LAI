# Remote & unified workstation access

Access your unified local AI stack—Chat + Vision + Voice (Open WebUI), Coding
Agent (OpenCode), Deep Research (LDR MCP + optional UI), and `llama-swap` ops—
from your phone over private Tailscale HTTPS while every backend stays strictly
on `127.0.0.1`.

## Architecture

![LAI Unified Local AI Architecture](architecture.png)

Internal services (`searxng` `:8888`, `speaches` `:8001`, `mcpo` `:8002`) are
never exposed to the tailnet—Open WebUI, OpenCode, and LDR talk to them
strictly on `127.0.0.1`.

## Ports & auth layers

| Service | Local bind | Managed by | Tailscale HTTPS URL | App-level auth |
|---|---|---|---|---|
| **J.A.R.V.I.S. HUD** (Primary Chat + Voice + Agents PWA) | `127.0.0.1:3100` | `lai jarvis` / Electron desktop shell | `https://<host>.<tailnet>.ts.net/` | Token cookie (`~/.config/lai/jarvis.secret`) |
| **Open WebUI** (Backup Chat + Vision + Voice PWA) | `127.0.0.1:3000` | Docker Compose (`lai stack`) | `https://<host>.<tailnet>.ts.net:3443/` | Local account (`ENABLE_SIGNUP=false`) |
| **OpenCode** (Coding agent) | `127.0.0.1:4096` | `lai opencode` / hotkey | `https://<host>.<tailnet>.ts.net:8443/` | Basic Auth (`~/.config/lai/opencode.password`) |
| **Local Deep Research** (optional UI) | `127.0.0.1:5000` | `lai ldr` | `https://<host>.<tailnet>.ts.net:5443/` | Encrypted-DB login |
| **`llama-swap` UI** (ops) | `127.0.0.1:9090` | `systemd --user` (`lai up`) | `https://<host>.<tailnet>.ts.net:9443/ui` | Tailnet-only (see [Deferred hardening](#deferred-hardening)) |
| **Compute peer `llama-swap`** (e.g. `mark-HP`) | `127.0.0.1:9090` *(on peer)* | `systemd --user` (`lai up`) | `https://<peer>.<tailnet>.ts.net:9443/` | Tailnet-only; proxied by main box's `peers:` block |
| **Speaches** (Whisper STT + Kokoro TTS) | `127.0.0.1:8001` | Docker Compose (`lai stack`) | *(loopback only)* | — |
| **`jarvis-tts`** (Piper J.A.R.V.I.S. TTS) | `127.0.0.1:8003` | Docker Compose (`lai stack`) | *(loopback only)* | — |
| **Voice node** (Speaches, Piper, Chatterbox on `mark-Victus`, GPU) | `127.0.0.1:8001/8003/8004` *(on Victus)* | `compose.voice-node.yaml` (`host-setup/18-voice-node.sh`) | `https://mark-victus.<tailnet>.ts.net:8001` (`:8003`, `:8004`) | Tailnet-only, no app auth; called by the main box's J.A.R.V.I.S. (`Settings.voice_peers`) |
| **`mcpo`** (shared MCP bridge) | `127.0.0.1:8002` | `lai mcpo` / hotkey | *(loopback only)* | — |
| **SearXNG** (meta-search) | `127.0.0.1:8888` | Docker Compose (`lai stack`) | *(loopback only)* | — |

Separate HTTPS ports avoid breaking apps that assume they own `/` (asset paths
and WebSockets).

## Setup (on the host)

### 1. Tailscale + private HTTPS

```bash
bash ~/projects/LAI/host-setup/03-install-tailscale.sh
sudo tailscale up
sudo tailscale set --operator="$USER"
```

In the [Tailscale Admin Console → DNS](https://login.tailscale.com/admin/dns),
enable **MagicDNS** and **HTTPS Certificates**, then sign into the Tailscale
app on your phone (with MFA enabled).

### 2. Unified Docker Compose (SearXNG + Open WebUI + Speaches Voice)

```bash
bash ~/projects/LAI/host-setup/06-migrate-to-compose.sh
bash ~/projects/LAI/host-setup/05-enable-tailscale-serve.sh
lai stack status
```

`06-migrate-to-compose.sh` adopts any existing `searxng/` config and
`open-webui` Docker volume without losing accounts or chats, starts **Speaches**
on CPU AVX-512 (0 GB GPU VRAM), and verifies with `ss` that ports `3000`,
`8001`, and `8888` are strictly `127.0.0.1`.

#### One-time Audio check in Open WebUI (for existing volumes)

Open **Admin Panel → Settings → Audio** and confirm:
- **Speech-to-Text (STT):** Engine `OpenAI`, Base URL `http://127.0.0.1:8001/v1`,
  API Key `dummy`, Model `Systran/faster-distil-whisper-large-v3`
- **Text-to-Speech (TTS — J.A.R.V.I.S.):** Run `bash ~/projects/LAI/host-setup/09-setup-jarvis-tts.sh`,
  then set Engine `OpenAI`, Base URL `http://127.0.0.1:8003/v1`, API Key `dummy`,
  Model `tts-1`, Voice `jarvis` *(or point at `:8001/v1` with `speaches-ai/Kokoro-82M-v1.0-ONNX`
  and `bm_george`/`af_heart` to use Kokoro)*

### 3. Shared MCP tools (SearXNG + Playwright + LDR in both OpenCode & Open WebUI)

`models.py` defines all three local MCP servers once (`searxng`, `playwright`,
`ldr`), and `lai gen` emits both `~/.config/opencode/opencode.json` and
`gen/mcpo.json`:

```bash
bash ~/projects/LAI/host-setup/07-install-mcpo.sh
lai check && lai gen
opencode mcp list     # searxng, playwright, ldr
lai mcpo              # serves http://127.0.0.1:8002/{searxng,playwright,ldr}
```

In Open WebUI (**Settings → 🔍 `Integrations`** admin tab), click **`+`** to
add **OpenAPI** connections (not Streamable HTTP — `mcpo` translates stdio MCP
to OpenAPI) for `http://127.0.0.1:8002/ldr`, `http://127.0.0.1:8002/searxng`,
and `http://127.0.0.1:8002/playwright` (ensure your model's Function Calling
mode is set to **Native**).

### 4. Terminal commands AND desktop hotkeys

Both `lai opencode` and `lai mcpo` work directly in any terminal **and** as
toggleable background services bound to Ubuntu/GNOME hotkeys:

```bash
# Terminal (foreground, Ctrl-C to stop):
lai opencode ~/projects/foo
lai mcpo

# Background user services + desktop hotkey toggles (one-time install):
lai opencode --install-service ~/projects
lai mcpo --install-service
bash ~/projects/LAI/host-setup/08-bind-hotkeys.sh
```

Default GNOME shortcuts (customizable via `--webui-key` / `--opencode-key` / `--mcpo-key`):
- `Super+Alt+W` → `lai webui` (opens `http://127.0.0.1:3000/` in your browser; starts Open WebUI via Compose first if it's stopped)
- `Super+Alt+O` → `lai opencode --toggle` (starts `lai-opencode.service`, waits for `:4096`, opens `http://127.0.0.1:4096/` in your browser + toast; press again to stop)
- `Super+Alt+M` → `lai mcpo --toggle` (starts `lai-mcpo.service`, waits for `:8002`, opens `http://127.0.0.1:8002/docs` in your browser + toast; press again to stop)

*(Pass `--no-open` to `--toggle` if you only want the service toggled without opening a browser tab.)*

If you prefer either service always-on at login instead of hotkey-toggled:
```bash
systemctl --user enable --now lai-opencode
systemctl --user enable --now lai-mcpo
```

## Day-to-day workflow

- **One-screen health check:** `lai stack status` (or `lai stack up|down|restart`).
- **Phone home-screen folder:** Add each URL you use as a PWA (Safari Share →
  *Add to Home Screen* / Chrome `⋮` → *Install app*) and place them in one
  "LAI" folder so Chat and OpenCode stay open side-by-side in your app switcher.
- **Avoid evicting desktop sessions:** Every model in `models.py` runs with
  `parallel=1`. Pin your phone's default Open WebUI model to `SYCL0` (e.g.
  `qwen38-27b-c0-mtp` or `nanbeige43-3b-c0`) while desktop coding uses `SYCL1`
  (`qwen4-35b-c1` / `qwen38-27b-c1-mtp`). Speaches runs on the CPU (AVX-512), so
  voice never touches GPU VRAM.
- **Desktop sleep:** Suspend kills all services and drops Tailscale reachability.

## Security model

- **Private tailnet only:** Always use `tailscale serve`, **never**
  `tailscale funnel` (public internet).
- **Loopback enforcement:** Every container and local daemon binds strictly to
  `127.0.0.1`; `06-migrate-to-compose.sh` and `05-enable-tailscale-serve.sh`
  audit column 4 of `ss -tlnH` to catch accidental `0.0.0.0` listeners.
- **Secrets out of git:** Runtime secrets live under `~/.config/lai/` with
  `chmod 600` (`open-webui.secret`, `opencode.password`).
- **Instant phone revocation:** Revoke a lost/stolen phone in the Tailscale
  Admin Console to cut off all endpoints immediately.
- **J.A.R.V.I.S. tool limits:** the model reads web pages and search results, so
  its tools assume injected instructions. File and git tools only see folders
  inside `projects_root`. `fetch_webpage` refuses anything that isn't a global
  unicast address, which includes the tailnet (`100.64.0.0/10`). Rendered chat
  shows remote images as links instead of loading them. The model can reject an
  OpenCode permission prompt but never approve one: approval is the **Approve**
  button in the HUD's coding panel.
- **J.A.R.V.I.S. token handling:** the access token is accepted only as the
  `jarvis_token` cookie or an `Authorization: Bearer` header, never as `?token=`
  in a URL. The cookie is `HttpOnly`, and `Secure` when the browser came in over
  HTTPS (Tailscale serve); the desktop shell on `http://127.0.0.1:3100` logs in at
  startup to get a non-Secure one.
- **Playwright MCP origin blocklist:** the agent's headless browser runs on this
  host, so `models.py` passes `--blocked-origins` for LAI's own service ports on
  loopback and for Tailscale's `100.100.100.100`. Other localhost ports stay open
  for dev servers the agent builds. Playwright documents origin lists as *not* a
  security boundary (redirects bypass them), so the services' own auth still matters.

## Deferred hardening & follow-ups (TODO)

- [ ] **Stop the host running code an `ai-box` agent can change (highest priority):**
  ai-box mounts `~/projects/LAI` read-write, and the host runs its services
  straight from that tree. Anything an agent writes there runs on the host at the
  next restart, unreviewed, and with full access to your account. The routes git
  doesn't show are the dangerous ones: `.venv-{jarvis,mcpo,ldr}`, `gen/*.sh`
  (llama-swap runs them), `jarvis/web/dist` (the HUD your browser loads),
  `jarvis/{web,desktop}/node_modules` (Vite, Electron), `__pycache__/*.pyc`
  (loaded instead of the `.py` when timestamps match), and `.git/hooks`. A
  hijacked agent (malicious npm/pip install script, prompt injection) could get
  full host access this way, which undoes the ai-box network isolation (tailnet
  egress was blocked 2026-12-12). Options considered, not yet chosen:
  1. **Deploy clone (recommended):** host services run from a host-only clone
     (e.g. `~/.local/share/lai/app`). A host-side `lai deploy` fast-forwards it to
     committed `main` and rebuilds venvs and the web UI there, so only reviewed
     commits go live. Agents in ai-box can still build and test, but their builds
     no longer reach the live HUD.
  2. **Read-only masks in ai-box:** mount those paths read-only or hide them in
     the container. Code edits an agent hasn't committed still go live on restart.
  3. **Move artifacts out** of the repo to a host-only state dir. Tracked code
     and `node_modules` stay exposed.

  Until then: on the host run `git config --global core.hooksPath ~/.config/git/hooks`,
  and check `git status --ignored` before restarting services after agent work.
  An audit from inside ai-box on 2026-12-12 found nothing planted: no git hooks
  or config tricks; venv files matched their RECORD hashes; every `.pyc` Python
  or pytest would load matched a fresh compile; `gen/` matched
  `lai gen --dry-run`; `node_modules` matched a clean `npm ci` of the lockfiles
  (with Electron's official download); `jarvis/web/dist` matched a clean build of HEAD.
- [ ] **Add `llama-swap` `apiKeys` authentication (defense-in-depth):**
  Generate a key in `~/.config/lai/llama-swap.key` (`chmod 600`), emit `apiKeys`
  in `gen/llama-swap.yaml`, and pass the Bearer token in `lai/proxy.py`,
  `opencode.json`, `bin/ldr`, and `compose.yaml`.
- [ ] **Dual-mode remote OpenCode (`host` vs `ai-box`):**
  Add a containerized `ai-box` launch mode on `127.0.0.1:4096` for isolated
  remote coding without host `docker` group privileges.
- [ ] **Movie-grade zero-shot J.A.R.V.I.S. TTS (Chatterbox Turbo / F5-TTS):**
  If Piper's F5-distilled checkpoint (`Laso244/jarvis-piper-checkpoints`) ever
  feels too synthetic, evaluate a zero-shot voice cloner (e.g. Chatterbox
  Turbo via OpenAI-compatible `/v1/audio/speech`) from a clean 10–15 s clip —
  either on CPU (~3–6 s/sentence) or on one B70 via PyTorch XPU (~2–3 GB VRAM,
  sub-second).
