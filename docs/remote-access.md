# Remote & phone access

Access every LAI web surface from your phone over a private, encrypted
Tailscale network while keeping every backend bound strictly to `127.0.0.1`.

## Architecture

```
Phone (Tailscale app)
  │  private WireGuard + Let's Encrypt HTTPS (tailscale serve, NEVER funnel)
  ▼
Workstation (<host>.<tailnet>.ts.net)
  ├── :443  ──► 127.0.0.1:3000   Open WebUI (Docker, chat PWA + vision)
  │                ├──► 127.0.0.1:9090/v1   llama-swap
  │                └──► 127.0.0.1:8888      SearXNG (web search)
  ├── :8443 ──► 127.0.0.1:4096   OpenCode remote (host OR ai-box mode)
  ├── :5443 ──► 127.0.0.1:5000   Local Deep Research (bin/ldr)
  └── :9443 ──► 127.0.0.1:9090   llama-swap ops UI (/ui)
```

SearXNG (`127.0.0.1:8888`) is never exposed to the tailnet; Open WebUI,
OpenCode, and Local Deep Research call it locally on loopback.

## Ports & auth layers

| Service | Local bind | Tailscale HTTPS URL | App-level auth (beyond Tailscale) |
|---|---|---|---|
| **Open WebUI** | `127.0.0.1:3000` | `https://<host>.<tailnet>.ts.net/` | Local account (`ENABLE_SIGNUP=false`) |
| **OpenCode** | `127.0.0.1:4096` | `https://<host>.<tailnet>.ts.net:8443/` | Pairing token or `OPENCODE_SERVER_PASSWORD` |
| **Local Deep Research** | `127.0.0.1:5000` | `https://<host>.<tailnet>.ts.net:5443/` | Encrypted-DB login |
| **`llama-swap` UI** | `127.0.0.1:9090` | `https://<host>.<tailnet>.ts.net:9443/ui` | Tailnet-only for now (see [Deferred hardening](#deferred-hardening)) |

Separate HTTPS ports are used instead of sub-paths (`/chat`, `/ldr`, etc.)
because several of these apps assume they own `/` and break asset or WebSocket
paths behind a sub-path prefix.

## Setup (on the host)

Run the scripts in [host-setup/](../host-setup/README.md) in order:

```bash
# 1. Install Tailscale (signed APT repo, no curl | bash)
bash ~/projects/LAI/host-setup/03-install-tailscale.sh
sudo tailscale up
sudo tailscale set --operator="$USER"
```

In the [Tailscale Admin Console](https://login.tailscale.com/admin/dns) (**DNS**
tab), enable **MagicDNS** and **HTTPS Certificates**, and install the
Tailscale app on your phone (signed in to the same account, with MFA enabled
on your identity provider).

```bash
# 2. Start Open WebUI on 127.0.0.1:3000 (wired to llama-swap + SearXNG)
bash ~/projects/LAI/host-setup/04-setup-open-webui.sh

# 3. Publish the four loopback ports over private Tailscale HTTPS
bash ~/projects/LAI/host-setup/05-enable-tailscale-serve.sh
```

After visiting Open WebUI once and creating your admin account, lock down
signups immediately:

```bash
bash ~/projects/LAI/host-setup/04-setup-open-webui.sh --lock-signups
```

### Installing Open WebUI as a phone app (PWA)

1. Connect Tailscale on your phone.
2. Open `https://<host>.<tailnet>.ts.net/` in Safari (iOS) or Chrome (Android).
3. **iOS:** Share → **Add to Home Screen**. **Android:** Menu (⋮) → **Install app**.

Because Tailscale Serve provisions a trusted Let's Encrypt certificate, the
PWA runs full-screen and allows camera/photo uploads (for vision models like
`qwen38-27b-*` and `qwen4-35b-*`) and microphone/voice input.

## Day-to-day tips

- **Avoid evicting desktop sessions:** Every model in `models.py` runs with
  `parallel=1`. Because this workstation has two B70 cards (`SYCL0` and
  `SYCL1`), pick a `SYCL0` model (e.g. `qwen38-27b-c0-mtp` or
  `nanbeige43-3b-c0`) as your default phone chat model while desktop coding
  uses `SYCL1` (`qwen4-35b-c1` / `qwen38-27b-c1-mtp`). Both stay resident at
  once without queueing or evicting each other.
- **Cold loads:** Open WebUI is configured with `AIOHTTP_CLIENT_TIMEOUT=900`
  (matching `Settings.health_timeout_s`) so loading an 82 GB model like
  `qwen38-flash-next-*` or a cold vLLM container does not drop the phone
  request.
- **Local Deep Research:** `ldr.env` pins `LDR_WEB_HOST=127.0.0.1` and
  `LDR_WEB_PORT=5000`. Start `lai ldr` (from any directory) when you want LDR
  available on `:5443`.
- **Remote OpenCode:** Run `lai opencode [dir]` (defaults to the current
  directory) to start `opencode web` on `127.0.0.1:4096` (reachable at `:8443`).
  On first run it generates a `chmod 600` Basic Auth password at
  `~/.config/lai/opencode.password` (username: `opencode`) and prints it once so
  you can save it in your phone's password manager. Use `--show-password`,
  `--reset-password`, `--serve`, or `--no-auth` as needed.
- **Desktop sleep:** Suspend kills all services and drops Tailscale reachability.

## Remote OpenCode (host vs `ai-box`)

Both modes bind `127.0.0.1:4096` (mutually exclusive) so the phone URL
`https://<host>.<tailnet>.ts.net:8443/` stays identical:

- **Host mode:** Full access to `~/projects/`, `~/.config/opencode/opencode.json`,
  and local MCP tools (`searxng`, `playwright`). Carries host-level + `docker`
  group privileges.
- **`ai-box` mode:** Runs inside the container sandbox without host `docker`
  group access, limiting blast radius from remote sessions or hasty phone-screen
  approvals.

*(Dual-mode launcher script to be added once host `opencode` version and
`ai-box` invocation flags are confirmed.)*

## Security model

- **Private tailnet only:** Always use `tailscale serve`, **never**
  `tailscale funnel` (which opens ports to the public internet).
- **Loopback enforcement:** Open WebUI runs with `--network=host` +
  `HOST=127.0.0.1` (not `-p 3000:8080`, which binds `0.0.0.0` and bypasses UFW)
  and `04-setup-open-webui.sh` aborts if `ss` shows a non-loopback listener.
- **Secrets out of git:** Runtime secrets live under `~/.config/lai/` with
  `chmod 600` (`open-webui.secret`, and future OpenCode/llama-swap credentials).
- **Instant phone revocation:** If your phone is lost or stolen, revoke it in
  the Tailscale Admin Console to immediately cut off all four services.

## Deferred hardening (TODO)

- [ ] **Add `llama-swap` `apiKeys` authentication (defense-in-depth):**
  Currently `127.0.0.1:9090` is unauthenticated and relies solely on Tailscale
  device membership when exposed via `:9443`. To add belt-and-suspenders auth
  later:
  1. Generate a random key in `~/.config/lai/llama-swap.key` (`chmod 600`, out
     of git).
  2. Emit `apiKeys` in `gen/llama-swap.yaml` (from `Settings` / secret file in
     `lai/render.py`, keeping secrets out of `models.py`).
  3. Pass the Bearer token in `lai/proxy.py`, generated `opencode.json`,
     `bin/ldr`, and `host-setup/04-setup-open-webui.sh`.
  4. Accessing `https://<host>.<tailnet>.ts.net:9443/ui` will then prompt for
     HTTP Basic Auth (key as password).
