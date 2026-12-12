# LAI Command Cheatsheet

Quick reference for the most common `lai` commands. Full runbook: [docs/operations.md](docs/operations.md).

## Daily Status & Models

```bash
lai stack                 # full stack health (llama-swap, Compose services, apps, Tailscale URLs)
lai ls                    # list models: card, context, weights on disk, loaded state
lai status                # proxy health and resident models
lai ps                    # loaded models only
lai load <id>             # warm-load a model now (e.g. lai load qwen4-35b-c1)
lai unload                # free all VRAM now (always run before benchmarking)
lai unload <id>           # unload a single model
lai logs -f               # follow proxy and backend logs
lai ui                    # print the llama-swap web UI URL
```

## Changing `models.py`

Never edit `gen/` or `~/.config/opencode/opencode.json` directly.

```bash
$EDITOR models.py
lai check                 # validate registry against known hardware failures
lai gen --dry-run         # preview config diff without writing
lai gen && lai restart    # regenerate configs, install opencode.json, restart proxy
lai smoke <id>            # run acceptance ladder before pointing clients at it
```

Useful `gen` / `smoke` flags:

```bash
lai gen --no-opencode     # regenerate without touching ~/.config/opencode/opencode.json
lai gen --force           # override check errors (only after re-measuring)
lai smoke <id> --timeout 600   # longer timeout for CPU-offloaded models
```

## Proxy & Full Stack Lifecycle

```bash
lai up                    # start llama-swap
lai down                  # stop llama-swap and all backends
lai restart               # restart llama-swap
lai service               # install/update the systemd --user unit

lai stack status          # same as `lai stack`
lai stack up              # start llama-swap + Docker Compose companions
lai stack down            # stop Compose companions + llama-swap (--keep-proxy keeps proxy up)
lai stack restart         # restart Compose companions + llama-swap
```

## Apps & Companion Services

```bash
# J.A.R.V.I.S. Command HUD (:3100)
lai jarvis --desktop          # launch Electron desktop HUD
lai jarvis --desktop-toggle   # open/close desktop HUD (Super+Alt+J)
lai jarvis                    # run HUD backend in foreground
lai jarvis --toggle           # toggle lai-jarvis.service
lai jarvis --show-secret      # print access token (--reset-secret to rotate)

# Open WebUI (:3000)
lai webui                     # open in browser, starting Compose if down (alias: lai chat)
lai webui --url-only          # print URL without opening browser

# OpenCode Web Server (:4096)
lai opencode [dir]            # run OpenCode web UI in foreground for [dir]
lai opencode --toggle         # toggle lai-opencode.service (Super+Alt+O)
lai opencode --show-password  # print Basic Auth password (--set-password / --reset-password)

# Local Deep Research (:5000) & mcpo MCP Bridge (:8002)
lai ldr                       # start Local Deep Research UI (checks proxy + SearXNG)
lai mcpo                      # run mcpo bridge in foreground (--toggle for Super+Alt+M)
```

Install background user units (one-time):

```bash
lai jarvis --install-service
lai opencode --install-service ~/projects
lai mcpo --install-service
```

## Debugging Backends

```bash
lai env                       # test oneAPI/conda wrapper (if this fails, no llama.cpp model can start)
lai run <id>                  # run one model in foreground, bypassing proxy (default :8080)
lai run <id> --port 8081      # foreground run on a custom port
pkill -x llama-server         # kill orphaned llama-server if VRAM stays allocated after `lai down`
```

## Desktop Hotkeys & Ports

| Shortcut | Command | Port | Service |
|---|---|---|---|
| `Super+Alt+J` | `lai jarvis --desktop-toggle` | `127.0.0.1:3100` | J.A.R.V.I.S. HUD |
| `Super+Alt+W` | `lai webui` | `127.0.0.1:3000` | Open WebUI |
| `Super+Alt+O` | `lai opencode --toggle` | `127.0.0.1:4096` | OpenCode web UI |
| `Super+Alt+M` | `lai mcpo --toggle` | `127.0.0.1:8002` | `mcpo` MCP bridge |
| — | `lai up` / `lai ui` | `127.0.0.1:9090` | llama-swap proxy |
| — | `lai ldr` | `127.0.0.1:5000` | Local Deep Research |
| — | `lai stack up` | `127.0.0.1:8888` | SearXNG |

## Development

```bash
pytest && ruff check .
```
