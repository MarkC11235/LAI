# Plan: compute nodes (mark-HP now, mark-Victus later)

Status: **plan only, nothing implemented** (written 2026-12-12). Part A needs no
code changes. Part B changes the same files as other work that was in
progress when this was written (`schema.py`, `render.py`, `checks.py`,
`models.py`, tests), so start it only after that work is committed.

## Goal

Use other PCs purely as AI compute: each runs a llama-swap endpoint, and the
main box's llama-swap forwards requests to it. Clients keep using
`127.0.0.1:9090`. Models on a node appear as `<peer>/<model-id>`
(e.g. `hp/qwen35-9b`).

```
opencode / J.A.R.V.I.S. ──► main box llama-swap 127.0.0.1:9090
                               ├── local models (B70s, as today)
                               └── peers:
                                    hp     ──► https://mark-hp.<tailnet>.ts.net:9443 ──► HP llama-swap 127.0.0.1:9090
                                    victus ──► https://mark-victus.<tailnet>.ts.net:9443 (later)
```

Each node runs its own LAI stack with only the proxy: llama-swap and its
models, with no opencode, J.A.R.V.I.S. or Compose. The node's proxy stays on
loopback, and Tailscale Serve publishes it to the tailnet over HTTPS.
llama-swap's `peers:` config on the main box does the forwarding.

## Part A: set up a node (no code changes)

Shown for mark-HP. For Victus, use `hosts/mark-Victus.py` and `victus`.

1. **Hostname.** Run `hostnamectl` and confirm it says `mark-HP`. That name is
   how LAI picks `hosts/mark-HP.py`. If it's different, rename the file or set
   `LAI_REGISTRY` in the service environment.
2. **Repo.** Clone, or pull the latest `main`, into `~/projects/LAI`.
3. **NVIDIA driver and CUDA toolkit.** Check that `nvidia-smi` sees the card.
4. **llama.cpp (CUDA).** The registry expects the binary at
   `~/llama.cpp/build-cuda/bin/llama-server`:
   ```bash
   cmake -S ~/llama.cpp -B ~/llama.cpp/build-cuda -DGGML_CUDA=ON
   cmake --build ~/llama.cpp/build-cuda -j --target llama-server
   ```
5. **llama-swap.** Use the same release as the main box
   (`docs/setup.md` §5) and put it in `~/bin`.
6. **Models.** Download the weights the host registry names into `~/models`.
7. **Registry.** `hosts/mark-HP.py` already exists (`cards={"CUDA0": 7.5}`,
   default `qwen35-9b`). Its MCP/opencode block is harmless on a compute-only
   node and can stay.
8. **Bring it up:**
   ```bash
   lai check && lai gen && lai service
   sudo loginctl enable-linger "$USER"
   lai smoke qwen35-9b        # the node passes its own acceptance ladder first
   ```
9. **Tailscale:**
   ```bash
   bash ~/projects/LAI/host-setup/03-install-tailscale.sh
   sudo tailscale up && sudo tailscale set --operator="$USER"
   tailscale serve --bg --https=9443 http://127.0.0.1:9090
   ```
   Never use `funnel`, and never set `listen_host` to `0.0.0.0`: llama-swap
   has no authentication.
10. **Keep it awake.** As a compute box it must not suspend:
    ```bash
    sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target
    ```
    On the Victus laptop, also set `HandleLidSwitch=ignore` in
    `/etc/systemd/logind.conf`.
11. **Verify from the main box:**
    ```bash
    curl -s https://mark-hp.<tailnet>.ts.net:9443/v1/models
    ```
    MagicDNS names are lowercase.

At this point the node is a working endpoint you can call directly. Part B
makes it appear inside the main stack.

## Part B: LAI code changes (main box)

**B1. Schema (`lai/schema.py`).** Add a `Peer` dataclass and a
`Settings.peers: dict[str, Peer]` field. Each `Peer` has:

- `url`: the node's Tailscale HTTPS URL.
- `registry`: the node's registry file, e.g. `"hosts/mark-HP.py"`, relative
  to the repo root.
- `models`: an optional allow-list of ids; leave it empty to take every
  enabled text model.

The main box reads the node's own registry. Context limits, vision, reasoning
fields and output caps then come from a single definition, so opencode's view
of a peer model can't drift from what the node actually serves.

**B2. Loading (`lai/registry.py`).** `load()` resolves each peer's registry
file and stores its active text models on `Registry` as
`peers: tuple[PeerModels, ...]`. Doing it here keeps `render.py` pure. A
missing peer registry file is a `LaiError` at load time, not a check rule.

**B3. llama-swap config (`render.llama_swap_config`).** Emit:
```yaml
peers:
  hp:
    proxy: https://mark-hp.<tailnet>.ts.net:9443
    models: [qwen35-9b]
```
Use an explicit `models:` list rather than `catalog:`, so the registry stays
the source of truth and `lai gen --dry-run` shows exactly what routes where.

**B4. opencode config (`render.opencode_config`).** Add peer models to the
existing provider under qualified keys such as `hp/qwen35-9b`, with names like
`Qwen3.5-9B · mark-HP`. Reuse `opencode_model_entry()` on the node's `Model`
objects. No existing routing key changes; these are new keys only.

**B5. Checks (`lai/checks.py`).** All warnings, because none has a recorded
failure yet:

- **Peer key format:** the key must be alphanumeric with no `/`.
- **Peer URL:** warn if it isn't `https://` on `*.ts.net` or `100.64.0.0/10`.
- **Id collisions:** warn if a peer model id equals a local id. An unqualified
  request would silently go to the local model (the wrong-model failure class).
- **Client defaults:** warn if `default_model` or `small_model` is a peer
  model. If the node is off, opencode can't start a session.
- Register each rule (`test_every_rule_is_registered`).

**B6. CLI and proxy.**

- **`lai ls` / `lai status`:** add a peers section that probes each peer's
  `/health` through `lai/proxy.py` and shows whether it's reachable.
- **`lai smoke hp/qwen35-9b`:** should work through the main proxy and test
  the full network path. Check that the smoke code accepts a `/` in the id.

**B7. Tests.**

- **`conftest.make_registry`:** extend it to build peers.
- **`test_render`:** the peers YAML block, the qualified opencode keys, and a
  peer model with vision.
- **`test_registry`:** loading a peer registry, and an error for a missing one.
- **`test_checks`:** one trigger test and one clean test per new rule.
- Finish with `pytest && ruff check .`

**B8. Docs.**

- **`lai/schema.py`:** field docs for `Peer` and `Settings.peers`.
- **`docs/setup.md`:** a "Compute node" section (Part A) and a minimum
  llama-swap version in §5.
- **`docs/operations.md`:** "Adding a node" and the `<peer>/<id>` naming.
- **`docs/remote-access.md`:** the node's `:9443` row in the ports table and a
  security-model note.
- **`docs/development.md`:** the code map.

**B9. Main box registry (`models.py`):**
```python
peers={"hp": Peer(url="https://mark-hp.<tailnet>.ts.net:9443", registry="hosts/mark-HP.py")}
```
Then `lai check && lai gen --dry-run`, review the diff,
`lai gen && lai restart`, and `lai smoke hp/qwen35-9b`.

## Verify before or while building

1. **llama-swap version on the main box.** `peers:` is recent, and the
   llama-swap docs (`docs/config.example.yaml` upstream) don't say which
   release added it. Check `llama-swap --version` and the release notes, and
   upgrade if needed. Upgrading can also move the `/running` and `/logs`
   endpoints LAI uses.
2. **Peers and the matrix router.** Peer models aren't in any co-residency set,
   and llama-swap treats models outside every set as "run alone". If that also
   applies to peers, requesting `hp/...` could unload the local B70 models.
   This needs a live test, and it decides whether `coresidency_router` must
   list peers explicitly.
3. **opencode and slashes in model keys.** Confirm opencode handles
   `llama-swap/hp/qwen35-9b`, i.e. it splits on the first `/` only. If not,
   use a separate provider per peer.
4. **J.A.R.V.I.S. model picker.** Check whether it lists models from
   `/v1/models` (peer models would appear automatically) or from the registry.
5. **ai-box.** Tailnet egress from ai-box was blocked on 2026-12-12. Agents in
   it should still reach peers through the host's llama-swap, but confirm the
   host proxy is still reachable from inside ai-box.

## Optional hardening (phase 2)

Add `Settings.api_keys_env` so `lai gen` writes
`apiKeys: ["${env.LAI_SWAP_KEY}"]` into the node's llama-swap config. The key
lives in `~/.config/lai/swap.key` (chmod 600) and reaches llama-swap through
the systemd unit's `EnvironmentFile=`. The main box's peer entry sends it as
`apiKey: ${env.LAI_PEER_HP_KEY}`. That gives the node real authentication
instead of relying on the tailnet alone. Open question: the llama-swap docs
don't say whether `apiKeys` also protects the UI and admin routes.

## Adding Victus later

Repeat Part A with `hosts/mark-Victus.py` (`CUDA0: 5.6`), including the lid
and sleep settings in step 10. Then add one entry to `Settings.peers`:
```python
"victus": Peer(url="https://mark-victus.<tailnet>.ts.net:9443", registry="hosts/mark-Victus.py")
```
Its models appear as `victus/<id>`.
