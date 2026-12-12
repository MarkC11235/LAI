#!/usr/bin/env bash
# 08-bind-hotkeys.sh: register Ubuntu/GNOME keyboard shortcuts for LAI's
# desktop UIs and background toggles.
#
# Changes:  adds four GNOME custom keybindings via `gsettings`:
#             - Super+Alt+J  ->  ~/bin/lai jarvis --desktop-toggle (open/close J.A.R.V.I.S. desktop HUD)
#             - Super+Alt+W  ->  ~/bin/lai webui                   (open Open WebUI; starts if down)
#             - Super+Alt+O  ->  ~/bin/lai opencode --toggle       (toggle OpenCode + open UI on start)
#             - Super+Alt+M  ->  ~/bin/lai mcpo --toggle           (toggle mcpo + open /docs on start)
#           (Override bindings with --jarvis-key / --webui-key / --opencode-key / --mcpo-key.)
# Why:      one-keystroke access to Chat, remote OpenCode, and mcpo while
#           keeping `lai webui`, `lai opencode`, and `lai mcpo` usable in a terminal.
# Undo:     bash ~/projects/LAI/host-setup/08-bind-hotkeys.sh --remove
#
# Prerequisites (one-time):
#   lai opencode --install-service ~/projects
#   lai mcpo --install-service
#
# Run:  bash ~/projects/LAI/host-setup/08-bind-hotkeys.sh
# Safe to re-run (idempotent).

set -euo pipefail

JARVIS_KEY='<Super><Alt>j'
WEBUI_KEY='<Super><Alt>w'
OPENCODE_KEY='<Super><Alt>o'
MCPO_KEY='<Super><Alt>m'
remove_mode=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --jarvis-key)   JARVIS_KEY="${2:?missing key}"; shift 2 ;;
    --webui-key)    WEBUI_KEY="${2:?missing key}"; shift 2 ;;
    --opencode-key) OPENCODE_KEY="${2:?missing key}"; shift 2 ;;
    --mcpo-key)     MCPO_KEY="${2:?missing key}"; shift 2 ;;
    --remove)       remove_mode=true; shift ;;
    -h|--help)      sed -n '2,22p' "$0"; exit 0 ;;
    *)
      echo "usage: $0 [--jarvis-key '<Super><Alt>j'] [--webui-key '<Super><Alt>w'] [--opencode-key '<Super><Alt>o'] [--mcpo-key '<Super><Alt>m'] [--remove]" >&2
      exit 2
      ;;
  esac
done

if ! command -v gsettings >/dev/null 2>&1; then
  echo "FATAL: gsettings not found (this script targets Ubuntu/GNOME)." >&2
  echo "Bind these commands manually in your desktop environment's shortcut settings:" >&2
  echo "  $HOME/bin/lai jarvis --desktop-toggle" >&2
  echo "  $HOME/bin/lai webui" >&2
  echo "  $HOME/bin/lai opencode --toggle" >&2
  echo "  $HOME/bin/lai mcpo --toggle" >&2
  exit 1
fi

SCHEMA='org.gnome.settings-daemon.plugins.media-keys'
BASE='/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings'
PATH_JARVIS="${BASE}/lai-jarvis/"
PATH_WEBUI="${BASE}/lai-webui/"
PATH_OC="${BASE}/lai-opencode/"
PATH_MCPO="${BASE}/lai-mcpo/"
LAI_CMD="$HOME/bin/lai"
if [[ ! -x "$LAI_CMD" ]]; then
  LAI_CMD="$(cd "$(dirname "$0")/.." && pwd)/bin/lai"
fi

current="$(gsettings get "$SCHEMA" custom-keybindings)"

updated="$(python3 -c '
import ast, sys
cur = ast.literal_eval(sys.argv[1]) if sys.argv[1] != "@as []" else []
paths = sys.argv[2:-1]
remove = sys.argv[-1] == "true"
if remove:
    out = [p for p in cur if p not in paths]
else:
    out = list(cur)
    for p in paths:
        if p not in out:
            out.append(p)
print(repr(out) if out else "@as []")
' "$current" "$PATH_JARVIS" "$PATH_WEBUI" "$PATH_OC" "$PATH_MCPO" "$remove_mode")"

if [[ "$remove_mode" == true ]]; then
  gsettings set "$SCHEMA" custom-keybindings "$updated"
  echo "== removed LAI custom keybindings"
  exit 0
fi

gsettings set "${SCHEMA}.custom-keybinding:${PATH_JARVIS}" name 'LAI: Open/Close J.A.R.V.I.S. HUD'
gsettings set "${SCHEMA}.custom-keybinding:${PATH_JARVIS}" command "${LAI_CMD} jarvis --desktop-toggle"
gsettings set "${SCHEMA}.custom-keybinding:${PATH_JARVIS}" binding "$JARVIS_KEY"

gsettings set "${SCHEMA}.custom-keybinding:${PATH_WEBUI}" name 'LAI: Open Chat WebUI'
gsettings set "${SCHEMA}.custom-keybinding:${PATH_WEBUI}" command "${LAI_CMD} webui"
gsettings set "${SCHEMA}.custom-keybinding:${PATH_WEBUI}" binding "$WEBUI_KEY"

gsettings set "${SCHEMA}.custom-keybinding:${PATH_OC}" name 'LAI: Toggle Remote OpenCode'
gsettings set "${SCHEMA}.custom-keybinding:${PATH_OC}" command "${LAI_CMD} opencode --toggle"
gsettings set "${SCHEMA}.custom-keybinding:${PATH_OC}" binding "$OPENCODE_KEY"

gsettings set "${SCHEMA}.custom-keybinding:${PATH_MCPO}" name 'LAI: Toggle mcpo MCP Bridge'
gsettings set "${SCHEMA}.custom-keybinding:${PATH_MCPO}" command "${LAI_CMD} mcpo --toggle"
gsettings set "${SCHEMA}.custom-keybinding:${PATH_MCPO}" binding "$MCPO_KEY"

gsettings set "$SCHEMA" custom-keybindings "$updated"

cat <<EOF
== OK: GNOME shortcuts registered:
  ${JARVIS_KEY}  ->  ${LAI_CMD} jarvis --desktop-toggle
  ${WEBUI_KEY}  ->  ${LAI_CMD} webui
  ${OPENCODE_KEY}  ->  ${LAI_CMD} opencode --toggle
  ${MCPO_KEY}  ->  ${LAI_CMD} mcpo --toggle

Make sure the user units are installed once before pressing the OpenCode/mcpo hotkeys:
  lai opencode --install-service ~/projects
  lai mcpo --install-service
EOF
