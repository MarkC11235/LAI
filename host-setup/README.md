# host-setup/

Scripts here are written by the agent (inside the container) for **you** to
review and run on the **host**. The agent can't run anything on the host itself.

Convention:

- One script per change, numbered: `01-install-xpu-smi.sh`, `02-...`.
- Header comment says what it changes, why, and how to undo it.
- `set -euo pipefail`, idempotent where possible, no `curl | bash`.
- Anything that needs root uses `sudo` on the specific lines, not the whole script.

After running one: `ai-box snapshot` so HARDWARE.md reflects the new state,
then tell the agent what happened (paste output if it failed).
