# J.A.R.V.I.S. Multi-Agent Orchestrator — Roadmap Note

## What works today

- **Per-machine compute routing:** `models.py` registers local GPUs (`SYCL0`, `SYCL1`, `ALL`) plus remote Tailscale peers (`HP`, `VICTUS`), and J.A.R.V.I.S. stores per-target coding models in `settings.agent_models_by_target`.
- **Parallel independent tasks:** J.A.R.V.I.S. can launch concurrent OpenCode sessions across `SYCL1`, `VICTUS`, and `HP` via `open_coding_session(project=..., task=..., target=...)` and `CodingSessionWatcher` debriefs the user as each finishes or asks for permission.

## What is needed to make J.A.R.V.I.S. a true orchestrator

To safely run multiple agents on **overlapping tasks in the same repo** or **collaborating on one shared task** (splitting work across `SYCL1`, `VICTUS`, and `HP`, then integrating the result):

1. **Git worktree isolation per coding session (`worktree=True`)**
   - Today every OpenCode session edits the same working copy (`~/projects/<repo>`), so concurrent agents in the same repo can clobber each other's files and tests.
   - Add optional `worktree=True` to `open_coding_session`: create a dedicated branch + worktree (e.g. `~/projects/.worktrees/<repo>-<target>-<id>`), point OpenCode at that worktree directory, record the branch/worktree path in `coding_sessions`, and clean it up after merge/abort.

2. **Mission / task-group state in `jarvis.db`**
   - Add a `missions` table (goal, repo, base branch, status, coordinator thread) linked to child `coding_sessions` (each with a role/subtask, target machine, worktree branch, and completion summary).
   - Expose a clean HUD view in the Agents tab showing a mission's workers side-by-side (`SYCL1`, `VICTUS`, `HP`), their status, and their branch diffs.

3. **Event-driven coordinator wakeup in `CodingSessionWatcher`**
   - Today `CodingSessionWatcher` only posts a debrief message to chat when a session becomes idle; it does not wake J.A.R.V.I.S. back up to take the next orchestration step.
   - When a worker belonging to an active mission finishes (or errors/blocks), trigger a bounded J.A.R.V.I.S. coordinator turn that inspects the worker's diff (`inspect_coding_session`), steers or retries if needed, launches dependent follow-up stages, or—once all workers finish—runs an integration/merge + verification pass and gives the user one unified debrief.

4. **Safe merge & permission boundaries**
   - Keep OpenCode shell/destructive permission approvals strictly human-in-the-loop (no autonomous approval), and require tests + clean diff review before fast-forwarding or merging worktree branches back into the main working copy.
