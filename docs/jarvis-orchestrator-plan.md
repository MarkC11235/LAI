# J.A.R.V.I.S. Mini-Swarm Orchestrator Plan

Goal: Let J.A.R.V.I.S. (resident on `SYCL0`) act as a true multi-agent coordinator that plans, dispatches, monitors, and integrates **mini-swarms** of OpenCode coding agents across your local and Tailscale compute fleet (`SYCL1`, `VICTUS`, `HP`, plus any future peers).

---

## Supported Workload Modes

1. **Separate tasks in parallel** (already works; enhanced with queueing):
   Multiple unrelated tasks across different repos or disjoint branches running concurrently on `SYCL1`, `VICTUS`, and `HP`.
2. **Overlapping tasks in the same repo** (enabled by Phase 1):
   Each worker gets its own isolated `git worktree` + branch so concurrent agents never clobber each other's files, git status, or test runs.
3. **One shared task / staged mini-swarm** (enabled by Phases 2–4):
   J.A.R.V.I.S. breaks one goal into a small DAG of subtasks (e.g., *backend on `SYCL1`*, *UI on `VICTUS`*, *tests/docs on `HP`*, followed by an *integration/review* step), dispatches ready workers, wakes up automatically as workers finish or fail, coordinates handoffs, checks for merge conflicts, and gives you one unified debrief.

---

## Orchestrator Modes & Complexity-Aware Node Routing

### Two execution modes (`orchestrator_mode`)
Configurable globally in J.A.R.V.I.S. Settings and overridable per mission:
- **`supervised` (locked down, default):** Workers run in isolated worktrees, J.A.R.V.I.S. checks `git merge-tree` conflicts and posts a unified debrief, and **final branch merges into the repo require human click/confirmation** in the HUD or chat.
- **`autonomous` (full-auto):** J.A.R.V.I.S. automatically merges clean, non-conflicting worktree branches, cleans up merged worktrees, and runs verification passes on its own—only escalating to you on merge conflicts, repeated failures, or OpenCode permission prompts.

### Complexity-aware fleet scheduling (`complexity` + 1 active worker per slot)
- Enforces **at most 1 active coding agent per machine/GPU slot** (`SYCL1`, `VICTUS`, `HP`) because each `llama-server` runs `--parallel 1`; overflow tasks wait in `queued` and auto-dispatch when a slot frees up.
- Each task carries a `complexity`: **`high`** | **`medium`** | **`low`** (or an explicit `target` override):
  - **`high`** (complex architecture, subtle bugs, integration/conflict fixes): routes to the strongest tier (`SYCL1` → `VICTUS`) and queues for a strong node instead of downgrading to a weak/2-bit node.
  - **`medium`** (standard feature work): picks the strongest currently idle online node (`SYCL1` → `VICTUS` → `HP`).
  - **`low`** (tests, docs, formatting, read-only audits): prefers lightweight/helper nodes (`HP` first) to keep `SYCL1`/`VICTUS` free for hard tasks, overflowing to `VICTUS`/`SYCL1` if `HP` is busy or offline.
- Target capability tiers are auto-inferred from model specs (context/VRAM/quant) and editable in J.A.R.V.I.S. Settings (`target_tiers`).

---

## Architecture Overview

```text
User ("Build feature X using a swarm")
  │
  ▼
J.A.R.V.I.S. Coordinator (SYCL0 — always resident)
  ├── create_mission(goal, project, tasks=[...])
  ├── Mission Scheduler (max 1 active worker per GPU slot; queues overflow)
  │     ├── SYCL1  (qwen4-35b-c1)      ──► OpenCode session in .jarvis-worktrees/<repo>/m1-backend
  │     ├── VICTUS (victus/qwen4-35b)  ──► OpenCode session in .jarvis-worktrees/<repo>/m1-frontend
  │     └── HP     (hp/qwen4-35b)      ──► OpenCode session in .jarvis-worktrees/<repo>/m1-tests
  │
  ├── CodingSessionWatcher (polls every 3s)
  │     ├── Surfaces permission prompts immediately (human-in-the-loop)
  │     ├── Marks finished tasks, unlocks dependent DAG tasks automatically
  │     └── Wakes J.A.R.V.I.S. coordinator on worker failure or stage/mission completion
  │
  └── Integration & Review
        ├── Zero-side-effect conflict dry-run (`git merge-tree --write-tree`)
        ├── Unified debrief to user (voice + chat + Mission Control HUD)
        └── Human-approved merge & worktree cleanup
```

---

## Phase 1 — Git Worktree Isolation

**Files:** `jarvis/server/worktrees.py` (new), `jarvis/server/db.py`, `jarvis/server/tools/coding.py`, `jarvis/server/tools/schemas.py`, `jarvis/server/tools/__init__.py`, `jarvis/server/app.py`

- **Worktree location:** `<projects_root>/.jarvis-worktrees/<repo>/<slug>-<shortid>`
  - Stays strictly inside `projects_root`, so OpenCode's directory scoping and J.A.R.V.I.S.'s `read_project_file` / `inspect_project_git` security boundaries stay intact without loosening path confinement.
  - Branch naming: `jarvis/<slug>-<shortid>` branched off the repo's current `HEAD` (recording `base_ref` / `base_commit`).
- **Worktree operations (`jarvis/server/worktrees.py`):**
  - `create_worktree(repo_dir, projects_root, slug)` — validates clean git repo, creates branch + worktree, returns `{worktree_dir, branch_name, base_branch, base_commit}`.
  - `inspect_worktree(repo_dir, worktree_dir, base_commit)` — returns commits since `base_commit`, uncommitted status, diff stat, and a zero-side-effect merge conflict check via `git merge-tree --write-tree`.
  - `merge_worktree(repo_dir, branch_name)` — verifies main working copy is clean, merges `--no-ff` (or fast-forward), returns merged commit or conflicting file list.
  - `remove_worktree(repo_dir, worktree_dir, branch_name, delete_branch=False)` — `git worktree remove` + optional branch cleanup.
- **Database schema migration (`jarvis/server/db.py`):**
  - Extend `coding_sessions` with nullable columns: `repo_dir`, `worktree_dir`, `branch_name`, `base_commit`, `target`, `mission_id`, `role`.
- **Tool updates:**
  - `open_coding_session` gains optional `worktree: bool = False`. If another active session is already running in the same git repo and `worktree` wasn't explicitly set to `False`, J.A.R.V.I.S. can auto-isolate (or default `worktree=True` inside missions).
  - Add read-only `inspect_worktree_diff` tool and REST endpoints (`GET /api/coding/sessions/{sid}/worktree`, `POST /api/coding/sessions/{sid}/merge`, `POST /api/coding/sessions/{sid}/cleanup`).

---

## Phase 2 — Missions, Task DAG & Fleet Scheduler

**Files:** `jarvis/server/db.py`, `jarvis/server/missions.py` (new), `jarvis/server/tools/missions.py` (new), `jarvis/server/tools/schemas.py`, `jarvis/server/app.py`

- **New SQLite tables in `jarvis.db`:**
  - `missions`: `id`, `thread_id`, `title`, `goal`, `repo_dir`, `base_branch`, `base_commit`, `mode` (`supervised` | `autonomous`), `status` (`running` | `reviewing` | `awaiting_user` | `completed` | `failed` | `aborted`), `coordinator_turns`, `max_turns` (default `8`), `summary`, `created_at`, `updated_at`, `completed_at`.
  - `mission_tasks`: `id`, `mission_id`, `role`, `title`, `prompt`, `complexity` (`high` | `medium` | `low`), `target` (`SYCL1` | `VICTUS` | `HP` | `auto`), `resolved_target`, `model_id`, `depends_on_json`, `use_worktree`, `opencode_session_id`, `worktree_dir`, `branch_name`, `status` (`queued` | `running` | `waiting_permission` | `done` | `failed` | `aborted`), `result_summary`, `changed_files_json`, `error`, `created_at`, `updated_at`, `completed_at`.
  - `mission_notes`: `id`, `mission_id`, `author`, `content`, `created_at` — shared contract/interface scratchpad injected into downstream tasks.
- **Fleet scheduler (`MissionManager`):**
  - Enforces **at most 1 active worker per machine/GPU slot** (`SYCL1`, `VICTUS`, `HP`) because each `llama-server` runs `--parallel 1`.
  - `target="auto"` selects the highest-capability **online & idle** compute slot (default preference order: `SYCL1` → `VICTUS` → `HP`, skipping unreachable peers from `telemetry.snapshot()`).
  - Any ready tasks beyond currently free slots stay `queued` and auto-dispatch the moment a slot frees up.
  - Validates acyclic `depends_on` references before creating the mission.
- **New J.A.R.V.I.S. tools:**
  - `create_mission(project, goal, tasks=[{role, title, prompt, target?, depends_on?, worktree?}])`
  - `get_mission_status(mission_id?)` — full worker states, notes, changed files, and pairwise conflict check.
  - `list_missions(status?, limit?)` — recent missions with status and task progress, for finding mission IDs.
  - `update_mission(mission_id, add_tasks?, steer_task?, retry_task?, post_note?, status?)`
  - `abort_mission(mission_id)`

---

## Phase 3 — Event-Driven Coordinator Loop

**Files:** `jarvis/server/orchestrator.py` (new), `jarvis/server/watcher.py`, `jarvis/server/chat.py`, `jarvis/server/config.py`

- **Watcher integration (`CodingSessionWatcher`):**
  - When a session linked to a `mission_task` finishes (or hits an error):
    1. Persist `mission_tasks` completion (`done`/`failed`, `result_summary`, `changed_files`, `error`).
    2. Immediately run `MissionManager.dispatch_ready(mission_id)` so unlocked downstream DAG tasks start without waiting for an LLM round-trip.
    3. Trigger `MissionOrchestrator.on_task_event(mission_id, task_id, event)` if:
       - A task **failed** (J.A.R.V.I.S. can inspect, retry, or reassign to a stronger/healthy machine), OR
       - **All tasks** in the mission have reached a terminal state (`done`/`failed`/`aborted`).
- **Bounded Coordinator Turn (`MissionOrchestrator`):**
  - Acquires a per-mission `asyncio.Lock` and checks `coordinator_turns < max_turns`.
  - Runs a tool-enabled turn on `SYCL0` (`settings.default_model`) with a focused coordinator context: mission goal, every worker's role/target/branch/summary/diff-stat, `git merge-tree` conflict report, and `mission_notes`.
  - J.A.R.V.I.S. can call `inspect_coding_session`, `inspect_worktree_diff`, `update_mission` (to spawn a fix/integration task or steer a worker), or finish and post **one unified spoken + chat debrief** telling you the mission is ready to review & merge.
  - **Safety guardrails:**
    - Hard `max_turns` cap (default `8`) prevents runaway autonomous loops.
    - OpenCode permission approvals stay **strictly human-in-the-loop** (surfaced immediately with `[MISSION · ROLE · TARGET]` badge).
    - Merging worktree branches into the main repo requires explicit human click in the HUD (or explicit user command in chat).

---

## Phase 4 — Mission Control HUD UI

**Files:** `jarvis/web/src/components/MissionBoard.tsx` (new), `jarvis/web/src/components/CodingSessionPanel.tsx`, `jarvis/web/src/types.ts`, `jarvis/web/src/api.ts`, `jarvis/web/src/App.tsx`, `jarvis/web/src/styles/agents.css`

- **Mission Control panel inside the Agents tab:**
  - Active & recent Missions list with goal, progress bar (`2/3 done`), and status pill.
  - **Per-machine worker cards** showing role, target badge (`SYCL1` / `VICTUS` / `HP`), status (`queued` / `running` / `approval` / `done` / `failed`), worktree branch, and `+add/-del` file counts.
  - Clicking any worker card focuses its live OpenCode transcript & tool calls right below/beside it.
  - Shared **Mission Notes** drawer + **Conflict Check** indicator (`Clean merge` vs conflicting files).
  - Action bar: **Merge All Ready Branches**, **Cleanup Worktrees**, **Abort Mission**.
- **Real-time sync:** SSE events (`mission_created`, `mission_updated`, `mission_completed`) keep desktop Electron + mobile PWA updated live without polling lag.

---

## Implementation Order & Verification

1. **Phase 1 (Git worktrees)** + unit tests (real temp git repos testing worktree creation, concurrent edits, `merge-tree` conflict detection, merge, and cleanup).
2. **Phase 2 (Missions DB + DAG scheduler + tools)** + unit tests (dependency unlocking, per-machine slot concurrency cap, `target="auto"` fallback when a peer is offline).
3. **Phase 3 (Watcher hook + bounded coordinator wakeup)** + unit tests (mocked `llama-swap` + OpenCode verifying failure retry, stage handoff, `max_turns` cap, and unified debrief).
4. **Phase 4 (Mission Control HUD)** + `tsc -b && vite build` + live 3-machine smoke mission (`SYCL1` + `VICTUS` + `HP`) on a scratch branch.
