# J.A.R.V.I.S. active supervision plan

Status: Phases A, B and C done; C verified live, A and B not yet (2026-12-16). Follows
[jarvis-orchestrator-plan.md](jarvis-orchestrator-plan.md).

## Problem

When J.A.R.V.I.S.'s model needs both cards (`glm53-flash`, `qwen38-flash-next`),
missions run their workers on the peers (`mark-HP`, `mark-Victus`), and the
main box sits idle. The coordinator wakes only when a worker fails or when
every worker has finished (`MissionOrchestrator.on_session_completed`). A worker
that finishes successfully unlocks its dependents without anyone looking at its
work, and a worker that ends its turn with a question is counted as done.

That idle time is free: the model is resident either way, and with the prefix
cache a short coordinator turn costs well under a minute on GLM-5.3-Flash
(15 tok/s decode, 0.22 s TTFT on a cache hit; see [findings](findings.md)).

## Phase A: make the coordinator work on a slow reasoning model

`_run_coordinator_llm` sent `max_tokens: 500` with a 90 s timeout, and no
reasoning effort.

- With GLM on `high`, 500 tokens can be spent entirely on reasoning, leaving
  an empty reply and a fallback debrief.
- A cold call (system prompt plus coordinator tool schemas) prefills at
  ~200 tok/s before decoding, so 90 s is too short.
- No effort meant the server default for every wakeup.

Changes:

- Effort per trigger: routine wakeups `low`, wakeups that need judgement
  (`task_failed`, `all_tasks_finished`, later `task_review`) `high`. Sent through
  `resolve_reasoning_kwargs` so each model gets its own template's values.
- Token budget large enough for reasoning plus the reply.
- Timeout sized for a cold prefill plus a full budget at ~12 tok/s.
- The prompt keeps its stable parts (system prompt, tool schemas) first and the
  mission status last, so consecutive coordinator calls reuse the prefix cache.
- Wakeups run as background tasks (`MissionOrchestrator._spawn_wakeup`), still
  single-flight per mission through its lock. They were awaited inside the
  watcher's poll loop, where the old 90 s timeout bounded the stall; with
  minutes per round, permission alerts and completion notices would have
  stopped meanwhile. `drain()` waits for them (tests), `cancel_pending()` runs
  at shutdown.

Done (2026-12-16): `coordinator_request_options` in `orchestrator.py`
(4096-token budget, effort per trigger), a 600 s read timeout, and background
wakeups. Not yet verified against the live model: a real coordinator turn on
`glm53-flash`.

Open question: chat turns and coordinator turns use different tool lists, so
on one slot they evict each other's prefix cache. Offering the coordinator the
chat tool list (and rejecting non-coordinator calls, as it already does) would
share the prefix. Measure before changing.

## Phase B: review each task before its dependents start

Done (2026-12-16), not yet verified live.

- A successful worktree task moves to `in_review` (not `done`), and the
  coordinator wakes with trigger `task_review` and a brief: the task's
  instructions, the worker's final message, changed files, and what waits on
  it. Its dependents stay locked. Tasks without a worktree skip review (no
  diff). Setting `review_mission_tasks` (default on) controls it.
- `run_worktree_checks` (`jarvis/server/checks.py`) runs the project's checks
  in the worktree: `worktree_check_commands[project]` from settings, else
  detected (`test.sh`, `make test`, a real `npm test`, pytest, ruff). CPU only,
  300 s per command, process group killed on timeout; a missing tool (exit
  126/127) is reported, not counted as a failure. The model never supplies a
  command. The commands run the worker's code, which the worker already ran
  through OpenCode's bash tool, so this adds no capability.
- `review_mission_task(mission_id, role, verdict, feedback)`: `approve` marks
  the task done and dispatches its dependents; `revise` sends the feedback to
  the same worker session (at most `MAX_REVIEW_ROUNDS` = 2 per task) and the
  task is reviewed again when it finishes; `reject` fails it, after which
  `update_mission(retry_task=...)` can requeue it.
- A review never stalls a mission: if the coordinator ends its turn without a
  verdict (model unset, unreachable, or it forgot), the task is approved with a
  log warning, as it would have been before reviews existed.
- A thorough review can spend all `MAX_COORDINATOR_TOOL_ROUNDS` on checks. Its
  last round then offers `review_mission_task` alone, so the verdict still has
  a slot. Seen 2026-12-17: with no tools left, Flash-Next wrote the verdict as
  Qwen XML in its reply, which was posted to the chat while the task was
  approved by default and its feedback lost. A call written as text
  (`jarvis/server/text_tool_calls.py`) now runs if its tool was offered that
  round, and the markup is never posted.
- Reviews and worker questions don't count against `coordinator_turns`; each
  is tied to one task event and bounded, and counting them would exhaust an
  8-turn budget halfway through a 10-task mission.
- When the last task's review settles it, the normal `all_tasks_finished` turn
  runs (merge in autonomous mode), unless the reviewer already finished the
  mission.
- A task still in review across a server restart gets its review restarted.
- A completion for a task that is no longer working (in review, done, failed)
  is ignored as stale.
- HUD toggle: Settings → "Review Each Agent Task Before Dependents Start". It
  is read at each task completion, so it applies to running missions; tasks
  already in review still finish their review.

Cost: one coordinator turn per task, a few minutes each on GLM-5.3-Flash. They
run while the peers work on other tasks, but on one slot they queue with chat
turns.

## Phase C: workers can ask questions

Done early (2026-12-16), after a live failure: the `balance` worker on HP asked
through OpenCode's `question` tool, its session sat `busy` for hours, and
J.A.R.V.I.S.'s `send_to_coding_session` reply only queued behind the unanswered
question.

- OpenCode (this API generation) lists questions at `GET /question` (`{id,
  sessionID, questions: [{question, header, options: [{label, description}],
  multiple?}], tool}`); `POST /question/{id}/reply` takes `{"answers": [[label,
  ...], ...]}`, one list per question; `POST /question/{id}/reject` dismisses.
  Listing and reply are verified live (the coordinator answered the HP worker);
  reject is not yet.
- The watcher alerts once per question ("worker asks: ... Options: ..."), sets
  the mission task to `waiting_input` (dependents stay locked), and wakes the
  coordinator with trigger `worker_question` and the question in its prompt.
- `answer_coding_question` (chat and coordinator) picks option labels, matching
  case-insensitively or by unique prefix, or sends free text; `reject=true`
  dismisses.
- `send_to_coding_session` refuses a session with a pending question and points
  at `answer_coding_question`, instead of queueing a prompt nobody reads.
- A busy session blocked on a permission or question no longer flips its task
  back to `running` each poll, and is never treated as finished.
- Session lookup accepts an unambiguous shortened id (`ses_d82c26`).
- Not done: the `QUESTION:` end-of-turn marker for agents that ask in plain
  text instead of using the tool.

## Phase D: periodic check-ins

- The watcher polls every 3 s already. A cheap signal filter wakes the model
  only on: a stall (busy, no new messages for N minutes), the same tool error
  repeated, the same tool call looping, or elapsed time over budget; plus a
  baseline check every 15 minutes.
- The coordinator may do nothing, steer the worker, or abort and retry.
- Check-ins get their own budget, separate from `coordinator_turns`, and a
  global lock keeps one coordinator call in flight across missions (one slot).

## Phase E: measure batching

Measure aggregate and per-sequence decode at 1, 2 and 4 sequences with
`llama-batched-bench`, which needs building in `~/llama.cpp-qwen4`. Estimate
before measuring: 2 slots about 1.4-1.7x aggregate (10-12 tok/s each), 4 slots
about 2x (6-8 tok/s each). Decode is overhead-bound (26 ms of weight reads
against 67 ms measured), which batching amortises, but each sequence routes to
its own 8 of 288 experts, so expert reads grow almost linearly.

## Phase F: a local worker slot (only if Phase E shows a gain)

**Needs live testing (built 2026-12-16, untested):** the `JARVIS` target and `lend_jarvis_model`.
Check that an overnight mission puts a third task on his model only while you're away and HP and
Victus are busy, that nothing is evicted, and that his reviews still run.

Tried 2026-12-16 on Flash-Next: two slots measured slower in total and didn't stop a chat stalling
behind an agent's long prompt (docs/findings.md), so it runs one slot. Done instead: the `JARVIS`
coding target lends his whole model to one agent, automatically only while the user is away
(`lend_jarvis_model`: off | when_idle | always, `jarvis_idle_minutes`, default 20) and the peers are
busy. A task that names `JARVIS` may use it anytime unless lending is off. The original plan:


- `parallel=2` with a unified KV pool and a per-slot limit; JARVIS pinned to
  slot 0 with `id_slot`.
- Free ~0.75 GiB of VRAM per extra 64k slot. Host RAM is already at 3-8 GiB
  free, so this probably means a smaller context, not more experts in RAM.
- A local `JARVIS` target in `select_target_for_task` for low and medium tasks.
- opencode's `small_model` must not be a model that evicts GLM (titles would
  unload it).

Limits on more slots:

- Memory: each 64k slot needs ~0.75 GiB of VRAM. The 128 GB RAM upgrade in
  `TODO.md` is what makes 4+ slots possible.
- Prefill blocks decode: the server batches all slots, so while one slot
  prefills, each step takes ~5 s (a 1024-token ubatch at ~200 tok/s) and the
  other slots get one token per step. Agents prefill after nearly every tool
  call. There is no slot priority in this build.
- Context is divided across slots unless the KV pool is unified.

## Order

A, then B with `run_worktree_checks`, then C, then D. E can run whenever the
model can be spared for ~10 minutes; F depends on it.
