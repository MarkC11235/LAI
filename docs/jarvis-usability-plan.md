# J.A.R.V.I.S. usability plan

Status: planned (2026-12-16), not started. Follows
[jarvis-supervision-plan.md](jarvis-supervision-plan.md).

J.A.R.V.I.S. often looks frozen or fails to act, and settings are hard to find.
The causes below come from what was seen while building the supervision
features; no logs were reviewed. Phase 1 adds a turn timeline so later causes
come from data.

## Why he seems to freeze

He is working, but nothing says so:

1. **Queued behind an agent on his model.** With one slot, a chat that arrives
   while an agent's long prompt is being read waits for it: 60 s behind a
   44.6k-token prompt (measured 2026-12-16, docs/findings.md). The HUD shows
   only "thinking".
2. **Model loading.** Flash-Next cold-loads in minutes; the HUD knows a load is
   happening (`loading_model`) but gives no estimate.
3. **Background turns.** Coordinator turns (reviews, answering workers, check-ins)
   run for minutes and aren't shown.
4. **The silent notice is easy to miss.** The server already sends `phase:
   "silent"` ("no visible output for N s ..."); the HUD shows it only in the
   status line.

## Why he seems not to act

He is waiting, or stopped:

1. **Approvals you can't see.** `confirm_before_action` defaults to on, and
   pending-action cards appear only in the thread they belong to.
2. **Saying without doing.** A model can announce "I'll launch an agent" and end
   its turn with no tool call.
3. **Quiet mission stalls.** The 8-turn coordinator cap, no idle machine, or a
   worker that asked a question in plain text (TODO.md). The board shows a
   status, not the reason.

## Settings are hard to find

- Mission and agent settings live on the **Models** tab (the lending setting was
  not found there).
- Model assignment is split between Settings and the Systems tab.
- Some settings have no control: `jarvis_idle_minutes`,
  `worktree_check_commands`, `target_tiers`.
- Stale hints, e.g. "Default J.A.R.V.I.S. Model (recommended: qwen4-35b-c0)".

## Phase 1: always say what he's doing

- A live status line on every turn, with the real cause and an estimate:
  "waiting for HP's agent request to finish (~40 s)" (from the map's traffic
  data: his model busy with a request that isn't his), "loading Flash-Next
  (~3 min)", "reading 44k tokens (~60 s)", "thinking (1,200 tokens)",
  "running launch_coding_agent (12 s)".
- Background turns in the agents strip: "J.A.R.V.I.S. reviewing monsters · 2 min".
- Stop and Retry always available; a hard limit ends a stuck turn with a plain
  reason instead of an endless spinner.
- **"Why is he stuck?"**: saves the turn's timeline (request sent, queued,
  prefill, first token, tool calls, end) for diagnosis.

Ask the user for two or three recent freezes (what was asked, what was seen)
before choosing what Phase 2 fixes first.

**Status (2026-12-16): built, needs live testing.**

- Status line: `jarvis/server/turn_status.py`, shown by `TurnActivity`.
  - Before a request starts, llama-swap is polled every 3 s (`/running`, then
    `/upstream/<model>/slots`). This tells "loading" apart from "busy with
    another request". `LLM_INFLIGHT` tells his own background turns apart from
    an agent's requests.
  - Reading progress comes from llama.cpp's `return_progress`. Through
    llama-swap, it sends one chunk per 4096-token batch; a 35k-token prompt
    took 43 s on Flash-Next.
- Background turns: `MissionOrchestrator.active_turns()`, pushed as
  `coordinator_turns` and shown as JARVIS chips in the agents strip.
- Limits:
  - A turn still waiting after `chat_wait_limit_minutes` (default 15;
    Settings > Models) ends with the reason.
  - A started stream with no output for 3 min ends as a stall.
  - Either way, the reason is saved on the reply.
- Retry: `retry: true` on `/api/chat` re-runs the thread's last user message
  and drops the stopped reply.
- Timeline: saved as `meta.timeline` on each reply (the stage, its times and
  the last message for it). It shows live behind "Why?" and later behind
  "Timeline".

Found while starting this phase: tool calls with the wrong argument name
(`prompt` for `task`) became approval cards that could only fail. They are now
checked before the card is made, and the error goes back to the model.

## Phase 2: never fail to act silently

- Pending approvals visible from any thread: badge, toast, voice cue; approve,
  reject, or "always allow this tool".
- Detect "said he'd act but didn't" (an announced action with no tool call):
  offer **[Do it] [Dismiss]**, and tighten the system prompt.
- Mission board: a reason on every waiting task ("queued: HP and Victus busy",
  "waiting for monsters", "needs your approval", "turn limit reached", "asked a
  question").
- Plain-text questions from workers (the `QUESTION:` marker in TODO.md).

**Status (2026-12-16): built, needs live testing.**

- An approved action that fails starts a follow-up turn (`follow_up_action_id`):
  JARVIS sees the tool, arguments and error, and fixes the call or explains.
- Approvals from every thread: a strip above the composer, badges in the
  sessions list, and a toast with a sound. "Always allow" adds the tool to
  `auto_approve_tools`; Settings > General lists them.
- Tool arguments:
  - Unknown arguments (e.g. `branch`) are dropped and reported back to the
    model.
  - Fixed: the `send_to_coding_session` alias pointed the wrong way, so every
    steer message was rejected.
- "Said he'd act but didn't" (`detect_unfulfilled_action`): the reply is marked
  `announced_action` and the HUD offers [Do it] [Dismiss]. The Act-mode hint
  now tells him to call the tool or ask instead.
- Mission board: each queued task has a `wait_reason` set by the dispatcher.
  Plain reasons also cover the approval, question, review and turn-limit states.
- Plain-text worker questions:
  - A worker that ends its turn on a `QUESTION:` line is held as
    `waiting_input` instead of done.
  - JARVIS answers through `update_mission` `steer_task`.

## Phase 3: settings where you'd look

- Tabs by task: **General · J.A.R.V.I.S.** (his model, effort, persona) **·
  Agents & Missions** (orchestrator mode, reviews, lending, model per machine,
  alerts, check commands) **· Voice · Media · Memory**.
- A search box in Settings, and a command-palette entry per setting.
- One plain sentence per setting on what it does; fix stale hints.
- One place to assign models; the Systems map links to it.
- Gear shortcuts from features: mission board → Agents & Missions; map node →
  that machine's model.
- Controls for the settings that have none.

**Status (2026-12-16): built, needs a look in the HUD.**

- Settings tabs: General · J.A.R.V.I.S. · Agents & Missions · Voice · Media ·
  Memory.
- Every setting is described once in `web/src/utils/settingsRegistry.ts`
  (label, one sentence, search words). The search box and the command palette
  ("Settings: ...") read the same list. A test fails if a server setting has no
  entry or no control.
- New controls: away-minutes for lending (`jarvis_idle_minutes`), test commands
  per project (`worktree_check_commands`), and a task size per machine
  (`target_tiers`, set in the per-machine model rows).
- Links: `openSettings(focus)` opens the window at one setting and highlights
  it. It's used by the mission board header, a machine on the architecture
  map, and the Systems tab's model summary. The Systems tab's quick-assign
  buttons stay: they write the same settings.

## Phase 4 (later): health check

One panel listing what's wrong with one-click fixes: a service down, the model
not loaded, a peer offline, opencode auth failing.

## Order

1, then 2 (prioritised by what the Phase 1 timelines show), then 3. 4 when the
others are done.

Phases 1-3 are built. Phase 4 is deferred: other tools already cover
monitoring. Next is `docs/jarvis-chat-clutter-plan.md` (hide finished
agents and swarms, and a usable phone composer), written as a brief for an
agent.
