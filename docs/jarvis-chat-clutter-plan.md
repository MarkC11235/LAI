# J.A.R.V.I.S. chat: hide finished work, and a usable phone composer

Status: built 2026-12-17; needs a hand check on the phone (see the end).
Written as a brief for a coding agent.

What differs from the brief:

- Un-hiding happens only when work *restarts*: a finished mission going back to
  running, or a session going from idle to busy. Hiding something that is still
  running sticks; otherwise it would reappear at the next poll.
- Untracked sessions (started outside J.A.R.V.I.S.) have no database row, so
  they get no hide button.
- A mission with a worker waiting on an approval or a question shows in the
  strip even if it was hidden.
- The migration pre-hides old *failed* missions, since the strip didn't show
  those before and now does.
- In the Agents tab, running work and approvals always show; "Show hidden"
  only applies to finished items.

Read `AGENTS.md` and `docs/development.md` first. Run `pytest && ruff check .`
and a web type-check before finishing:

```bash
npm --prefix jarvis/web exec tsc -- --noEmit -p jarvis/web
```

Commit to `main`; the user pushes.

## The problem (as reported)

1. A finished swarm kept cluttering the chat window, and on the phone it takes
   up a lot of space. There's no way to mark agents or swarms as inactive.
2. On the phone, the message box stays one line, so you can't see what you're
   writing.

### Why

- `ActiveAgentsStrip` (`jarvis/web/src/components/ActiveAgentsStrip.tsx`) shows
  every mission whose status is `running`, `reviewing` or `awaiting_user`, with
  one chip per worker. A supervised mission that finishes stays
  `awaiting_user` until it's merged, so a done-but-unmerged swarm stays in the
  strip indefinitely.
  - `buildCoreSwarmNodes` (`jarvis/web/src/core/JarvisCore.tsx`) uses the same
    filter.
  - The Agents tab's active count (`CodingSessionPanel.tsx`, around the
    `["running", "reviewing", "awaiting_user"]` filter) does too.
- The composer (`ChatView.tsx`, `<textarea className="composer-input"
  rows={1}>`) never grows; `.composer-input` in `styles/chat.css` only has a
  `max-height`.

## Decisions already made by the user

- **No auto-hide.** Finished missions and agents leave the chat only when the
  user hides them. Don't add age-based hiding.
- **Enter on the phone adds a new line**; the send button sends. Desktop keeps
  Enter to send and Shift+Enter for a new line.

## Part 1: hide finished agents and swarms

Hiding is a display choice only. It never aborts, merges, cleans up or deletes
anything. A hidden mission can still be merged from the Agents tab, and
J.A.R.V.I.S. can still find it.

### Server

1. **Schema**, in `jarvis/server/db.py`:
   - Add `hidden_at REAL` (nullable) to `missions` and to `coding_sessions`.
     Put it in both `CREATE TABLE` statements, and add migrations in the
     existing `PRAGMA table_info` block (see the `wait_reason` migration on
     `mission_tasks` for the pattern).
   - Allow `hidden_at` in `update_mission`'s allowed fields. Add an equivalent
     setter for coding sessions (e.g. `set_coding_session_hidden(id, hidden)`).
   - `list_missions(..., include_hidden: bool = True)` and
     `list_coding_sessions(..., include_hidden: bool = True)`. Keep the default
     `True` so existing callers (dispatcher, watcher, reconciliation) are
     unaffected.
2. **API**, in `jarvis/server/app.py`:
   - `POST /api/missions/{id}/hide` and `POST /api/missions/{id}/unhide`. Each
     sets or clears `hidden_at` and publishes `mission_updated` with the fresh
     mission.
   - `POST /api/coding/sessions/{id}/hide` and `.../unhide`, publishing
     `coding_session_updated`. That's a new event, so add it to `EVENT_NAMES`
     in `jarvis/web/src/api.ts`. The test
     `test_hud_subscribes_to_every_event_the_server_publishes` fails otherwise.
   - `POST /api/missions/hide-finished`: hides every mission whose status is
     `awaiting_user`, `completed`, `failed` or `aborted`, and every coding
     session that is idle and not part of a running mission. Return the counts
     and publish the updates.
   - `GET /api/missions` and `GET /api/coding/sessions` return `hidden_at` on
     each item; the HUD filters, so no new query params are needed.
3. **J.A.R.V.I.S.'s tools**, in `jarvis/server/tools/__init__.py`:
   - `list_missions` keeps returning hidden missions, but marks them
     (`"hidden": true`), so "what happened with the Monster Survival swarm?"
     still works.
   - Add a `hidden` note to the schema description in `tools/schemas.py`
     ("hidden only means the user cleared it from the chat; it can still be
     merged").
   - He should not hide or unhide things himself; no new tool.
4. **Un-hide on new activity.** If a hidden mission changes status back to
   `running` or `reviewing` (e.g. the user tells him to retry a task), clear
   `hidden_at` so it reappears. Do this in `update_mission`, or where the
   orchestrator sets those statuses. The same goes for a hidden coding session
   that becomes busy again: the watcher's busy-registration loop in
   `watcher.py` is the place.

### HUD

1. **Types and API** (`types.ts`, `api.ts`): add `hidden_at: number | null` to
   `Mission` and `CodingSessionSummary`, plus `hideMission`, `unhideMission`,
   `hideCodingSession`, `unhideCodingSession` and `hideFinished`.
2. **Agents strip** (`ActiveAgentsStrip.tsx`):
   - Skip missions and standalone sessions with `hidden_at`.
   - Finished missions (`awaiting_user`, also `failed`, which the strip
     currently drops) become one compact chip: `✓ <title> · ready to merge`, or
     `✕ <title> · failed`. No worker chips. Clicking it opens the mission in
     the Agents tab.
   - Running missions keep their worker chips.
   - Every mission group and standalone session chip gets a small **×** button,
     "Hide from chat". It calls the hide endpoint. Give it its own
     `aria-label`, stop click propagation so it doesn't also open the item, and
     make the tap target at least 32 px on the phone.
   - Never hide approvals or questions by mistake: the `N APPROVALS` chip has
     no × button. A mission with a task in `waiting_permission` or
     `waiting_input` shows a warning chip instead of being treated as finished.
3. **Core visual** (`buildCoreSwarmNodes` in `JarvisCore.tsx`): skip hidden
   missions and sessions too.
4. **Agents tab** (`CodingSessionPanel.tsx` / `MissionBoard.tsx`):
   - Hidden missions and sessions stay listed but dimmed, with a "Hidden from
     chat" pill and an **Unhide** button.
   - A **Show hidden** toggle above the list; off by default, so hidden items
     disappear from the list too.
   - A **Hide all finished** button calling `hideFinished`.
   - The mission board header gets **Hide from chat / Unhide** next to the
     existing Settings button.
   - Don't count hidden missions in the active count.

### Tests (add to `tests/test_jarvis_server.py`)

- Hide and unhide round-trip on a mission and a coding session: the flag is
  set and cleared, and the right event is published.
- `hide-finished` hides only finished missions and idle standalone sessions. A
  running mission, a mission with a `waiting_input` task, and a busy session
  stay visible.
- A hidden mission returning to `running` is un-hidden.
- `list_missions` (the tool) still returns hidden missions, marked `hidden`.
- The dispatcher still dispatches queued tasks of a hidden running mission:
  hiding must not affect work.

## Part 2: a smaller agents strip on the phone

At the existing mobile breakpoint (`@media (max-width: 900px)` in
`styles/responsive.css`), the strip becomes one tappable summary line,
e.g. `⚡ 2 agents · 1 swarm ready · 1 approval ▸`.

- Tapping it expands the full strip. Remember the expanded or collapsed choice
  in `localStorage`; it starts collapsed.
- Anything that needs the user stays visible in the collapsed line, in amber or
  crimson: approvals, a worker's question, J.A.R.V.I.S. reviewing.
- Background coordinator turns (JARVIS chips) count in the summary.
- Desktop is unchanged.

Implement it as a `compactOnMobile` mode inside `ActiveAgentsStrip`, using CSS
classes rather than JS width checks where possible. `ActiveAgentsStrip` is also
used, with `compact`, in `VoiceFocusHud.tsx`; leave that usage as it is.

## Part 3: the phone composer

All in `ChatView.tsx`'s composer and `styles/chat.css` /
`styles/responsive.css`.

1. **Auto-growing text box:**
   - On every input change, set the textarea's height to `auto` and then to
     `scrollHeight`, capped at about 35% of the visible viewport. Use
     `window.visualViewport?.height` when present, so the on-screen keyboard is
     accounted for. Past the cap it scrolls.
   - Reset the height after sending, and when the draft is cleared or filled
     from a voice transcript (`draftTranscript`).
   - Keep `rows={1}` as the starting size.
   - Desktop gets the same growth, with a cap of about 40% of the window, which
     replaces the current fixed `max-height: 160px`.
2. **Enter on the phone:**
   - Detect a touch-first device with `matchMedia("(pointer: coarse)")`, not
     window width: a narrow desktop window should still send on Enter.
   - On such devices Enter inserts a new line, and only the send button sends.
     Set `enterKeyHint="enter"` there and `"send"` elsewhere.
   - Desktop behaviour stays: Enter sends, Shift+Enter adds a new line.
3. **Shorter placeholder on the phone.** The current placeholders are long
   sentences that get cut off. On the phone use e.g. "Message J.A.R.V.I.S." in
   Act mode and "Plan with J.A.R.V.I.S. (read-only)" in Plan mode. Keep the
   long ones on desktop if wanted.
4. **Fold the toolbar on the phone:**
   - The row under the box (PLAN/ACT, Confirm or Auto, Think: …) becomes one
     compact button showing the current state, e.g. `Act · Confirm · Think
     auto ▾`.
   - Tapping it opens a small sheet or popover with the same three controls.
     Close it on choosing or tapping outside.
   - Desktop keeps the row as it is.
5. Keep the send and attach buttons at least 40 px tall on the phone, and make
   sure the growing box doesn't push them off screen (`align-items: flex-end`
   on `.composer-row`).

## Part 4: less clutter around the chat on the phone

- **"Waiting for your approval in other sessions"** (ChatView,
  `.other-approvals`): on the phone, collapse it to one line, `🛡 2 approvals
  in other sessions ▸`, that expands when tapped. Desktop keeps the full strip.
  The current session's own approval cards stay fully visible.
- **Chat header:** tighten the padding on the phone. The model select can
  shrink to show just the model id. The "dual-card" pill is already hidden on
  phones.
- Check that the "still working", Retry, "Do it" and timeline rows wrap cleanly
  at 375 px wide, and don't overflow.

## Acceptance check (by hand, phone and desktop)

- Hide a finished swarm from its chip: it leaves the chat strip on every
  device at once (via the event), stays in the Agents tab under "Show hidden",
  and can still be merged and unhidden.
- Telling J.A.R.V.I.S. to retry a task in a hidden mission brings it back.
- On the phone, the strip is one line until tapped, but an approval is visible
  without tapping.
- On the phone, a long message grows the box to about a third of the screen.
  Enter adds lines; the send button sends; the box shrinks back after sending.
- On desktop, Enter still sends, and nothing else changes except the hide
  buttons.

## Out of scope

- Auto-hiding by age (explicitly declined).
- The health check (usability plan Phase 4; deferred by the user).
