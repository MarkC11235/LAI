# J.A.R.V.I.S. UI refresh plan

Status: Phases 1–4 done (2026-12-19), apart from the broad visual pass (see Phase 4). Frontend only (`jarvis/web/`), on the
`jarvis-web` worktree branch. No backend or API changes: every view below is
built from endpoints that exist today.

Goal: smoother to use, less clutter, looks better.

## What's wrong now

1. **The right rail takes a whole column on every tab.** It repeats what other
   places show: GPU pills in the title bar, GPU slots on Systems, the core on
   the empty chat screen, and the voice-focus screen. On a phone it needs its
   own dock button ("GPUs").
2. **The core is drawn in three places:** the rail, the empty chat, and voice
   focus. Only voice focus uses it as a centrepiece.
3. **Systems is organised by data source, not by machine.** You get llama-swap
   KPIs, then "GPU slots", then a per-model table, then services, run history
   and logs. To see how a machine is doing you have to combine the rail (host
   CPU/RAM, peers), Systems (GPU slots) and the map.
4. **The Agents tab doesn't say what is happening.** Sessions and swarms are in
   separate tabs. A card shows a state word ("working", "tool running"), the
   repo, the model and a time, but not what the agent is doing, why a worker is
   queued, or which machine it is on. With nothing selected, the detail pane is
   empty.
5. **Switching tabs feels slow.** Each tab is unmounted when you leave it
   (`ErrorBoundary key={activeTab}`), so coming back refetches and shows "--"
   until data arrives.

## Phase 1: drop the right rail

Move each part of the rail somewhere else, then delete `TelemetryRail`:

| Rail part | New home |
| --- | --- |
| Core + status line | A small core (~28 px) in the title bar, in place of the brand dot; clicking it opens voice focus. The full-size core appears only in voice focus and on the empty chat screen. |
| GPU cards, peers, host CPU/RAM, unload buttons | Systems → Machines (Phase 2) |
| Active context & speed | A slim line under the chat composer (context % and last t/s): it belongs to the conversation. |
| Sensors expander | Machine cards (Phase 2) |

- Title-bar centre: replace the per-GPU pills with one dot per machine
  (green / amber when busy / red when down, tooltip with model and temperature).
  Clicking a dot opens that machine on Systems.
- Ctrl+B and the rail toggle button go away. The phone dock loses "GPUs"
  (7 buttons → 6).
- Pages get the reclaimed width: chat column, Agents list + detail, Systems grid.


Recommendation: the small title-bar core, not a corner overlay. A floating
corner core would need every page to leave room for it, and the title bar
already has a free spot.

## Phase 2: Systems by machine

Sections: **Machines** (new default) · **Map** · **Models & runs**.

Machines: one card per machine, from `/api/topology` nodes merged with
`/api/telemetry` (local temps and sensors) and `/api/topology/traffic`:

- Header: name, role, online/offline, link (LAN/Tailscale).
- CPU and RAM bars (plus swap where reported), temps for the local host.
- One row per GPU card: VRAM bar, resident model (J.A.R.V.I.S. marked),
  temperature and power, Unload button.
- **Now:** requests in progress, last t/s, recent request count.
- **Agents here:** coding sessions and mission workers running on this machine
  (`session.target` / `task.resolved_target`), each linking to Agents.
- Services: shown on the machine that runs them (the local host today).
- The llama-swap KPIs shrink to one summary strip above the cards.

Models & runs keeps the per-model table, run history and log stream, with a
machine filter added. The Map is unchanged.

Done. Agents are placed with `agentsByNode` (`utils/topologyAgents.ts`), the
same matching the map uses; topology and traffic polling are shared in
`hooks/useTopology.ts`. The title-bar dots open Machines at that machine. The
stats section's "Live GPU slots" card was removed (its Unload and Refresh live
on the machine cards), and its run-stats poll now runs only while that section
is open.

## Phase 3: an Agents tab that says what is happening

- **One list, grouped by what needs attention**, replacing the Sessions/Swarms
  tabs:
  1. *Needs you*: permission requests, supervision alerts, workers waiting for
     input.
  2. *Working*
  3. *Queued*, with the dispatcher's `wait_reason`
  4. *Finished*, collapsed; hidden items behind the existing toggle.

  A swarm is a group header with a progress bar ("3/5 done", coordinator turn
  8/12), with its workers nested under it. A standalone session is a row on its
  own.
- **Each row is one plain sentence**, built from data the list already has:
  "Tool running · 4 min since progress · HP · qwen-coder",
  "Queued: waiting for an idle machine", "Failed: <error>",
  "Done: <result_summary>". The check-now button and the countdown move into
  the row's overflow menu.
- **Detail header "Now" strip:** current state, time since progress, the last
  tool call (taken from the transcript the detail view already loads), changed
  files, the machine. The transcript stays below it.
- **No selection → overview:** counts per group, the newest supervision events,
  and what's running on each machine.
- Mission board: dependencies shown as a small step list, and notes as a
  timeline. (Not done yet: the board already shows "waits for" and wait
  reasons; left for Phase 4.)

Done. States and sentences come from `utils/agentStatus.ts` (pure); rows from
`AgentRows.tsx`; the overview from `AgentsOverview.tsx`. The list no longer
auto-selects the first session, so the overview is what you see first. Check
now, hide and delete appear on hover (always on phones). Unused styles of the
old cards and tabs are removed in Phase 4.

## Phase 4: smoothness and polish

- Keep tabs mounted after the first visit (hidden, not unmounted), so switching
  back is instant. A tab's polling pauses while it is hidden (pass
  `active={activeTab === …}`).
- Skeleton placeholders instead of "--" while the first load is in progress.
- A short fade or slide between tabs and when a detail pane opens. Respect
  `prefers-reduced-motion`.
- One nav definition used for both the desktop rail and the phone dock
  (today they are two hand-written copies).
- Move repeated inline styles into classes in `styles/`. Use one card style,
  one pill scale and one label style, with fewer all-caps headings.
- Visual pass: a quieter background, consistent spacing, and accent colour only
  where it signals state (busy, alert, J.A.R.V.I.S.).

Done:
- Tabs stay mounted after their first visit (`TabPane`), each in its own error
  boundary. `useTabActive()` pauses the Agents poll, topology and traffic
  polls, run stats and the log stream while their tab is hidden; the core's
  canvas skips frames while not shown. "Inspect" from chat or Systems still
  lands on that session when you return to Agents.
- Tabs fade in (opacity only, so fixed overlays don't shift).
- Placeholders while the Agents list and Machines load.
- `WorkspaceNav` is the one nav list for the rail, the dock and Ctrl+1..6.
- About 280 lines of CSS for removed UI deleted.
- Swarm board: workers grouped into dependency steps, dependencies marked
  done, notes as a timeline (Phase 3 leftover).

Not done: the broad visual pass (inline styles to classes across older views,
fewer all-caps headings elsewhere, background). It needs looking at the
running UI rather than guessing.

## Constraints

- No changes outside `jarvis/web/`. API contracts are unchanged, and
  supervision (watch state, check-now, the `agent_supervision` event,
  surfacing alerts for hidden sessions) keeps working.
- `App.tsx` has an uncommitted startup fix in the main checkout that belongs to
  the backend agent. Keep edits to `App.tsx` small and away from its init
  effect. Move the title bar and nav into their own components, so the two
  changes merge cleanly.
- Each phase is one commit: `tsc -b` and `vite build` pass, then a visual check
  on desktop and phone widths.
