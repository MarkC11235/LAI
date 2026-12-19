# J.A.R.V.I.S. core constellation plan

Status: Phases 1–3 done (2026-12-19). Conversation panel opens by default (decided). Frontend only (`jarvis/web/`), on
the `jarvis-core` worktree branch. Follows
[jarvis-ui-refresh-plan.md](jarvis-ui-refresh-plan.md).

Goal: the voice HUD (the full-screen core page) shows J.A.R.V.I.S. as the hub of
the cluster. The core sits in the middle with every machine around it. Live
links show what each machine is doing, and his own link stands out.

## Today

`VoiceFocusHud` is two columns: the core (with an agents strip under it) and
the conversation feed. The core draws "swarm beacons" for active agents inside
its own canvas, but machines aren't shown, and you can't tell which agent runs
where.

All the data the new view needs already exists; no backend change:

| Need | Source |
| --- | --- |
| Machines, their GPUs, which card runs J.A.R.V.I.S. (`card.jarvis`) | `/api/topology` (`useTopology`) |
| What is generating, per model and machine; J.A.R.V.I.S.'s in-flight requests (`jarvis_inflight`, `jarvis_models`) | `/api/topology/traffic` (`useTopologyTraffic`, 2 s) |
| Agents per machine, with state (running, question, approval, review) | `agentsByNode()` in `utils/topologyAgents.ts` |
| Background coordinator turns ("reviewing monsters · 2 min") | `coordinatorTurns`, already passed to the HUD |

## Layout

```
                 ┌──────────┐
                 │ HP       │
                 │ ▮▮ qwen  │
                 └────┬─────┘
                      │ ≈≈ 2 agent strands
  ┌──────────┐   ╭────┴────╮   ┌──────────┐
  │ Victus   ├───┤  CORE   ├━━━┥ desktop  │  ━━ J.A.R.V.I.S. link
  │ idle     │   │  ◉◉◉    │   │ SYCL0 ★  │     (thick, core colour,
  └──────────┘   ╰─────────╯   └──────────┘      particles inbound)
          status line · speak button
                                   [conversation panel ▸]
```

- **Stage:** the core in the centre. Machines sit on an ellipse around it,
  spread evenly from the top, leaving the bottom free for the status line and
  speak button. They are drawn as one SVG layer (links) under absolutely
  positioned HTML cards (machines), so text stays sharp and clickable.
- **Machine card:** name and status dot, one mini VRAM bar per GPU with its
  model's short name, and the agent count. The card holding J.A.R.V.I.S.'s
  model gets a ★ and a halo in the core's colour. Clicking a card closes the
  HUD and opens Systems → Machines at that machine. Offline machines are dimmed,
  and their link is dashed.
- **Conversation:** moves to a collapsible panel on the right. It is open by
  default while he's talking, and a toggle lets the constellation fill the
  screen. Pending-action confirmations stay pinned at the bottom.

## Links

All links are curved SVG paths from the core's rim to the card, drawn in
three layers:

1. **Machine link** (one per machine): thin cyan if online, dashed grey if
   offline. It brightens and pulses (moving dashes) while that machine is
   generating; speed follows traffic.
2. **Agent strands** (one per active agent on that machine): fanned either side
   of the machine link, coloured by state: amber running, cyan review, crimson
   approval/question. A small chip at the card end names the role or repo;
   clicking it opens that agent. Above 5 agents: 5 strands plus "+N".
3. **The J.A.R.V.I.S. link**, to the machine (and card) serving his model:
   - Thicker, double-stroked, in the core's current state colour (cyan idle,
     amber thinking or loading, green listening, red alert), so it changes with
     him.
   - Particles flow along it toward the core while he has requests in flight
     (`jarvis_inflight > 0`) or is streaming.
   - A label on the link: model short name, last t/s, and his background work
     from coordinator turns ("reviewing monsters · 2 min").
   - If his model is split across machines, every machine involved gets the
     style.

The core stops drawing its internal swarm beacons here, since the strands now
show the agents. The beacons stay in the small core on the empty chat screen.

## Phases

1. **Stage and machines.** `CoreConstellation` component: ellipse layout,
   machine cards, machine links, the J.A.R.V.I.S. link (static style), and
   click-through to Systems. Conversation becomes the collapsible right panel.
   The HUD gets the telemetry timestamp (one prop through `ChatView`) so
   topology refreshes with telemetry pushes.
2. **Live links.** Agent strands with chips and overflow; traffic pulses on
   machine links; inbound particles and the label on the J.A.R.V.I.S. link;
   coordinator turns on his label. Replaces the agents strip in the HUD.
3. **Phone and polish.** On narrow screens machines sit in a compact arc above
   and below the core with shorter links, and the conversation is a bottom
   sheet. Links draw in when the HUD opens. `prefers-reduced-motion` turns
   pulses and particles into static colour, and animation pauses when the page
   is hidden.

As built, after review: links are conduits that run into the core (his to its
heart); machines are emblems sized by RAM + VRAM, evenly spaced on a circular
orbit that turns slowly (the layers are rotated, not re-rendered); names hang
off the emblem away from the core, or sit under it on phones.

Each phase is one commit; `tsc -b` and `vite build` pass; looked at on desktop
and phone widths.

## Constraints

- No changes outside `jarvis/web/`; API contracts unchanged.
- SVG and CSS animation only (`stroke-dashoffset`, `offset-path`) for links;
  the core keeps its canvas. No new dependencies.
- Up to ~6 machines and ~20 agents must stay readable. Beyond that, strands
  collapse to counts.
