# JARVIS Architect mode and parallel Mistral workers

**Status — deferred until Mistral 5 Nano works as a single OpenCode agent.**
This is a proposed rollout. Check off each item only after recording evidence.

**Goal.** Give JARVIS one development assignment. DeepSeek V4.1 Flash designs
the plan, independent Mistral 5 Nano sessions implement it, and DeepSeek
reviews the integrated result. Measure success by how quickly we get a
tested change that passes review and how often Mark has to intervene.

## Operating model

| Stage | Resident model on both B70s | What JARVIS saves before advancing |
| --- | --- | --- |
| Plan | DeepSeek | Base commit, task graph, file ownership, acceptance checks and budgets |
| Implement | Mistral | Per-task worktree, session, commits, tests and review decisions |
| Integrate | Mistral, with deterministic Git and test steps | Candidate commit, complete diff and combined test results |
| Review | DeepSeek | Verdict against each requirement, remaining risks and any revision tasks |

Keep one local model resident at a time. Each worker gets its own OpenCode
session and worktree. Workers share the loaded weights. JARVIS owns the queue
and persists transitions in SQLite so changing models never depends on
keeping a chat context alive. Start with supervised mode and manual swaps.
Keep ordinary interactive sessions and existing mission behavior available.

The [NemoChonkXe2 benchmarks](https://github.com/wiesion/NemoChonkXe2/blob/main/docs/benchmarks.md)
describe a main session plus 15 subagents. Treat 16 as a load-test target.
The [stock engine](https://github.com/wiesion/NemoChonkXe2) pinned 49.63 GB
with MTP on our 64 GB host. Use the [full-VRAM trial](../host-setup/README.md#17-isolated-mistral-5-nano-trial)
for follow-up testing. Context, prefix caching, OpenCode, builds,
and tests all compete for remaining memory. Recheck these assumptions if we
choose a different runtime.

## 0. Entry criteria from the Mistral trial

- [x] Verify the original checkpoint shards, build the native trial server
  and run the offline placement check. See [offline findings](findings.md#2026-12-19--mistral-5-nano-offline-preparation).
- [x] Record engine revision, weight format, model ID, reasoning setting,
  configured context, memory usage and startup time on the B70s in AI Box.
- [x] Verify streaming, tool round-trip and disconnect recovery directly on the full-VRAM server.
- [x] Run [direct engine benchmarks](mistral-nano-benchmarks.md) through 128K
  context and 16 simultaneous clients. Start the real workflow pilot with
  two workers. Try four after validating admission, review and handoff.
  Reserve context for the coordinator and stagger large uncached prompts.
- [ ] Verify the model is visible in the live OpenCode provider list in the
  worker directory. Exercise streaming, tool results, follow-ups and cancellation.
- [ ] Complete one real task through JARVIS. Verify a file change, test result,
  commit, final assistant reply and correct mission transition. Include shell
  edits in the evidence, since Python replacements appear as Bash calls.
- [ ] Record time to first edit and accepted completion for the single worker.
  Verify watcher recovery on restart without duplicate prompts. See the
  [supervision checklist](jarvis-supervision-implementation.md).

**Start here after the trial.** Run two independent tasks in a disposable
repository with a shared Mistral server. Verify two distinct sessions can
work at once before implementing automatic model switching.

## 1. Prove shared capacity

- [ ] Add explicit per-engine session limits. Default existing targets to one.
  In `jarvis/server/missions.py`, replace the binary busy check for the
  opted-in pool with slot reservations shared across missions. The current
  automatic picker excludes `ALL`. Allow only the configured resident pool
  to use that dual-card route.
- [ ] Count aliases of the same server together. Block competing loads on
  either card. Account for interactive sessions and coordinator requests.
  Reserve headroom for reviews and user interaction when capacity permits.
- [ ] Reserve before sending. Reconcile reservations against watches and live
  OpenCode state after timeouts and restarts. Never replay an uncertain send.
  Distinguish a paused task's retained context from active generation.
- [ ] Test two workers and a queued third across two missions. Prove the third
  starts once when capacity frees, a failed send cannot leak a slot and an
  offline provider cannot trigger an eviction or dispatch loop.

## 2. Make plans executable

- [ ] Extend the existing mission format in `jarvis/server/db.py` and
  `missions.py`. Store a versioned plan, base revision, dependencies,
  permitted paths, expected deliverable, checks and time budget for each task.
  Reuse role uniqueness and cycle validation. Reject missing prerequisites
  and serialize overlapping writes. Assign shared interfaces to one owner.
- [ ] Have DeepSeek produce a plan for review before dispatch. Keep planning
  separate from execution. Let the user inspect, amend or pause the plan.
- [ ] Give each worker its task, relevant shared contracts, prerequisite
  commits and checks. Keep dependency handoff explicit. A database status of
  `done` alone does not put another worker's code into a new worktree.
- [ ] Build each dependent worktree from the pinned base plus its approved
  prerequisites in dependency order. Verify the resulting commit before
  dispatch. Preserve conflicting branches and report blockers.

**First end-to-end fixture.** Give one worker an API contract and another an
independent UI layout. A third task implements the endpoint using the accepted
contract. A fourth wires the UI to the endpoint after both branches pass.
Verify that the fourth sees both changes, and that a rejected endpoint holds
the fourth task without interrupting the layout worker.

## 3. Coordinate reviews and model changes

- [ ] Persist the current phase, planned model, last confirmed transition,
  review queue and retry budget. In `jarvis/server/orchestrator.py`, keep
  routine task reviews and questions on the resident Mistral model during
  implementation. Use deterministic checks and explicit verdicts to unblock
  dependencies. Escalate ambiguous results to the user.
- [ ] Before switching, stop admitting work, drain active requests, check for
  pending input and save task state. Do not interrupt unrelated sessions.
  Verify the replacement model via the proxy, live OpenCode catalogue and a
  tool-call smoke test. On failure, pause with a reason and retain the plan.
- [ ] Combine accepted commits in a disposable integration worktree. Run
  project checks there, including cross-task tests. Keep the user's working
  branch untouched until approval. Do not clean up unresolved worktrees.
- [ ] Send DeepSeek the original requirements, integrated diff, test evidence
  and unresolved issues. Require explicit acceptance or targeted revisions.
  Batch revisions into one Mistral phase. Start with one revision cycle and
  pause for user review if issues remain.
- [ ] Test restart during each phase, a failed model load, conflicting edits,
  stale branch heads, missing verdicts and tool loops. Verify no duplicate
  workers, premature merges or silent completion.

## 4. Measure useful concurrency and ship incrementally

- [ ] Add HUD visibility for phase, resident model, occupied slots, queue
  reasons, last meaningful change, checks and intervention requests. Provide
  pause, drain and resume controls. Explain whether the system is waiting on
  a dependency, inference, input or available memory.
- [ ] Use the same fixture, base commit, checks and reasoning settings at
  each width. Include enough independent tasks to fill the pool. Run at least
  three trials per width. Separate cold swaps from warm throughput and
  include both in end-to-end time. Compare against sequential Mistral and
  a DeepSeek-only run on the same assignment.
- [ ] Increase concurrency only while verified throughput improves. Monitor
  host RAM, swap activity, both cards, context occupancy, interactive latency
  and test process count. Limit simultaneous builds separately. Stop increasing
  width on sustained paging, instability, quality regressions or slower delivery.

| Total session limit | Median time to first edit | Median time to accepted result | Accepted tasks/hour | Peak RAM and VRAM | Failures, conflicts, interventions |
| --- | --- | --- | --- | --- | --- |
| 1 | | | | | |
| 2 | | | | | |
| 4 | | | | | |
| 8 | | | | | |
| 12 | | | | | |
| 16 | | | | | |

- [ ] Record results in [findings](findings.md). Choose the smallest stable
  limit near peak throughput that preserves interactive responsiveness.
  Keep single-worker mode as the fallback.
- [ ] Expose opt-in Swarm mode first, then Architect mode once manual phase
  changes and restart tests pass. Automate swaps only for missions that
  explicitly allow them. Roll back by disabling new admissions, draining
  current workers and restoring the single-worker policy.

**Release criterion.** A supervised mission completes planning, parallel edits,
an enforced dependency, integrated tests and final review across a restart.
The user receives a reviewable candidate, timing breakdown and unresolved
decisions. Automatic merging and unattended overnight operation remain separate
decisions.
