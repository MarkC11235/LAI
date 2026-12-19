# Why JARVIS can lose track of agents

Investigation, 2026-12-18. This expands [Phase D](jarvis-supervision-plan.md#phase-d-periodic-check-ins).
No production sessions were changed. The AI Box database held zero coding sessions
and zero missions, and the desktop HUD was unreachable from the box. These are
verified failure paths, with no estimate of how often each occurs on the desktop.

## Evidence

The watcher sleeps three seconds **after** a poll. It awaits dispatch, OpenCode
reads and completion processing in sequence. Coordinator wakeups run separately,
but completion can still wait for a mission lock held during a coordinator turn.
A healthy HTTP server says nothing about how recently this loop made progress.

I ran four successive calls to CodingSessionWatcher.poll_once per case with a
temporary JarvisDB, one running task without a worktree, the real completion
handler except for the injected exception, and simulated OpenCode replies.
Dispatch and coordinator wakeups were mocked to avoid real work. The existing
20 selected orchestration and watcher tests passed.

| Input | Observed after four polls | Code in jarvis/server |
|---|---|---|
| First startup detail read times out, later reads would succeed | Only one read. Running task absent from watcher | watcher.py 275–285, 334–390 |
| Dispatched an hour ago, never busy, empty replies | Four reads, still running, no escalation | watcher.py 312–329 |
| Busy for a simulated hour | No detail read or wakeup. Progress unknown | watcher.py 246–300 |
| Previously busy, missing from status map, detail still busy | Done with generic completion | watcher.py 287–332, opencode.py 186–210 |
| Previously busy, assistant error in info.error, empty parts | Done with generic completion | watcher.py 38–56, orchestrator.py 413–439 |
| Completion handler raises before saving | Running task removed from watcher, only one attempt | watcher.py 330–332 |

The generic success cases can enter review on worktree tasks. The incorrect
classification happens before the review decision. A busy session can be
working normally. The failure there is lack of any progress check.

## Other risks found by inspection

- Standalone work has no durable dispatch watch. A never-busy session with no
  reply drops after 180 seconds without a notice. Startup reconciliation targets
  missions. Recent discovery only looks at 25 sessions within six hours.
- OpenCode HTTP failures can become empty status maps or message lists.
  An absent status can also legitimately mean idle. Preserve the difference
  between a failed request and a successful, sparse response.
- Queued dispatch precedes observation. An exception can skip all monitoring
  for that poll. The watcher looks at 10 running missions and dispatch at 20.
  A stale task reserves its resolved target through list_active_mission_tasks.
  Dependents require done. A target-selection or session-open failure can
  mark a task failed without the worker-completion wakeup (missions.py 477–606).
- Coordinator exceptions are logged but can leave reviewing with no live turn
  (orchestrator.py 259–278, 492–590). An unavailable reviewer can currently
  lead to automatic approval via _settle_unreviewed. Treat changing this
  behavior as an explicit review policy decision.
- tools/coding.py sends before recording the session and registering the watch.
  An ambiguous timeout can leave an accepted prompt untracked. Do not resubmit
  automatically or remove a worktree until ownership is established.

## Implementation order

1. **Capture evidence and fix completion decisions.** Run bin/lai-agent-report
   on the desktop during a stall. Add structured events for dispatch attempt,
   acceptance, poll health per directory, last observed activity, reason for a
   transition, and next action. Keep prompts, credentials and tool output out.
   Preserve failed observations as unknown. Require a fresh terminal assistant
   turn linked to the current dispatch, no live blocker and no conflicting busy
   signal. Classify provider errors, cancellation, partial tool turns and empty
   replies explicitly. Test all six rows, stale replies, permissions and questions.
2. **Recover supervision without duplicating work.** Persist an attempt ID,
   session, baseline message ID and ownership before sending. Reconcile
   outstanding solo and mission work at startup and periodically with fair
   pagination. Retry reads with capped backoff. Save transitions and pending
   notifications atomically before forgetting a watch. Deduplicate by attempt.
   Test process death across send, completion, review and notification.
3. **Keep one failure from blocking the fleet.** Separate dispatch from observation,
   bound per-session work, and keep slow model calls outside state locks.
   Recheck attempt IDs on commit. Route dispatch failures and orphaned reviews
   to a durable coordinator event. Explicitly show dependency and target waits.
   Test two simultaneous missions, one unavailable peer, more than 20 missions,
   and a coordinator that fails while reviewing.
4. **Make silence actionable.** Show watcher age, last progress, blocked reason,
   next check and recovery controls in the HUD. Use message, tool and inference
   progress where available. Start with an advisory after five minutes without
   evidence of progress and a 15-minute check-in. Tune from real traces.
   Long prefill, model swaps, approval waits and long tools need distinct states.
   Deduplicate alerts and send a recovery notice. Use a separate coordinator
   budget so supervision cannot exhaust mission turns or evict the worker model.
5. **Roll out in observation mode first.** Compare alerts with real stalls.
   Allow automatic read retries and watch reattachment first. Require explicit
   confirmation for ambiguous redispatch, abort, worktree removal or bypassing
   a review. Test a disconnect, server restart, peer loss, slow prefill and
   permission hold during a real two-worker run before enabling more automation.

Success means every outstanding attempt has an owner or a visible reason and
next action, no failed observation unlocks a dependent, and no recovery sends
a duplicate prompt. Measure stranded attempts, false completions, duplicate
dispatches, alert latency and time to recovery separately.
