# JARVIS supervision implementation

See [failure investigation](jarvis-stalls.md). A checked item requires verification.

- [x] Record desktop evidence. 47 sessions, one aborted mission and one running
  mission at 0/8 turns. One running task has a tracked session and a 158-minute
  record age. Two queued tasks have wait reasons. Actual progress is unknown.
- [x] Validate completion evidence and cover the six failure cases.
- [x] Persist watches and reconcile interrupted work without resending.
- [x] Isolate scheduling failures, supervise blocked queues and coordinator errors.
- [x] Show progress, advisory alerts, recovery and supervised controls in the HUD.
- [x] Verify automated tests, frontend build and read-only report.
- [ ] Validate on the desktop with an idle-window restart and two workers.

No automatic abort, redispatch, permission grant or worktree removal for a suspected stall.

## Implementation and verification log

1. **Completion evidence.** The decision path requires successful per-directory
   status, message, permission and question reads. A missing session differs
   from a failed subrequest. The watcher ignores stale replies and conflicting
   busy signals, handles provider failures and partial tool turns, and checks
   the latest user parent when available. Older sessions without a dispatch
   baseline have less evidence. They rely on the latest observable turn.
2. **Persistence.** SQLite stores current watches and the last 5,000 state
   transitions. The session, attempt and baseline are recorded before the send.
   Reading resumes after restart or a transient failure. An uncertain send
   retains its session and worktree. A new watch supersedes the prior watch
   for that session. Alerts and recovery notices share a transaction with
   watch state. Solo completion messages use the attempt ID for deduplication.
3. **Scheduling.** Background dispatch runs independently of observation.
   All running missions are eligible. Six bounded parallel reads, capped
   retry delays, and separate coordinator and task locks isolate slow work.
   Dispatch failures with no remaining workers and interrupted coordinator
   turns surface for review. Recovered reviews use existing review policy.
   This release does not change the ordinary no-verdict review fallback.
4. **Operator controls.** Agents shows watcher age, observation state and a
   check button. Read failures, repeated tool failures, unconfirmed dispatch
   after two minutes and unchanged busy work after five minutes are advisory.
   The 15-minute check-in logs the observed state without a model call.
   The model activity hint may include other requests sharing the same model.
   Check now schedules a read on the next poll. No prompt is sent.
5. **Automated evidence.** See tests/test_agent_supervision.py for 16 simulated
   cases including the six original failures, lost send acknowledgement,
   late acknowledgement, stale attempt, prior messages, repeated tool errors,
   a second worker during a timeout, coordinator failure and slow inference.

## Desktop rollout and remaining validation

- [x] Run `bin/lai-agent-report` before restarting. Preserve the current
  mission. Do not retry the two queued tasks solely because of their age.
- [ ] When no JARVIS chat or coordinator turn is in flight, run
  `systemctl --user restart lai-jarvis.service` on the desktop and reload the HUD.
  This leaves OpenCode and llama-swap running. The server initializes the
  new tables automatically.
- [ ] Recheck the report and the Agents panel. Confirm that the current
  session is watched, the two wait reasons agree, and no duplicate session
  appeared. A pre-upgrade watch starts measuring progress at first observation.
- [ ] Use a disposable two-worker mission to verify restart during work,
  unreachable peer, slow prefill, a pending approval, and recovery. Compare
  OpenCode and HUD task states. Record false positives, missed completions,
  duplicate prompts and recovery delay. No destructive recovery is enabled.
- [ ] After live validation, decide whether to change the existing no-verdict
  review fallback or add model-driven steering. These policies are separate
  from observation and require a deliberate decision.

### Local verification

- [x] Full suite passed with 326 tests, one skip and one Starlette deprecation warning.
- [x] Ruff and git whitespace checks passed. TypeScript and Vite built the HUD.
- [x] Read-only report tested on empty and simulated active databases.
- [x] Answered questions bypass the busy polling delay to resume promptly.

### Boundaries

A model-level processing signal cannot distinguish prefill from generation for
every backend. Monitoring uses it as context only. The last 5,000 event entries
record transitions, not every successful poll. The scheduler inspects all
running missions rather than paging. Historical solo sessions without a
persisted watch still depend on recent session discovery. Supervision does
not guarantee exactly-once delivery by OpenCode or replay of every coordinator
notification after process death. Startup flags orphaned coordination for
inspection and avoids automatically replaying ambiguous sends.

## Follow-up — DeepSeek inspection markup

- [x] Reproduce a DSML inspection appearing in streamed chat content. Handle
  one complete same-thread inspection when offered. Prefer native calls.
  Other raw actions cannot trigger a write through this fallback.
- [x] Include provider error and finish information in worker inspection.
  Add a read-only desktop probe in `host-setup/inspect-agent.py`.
- [x] Verify seven streaming cases including character splits, native calls,
  truncation, disabled tools, quoted input, write attempts and thread mismatch.
- [x] Correlate the desktop worker's actual turn with the JARVIS mission.
  The pasted model reply is not a receipt for abort, dispatch or inspection.
  The inspected session belongs to a running task. OpenCode recorded two
  user messages, zero assistant turns and no pending approvals or questions.
  Both queued tasks report dependency waits. Two watches are alerting.
- [x] Distinguish a saved prompt with no assistant turn from an unfinished
  answer. Check the project's live provider catalogue on an idle stall.
- [x] Compare installed, live and proxy model visibility in the desktop
  inspector and distinguish task links in the watch report.
- [x] Verify the live desktop route. The installed config and proxy list
  DeepSeek, while OpenCode omits it in the worker directory. Both recorded
  prompts use the expected provider and model ID.
- [x] Check the live route before creating a session or replacing a watch
  for a follow-up. Reject confirmed missing or disconnected routes. Preserve
  dispatch compatibility when the provider endpoint is unavailable.
- [x] Correct the watch report for standalone sessions with empty mission IDs.
- [x] Recheck the second watch after the label fix. It still has a mission
  reference and no matching task. The report now checks for another session
  assigned to the same mission role.
- [x] Refresh OpenCode and probe the same worktree. The desktop reported
  connected after restarting lai-opencode. The two user messages remained
  unanswered and there were no outstanding permissions or questions.
- [x] Recheck cached model visibility on JARVIS restart without replaying
  a prompt or clearing the idle alert solely because the route recovered.
- [x] Restart JARVIS on the desktop, check the second watch for reassignment
  and resume only the current task-linked worker if still idle.
- [x] Confirm restored worker activity. The same session recorded a third
  prompt, two assistant tool turns with six calls total, and an in-progress
  turn. JARVIS reported working with no alert. The other watch was reassigned.
  Both queued tasks were waiting on dependencies. Session count stayed at 48.
- [x] Guard retirement of stale watches with an idle observation, user-only
  history, no pending input, an available empty diff and a newer tracked
  owner of the same role. Preserve all worktrees and sessions.
- [ ] Verify a final assistant response, task review and dependent task progress.
- [ ] At the next idle restart, confirm the reassigned watch retires if eligible.

## Follow-up — commands without visible edits

- [x] Add a read-only Git snapshot for busy sessions and a tool summary
  since the last user prompt. Keep command arguments and results private.
- [x] Detect repeated successful reads and shell commands with identical
  results, including alternating commands. Alert without automatic steering.
- [ ] Compare the desktop worker's Git snapshot with its tool history and
  check whether the next turn changes files or repeats earlier commands.
