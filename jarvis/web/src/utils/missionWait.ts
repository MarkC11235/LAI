import type { Mission, MissionTask } from "../types";

/** Why a task is not moving, in plain words, or "" when it is running or finished. */
export function taskWaitText(task: MissionTask): string {
  switch (task.status) {
    case "queued":
      return task.wait_reason || "Queued: starts at the next dispatch.";
    case "waiting_permission":
      return "Needs your approval: open the transcript to allow or deny.";
    case "waiting_input":
      return "Asked a question: J.A.R.V.I.S. answers it, or you can in the transcript.";
    case "in_review":
      return "Finished: J.A.R.V.I.S. is reviewing it before dependents start.";
    default:
      return "";
  }
}

/** Why a whole mission stopped moving, or "". */
export function missionWaitText(m: Mission): string {
  if (m.status === "awaiting_user" && m.max_turns > 0 && m.coordinator_turns >= m.max_turns) {
    return (
      `Paused: J.A.R.V.I.S. used all ${m.max_turns} coordinator turns. ` +
      "Read his debrief, then tell him how to continue (or raise the limit)."
    );
  }
  if (m.status === "awaiting_user") return "Waiting for you: review the results and merge, or tell him what's next.";
  if (m.status === "reviewing") return "J.A.R.V.I.S. is working on it (reviewing, answering, or deciding next steps).";
  return "";
}
