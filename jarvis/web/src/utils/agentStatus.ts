import type { CodingPermission, CodingSessionSummary, Mission, MissionTask, RegistryModel } from "../types";
import { missionWaitText, taskWaitText } from "./missionWait";
import { findModelTarget } from "./targets";

/** Where an agent belongs in the Agents list, most urgent first. */
export type AttentionGroup = "needs" | "working" | "queued" | "finished";

export const GROUP_ORDER: AttentionGroup[] = ["needs", "working", "queued", "finished"];

export const GROUP_LABEL: Record<AttentionGroup, string> = {
  needs: "Needs you",
  working: "Working",
  queued: "Queued",
  finished: "Finished",
};

export type Tone = "crimson" | "amber" | "emerald" | "cyan" | "muted";

/** One agent's state as a group, a short label, and a plain sentence. */
export interface AgentLine {
  group: AttentionGroup;
  tone: Tone;
  label: string;
  text: string;
}

const RANK: Record<AttentionGroup, number> = { needs: 0, working: 1, queued: 2, finished: 3 };

export function mostUrgent(groups: AttentionGroup[], fallback: AttentionGroup): AttentionGroup {
  return groups.reduce((best, g) => (RANK[g] < RANK[best] ? g : best), fallback);
}

export function fmtDuration(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  if (s < 60) return "under a minute";
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  return m % 60 ? `${h} h ${m % 60} min` : `${h} h`;
}

export function fmtAgo(ts: number | undefined | null): string {
  if (!ts) return "";
  const secs = Math.max(0, Math.floor(Date.now() / 1000 - ts));
  if (secs < 45) return "just now";
  if (secs < 3600) return `${Math.floor(secs / 60)}m ago`;
  if (secs < 86400) return `${Math.floor(secs / 3600)}h ago`;
  return `${Math.floor(secs / 86400)}d ago`;
}

function capitalize(s: string): string {
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}

function firstLine(s: string, max = 140): string {
  const line = s.trim().split("\n")[0];
  return line.length > max ? `${line.slice(0, max - 1)}…` : line;
}

export function isBusy(s: CodingSessionSummary): boolean {
  return Boolean(s.status?.type && s.status.type !== "idle");
}

/** The machine (dispatch target) an agent runs on, e.g. SYCL1 or HP; "" if unknown. */
export function agentMachine(
  s: CodingSessionSummary | null | undefined,
  task: MissionTask | null | undefined,
  models: RegistryModel[],
): string {
  const t = s?.target || task?.resolved_target || task?.target || findModelTarget(s?.model_id || task?.model_id, models);
  const up = (t || "").toUpperCase();
  return up === "AUTO" ? "" : up;
}

export function shortModel(id: string | null | undefined): string {
  if (!id) return "";
  return id.replace("-mtp", "").replace(/^[^/]+\//, "");
}

/**
 * A session's state. `task` is its mission worker, if any; `perms` the permission
 * requests waiting on it.
 */
export function describeSession(
  s: CodingSessionSummary,
  perms: CodingPermission[],
  task: MissionTask | null = null,
): AgentLine {
  if (perms.length > 0) {
    const what = perms[0].title || perms[0].permission;
    return {
      group: "needs",
      tone: "crimson",
      label: "approval",
      text: `Waiting for your approval${what ? `: ${what}` : ""}${perms.length > 1 ? ` (+${perms.length - 1} more)` : ""}`,
    };
  }
  if (task && (task.status === "waiting_input" || task.status === "waiting_permission")) {
    return { group: "needs", tone: "crimson", label: task.status === "waiting_input" ? "question" : "approval", text: taskWaitText(task) };
  }
  if (s.watch?.alert) {
    return {
      group: "needs",
      tone: "crimson",
      label: "stalled",
      text: `${capitalize(s.watch.state)} · no progress for ${fmtDuration(s.watch.age)}`,
    };
  }
  if (isBusy(s) || s.watch) {
    const raw = s.watch?.state || s.status?.type || "working";
    const state = raw === "busy" ? "working" : raw;
    const since = s.watch ? ` · last progress ${fmtDuration(s.watch.age)} ago` : "";
    const msg = s.status?.message ? ` · ${firstLine(s.status.message, 80)}` : "";
    return { group: "working", tone: "amber", label: state, text: `${capitalize(state)}${since}${msg}` };
  }
  if (task) return describeTask(task);
  return { group: "finished", tone: "muted", label: "idle", text: `Idle · last active ${fmtAgo(s.updated_at) || "a while ago"}` };
}

/** A mission worker's state from its task record alone (no live session). */
export function describeTask(task: MissionTask): AgentLine {
  switch (task.status) {
    case "queued":
      return { group: "queued", tone: "muted", label: "queued", text: taskWaitText(task) };
    case "running":
      return { group: "working", tone: "amber", label: "running", text: "Running" };
    case "waiting_input":
      return { group: "needs", tone: "crimson", label: "question", text: taskWaitText(task) };
    case "waiting_permission":
      return { group: "needs", tone: "crimson", label: "approval", text: taskWaitText(task) };
    case "in_review":
      return { group: "working", tone: "cyan", label: "review", text: taskWaitText(task) };
    case "done":
      return {
        group: "finished",
        tone: "emerald",
        label: "done",
        text: task.result_summary ? `Done: ${firstLine(task.result_summary)}` : "Done",
      };
    case "failed":
      return { group: "finished", tone: "crimson", label: "failed", text: task.error ? `Failed: ${firstLine(task.error)}` : "Failed" };
    default:
      return { group: "finished", tone: "muted", label: task.status, text: capitalize(task.status) };
  }
}

/** A swarm's own state, given its workers' lines. */
export function describeMission(m: Mission, workerLines: AgentLine[]): AgentLine {
  const done = m.tasks.filter((t) => t.status === "done").length;
  const progress = `${done}/${m.tasks.length} done`;
  const wait = missionWaitText(m);
  const needCount = workerLines.filter((l) => l.group === "needs").length;
  const workerNeeds = needCount > 0;
  if (m.status === "awaiting_user") {
    return { group: "needs", tone: "crimson", label: "ready", text: wait || `Waiting for you · ${progress}` };
  }
  if (m.status === "running" || m.status === "reviewing") {
    const turns = m.max_turns ? ` · coordinator turn ${m.coordinator_turns}/${m.max_turns}` : "";
    if (workerNeeds) {
      return {
        group: "needs",
        tone: "crimson",
        label: needCount > 1 ? "workers" : "worker",
        text: `${needCount} worker${needCount > 1 ? "s need" : " needs"} you · ${progress}${turns}`,
      };
    }
    return {
      group: "working",
      tone: "amber",
      label: m.status,
      text: m.status === "reviewing" ? `${wait} ${progress}` : `${progress}${turns}`,
    };
  }
  if (m.status === "completed") return { group: "finished", tone: "emerald", label: "completed", text: m.summary ? firstLine(m.summary) : progress };
  return { group: "finished", tone: m.status === "failed" ? "crimson" : "muted", label: m.status, text: m.summary ? firstLine(m.summary) : progress };
}
