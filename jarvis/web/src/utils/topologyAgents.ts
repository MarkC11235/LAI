import type { CodingPermission, CodingSessionSummary, Mission, RegistryModel, Topology } from "../types";
import { findModelTarget } from "./targets";

/** A coding agent drawn on the architecture map, on the node it runs on. */
export type AgentBadgeState = "running" | "question" | "approval" | "review";

export interface AgentBadge {
  key: string;
  sessionId: string | null;
  /** Mission role, or the repo name for a standalone session. */
  label: string;
  /** Target as dispatched (e.g. SYCL1, HP); shown when a node has several cards. */
  target: string;
  state: AgentBadgeState;
  title: string;
}

const ACTIVE_MISSIONS = new Set(["running", "reviewing", "awaiting_user"]);

const TASK_STATE: Record<string, AgentBadgeState | undefined> = {
  running: "running",
  waiting_input: "question",
  waiting_permission: "approval",
  in_review: "review",
};

export const BADGE_STATE_LABEL: Record<AgentBadgeState, string> = {
  running: "running",
  question: "question",
  approval: "approval",
  review: "review",
};

/** Which node a dispatch target lives on: a peer by key, else the main node. */
function nodeForTarget(topo: Topology, target: string): string {
  const t = target.toUpperCase();
  const peer = topo.nodes.find((n) => n.key !== "local" && n.key.toUpperCase() === t);
  return peer ? peer.id : "node:local";
}

/**
 * Group the live agents by node: mission workers that are running, asking, waiting
 * for approval, or in review, plus busy standalone sessions. Queued tasks have no
 * machine yet and aren't drawn.
 */
export function agentsByNode(
  topo: Topology,
  missions: Mission[],
  sessions: CodingSessionSummary[],
  permissions: CodingPermission[],
  models: RegistryModel[],
): Map<string, AgentBadge[]> {
  const out = new Map<string, AgentBadge[]>();
  const awaitingApproval = new Set(permissions.map((p) => p.sessionID).filter(Boolean));
  const add = (nodeId: string, badge: AgentBadge) => out.set(nodeId, [...(out.get(nodeId) ?? []), badge]);
  const seen = new Set<string>();

  for (const m of missions) {
    if (!ACTIVE_MISSIONS.has(m.status)) continue;
    for (const t of m.tasks) {
      let state = TASK_STATE[t.status];
      if (!state) continue;
      const sid = t.opencode_session_id || null;
      if (sid) seen.add(sid);
      if (sid && awaitingApproval.has(sid)) state = "approval";
      const target = (t.resolved_target || t.target || findModelTarget(t.model_id, models) || "").toUpperCase();
      add(nodeForTarget(topo, target), {
        key: `task:${t.id}`,
        sessionId: sid,
        label: t.role,
        target,
        state,
        title: `${m.title} · ${t.role} on ${target || "?"} (${BADGE_STATE_LABEL[state]})${
          t.model_id ? ` · ${t.model_id}` : ""
        }`,
      });
    }
  }

  for (const s of sessions) {
    if (seen.has(s.id)) continue;
    const busy = Boolean(s.status?.type && s.status.type !== "idle");
    const asking = awaitingApproval.has(s.id);
    if (!busy && !asking) continue;
    const target = (s.target || findModelTarget(s.model_id, models) || "").toUpperCase();
    const repo = (s.repo_dir || s.project_dir || "").replace(/\/+$/, "").split("/").pop() || "agent";
    const state: AgentBadgeState = asking ? "approval" : "running";
    add(nodeForTarget(topo, target), {
      key: `session:${s.id}`,
      sessionId: s.id,
      label: repo,
      target,
      state,
      title: `${s.title || repo} on ${target || "?"} (${BADGE_STATE_LABEL[state]})${s.model_id ? ` · ${s.model_id}` : ""}`,
    });
  }
  return out;
}
