import { useEffect, useState } from "react";
import { Brain, Code2, Cpu, Layers, ShieldAlert } from "lucide-react";
import type {
  CodingPermission,
  CodingSessionSummary,
  CoordinatorTurn,
  Mission,
  RegistryModel,
} from "../types";
import { taskWaitText } from "../utils/missionWait";
import { findModelTarget } from "../utils/targets";

interface ActiveAgentsStripProps {
  missions: Mission[];
  sessions: CodingSessionSummary[];
  permissions: CodingPermission[];
  models: RegistryModel[];
  /** J.A.R.V.I.S.'s own background turns (reviews, answering a worker). */
  coordinatorTurns?: CoordinatorTurn[];
  compact?: boolean;
  onInspectSession: (sessionId: string) => void;
  onOpenAgentsTab: () => void;
}

function workerDotClass(status: string): string {
  if (status === "done" || status === "completed") return "emerald";
  if (
    status === "running" ||
    status === "reviewing" ||
    status === "in_review" ||
    status === "awaiting_user" ||
    status === "busy"
  ) {
    return "amber";
  }
  if (status === "failed" || status === "waiting_permission" || status === "waiting_input") return "crimson";
  return "off";
}

function workerPillClass(status: string): string {
  if (status === "done") return "emerald";
  if (status === "running" || status === "in_review" || status === "busy") return "amber";
  if (status === "failed" || status === "waiting_permission" || status === "waiting_input") return "crimson";
  return "muted";
}

export function ActiveAgentsStrip({
  missions,
  sessions,
  permissions,
  models,
  coordinatorTurns = [],
  compact = false,
  onInspectSession,
  onOpenAgentsTab,
}: ActiveAgentsStripProps) {
  const activeMissions = missions.filter((m) =>
    ["running", "reviewing", "awaiting_user"].includes(m.status),
  );

  const missionSessionIds = new Set(
    activeMissions.flatMap((m) => m.tasks.map((t) => t.opencode_session_id).filter(Boolean)),
  );

  const standaloneBusy = sessions.filter(
    (s) =>
      !missionSessionIds.has(s.id) &&
      Boolean(s.status?.type && s.status.type !== "idle"),
  );

  const [now, setNow] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (coordinatorTurns.length === 0) return;
    const t = window.setInterval(() => setNow(Date.now() / 1000), 1000);
    return () => clearInterval(t);
  }, [coordinatorTurns.length]);

  if (
    activeMissions.length === 0 &&
    standaloneBusy.length === 0 &&
    permissions.length === 0 &&
    coordinatorTurns.length === 0
  ) {
    return null;
  }

  return (
    <div className={`comms-agents-strip ${compact ? "compact" : ""}`}>
      {permissions.length > 0 && (
        <button
          type="button"
          className="comms-agent-chip crimson"
          onClick={() => {
            const firstSid = permissions[0]?.sessionID;
            if (firstSid) onInspectSession(firstSid);
            else onOpenAgentsTab();
          }}
          title="An agent is waiting for your approval in the Agents tab"
        >
          <ShieldAlert size={11} />
          <span>{permissions.length} APPROVAL{permissions.length > 1 ? "S" : ""}</span>
        </button>
      )}

      {coordinatorTurns.map((turn) => {
        const secs = Math.max(0, Math.round(now - turn.started_at));
        const elapsed = secs < 60 ? `${secs}s` : `${Math.floor(secs / 60)}m${String(secs % 60).padStart(2, "0")}`;
        return (
          <button
            type="button"
            key={turn.id}
            className={`comms-agent-chip jarvis-turn ${turn.state === "running" ? "amber" : "muted"}`}
            onClick={onOpenAgentsTab}
            title={
              `J.A.R.V.I.S. is working in the background: ${turn.label}` +
              (turn.mission_title ? ` (mission: ${turn.mission_title})` : "") +
              (turn.state === "queued" ? ". Queued behind his previous turn for this mission." : ".") +
              " It uses his model, so a chat reply may wait for it."
            }
          >
            <Brain size={10} />
            <span className="comms-chip-target">JARVIS</span>
            <span>{compact ? turn.label.split(" ")[0] : turn.label}</span>
            <span className="comms-chip-state">{turn.state === "queued" ? "queued" : elapsed}</span>
          </button>
        );
      })}

      {activeMissions.map((m) => {
        const done = m.tasks.filter((t) => t.status === "done").length;
        return (
          <div key={m.id} className="comms-swarm-group">
            <button
              type="button"
              className="comms-swarm-label"
              onClick={onOpenAgentsTab}
              title={`Mission: ${m.title} (${m.status}) — click to open Swarm Mission Control`}
            >
              <Layers size={11} style={{ color: "var(--cyan)" }} />
              <span>{compact ? m.project : m.title.slice(0, 26)}</span>
              <span className="comms-swarm-count">
                {done}/{m.tasks.length}
              </span>
              {m.status === "awaiting_user" && (
                <span className="pill emerald" style={{ fontSize: 8, padding: "0 4px" }}>
                  READY
                </span>
              )}
            </button>

            <div className="comms-swarm-workers">
              {m.tasks.map((t) => {
                const target = (t.resolved_target || t.target || "auto").toUpperCase();
                return (
                  <button
                    type="button"
                    key={t.id}
                    className={`comms-agent-chip ${workerPillClass(t.status)}`}
                    onClick={() => {
                      if (t.opencode_session_id) onInspectSession(t.opencode_session_id);
                      else onOpenAgentsTab();
                    }}
                    title={`${t.role} on ${target} (${t.status})${
                      taskWaitText(t) ? ` — ${taskWaitText(t)}` : t.result_summary ? ` — ${t.result_summary}` : ""
                    }`}
                  >
                    <span className={`hud-dot ${workerDotClass(t.status)}`} />
                    <span className="comms-chip-target">{target}</span>
                    <span>{t.role}</span>
                    <span className="comms-chip-state">
                      {t.status === "waiting_permission"
                        ? "approval"
                        : t.status === "waiting_input"
                          ? "question"
                          : t.status === "in_review"
                            ? "review"
                            : t.status}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        );
      })}

      {standaloneBusy.map((s) => {
        const target = (s.target || findModelTarget(s.model_id, models) || "AGENT").toUpperCase();
        const repo = (s.repo_dir || s.project_dir || "").replace(/\/+$/, "").split("/").pop() || "agent";
        return (
          <button
            type="button"
            key={s.id}
            className="comms-agent-chip amber"
            onClick={() => onInspectSession(s.id)}
            title={`${s.title} (${s.model_id || target}) — click to inspect`}
          >
            <span className="hud-dot amber" />
            <Cpu size={10} />
            <span className="comms-chip-target">{target}</span>
            <span>{repo}</span>
            {!compact && (
              <span className="comms-chip-state">{s.status?.type || "busy"}</span>
            )}
          </button>
        );
      })}

      {!compact && (
        <button
          type="button"
          className="btn ghost sm comms-agents-open-btn"
          onClick={onOpenAgentsTab}
          title="Open Agents & Swarm Mission Control"
        >
          <Code2 size={11} /> Agents
        </button>
      )}
    </div>
  );
}
