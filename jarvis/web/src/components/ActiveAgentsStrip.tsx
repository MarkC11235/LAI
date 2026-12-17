import { useEffect, useState, type MouseEvent } from "react";
import { Brain, CheckCircle2, ChevronDown, ChevronRight, Code2, Cpu, Layers, ShieldAlert, X, XCircle } from "lucide-react";
import { api } from "../api";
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
  /** On a phone, fold the strip into one tappable summary line (the chat uses this). */
  collapsible?: boolean;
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

const COLLAPSE_KEY = "jarvis.agentsStrip.expanded";
const WORKING = ["running", "reviewing"];

/** A mission still needs the user if a worker waits on an approval or a question. */
function needsUser(m: Mission): boolean {
  return m.tasks.some((t) => t.status === "waiting_permission" || t.status === "waiting_input");
}

/** The × on a chip: hide it from the chat. Display only; nothing is stopped or deleted. */
function HideButton({ label, onHide }: { label: string; onHide: () => void }) {
  return (
    <button
      type="button"
      className="comms-chip-hide"
      aria-label={`Hide ${label} from chat`}
      title="Hide from chat (it stays in the Agents tab; nothing is stopped or deleted)"
      onClick={(e: MouseEvent) => {
        e.stopPropagation();
        onHide();
      }}
    >
      <X size={10} />
    </button>
  );
}

export function ActiveAgentsStrip({
  missions,
  sessions,
  permissions,
  models,
  coordinatorTurns = [],
  compact = false,
  collapsible = false,
  onInspectSession,
  onOpenAgentsTab,
}: ActiveAgentsStripProps) {
  // Hidden here at once; the server's event then confirms it on every device.
  const [hiddenNow, setHiddenNow] = useState<Set<string>>(() => new Set());
  const [expanded, setExpanded] = useState(() => {
    try {
      return localStorage.getItem(COLLAPSE_KEY) === "1";
    } catch {
      return false;
    }
  });
  const toggleExpanded = () => {
    setExpanded((v) => {
      try {
        localStorage.setItem(COLLAPSE_KEY, v ? "0" : "1");
      } catch {
        /* private mode */
      }
      return !v;
    });
  };

  const hide = (key: string, call: () => Promise<unknown>) => {
    setHiddenNow((prev) => new Set(prev).add(key));
    void call().catch(() =>
      setHiddenNow((prev) => {
        const next = new Set(prev);
        next.delete(key);
        return next;
      }),
    );
  };

  // Once the server reports an item hidden, forget the local mark, so a later unhide shows it.
  useEffect(() => {
    setHiddenNow((prev) => {
      if (prev.size === 0) return prev;
      const next = new Set(
        [...prev].filter((k) =>
          k.startsWith("m:")
            ? !missions.some((m) => `m:${m.id}` === k && m.hidden_at)
            : !sessions.some((x) => `s:${x.id}` === k && x.hidden_at),
        ),
      );
      return next.size === prev.size ? prev : next;
    });
  }, [missions, sessions]);

  // A worker asking the user something always shows, even in a mission hidden earlier.
  const shownMissions = missions.filter(
    (m) => needsUser(m) || (!m.hidden_at && !hiddenNow.has(`m:${m.id}`)),
  );
  // Workers still going (or waiting on the user) get their own chips...
  const activeMissions = shownMissions.filter((m) => WORKING.includes(m.status) || needsUser(m));
  // ...a finished one is a single chip until the user hides it.
  const finishedMissions = shownMissions.filter(
    (m) => (m.status === "awaiting_user" || m.status === "failed") && !needsUser(m),
  );

  const missionSessionIds = new Set(
    missions.flatMap((m) => m.tasks.map((t) => t.opencode_session_id).filter(Boolean)),
  );

  const standaloneBusy = sessions.filter(
    (s) =>
      !missionSessionIds.has(s.id) &&
      !s.hidden_at &&
      !hiddenNow.has(`s:${s.id}`) &&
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
    finishedMissions.length === 0 &&
    standaloneBusy.length === 0 &&
    permissions.length === 0 &&
    coordinatorTurns.length === 0
  ) {
    return null;
  }

  // The phone's one-line summary. Anything waiting on the user is in it, in red.
  const workers =
    activeMissions.reduce((n, m) => n + m.tasks.filter((t) => t.status === "running").length, 0) +
    standaloneBusy.length;
  const questions = activeMissions.reduce(
    (n, m) => n + m.tasks.filter((t) => t.status === "waiting_input").length,
    0,
  );
  const reviewing = coordinatorTurns.length;
  const summary: { text: string; urgent?: boolean }[] = [];
  if (permissions.length) summary.push({ text: `${permissions.length} approval${permissions.length > 1 ? "s" : ""}`, urgent: true });
  if (questions) summary.push({ text: `${questions} question${questions > 1 ? "s" : ""}`, urgent: true });
  if (workers) summary.push({ text: `${workers} agent${workers > 1 ? "s" : ""} working` });
  if (reviewing) summary.push({ text: "J.A.R.V.I.S. busy" });
  if (finishedMissions.length) summary.push({ text: `${finishedMissions.length} swarm${finishedMissions.length > 1 ? "s" : ""} done` });
  const urgent = summary.some((p) => p.urgent);

  return (
    <div
      className={`comms-agents-strip ${compact ? "compact" : ""} ${collapsible ? "collapsible" : ""} ${
        collapsible && !expanded ? "collapsed" : ""
      }`}
    >
      {collapsible && (
        <button
          type="button"
          className={`comms-strip-summary ${urgent ? "urgent" : ""}`}
          onClick={toggleExpanded}
          aria-expanded={expanded}
          title={expanded ? "Fold agents into one line" : "Show agents"}
        >
          {expanded ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
          <Layers size={11} />
          {summary.map((p, i) => (
            <span key={p.text} className={p.urgent ? "urgent" : ""}>
              {i > 0 ? "· " : ""}
              {p.text}
            </span>
          ))}
        </button>
      )}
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

      {finishedMissions.map((m) => {
        const failed = m.status === "failed";
        return (
          <span key={m.id} className={`comms-agent-chip comms-finished-chip ${failed ? "crimson" : "emerald"}`}>
            <button
              type="button"
              className="comms-finished-open"
              onClick={onOpenAgentsTab}
              title={`${m.title}: ${failed ? "failed" : "finished, ready for you to merge"}. Open in the Agents tab.`}
            >
              {failed ? <XCircle size={11} /> : <CheckCircle2 size={11} />}
              <span>{compact ? m.project : m.title.slice(0, 32)}</span>
              <span className="comms-chip-state">{failed ? "failed" : "ready to merge"}</span>
            </button>
            <HideButton label={m.title} onHide={() => hide(`m:${m.id}`, () => api.hideMission(m.id))} />
          </span>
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
              {needsUser(m) && (
                <span className="pill crimson" style={{ fontSize: 8, padding: "0 4px" }}>
                  NEEDS YOU
                </span>
              )}
            </button>
            {!needsUser(m) && (
              <HideButton label={m.title} onHide={() => hide(`m:${m.id}`, () => api.hideMission(m.id))} />
            )}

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
          <span key={s.id} className="comms-agent-chip comms-finished-chip amber">
            <button
              type="button"
              className="comms-finished-open"
              onClick={() => onInspectSession(s.id)}
              title={`${s.title} (${s.model_id || target}) — click to inspect`}
            >
              <span className="hud-dot amber" />
              <Cpu size={10} />
              <span className="comms-chip-target">{target}</span>
              <span>{repo}</span>
              {!compact && <span className="comms-chip-state">{s.status?.type || "busy"}</span>}
            </button>
            {s.tracked !== false && (
              <HideButton label={repo} onHide={() => hide(`s:${s.id}`, () => api.hideCodingSession(s.id))} />
            )}
          </span>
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
