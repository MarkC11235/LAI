import { useCallback, useEffect, useMemo, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  Cpu,
  Eye,
  EyeOff,
  GitBranch,
  GitMerge,
  Hourglass,
  Layers,
  MessageSquarePlus,
  Play,
  RefreshCw,
  Settings2,
  Square,
  Trash2,
} from "lucide-react";
import { openSettings } from "../utils/openSettings";
import { api } from "../api";
import type { Mission, MissionStatusResponse, MissionTask } from "../types";
import { missionWaitText, taskWaitText } from "../utils/missionWait";
import { fmtAgo } from "../utils/agentStatus";

interface MissionBoardProps {
  mission: Mission;
  syncVersion: number;
  selectedSessionId: string | null;
  onSelectSession: (sessionId: string, fromMission: Mission) => void;
  onBackMobile?: () => void;
  onRefreshMissions: () => Promise<void>;
  onDeleteMission?: (missionId: string) => void;
  onNotify: (text: string, kind?: "info" | "ok" | "error") => void;
}

export function missionStatusTone(status: string): string {
  if (status === "completed" || status === "done") return "emerald";
  if (status === "running" || status === "reviewing" || status === "in_review" || status === "awaiting_user") {
    return "amber";
  }
  if (status === "failed" || status === "waiting_permission" || status === "waiting_input") return "crimson";
  return "muted";
}

function targetTone(target: string): string {
  const up = target.toUpperCase();
  if (up === "SYCL0") return "";
  if (up === "SYCL1") return "amber";
  if (up === "ALL") return "crimson";
  if (up === "AUTO" || !up) return "muted";
  return "emerald";
}

export function MissionBoard({
  mission,
  syncVersion,
  selectedSessionId,
  onSelectSession,
  onBackMobile,
  onRefreshMissions,
  onDeleteMission,
  onNotify,
}: MissionBoardProps) {
  const [detail, setDetail] = useState<MissionStatusResponse | null>(null);
  const [noteInput, setNoteInput] = useState("");
  const [busy, setBusy] = useState(false);

  const refreshDetail = useCallback(async () => {
    try {
      const d = await api.getMission(mission.id);
      setDetail(d);
    } catch {
      /* mission might not exist */
    }
  }, [mission.id]);

  useEffect(() => {
    void refreshDetail();
  }, [refreshDetail, syncVersion]);

  const currentMission = detail?.mission ?? mission;

  // Workers in dependency order: step 1 has no dependencies, step n waits on earlier steps.
  const steps = useMemo(() => {
    const byRole = new Map(currentMission.tasks.map((t) => [t.role, t]));
    const depth = new Map<string, number>();
    const stepOf = (t: MissionTask, seen: Set<string>): number => {
      const known = depth.get(t.role);
      if (known !== undefined) return known;
      if (seen.has(t.role)) return 0; // the server rejects cycles; never loop
      seen.add(t.role);
      const deps = t.depends_on.map((d) => byRole.get(d)).filter((d): d is MissionTask => Boolean(d));
      const n = deps.length ? 1 + Math.max(...deps.map((d) => stepOf(d, seen))) : 0;
      depth.set(t.role, n);
      return n;
    };
    const out: MissionTask[][] = [];
    for (const t of currentMission.tasks) {
      const n = stepOf(t, new Set());
      (out[n] ??= []).push(t);
    }
    return out.filter(Boolean);
  }, [currentMission.tasks]);
  const statusByRole = new Map(currentMission.tasks.map((t) => [t.role, t.status]));
  const doneCount = currentMission.tasks.filter((t) => t.status === "done").length;
  const pct = currentMission.tasks.length > 0 ? Math.round((doneCount / currentMission.tasks.length) * 100) : 0;

  const mergeableCount = useMemo(
    () =>
      currentMission.tasks.filter((t) => t.status === "done" && t.branch_name && t.worktree_dir).length,
    [currentMission],
  );

  const hasConflicts = useMemo(() => {
    if (!detail?.worktrees) return false;
    return Object.values(detail.worktrees).some((wt) => wt.merge_check && !wt.merge_check.clean);
  }, [detail]);

  const handleDispatch = async () => {
    setBusy(true);
    try {
      const res = await api.dispatchMission(currentMission.id);
      onNotify(`Dispatched ${res.dispatched.length} queued worker(s)`, "ok");
      await refreshDetail();
      await onRefreshMissions();
    } catch (err) {
      onNotify(`Dispatch failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setBusy(false);
    }
  };

  const handleMergeMission = async () => {
    setBusy(true);
    try {
      const res = await api.mergeMission(currentMission.id, { commit_uncommitted: true, cleanup: true });
      if (!res.ok) {
        onNotify(res.error || "Merge blocked", "error");
      } else {
        onNotify(`Merged ${res.merged?.length ?? 0} worktree branch(es)`, "ok");
      }
      await refreshDetail();
      await onRefreshMissions();
    } catch (err) {
      onNotify(`Merge failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setBusy(false);
    }
  };

  const handleAbortMission = async () => {
    setBusy(true);
    try {
      await api.abortMission(currentMission.id);
      onNotify("Swarm aborted", "ok");
      await refreshDetail();
      await onRefreshMissions();
    } catch (err) {
      onNotify(`Abort failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setBusy(false);
    }
  };

  const handleAddNote = async () => {
    if (!noteInput.trim()) return;
    setBusy(true);
    try {
      await api.addMissionNote(currentMission.id, noteInput.trim(), "user");
      setNoteInput("");
      await refreshDetail();
    } catch (err) {
      onNotify(`Note failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setBusy(false);
    }
  };

  const renderWorker = (task: MissionTask) => {
            const wt = detail?.worktrees?.[task.role];
            const isSelected = Boolean(task.opencode_session_id && selectedSessionId === task.opencode_session_id);
            const targetDisplay = task.resolved_target || task.target || "auto";
            return (
              <button
                type="button"
                key={task.id}
                className={`mission-worker-card ${isSelected ? "selected" : ""}`}
                onClick={() => task.opencode_session_id && onSelectSession(task.opencode_session_id, currentMission)}
                disabled={!task.opencode_session_id}
                title={
                  task.opencode_session_id
                    ? `Inspect ${task.role} OpenCode transcript`
                    : "Waiting in queue for a free compute slot"
                }
              >
                <div className="mission-worker-top">
                  <span className="mission-worker-role">{task.role}</span>
                  <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
                    <span className="pill muted" style={{ fontSize: 8.5, padding: "1px 5px" }}>
                      {task.complexity.toUpperCase()}
                    </span>
                    <span
                      className={`pill ${missionStatusTone(task.status)}`}
                      style={{ fontSize: 8.5, padding: "1px 5px" }}
                    >
                      {task.status === "waiting_permission"
                        ? "APPROVAL"
                        : task.status === "waiting_input"
                          ? "QUESTION"
                          : task.status === "in_review"
                            ? "REVIEW"
                            : task.status.toUpperCase()}
                    </span>
                  </div>
                </div>

                {task.title && task.title !== task.role && (
                  <div style={{ fontSize: 11.5, color: "var(--text-main)", fontWeight: 500 }}>
                    {task.title}
                  </div>
                )}

                <div className="mission-worker-meta">
                  <span className={`pill ${targetTone(targetDisplay)}`} style={{ fontSize: 9, padding: "1px 5px" }}>
                    <Cpu size={9} /> {targetDisplay.toUpperCase()}
                  </span>
                  {task.model_id && (
                    <span style={{ fontFamily: "var(--font-mono)", fontSize: 9.5, color: "var(--text-dim)" }}>
                      {task.model_id}
                    </span>
                  )}
                </div>

                {task.depends_on.length > 0 && (
                  <div className="mission-deps">
                    waits for
                    {task.depends_on.map((d) => (
                      <span key={d} className={statusByRole.get(d) === "done" ? "done" : ""}>
                        {statusByRole.get(d) === "done" ? "✓ " : ""}
                        {d}
                      </span>
                    ))}
                  </div>
                )}

                {task.branch_name && (
                  <div style={{ display: "flex", alignItems: "center", gap: 5, flexWrap: "wrap" }}>
                    <span
                      style={{
                        fontFamily: "var(--font-mono)",
                        fontSize: 9.5,
                        color: "var(--emerald)",
                        display: "inline-flex",
                        alignItems: "center",
                        gap: 3,
                      }}
                    >
                      <GitBranch size={9} /> {task.branch_name.replace(/^jarvis\//, "")}
                    </span>
                    {wt && (
                      <span
                        className={`pill ${wt.merge_check.clean ? "emerald" : "crimson"}`}
                        style={{ fontSize: 8, padding: "1px 5px" }}
                      >
                        {wt.merge_check.clean
                          ? "CLEAN"
                          : `CONFLICTS (${wt.merge_check.conflicts.length})`}
                      </span>
                    )}
                  </div>
                )}

                {taskWaitText(task) && (
                  <div className="mission-wait">
                    <Hourglass size={10} /> {taskWaitText(task)}
                  </div>
                )}

                {(task.error || task.result_summary) && (
                  <div
                    className="mission-worker-summary"
                    style={{ color: task.error ? "var(--crimson)" : "var(--text-muted)" }}
                  >
                    {task.error || task.result_summary}
                  </div>
                )}

                {task.opencode_session_id && (
                  <div className="mission-worker-cta">
                    <span>Open transcript</span>
                    <ArrowRight size={11} />
                  </div>
                )}
              </button>
            );
  };

  return (
    <div className="swarm-detail-view">
      {/* Pinned Swarm Header */}
      <div className="hud-card swarm-header-card">
        <div className="swarm-header-top">
          <div style={{ minWidth: 0, display: "flex", flexDirection: "column", gap: 4 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 7, flexWrap: "wrap" }}>
              {onBackMobile && (
                <button
                  type="button"
                  className="btn ghost sm mobile-only-inline"
                  onClick={onBackMobile}
                >
                  <ArrowLeft size={13} /> Swarms
                </button>
              )}
              <Layers size={14} style={{ color: "var(--cyan)", flexShrink: 0 }} />
              <strong style={{ fontSize: 15 }}>{currentMission.title}</strong>
              <span className={`pill ${missionStatusTone(currentMission.status)}`} style={{ fontSize: 9.5 }}>
                {currentMission.status.replace("_", " ").toUpperCase()}
              </span>
              <button
                type="button"
                className={`pill ${currentMission.mode === "autonomous" ? "emerald" : "muted"}`}
                style={{ fontSize: 9.5, cursor: "pointer", border: "none" }}
                onClick={() => {
                  const next = currentMission.mode === "autonomous" ? "supervised" : "autonomous";
                  void api.setMissionMode(currentMission.id, next);
                }}
                title={
                  currentMission.mode === "autonomous"
                    ? "Autonomous: clean merges run without approval. Click to switch to supervised."
                    : "Supervised: merges require approval. Click to switch this swarm to autonomous."
                }
              >
                {currentMission.mode.toUpperCase()}
              </button>
              <button
                type="button"
                className="btn ghost sm"
                style={{ marginLeft: "auto", padding: "0 6px" }}
                onClick={() =>
                  void (currentMission.hidden_at ? api.unhideMission(currentMission.id) : api.hideMission(currentMission.id))
                }
                title={
                  currentMission.hidden_at
                    ? "Show this mission in the chat's agents strip again"
                    : "Hide this mission from the chat. Nothing is stopped, merged or deleted."
                }
              >
                {currentMission.hidden_at ? <Eye size={12} /> : <EyeOff size={12} />}{" "}
                {currentMission.hidden_at ? "Unhide" : "Hide from chat"}
              </button>
              <button
                type="button"
                className="btn ghost sm"
                style={{ padding: "0 6px" }}
                onClick={() => openSettings("orchestrator_mode")}
                title="Mission settings: merging, reviews, test commands, machines"
              >
                <Settings2 size={12} /> Settings
              </button>
            </div>
            <div style={{ fontSize: 12.5, color: "var(--text-muted)", lineHeight: 1.4 }}>
              {currentMission.goal}
            </div>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: 10.5, color: "var(--text-dim)" }}>
              {currentMission.project} · {doneCount}/{currentMission.tasks.length} tasks done ({pct}%)
              {currentMission.base_branch ? ` · base: ${currentMission.base_branch}` : ""}
            </div>
            {missionWaitText(currentMission) && (
              <div className="mission-wait mission-level">
                <Hourglass size={11} /> {missionWaitText(currentMission)}
              </div>
            )}
          </div>

          <div style={{ display: "flex", gap: 6, flexWrap: "wrap", flexShrink: 0, alignItems: "center" }}>
            <button
              type="button"
              className="btn ghost sm"
              onClick={() => void refreshDetail()}
              title="Refresh swarm status"
            >
              <RefreshCw size={12} />
            </button>
            {currentMission.tasks.some((t) => t.status === "queued") && (
              <button
                type="button"
                className="btn ghost sm"
                onClick={() => void handleDispatch()}
                disabled={busy}
              >
                <Play size={11} /> Dispatch
              </button>
            )}
            {mergeableCount > 0 && currentMission.status !== "completed" && (
              <button
                type="button"
                className="btn primary sm"
                onClick={() => void handleMergeMission()}
                disabled={busy || hasConflicts}
                title={
                  hasConflicts
                    ? "Resolve merge conflicts before merging"
                    : `Merge ${mergeableCount} completed worktree branch(es) and clean up`
                }
              >
                <GitMerge size={12} /> Merge All ({mergeableCount})
              </button>
            )}
            {["running", "reviewing", "awaiting_user"].includes(currentMission.status) && (
              <button
                type="button"
                className="btn danger sm"
                onClick={() => void handleAbortMission()}
                disabled={busy}
              >
                <Square size={11} /> Abort
              </button>
            )}
            {onDeleteMission && (
              <button
                type="button"
                className="btn ghost sm coding-header-del"
                onClick={() => onDeleteMission(currentMission.id)}
                disabled={busy}
                title="Remove swarm"
              >
                <Trash2 size={12} />
              </button>
            )}
          </div>
        </div>

        <div className="gpu-bar" style={{ marginTop: 8 }}>
          <div className="gpu-bar-fill" style={{ width: `${pct}%` }} />
        </div>

        {currentMission.summary && (
          <div style={{ fontSize: 12, color: "var(--text-main)", marginTop: 8, lineHeight: 1.45 }}>
            {currentMission.summary}
          </div>
        )}
      </div>

      {/* Scrollable Swarm Body: Worker Grid + Shared Notes */}
      <div className="swarm-detail-scroll">
        <div className="hud-label" style={{ marginBottom: 6 }}>
          <span>WORKERS ({currentMission.tasks.length}) — CLICK ANY WORKER TO OPEN TRANSCRIPT</span>
        </div>

        {steps.map((stepTasks, i) => (
          <div key={i} className="mission-step">
            {steps.length > 1 && (
              <div className="mission-step-label">
                Step {i + 1}
                {i > 0 && (
                  <span>
                    {" "}
                    · after {Array.from(new Set(stepTasks.flatMap((t) => t.depends_on))).join(", ")}
                  </span>
                )}
              </div>
            )}
            <div className="mission-worker-grid spacious">{stepTasks.map(renderWorker)}</div>
          </div>
        ))}

        {/* Shared Mission Notes */}
        <div className="hud-card" style={{ marginTop: 12 }}>
          <div className="hud-label" style={{ marginBottom: 8 }}>
            <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <MessageSquarePlus size={12} /> SHARED SWARM NOTES ({currentMission.notes.length})
            </span>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {currentMission.notes.length > 0 && (
              <ol className="mission-notes">
                {currentMission.notes.map((n) => (
                  <li key={n.id}>
                    <div className="mission-note-head">
                      <strong>{n.author}</strong>
                      <span>{fmtAgo(n.created_at)}</span>
                    </div>
                    <div className="mission-note-body">{n.content}</div>
                  </li>
                ))}
              </ol>
            )}
            {currentMission.notes.length === 0 && (
              <div style={{ fontSize: 11.5, color: "var(--text-dim)" }}>
                No shared notes yet. Notes are injected into downstream swarm workers.
              </div>
            )}
            <div style={{ display: "flex", gap: 6, marginTop: 4 }}>
              <input
                className="input"
                value={noteInput}
                onChange={(e) => setNoteInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    void handleAddNote();
                  }
                }}
                placeholder="Add shared contract or guidance for downstream workers..."
                style={{ fontSize: 12 }}
              />
              <button
                type="button"
                className="btn primary sm"
                onClick={() => void handleAddNote()}
                disabled={busy || !noteInput.trim()}
              >
                Add
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
