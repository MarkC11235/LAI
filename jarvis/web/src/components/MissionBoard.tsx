import { useCallback, useEffect, useMemo, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Cpu,
  GitBranch,
  GitMerge,
  Layers,
  MessageSquarePlus,
  Play,
  Plus,
  RefreshCw,
  Square,
  Trash2,
  X,
} from "lucide-react";
import { api } from "../api";
import type {
  JarvisSettings,
  Mission,
  MissionComplexity,
  MissionStatusResponse,
  OrchestratorMode,
  ProjectEntry,
  RegistryModel,
} from "../types";
import { groupModelsByTarget } from "../utils/targets";

interface MissionBoardProps {
  settings: JarvisSettings;
  models: RegistryModel[];
  projects: ProjectEntry[];
  selectedSessionId: string | null;
  syncVersion: number;
  onSelectSession: (sessionId: string) => void;
  onNotify: (text: string, kind?: "info" | "ok" | "error") => void;
}

interface DraftTask {
  role: string;
  title: string;
  prompt: string;
  complexity: MissionComplexity;
  target: string;
  dependsOn: string;
  worktree: boolean;
}

function statusPillTone(status: string): string {
  if (status === "completed" || status === "done") return "emerald";
  if (status === "running" || status === "reviewing" || status === "awaiting_user") return "amber";
  if (status === "failed" || status === "waiting_permission") return "crimson";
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
  settings,
  models,
  projects,
  selectedSessionId,
  syncVersion,
  onSelectSession,
  onNotify,
}: MissionBoardProps) {
  const [missions, setMissions] = useState<Mission[]>([]);
  const [selectedMissionId, setSelectedMissionId] = useState<string | null>(null);
  const [detail, setDetail] = useState<MissionStatusResponse | null>(null);
  const [expanded, setExpanded] = useState(true);
  const [notesOpen, setNotesOpen] = useState(false);
  const [noteInput, setNoteInput] = useState("");
  const [busy, setBusy] = useState(false);

  // Quick swarm launcher
  const [launchOpen, setLaunchOpen] = useState(false);
  const [project, setProject] = useState("");
  const [goal, setGoal] = useState("");
  const [mode, setMode] = useState<OrchestratorMode>(settings.orchestrator_mode ?? "supervised");
  const [initialNote, setInitialNote] = useState("");
  const [draftTasks, setDraftTasks] = useState<DraftTask[]>([
    { role: "backend", title: "Core implementation", prompt: "", complexity: "high", target: "auto", dependsOn: "", worktree: true },
    { role: "tests", title: "Tests & verification", prompt: "", complexity: "low", target: "auto", dependsOn: "", worktree: true },
  ]);

  const targetGroups = useMemo(() => groupModelsByTarget(models), [models]);

  useEffect(() => {
    setMode(settings.orchestrator_mode ?? "supervised");
  }, [settings.orchestrator_mode]);

  useEffect(() => {
    if (!project && projects.length > 0) {
      setProject(projects[0].name);
    }
  }, [project, projects]);

  const refreshMissions = useCallback(async () => {
    try {
      const list = await api.listMissions(undefined, 20);
      setMissions(list);
      setSelectedMissionId((prev) => {
        if (prev && list.some((m) => m.id === prev)) return prev;
        return list[0]?.id ?? null;
      });
    } catch {
      /* transient error */
    }
  }, []);

  const refreshDetail = useCallback(async (id: string) => {
    try {
      const d = await api.getMission(id);
      setDetail(d);
    } catch {
      /* mission might not exist */
    }
  }, []);

  useEffect(() => {
    void refreshMissions();
  }, [refreshMissions, syncVersion]);

  useEffect(() => {
    if (selectedMissionId) {
      void refreshDetail(selectedMissionId);
    } else {
      setDetail(null);
    }
  }, [selectedMissionId, syncVersion, refreshDetail]);

  const activeMissionCount = useMemo(
    () => missions.filter((m) => ["running", "reviewing", "awaiting_user"].includes(m.status)).length,
    [missions],
  );

  const currentMission = detail?.mission ?? missions.find((m) => m.id === selectedMissionId) ?? null;

  const handleDispatch = async (id: string) => {
    setBusy(true);
    try {
      const res = await api.dispatchMission(id);
      onNotify(`Dispatched ${res.dispatched.length} queued worker(s)`, "ok");
      await refreshDetail(id);
      await refreshMissions();
    } catch (err) {
      onNotify(`Dispatch failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setBusy(false);
    }
  };

  const handleMergeMission = async (id: string) => {
    setBusy(true);
    try {
      const res = await api.mergeMission(id, { commit_uncommitted: true, cleanup: true });
      if (!res.ok) {
        onNotify(res.error || "Merge blocked", "error");
      } else {
        onNotify(`Merged ${res.merged?.length ?? 0} worktree branch(es)`, "ok");
      }
      await refreshDetail(id);
      await refreshMissions();
    } catch (err) {
      onNotify(`Merge failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setBusy(false);
    }
  };

  const handleAbortMission = async (id: string) => {
    setBusy(true);
    try {
      await api.abortMission(id);
      onNotify("Mission aborted", "ok");
      await refreshDetail(id);
      await refreshMissions();
    } catch (err) {
      onNotify(`Abort failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setBusy(false);
    }
  };

  const handleAddNote = async () => {
    if (!currentMission || !noteInput.trim()) return;
    setBusy(true);
    try {
      await api.addMissionNote(currentMission.id, noteInput.trim(), "user");
      setNoteInput("");
      await refreshDetail(currentMission.id);
    } catch (err) {
      onNotify(`Note failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setBusy(false);
    }
  };

  const handleLaunchSwarm = async () => {
    const validTasks = draftTasks.filter((t) => t.role.trim() && t.prompt.trim());
    if (!project.trim() || !goal.trim() || validTasks.length === 0) {
      onNotify("Project, goal, and at least one task with role + prompt are required", "error");
      return;
    }
    setBusy(true);
    try {
      const res = await api.createMission({
        project: project.trim(),
        goal: goal.trim(),
        mode,
        initial_note: initialNote.trim() || undefined,
        tasks: validTasks.map((t) => ({
          role: t.role.trim(),
          title: t.title.trim() || t.role.trim(),
          prompt: t.prompt.trim(),
          complexity: t.complexity,
          target: t.target || "auto",
          depends_on: t.dependsOn
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean),
          worktree: t.worktree,
        })),
      });
      setLaunchOpen(false);
      setGoal("");
      setInitialNote("");
      setExpanded(true);
      setSelectedMissionId(res.mission.id);
      onNotify(
        `Swarm launched (${res.dispatched.length}/${validTasks.length} worker(s) running)`,
        "ok",
      );
      await refreshMissions();
      await refreshDetail(res.mission.id);
    } catch (err) {
      onNotify(`Launch failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setBusy(false);
    }
  };

  const mergeableCount = useMemo(() => {
    if (!currentMission) return 0;
    return currentMission.tasks.filter((t) => t.status === "done" && t.branch_name && t.worktree_dir).length;
  }, [currentMission]);

  const hasConflicts = useMemo(() => {
    if (!detail?.worktrees) return false;
    return Object.values(detail.worktrees).some((wt) => wt.merge_check && !wt.merge_check.clean);
  }, [detail]);

  return (
    <div className="mission-board hud-card">
      <div className="mission-board-header">
        <button
          type="button"
          className="mission-board-toggle"
          onClick={() => setExpanded((v) => !v)}
        >
          {expanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
          <Layers size={13} style={{ color: "var(--cyan)" }} />
          <span className="mission-board-brand">SWARM MISSION CONTROL</span>
          {activeMissionCount > 0 && (
            <span className="pill amber" style={{ fontSize: 9, padding: "1px 6px" }}>
              {activeMissionCount} ACTIVE
            </span>
          )}
          {missions.length > 0 && activeMissionCount === 0 && (
            <span className="pill muted" style={{ fontSize: 9, padding: "1px 6px" }}>
              {missions.length} TOTAL
            </span>
          )}
        </button>

        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <button
            type="button"
            className="btn ghost sm"
            onClick={() => {
              void refreshMissions();
              if (selectedMissionId) void refreshDetail(selectedMissionId);
            }}
            title="Refresh swarm missions"
          >
            <RefreshCw size={11} />
          </button>
          <button
            type="button"
            className={`btn sm ${launchOpen ? "amber" : "primary"}`}
            onClick={() => {
              setLaunchOpen((v) => !v);
              setExpanded(true);
            }}
          >
            {launchOpen ? <X size={11} /> : <Plus size={11} />} {launchOpen ? "Close" : "New Swarm"}
          </button>
        </div>
      </div>

      {launchOpen && (
        <div className="mission-launcher">
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
            <div>
              <div className="mission-field-label">Project</div>
              <input
                className="input"
                list="jarvis-projects-list"
                value={project}
                onChange={(e) => setProject(e.target.value)}
                placeholder="LAI"
              />
            </div>
            <div>
              <div className="mission-field-label">Orchestrator Mode</div>
              <select
                className="select"
                value={mode}
                onChange={(e) => setMode(e.target.value as OrchestratorMode)}
              >
                <option value="supervised">Supervised (approve merges)</option>
                <option value="autonomous">Autonomous (auto-merge clean)</option>
              </select>
            </div>
          </div>

          <div>
            <div className="mission-field-label">Overall Mission Goal</div>
            <input
              className="input"
              value={goal}
              onChange={(e) => setGoal(e.target.value)}
              placeholder="e.g. Add rate limiting with unit tests and updated docs"
            />
          </div>

          <div>
            <div className="mission-field-label">Shared Contract / Note (optional)</div>
            <input
              className="input"
              value={initialNote}
              onChange={(e) => setInitialNote(e.target.value)}
              placeholder="Shared interfaces, file boundaries, or constraints visible to all workers"
            />
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span className="mission-field-label" style={{ marginBottom: 0 }}>
                Workers ({draftTasks.length})
              </span>
              <button
                type="button"
                className="btn ghost sm"
                onClick={() =>
                  setDraftTasks((prev) => [
                    ...prev,
                    {
                      role: `worker-${prev.length + 1}`,
                      title: "",
                      prompt: "",
                      complexity: "medium",
                      target: "auto",
                      dependsOn: "",
                      worktree: true,
                    },
                  ])
                }
              >
                <Plus size={11} /> Add Worker
              </button>
            </div>

            {draftTasks.map((dt, idx) => (
              <div key={idx} className="mission-draft-row">
                <div style={{ display: "grid", gridTemplateColumns: "110px 95px 100px 1fr auto", gap: 6 }}>
                  <input
                    className="input"
                    value={dt.role}
                    onChange={(e) =>
                      setDraftTasks((prev) =>
                        prev.map((x, i) => (i === idx ? { ...x, role: e.target.value } : x)),
                      )
                    }
                    placeholder="role"
                  />
                  <select
                    className="select"
                    value={dt.complexity}
                    onChange={(e) =>
                      setDraftTasks((prev) =>
                        prev.map((x, i) =>
                          i === idx ? { ...x, complexity: e.target.value as MissionComplexity } : x,
                        ),
                      )
                    }
                    title="Complexity drives smart node selection"
                  >
                    <option value="high">High</option>
                    <option value="medium">Medium</option>
                    <option value="low">Low</option>
                  </select>
                  <select
                    className="select"
                    value={dt.target}
                    onChange={(e) =>
                      setDraftTasks((prev) =>
                        prev.map((x, i) => (i === idx ? { ...x, target: e.target.value } : x)),
                      )
                    }
                    title="Machine target"
                  >
                    <option value="auto">Auto</option>
                    {targetGroups
                      .filter((g) => g.id !== "SYCL0" && g.id !== "ALL")
                      .map((g) => (
                        <option key={g.id} value={g.id}>
                          {g.id}
                        </option>
                      ))}
                  </select>
                  <input
                    className="input"
                    value={dt.dependsOn}
                    onChange={(e) =>
                      setDraftTasks((prev) =>
                        prev.map((x, i) => (i === idx ? { ...x, dependsOn: e.target.value } : x)),
                      )
                    }
                    placeholder="depends_on roles (comma-sep, optional)"
                  />
                  {draftTasks.length > 1 && (
                    <button
                      type="button"
                      className="btn ghost sm"
                      onClick={() => setDraftTasks((prev) => prev.filter((_, i) => i !== idx))}
                      title="Remove worker"
                    >
                      <Trash2 size={11} />
                    </button>
                  )}
                </div>
                <textarea
                  className="textarea"
                  rows={2}
                  value={dt.prompt}
                  onChange={(e) =>
                    setDraftTasks((prev) =>
                      prev.map((x, i) => (i === idx ? { ...x, prompt: e.target.value } : x)),
                    )
                  }
                  placeholder={`Instructions for ${dt.role || "worker"}...`}
                />
              </div>
            ))}
          </div>

          <div style={{ display: "flex", justifyContent: "flex-end", gap: 6 }}>
            <button type="button" className="btn ghost sm" onClick={() => setLaunchOpen(false)}>
              Cancel
            </button>
            <button
              type="button"
              className="btn primary sm"
              onClick={() => void handleLaunchSwarm()}
              disabled={busy}
            >
              <Play size={11} /> {busy ? "Launching..." : "Launch Swarm"}
            </button>
          </div>
        </div>
      )}

      {expanded && missions.length > 0 && currentMission && (
        <div className="mission-board-body">
          {missions.length > 1 && (
            <div className="mission-pill-strip">
              {missions.slice(0, 8).map((m) => {
                const done = m.tasks.filter((t) => t.status === "done").length;
                return (
                  <button
                    type="button"
                    key={m.id}
                    className={`mission-selector-pill ${m.id === currentMission.id ? "active" : ""}`}
                    onClick={() => setSelectedMissionId(m.id)}
                  >
                    <span className={`hud-dot ${statusPillTone(m.status) === "emerald" ? "emerald" : "off"}`} />
                    <span>{m.title.slice(0, 26)}</span>
                    <span style={{ opacity: 0.7 }}>
                      {done}/{m.tasks.length}
                    </span>
                  </button>
                );
              })}
            </div>
          )}

          {/* Selected Mission Summary Bar */}
          <div className="mission-summary-row">
            <div style={{ minWidth: 0 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                <strong style={{ fontSize: 13 }}>{currentMission.title}</strong>
                <span className={`pill ${statusPillTone(currentMission.status)}`} style={{ fontSize: 9 }}>
                  {currentMission.status.replace("_", " ").toUpperCase()}
                </span>
                <span
                  className={`pill ${currentMission.mode === "autonomous" ? "emerald" : ""}`}
                  style={{ fontSize: 9 }}
                >
                  {currentMission.mode.toUpperCase()}
                </span>
                <span style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--text-dim)" }}>
                  {currentMission.project} · {currentMission.tasks.filter((t) => t.status === "done").length}/
                  {currentMission.tasks.length} done
                </span>
              </div>
              {currentMission.summary && (
                <div style={{ fontSize: 11.5, color: "var(--text-muted)", marginTop: 3 }}>
                  {currentMission.summary}
                </div>
              )}
            </div>

            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", flexShrink: 0 }}>
              {currentMission.tasks.some((t) => t.status === "queued") && (
                <button
                  type="button"
                  className="btn ghost sm"
                  onClick={() => void handleDispatch(currentMission.id)}
                  disabled={busy}
                  title="Attempt to dispatch queued tasks onto free nodes"
                >
                  <Play size={11} /> Dispatch
                </button>
              )}
              {mergeableCount > 0 && currentMission.status !== "completed" && (
                <button
                  type="button"
                  className="btn primary sm"
                  onClick={() => void handleMergeMission(currentMission.id)}
                  disabled={busy || hasConflicts}
                  title={
                    hasConflicts
                      ? "Resolve merge conflicts before merging"
                      : `Merge ${mergeableCount} completed worktree branch(es) and clean up`
                  }
                >
                  <GitMerge size={11} /> Merge All ({mergeableCount})
                </button>
              )}
              {["running", "reviewing", "awaiting_user"].includes(currentMission.status) && (
                <button
                  type="button"
                  className="btn danger sm"
                  onClick={() => void handleAbortMission(currentMission.id)}
                  disabled={busy}
                >
                  <Square size={10} /> Abort
                </button>
              )}
            </div>
          </div>

          {/* Worker Cards Grid */}
          <div className="mission-worker-grid">
            {currentMission.tasks.map((task) => {
              const wt = detail?.worktrees?.[task.role];
              const isSelected = Boolean(task.opencode_session_id && selectedSessionId === task.opencode_session_id);
              const targetDisplay = task.resolved_target || task.target || "auto";
              return (
                <button
                  type="button"
                  key={task.id}
                  className={`mission-worker-card ${isSelected ? "selected" : ""}`}
                  onClick={() => task.opencode_session_id && onSelectSession(task.opencode_session_id)}
                  disabled={!task.opencode_session_id}
                  title={
                    task.opencode_session_id
                      ? `Click to inspect ${task.role} OpenCode transcript`
                      : "Waiting in queue"
                  }
                >
                  <div className="mission-worker-top">
                    <span className="mission-worker-role">{task.role}</span>
                    <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
                      <span className="pill muted" style={{ fontSize: 8.5, padding: "1px 5px" }}>
                        {task.complexity.toUpperCase()}
                      </span>
                      <span
                        className={`pill ${statusPillTone(task.status)}`}
                        style={{ fontSize: 8.5, padding: "1px 5px" }}
                      >
                        {task.status === "waiting_permission" ? "APPROVAL" : task.status.toUpperCase()}
                      </span>
                    </div>
                  </div>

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
                    <div style={{ fontFamily: "var(--font-mono)", fontSize: 9.5, color: "var(--text-dim)" }}>
                      waits for: {task.depends_on.join(", ")}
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

                  {(task.error || task.result_summary) && (
                    <div
                      className="mission-worker-summary"
                      style={{ color: task.error ? "var(--crimson)" : "var(--text-muted)" }}
                    >
                      {task.error || task.result_summary}
                    </div>
                  )}
                </button>
              );
            })}
          </div>

          {/* Shared Mission Notes */}
          <div style={{ borderTop: "1px solid var(--border-subtle)", paddingTop: 6 }}>
            <button
              type="button"
              className="btn ghost sm"
              style={{ fontSize: 10, padding: "2px 6px" }}
              onClick={() => setNotesOpen((v) => !v)}
            >
              <MessageSquarePlus size={11} /> Shared Notes ({currentMission.notes.length})
            </button>
            {notesOpen && (
              <div style={{ display: "flex", flexDirection: "column", gap: 5, marginTop: 6 }}>
                {currentMission.notes.map((n) => (
                  <div
                    key={n.id}
                    style={{
                      fontSize: 11,
                      fontFamily: "var(--font-mono)",
                      color: "var(--text-muted)",
                      background: "rgba(4, 10, 16, 0.55)",
                      padding: "4px 8px",
                      borderRadius: 6,
                    }}
                  >
                    <strong style={{ color: "var(--cyan)" }}>{n.author}:</strong> {n.content}
                  </div>
                ))}
                <div style={{ display: "flex", gap: 6 }}>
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
                    style={{ fontSize: 11.5 }}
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
            )}
          </div>
        </div>
      )}
    </div>
  );
}
