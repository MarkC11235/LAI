import { useEffect, useMemo, useState } from "react";
import { GitBranch, Layers, Play, Plus, Terminal, Trash2, X } from "lucide-react";
import { api } from "../api";
import type {
  JarvisSettings,
  MissionComplexity,
  OrchestratorMode,
  ProjectEntry,
  RegistryModel,
} from "../types";
import { findModelTarget, groupModelsByTarget, resolveEffectiveTargetModels } from "../utils/targets";

interface LaunchAgentModalProps {
  initialKind?: "session" | "swarm";
  settings: JarvisSettings;
  models: RegistryModel[];
  projects: ProjectEntry[];
  onClose: () => void;
  onSessionLaunched: (sessionId: string) => void;
  onSwarmLaunched: (missionId: string) => void;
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

export function LaunchAgentModal({
  initialKind = "session",
  settings,
  models,
  projects,
  onClose,
  onSessionLaunched,
  onSwarmLaunched,
  onNotify,
}: LaunchAgentModalProps) {
  const [kind, setKind] = useState<"session" | "swarm">(initialKind);

  // Single-agent fields
  const [projectInput, setProjectInput] = useState(projects[0]?.name ?? "");
  const [selectedTarget, setSelectedTarget] = useState<string>("");
  const [codingModel, setCodingModel] = useState(settings.default_coding_model);
  const [useWorktree, setUseWorktree] = useState(false);
  const [taskInput, setTaskInput] = useState("");
  const [creating, setCreating] = useState(false);

  // Swarm fields
  const [goal, setGoal] = useState("");
  const [mode, setMode] = useState<OrchestratorMode>(settings.orchestrator_mode ?? "supervised");
  const [initialNote, setInitialNote] = useState("");
  const [draftTasks, setDraftTasks] = useState<DraftTask[]>([
    {
      role: "backend",
      title: "Core implementation",
      prompt: "",
      complexity: "high",
      target: "auto",
      dependsOn: "",
      worktree: true,
    },
    {
      role: "tests",
      title: "Tests & verification",
      prompt: "",
      complexity: "low",
      target: "auto",
      dependsOn: "",
      worktree: true,
    },
  ]);

  const targetGroups = useMemo(() => groupModelsByTarget(models), [models]);
  const effectiveTargets = useMemo(() => resolveEffectiveTargetModels(settings, models), [settings, models]);

  useEffect(() => {
    if (!projectInput && projects.length > 0) {
      setProjectInput(projects[0].name);
    }
  }, [projectInput, projects]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const handleLaunchSession = async () => {
    if (!projectInput.trim() || !taskInput.trim()) return;
    setCreating(true);
    try {
      const res = await api.createCodingSession({
        project: projectInput.trim(),
        task: taskInput.trim(),
        model_id: codingModel,
        target: selectedTarget || undefined,
        worktree: useWorktree,
      });
      const sid = String(res.session_id || "");
      onNotify(
        selectedTarget
          ? `Coding session launched on ${selectedTarget} (${codingModel})`
          : `Coding session launched (${codingModel})`,
        "ok",
      );
      if (sid) onSessionLaunched(sid);
      onClose();
    } catch (err) {
      onNotify(`Launch failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setCreating(false);
    }
  };

  const handleLaunchSwarm = async () => {
    const validTasks = draftTasks.filter((t) => t.role.trim() && t.prompt.trim());
    if (!projectInput.trim() || !goal.trim() || validTasks.length === 0) {
      onNotify("Project, goal, and at least one worker with role + prompt are required", "error");
      return;
    }
    setCreating(true);
    try {
      const res = await api.createMission({
        project: projectInput.trim(),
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
      onNotify(`Swarm launched (${res.dispatched.length}/${validTasks.length} running)`, "ok");
      onSwarmLaunched(res.mission.id);
      onClose();
    } catch (err) {
      onNotify(`Swarm launch failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setCreating(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-panel launch-agent-modal" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, marginBottom: 14 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <span className="hud-label" style={{ marginBottom: 0 }}>
              DISPATCH AGENTS
            </span>
            <div className="agents-seg-tabs" style={{ width: "auto" }}>
              <button
                type="button"
                className={`agents-seg-btn ${kind === "session" ? "active" : ""}`}
                onClick={() => setKind("session")}
              >
                <Terminal size={12} /> Single Agent
              </button>
              <button
                type="button"
                className={`agents-seg-btn ${kind === "swarm" ? "active" : ""}`}
                onClick={() => setKind("swarm")}
              >
                <Layers size={12} /> Multi-Agent Swarm
              </button>
            </div>
          </div>
          <button type="button" className="btn ghost sm" onClick={onClose} title="Close">
            <X size={14} />
          </button>
        </div>

        <datalist id="jarvis-launch-projects">
          {projects.map((p) => (
            <option key={p.path} value={p.name} />
          ))}
        </datalist>

        {kind === "session" ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div className="launch-form-grid">
              <div>
                <div className="mission-field-label">Project (under {settings.projects_root})</div>
                <input
                  className="input"
                  list="jarvis-launch-projects"
                  value={projectInput}
                  onChange={(e) => setProjectInput(e.target.value)}
                  placeholder="LAI"
                />
              </div>
              <div>
                <div className="mission-field-label">Model</div>
                <select
                  className="select"
                  value={codingModel}
                  onChange={(e) => {
                    const nextModel = e.target.value;
                    setCodingModel(nextModel);
                    const tgt = findModelTarget(nextModel, models);
                    if (tgt) setSelectedTarget(tgt);
                  }}
                >
                  {targetGroups.map((g) => (
                    <optgroup key={g.id} label={g.label}>
                      {g.models.map((m) => (
                        <option key={m.id} value={m.id}>
                          [{g.id}] {m.id}
                        </option>
                      ))}
                    </optgroup>
                  ))}
                </select>
              </div>
            </div>

            <div>
              <div className="mission-field-label">Machine / Compute Target</div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
                <button
                  type="button"
                  className={`btn sm ${selectedTarget === "" ? "primary" : "ghost"}`}
                  onClick={() => {
                    setSelectedTarget("");
                    setCodingModel(settings.default_coding_model);
                  }}
                >
                  Auto / Default
                </button>
                {targetGroups.map((g) => (
                  <button
                    type="button"
                    key={g.id}
                    className={`btn sm ${selectedTarget === g.id ? (g.isPeer ? "primary" : "amber") : "ghost"}`}
                    onClick={() => {
                      setSelectedTarget(g.id);
                      if (effectiveTargets[g.id]) setCodingModel(effectiveTargets[g.id]);
                    }}
                  >
                    {g.id}
                  </button>
                ))}
              </div>
            </div>

            <label
              style={{
                display: "flex",
                alignItems: "center",
                gap: 7,
                fontSize: 12,
                color: "var(--text-muted)",
                cursor: "pointer",
              }}
            >
              <input
                type="checkbox"
                checked={useWorktree}
                onChange={(e) => setUseWorktree(e.target.checked)}
              />
              <GitBranch size={12} />
              <span>Isolate in git worktree (safe for parallel edits in same repo)</span>
            </label>

            <div>
              <div className="mission-field-label">Task Instructions</div>
              <textarea
                className="textarea"
                rows={4}
                value={taskInput}
                onChange={(e) => setTaskInput(e.target.value)}
                onKeyDown={(e) => {
                  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                    e.preventDefault();
                    void handleLaunchSession();
                  }
                }}
                placeholder="Describe the engineering task..."
              />
            </div>

            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
              <button type="button" className="btn ghost" onClick={onClose}>
                Cancel
              </button>
              <button
                type="button"
                className="btn primary"
                onClick={() => void handleLaunchSession()}
                disabled={creating || !projectInput.trim() || !taskInput.trim()}
              >
                <Play size={13} /> {creating ? "Launching..." : "Launch Session"}
              </button>
            </div>
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 11 }}>
            <div className="launch-form-grid">
              <div>
                <div className="mission-field-label">Project</div>
                <input
                  className="input"
                  list="jarvis-launch-projects"
                  value={projectInput}
                  onChange={(e) => setProjectInput(e.target.value)}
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
                  <option value="supervised">Supervised (human approves merges)</option>
                  <option value="autonomous">Autonomous (auto-merge clean branches)</option>
                </select>
              </div>
            </div>

            <div>
              <div className="mission-field-label">Overall Swarm Goal</div>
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

            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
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
                  <div className="mission-draft-controls">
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
                      placeholder="waits for (roles)"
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

            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
              <button type="button" className="btn ghost" onClick={onClose}>
                Cancel
              </button>
              <button
                type="button"
                className="btn primary"
                onClick={() => void handleLaunchSwarm()}
                disabled={creating || !projectInput.trim() || !goal.trim()}
              >
                <Play size={13} /> {creating ? "Launching..." : "Launch Swarm"}
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
