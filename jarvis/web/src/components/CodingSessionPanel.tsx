import { useCallback, useEffect, useRef, useState } from "react";
import { marked } from "marked";
import {
  Check,
  FolderGit2,
  Play,
  RefreshCw,
  Send,
  ShieldAlert,
  Square,
  X,
} from "lucide-react";
import { api } from "../api";
import type {
  CodingPermission,
  CodingSessionDetail,
  CodingSessionSummary,
  JarvisSettings,
  ProjectEntry,
  RegistryModel,
} from "../types";

interface CodingSessionPanelProps {
  settings: JarvisSettings;
  models: RegistryModel[];
  initialSessionId?: string | null;
  onNotify: (text: string, kind?: "info" | "ok" | "error") => void;
}

export function CodingSessionPanel({
  settings,
  models,
  initialSessionId,
  onNotify,
}: CodingSessionPanelProps) {
  const [opencodeUp, setOpencodeUp] = useState(false);
  const [sessions, setSessions] = useState<CodingSessionSummary[]>([]);
  const [permissions, setPermissions] = useState<CodingPermission[]>([]);
  const [projects, setProjects] = useState<ProjectEntry[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(initialSessionId ?? null);
  const [detail, setDetail] = useState<CodingSessionDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  // New session form
  const [newOpen, setNewOpen] = useState(false);
  const [projectInput, setProjectInput] = useState("");
  const [taskInput, setTaskInput] = useState("");
  const [codingModel, setCodingModel] = useState(settings.default_coding_model);
  const [creating, setCreating] = useState(false);

  // Follow-up control
  const [followUp, setFollowUp] = useState("");
  const [sending, setSending] = useState(false);
  const [waking, setWaking] = useState(false);

  const selectedIdRef = useRef<string | null>(selectedId);
  const listInFlightRef = useRef(false);
  const detailInFlightRef = useRef(false);
  selectedIdRef.current = selectedId;

  // Sync coding model whenever user switches the SYCL1 Coding Agent model in the right sidebar
  useEffect(() => {
    setCodingModel(settings.default_coding_model);
  }, [settings.default_coding_model]);

  useEffect(() => {
    if (initialSessionId) setSelectedId(initialSessionId);
  }, [initialSessionId]);

  const refreshList = useCallback(async () => {
    if (listInFlightRef.current) return;
    listInFlightRef.current = true;
    try {
      const [sessRes, projRes] = await Promise.all([api.codingSessions(), api.codingProjects()]);
      setOpencodeUp(sessRes.opencode_up);
      setSessions(sessRes.sessions);
      setPermissions(sessRes.permissions);
      setProjects(projRes.projects);
      if (projRes.projects.length > 0) {
        setProjectInput((prev) => prev || projRes.projects[0].name);
      }
      if (sessRes.sessions.length > 0) {
        setSelectedId((prev) => prev || sessRes.sessions[0].id);
      }
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      listInFlightRef.current = false;
    }
  }, []);

  const refreshDetail = useCallback(async (id: string) => {
    if (detailInFlightRef.current) return;
    detailInFlightRef.current = true;
    try {
      const d = await api.codingSessionDetail(id);
      setDetail(d);
    } catch {
      /* session might be offline */
    } finally {
      detailInFlightRef.current = false;
    }
  }, []);

  useEffect(() => {
    void refreshList();
    const timer = window.setInterval(() => {
      void refreshList();
      if (selectedIdRef.current) void refreshDetail(selectedIdRef.current);
    }, 4000);
    return () => clearInterval(timer);
  }, [refreshList, refreshDetail]);

  useEffect(() => {
    if (selectedId) void refreshDetail(selectedId);
  }, [selectedId, refreshDetail]);

  const handleCreate = async () => {
    if (!projectInput.trim() || !taskInput.trim()) return;
    setCreating(true);
    setError(null);
    try {
      const res = await api.createCodingSession({
        project: projectInput.trim(),
        task: taskInput.trim(),
        model_id: codingModel,
      });
      const sid = String(res.session_id || "");
      setTaskInput("");
      setNewOpen(false);
      onNotify("Coding session launched", "ok");
      await refreshList();
      if (sid) setSelectedId(sid);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
      onNotify(`Launch failed: ${msg}`, "error");
    } finally {
      setCreating(false);
    }
  };

  const handleFollowUp = async () => {
    if (!selectedId || !followUp.trim()) return;
    setSending(true);
    try {
      await api.sendCodingMessage(selectedId, followUp.trim(), codingModel);
      setFollowUp("");
      onNotify("Instruction sent to coding agent", "ok");
      await refreshDetail(selectedId);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
      onNotify(`Send failed: ${msg}`, "error");
    } finally {
      setSending(false);
    }
  };

  const handleAbort = async (id: string) => {
    try {
      await api.abortCodingSession(id);
      onNotify("Coding session aborted", "ok");
      await refreshDetail(id);
      await refreshList();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
      onNotify(`Abort failed: ${msg}`, "error");
    }
  };

  const handlePermission = async (sid: string, pid: string, decision: "once" | "always" | "reject") => {
    try {
      await api.replyCodingPermission(sid, pid, decision);
      onNotify(`Permission ${decision}`, "ok");
      await refreshDetail(sid);
      await refreshList();
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setError(msg);
      onNotify(`Permission reply failed: ${msg}`, "error");
    }
  };

  const selectedSummary = sessions.find((s) => s.id === selectedId) ?? null;

  return (
    <div className="coding-layout">
      {/* Left: Session List & Launcher */}
      <div className="coding-list">
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
          <span className="pill amber">
            <span className={`hud-dot ${opencodeUp ? "emerald" : "off"}`} />
            OPENCODE {opencodeUp ? "ONLINE" : "STANDBY"}
          </span>
          <div style={{ display: "flex", gap: 4 }}>
            <button className="btn ghost sm" onClick={() => void refreshList()} title="Refresh">
              <RefreshCw size={12} />
            </button>
            <button className="btn primary sm" onClick={() => setNewOpen((v) => !v)}>
              <Play size={11} /> New
            </button>
          </div>
        </div>

        {!opencodeUp && (
          <div className="hud-card" style={{ fontSize: 12, color: "var(--text-muted)" }}>
            OpenCode (:4096) is in standby. Starting a new session wakes it automatically on SYCL1.
            <button
              type="button"
              className="btn sm amber"
              style={{ marginTop: 8, width: "100%" }}
              disabled={waking}
              onClick={async () => {
                setWaking(true);
                onNotify("Starting OpenCode (:4096)...", "info");
                try {
                  await api.controlService("opencode", "start");
                  onNotify("OpenCode started", "ok");
                  setTimeout(() => void refreshList(), 1200);
                } catch (err) {
                  onNotify(`OpenCode start failed: ${err instanceof Error ? err.message : String(err)}`, "error");
                } finally {
                  setWaking(false);
                }
              }}
            >
              {waking ? "Starting OpenCode..." : "Wake OpenCode Now"}
            </button>
          </div>
        )}

        {newOpen && (
          <div className="hud-card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div className="hud-label" style={{ marginBottom: 0 }}>
              <span>DISPATCH CODING AGENT</span>
            </div>
            <div>
              <div style={{ fontSize: 10, color: "var(--text-muted)", marginBottom: 3 }}>
                Project (under {settings.projects_root} or full path)
              </div>
              <input
                className="input"
                list="jarvis-projects-list"
                value={projectInput}
                onChange={(e) => setProjectInput(e.target.value)}
                placeholder="LAI"
              />
              <datalist id="jarvis-projects-list">
                {projects.map((p) => (
                  <option key={p.path} value={p.name} />
                ))}
              </datalist>
            </div>
            <div>
              <div style={{ fontSize: 10, color: "var(--text-muted)", marginBottom: 3 }}>
                Model (prefer SYCL1 so SYCL0 JARVIS stays hot)
              </div>
              <select
                className="select"
                value={codingModel}
                onChange={(e) => setCodingModel(e.target.value)}
              >
                {models.map((m) => (
                  <option key={m.id} value={m.id}>
                    [{m.device}] {m.id}
                  </option>
                ))}
              </select>
            </div>
            <textarea
              className="textarea"
              rows={3}
              value={taskInput}
              onChange={(e) => setTaskInput(e.target.value)}
              placeholder="Describe the engineering task..."
            />
            <button className="btn primary" onClick={() => void handleCreate()} disabled={creating}>
              {creating ? "Initializing..." : "Launch Session"}
            </button>
          </div>
        )}

        {permissions.length > 0 && (
          <div className="hud-card" style={{ borderColor: "rgba(255,77,94,0.5)" }}>
            <div className="hud-label" style={{ color: "var(--crimson)" }}>
              <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
                <ShieldAlert size={12} /> {permissions.length} PERMISSION(S) WAITING
              </span>
            </div>
            {permissions.map((perm) => (
              <div key={perm.id} style={{ fontSize: 11, marginBottom: 8 }}>
                <div style={{ fontFamily: "var(--font-mono)", color: "var(--text-main)" }}>
                  {perm.title || perm.permission || perm.id}
                </div>
                <div style={{ display: "flex", gap: 5, marginTop: 5 }}>
                  <button
                    className="btn sm primary"
                    onClick={() => void handlePermission(perm.sessionID || selectedId || "", perm.id, "once")}
                  >
                    <Check size={11} /> Once
                  </button>
                  <button
                    className="btn sm amber"
                    onClick={() => void handlePermission(perm.sessionID || selectedId || "", perm.id, "always")}
                  >
                    Always
                  </button>
                  <button
                    className="btn sm danger"
                    onClick={() => void handlePermission(perm.sessionID || selectedId || "", perm.id, "reject")}
                  >
                    <X size={11} /> Deny
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}

        {error && (
          <div style={{ fontSize: 11, color: "var(--crimson)", fontFamily: "var(--font-mono)" }}>{error}</div>
        )}

        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          {sessions.map((s) => {
            const busy = s.status?.type && s.status.type !== "idle";
            return (
              <button
                key={s.id}
                className={`hud-card`}
                onClick={() => setSelectedId(s.id)}
                style={{
                  textAlign: "left",
                  cursor: "pointer",
                  borderColor: selectedId === s.id ? "var(--cyan)" : undefined,
                  padding: "9px 10px",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                  <span
                    style={{
                      fontWeight: 600,
                      fontSize: 12,
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {s.title}
                  </span>
                  <span className={`pill ${busy ? "amber" : "muted"}`}>{s.status?.type || "idle"}</span>
                </div>
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 6,
                    marginTop: 5,
                    fontFamily: "var(--font-mono)",
                    fontSize: 10,
                    color: "var(--text-muted)",
                  }}
                >
                  <FolderGit2 size={11} />
                  <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {s.project_dir || s.id}
                  </span>
                </div>
              </button>
            );
          })}
          {sessions.length === 0 && (
            <div style={{ fontSize: 12, color: "var(--text-dim)", textAlign: "center", padding: 18 }}>
              No coding sessions yet. Ask J.A.R.V.I.S. or click New.
            </div>
          )}
        </div>
      </div>

      {/* Right: Shared Live Monitor & Controller */}
      <div className="coding-detail">
        {selectedId && detail ? (
          <>
            <div
              className="hud-card"
              style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 10 }}
            >
              <div>
                <div style={{ fontSize: 15, fontWeight: 600 }}>
                  {String(detail.session?.title || selectedSummary?.title || selectedId)}
                </div>
                <div style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--text-muted)" }}>
                  {selectedSummary?.project_dir || String(detail.session?.directory || "")} · {selectedId}
                </div>
              </div>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                <span className={`pill ${detail.status?.type !== "idle" ? "amber" : "emerald"}`}>
                  {detail.status?.type || "idle"}
                </span>
                <button className="btn danger sm" onClick={() => void handleAbort(selectedId)}>
                  <Square size={11} /> Abort
                </button>
              </div>
            </div>

            {/* Session-level pending permissions */}
            {detail.permissions.length > 0 && (
              <div className="hud-card" style={{ borderColor: "var(--crimson)" }}>
                <div className="hud-label" style={{ color: "var(--crimson)" }}>
                  <span>ACTION REQUIRED — APPROVAL PROMPT</span>
                </div>
                {detail.permissions.map((perm) => (
                  <div key={perm.id} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10 }}>
                    <span style={{ fontFamily: "var(--font-mono)", fontSize: 12 }}>
                      {perm.title || perm.permission || perm.id}
                    </span>
                    <div style={{ display: "flex", gap: 6 }}>
                      <button className="btn sm primary" onClick={() => void handlePermission(selectedId, perm.id, "once")}>
                        Approve Once
                      </button>
                      <button className="btn sm amber" onClick={() => void handlePermission(selectedId, perm.id, "always")}>
                        Always
                      </button>
                      <button className="btn sm danger" onClick={() => void handlePermission(selectedId, perm.id, "reject")}>
                        Deny
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}

            {/* Changed files summary */}
            {detail.diffs.length > 0 && (
              <div className="hud-card">
                <div className="hud-label">
                  <span>MODIFIED FILES ({detail.diffs.length})</span>
                </div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                  {detail.diffs.map((d, idx) => (
                    <span key={idx} className="pill muted">
                      {d.file || d.path || "file"}
                      {d.additions !== undefined ? ` +${d.additions}/-${d.deletions ?? 0}` : ""}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {/* Live Transcript & Tool Activity */}
            <div style={{ flex: 1, display: "flex", flexDirection: "column", gap: 10 }}>
              {detail.messages.map((msg, idx) => {
                const role = msg.info?.role || "assistant";
                const parts = msg.parts || [];
                return (
                  <div key={msg.info?.id || idx} className="hud-card" style={{ padding: "10px 12px" }}>
                    <div className="hud-label" style={{ marginBottom: 6 }}>
                      <span style={{ color: role === "user" ? "var(--cyan)" : "var(--amber)" }}>
                        {role.toUpperCase()}
                      </span>
                    </div>
                    {parts.map((part, pIdx) => {
                      if (part.type === "text" && part.text) {
                        return (
                          <div
                            key={pIdx}
                            className="msg-prose"
                            style={{ marginBottom: 6, fontSize: 13 }}
                            dangerouslySetInnerHTML={{
                              __html: marked.parse(part.text, { async: false }) as string,
                            }}
                          />
                        );
                      }
                      if (part.type === "tool") {
                        return (
                          <details
                            key={pIdx}
                            style={{
                              fontFamily: "var(--font-mono)",
                              fontSize: 11,
                              padding: "6px 8px",
                              borderRadius: 6,
                              background: "rgba(56,232,255,0.06)",
                              border: "1px solid rgba(56,232,255,0.16)",
                              marginBottom: 5,
                            }}
                          >
                            <summary style={{ cursor: "pointer" }}>
                              <span style={{ color: "var(--cyan)" }}>TOOL: {part.tool}</span>{" "}
                              <span style={{ color: "var(--amber)" }}>[{part.state?.status || "running"}]</span>
                              {part.state?.title ? ` — ${part.state.title}` : ""}
                            </summary>
                            {part.state?.output && (
                              <pre style={{ margin: "6px 0 0", maxHeight: 180, overflow: "auto", whiteSpace: "pre-wrap", color: "var(--text-muted)" }}>
                                {String(part.state.output).slice(0, 3000)}
                              </pre>
                            )}
                          </details>
                        );
                      }
                      return null;
                    })}
                  </div>
                );
              })}
            </div>

            {/* Direct Human Intervention Prompt */}
            <div style={{ display: "flex", gap: 8, position: "sticky", bottom: 0, background: "var(--bg-void)", paddingTop: 8 }}>
              <input
                className="input"
                value={followUp}
                onChange={(e) => setFollowUp(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && void handleFollowUp()}
                placeholder="Steer this coding session directly (both you and J.A.R.V.I.S. share control)..."
              />
              <button className="btn primary" onClick={() => void handleFollowUp()} disabled={sending || !followUp.trim()}>
                <Send size={13} /> Send
              </button>
            </div>
          </>
        ) : (
          <div style={{ margin: "auto", textAlign: "center", color: "var(--text-muted)", maxWidth: 420 }}>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--cyan)", marginBottom: 8 }}>
              SHARED CODING COMMAND CENTER
            </div>
            Select an OpenCode session on the left, launch a new one, or tell J.A.R.V.I.S. verbally to open a
            coding session in any repository. Both you and J.A.R.V.I.S. can monitor output, approve permissions,
            steer tasks, or jump directly into OpenCode.
          </div>
        )}
      </div>
    </div>
  );
}
