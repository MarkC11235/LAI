import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDown,
  Check,
  ChevronDown,
  ChevronRight,
  Clock,
  Cpu,
  FileCode2,
  FolderGit2,
  GitBranch,
  GitMerge,
  Plus,
  RefreshCw,
  Search,
  Send,
  ShieldAlert,
  Square,
  Terminal,
  Trash2,
  Wrench,
  X,
} from "lucide-react";
import { api } from "../api";
import { renderSafeMarkdown } from "../utils/markdown";
import { findModelTarget, groupModelsByTarget, resolveEffectiveTargetModels } from "../utils/targets";
import { MissionBoard } from "./MissionBoard";
import type {
  CodingPermission,
  CodingSessionDetail,
  CodingSessionSummary,
  JarvisSettings,
  ProjectEntry,
  RegistryModel,
  WorktreeInfo,
} from "../types";

interface CodingSessionPanelProps {
  settings: JarvisSettings;
  models: RegistryModel[];
  initialSessionId?: string | null;
  missionSyncVersion?: number;
  onNotify: (text: string, kind?: "info" | "ok" | "error") => void;
}

type ToolPart = NonNullable<CodingSessionDetail["messages"][number]["parts"]>[number];

function repoName(dir: string | undefined | null): string {
  if (!dir) return "workspace";
  const parts = dir.replace(/\/+$/, "").split("/");
  return parts[parts.length - 1] || dir;
}

function fmtAgo(ts: number | undefined): string {
  if (!ts) return "";
  const secs = Math.max(0, Math.floor(Date.now() / 1000 - ts));
  if (secs < 45) return "just now";
  if (secs < 3600) return `${Math.floor(secs / 60)}m ago`;
  if (secs < 86400) return `${Math.floor(secs / 3600)}h ago`;
  return `${Math.floor(secs / 86400)}d ago`;
}

function summarizeToolInput(tool: string, input: unknown): string {
  if (!input || typeof input !== "object") return "";
  const obj = input as Record<string, unknown>;
  const path = obj.filePath ?? obj.file_path ?? obj.path ?? obj.pattern;
  if (typeof path === "string" && path.trim()) return path.trim();
  if (tool === "bash" && typeof obj.command === "string") {
    return obj.command.trim().split("\n")[0].slice(0, 88);
  }
  if (typeof obj.description === "string" && obj.description.trim()) {
    return obj.description.trim().slice(0, 88);
  }
  return "";
}

function formatToolInputBody(tool: string, input: unknown): string | null {
  if (input === undefined || input === null) return null;
  if (typeof input === "string") return input.trim() || null;
  if (typeof input !== "object") return String(input);
  const obj = input as Record<string, unknown>;

  if (tool === "bash" && typeof obj.command === "string") {
    return `$ ${obj.command}`;
  }
  if (tool === "write" && typeof obj.content === "string") {
    const header = obj.filePath || obj.path ? `# ${String(obj.filePath || obj.path)}\n\n` : "";
    const text = obj.content;
    return header + (text.length > 4000 ? `${text.slice(0, 4000)}\n... [truncated ${text.length - 4000} chars]` : text);
  }
  if (tool === "edit" && (typeof obj.oldString === "string" || typeof obj.newString === "string")) {
    const pathLine = obj.filePath || obj.path ? `# ${String(obj.filePath || obj.path)}\n` : "";
    const oldStr = typeof obj.oldString === "string" ? obj.oldString : "";
    const newStr = typeof obj.newString === "string" ? obj.newString : "";
    return `${pathLine}--- old\n${oldStr.slice(0, 1800)}\n+++ new\n${newStr.slice(0, 1800)}`;
  }

  try {
    const pretty = JSON.stringify(obj, null, 2);
    if (!pretty || pretty === "{}") return null;
    return pretty.length > 3500 ? `${pretty.slice(0, 3500)}\n... [truncated]` : pretty;
  } catch {
    return String(input);
  }
}

function ToolCallRow({
  part,
  expanded,
  onToggle,
}: {
  part: ToolPart;
  expanded: boolean;
  onToggle: () => void;
}) {
  const tool = part.tool || "tool";
  const status = part.state?.status || "running";
  const title = part.state?.title || summarizeToolInput(tool, part.state?.input);
  const inputText = expanded ? formatToolInputBody(tool, part.state?.input) : null;
  const outputText = expanded && part.state?.output ? String(part.state.output) : null;
  const errorText = expanded && part.state?.error ? String(part.state.error) : null;

  const statusTone =
    status === "completed" ? "emerald" : status === "error" ? "crimson" : "amber";
  const isFileTool = ["write", "edit", "read", "patch", "multiedit"].includes(tool.toLowerCase());
  const isShellTool = ["bash", "shell", "exec"].includes(tool.toLowerCase());

  return (
    <div className={`agent-tool-row ${expanded ? "open" : ""} ${status === "error" ? "err" : ""}`}>
      <button type="button" className="agent-tool-trigger" onClick={onToggle}>
        <span className="agent-tool-chevron">
          {expanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
        </span>
        <span className="agent-tool-icon">
          {isFileTool ? <FileCode2 size={12} /> : isShellTool ? <Terminal size={12} /> : <Wrench size={12} />}
        </span>
        <span className="agent-tool-name">{tool}</span>
        <span className={`pill ${statusTone}`} style={{ fontSize: 9, padding: "1px 6px" }}>
          {status}
        </span>
        {title && (
          <span className="agent-tool-title" title={title}>
            {title}
          </span>
        )}
      </button>

      {expanded && (
        <div className="agent-tool-body">
          {inputText && (
            <div className="agent-tool-section">
              <div className="agent-tool-section-label">INPUT</div>
              <pre className="agent-tool-pre">{inputText}</pre>
            </div>
          )}
          {outputText && (
            <div className="agent-tool-section">
              <div className="agent-tool-section-label">OUTPUT</div>
              <pre className="agent-tool-pre">
                {outputText.length > 4000
                  ? `${outputText.slice(0, 4000)}\n... [truncated ${outputText.length - 4000} chars]`
                  : outputText}
              </pre>
            </div>
          )}
          {errorText && (
            <div className="agent-tool-section">
              <div className="agent-tool-section-label" style={{ color: "var(--crimson)" }}>
                ERROR
              </div>
              <pre className="agent-tool-pre err">{errorText}</pre>
            </div>
          )}
          {!inputText && !outputText && !errorText && (
            <div style={{ fontSize: 11, color: "var(--text-dim)", fontFamily: "var(--font-mono)" }}>
              No input or output payload recorded for this tool call.
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function CodingSessionPanel({
  settings,
  models,
  initialSessionId,
  missionSyncVersion = 0,
  onNotify,
}: CodingSessionPanelProps) {
  const [opencodeUp, setOpencodeUp] = useState(false);
  const [sessions, setSessions] = useState<CodingSessionSummary[]>([]);
  const [permissions, setPermissions] = useState<CodingPermission[]>([]);
  const [projects, setProjects] = useState<ProjectEntry[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(initialSessionId ?? null);
  const [detail, setDetail] = useState<CodingSessionDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Left sidebar filter & new session drawer
  const [sessionFilter, setSessionFilter] = useState("");
  const [newOpen, setNewOpen] = useState(false);
  const [projectInput, setProjectInput] = useState("");
  const [taskInput, setTaskInput] = useState("");
  const [selectedTarget, setSelectedTarget] = useState<string>("");
  const [codingModel, setCodingModel] = useState(settings.default_coding_model);
  const [useWorktree, setUseWorktree] = useState(false);
  const [creating, setCreating] = useState(false);

  // Worktree inspection & merge controls for isolated sessions
  const [worktreeInfo, setWorktreeInfo] = useState<WorktreeInfo | null>(null);
  const [wtBusy, setWtBusy] = useState(false);

  const targetGroups = useMemo(() => groupModelsByTarget(models), [models]);
  const effectiveTargets = useMemo(
    () => resolveEffectiveTargetModels(settings, models),
    [settings, models],
  );

  // Transcript controls: controlled tool dropdown state + smart auto-scroll
  const [expandedTools, setExpandedTools] = useState<Record<string, boolean>>({});
  const [showJumpBottom, setShowJumpBottom] = useState(false);

  // Follow-up control
  const [followUp, setFollowUp] = useState("");
  const [sending, setSending] = useState(false);
  const [waking, setWaking] = useState(false);

  const selectedIdRef = useRef<string | null>(selectedId);
  const listInFlightRef = useRef(false);
  const detailInFlightRef = useRef(false);
  const transcriptRef = useRef<HTMLDivElement | null>(null);
  const stickToBottomRef = useRef(true);
  const lastScrolledSessionRef = useRef<string | null>(null);
  selectedIdRef.current = selectedId;

  // Sync coding model whenever user switches machine target or default coding model
  useEffect(() => {
    if (selectedTarget && effectiveTargets[selectedTarget]) {
      setCodingModel(effectiveTargets[selectedTarget]);
    } else if (!selectedTarget) {
      setCodingModel(settings.default_coding_model);
    }
  }, [selectedTarget, effectiveTargets, settings.default_coding_model]);

  useEffect(() => {
    if (initialSessionId) setSelectedId(initialSessionId);
  }, [initialSessionId]);

  const scrollTranscriptToBottom = useCallback((behavior: ScrollBehavior = "auto") => {
    const el = transcriptRef.current;
    if (!el) return;
    el.scrollTo({ top: el.scrollHeight, behavior });
    stickToBottomRef.current = true;
    setShowJumpBottom(false);
  }, []);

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
      if (selectedIdRef.current === id) {
        setDetail(d);
      }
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
    if (!selectedId) return;
    stickToBottomRef.current = true;
    lastScrolledSessionRef.current = null;
    setExpandedTools({});
    setShowJumpBottom(false);
    void refreshDetail(selectedId);
  }, [selectedId, refreshDetail]);

  // Snap to latest message whenever a session loads, and keep following if user is near bottom
  const msgCount = detail?.messages.length ?? 0;
  const lastMsgParts = detail?.messages[msgCount - 1]?.parts?.length ?? 0;
  useEffect(() => {
    if (!detail || !selectedId || detail.id !== selectedId) return;
    const isFirstPaintForSession = lastScrolledSessionRef.current !== selectedId;
    if (isFirstPaintForSession) {
      lastScrolledSessionRef.current = selectedId;
      requestAnimationFrame(() => scrollTranscriptToBottom("auto"));
    } else if (stickToBottomRef.current) {
      requestAnimationFrame(() => scrollTranscriptToBottom("smooth"));
    }
  }, [detail, selectedId, msgCount, lastMsgParts, scrollTranscriptToBottom]);

  const handleTranscriptScroll = () => {
    const el = transcriptRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    const atBottom = distanceFromBottom < 120;
    stickToBottomRef.current = atBottom;
    setShowJumpBottom(!atBottom && el.scrollHeight > el.clientHeight + 200);
  };

  const toggleTool = (key: string) => {
    setExpandedTools((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const handleCreate = async () => {
    if (!projectInput.trim() || !taskInput.trim()) return;
    setCreating(true);
    setError(null);
    try {
      const res = await api.createCodingSession({
        project: projectInput.trim(),
        task: taskInput.trim(),
        model_id: codingModel,
        target: selectedTarget || undefined,
        worktree: useWorktree,
      });
      const sid = String(res.session_id || "");
      setTaskInput("");
      setNewOpen(false);
      onNotify(
        selectedTarget
          ? `Coding session launched on ${selectedTarget} (${codingModel})`
          : `Coding session launched (${codingModel})`,
        "ok",
      );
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
    stickToBottomRef.current = true;
    try {
      const sessionModel = selectedSummary?.model_id || codingModel;
      await api.sendCodingMessage(selectedId, followUp.trim(), sessionModel);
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

  const permsBySession = useMemo(() => {
    const map = new Map<string, number>();
    for (const p of permissions) {
      const sid = p.sessionID || "";
      if (sid) map.set(sid, (map.get(sid) ?? 0) + 1);
    }
    return map;
  }, [permissions]);

  const activeCount = useMemo(
    () => sessions.filter((s) => s.status?.type && s.status.type !== "idle").length,
    [sessions],
  );

  const filteredSessions = useMemo(() => {
    const q = sessionFilter.trim().toLowerCase();
    if (!q) return sessions;
    return sessions.filter(
      (s) =>
        s.title.toLowerCase().includes(q) ||
        (s.project_dir || "").toLowerCase().includes(q) ||
        (s.model_id || "").toLowerCase().includes(q),
    );
  }, [sessions, sessionFilter]);

  const selectedSummary = sessions.find((s) => s.id === selectedId) ?? null;

  const refreshWorktree = useCallback(async (id: string) => {
    try {
      const info = await api.codingWorktree(id);
      if (selectedIdRef.current === id) setWorktreeInfo(info);
    } catch {
      if (selectedIdRef.current === id) setWorktreeInfo(null);
    }
  }, []);

  useEffect(() => {
    if (selectedSummary?.branch_name && selectedId) {
      void refreshWorktree(selectedId);
    } else {
      setWorktreeInfo(null);
    }
  }, [selectedId, selectedSummary?.branch_name, refreshWorktree]);

  const handleMergeWorktree = async (commitUncommitted: boolean) => {
    if (!selectedId) return;
    setWtBusy(true);
    try {
      const res = await api.mergeCodingWorktree(selectedId, {
        commit_uncommitted: commitUncommitted,
        cleanup: true,
      });
      onNotify(
        res.merged_commit
          ? `Merged branch -> ${res.merged_commit}${res.cleaned_up ? " (worktree cleaned)" : ""}`
          : "Branch merged",
        "ok",
      );
      await refreshWorktree(selectedId);
      await refreshList();
    } catch (err) {
      onNotify(`Merge failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setWtBusy(false);
    }
  };

  const handleCleanupWorktree = async () => {
    if (!selectedId) return;
    setWtBusy(true);
    try {
      await api.cleanupCodingWorktree(selectedId, { delete_branch: true, force: true });
      onNotify("Worktree removed", "ok");
      await refreshWorktree(selectedId);
      await refreshList();
    } catch (err) {
      onNotify(`Cleanup failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setWtBusy(false);
    }
  };

  return (
    <div className="coding-layout">
      {/* Left: Stark Coding Agent Sidebar */}
      <aside className="coding-list">
        <div className="coding-list-header">
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 7, minWidth: 0 }}>
              <span className={`hud-dot ${opencodeUp ? "emerald" : "off"}`} />
              <div style={{ minWidth: 0 }}>
                <div className="coding-list-brand">OPENCODE AGENTS</div>
                <div className="coding-list-sub">
                  {opencodeUp
                    ? `${activeCount} running · ${sessions.length} total`
                    : "Standby (:4096)"}
                </div>
              </div>
            </div>
            <div style={{ display: "flex", gap: 5, flexShrink: 0 }}>
              <button
                type="button"
                className="btn ghost sm"
                onClick={() => void refreshList()}
                title="Refresh coding sessions"
              >
                <RefreshCw size={12} />
              </button>
              <button
                type="button"
                className={`btn sm ${newOpen ? "amber" : "primary"}`}
                onClick={() => setNewOpen((v) => !v)}
              >
                {newOpen ? <X size={12} /> : <Plus size={12} />} {newOpen ? "Close" : "New"}
              </button>
            </div>
          </div>

          {sessions.length > 3 && (
            <div className="coding-search-wrap">
              <Search size={12} className="coding-search-icon" />
              <input
                className="input coding-search-input"
                value={sessionFilter}
                onChange={(e) => setSessionFilter(e.target.value)}
                placeholder="Filter sessions or repos..."
              />
            </div>
          )}
        </div>

        <div className="coding-list-scroll">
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
                <div style={{ fontSize: 10, color: "var(--text-muted)", marginBottom: 4 }}>
                  Machine / Compute Target
                </div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 4, marginBottom: 6 }}>
                  <button
                    type="button"
                    className={`btn sm ${selectedTarget === "" ? "primary" : "ghost"}`}
                    style={{ fontSize: 10, padding: "2px 7px" }}
                    onClick={() => {
                      setSelectedTarget("");
                      setCodingModel(settings.default_coding_model);
                    }}
                  >
                    Default
                  </button>
                  {targetGroups.map((g) => (
                    <button
                      type="button"
                      key={g.id}
                      className={`btn sm ${selectedTarget === g.id ? (g.isPeer ? "primary" : "amber") : "ghost"}`}
                      style={{ fontSize: 10, padding: "2px 7px" }}
                      onClick={() => {
                        setSelectedTarget(g.id);
                        if (effectiveTargets[g.id]) setCodingModel(effectiveTargets[g.id]);
                      }}
                      title={`Run on ${g.label} (${effectiveTargets[g.id] ?? ""})`}
                    >
                      {g.id}
                    </button>
                  ))}
                </div>
                <div style={{ fontSize: 10, color: "var(--text-muted)", marginBottom: 3 }}>
                  Model
                </div>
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
              <label
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 6,
                  fontSize: 11,
                  color: "var(--text-muted)",
                  cursor: "pointer",
                }}
                title="Creates a separate git worktree + branch so multiple agents can edit this repo concurrently"
              >
                <input
                  type="checkbox"
                  checked={useWorktree}
                  onChange={(e) => setUseWorktree(e.target.checked)}
                />
                <GitBranch size={11} />
                <span>Isolate in git worktree (safe for parallel agents)</span>
              </label>
              <textarea
                className="textarea"
                rows={3}
                value={taskInput}
                onChange={(e) => setTaskInput(e.target.value)}
                onKeyDown={(e) => {
                  if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                    e.preventDefault();
                    void handleCreate();
                  }
                }}
                placeholder="Describe the engineering task..."
              />
              <button
                type="button"
                className="btn primary"
                onClick={() => void handleCreate()}
                disabled={creating || !projectInput.trim() || !taskInput.trim()}
              >
                {creating ? "Initializing..." : "Launch Session"}
              </button>
            </div>
          )}

          {permissions.length > 0 && (
            <div className="hud-card" style={{ borderColor: "rgba(255,77,94,0.55)" }}>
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
                      type="button"
                      className="btn sm primary"
                      onClick={() => void handlePermission(perm.sessionID || selectedId || "", perm.id, "once")}
                    >
                      <Check size={11} /> Once
                    </button>
                    <button
                      type="button"
                      className="btn sm amber"
                      onClick={() => void handlePermission(perm.sessionID || selectedId || "", perm.id, "always")}
                    >
                      Always
                    </button>
                    <button
                      type="button"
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

          <div className="coding-session-list">
            {filteredSessions.map((s) => {
              const busy = Boolean(s.status?.type && s.status.type !== "idle");
              const permCount = permsBySession.get(s.id) ?? 0;
              const isSelected = selectedId === s.id;
              const stateClass = permCount > 0 ? "perm" : busy ? "busy" : "idle";
              return (
                <button
                  type="button"
                  key={s.id}
                  className={`coding-session-card ${isSelected ? "selected" : ""} ${stateClass}`}
                  onClick={() => setSelectedId(s.id)}
                  title={`${s.title}\n${s.project_dir || s.id}`}
                >
                  <div className="coding-session-top">
                    <span className="coding-session-title">{s.title}</span>
                    <span
                      className={`pill ${permCount > 0 ? "crimson" : busy ? "amber" : "muted"}`}
                      style={{ fontSize: 9, padding: "1px 6px", flexShrink: 0 }}
                    >
                      {permCount > 0 ? "APPROVAL" : busy ? s.status?.type || "busy" : "idle"}
                    </span>
                  </div>

                  <div className="coding-session-meta">
                    <span className="coding-meta-chip">
                      <FolderGit2 size={10} />
                      {repoName(s.repo_dir || s.project_dir || s.id)}
                    </span>
                    {s.branch_name && (
                      <span className="coding-meta-chip" style={{ color: "var(--emerald)" }} title={s.branch_name}>
                        <GitBranch size={10} />
                        {s.branch_name.replace(/^jarvis\//, "")}
                      </span>
                    )}
                    {s.model_id && (
                      <span className="coding-meta-chip muted">
                        <Cpu size={10} />
                        {(() => {
                          const tgt = findModelTarget(s.model_id, models);
                          const short = s.model_id.replace("-mtp", "");
                          return tgt && !short.toLowerCase().startsWith(`${tgt.toLowerCase()}/`)
                            ? `${tgt} · ${short}`
                            : short;
                        })()}
                      </span>
                    )}
                    {s.updated_at > 0 && (
                      <span className="coding-meta-time">
                        <Clock size={9} />
                        {fmtAgo(s.updated_at)}
                      </span>
                    )}
                  </div>
                </button>
              );
            })}
            {filteredSessions.length === 0 && (
              <div style={{ fontSize: 12, color: "var(--text-dim)", textAlign: "center", padding: 18 }}>
                {sessions.length === 0
                  ? "No coding sessions yet. Ask J.A.R.V.I.S. or click New."
                  : "No sessions match that filter."}
              </div>
            )}
          </div>
        </div>
      </aside>

      {/* Right: Swarm Mission Control + Pinned Header + Auto-Scrolling Transcript + Pinned Composer */}
      <div className="coding-detail">
        <div style={{ flexShrink: 0, padding: "10px 12px 0" }}>
          <MissionBoard
            settings={settings}
            models={models}
            projects={projects}
            selectedSessionId={selectedId}
            syncVersion={missionSyncVersion}
            onSelectSession={(sid) => {
              setSelectedId(sid);
              void refreshList();
            }}
            onNotify={onNotify}
          />
        </div>
        {selectedId && detail ? (
          <>
            {/* Pinned Session Header */}
            <div className="coding-detail-top">
              <div
                className="hud-card"
                style={{
                  display: "flex",
                  flexWrap: "wrap",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 10,
                }}
              >
                <div style={{ minWidth: 0 }}>
                  <div style={{ fontSize: 15, fontWeight: 600 }}>
                    {String(detail.session?.title || selectedSummary?.title || selectedId)}
                  </div>
                  <div style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--text-muted)" }}>
                    {repoName(selectedSummary?.repo_dir || selectedSummary?.project_dir || String(detail.session?.directory || ""))} ·{" "}
                    {selectedSummary?.model_id || settings.default_coding_model} · {selectedId}
                  </div>
                </div>
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
                  <span className={`pill ${detail.status?.type !== "idle" ? "amber" : "emerald"}`}>
                    {detail.status?.type || "idle"}
                  </span>
                  <button
                    type="button"
                    className="btn ghost sm"
                    onClick={() => scrollTranscriptToBottom("smooth")}
                    title="Jump to latest output"
                  >
                    <ArrowDown size={12} /> Latest
                  </button>
                  <button type="button" className="btn danger sm" onClick={() => void handleAbort(selectedId)}>
                    <Square size={11} /> Abort
                  </button>
                </div>
              </div>

              {/* Isolated Git Worktree Controls */}
              {selectedSummary?.branch_name && (
                <div
                  className="hud-card"
                  style={{
                    padding: "8px 12px",
                    display: "flex",
                    flexWrap: "wrap",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 8,
                    borderColor: worktreeInfo?.merge_check?.clean === false
                      ? "rgba(255,77,94,0.55)"
                      : "rgba(46,229,157,0.35)",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", minWidth: 0 }}>
                    <span className="pill emerald" style={{ fontSize: 10 }}>
                      <GitBranch size={10} /> {selectedSummary.branch_name}
                    </span>
                    {worktreeInfo && (
                      <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--text-muted)" }}>
                        {worktreeInfo.commits.length} commit(s)
                        {worktreeInfo.uncommitted_files.length > 0
                          ? ` · ${worktreeInfo.uncommitted_files.length} uncommitted`
                          : ""}
                        {worktreeInfo.merge_check.clean
                          ? " · Clean merge"
                          : ` · Conflicts: ${worktreeInfo.merge_check.conflicts.slice(0, 3).join(", ")}`}
                      </span>
                    )}
                  </div>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    <button
                      type="button"
                      className="btn ghost sm"
                      onClick={() => selectedId && void refreshWorktree(selectedId)}
                      disabled={wtBusy}
                    >
                      <RefreshCw size={11} /> Check
                    </button>
                    {worktreeInfo?.branch_exists && worktreeInfo.has_changes && (
                      <button
                        type="button"
                        className="btn primary sm"
                        onClick={() => void handleMergeWorktree(worktreeInfo.uncommitted_files.length > 0)}
                        disabled={wtBusy || !worktreeInfo.main_repo_clean || !worktreeInfo.merge_check.clean}
                        title={
                          !worktreeInfo.main_repo_clean
                            ? "Main repo has uncommitted changes — commit or stash before merging"
                            : !worktreeInfo.merge_check.clean
                              ? "Merge conflicts detected"
                              : "Merge branch into main repo and clean up worktree"
                        }
                      >
                        <GitMerge size={11} /> {wtBusy ? "Merging..." : "Merge & Clean"}
                      </button>
                    )}
                    {worktreeInfo?.exists && (
                      <button
                        type="button"
                        className="btn danger sm"
                        onClick={() => void handleCleanupWorktree()}
                        disabled={wtBusy}
                        title="Discard worktree directory and jarvis/* branch"
                      >
                        <Trash2 size={11} /> Discard
                      </button>
                    )}
                  </div>
                </div>
              )}

              {/* Session-level pending permissions */}
              {detail.permissions.length > 0 && (
                <div className="hud-card" style={{ borderColor: "var(--crimson)" }}>
                  <div className="hud-label" style={{ color: "var(--crimson)" }}>
                    <span>ACTION REQUIRED — APPROVAL PROMPT</span>
                  </div>
                  {detail.permissions.map((perm) => (
                    <div
                      key={perm.id}
                      style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10 }}
                    >
                      <span style={{ fontFamily: "var(--font-mono)", fontSize: 12 }}>
                        {perm.title || perm.permission || perm.id}
                      </span>
                      <div style={{ display: "flex", gap: 6 }}>
                        <button
                          type="button"
                          className="btn sm primary"
                          onClick={() => void handlePermission(selectedId, perm.id, "once")}
                        >
                          Approve Once
                        </button>
                        <button
                          type="button"
                          className="btn sm amber"
                          onClick={() => void handlePermission(selectedId, perm.id, "always")}
                        >
                          Always
                        </button>
                        <button
                          type="button"
                          className="btn sm danger"
                          onClick={() => void handlePermission(selectedId, perm.id, "reject")}
                        >
                          Deny
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {/* Changed files summary */}
              {detail.diffs.length > 0 && (
                <div className="hud-card" style={{ padding: "8px 12px" }}>
                  <div className="hud-label" style={{ marginBottom: 5 }}>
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
            </div>

            {/* Scrollable Live Transcript & Tool Activity (opens pinned to latest) */}
            <div className="coding-transcript-wrap">
              <div
                ref={transcriptRef}
                className="coding-transcript"
                onScroll={handleTranscriptScroll}
              >
                {detail.messages.map((msg, idx) => {
                  const role = msg.info?.role || "assistant";
                  const parts = msg.parts || [];
                  const msgKey = msg.info?.id || String(idx);
                  return (
                    <div key={msgKey} className="hud-card" style={{ padding: "10px 12px" }}>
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
                              style={{ marginBottom: 6, fontSize: 13.5 }}
                              dangerouslySetInnerHTML={{
                                __html: renderSafeMarkdown(part.text),
                              }}
                            />
                          );
                        }
                        if (part.type === "tool") {
                          const toolKey = `${msgKey}:${pIdx}`;
                          return (
                            <ToolCallRow
                              key={toolKey}
                              part={part}
                              expanded={Boolean(expandedTools[toolKey])}
                              onToggle={() => toggleTool(toolKey)}
                            />
                          );
                        }
                        return null;
                      })}
                    </div>
                  );
                })}
              </div>

              {showJumpBottom && (
                <button
                  type="button"
                  className="btn sm primary coding-jump-btn"
                  onClick={() => scrollTranscriptToBottom("smooth")}
                >
                  <ArrowDown size={13} /> Jump to Latest
                </button>
              )}
            </div>

            {/* Pinned Direct Human Intervention Prompt */}
            <div className="coding-composer">
              <input
                className="input"
                value={followUp}
                onChange={(e) => setFollowUp(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && void handleFollowUp()}
                placeholder="Steer this coding session directly (both you and J.A.R.V.I.S. share control)..."
              />
              <button
                type="button"
                className="btn primary"
                onClick={() => void handleFollowUp()}
                disabled={sending || !followUp.trim()}
              >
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
            or steer tasks directly.
          </div>
        )}
      </div>
    </div>
  );
}
