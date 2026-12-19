import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDown,
  ArrowLeft,
  ChevronDown,
  ChevronRight,
  Clock,
  Cpu,
  Eye,
  EyeOff,
  FileCode2,
  FolderGit2,
  GitBranch,
  GitMerge,
  Layers,
  Plus,
  RefreshCw,
  Search,
  Send,
  ShieldAlert,
  Square,
  Terminal,
  Trash2,
  Wrench,
} from "lucide-react";
import { api } from "../api";
import { renderSafeMarkdown } from "../utils/markdown";
import { findModelTarget } from "../utils/targets";
import { LaunchAgentModal } from "./LaunchAgentModal";
import { MissionBoard, missionStatusTone } from "./MissionBoard";
import type {
  CodingPermission,
  CodingSessionDetail,
  CodingSessionSummary,
  JarvisSettings,
  Mission,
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
type SidebarTab = "sessions" | "swarms";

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
  const [watcherHealth, setWatcherHealth] = useState("Checking watcher…");
  const [opencodeUp, setOpencodeUp] = useState(false);
  const [sessions, setSessions] = useState<CodingSessionSummary[]>([]);
  const [missions, setMissions] = useState<Mission[]>([]);
  const [permissions, setPermissions] = useState<CodingPermission[]>([]);
  const [projects, setProjects] = useState<ProjectEntry[]>([]);
  const [error, setError] = useState<string | null>(null);

  // Navigation state: unified Sessions | Swarms sidebar + full-height right pane
  const [sidebarTab, setSidebarTab] = useState<SidebarTab>("sessions");
  const [viewKind, setViewKind] = useState<"session" | "swarm">("session");
  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(initialSessionId ?? null);
  const [selectedMissionId, setSelectedMissionId] = useState<string | null>(null);
  const [returnToMission, setReturnToMission] = useState<Mission | null>(null);
  const [mobilePane, setMobilePane] = useState<"list" | "detail">(initialSessionId ? "detail" : "list");

  // Search, launcher modal & session detail state
  const [searchFilter, setSearchFilter] = useState("");
  const [launchModalOpen, setLaunchModalOpen] = useState(false);
  const [detail, setDetail] = useState<CodingSessionDetail | null>(null);
  const [worktreeInfo, setWorktreeInfo] = useState<WorktreeInfo | null>(null);
  const [wtBusy, setWtBusy] = useState(false);
  const [filesOpen, setFilesOpen] = useState(false);

  // Transcript controls
  const [expandedTools, setExpandedTools] = useState<Record<string, boolean>>({});
  const [showJumpBottom, setShowJumpBottom] = useState(false);
  const [followUp, setFollowUp] = useState("");
  const [sending, setSending] = useState(false);
  const [waking, setWaking] = useState(false);

  const selectedIdRef = useRef<string | null>(selectedSessionId);
  const listInFlightRef = useRef(false);
  // Ids removed in this tab: an in-flight poll started before the delete must not bring them back.
  const deletedSessionIdsRef = useRef<Set<string>>(new Set());
  const deletedMissionIdsRef = useRef<Set<string>>(new Set());
  const detailInFlightRef = useRef(false);
  const transcriptRef = useRef<HTMLDivElement | null>(null);
  const stickToBottomRef = useRef(true);
  const lastScrolledSessionRef = useRef<string | null>(null);
  selectedIdRef.current = selectedSessionId;

  useEffect(() => {
    if (initialSessionId) {
      setSelectedSessionId(initialSessionId);
      setViewKind("session");
      setReturnToMission(null);
      setMobilePane("detail");
    }
  }, [initialSessionId]);

  const scrollTranscriptToBottom = useCallback((behavior: ScrollBehavior = "auto") => {
    const el = transcriptRef.current;
    if (!el) return;
    el.scrollTo({ top: el.scrollHeight, behavior });
    stickToBottomRef.current = true;
    setShowJumpBottom(false);
  }, []);

  const refreshMissions = useCallback(async () => {
    try {
      const mList = (await api.listMissions(undefined, 25)).filter(
        (m) => !deletedMissionIdsRef.current.has(m.id),
      );
      setMissions(mList);
      setSelectedMissionId((prev) => {
        if (prev && mList.some((m) => m.id === prev)) return prev;
        return mList[0]?.id ?? null;
      });
    } catch {
      /* transient error */
    }
  }, []);

  const refreshList = useCallback(async () => {
    if (listInFlightRef.current) return;
    listInFlightRef.current = true;
    void api.supervision().then(({last_poll, errors}) => {
      const age = Math.max(0, Math.floor(Date.now() / 1000 - last_poll));
      setWatcherHealth(!last_poll ? "Watcher starting" :
        `Watcher ${age > 45 ? "delayed" : "poll"} ${age}s ago${errors ? " · read errors" : ""}`);
    }).catch(() => setWatcherHealth("Watcher unavailable"));
    try {
      const [sessRes, projRes] = await Promise.all([api.codingSessions(), api.codingProjects()]);
      const liveSessions = sessRes.sessions.filter((s) => !deletedSessionIdsRef.current.has(s.id));
      setOpencodeUp(sessRes.opencode_up);
      setSessions(liveSessions);
      setPermissions(sessRes.permissions);
      setProjects(projRes.projects);
      setSelectedSessionId((prev) => {
        if (prev && liveSessions.some((s) => s.id === prev)) return prev;
        return liveSessions[0]?.id ?? null;
      });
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
    void refreshMissions();
    const timer = window.setInterval(() => {
      void refreshList();
      if (selectedIdRef.current) void refreshDetail(selectedIdRef.current);
    }, 4000);
    return () => clearInterval(timer);
  }, [refreshList, refreshMissions, refreshDetail]);

  useEffect(() => {
    void refreshMissions();
    void refreshList();
  }, [missionSyncVersion, refreshMissions, refreshList]);

  useEffect(() => {
    if (!selectedSessionId) {
      setDetail(null);
      return;
    }
    stickToBottomRef.current = true;
    lastScrolledSessionRef.current = null;
    setExpandedTools({});
    setFilesOpen(false);
    setShowJumpBottom(false);
    void refreshDetail(selectedSessionId);
  }, [selectedSessionId, refreshDetail]);

  const msgCount = detail?.messages.length ?? 0;
  const lastMsgParts = detail?.messages[msgCount - 1]?.parts?.length ?? 0;
  useEffect(() => {
    if (viewKind !== "session" || !detail || !selectedSessionId || detail.id !== selectedSessionId) return;
    const isFirstPaintForSession = lastScrolledSessionRef.current !== selectedSessionId;
    if (isFirstPaintForSession) {
      lastScrolledSessionRef.current = selectedSessionId;
      requestAnimationFrame(() => scrollTranscriptToBottom("auto"));
    } else if (stickToBottomRef.current) {
      requestAnimationFrame(() => scrollTranscriptToBottom("smooth"));
    }
  }, [viewKind, detail, selectedSessionId, msgCount, lastMsgParts, scrollTranscriptToBottom]);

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

  // Map each session_id belonging to a swarm -> { mission, role }
  const swarmInfoBySession = useMemo(() => {
    const map = new Map<string, { mission: Mission; role: string }>();
    for (const m of missions) {
      for (const t of m.tasks) {
        if (t.opencode_session_id) {
          map.set(t.opencode_session_id, { mission: m, role: t.role });
        }
      }
    }
    return map;
  }, [missions]);

  const permsBySession = useMemo(() => {
    const map = new Map<string, number>();
    for (const p of permissions) {
      const sid = p.sessionID || "";
      if (sid) map.set(sid, (map.get(sid) ?? 0) + 1);
    }
    return map;
  }, [permissions]);

  const activeSessionCount = useMemo(
    () =>
      sessions.filter(
        (s) => Boolean(s.status?.type && s.status.type !== "idle") || (permsBySession.get(s.id) ?? 0) > 0,
      ).length,
    [sessions, permsBySession],
  );

  const activeSwarmCount = useMemo(
    () =>
      missions.filter((m) => !m.hidden_at && ["running", "reviewing", "awaiting_user"].includes(m.status)).length,
    [missions],
  );

  // Items hidden from the chat leave this list too, unless "Show hidden" is on.
  // Work still running or waiting on an approval always shows here.
  const [showHidden, setShowHidden] = useState(false);
  const hiddenSessionCount = sessions.filter(
    (s) => s.hidden_at && !(s.status?.type && s.status.type !== "idle") && !permsBySession.get(s.id),
  ).length;
  const hiddenMissionCount = missions.filter((m) => m.hidden_at && !["running", "reviewing"].includes(m.status)).length;

  const filteredSessions = useMemo(() => {
    const q = searchFilter.trim().toLowerCase();
    const visible = showHidden
      ? sessions
      : sessions.filter(
          (s) => !s.hidden_at || s.watch?.alert || Boolean(s.status?.type && s.status.type !== "idle") || permsBySession.has(s.id),
        );
    if (!q) return visible;
    return visible.filter((s) => {
      const sw = swarmInfoBySession.get(s.id);
      return (
        s.title.toLowerCase().includes(q) ||
        (s.project_dir || "").toLowerCase().includes(q) ||
        (s.model_id || "").toLowerCase().includes(q) ||
        (sw?.role || "").toLowerCase().includes(q) ||
        (sw?.mission.title || "").toLowerCase().includes(q)
      );
    });
  }, [sessions, searchFilter, swarmInfoBySession, showHidden, permsBySession]);

  const { activeSessions, recentSessions } = useMemo(() => {
    const active: CodingSessionSummary[] = [];
    const recent: CodingSessionSummary[] = [];
    for (const s of filteredSessions) {
      const busy = Boolean(s.status?.type && s.status.type !== "idle");
      const hasPerm = (permsBySession.get(s.id) ?? 0) > 0;
      if (busy || hasPerm) active.push(s);
      else recent.push(s);
    }
    return { activeSessions: active, recentSessions: recent };
  }, [filteredSessions, permsBySession]);

  const filteredMissions = useMemo(() => {
    const q = searchFilter.trim().toLowerCase();
    const visible = showHidden
      ? missions
      : missions.filter((m) => !m.hidden_at || ["running", "reviewing"].includes(m.status));
    if (!q) return visible;
    return visible.filter(
      (m) =>
        m.title.toLowerCase().includes(q) ||
        m.goal.toLowerCase().includes(q) ||
        m.project.toLowerCase().includes(q),
    );
  }, [missions, searchFilter, showHidden]);

  const setHidden = async (kind: "mission" | "session", id: string, hidden: boolean) => {
    try {
      if (kind === "mission") await (hidden ? api.hideMission(id) : api.unhideMission(id));
      else await (hidden ? api.hideCodingSession(id) : api.unhideCodingSession(id));
      onNotify(hidden ? "Hidden from chat" : "Shown in chat again", "ok");
      void refreshList();
      void refreshMissions();
    } catch (err) {
      onNotify(`Couldn't change that: ${err instanceof Error ? err.message : String(err)}`, "error");
    }
  };

  const handleHideFinished = async () => {
    try {
      const r = await api.hideFinished();
      const n = r.missions_hidden + r.sessions_hidden;
      onNotify(n ? `Hid ${n} finished item${n > 1 ? "s" : ""} from chat` : "Nothing finished to hide", "ok");
      void refreshList();
      void refreshMissions();
    } catch (err) {
      onNotify(`Couldn't hide finished work: ${err instanceof Error ? err.message : String(err)}`, "error");
    }
  };

  const hideToggle = (kind: "mission" | "session", id: string, hidden: boolean, label: string) => (
    <button
      type="button"
      className="btn ghost sm coding-card-del"
      onClick={(e) => {
        e.preventDefault();
        e.stopPropagation();
        void setHidden(kind, id, !hidden);
      }}
      title={hidden ? `Show ${label} in the chat again` : `Hide ${label} from the chat (nothing is stopped or deleted)`}
      aria-label={hidden ? `Unhide ${label}` : `Hide ${label} from chat`}
    >
      {hidden ? <Eye size={12} /> : <EyeOff size={12} />}
    </button>
  );

  const selectedSummary = sessions.find((s) => s.id === selectedSessionId) ?? null;
  const selectedMission = missions.find((m) => m.id === selectedMissionId) ?? null;

  const refreshWorktree = useCallback(async (id: string) => {
    try {
      const info = await api.codingWorktree(id);
      if (selectedIdRef.current === id) setWorktreeInfo(info);
    } catch {
      if (selectedIdRef.current === id) setWorktreeInfo(null);
    }
  }, []);

  useEffect(() => {
    if (selectedSummary?.branch_name && selectedSessionId) {
      void refreshWorktree(selectedSessionId);
    } else {
      setWorktreeInfo(null);
    }
  }, [selectedSessionId, selectedSummary?.branch_name, refreshWorktree]);

  const openSession = (sid: string, fromMission: Mission | null = null) => {
    setSelectedSessionId(sid);
    setReturnToMission(fromMission);
    setViewKind("session");
    setMobilePane("detail");
  };

  const openSwarm = (mid: string) => {
    setSelectedMissionId(mid);
    setViewKind("swarm");
    setReturnToMission(null);
    setMobilePane("detail");
  };

  const handleFollowUp = async () => {
    if (!selectedSessionId || !followUp.trim()) return;
    setSending(true);
    stickToBottomRef.current = true;
    try {
      const sessionModel = selectedSummary?.model_id || settings.default_coding_model;
      await api.sendCodingMessage(selectedSessionId, followUp.trim(), sessionModel);
      setFollowUp("");
      onNotify("Instruction sent to coding agent", "ok");
      await refreshDetail(selectedSessionId);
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

  const handleMergeWorktree = async (commitUncommitted: boolean) => {
    if (!selectedSessionId) return;
    setWtBusy(true);
    try {
      const res = await api.mergeCodingWorktree(selectedSessionId, {
        commit_uncommitted: commitUncommitted,
        cleanup: true,
      });
      onNotify(
        res.merged_commit
          ? `Merged branch -> ${res.merged_commit}${res.cleaned_up ? " (worktree cleaned)" : ""}`
          : "Branch merged",
        "ok",
      );
      await refreshWorktree(selectedSessionId);
      await refreshList();
    } catch (err) {
      onNotify(`Merge failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setWtBusy(false);
    }
  };

  const handleCleanupWorktree = async () => {
    if (!selectedSessionId) return;
    setWtBusy(true);
    try {
      await api.cleanupCodingWorktree(selectedSessionId, { delete_branch: true, force: true });
      onNotify("Worktree removed", "ok");
      await refreshWorktree(selectedSessionId);
      await refreshList();
    } catch (err) {
      onNotify(`Cleanup failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setWtBusy(false);
    }
  };

  const handleDeleteSession = async (session: CodingSessionSummary) => {
    const id = session.id;
    deletedSessionIdsRef.current.add(id);
    setSessions((prev) => {
      const next = prev.filter((s) => s.id !== id);
      if (selectedIdRef.current === id) {
        const fallback = next[0]?.id ?? null;
        setSelectedSessionId(fallback);
        if (!fallback) {
          setDetail(null);
          setMobilePane("list");
        }
      }
      return next;
    });
    try {
      await api.deleteCodingSession(id, session.project_dir || undefined);
      onNotify("Session removed", "ok");
      void refreshList();
      void refreshMissions();
    } catch (err) {
      deletedSessionIdsRef.current.delete(id);
      onNotify(`Remove failed: ${err instanceof Error ? err.message : String(err)}`, "error");
      void refreshList();
    }
  };

  const handleDeleteMission = async (missionId: string) => {
    deletedMissionIdsRef.current.add(missionId);
    setMissions((prev) => {
      const next = prev.filter((m) => m.id !== missionId);
      if (selectedMissionId === missionId) {
        const fallback = next[0]?.id ?? null;
        setSelectedMissionId(fallback);
        if (!fallback) {
          setMobilePane("list");
        }
      }
      return next;
    });
    setReturnToMission((prev) => (prev?.id === missionId ? null : prev));
    try {
      await api.deleteMission(missionId);
      onNotify("Swarm removed", "ok");
      void refreshMissions();
      void refreshList();
    } catch (err) {
      deletedMissionIdsRef.current.delete(missionId);
      onNotify(`Remove failed: ${err instanceof Error ? err.message : String(err)}`, "error");
      void refreshMissions();
    }
  };

  const renderSessionCard = (s: CodingSessionSummary) => {
    const busy = Boolean(s.status?.type && s.status.type !== "idle");
    const permCount = permsBySession.get(s.id) ?? 0;
    const isSelected = viewKind === "session" && selectedSessionId === s.id;
    const stateClass = permCount > 0 ? "perm" : busy ? "busy" : "idle";
    const sw = swarmInfoBySession.get(s.id);
    return (
      <div
        role="button"
        tabIndex={0}
        key={s.id}
        className={`coding-session-card ${isSelected ? "selected" : ""} ${stateClass} ${s.hidden_at ? "hidden-from-chat" : ""}`}
        onClick={() => openSession(s.id, null)}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            openSession(s.id, null);
          }
        }}
        title={`${s.title}\n${s.project_dir || s.id}`}
      >
        <div className="coding-session-top">
          <span className="coding-session-title">{s.title}</span>
          <div className="coding-card-top-right">
            <span
              className={`pill ${permCount > 0 ? "crimson" : busy ? "amber" : "muted"}`}
              style={{ fontSize: 9, padding: "1px 6px", flexShrink: 0 }}
            >
              {permCount > 0 ? "APPROVAL" : s.watch ? s.watch.state : busy ? s.status?.type || "busy" : "idle"}
            </span>
            {s.hidden_at && (
              <span className="pill muted" style={{ fontSize: 9, padding: "1px 6px" }} title="Hidden from the chat">
                HIDDEN
              </span>
            )}
            {s.tracked && hideToggle("session", s.id, Boolean(s.hidden_at), s.title)}
            <button
              type="button"
              className="btn ghost sm coding-card-del"
              onClick={(e) => {
                e.preventDefault();
                e.stopPropagation();
                void handleDeleteSession(s);
              }}
              title="Remove session"
            >
              <Trash2 size={12} />
            </button>
          </div>
        </div>

        {s.watch && (
          <div className="coding-session-meta" style={{flexWrap: "wrap"}}>
            <span className={s.watch.alert ? "pill crimson" : "coding-meta-chip"}>
              {s.watch.state} · {Math.floor(s.watch.age / 60)}m since progress
            </span>
            <button type="button" className="btn ghost sm" title="Read status again without resending"
              onClick={(event) => {
                event.stopPropagation();
                void api.checkAgent(s.id).then(() => setError(null))
                  .catch(() => setError("Could not schedule a check. Refresh the agent list."));
              }}>
              Check now · next {Math.max(0, Math.ceil(s.watch.next_check - Date.now() / 1000))}s
            </button>
          </div>
        )}
        <div className="coding-session-meta">
          <span className="coding-meta-chip">
            <FolderGit2 size={10} />
            {repoName(s.repo_dir || s.project_dir || s.id)}
          </span>
          {sw && (
            <span className="coding-meta-chip swarm" title={`Swarm: ${sw.mission.title}`}>
              <Layers size={9} />
              {sw.role}
            </span>
          )}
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
      </div>
    );
  };

  const parentSwarmForSession =
    returnToMission ?? (selectedSessionId ? swarmInfoBySession.get(selectedSessionId)?.mission ?? null : null);

  return (
    <div className={`coding-layout mobile-${mobilePane}`}>
      {/* Left: Unified Sessions | Swarms Sidebar */}
      <aside className="coding-list">
        <div className="coding-list-header">
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 7, minWidth: 0 }}>
              <span className={`hud-dot ${opencodeUp ? "emerald" : "off"}`} />
              <div style={{ minWidth: 0 }}>
                <div className="coding-list-brand">AGENTS</div>
                <div className="coding-list-sub">{watcherHealth}</div>
                <div className="coding-list-sub">
                  {opencodeUp
                    ? `${activeSessionCount} active · ${sessions.length} sessions`
                    : "OpenCode standby (:4096)"}
                </div>
              </div>
            </div>
            <div style={{ display: "flex", gap: 5, flexShrink: 0 }}>
              <button
                type="button"
                className="btn ghost sm"
                onClick={() => {
                  void refreshList();
                  void refreshMissions();
                }}
                title="Refresh agents and swarms"
              >
                <RefreshCw size={12} />
              </button>
              <button
                type="button"
                className="btn sm primary"
                onClick={() => setLaunchModalOpen(true)}
              >
                <Plus size={12} /> New
              </button>
            </div>
          </div>

          <div className="agents-seg-tabs">
            <button
              type="button"
              className={`agents-seg-btn ${sidebarTab === "sessions" ? "active" : ""}`}
              onClick={() => setSidebarTab("sessions")}
            >
              <Terminal size={12} />
              <span>Sessions</span>
              <span className={`agents-seg-count ${activeSessionCount > 0 ? "amber" : ""}`}>
                {sessions.length}
              </span>
            </button>
            <button
              type="button"
              className={`agents-seg-btn ${sidebarTab === "swarms" ? "active" : ""}`}
              onClick={() => {
                setSidebarTab("swarms");
                if (selectedMissionId) {
                  setViewKind("swarm");
                }
              }}
            >
              <Layers size={12} />
              <span>Swarms</span>
              <span className={`agents-seg-count ${activeSwarmCount > 0 ? "amber" : ""}`}>
                {missions.length}
              </span>
            </button>
          </div>

          <div className="coding-search-wrap">
            <Search size={12} className="coding-search-icon" />
            <input
              className="input coding-search-input"
              value={searchFilter}
              onChange={(e) => setSearchFilter(e.target.value)}
              placeholder={sidebarTab === "sessions" ? "Filter sessions, repos, roles..." : "Filter swarms..."}
            />
          </div>
        </div>

        <div className="coding-list-scroll">
          {!opencodeUp && (
            <div className="hud-card" style={{ fontSize: 12, color: "var(--text-muted)" }}>
              OpenCode (:4096) is in standby. Starting a session wakes it automatically.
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

          {permissions.length > 0 && (
            <button
              type="button"
              className="agents-approval-banner"
              onClick={() => {
                const targetSid = permissions[0]?.sessionID || selectedSessionId;
                if (targetSid) openSession(targetSid, null);
              }}
            >
              <ShieldAlert size={13} />
              <span>
                {permissions.length} Approval{permissions.length > 1 ? "s" : ""} Waiting — Click to Review
              </span>
            </button>
          )}

          {error && (
            <div style={{ fontSize: 11, color: "var(--crimson)", fontFamily: "var(--font-mono)" }}>{error}</div>
          )}

          <div className="agents-hide-bar">
            <button
              type="button"
              className="btn ghost sm"
              onClick={() => void handleHideFinished()}
              title="Hide every finished swarm and idle session from the chat. Nothing is stopped, merged or deleted."
            >
              <EyeOff size={11} /> Hide all finished
            </button>
            {(sidebarTab === "sessions" ? hiddenSessionCount : hiddenMissionCount) > 0 && (
              <label className="agents-show-hidden">
                <input type="checkbox" checked={showHidden} onChange={(e) => setShowHidden(e.target.checked)} />
                Show hidden ({sidebarTab === "sessions" ? hiddenSessionCount : hiddenMissionCount})
              </label>
            )}
          </div>

          {sidebarTab === "sessions" ? (
            <div className="coding-session-list">
              {activeSessions.length > 0 && (
                <>
                  <div className="agents-group-label amber">ACTIVE ({activeSessions.length})</div>
                  {activeSessions.map(renderSessionCard)}
                </>
              )}
              {recentSessions.length > 0 && (
                <>
                  {activeSessions.length > 0 && (
                    <div className="agents-group-label">RECENT ({recentSessions.length})</div>
                  )}
                  {recentSessions.map(renderSessionCard)}
                </>
              )}
              {filteredSessions.length === 0 && (
                <div style={{ fontSize: 12, color: "var(--text-dim)", textAlign: "center", padding: 18 }}>
                  {sessions.length === 0
                    ? "No coding sessions yet. Ask J.A.R.V.I.S. or click + New."
                    : "No sessions match that filter."}
                </div>
              )}
            </div>
          ) : (
            <div className="coding-session-list">
              {filteredMissions.map((m) => {
                const done = m.tasks.filter((t) => t.status === "done").length;
                const isSelected = viewKind === "swarm" && selectedMissionId === m.id;
                const isRunning = ["running", "reviewing", "awaiting_user"].includes(m.status);
                return (
                  <div
                    role="button"
                    tabIndex={0}
                    key={m.id}
                    className={`coding-session-card ${isSelected ? "selected" : ""} ${isRunning ? "busy" : "idle"} ${
                      m.hidden_at ? "hidden-from-chat" : ""
                    }`}
                    onClick={() => openSwarm(m.id)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        openSwarm(m.id);
                      }
                    }}
                  >
                    <div className="coding-session-top">
                      <span className="coding-session-title">{m.title}</span>
                      <div className="coding-card-top-right">
                        <span
                          className={`pill ${missionStatusTone(m.status)}`}
                          style={{ fontSize: 9, padding: "1px 6px", flexShrink: 0 }}
                        >
                          {m.status === "awaiting_user" ? "READY" : m.status.toUpperCase()}
                        </span>
                        {m.hidden_at && (
                          <span className="pill muted" style={{ fontSize: 9, padding: "1px 6px" }} title="Hidden from the chat">
                            HIDDEN
                          </span>
                        )}
                        {hideToggle("mission", m.id, Boolean(m.hidden_at), m.title)}
                        <button
                          type="button"
                          className="btn ghost sm coding-card-del"
                          onClick={(e) => {
                            e.preventDefault();
                            e.stopPropagation();
                            void handleDeleteMission(m.id);
                          }}
                          title="Remove swarm"
                        >
                          <Trash2 size={12} />
                        </button>
                      </div>
                    </div>
                    <div className="coding-session-meta">
                      <span className="coding-meta-chip">
                        <FolderGit2 size={10} /> {m.project}
                      </span>
                      <span className="coding-meta-chip muted">
                        <Layers size={9} /> {done}/{m.tasks.length} done
                      </span>
                      <span className="coding-meta-chip muted">{m.mode}</span>
                    </div>
                  </div>
                );
              })}
              {filteredMissions.length === 0 && (
                <div style={{ fontSize: 12, color: "var(--text-dim)", textAlign: "center", padding: 18 }}>
                  {missions.length === 0
                    ? "No swarms yet. Ask J.A.R.V.I.S. to coordinate a swarm or click + New."
                    : "No swarms match that filter."}
                </div>
              )}
            </div>
          )}
        </div>
      </aside>

      {/* Right: Full-Height Focused Session OR Swarm Workspace */}
      <div className="coding-detail">
        {viewKind === "swarm" && selectedMission ? (
          <MissionBoard
            mission={selectedMission}
            syncVersion={missionSyncVersion}
            selectedSessionId={selectedSessionId}
            onSelectSession={(sid, fromMission) => {
              openSession(sid, fromMission);
              void refreshList();
            }}
            onBackMobile={() => setMobilePane("list")}
            onRefreshMissions={refreshMissions}
            onDeleteMission={(mid) => void handleDeleteMission(mid)}
            onNotify={onNotify}
          />
        ) : viewKind === "session" && selectedSessionId && detail ? (
          <>
            {/* Compact Unified Session Header */}
            <div className="coding-detail-top">
              <div className="hud-card session-unified-header">
                <div className="session-header-row">
                  <div style={{ display: "flex", alignItems: "center", gap: 7, minWidth: 0, flexWrap: "wrap" }}>
                    <button
                      type="button"
                      className="btn ghost sm mobile-only-inline"
                      onClick={() => setMobilePane("list")}
                    >
                      <ArrowLeft size={13} /> List
                    </button>
                    {parentSwarmForSession && (
                      <button
                        type="button"
                        className="btn ghost sm"
                        style={{ padding: "2px 7px", fontSize: 10.5, color: "var(--cyan)" }}
                        onClick={() => {
                          setSidebarTab("swarms");
                          openSwarm(parentSwarmForSession.id);
                        }}
                        title={`Return to Swarm: ${parentSwarmForSession.title}`}
                      >
                        <ArrowLeft size={11} /> Swarm: {parentSwarmForSession.title.slice(0, 24)}
                      </button>
                    )}
                    <div className="session-header-title">
                      {String(detail.session?.title || selectedSummary?.title || selectedSessionId)}
                    </div>
                  </div>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center", flexShrink: 0 }}>
                    <span className={`pill ${detail.status?.type !== "idle" ? "amber" : "emerald"}`}>
                      {detail.status?.type || "idle"}
                    </span>
                    <button
                      type="button"
                      className="btn ghost sm"
                      onClick={() => scrollTranscriptToBottom("smooth")}
                      title="Jump to latest output"
                    >
                      <ArrowDown size={12} /> <span className="desktop-only">Latest</span>
                    </button>
                    <button
                      type="button"
                      className="btn danger sm"
                      onClick={() => void handleAbort(selectedSessionId)}
                    >
                      <Square size={11} /> Abort
                    </button>
                    {selectedSummary && (
                      <button
                        type="button"
                        className="btn ghost sm coding-header-del"
                        onClick={() => void handleDeleteSession(selectedSummary)}
                        title="Remove session"
                      >
                        <Trash2 size={12} />
                      </button>
                    )}
                  </div>
                </div>

                <div className="session-header-subrow">
                  <span className="session-meta-text">
                    {repoName(selectedSummary?.repo_dir || selectedSummary?.project_dir || String(detail.session?.directory || ""))} ·{" "}
                    {selectedSummary?.model_id || settings.default_coding_model}
                  </span>

                  <div style={{ display: "flex", gap: 5, flexWrap: "wrap", alignItems: "center" }}>
                    {selectedSummary?.branch_name && (
                      <>
                        <span
                          className={`pill ${worktreeInfo?.merge_check?.clean === false ? "crimson" : "emerald"}`}
                          style={{ fontSize: 10 }}
                          title={selectedSummary.branch_name}
                        >
                          <GitBranch size={10} /> {selectedSummary.branch_name.replace(/^jarvis\//, "")}
                          {worktreeInfo
                            ? worktreeInfo.merge_check.clean
                              ? ` · ${worktreeInfo.commits.length}c clean`
                              : ` · ${worktreeInfo.merge_check.conflicts.length} conflict(s)`
                            : ""}
                        </span>
                        <button
                          type="button"
                          className="btn ghost sm"
                          style={{ padding: "2px 6px", fontSize: 10 }}
                          onClick={() => void refreshWorktree(selectedSessionId)}
                          disabled={wtBusy}
                          title="Re-check git worktree status"
                        >
                          <RefreshCw size={10} />
                        </button>
                        {worktreeInfo?.branch_exists && worktreeInfo.has_changes && (
                          <button
                            type="button"
                            className="btn primary sm"
                            style={{ padding: "2px 8px", fontSize: 10.5 }}
                            onClick={() => void handleMergeWorktree(worktreeInfo.uncommitted_files.length > 0)}
                            disabled={wtBusy || !worktreeInfo.main_repo_clean || !worktreeInfo.merge_check.clean}
                          >
                            <GitMerge size={11} /> {wtBusy ? "Merging..." : "Merge"}
                          </button>
                        )}
                        {worktreeInfo?.exists && (
                          <button
                            type="button"
                            className="btn danger sm"
                            style={{ padding: "2px 7px", fontSize: 10.5 }}
                            onClick={() => void handleCleanupWorktree()}
                            disabled={wtBusy}
                            title="Discard worktree directory and branch"
                          >
                            <Trash2 size={10} />
                          </button>
                        )}
                      </>
                    )}

                    {detail.diffs.length > 0 && (
                      <button
                        type="button"
                        className={`btn ghost sm ${filesOpen ? "primary" : ""}`}
                        style={{ padding: "2px 8px", fontSize: 10.5 }}
                        onClick={() => setFilesOpen((v) => !v)}
                      >
                        <FileCode2 size={11} /> Files ({detail.diffs.length}){" "}
                        {filesOpen ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
                      </button>
                    )}
                  </div>
                </div>

                {filesOpen && detail.diffs.length > 0 && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 5, paddingTop: 7, borderTop: "1px solid var(--border-subtle)" }}>
                    {detail.diffs.map((d, idx) => (
                      <span key={idx} className="pill muted" style={{ fontSize: 10 }}>
                        {d.file || d.path || "file"}
                        {d.additions !== undefined ? ` +${d.additions}/-${d.deletions ?? 0}` : ""}
                      </span>
                    ))}
                  </div>
                )}
              </div>

              {/* Session-level pending permissions (only shown here, never duplicated) */}
              {detail.permissions.length > 0 && (
                <div className="hud-card" style={{ borderColor: "var(--crimson)", padding: "9px 12px" }}>
                  <div className="hud-label" style={{ color: "var(--crimson)", marginBottom: 6 }}>
                    <span>APPROVAL REQUIRED</span>
                  </div>
                  {detail.permissions.map((perm) => (
                    <div
                      key={perm.id}
                      style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}
                    >
                      <span style={{ fontFamily: "var(--font-mono)", fontSize: 12 }}>
                        {perm.title || perm.permission || perm.id}
                      </span>
                      <div style={{ display: "flex", gap: 6 }}>
                        <button
                          type="button"
                          className="btn sm primary"
                          onClick={() => void handlePermission(selectedSessionId, perm.id, "once")}
                        >
                          Approve Once
                        </button>
                        <button
                          type="button"
                          className="btn sm amber"
                          onClick={() => void handlePermission(selectedSessionId, perm.id, "always")}
                        >
                          Always
                        </button>
                        <button
                          type="button"
                          className="btn sm danger"
                          onClick={() => void handlePermission(selectedSessionId, perm.id, "reject")}
                        >
                          Deny
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* Full-Height Scrollable Transcript */}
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

            {/* Pinned Direct Steer Prompt */}
            <div className="coding-composer">
              <input
                className="input"
                value={followUp}
                onChange={(e) => setFollowUp(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && void handleFollowUp()}
                placeholder="Steer this coding session directly..."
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
          <div style={{ margin: "auto", textAlign: "center", color: "var(--text-muted)", maxWidth: 420, padding: 20 }}>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--cyan)", marginBottom: 8 }}>
              AGENTS &amp; SWARM COMMAND CENTER
            </div>
            <p style={{ fontSize: 13, lineHeight: 1.5, margin: "0 0 14px" }}>
              Select a session or swarm on the left, click <strong>+ New</strong> to dispatch work, or ask
              J.A.R.V.I.S. verbally.
            </p>
            <button type="button" className="btn primary" onClick={() => setLaunchModalOpen(true)}>
              <Plus size={14} /> Launch Agent or Swarm
            </button>
          </div>
        )}
      </div>

      {launchModalOpen && (
        <LaunchAgentModal
          initialKind={sidebarTab === "swarms" ? "swarm" : "session"}
          settings={settings}
          models={models}
          projects={projects}
          onClose={() => setLaunchModalOpen(false)}
          onSessionLaunched={(sid) => {
            setSidebarTab("sessions");
            openSession(sid, null);
            void refreshList();
          }}
          onSwarmLaunched={(mid) => {
            setSidebarTab("swarms");
            openSwarm(mid);
            void refreshMissions();
            void refreshList();
          }}
          onNotify={onNotify}
        />
      )}
    </div>
  );
}
