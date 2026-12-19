import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Bot,
  Calendar,
  CheckSquare,
  Code2,
  Command,
  Cpu,
  Menu,
  MessageSquare,
  Minus,
  PanelRight,
  Settings,
  Sparkles,
  Square,
  X,
} from "lucide-react";
import { api, openEventStream, setAuthToken, streamChat, type StreamState } from "./api";
import { CalendarView } from "./components/CalendarView";
import { ChatView } from "./components/ChatView";
import { CodingSessionPanel } from "./components/CodingSessionPanel";
import { CommandPalette, type PaletteAction } from "./components/CommandPalette";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { SettingsModal } from "./components/SettingsModal";
import { addToHistory, type TurnPhase } from "./components/TurnActivity";
import { OPEN_SETTINGS_EVENT, openSettings } from "./utils/openSettings";
import { SETTINGS, SETTINGS_TABS } from "./utils/settingsRegistry";
import type { CoordinatorTurn, LiveTurnSnapshot } from "./types";
import { StudioView } from "./components/StudioView";
import { SwapSystemsView } from "./components/SwapSystemsView";
import { TelemetryRail } from "./components/TelemetryRail";
import { TodoView } from "./components/TodoView";
import { useToast } from "./hooks/useToast";
import type {
  ChatMessage,
  ChatMetrics,
  ChatMode,
  CodingPermission,
  CodingSessionSummary,
  CoreState,
  JarvisSettings,
  Mission,
  PendingAction,
  ReasoningEffort,
  RegistryModel,
  TelemetrySnapshot,
  Thread,
  ToolCallRecord,
  VoiceMode,
  WorkspaceTab,
} from "./types";
import { VoiceEngine } from "./voice/voiceEngine";

const DEFAULT_SETTINGS: JarvisSettings = {
  default_model: "qwen38-flash-next",
  default_coding_model: "qwen4-35b-c1",
  reasoning_effort: "auto",
  agent_models_by_target: {},
  default_image_model: "z-image-turbo",
  default_video_model: "wan22-t2v",
  projects_root: "~/projects",
  default_location: "",
  tts_enabled: true,
  tts_engine: "jarvis",
  tts_voice: "jarvis",
  stt_model: "Systran/faster-distil-whisper-medium.en",
  voice_dsp: true,
  voice_mode: "ptt",
  sfx_enabled: true,
  auto_open_coding_tab: true,
  agent_notify_mode: "vocal",
  default_chat_mode: "act",
  confirm_before_action: true,
  system_prompt: "",
};

export function App() {
  const isDesktop = Boolean(window.jarvisDesktop?.isDesktop);

  // Auth
  const [authReady, setAuthReady] = useState(false);
  const [authenticated, setAuthenticated] = useState(false);
  const [tokenInput, setTokenInput] = useState("");
  const [authError, setAuthError] = useState("");

  // Navigation & chrome
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("jarvis");
  const [threadsOpen, setThreadsOpen] = useState(true);
  const [rightRailOpen, setRightRailOpen] = useState(true);
  const [mobileRailOpen, setMobileRailOpen] = useState(false);
  const [mobileThreadsOpen, setMobileThreadsOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  // Which setting to open at (from a gear link or the palette); "" = the first tab.
  const [settingsFocus, setSettingsFocus] = useState("");
  useEffect(() => {
    const onOpen = (e: Event) => {
      setSettingsFocus(String((e as CustomEvent<string>).detail || ""));
      setSettingsOpen(true);
    };
    window.addEventListener(OPEN_SETTINGS_EVENT, onOpen);
    return () => window.removeEventListener(OPEN_SETTINGS_EVENT, onOpen);
  }, []);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [voiceFocus, setVoiceFocus] = useState(false);
  const [focusedCodingSessionId, setFocusedCodingSessionId] = useState<string | null>(null);
  const [plannerSyncVersion, setPlannerSyncVersion] = useState(0);
  const [mediaSyncVersion, setMediaSyncVersion] = useState(0);
  const [missionSyncVersion, setMissionSyncVersion] = useState(0);
  const [sseState, setSseState] = useState<StreamState>("connecting");

  // Data
  const [settings, setSettings] = useState<JarvisSettings>(DEFAULT_SETTINGS);
  const [models, setModels] = useState<RegistryModel[]>([]);
  const [telemetry, setTelemetry] = useState<TelemetrySnapshot | null>(null);
  const [liveMissions, setLiveMissions] = useState<Mission[]>([]);
  const [coordinatorTurns, setCoordinatorTurns] = useState<CoordinatorTurn[]>([]);
  const [liveCodingSessions, setLiveCodingSessions] = useState<CodingSessionSummary[]>([]);
  const [liveCodingPerms, setLiveCodingPerms] = useState<CodingPermission[]>([]);
  const [threads, setThreads] = useState<Thread[]>([]);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [pendingActions, setPendingActions] = useState<PendingAction[]>([]);
  const [activeModelId, setActiveModelId] = useState<string>("qwen38-flash-next");
  const [chatMode, setChatMode] = useState<ChatMode>("act");
  const [lastMetrics, setLastMetrics] = useState<Partial<ChatMetrics> | null>(null);

  // Streaming & Voice State
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingReasoning, setStreamingReasoning] = useState("");
  const [streamingContent, setStreamingContent] = useState("");
  const [streamingTools, setStreamingTools] = useState<ToolCallRecord[]>([]);
  const [loadingModel, setLoadingModel] = useState(false);
  const [listening, setListening] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const [statusLine, setStatusLine] = useState("");
  const [turnPhase, setTurnPhase] = useState<TurnPhase | null>(null);
  const [draftVoiceTranscript, setDraftVoiceTranscript] = useState<string | null>(null);
  const { toast, notify } = useToast();

  const abortRef = useRef<AbortController | null>(null);
  // Set when this device drops its stream on purpose because the server turn already ended.
  const detachedRef = useRef(false);
  // Threads with a turn running on the server (it keeps going if this device disconnects).
  const [runningThreads, setRunningThreads] = useState<string[]>([]);
  // Live progress of turns this device isn't streaming (asked from another device, or lost).
  const [liveTurns, setLiveTurns] = useState<Record<string, LiveTurnSnapshot>>({});
  const voiceRef = useRef<VoiceEngine | null>(null);
  const activeThreadIdRef = useRef<string | null>(null);
  const rightRailOpenRef = useRef<boolean>(true);
  const settingsRef = useRef<JarvisSettings>(DEFAULT_SETTINGS);
  const isStreamingRef = useRef<boolean>(false);
  // A voice transcript that arrived while a reply was still streaming; sent when it ends.
  const queuedVoiceRef = useRef<string | null>(null);
  const creatingThreadRef = useRef<boolean>(false);
  const sendRef = useRef<(text: string, images?: string[], spoken?: boolean) => Promise<void>>(
    async () => {},
  );

  activeThreadIdRef.current = activeThreadId;
  const threadsRef = useRef<Thread[]>([]);
  threadsRef.current = threads;
  rightRailOpenRef.current = rightRailOpen;
  settingsRef.current = settings;
  isStreamingRef.current = isStreaming;

  // Bootstrap auth (auto-inject token inside Electron; cookie check on web/phone)
  useEffect(() => {
    void (async () => {
      try {
        if (window.jarvisDesktop) {
          const tok = await window.jarvisDesktop.getToken();
          if (tok) {
            setAuthToken(tok);
            // Also set the session cookie: event streams can't carry the bearer header.
            await api.login(tok).catch(() => undefined);
          }
        }
        const status = await api.authStatus();
        setAuthenticated(status.authenticated);
      } catch {
        setAuthenticated(false);
      } finally {
        setAuthReady(true);
      }
    })();
  }, []);

  // Initialize voice engine once
  useEffect(() => {
    const engine = new VoiceEngine({
      onListeningChange: (v) => setListening(v),
      onSpeakingChange: (v) => setSpeaking(v),
      onTranscript: (text, suspicious) => {
        if (suspicious) {
          setVoiceFocus(false);
          setActiveTab("jarvis");
          setDraftVoiceTranscript(text);
          notify("Voice transcript looked noisy — review in composer before sending", "error");
          return;
        }
        void sendRef.current(text, [], true);
      },
      onStatus: (msg) => setStatusLine(msg),
    });
    voiceRef.current = engine;
    return () => engine.dispose();
  }, []);

  useEffect(() => {
    voiceRef.current?.configure({
      mode: settings.voice_mode,
      ttsEnabled: settings.tts_enabled,
      ttsEngine: settings.tts_engine,
      ttsVoice: settings.tts_voice,
      voiceDsp: settings.voice_dsp ?? true,
      sfxEnabled: settings.sfx_enabled,
    });
  }, [settings]);

  // Sync threads + active thread messages (used on initial load, window focus, and mobile wake)
  const syncFromServer = useCallback(async () => {
    try {
      void api
        .activeChats()
        .then((r) => {
          setRunningThreads(r.thread_ids);
          const cur = activeThreadIdRef.current;
          if (cur && r.thread_ids.includes(cur)) {
            void api
              .liveChat(cur)
              .then((l) => {
                const snap = l.live;
                if (snap) setLiveTurns((prev) => ({ ...prev, [cur]: snap }));
              })
              .catch(() => undefined);
          }
        })
        .catch(() => undefined);
      const t = await api.listThreads();
      setThreads(t);
      const currentId = activeThreadIdRef.current;
      if (currentId && t.some((x) => x.id === currentId)) {
        const msgs = await api.listMessages(currentId);
        setMessages(msgs);
      } else if (t.length > 0 && !currentId) {
        setActiveThreadId(t[0].id);
      }
    } catch {
      /* transient network blip */
    }
  }, []);

  // While a turn runs that this device isn't streaming, also fetch its progress directly:
  // on a phone just back from the background, events may take a while to flow again.
  const backgroundTurnThread =
    activeThreadId && runningThreads.includes(activeThreadId) && !isStreaming ? activeThreadId : null;
  useEffect(() => {
    if (!backgroundTurnThread) return;
    const tid = backgroundTurnThread;
    let stopped = false;
    const poll = async () => {
      try {
        const { live } = await api.liveChat(tid);
        if (stopped) return;
        if (live) {
          setLiveTurns((prev) => ({ ...prev, [tid]: live }));
        } else {
          // Finished: the reply is in the thread now.
          setRunningThreads((prev) => prev.filter((x) => x !== tid));
          void syncFromServer();
        }
      } catch {
        /* next tick */
      }
    };
    void poll();
    const timer = window.setInterval(() => void poll(), 1000);
    return () => {
      stopped = true;
      window.clearInterval(timer);
    };
  }, [backgroundTurnThread, syncFromServer]);

  const syncAgentActivity = useCallback(async () => {
    try {
      const [mList, sRes] = await Promise.all([
        api.listMissions(undefined, 12).catch(() => null),
        api.codingSessions().catch(() => null),
      ]);
      if (mList) setLiveMissions(mList);
      void api.coordinatorTurns().then((r) => setCoordinatorTurns(r.turns)).catch(() => {});
      if (sRes) {
        setLiveCodingSessions(sRes.sessions);
        setLiveCodingPerms(sRes.permissions);
      }
    } catch {
      /* transient error */
    }
  }, []);

  // Load initial state once authenticated + subscribe to live telemetry & cross-device sync
  useEffect(() => {
    if (!authenticated) return;
    void syncAgentActivity();
    void (async () => {
      // Never block initial chat/models/threads paint on remote peer telemetry probes.
      void api
        .getTelemetry()
        .then((snap) => setTelemetry(snap))
        .catch(() => null);
      // Replies still running (e.g. iOS reloaded the home-screen app mid-reply): without
      // this the HUD only learns of one from chat_turn_started, which it has missed.
      void api
        .activeChats()
        .then((r) => setRunningThreads(r.thread_ids))
        .catch(() => undefined);
      const [s, m, t] = await Promise.all([
        api.getSettings(),
        api.getModels(),
        api.listThreads(),
      ]);
      setSettings(s);
      setModels(m.models);
      setActiveModelId(s.default_model || m.models[0]?.id || "qwen38-flash-next");
      setChatMode(s.default_chat_mode ?? "act");
      if (t.length > 0) {
        setThreads(t);
        setActiveThreadId(t[0].id);
        setActiveModelId(t[0].model_id || s.default_model);
        setChatMode(t[0].mode ?? s.default_chat_mode ?? "act");
      } else {
        const created = await api.createThread("New Session", s.default_model, s.default_chat_mode ?? "act");
        setThreads([created]);
        setActiveThreadId(created.id);
        setChatMode(created.mode ?? s.default_chat_mode ?? "act");
      }
    })();

    // Single shared SSE connection for telemetry + settings + cross-device thread sync
    // (keeps Chromium's 6-connection HTTP/1.1 pool free for instant button actions).
    const closeEvents = openEventStream(
      "/api/events/stream",
      (ev, data) => {
      if (!data || typeof data !== "object") return;
      if (ev === "telemetry") {
        const incoming = data as TelemetrySnapshot;
        setTelemetry((prev) => ({
          ...incoming,
          services:
            incoming.services && incoming.services.length > 0
              ? incoming.services
              : (prev?.services ?? []),
          gpus: incoming.gpus && incoming.gpus.length > 0 ? incoming.gpus : (prev?.gpus ?? []),
          peers: incoming.peers !== undefined ? incoming.peers : (prev?.peers ?? []),
        }));
        return;
      }
      const payload = data as Record<string, unknown>;
      if (ev === "settings_updated" && payload.settings) {
        setSettings(payload.settings as JarvisSettings);
      } else if (ev === "calendar_updated" || ev === "todos_updated") {
        setPlannerSyncVersion((v) => v + 1);
      } else if (
        ev === "media_job_updated" ||
        ev === "media_job_completed" ||
        ev === "media_job_failed" ||
        ev === "media_job_deleted"
      ) {
        setMediaSyncVersion((v) => v + 1);
        if (ev === "media_job_completed" && payload.job && typeof payload.job === "object") {
          const j = payload.job as { kind?: string; model_id?: string };
          notify(`Studio: ${j.kind || "media"} ready (${j.model_id || "sd-server"})`, "ok");
        } else if (ev === "media_job_failed" && payload.job && typeof payload.job === "object") {
          const j = payload.job as { kind?: string; error?: string };
          notify(`Studio ${j.kind || "media"} failed: ${j.error || "error"}`, "error");
        }
      } else if (ev === "thread_created" && payload.thread) {
        const th = payload.thread as Thread;
        setThreads((prev) => (prev.some((x) => x.id === th.id) ? prev : [th, ...prev]));
      } else if (ev === "thread_updated" && payload.id) {
        const id = String(payload.id);
        setThreads((prev) =>
          prev.map((x) =>
            x.id === id
              ? {
                  ...x,
                  title: payload.title ? String(payload.title) : x.title,
                  model_id: payload.model_id ? String(payload.model_id) : x.model_id,
                  mode: payload.mode === "plan" || payload.mode === "act" ? payload.mode : x.mode,
                }
              : x,
          ),
        );
        if (activeThreadIdRef.current === id && (payload.mode === "plan" || payload.mode === "act")) {
          setChatMode(payload.mode);
        }
      } else if (ev === "action_proposed" && payload.action) {
        const act = payload.action as PendingAction;
        setPendingActions((prev) => (prev.some((a) => a.id === act.id) ? prev : [act, ...prev]));
        if (act.thread_id && act.thread_id !== activeThreadIdRef.current) {
          const title = threadsRef.current.find((t) => t.id === act.thread_id)?.title || "another session";
          voiceRef.current?.playSfx("tool");
          notify(`J.A.R.V.I.S. needs your approval in "${title}": ${act.summary}`, "info");
        }
      } else if (ev === "action_updated" && payload.action) {
        const act = payload.action as PendingAction;
        setPendingActions((prev) => {
          const exists = prev.some((a) => a.id === act.id);
          return exists ? prev.map((a) => (a.id === act.id ? act : a)) : [act, ...prev];
        });
      } else if (ev === "thread_deleted" && payload.id) {
        const id = String(payload.id);
        setThreads((prev) => {
          const next = prev.filter((x) => x.id !== id);
          if (activeThreadIdRef.current === id) {
            setActiveThreadId(next[0]?.id ?? null);
            if (!next[0]) setMessages([]);
          }
          return next;
        });
      } else if (ev === "message_added" && payload.message && payload.thread_id) {
        const tid = String(payload.thread_id);
        const msg = payload.message as ChatMessage;
        // Move active thread to top of list
        setThreads((prev) => {
          const found = prev.find((x) => x.id === tid);
          if (!found) {
            void api.listThreads().then(setThreads).catch(() => {});
            return prev;
          }
          return [{ ...found, updated_at: Date.now() / 1000 }, ...prev.filter((x) => x.id !== tid)];
        });
        if (activeThreadIdRef.current === tid) {
          setMessages((prev) => (prev.some((m) => m.id === msg.id) ? prev : [...prev, msg]));
          if (msg.role === "assistant" && msg.meta?.prompt_tokens) {
            setLastMetrics(msg.meta);
          }
        }
      } else if (ev === "chat_turn_started" && payload.thread_id) {
        const tid = String(payload.thread_id);
        setRunningThreads((prev) => (prev.includes(tid) ? prev : [...prev, tid]));
      } else if (ev === "chat_turn_live" && payload.thread_id) {
        const snap = payload as unknown as LiveTurnSnapshot;
        setLiveTurns((prev) => ({ ...prev, [snap.thread_id]: snap }));
        // A live update proves the turn is running, even if its start event was missed.
        setRunningThreads((prev) => (prev.includes(snap.thread_id) ? prev : [...prev, snap.thread_id]));
      } else if (ev === "chat_turn_finished" && payload.thread_id) {
        const tid = String(payload.thread_id);
        setRunningThreads((prev) => prev.filter((x) => x !== tid));
        setLiveTurns((prev) => {
          if (!(tid in prev)) return prev;
          const next = { ...prev };
          delete next[tid];
          return next;
        });
        // A reply finished while this device wasn't streaming it: fetch it.
        if (tid === activeThreadIdRef.current && !isStreamingRef.current) void syncFromServer();
      } else if (ev === "message_deleted" && payload.message_id) {
        const mid = String(payload.message_id);
        setMessages((prev) => prev.filter((m) => m.id !== mid));
      } else if (ev === "coordinator_turns") {
        setCoordinatorTurns(Array.isArray(payload.turns) ? (payload.turns as CoordinatorTurn[]) : []);
      } else if (ev === "mission_created" || ev === "mission_updated" || ev === "mission_deleted") {
        setMissionSyncVersion((v) => v + 1);
        void syncAgentActivity();
      } else if (ev === "mission_completed") {
        setMissionSyncVersion((v) => v + 1);
        void syncAgentActivity();
        const title = payload.title ? String(payload.title) : "Mission";
        const summary = payload.summary ? String(payload.summary) : "";
        const hasErrors = Boolean(payload.has_errors);
        const mode = settingsRef.current.agent_notify_mode ?? (payload.notify_mode === "quiet" ? "quiet" : "vocal");
        notify(
          hasErrors ? `Mission finished with issues: ${title}` : `Mission ready: ${title}`,
          hasErrors ? "error" : "ok",
        );
        if (mode === "vocal") {
          voiceRef.current?.playSfx(hasErrors ? "tool" : "ready");
          if (summary && !isStreamingRef.current) {
            voiceRef.current?.speakText(summary);
          }
        }
      } else if (ev === "agent_supervision") {
        notify(`${payload.title || "Agent"} · ${payload.state}`, payload.alert ? "error" : "ok");
        void syncFromServer();
        void syncAgentActivity();
      } else if (ev === "coding_session_updated") {
        // Hidden from or shown in the chat on some device.
        setMissionSyncVersion((v) => v + 1);
        void syncAgentActivity();
      } else if (ev === "coding_session_opened" || ev === "coding_session_deleted") {
        setMissionSyncVersion((v) => v + 1);
        if (ev === "coding_session_deleted" && payload.id) {
          const deletedId = String(payload.id);
          setFocusedCodingSessionId((prev) => (prev === deletedId ? null : prev));
        }
        void syncAgentActivity();
      } else if (
        ev === "coding_session_completed" ||
        ev === "coding_permission_needed" ||
        ev === "coding_question"
      ) {
        void syncAgentActivity();
        const sid = payload.session_id ? String(payload.session_id) : "";
        const project = payload.project ? String(payload.project) : "coding session";
        const summary = payload.summary ? String(payload.summary) : "";
        const isPerm = ev === "coding_permission_needed";
        const isQuestion = ev === "coding_question";
        const hasErrors = Boolean(payload.has_errors);
        if (sid) setFocusedCodingSessionId(sid);

        const mode = settingsRef.current.agent_notify_mode ?? (payload.notify_mode === "quiet" ? "quiet" : "vocal");
        notify(
          isPerm
            ? `Permission needed in ${project}: ${String(payload.title || "approval required")}`
            : isQuestion
              ? `Agent question in ${project}: ${String(payload.question || "needs an answer")}`
              : `Coding agent finished in ${project}`,
          isPerm || isQuestion || hasErrors ? "error" : "ok",
        );

        if (mode === "vocal") {
          voiceRef.current?.playSfx(isPerm || isQuestion ? "tool" : "ready");
          if (summary && !isStreamingRef.current) {
            voiceRef.current?.speakText(summary);
          }
          if (document.hidden && "Notification" in window && Notification.permission === "granted") {
            try {
              const n = new Notification(
                isPerm
                  ? `J.A.R.V.I.S. — Approval needed (${project})`
                  : isQuestion
                    ? `J.A.R.V.I.S. — Agent question (${project})`
                    : `J.A.R.V.I.S. — ${project} complete`,
                { body: summary || "Coding agent updated." },
              );
              n.onclick = () => {
                window.focus();
                if (sid) setFocusedCodingSessionId(sid);
                setActiveTab("coding");
              };
            } catch {
              /* ignore notification restrictions */
            }
          }
        }
      }
      },
      (state, reconnected) => {
        setSseState(state);
        if (reconnected) {
          void syncFromServer();
          void syncAgentActivity();
          const tid = activeThreadIdRef.current;
          if (tid) {
            void api
              .listPendingActions(undefined, "pending")
              .then((acts) => setPendingActions(acts))
              .catch(() => undefined);
          }
          notify("Reconnected to J.A.R.V.I.S. server", "ok");
        }
      },
    );

    let hiddenAt = 0;
    const onWake = () => {
      if (document.visibilityState !== "visible") {
        hiddenAt = Date.now();
        return;
      }
      const wasAwayMs = hiddenAt ? Date.now() - hiddenAt : 0;
      hiddenAt = 0;
      // After time in the background a phone's stream is often dead but still "open".
      // Let go of it: the turn keeps running on the server and shows through the live
      // view (chat_turn_live), which picks up from wherever it got to.
      if (isStreamingRef.current && wasAwayMs > 3000) {
        detachedRef.current = true;
        abortRef.current?.abort();
      }
      void syncFromServer();
    };
    const onFocus = () => void syncFromServer();
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onWake);

    return () => {
      closeEvents();
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onWake);
    };
  }, [authenticated, syncFromServer, syncAgentActivity, notify]);

  // Keep live agent state fresh where it's shown: the Comms strip and the Systems map
  useEffect(() => {
    if (!authenticated || (activeTab !== "jarvis" && activeTab !== "systems")) return;
    const hasActive =
      liveMissions.some((m) => ["running", "reviewing", "awaiting_user"].includes(m.status)) ||
      liveCodingSessions.some((s) => s.status?.type && s.status.type !== "idle") ||
      liveCodingPerms.length > 0;
    const timer = window.setInterval(() => void syncAgentActivity(), hasActive ? 5000 : 15000);
    return () => clearInterval(timer);
  }, [authenticated, activeTab, liveMissions, liveCodingSessions, liveCodingPerms.length, syncAgentActivity]);

  // Load thread messages & pending actions whenever thread changes
  useEffect(() => {
    if (!authenticated || !activeThreadId) return;
    void api.listMessages(activeThreadId).then((msgs) => {
      setMessages(msgs);
      const lastAssist = [...msgs].reverse().find((m) => m.role === "assistant" && m.meta?.prompt_tokens);
      setLastMetrics(lastAssist?.meta ?? null);
    });
    // Every thread's approvals, so one waiting elsewhere is never missed.
    void api
      .listPendingActions(undefined, "pending")
      .then((acts) => setPendingActions(acts))
      .catch(() => setPendingActions([]));
  }, [authenticated, activeThreadId]);

  // Desktop Electron IPC sync (global PTT hotkey)
  const switchTab = useCallback((tab: WorkspaceTab) => {
    setVoiceFocus(false);
    setActiveTab(tab);
  }, []);

  useEffect(() => {
    if (!window.jarvisDesktop) return;
    return window.jarvisDesktop.onGlobalPtt(() => {
      setActiveTab("jarvis");
      void voiceRef.current?.toggleListening();
    });
  }, []);

  const toggleVoiceHud = useCallback(() => {
    setMobileRailOpen(false);
    setMobileThreadsOpen(false);
    setActiveTab((tab) => {
      if (tab !== "jarvis") {
        setVoiceFocus(true);
        return "jarvis";
      }
      setVoiceFocus((v) => !v);
      return tab;
    });
  }, []);

  // Global keyboard shortcuts (Ctrl+K, Ctrl+B, Alt+V, Esc, Ctrl+1..3)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "b") {
        e.preventDefault();
        setRightRailOpen((prev) => !prev);
      } else if (e.altKey && !e.ctrlKey && !e.metaKey && e.key.toLowerCase() === "v") {
        e.preventDefault();
        toggleVoiceHud();
      } else if (e.altKey && !e.ctrlKey && !e.metaKey && e.key.toLowerCase() === "p") {
        e.preventDefault();
        setChatMode((prev) => {
          const next: ChatMode = prev === "plan" ? "act" : "plan";
          if (activeThreadIdRef.current) {
            void api.updateThread(activeThreadIdRef.current, { mode: next }).catch(() => {});
          }
          notify(
            next === "plan"
              ? "Mode: PLAN (read-only discussion & planning)"
              : "Mode: ACT (execution enabled)",
            "info",
          );
          return next;
        });
      } else if (e.key === "Escape" && voiceFocus && !paletteOpen && !settingsOpen) {
        e.preventDefault();
        setVoiceFocus(false);
      } else if (e.ctrlKey && ["1", "2", "3", "4", "5", "6"].includes(e.key)) {
        e.preventDefault();
        const order: WorkspaceTab[] = ["jarvis", "coding", "studio", "calendar", "todos", "systems"];
        const target = order[Number(e.key) - 1];
        if (target) switchTab(target);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [switchTab, toggleVoiceHud, voiceFocus, paletteOpen, settingsOpen]);

  // Core send handler
  const handleSend = useCallback(
    async (text: string, imgs: string[] = [], spoken = false, retry = false, followUpActionId?: string) => {
      if (!authenticated) {
        if (spoken) setStatusLine("Not signed in — voice message not sent");
        return;
      }
      if (isStreamingRef.current) {
        if (spoken) {
          // Never drop speech: hold it until the current reply finishes (or is stopped).
          queuedVoiceRef.current = queuedVoiceRef.current ? `${queuedVoiceRef.current} ${text}` : text;
          setStatusLine("Queued — sends when the current reply finishes (Stop to send now)");
        }
        return;
      }
      let tid = activeThreadId;
      if (!tid) {
        try {
          const created = await api.createThread("New Session", activeModelId, chatMode);
          setThreads((prev) => [created, ...prev]);
          setActiveThreadId(created.id);
          tid = created.id;
        } catch (err) {
          setStatusLine(`Couldn't start a new session: ${err instanceof Error ? err.message : String(err)}`);
          if (spoken) setDraftVoiceTranscript(text);
          return;
        }
      }

      voiceRef.current?.interruptSpeech();
      setIsStreaming(true);
      setStreamingReasoning("");
      setStreamingContent("");
      setStreamingTools([]);
      setLoadingModel(false);
      setStatusLine("Dispatching to llama-swap...");
      const turnStarted = Date.now();
      setTurnPhase({
        phase: "sending",
        message: "Sending to J.A.R.V.I.S....",
        turnStarted,
        history: addToHistory([], { phase: "sending", message: "Sending to J.A.R.V.I.S...." }, 0),
      });

      const ctrl = new AbortController();
      abortRef.current = ctrl;
      // Dead-stream watchdog: a phone back from the background can hold a connection that
      // never delivers again, without any error or visibility event. If nothing arrives for
      // a while but the turn is still running on the server, switch to its live view.
      let lastChunkAt = Date.now();
      const watchdog = window.setInterval(() => {
        if (Date.now() - lastChunkAt < 6000 || abortRef.current !== ctrl) return;
        void api
          .liveChat(tid)
          .then(({ live }) => {
            if (live && abortRef.current === ctrl && Date.now() - lastChunkAt >= 6000) {
              detachedRef.current = true;
              ctrl.abort();
            }
          })
          .catch(() => undefined);
      }, 1000);

      try {
        await streamChat(
          {
            thread_id: tid,
            message: text,
            model_id: activeModelId,
            mode: chatMode,
            reasoning_effort: settingsRef.current.reasoning_effort ?? "auto",
            confirm_before_action: settingsRef.current.confirm_before_action ?? true,
            images: imgs,
            enable_tools: true,
            spoken,
            retry,
            ...(followUpActionId ? { follow_up_action_id: followUpActionId } : {}),
          },
          (event, data) => {
            lastChunkAt = Date.now();
            if (event === "user_message") {
              const um = data as unknown as ChatMessage;
              setMessages((prev) => (prev.some((m) => m.id === um.id) ? prev : [...prev, um]));
            } else if (event === "thread_updated") {
              setThreads((prev) =>
                prev.map((t) =>
                  t.id === String(data.id) ? { ...t, title: String(data.title || t.title) } : t,
                ),
              );
            } else if (event === "status") {
              setLoadingModel(data.phase === "loading_model");
              setStatusLine(String(data.message || ""));
              const prog = data.progress as { done?: number; total?: number } | undefined;
              const phase = String(data.phase || "");
              const message = String(data.message || "");
              setTurnPhase((prev) => ({
                phase,
                message,
                progress:
                  prog && typeof prog.done === "number" && typeof prog.total === "number"
                    ? { done: prog.done, total: prog.total }
                    : null,
                turnStarted,
                history: addToHistory(
                  prev?.history,
                  { phase, message, tool: data.tool ? String(data.tool) : undefined },
                  (Date.now() - turnStarted) / 1000,
                ),
              }));
            } else if (event === "reasoning_delta") {
              setLoadingModel(false);
              setStreamingReasoning((prev) => prev + String(data.delta || ""));
            } else if (event === "content_delta") {
              setLoadingModel(false);
              const d = String(data.delta || "");
              setStreamingContent((prev) => prev + d);
              voiceRef.current?.feedStreamDelta(d);
            } else if (event === "tool_call") {
              voiceRef.current?.playSfx("tool");
              setStreamingTools((prev) => [
                ...prev,
                {
                  id: String(data.id),
                  name: String(data.name),
                  arguments: (data.arguments as Record<string, unknown>) || {},
                  pending: true,
                },
              ]);
            } else if (event === "tool_result") {
              setStreamingTools((prev) =>
                prev.map((tc) =>
                  tc.id === String(data.id)
                    ? { ...tc, result: (data.result as Record<string, unknown>) || {}, pending: false }
                    : tc,
                ),
              );
            } else if (event === "ui_event") {
              if (data.type === "coding_session_opened") {
                voiceRef.current?.playSfx("ready");
                const sess = data.session as { opencode_session_id?: string } | undefined;
                if (sess?.opencode_session_id) {
                  setFocusedCodingSessionId(sess.opencode_session_id);
                }
              } else if (data.type === "action_proposed" && data.action) {
                voiceRef.current?.playSfx("tool");
                const act = data.action as PendingAction;
                setPendingActions((prev) => (prev.some((a) => a.id === act.id) ? prev : [act, ...prev]));
              }
            } else if (event === "metrics") {
              setLastMetrics(data as Partial<ChatMetrics>);
            } else if (event === "done") {
              voiceRef.current?.flushStream();
              const msg = data.message as unknown as ChatMessage;
              if (msg) {
                setMessages((prev) => (prev.some((m) => m.id === msg.id) ? prev : [...prev, msg]));
              }
              setStreamingContent("");
              setStreamingReasoning("");
              setStreamingTools([]);
              setLoadingModel(false);
              setStatusLine("");
            } else if (event === "stopped") {
              // The server ended the turn itself (waited or stalled too long): show why.
              const msg = data.message as ChatMessage | undefined;
              if (msg?.id) setMessages((prev) => (prev.some((m) => m.id === msg.id) ? prev : [...prev, msg]));
              setStatusLine(String(data.reason || "Stopped."));
              setLoadingModel(false);
            } else if (event === "error") {
              setStatusLine(`Error: ${String(data.message || "unknown")}`);
              setLoadingModel(false);
            }
          },
          ctrl.signal,
        );
      } catch (err) {
        if ((err as Error).name === "AbortError" && detachedRef.current) {
          // Not a Stop: this device let go of a stream whose turn already ended.
          setStatusLine("");
          void syncFromServer();
        } else if ((err as Error).name === "AbortError") {
          setStatusLine("Stopped.");
          window.setTimeout(() => void syncFromServer(), 350);
        } else {
          // The connection dropped (e.g. the phone switched apps). The turn carries on
          // on the server, so only report an error if it isn't running any more.
          const message = err instanceof Error ? err.message : String(err);
          const active = await api.activeChats().catch(() => null);
          if (active?.thread_ids.includes(tid)) {
            setRunningThreads(active.thread_ids);
            setStatusLine("");
          } else {
            await syncFromServer();
            setStatusLine(`Error: ${message}`);
          }
        }
      } finally {
        window.clearInterval(watchdog);
        detachedRef.current = false;
        setIsStreaming(false);
        setTurnPhase(null);
        isStreamingRef.current = false;
        setLoadingModel(false);
        abortRef.current = null;
        const queued = queuedVoiceRef.current;
        if (queued) {
          queuedVoiceRef.current = null;
          // After this render, so the send sees the new thread/model state
          window.setTimeout(() => void sendRef.current(queued, [], true), 0);
        }
      }
    },
    [authenticated, activeThreadId, activeModelId, chatMode, syncFromServer],
  );

  sendRef.current = handleSend;

  const coreState: CoreState = useMemo(() => {
    if (telemetry && !telemetry.swap_up) return "alert";
    if (listening) return "listening";
    if (loadingModel) return "loading";
    if (isStreaming && !streamingContent) return "thinking";
    if (speaking) return "speaking";
    if (isStreaming) return "thinking";
    return "idle";
  }, [telemetry, listening, loadingModel, isStreaming, streamingContent, speaking]);

  const handleSaveSettings = useCallback(
    async (patch: Partial<JarvisSettings>) => {
      try {
        const updated = await api.patchSettings(patch);
        setSettings(updated);
      } catch (err) {
        notify(`Settings error: ${err instanceof Error ? err.message : String(err)}`, "error");
      }
    },
    [notify],
  );

  // Right-sidebar & Systems assignment: directly controls J.A.R.V.I.S. and Coding Agent models
  const handleAssignJarvisModel = useCallback(
    async (id: string) => {
      setActiveModelId(id);
      try {
        await handleSaveSettings({ default_model: id });
        if (activeThreadIdRef.current) {
          const tid = activeThreadIdRef.current;
          await api.updateThread(tid, { model_id: id });
          setThreads((prev) => prev.map((t) => (t.id === tid ? { ...t, model_id: id } : t)));
        }
        notify(`J.A.R.V.I.S. assigned -> ${id}`, "ok");
      } catch (err) {
        notify(`Assign J.A.R.V.I.S. failed: ${err instanceof Error ? err.message : String(err)}`, "error");
      }
    },
    [handleSaveSettings, notify],
  );

  const handleAssignAgentModel = useCallback(
    async (id: string) => {
      try {
        const model = models.find((m) => m.id === id);
        const targetKey = (model?.device || (id.includes("/") ? id.split("/", 1)[0] : "")).toUpperCase();
        const nextMap = { ...(settingsRef.current.agent_models_by_target ?? {}) };
        if (targetKey) {
          nextMap[targetKey] = id;
        }
        await handleSaveSettings({
          default_coding_model: id,
          agent_models_by_target: nextMap,
        });
        notify(`Default Coding Agent -> ${id}`, "ok");
      } catch (err) {
        notify(`Assign Agent failed: ${err instanceof Error ? err.message : String(err)}`, "error");
      }
    },
    [handleSaveSettings, models, notify],
  );

  const handleAssignTargetAgentModel = useCallback(
    async (targetId: string, id: string) => {
      try {
        const key = targetId.toUpperCase();
        const prevMap = { ...(settingsRef.current.agent_models_by_target ?? {}) };
        const nextMap = { ...prevMap, [key]: id };
        const patch: Partial<JarvisSettings> = { agent_models_by_target: nextMap };
        // Keep default_coding_model in sync if the default already lives on this same machine/slot
        const curDefault = settingsRef.current.default_coding_model;
        const curDefaultModel = models.find((m) => m.id === curDefault);
        const curDefaultTarget = (curDefaultModel?.device || "").toUpperCase();
        if (!curDefault || curDefaultTarget === key) {
          patch.default_coding_model = id;
        }
        await handleSaveSettings(patch);
        notify(`${key} Agent assigned -> ${id}`, "ok");
      } catch (err) {
        notify(`Assign ${targetId} Agent failed: ${err instanceof Error ? err.message : String(err)}`, "error");
      }
    },
    [handleSaveSettings, models, notify],
  );

  const handleChangeChatMode = useCallback(
    async (mode: ChatMode) => {
      setChatMode(mode);
      const tid = activeThreadIdRef.current;
      if (tid) {
        setThreads((prev) => prev.map((t) => (t.id === tid ? { ...t, mode } : t)));
        try {
          await api.updateThread(tid, { mode });
        } catch (err) {
          notify(`Mode switch error: ${err instanceof Error ? err.message : String(err)}`, "error");
        }
      }
      notify(
        mode === "plan"
          ? "Mode: PLAN (read-only discussion & planning)"
          : "Mode: ACT (execution tools available)",
        "ok",
      );
    },
    [notify],
  );

  const handleToggleConfirmBeforeAction = useCallback(async () => {
    const next = !(settingsRef.current.confirm_before_action ?? true);
    await handleSaveSettings({ confirm_before_action: next });
    notify(
      next
        ? "Always Confirm: ON — J.A.R.V.I.S. will ask before running actions"
        : "Always Confirm: OFF — J.A.R.V.I.S. runs actions directly in Act mode",
      "ok",
    );
  }, [handleSaveSettings, notify]);

  const handleApproveAction = useCallback(
    async (actionId: string) => {
      try {
        const res = await api.approveAction(actionId);
        if (res.action) {
          setPendingActions((prev) => prev.map((a) => (a.id === actionId ? res.action : a)));
        }
        if (res.ok) {
          voiceRef.current?.playSfx("ready");
          notify(`Executed: ${res.action?.summary || actionId}`, "ok");
        } else {
          notify(`Action failed: ${String(res.result?.error || "error")}`, "error");
          // Tell J.A.R.V.I.S., so he fixes the call or explains, instead of the failure going unseen.
          const tid = res.action?.thread_id;
          if (res.follow_up && tid && tid === activeThreadIdRef.current && !isStreamingRef.current) {
            void handleSend("", [], false, false, actionId);
          }
        }
      } catch (err) {
        notify(`Approve failed: ${err instanceof Error ? err.message : String(err)}`, "error");
      }
    },
    [notify, handleSend],
  );

  /** Approve, and stop asking for this tool from now on (Settings lists them). */
  const handleAlwaysAllowAction = useCallback(
    async (actionId: string, toolName: string) => {
      const current = settingsRef.current.auto_approve_tools ?? [];
      if (!current.includes(toolName)) {
        await handleSaveSettings({ auto_approve_tools: [...current, toolName] });
        notify(`${toolName} will run without asking. Undo in Settings > General.`, "ok");
      }
      await handleApproveAction(actionId);
    },
    [handleSaveSettings, handleApproveAction, notify],
  );

  const handleRejectAction = useCallback(
    async (actionId: string) => {
      try {
        const res = await api.rejectAction(actionId);
        if (res.action) {
          setPendingActions((prev) => prev.map((a) => (a.id === actionId ? res.action : a)));
        }
        notify("Action cancelled", "info");
      } catch (err) {
        notify(`Cancel failed: ${err instanceof Error ? err.message : String(err)}`, "error");
      }
    },
    [notify],
  );

  const handleToggleAgentNotifyMode = useCallback(async () => {
    const next = (settingsRef.current.agent_notify_mode ?? "vocal") === "vocal" ? "quiet" : "vocal";
    await handleSaveSettings({ agent_notify_mode: next });
    if (next === "vocal" && "Notification" in window && Notification.permission === "default") {
      void Notification.requestPermission().catch(() => {});
    }
    notify(
      next === "vocal"
        ? "Agent alerts: Vocal (voice debrief + chime)"
        : "Agent alerts: Quiet (chat + toast only)",
      "ok",
    );
  }, [handleSaveSettings, notify]);

  const paletteActions: PaletteAction[] = useMemo(() => {
    const list: PaletteAction[] = [
      { id: "tab-jarvis", label: "Workspace: J.A.R.V.I.S. Comms", category: "Workspace", hint: "Ctrl+1", run: () => switchTab("jarvis") },
      { id: "tab-coding", label: "Workspace: Coding Agents Control", category: "Workspace", hint: "Ctrl+2", run: () => switchTab("coding") },
      { id: "tab-studio", label: "Workspace: Media Studio (Image & Video)", category: "Workspace", hint: "Ctrl+3", run: () => switchTab("studio") },
      { id: "tab-calendar", label: "Workspace: Calendar & Schedule", category: "Workspace", hint: "Ctrl+4", run: () => switchTab("calendar") },
      { id: "tab-todos", label: "Workspace: Tasks & J.A.R.V.I.S. TODO Queue", category: "Workspace", hint: "Ctrl+5", run: () => switchTab("todos") },
      { id: "tab-systems", label: "Workspace: Systems & Token Stats (llama-swap)", category: "Workspace", hint: "Ctrl+6", run: () => switchTab("systems") },
      { id: "toggle-voice-hud", label: "Toggle Full-Screen Voice HUD", category: "Voice", hint: "Alt+V", run: () => toggleVoiceHud() },
      { id: "mode-plan", label: "Interaction Mode: Plan (Read-Only Discussion)", category: "Mode", hint: "Alt+P", run: () => void handleChangeChatMode("plan") },
      { id: "mode-act", label: "Interaction Mode: Act (Execution Enabled)", category: "Mode", hint: "Alt+P", run: () => void handleChangeChatMode("act") },
      { id: "toggle-confirm", label: "Toggle Always Confirm Before Acting", category: "Mode", run: () => void handleToggleConfirmBeforeAction() },
      { id: "effort-auto", label: "Reasoning Effort: Auto (Adaptive 0-reload)", category: "Thinking", run: () => void handleSaveSettings({ reasoning_effort: "auto" }) },
      { id: "effort-xhigh", label: "Reasoning Effort: XHigh (0-reload)", category: "Thinking", run: () => void handleSaveSettings({ reasoning_effort: "xhigh" }) },
      { id: "effort-high", label: "Reasoning Effort: High (0-reload)", category: "Thinking", run: () => void handleSaveSettings({ reasoning_effort: "high" }) },
      { id: "effort-medium", label: "Reasoning Effort: Medium (0-reload)", category: "Thinking", run: () => void handleSaveSettings({ reasoning_effort: "medium" }) },
      { id: "effort-low", label: "Reasoning Effort: Low (0-reload)", category: "Thinking", run: () => void handleSaveSettings({ reasoning_effort: "low" }) },
      { id: "effort-off", label: "Reasoning Effort: Off (0-reload)", category: "Thinking", run: () => void handleSaveSettings({ reasoning_effort: "off" }) },
      { id: "voice-ptt", label: "Voice Mode: Push-to-Talk (Hold)", category: "Voice", run: () => void handleSaveSettings({ voice_mode: "ptt" }) },
      { id: "voice-toggle", label: "Voice Mode: Toggle (Tap On/Off)", category: "Voice", run: () => void handleSaveSettings({ voice_mode: "toggle" }) },
      { id: "alerts-vocal", label: "Agent Alerts: Vocal (Speak Debrief + Chime)", category: "Agents", run: () => void handleSaveSettings({ agent_notify_mode: "vocal" }) },
      { id: "alerts-quiet", label: "Agent Alerts: Quiet (Chat + Toast Only)", category: "Agents", run: () => void handleSaveSettings({ agent_notify_mode: "quiet" }) },
      {
        id: "unload-all",
        label: "Free All GPU VRAM (Unload Models)",
        category: "Hardware",
        run: () => {
          notify("Unloading all models...", "info");
          void api
            .unloadModels()
            .then(() => notify("All GPU VRAM freed", "ok"))
            .catch((err) => notify(`Unload failed: ${err instanceof Error ? err.message : String(err)}`, "error"));
        },
      },
      { id: "open-settings", label: "Open Settings", category: "System", run: () => openSettings() },
      // One entry per setting: "Settings: Ask before acting" opens the window at it.
      ...SETTINGS.map((s) => ({
        id: `setting-${s.id}`,
        label: `Settings: ${s.label}`,
        category: "Settings",
        hint: SETTINGS_TABS.find((t) => t.id === s.tab)?.label,
        run: () => openSettings(s.id),
      })),
    ];
    for (const m of models) {
      if (m.engine === "sd.cpp" || m.modality === "image" || m.modality === "video") {
        continue;
      }
      list.push({
        id: `jarvis-model-${m.id}`,
        label: `Assign J.A.R.V.I.S. → ${m.id}`,
        category: `Model (${m.device})`,
        hint: `${m.vram_gb}G`,
        run: () => void handleAssignJarvisModel(m.id),
      });
      list.push({
        id: `target-agent-model-${m.id}`,
        label: `Assign ${m.device} Agent → ${m.id}`,
        category: `Model (${m.device})`,
        hint: `${m.vram_gb}G`,
        run: () => void handleAssignTargetAgentModel(m.device, m.id),
      });
      list.push({
        id: `agent-model-${m.id}`,
        label: `Set Default Coding Agent → ${m.id}`,
        category: `Model (${m.device})`,
        hint: `${m.vram_gb}G`,
        run: () => void handleAssignAgentModel(m.id),
      });
    }
    return list;
  }, [
    models,
    switchTab,
    toggleVoiceHud,
    handleChangeChatMode,
    handleToggleConfirmBeforeAction,
    handleSaveSettings,
    handleAssignJarvisModel,
    handleAssignAgentModel,
    handleAssignTargetAgentModel,
    notify,
  ]);

  const getAudioLevel = useCallback(() => voiceRef.current?.getAudioLevel() ?? 0, []);
  const getSpectrum = useCallback(() => voiceRef.current?.getSpectrum() ?? null, []);

  // --- Auth Gate (Phone / Standalone Browser) -------------------------------
  if (!authReady) {
    return (
      <div className="hud-root" style={{ alignItems: "center", justifyContent: "center" }}>
        <span style={{ fontFamily: "var(--font-mono)", color: "var(--cyan)", letterSpacing: "0.2em" }}>
          INITIALIZING J.A.R.V.I.S. HUD...
        </span>
      </div>
    );
  }

  if (!authenticated) {
    return (
      <div className="hud-root" style={{ alignItems: "center", justifyContent: "center", padding: 20 }}>
        <div className="hud-card" style={{ width: "100%", maxWidth: 380, padding: 22 }}>
          <div style={{ fontFamily: "var(--font-mono)", color: "var(--cyan)", letterSpacing: "0.2em", fontSize: 14, marginBottom: 8 }}>
            J.A.R.V.I.S. // AUTHENTICATION
          </div>
          <p style={{ fontSize: 12, color: "var(--text-muted)", marginTop: 0 }}>
            Enter your LAI JARVIS access token (<code>lai jarvis --show-secret</code>).
          </p>
          <input
            type="password"
            className="input"
            value={tokenInput}
            onChange={(e) => setTokenInput(e.target.value)}
            onKeyDown={async (e) => {
              if (e.key === "Enter") {
                try {
                  await api.login(tokenInput);
                  setAuthenticated(true);
                  setAuthError("");
                } catch (err) {
                  setAuthError(err instanceof Error ? err.message : "Login failed");
                }
              }
            }}
            placeholder="Access token"
          />
          {authError && (
            <div style={{ color: "var(--crimson)", fontSize: 11, marginTop: 8 }}>{authError}</div>
          )}
          <button
            className="btn primary"
            style={{ width: "100%", marginTop: 12 }}
            onClick={async () => {
              try {
                await api.login(tokenInput);
                setAuthenticated(true);
                setAuthError("");
              } catch (err) {
                setAuthError(err instanceof Error ? err.message : "Login failed");
              }
            }}
          >
            Authorize Session
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="hud-root">
      {/* Top Stark Titlebar */}
      <header className="hud-titlebar">
        <div className="hud-titlebar-left">
          <button
            type="button"
            className="btn ghost sm"
            style={{ display: "inline-flex" }}
            onClick={() => {
              if (window.innerWidth <= 900) setMobileThreadsOpen((v) => !v);
              else setThreadsOpen((v) => !v);
            }}
            title="Toggle Sessions Sidebar"
          >
            <Menu size={14} />
          </button>
          <div className="hud-brand">
            <span className={`hud-dot ${coreState === "alert" ? "crimson" : coreState === "thinking" ? "amber" : ""}`} />
            J.A.R.V.I.S.
            {sseState === "reconnecting" && (
              <span className="pill amber" style={{ marginLeft: 8, fontSize: 10 }}>
                RECONNECTING…
              </span>
            )}
          </div>
        </div>

        <div className="hud-drag-spacer" />

        <div className="hud-titlebar-center desktop-only">
          {(telemetry?.gpus ?? []).map((g) => (
            <span key={g.id} className={`pill ${g.model_id ? (g.id === "SYCL0" ? "" : "amber") : "muted"}`}>
              {g.id}: {g.model_id ? g.model_id.replace("-mtp", "") : "idle"}
              {g.pkg_temp_c !== null ? ` · ${g.pkg_temp_c}°C` : ""}
            </span>
          ))}
        </div>

        <div className="hud-drag-spacer" />

        <div className="hud-titlebar-right">
          <button className="btn ghost sm desktop-only" onClick={() => setPaletteOpen(true)} title="Command Palette (Ctrl+K)">
            <Command size={13} /> <span style={{ fontFamily: "var(--font-mono)", fontSize: 10 }}>Ctrl+K</span>
          </button>
          <button className="btn ghost sm" onClick={() => openSettings()} title="Settings">
            <Settings size={14} />
          </button>
          <button
            type="button"
            className="btn ghost sm"
            onClick={() => {
              if (window.innerWidth <= 900) {
                setMobileRailOpen((v) => !v);
              } else {
                setRightRailOpen((prev) => !prev);
              }
            }}
            title="Toggle Telemetry Rail (Ctrl+B)"
          >
            <PanelRight size={14} />
          </button>
          {isDesktop && (
            <div style={{ display: "flex", gap: 2, marginLeft: 4 }}>
              <button className="btn ghost sm" onClick={() => void window.jarvisDesktop?.windowAction("minimize")}>
                <Minus size={13} />
              </button>
              <button className="btn ghost sm" onClick={() => void window.jarvisDesktop?.windowAction("maximize")}>
                <Square size={11} />
              </button>
              <button className="btn ghost sm" onClick={() => void window.jarvisDesktop?.windowAction("close")}>
                <X size={13} />
              </button>
            </div>
          )}
        </div>
      </header>

      {/* Main 3-Zone HUD Body */}
      <div className="hud-body">
        {/* Left Slim Workspace Rail — 5 Native J.A.R.V.I.S. Workspaces */}
        <nav className="hud-nav">
          <button type="button" className={`nav-btn ${activeTab === "jarvis" ? "active" : ""}`} onClick={() => switchTab("jarvis")} title="J.A.R.V.I.S. Comms (Ctrl+1)">
            <Bot size={18} />
            <span>Comms</span>
          </button>
          <button type="button" className={`nav-btn ${activeTab === "coding" ? "active" : ""}`} onClick={() => switchTab("coding")} title="Coding Agents Command Center (Ctrl+2)">
            <Code2 size={18} />
            <span>Agents</span>
            {focusedCodingSessionId && <span className="nav-badge" />}
          </button>
          <button type="button" className={`nav-btn ${activeTab === "studio" ? "active" : ""}`} onClick={() => switchTab("studio")} title="Media Studio · Image & Video (Ctrl+3)">
            <Sparkles size={18} />
            <span>Studio</span>
          </button>
          <button type="button" className={`nav-btn ${activeTab === "calendar" ? "active" : ""}`} onClick={() => switchTab("calendar")} title="Calendar & Schedule (Ctrl+4)">
            <Calendar size={18} />
            <span>Cal</span>
          </button>
          <button type="button" className={`nav-btn ${activeTab === "todos" ? "active" : ""}`} onClick={() => switchTab("todos")} title="Tasks & J.A.R.V.I.S. TODO Queue (Ctrl+5)">
            <CheckSquare size={18} />
            <span>Tasks</span>
          </button>
          <button type="button" className={`nav-btn ${activeTab === "systems" ? "active" : ""}`} onClick={() => switchTab("systems")} title="Systems · llama-swap Run History & Token Stats (Ctrl+6)">
            <Activity size={18} />
            <span>Systems</span>
          </button>
        </nav>

        {/* Center Canvas */}
        <main className="hud-stage">
          <ErrorBoundary key={activeTab} label={`${activeTab} workspace`}>
          {activeTab === "jarvis" && (
            <ChatView
              threads={threads}
              activeThreadId={activeThreadId}
              messages={messages}
              streamingReasoning={streamingReasoning}
              streamingContent={streamingContent}
              streamingTools={streamingTools}
              isStreaming={isStreaming}
              coreState={coreState}
              statusLine={statusLine}
              turnPhase={turnPhase}
              settings={settings}
              models={models}
              activeModelId={activeModelId}
              chatMode={chatMode}
              confirmBeforeAction={settings.confirm_before_action ?? true}
              pendingActions={pendingActions}
              gpus={telemetry?.gpus ?? []}
              peers={telemetry?.peers ?? []}
              missions={liveMissions}
              codingSessions={liveCodingSessions}
              codingPermissions={liveCodingPerms}
              onRetry={() => void handleSend("", [], false, true)}
              onDoAnnouncedAction={() =>
                void handleSend("Go ahead and do that now: make the tool call you just described.")
              }
              coordinatorTurns={coordinatorTurns}
              threadsOpen={threadsOpen}
              mobileThreadsOpen={mobileThreadsOpen}
              voiceFocus={voiceFocus}
              draftTranscript={draftVoiceTranscript}
              onConsumeDraftTranscript={() => setDraftVoiceTranscript(null)}
              getAudioLevel={getAudioLevel}
              getSpectrum={getSpectrum}
              onOpenVoiceFocus={() => {
                setMobileRailOpen(false);
                setMobileThreadsOpen(false);
                setVoiceFocus(true);
              }}
              onCloseVoiceFocus={() => setVoiceFocus(false)}
              onSelectThread={(id) => {
                setActiveThreadId(id);
                const found = threads.find((t) => t.id === id);
                if (found?.model_id) setActiveModelId(found.model_id);
                setChatMode(found?.mode ?? settings.default_chat_mode ?? "act");
              }}
              onNewThread={async () => {
                if (creatingThreadRef.current) return;
                creatingThreadRef.current = true;
                try {
                  const defaultMode = settings.default_chat_mode ?? "act";
                  const created = await api.createThread("New Session", settings.default_model, defaultMode);
                  setThreads((prev) =>
                    prev.some((x) => x.id === created.id) ? prev : [created, ...prev],
                  );
                  setActiveThreadId(created.id);
                  setActiveModelId(created.model_id);
                  setChatMode(created.mode ?? defaultMode);
                  setMessages([]);
                  setPendingActions([]);
                  notify("Started new comms session", "ok");
                } catch (err) {
                  notify(`New session failed: ${err instanceof Error ? err.message : String(err)}`, "error");
                } finally {
                  creatingThreadRef.current = false;
                }
              }}
              onDeleteThread={async (id) => {
                setThreads((prev) => {
                  const next = prev.filter((t) => t.id !== id);
                  if (activeThreadIdRef.current === id) {
                    setActiveThreadId(next[0]?.id ?? null);
                    if (!next[0]) setMessages([]);
                  }
                  return next;
                });
                try {
                  await api.deleteThread(id);
                } catch {
                  /* ignore 404 if already removed from another client */
                }
              }}
              onSelectModel={(id) => void handleAssignJarvisModel(id)}
              onSend={(t, imgs) => void handleSend(t, imgs)}
              onAbortStream={() => {
                // Stop is explicit on the server: closing the stream alone no longer stops a turn.
                const tid = activeThreadIdRef.current;
                if (tid) void api.stopChat(tid).catch(() => undefined);
                abortRef.current?.abort();
              }}
              backgroundTurn={Boolean(activeThreadId && runningThreads.includes(activeThreadId) && !isStreaming)}
              liveTurn={activeThreadId ? liveTurns[activeThreadId] : undefined}
              onStartMic={() => void voiceRef.current?.startListening()}
              onStopMic={() => void voiceRef.current?.stopRecordingAndTranscribe()}
              onToggleMic={() => void voiceRef.current?.toggleListening()}
              onInterruptSpeech={() => voiceRef.current?.interruptSpeech()}
              onChangeVoiceMode={(mode: VoiceMode) => void handleSaveSettings({ voice_mode: mode })}
              onChangeChatMode={(m: ChatMode) => void handleChangeChatMode(m)}
              onChangeReasoningEffort={(eff: ReasoningEffort) => {
                void handleSaveSettings({ reasoning_effort: eff });
                notify(`Reasoning effort -> ${eff.toUpperCase()} (zero reload)`, "ok");
              }}
              onToggleConfirmBeforeAction={() => void handleToggleConfirmBeforeAction()}
              onApproveAction={(id) => void handleApproveAction(id)}
              onRejectAction={(id) => void handleRejectAction(id)}
              onAlwaysAllowAction={(id, tool) => void handleAlwaysAllowAction(id, tool)}
              onToggleTts={() => void handleSaveSettings({ tts_enabled: !settings.tts_enabled })}
              onToggleAgentNotifyMode={() => void handleToggleAgentNotifyMode()}
              onInspectCodingSession={(sid) => {
                setFocusedCodingSessionId(sid);
                switchTab("coding");
              }}
              onOpenAgentsTab={() => switchTab("coding")}
              onOpenStudio={() => switchTab("studio")}
              onCloseMobileThreads={() => setMobileThreadsOpen(false)}
            />
          )}

          {activeTab === "coding" && (
            <CodingSessionPanel
              settings={settings}
              models={models.filter((m) => m.engine !== "sd.cpp" && m.modality !== "image" && m.modality !== "video")}
              initialSessionId={focusedCodingSessionId}
              missionSyncVersion={missionSyncVersion}
              onNotify={notify}
            />
          )}

          {activeTab === "studio" && (
            <StudioView
              syncVersion={mediaSyncVersion}
              settings={settings}
              models={models}
              onNotify={notify}
            />
          )}

          {activeTab === "calendar" && (
            <CalendarView syncVersion={plannerSyncVersion} onNotify={notify} />
          )}

          {activeTab === "todos" && (
            <TodoView
              syncVersion={plannerSyncVersion}
              settings={settings}
              onNotify={notify}
              onDispatchCodingSession={(sid) => {
                setFocusedCodingSessionId(sid);
                switchTab("coding");
              }}
            />
          )}

          {activeTab === "systems" && (
            <SwapSystemsView
              telemetry={telemetry}
              models={models}
              settings={settings}
              onAssignJarvis={(id) => void handleAssignJarvisModel(id)}
              onAssignAgent={(id) => void handleAssignAgentModel(id)}
              onAssignTargetAgent={(target, id) => void handleAssignTargetAgentModel(target, id)}
              onNotify={notify}
              missions={liveMissions}
              codingSessions={liveCodingSessions}
              codingPermissions={liveCodingPerms}
              onInspectSession={(sid) => {
                setFocusedCodingSessionId(sid);
                switchTab("coding");
              }}
            />
          )}
          </ErrorBoundary>
        </main>

        {/* Right Telemetry Rail */}
        {(rightRailOpen || mobileRailOpen) && (
          <ErrorBoundary label="Telemetry rail">
          <TelemetryRail
            className={mobileRailOpen ? "mobile-open" : ""}
            coreState={coreState}
            statusLine={statusLine}
            telemetry={telemetry}
            models={models}
            missions={liveMissions}
            codingSessions={liveCodingSessions}
            codingPermissions={liveCodingPerms}
            voiceMode={settings.voice_mode}
            lastMetrics={lastMetrics}
            getAudioLevel={getAudioLevel}
            getSpectrum={getSpectrum}
            onStartMic={() => void voiceRef.current?.startListening()}
            onStopMic={() => void voiceRef.current?.stopRecordingAndTranscribe()}
            onToggleMic={() => void voiceRef.current?.toggleListening()}
            onOpenVoiceFocus={() => {
              setMobileRailOpen(false);
              setMobileThreadsOpen(false);
              setActiveTab("jarvis");
              setVoiceFocus(true);
            }}
            onNotify={notify}
          />
          </ErrorBoundary>
        )}
      </div>

      {/* Mobile Drawer Backdrop */}
      {(mobileRailOpen || mobileThreadsOpen) && (
        <div
          className="mobile-backdrop"
          onClick={() => {
            setMobileRailOpen(false);
            setMobileThreadsOpen(false);
          }}
        />
      )}

      {/* Mobile Bottom Dock (Phone PWA) */}
      <nav className="mobile-dock">
        <button type="button" className={`nav-btn ${activeTab === "jarvis" ? "active" : ""}`} onClick={() => switchTab("jarvis")}>
          <MessageSquare size={18} />
          <span>Comms</span>
        </button>
        <button type="button" className={`nav-btn ${activeTab === "coding" ? "active" : ""}`} onClick={() => switchTab("coding")}>
          <Code2 size={18} />
          <span>Agents</span>
        </button>
        <button type="button" className={`nav-btn ${activeTab === "studio" ? "active" : ""}`} onClick={() => switchTab("studio")}>
          <Sparkles size={18} />
          <span>Studio</span>
        </button>
        <button type="button" className={`nav-btn ${activeTab === "calendar" ? "active" : ""}`} onClick={() => switchTab("calendar")}>
          <Calendar size={18} />
          <span>Cal</span>
        </button>
        <button type="button" className={`nav-btn ${activeTab === "todos" ? "active" : ""}`} onClick={() => switchTab("todos")}>
          <CheckSquare size={18} />
          <span>Tasks</span>
        </button>
        <button type="button" className={`nav-btn ${activeTab === "systems" ? "active" : ""}`} onClick={() => switchTab("systems")}>
          <Activity size={18} />
          <span>Sys</span>
        </button>
        <button type="button" className={`nav-btn ${mobileRailOpen ? "active" : ""}`} onClick={() => setMobileRailOpen((v) => !v)}>
          <Cpu size={18} />
          <span>GPUs</span>
        </button>
      </nav>

      {toast && (
        <div key={toast.id} className={`hud-toast ${toast.kind}`} role="status">
          {toast.text}
        </div>
      )}

      {settingsOpen && (
        <SettingsModal
          settings={settings}
          models={models}
          onSave={handleSaveSettings}
          onClose={() => setSettingsOpen(false)}
          focus={settingsFocus}
          key={settingsFocus}
        />
      )}

      {paletteOpen && (
        <CommandPalette actions={paletteActions} onClose={() => setPaletteOpen(false)} />
      )}
    </div>
  );
}
