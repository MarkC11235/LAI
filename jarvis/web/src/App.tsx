import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Bot,
  Code2,
  Command,
  Cpu,
  ExternalLink,
  Globe,
  Menu,
  MessageSquare,
  Minus,
  PanelRight,
  Search,
  Settings,
  Square,
  Terminal,
  X,
} from "lucide-react";
import { api, openEventStream, setAuthToken, streamChat } from "./api";
import { ChatView } from "./components/ChatView";
import { CodingSessionPanel } from "./components/CodingSessionPanel";
import { CommandPalette, type PaletteAction } from "./components/CommandPalette";
import { SettingsModal } from "./components/SettingsModal";
import { TelemetryRail } from "./components/TelemetryRail";
import type {
  ChatMessage,
  ChatMetrics,
  CoreState,
  JarvisSettings,
  RegistryModel,
  TelemetrySnapshot,
  Thread,
  ToolCallRecord,
  VoiceMode,
  WorkspaceTab,
} from "./types";
import { VoiceEngine } from "./voice/voiceEngine";

const DEFAULT_SETTINGS: JarvisSettings = {
  default_model: "qwen4-35b-c0-low",
  default_coding_model: "qwen4-35b-c1",
  projects_root: "~/projects",
  tts_enabled: true,
  tts_engine: "jarvis",
  tts_voice: "jarvis",
  voice_dsp: true,
  voice_mode: "ptt",
  sfx_enabled: true,
  auto_open_coding_tab: true,
  system_prompt: "",
};

const EMBEDDED_TABS = new Set<WorkspaceTab>(["opencode", "ldr", "webui", "swap"]);

export function App() {
  const isDesktop = Boolean(window.jarvisDesktop?.isDesktop);

  // Auth
  const [authReady, setAuthReady] = useState(false);
  const [authenticated, setAuthenticated] = useState(false);
  const [tokenInput, setTokenInput] = useState("");
  const [authError, setAuthError] = useState("");

  // Navigation & chrome
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("jarvis");
  const [rightRailOpen, setRightRailOpen] = useState(true);
  const [mobileRailOpen, setMobileRailOpen] = useState(false);
  const [mobileThreadsOpen, setMobileThreadsOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [voiceFocus, setVoiceFocus] = useState(false);
  const [focusedCodingSessionId, setFocusedCodingSessionId] = useState<string | null>(null);

  // Data
  const [settings, setSettings] = useState<JarvisSettings>(DEFAULT_SETTINGS);
  const [models, setModels] = useState<RegistryModel[]>([]);
  const [telemetry, setTelemetry] = useState<TelemetrySnapshot | null>(null);
  const [threads, setThreads] = useState<Thread[]>([]);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [activeModelId, setActiveModelId] = useState<string>("qwen4-35b-c0-low");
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

  const abortRef = useRef<AbortController | null>(null);
  const voiceRef = useRef<VoiceEngine | null>(null);
  const activeThreadIdRef = useRef<string | null>(null);
  const rightRailOpenRef = useRef<boolean>(true);
  const creatingThreadRef = useRef<boolean>(false);
  const sendRef = useRef<(text: string, images?: string[], spoken?: boolean) => Promise<void>>(
    async () => {},
  );

  activeThreadIdRef.current = activeThreadId;
  rightRailOpenRef.current = rightRailOpen;

  // Bootstrap auth (auto-inject token inside Electron; cookie check on web/phone)
  useEffect(() => {
    void (async () => {
      try {
        if (window.jarvisDesktop) {
          const tok = await window.jarvisDesktop.getToken();
          if (tok) setAuthToken(tok);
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
      onTranscript: (text) => {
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

  // Load initial state once authenticated + subscribe to live telemetry & cross-device sync
  useEffect(() => {
    if (!authenticated) return;
    void (async () => {
      const [s, m, t, snap] = await Promise.all([
        api.getSettings(),
        api.getModels(),
        api.listThreads(),
        api.getTelemetry().catch(() => null),
      ]);
      setSettings(s);
      setModels(m.models);
      if (snap) setTelemetry(snap);
      setActiveModelId(s.default_model || m.models[0]?.id || "qwen4-35b-c0-low");
      if (t.length > 0) {
        setThreads(t);
        setActiveThreadId(t[0].id);
        setActiveModelId(t[0].model_id || s.default_model);
      } else {
        const created = await api.createThread("New Session", s.default_model);
        setThreads([created]);
        setActiveThreadId(created.id);
      }
    })();

    const closeTelemetry = openEventStream("/api/telemetry/stream", (ev, data) => {
      if (ev === "telemetry" && data && typeof data === "object") {
        const incoming = data as TelemetrySnapshot;
        setTelemetry((prev) => ({
          ...incoming,
          services:
            incoming.services && incoming.services.length > 0
              ? incoming.services
              : (prev?.services ?? []),
          gpus: incoming.gpus && incoming.gpus.length > 0 ? incoming.gpus : (prev?.gpus ?? []),
        }));
      }
    });
    const closeEvents = openEventStream("/api/events/stream", (ev, data) => {
      if (!data || typeof data !== "object") return;
      const payload = data as Record<string, unknown>;
      if (ev === "settings_updated" && payload.settings) {
        setSettings(payload.settings as JarvisSettings);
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
                }
              : x,
          ),
        );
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
      }
    });

    const onWake = () => {
      if (document.visibilityState === "visible") void syncFromServer();
    };
    const onFocus = () => void syncFromServer();
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onWake);

    return () => {
      closeTelemetry();
      closeEvents();
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onWake);
    };
  }, [authenticated, syncFromServer]);

  // Load thread messages whenever thread changes
  useEffect(() => {
    if (!authenticated || !activeThreadId) return;
    void api.listMessages(activeThreadId).then((msgs) => {
      setMessages(msgs);
      const lastAssist = [...msgs].reverse().find((m) => m.role === "assistant" && m.meta?.prompt_tokens);
      setLastMetrics(lastAssist?.meta ?? null);
    });
  }, [authenticated, activeThreadId]);

  // Desktop Electron IPC sync (global PTT hotkey + tab changes)
  const switchTab = useCallback((tab: WorkspaceTab, url?: string) => {
    setVoiceFocus(false);
    setActiveTab(tab);
    if (window.jarvisDesktop) {
      void window.jarvisDesktop.setTab(tab, { url, rightRailOpen: rightRailOpenRef.current });
    }
  }, []);

  useEffect(() => {
    if (!window.jarvisDesktop) return;
    const unsubPtt = window.jarvisDesktop.onGlobalPtt(() => {
      setActiveTab("jarvis");
      void window.jarvisDesktop?.setTab("jarvis", { rightRailOpen: rightRailOpenRef.current });
      void voiceRef.current?.toggleListening();
    });
    const unsubTab = window.jarvisDesktop.onTabChange((tab) => setActiveTab(tab));
    return () => {
      unsubPtt();
      unsubTab();
    };
  }, []);

  // Global keyboard shortcuts (Ctrl+K, Ctrl+B, Ctrl+1..6)
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "b") {
        e.preventDefault();
        setRightRailOpen((prev) => {
          const next = !prev;
          void window.jarvisDesktop?.setRightRail(next);
          return next;
        });
      } else if (e.ctrlKey && ["1", "2", "3", "4", "5", "6"].includes(e.key)) {
        e.preventDefault();
        const order: WorkspaceTab[] = ["jarvis", "coding", "opencode", "ldr", "webui", "swap"];
        const target = order[Number(e.key) - 1];
        if (target) switchTab(target);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [switchTab]);

  // Core send handler
  const handleSend = useCallback(
    async (text: string, imgs: string[] = [], spoken = false) => {
      if (!authenticated) return;
      let tid = activeThreadId;
      if (!tid) {
        const created = await api.createThread("New Session", activeModelId);
        setThreads((prev) => [created, ...prev]);
        setActiveThreadId(created.id);
        tid = created.id;
      }

      voiceRef.current?.interruptSpeech();
      setIsStreaming(true);
      setStreamingReasoning("");
      setStreamingContent("");
      setStreamingTools([]);
      setLoadingModel(false);
      setStatusLine("Dispatching to llama-swap...");

      const ctrl = new AbortController();
      abortRef.current = ctrl;

      try {
        await streamChat(
          {
            thread_id: tid,
            message: text,
            model_id: activeModelId,
            images: imgs,
            enable_tools: true,
            spoken,
          },
          (event, data) => {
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
            } else if (event === "error") {
              setStatusLine(`Error: ${String(data.message || "unknown")}`);
              setLoadingModel(false);
            }
          },
          ctrl.signal,
        );
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          setStatusLine(`Error: ${err instanceof Error ? err.message : String(err)}`);
        }
      } finally {
        setIsStreaming(false);
        setLoadingModel(false);
        abortRef.current = null;
      }
    },
    [authenticated, activeThreadId, activeModelId],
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

  const openInOpenCode = useCallback(
    (localUrl: string, tailscaleUrl: string) => {
      if (isDesktop) {
        switchTab("opencode", localUrl);
      } else {
        // Stay inside the J.A.R.V.I.S. Agents tab on phone unless user explicitly opens raw URL
        setActiveTab("coding");
        void tailscaleUrl;
      }
    },
    [isDesktop, switchTab],
  );

  const handleSaveSettings = async (patch: Partial<JarvisSettings>) => {
    const updated = await api.patchSettings(patch);
    setSettings(updated);
  };

  const handleSelectModel = async (id: string) => {
    setActiveModelId(id);
    if (activeThreadId) {
      await api.updateThread(activeThreadId, { model_id: id });
      setThreads((prev) => prev.map((t) => (t.id === activeThreadId ? { ...t, model_id: id } : t)));
    }
  };

  const paletteActions: PaletteAction[] = useMemo(() => {
    const list: PaletteAction[] = [
      { id: "tab-jarvis", label: "Workspace: J.A.R.V.I.S. Comms", category: "Workspace", hint: "Ctrl+1", run: () => switchTab("jarvis") },
      { id: "tab-coding", label: "Workspace: Coding Sessions Control", category: "Workspace", hint: "Ctrl+2", run: () => switchTab("coding") },
      { id: "tab-opencode", label: "Workspace: OpenCode IDE", category: "Workspace", hint: "Ctrl+3", run: () => switchTab("opencode") },
      { id: "tab-ldr", label: "Workspace: Local Deep Research", category: "Workspace", hint: "Ctrl+4", run: () => switchTab("ldr") },
      { id: "tab-webui", label: "Workspace: Open WebUI (Backup)", category: "Workspace", hint: "Ctrl+5", run: () => switchTab("webui") },
      { id: "tab-swap", label: "Workspace: llama-swap Ops", category: "Workspace", hint: "Ctrl+6", run: () => switchTab("swap") },
      { id: "voice-ptt", label: "Voice Mode: Push-to-Talk (Hold)", category: "Voice", run: () => void handleSaveSettings({ voice_mode: "ptt" }) },
      { id: "voice-toggle", label: "Voice Mode: Toggle (Tap On/Off)", category: "Voice", run: () => void handleSaveSettings({ voice_mode: "toggle" }) },
      { id: "unload-all", label: "Free All GPU VRAM (Unload Models)", category: "Hardware", run: () => void api.unloadModels() },
      { id: "open-settings", label: "Open J.A.R.V.I.S. Settings", category: "System", run: () => setSettingsOpen(true) },
    ];
    for (const m of models) {
      list.push({
        id: `model-${m.id}`,
        label: `Switch Model → ${m.id}`,
        category: `Model (${m.device})`,
        hint: `${m.vram_gb}G`,
        run: () => void handleSelectModel(m.id),
      });
    }
    return list;
  }, [models, switchTab]);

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

  // Helper for Tailscale URLs on Phone PWA when user clicks an embedded app tab
  const remoteAppUrl = (tab: WorkspaceTab): string => {
    const dns = telemetry?.tailscale_dns;
    if (dns) {
      if (tab === "opencode") return `https://${dns}:8443/`;
      if (tab === "ldr") return `https://${dns}:5443/`;
      if (tab === "webui") return `https://${dns}:3443/`;
      if (tab === "swap") return `https://${dns}:9443/ui`;
    }
    if (tab === "opencode") return "http://127.0.0.1:4096/";
    if (tab === "ldr") return "http://127.0.0.1:5000/";
    if (tab === "webui") return "http://127.0.0.1:3000/";
    return "http://127.0.0.1:9090/ui/";
  };

  return (
    <div className="hud-root">
      {/* Top Stark Titlebar */}
      <header className="hud-titlebar">
        <div className="hud-titlebar-left">
          <button
            className="btn ghost sm"
            style={{ display: "inline-flex" }}
            onClick={() => setMobileThreadsOpen((v) => !v)}
            title="Threads"
          >
            <Menu size={14} />
          </button>
          <div className="hud-brand">
            <span className={`hud-dot ${coreState === "alert" ? "crimson" : coreState === "thinking" ? "amber" : ""}`} />
            J.A.R.V.I.S.
          </div>
          <span className="pill muted" style={{ display: "inline-flex" }}>
            {activeTab.toUpperCase()}
          </span>
        </div>

        <div className="hud-titlebar-center desktop-only">
          {(telemetry?.gpus ?? []).map((g) => (
            <span key={g.id} className={`pill ${g.model_id ? (g.id === "SYCL0" ? "" : "amber") : "muted"}`}>
              {g.id}: {g.model_id ? g.model_id.replace("-mtp", "") : "idle"}
              {g.pkg_temp_c !== null ? ` · ${g.pkg_temp_c}°C` : ""}
            </span>
          ))}
        </div>

        <div className="hud-titlebar-right">
          <button className="btn ghost sm desktop-only" onClick={() => setPaletteOpen(true)} title="Command Palette (Ctrl+K)">
            <Command size={13} /> <span style={{ fontFamily: "var(--font-mono)", fontSize: 10 }}>Ctrl+K</span>
          </button>
          <button className="btn ghost sm" onClick={() => setSettingsOpen(true)} title="Settings">
            <Settings size={14} />
          </button>
          <button
            className="btn ghost sm"
            onClick={() => {
              if (window.innerWidth <= 900) {
                setMobileRailOpen((v) => !v);
              } else {
                setRightRailOpen((prev) => {
                  const next = !prev;
                  void window.jarvisDesktop?.setRightRail(next);
                  return next;
                });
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
        {/* Left Slim Workspace Rail */}
        <nav className="hud-nav">
          <button className={`nav-btn ${activeTab === "jarvis" ? "active" : ""}`} onClick={() => switchTab("jarvis")} title="J.A.R.V.I.S. Comms (Ctrl+1)">
            <Bot size={18} />
            <span>Comms</span>
          </button>
          <button className={`nav-btn ${activeTab === "coding" ? "active" : ""}`} onClick={() => switchTab("coding")} title="Shared Coding Sessions Control (Ctrl+2)">
            <Code2 size={18} />
            <span>Agents</span>
            {focusedCodingSessionId && <span className="nav-badge" />}
          </button>
          <button className={`nav-btn ${activeTab === "opencode" ? "active" : ""}`} onClick={() => switchTab("opencode")} title="OpenCode UI (Ctrl+3)">
            <Terminal size={18} />
            <span>Code</span>
          </button>
          <button className={`nav-btn ${activeTab === "ldr" ? "active" : ""}`} onClick={() => switchTab("ldr")} title="Local Deep Research (Ctrl+4)">
            <Search size={18} />
            <span>LDR</span>
          </button>
          <button className={`nav-btn ${activeTab === "webui" ? "active" : ""}`} onClick={() => switchTab("webui")} title="Open WebUI Backup (Ctrl+5)">
            <Globe size={18} />
            <span>WebUI</span>
          </button>
          <button className={`nav-btn ${activeTab === "swap" ? "active" : ""}`} onClick={() => switchTab("swap")} title="llama-swap Ops (Ctrl+6)">
            <Activity size={18} />
            <span>Swap</span>
          </button>
          <div className="nav-spacer" />
          <button className="nav-btn" onClick={() => setSettingsOpen(true)} title="Settings">
            <Settings size={17} />
            <span>Cfg</span>
          </button>
        </nav>

        {/* Center Canvas */}
        <main className="hud-stage">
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
              settings={settings}
              models={models}
              activeModelId={activeModelId}
              gpus={telemetry?.gpus ?? []}
              mobileThreadsOpen={mobileThreadsOpen}
              voiceFocus={voiceFocus}
              getAudioLevel={() => voiceRef.current?.getAudioLevel() ?? 0}
              getSpectrum={() => voiceRef.current?.getSpectrum() ?? null}
              onOpenVoiceFocus={() => {
                setMobileRailOpen(false);
                setMobileThreadsOpen(false);
                if (window.jarvisDesktop) {
                  void window.jarvisDesktop.setTab("jarvis", { rightRailOpen: rightRailOpenRef.current });
                }
                setVoiceFocus(true);
              }}
              onCloseVoiceFocus={() => setVoiceFocus(false)}
              onSelectThread={(id) => {
                setActiveThreadId(id);
                const found = threads.find((t) => t.id === id);
                if (found?.model_id) setActiveModelId(found.model_id);
              }}
              onNewThread={async () => {
                if (creatingThreadRef.current) return;
                creatingThreadRef.current = true;
                try {
                  const created = await api.createThread("New Session", settings.default_model);
                  setThreads((prev) =>
                    prev.some((x) => x.id === created.id) ? prev : [created, ...prev],
                  );
                  setActiveThreadId(created.id);
                  setActiveModelId(created.model_id);
                  setMessages([]);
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
              onSelectModel={(id) => void handleSelectModel(id)}
              onSend={(t, imgs) => void handleSend(t, imgs)}
              onAbortStream={() => abortRef.current?.abort()}
              onStartMic={() => void voiceRef.current?.startListening()}
              onStopMic={() => void voiceRef.current?.stopRecordingAndTranscribe()}
              onToggleMic={() => void voiceRef.current?.toggleListening()}
              onInterruptSpeech={() => voiceRef.current?.interruptSpeech()}
              onChangeVoiceMode={(mode: VoiceMode) => void handleSaveSettings({ voice_mode: mode })}
              onToggleTts={() => void handleSaveSettings({ tts_enabled: !settings.tts_enabled })}
              onInspectCodingSession={(sid) => {
                setFocusedCodingSessionId(sid);
                switchTab("coding");
              }}
              onOpenInOpenCode={openInOpenCode}
              onCloseMobileThreads={() => setMobileThreadsOpen(false)}
            />
          )}

          {activeTab === "coding" && (
            <CodingSessionPanel
              settings={settings}
              models={models}
              initialSessionId={focusedCodingSessionId}
              onOpenInOpenCode={openInOpenCode}
            />
          )}

          {EMBEDDED_TABS.has(activeTab) && (
            <div
              style={{
                flex: 1,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                gap: 12,
                padding: 24,
                textAlign: "center",
              }}
            >
              {isDesktop ? (
                <span style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--cyan)" }}>
                  MOUNTING {activeTab.toUpperCase()} SURFACE...
                </span>
              ) : (
                <div className="hud-card" style={{ maxWidth: 420 }}>
                  <div className="hud-label">
                    <span>REMOTE APP LAUNCHER</span>
                  </div>
                  <p style={{ fontSize: 13, color: "var(--text-muted)", marginTop: 0 }}>
                    On desktop, <strong>{activeTab}</strong> renders embedded directly inside the Electron HUD. On
                    mobile/browser, open it over your private Tailscale HTTPS endpoint:
                  </p>
                  <a
                    className="btn primary"
                    href={remoteAppUrl(activeTab)}
                    target="_blank"
                    rel="noreferrer"
                    style={{ textDecoration: "none" }}
                  >
                    <ExternalLink size={13} /> Open {activeTab.toUpperCase()}
                  </a>
                </div>
              )}
            </div>
          )}
        </main>

        {/* Right Telemetry Rail */}
        {(rightRailOpen || mobileRailOpen) && (
          <TelemetryRail
            className={mobileRailOpen ? "mobile-open" : ""}
            coreState={coreState}
            statusLine={statusLine}
            telemetry={telemetry}
            models={models}
            activeModelId={activeModelId}
            lastMetrics={lastMetrics}
            getAudioLevel={() => voiceRef.current?.getAudioLevel() ?? 0}
            getSpectrum={() => voiceRef.current?.getSpectrum() ?? null}
            onCoreClick={() => void voiceRef.current?.toggleListening()}
            onSelectModel={(id) => void handleSelectModel(id)}
          />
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
        <button className={`nav-btn ${activeTab === "jarvis" ? "active" : ""}`} onClick={() => switchTab("jarvis")}>
          <MessageSquare size={18} />
          <span>Comms</span>
        </button>
        <button className={`nav-btn ${activeTab === "coding" ? "active" : ""}`} onClick={() => switchTab("coding")}>
          <Code2 size={18} />
          <span>Agents</span>
        </button>
        <button
          className="nav-btn"
          onClick={() => {
            setMobileRailOpen(false);
            setMobileThreadsOpen(false);
            setActiveTab("jarvis");
            setVoiceFocus(true);
          }}
        >
          <Bot size={18} />
          <span>Voice</span>
        </button>
        <button className={`nav-btn ${mobileRailOpen ? "active" : ""}`} onClick={() => setMobileRailOpen((v) => !v)}>
          <Cpu size={18} />
          <span>GPUs</span>
        </button>
      </nav>

      {settingsOpen && (
        <SettingsModal
          settings={settings}
          models={models}
          onSave={handleSaveSettings}
          onClose={() => setSettingsOpen(false)}
        />
      )}

      {paletteOpen && (
        <CommandPalette actions={paletteActions} onClose={() => setPaletteOpen(false)} />
      )}
    </div>
  );
}
