import { useEffect, useMemo, useRef, useState } from "react";
import { marked } from "marked";
import {
  Bell,
  BellOff,
  ChevronDown,
  ChevronRight,
  Code2,
  ImagePlus,
  Maximize2,
  Mic,
  MicOff,
  Plus,
  Send,
  Square,
  Trash2,
  Volume2,
  VolumeX,
  Wrench,
  X,
} from "lucide-react";
import { JarvisCore } from "../core/JarvisCore";
import type {
  ChatMessage,
  CoreState,
  GpuTelemetry,
  JarvisSettings,
  RegistryModel,
  Thread,
  ToolCallRecord,
  VoiceMode,
} from "../types";

interface ChatViewProps {
  threads: Thread[];
  activeThreadId: string | null;
  messages: ChatMessage[];
  streamingReasoning: string;
  streamingContent: string;
  streamingTools: ToolCallRecord[];
  isStreaming: boolean;
  coreState: CoreState;
  statusLine: string;
  settings: JarvisSettings;
  models: RegistryModel[];
  activeModelId: string;
  gpus: GpuTelemetry[];
  threadsOpen: boolean;
  mobileThreadsOpen: boolean;
  voiceFocus: boolean;
  getAudioLevel: () => number;
  getSpectrum: () => Uint8Array | null;
  onOpenVoiceFocus: () => void;
  onCloseVoiceFocus: () => void;
  onSelectThread: (id: string) => void;
  onNewThread: () => void;
  onDeleteThread: (id: string) => void;
  onSelectModel: (id: string) => void;
  onSend: (text: string, images: string[]) => void;
  onAbortStream: () => void;
  onStartMic: () => void;
  onStopMic: () => void;
  onToggleMic: () => void;
  onInterruptSpeech: () => void;
  onChangeVoiceMode: (mode: VoiceMode) => void;
  onToggleTts: () => void;
  onToggleAgentNotifyMode: () => void;
  onInspectCodingSession: (sessionId: string) => void;
  onCloseMobileThreads: () => void;
}

marked.setOptions({ breaks: true, gfm: true });

function renderMarkdown(md: string): string {
  return marked.parse(md || "", { async: false }) as string;
}

function ReasoningTraceCard({
  reasoning,
  live = false,
}: {
  reasoning: string;
  live?: boolean;
}) {
  const [open, setOpen] = useState(live);

  return (
    <div className="reasoning-trace">
      <button
        type="button"
        className="hud-dropdown-trigger amber"
        onClick={() => setOpen((v) => !v)}
      >
        {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
        <span>{live ? "NEURAL TRACE · LIVE" : `NEURAL TRACE (${reasoning.length} chars)`}</span>
      </button>
      {open && <div className="reasoning-body">{reasoning}</div>}
    </div>
  );
}

function ToolHoloCard({
  tool,
  onInspectCodingSession,
}: {
  tool: ToolCallRecord;
  onInspectCodingSession: (id: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const isCoding = tool.name.includes("coding_session");
  const res = tool.result || {};
  const sessionId = typeof res.session_id === "string" ? res.session_id : null;
  const argKeys = Object.keys(tool.arguments || {});

  return (
    <div className={`tool-holo-card ${isCoding ? "coding" : ""}`}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
        <span style={{ display: "flex", alignItems: "center", gap: 6, fontFamily: "var(--font-mono)", fontSize: 11, color: isCoding ? "var(--amber)" : "var(--cyan)" }}>
          {isCoding ? <Code2 size={13} /> : <Wrench size={12} />}
          {tool.name}
        </span>
        <span className={`pill ${tool.pending ? "amber" : res.error ? "crimson" : "emerald"}`}>
          {tool.pending ? "executing" : res.error ? "error" : "complete"}
        </span>
      </div>

      {sessionId && (
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: 8, paddingTop: 2 }}>
          <div style={{ fontSize: 13 }}>
            <strong>{String(res.title || sessionId)}</strong>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: 10.5, color: "var(--text-muted)" }}>
              {String(res.project_dir || "")} · {String(res.model_id || "")}
            </div>
          </div>
          <button type="button" className="btn sm amber" onClick={() => onInspectCodingSession(sessionId)}>
            Open in Agents
          </button>
        </div>
      )}

      {!sessionId && (
        <div>
          <button
            type="button"
            className="hud-dropdown-trigger"
            onClick={() => setOpen((v) => !v)}
          >
            {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            <span>
              Payload &amp; output ({argKeys.length > 0 ? argKeys.join(", ") : "no args"})
            </span>
          </button>
          {open && (
            <pre className="tool-holo-pre">
              {JSON.stringify({ args: tool.arguments, result: tool.result ?? "(pending)" }, null, 2)}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}

export function ChatView({
  threads,
  activeThreadId,
  messages,
  streamingReasoning,
  streamingContent,
  streamingTools,
  isStreaming,
  coreState,
  statusLine,
  settings,
  models,
  activeModelId,
  gpus,
  threadsOpen,
  mobileThreadsOpen,
  voiceFocus,
  getAudioLevel,
  getSpectrum,
  onOpenVoiceFocus,
  onCloseVoiceFocus,
  onSelectThread,
  onNewThread,
  onDeleteThread,
  onSelectModel,
  onSend,
  onAbortStream,
  onStartMic,
  onStopMic,
  onToggleMic,
  onInterruptSpeech,
  onChangeVoiceMode,
  onToggleTts,
  onToggleAgentNotifyMode,
  onInspectCodingSession,
  onCloseMobileThreads,
}: ChatViewProps) {
  const [input, setInput] = useState("");
  const [images, setImages] = useState<string[]>([]);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const voiceFeedBottomRef = useRef<HTMLDivElement | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, streamingContent, streamingReasoning, streamingTools.length]);

  useEffect(() => {
    if (voiceFocus) {
      voiceFeedBottomRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [voiceFocus, messages.length, streamingContent, streamingTools.length]);

  const activeModel = useMemo(
    () => models.find((m) => m.id === activeModelId) ?? null,
    [models, activeModelId],
  );

  const handleSubmit = () => {
    const trimmed = input.trim();
    if (!trimmed && images.length === 0) return;
    onSend(trimmed, images);
    setInput("");
    setImages([]);
  };

  const handleFiles = (files: FileList | null) => {
    if (!files) return;
    Array.from(files).forEach((file) => {
      if (!file.type.startsWith("image/")) return;
      const reader = new FileReader();
      reader.onload = () => {
        if (typeof reader.result === "string") {
          setImages((prev) => [...prev, reader.result as string]);
        }
      };
      reader.readAsDataURL(file);
    });
  };

  const isPtt = settings.voice_mode === "ptt";

  // Hold Space for Push-to-Talk while inside Voice Focus Mode
  useEffect(() => {
    if (!voiceFocus || !isPtt) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.code === "Space" && !e.repeat) {
        e.preventDefault();
        onStartMic();
      }
    };
    const onKeyUp = (e: KeyboardEvent) => {
      if (e.code === "Space") {
        e.preventDefault();
        onStopMic();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [voiceFocus, isPtt, onStartMic, onStopMic]);

  const micButtonHandlers = isPtt
    ? {
        onPointerDown: (e: React.PointerEvent<HTMLElement>) => {
          e.preventDefault();
          try {
            e.currentTarget.setPointerCapture(e.pointerId);
          } catch {
            /* ignore if pointer capture is unavailable */
          }
          onStartMic();
        },
        onPointerUp: (e: React.PointerEvent<HTMLElement>) => {
          try {
            if (e.currentTarget.hasPointerCapture(e.pointerId)) {
              e.currentTarget.releasePointerCapture(e.pointerId);
            }
          } catch {
            /* ignore */
          }
          onStopMic();
        },
        onPointerCancel: () => onStopMic(),
      }
    : {
        onClick: onToggleMic,
      };

  const recentVoiceMessages = useMemo(() => messages.slice(-6), [messages]);

  return (
    <div className="chat-layout">
      {/* Left Thread History (collapsible on desktop via Menu icon, drawer on mobile) */}
      {(threadsOpen || mobileThreadsOpen) && (
      <div className={`thread-sidebar ${mobileThreadsOpen ? "mobile-open" : ""}`}>
        <div style={{ display: "flex", gap: 6 }}>
          <button className="btn primary" style={{ flex: 1 }} onClick={onNewThread}>
            <Plus size={13} /> New Comms
          </button>
          {mobileThreadsOpen && (
            <button className="btn ghost sm" onClick={onCloseMobileThreads}>
              <X size={14} />
            </button>
          )}
        </div>
        <div className="hud-label" style={{ marginTop: 4, marginBottom: 2 }}>
          <span>SESSIONS ({threads.length})</span>
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 3 }}>
          {threads.map((t) => (
            <div
              key={t.id}
              className={`thread-item ${t.id === activeThreadId ? "active" : ""}`}
              onClick={() => {
                onSelectThread(t.id);
                onCloseMobileThreads();
              }}
            >
              <span className="thread-title">{t.title}</span>
              <button
                type="button"
                className="btn ghost sm"
                style={{ padding: "4px 6px", flexShrink: 0 }}
                onClick={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  onDeleteThread(t.id);
                }}
                title="Delete thread"
              >
                <Trash2 size={12} />
              </button>
            </div>
          ))}
        </div>
      </div>
      )}

      {/* Main Conversation Stream */}
      <div className="chat-main">
        <div className="chat-header">
          <div className="chat-header-model">
            <select
              className="select chat-model-select"
              value={activeModelId}
              onChange={(e) => onSelectModel(e.target.value)}
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  [{m.device}] {m.id}
                </option>
              ))}
            </select>
            {activeModel?.device === "ALL" && (
              <span className="pill crimson desktop-only">DUAL-CARD · EVICTS SYCL0+1</span>
            )}
            {activeModel && activeModel.device !== "ALL" && (
              <span className="pill muted desktop-only">
                {activeModel.device} · {(activeModel.slot_context / 1024).toFixed(0)}k CTX
              </span>
            )}
          </div>

          <div className="chat-header-controls">
            <div className="voice-mode-group" title="Voice Input Mode">
              {(["ptt", "toggle"] as VoiceMode[]).map((m) => (
                <button
                  key={m}
                  className={`voice-mode-btn ${settings.voice_mode === m ? "active" : ""}`}
                  onClick={() => onChangeVoiceMode(m)}
                >
                  {m === "ptt" ? "PTT" : "TOGGLE"}
                </button>
              ))}
            </div>
            <button
              type="button"
              className={`btn sm ${settings.agent_notify_mode === "quiet" ? "ghost" : "amber"}`}
              onClick={onToggleAgentNotifyMode}
              title={
                settings.agent_notify_mode === "quiet"
                  ? "Coding Agent Alerts: QUIET (chat & toast only — click for Vocal)"
                  : "Coding Agent Alerts: VOCAL (J.A.R.V.I.S. speaks debriefs aloud — click for Quiet)"
              }
            >
              {settings.agent_notify_mode === "quiet" ? <BellOff size={13} /> : <Bell size={13} />}
              <span className="desktop-only" style={{ fontSize: 10 }}>
                {settings.agent_notify_mode === "quiet" ? "Quiet" : "Vocal"}
              </span>
            </button>
            <button
              type="button"
              className={`btn sm ${settings.tts_enabled ? "" : "ghost"}`}
              onClick={onToggleTts}
              title={settings.tts_enabled ? "Mute J.A.R.V.I.S. voice" : "Unmute J.A.R.V.I.S. voice"}
            >
              {settings.tts_enabled ? <Volume2 size={14} /> : <VolumeX size={14} />}
            </button>
            <button
              type="button"
              className="btn sm primary"
              onClick={onOpenVoiceFocus}
              title="Toggle full-screen J.A.R.V.I.S. Voice HUD (Alt+V)"
            >
              <Maximize2 size={13} /> <span className="voice-hud-label">Voice HUD</span>
            </button>
          </div>
        </div>

        {/* Messages */}
        <div className="chat-messages">
          {messages.length === 0 && !isStreaming && (
            <div style={{ margin: "auto", textAlign: "center", maxWidth: 500, padding: "24px 12px" }}>
              <div style={{ display: "flex", justifyContent: "center", marginBottom: 10 }}>
                <JarvisCore
                  state={coreState}
                  getAudioLevel={getAudioLevel}
                  getSpectrum={getSpectrum}
                  gpus={gpus}
                  size={150}
                  {...micButtonHandlers}
                />
              </div>
              <div style={{ fontFamily: "var(--font-mono)", letterSpacing: "0.18em", fontSize: 13, color: "var(--cyan)" }}>
                J.A.R.V.I.S. ONLINE
              </div>
              <p style={{ color: "var(--text-muted)", fontSize: 13, marginTop: 8 }}>
                Running locally on <strong>{activeModelId}</strong>. Press <code>Super+Space</code>, click the
                core, or type below. Ask me to research, inspect hardware, or open a live OpenCode coding session
                on <code>SYCL1</code>.
              </p>
            </div>
          )}

          {messages.map((msg) => (
            <div key={msg.id} className={`msg-row ${msg.role}`}>
              {msg.reasoning && <ReasoningTraceCard reasoning={msg.reasoning} />}

              {msg.tool_calls && msg.tool_calls.length > 0 && (
                <div style={{ display: "flex", flexDirection: "column", gap: 6, width: "100%" }}>
                  {msg.tool_calls.map((tc) => (
                    <ToolHoloCard
                      key={tc.id}
                      tool={tc}
                      onInspectCodingSession={onInspectCodingSession}
                    />
                  ))}
                </div>
              )}

              {msg.images && msg.images.length > 0 && (
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  {msg.images.map((src, idx) => (
                    <img
                      key={idx}
                      src={src}
                      alt="attachment"
                      style={{ maxHeight: 160, borderRadius: 8, border: "1px solid var(--border-subtle)" }}
                    />
                  ))}
                </div>
              )}

              {msg.content && (
                <div className="msg-bubble">
                  {msg.role === "assistant" ? (
                    <div
                      className="msg-prose"
                      dangerouslySetInnerHTML={{ __html: renderMarkdown(msg.content) }}
                    />
                  ) : (
                    <div style={{ whiteSpace: "pre-wrap" }}>{msg.content}</div>
                  )}
                </div>
              )}

              {msg.role === "assistant" && msg.meta?.proactive && msg.meta?.session_id && (
                <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  <span className={`pill ${msg.meta.kind === "coding_permission" ? "crimson" : "amber"}`}>
                    {msg.meta.kind === "coding_permission" ? "AGENT APPROVAL NEEDED" : "AGENT DEBRIEF"}
                    {msg.meta.project ? ` · ${msg.meta.project}` : ""}
                  </span>
                  <button
                    type="button"
                    className="btn sm amber"
                    onClick={() => onInspectCodingSession(String(msg.meta.session_id))}
                  >
                    <Code2 size={12} /> Open in Agents
                  </button>
                </div>
              )}

              {msg.role === "assistant" && msg.meta && (msg.meta.tokens_per_sec || msg.meta.elapsed_s) && (
                <div style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--text-dim)", display: "flex", gap: 10 }}>
                  <span>{msg.meta.model_id}</span>
                  {msg.meta.tokens_per_sec && <span>{msg.meta.tokens_per_sec} t/s</span>}
                  {msg.meta.elapsed_s && <span>{msg.meta.elapsed_s}s</span>}
                </div>
              )}
            </div>
          ))}

          {/* Active Streaming Turn */}
          {isStreaming && (
            <div className="msg-row assistant">
              {streamingReasoning && <ReasoningTraceCard reasoning={streamingReasoning} live />}
              {streamingTools.map((tc) => (
                <ToolHoloCard
                  key={tc.id}
                  tool={tc}
                  onInspectCodingSession={onInspectCodingSession}
                />
              ))}
              <div className="msg-bubble">
                {streamingContent ? (
                  <div
                    className="msg-prose"
                    dangerouslySetInnerHTML={{ __html: renderMarkdown(streamingContent) }}
                  />
                ) : (
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--amber)" }}>
                    {statusLine || "Processing..."}
                  </span>
                )}
              </div>
            </div>
          )}

          <div ref={bottomRef} />
        </div>

        {/* Composer */}
        <div className="composer-wrap">
          <div className="composer-box">
            {images.length > 0 && (
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                {images.map((src, i) => (
                  <div key={i} style={{ position: "relative" }}>
                    <img
                      src={src}
                      alt="upload"
                      style={{ height: 56, borderRadius: 6, border: "1px solid var(--border-bright)" }}
                    />
                    <button
                      className="btn danger sm"
                      style={{ position: "absolute", top: -6, right: -6, padding: "1px 4px" }}
                      onClick={() => setImages((prev) => prev.filter((_, idx) => idx !== i))}
                    >
                      <X size={10} />
                    </button>
                  </div>
                ))}
              </div>
            )}

            <div className="composer-row">
              <input
                ref={fileRef}
                type="file"
                accept="image/*"
                multiple
                style={{ display: "none" }}
                onChange={(e) => handleFiles(e.target.files)}
              />
              <button
                className="btn ghost sm"
                onClick={() => fileRef.current?.click()}
                title={activeModel?.vision ? "Attach image" : "Attach image (select a vision model)"}
              >
                <ImagePlus size={16} />
              </button>

              <textarea
                className="composer-input"
                rows={1}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onPaste={(e) => handleFiles(e.clipboardData.files)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    handleSubmit();
                  }
                }}
                placeholder="Address J.A.R.V.I.S. — or ask to open an OpenCode session..."
              />

              <button
                className={`btn sm ${coreState === "listening" ? "danger" : ""}`}
                {...micButtonHandlers}
                title={isPtt ? "Hold to talk (Push-to-Talk)" : "Click to start/stop recording (Toggle)"}
              >
                {coreState === "listening" ? <MicOff size={15} /> : <Mic size={15} />}
              </button>

              {coreState === "speaking" && (
                <button className="btn sm amber" onClick={onInterruptSpeech} title="Stop speaking">
                  Mute
                </button>
              )}

              {isStreaming ? (
                <button className="btn sm danger" onClick={onAbortStream} title="Stop generation">
                  <Square size={14} />
                </button>
              ) : (
                <button
                  className="btn sm primary"
                  onClick={handleSubmit}
                  disabled={!input.trim() && images.length === 0}
                >
                  <Send size={14} />
                </button>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Full-Screen Voice Focus HUD (Recent conversation feed + reactive core) */}
      {voiceFocus && (
        <div className="voice-focus-overlay">
          <div className="voice-focus-top">
            <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
              <span className="pill">{coreState.toUpperCase()} · {settings.voice_mode.toUpperCase()}</span>
              <span className="pill muted desktop-only">JARVIS: {activeModelId}</span>
              <span className="pill amber desktop-only">AGENT: {settings.default_coding_model}</span>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <button
                type="button"
                className={`btn sm ${settings.agent_notify_mode === "quiet" ? "ghost" : "amber"}`}
                onClick={onToggleAgentNotifyMode}
                title="Toggle Vocal vs Quiet coding-agent completion alerts"
              >
                {settings.agent_notify_mode === "quiet" ? <BellOff size={13} /> : <Bell size={13} />}
                {settings.agent_notify_mode === "quiet" ? "Alerts: Quiet" : "Alerts: Vocal"}
              </button>
              <button
                type="button"
                className="btn sm"
                onClick={onCloseVoiceFocus}
                title="Exit Voice HUD (Alt+V or Esc)"
              >
                <X size={14} /> Exit Voice HUD
              </button>
            </div>
          </div>

          <div className="voice-focus-body">
            <div className="voice-focus-core-col">
              <JarvisCore
                state={coreState}
                getAudioLevel={getAudioLevel}
                getSpectrum={getSpectrum}
                gpus={gpus}
                size={Math.min(230, Math.round(window.innerWidth * 0.52))}
                {...micButtonHandlers}
              />
              <div
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: 11,
                  color: "var(--cyan)",
                  letterSpacing: "0.14em",
                  marginTop: 8,
                }}
              >
                {statusLine ||
                  (coreState === "listening"
                    ? isPtt
                      ? "LISTENING — RELEASE TO SEND"
                      : "LISTENING — TAP TO SEND"
                    : coreState === "speaking"
                      ? "SPEAKING — HOLD OR TAP TO INTERRUPT"
                      : isPtt
                        ? "HOLD SPEAK BUTTON OR SPACE TO TALK"
                        : "TAP SPEAK BUTTON OR CORE TO TALK")}
              </div>
            </div>

            <div className="voice-feed">
              {recentVoiceMessages.length === 0 && !isStreaming && (
                <div style={{ color: "var(--text-dim)", fontSize: 13, margin: "auto", padding: 16 }}>
                  Recent exchanges with J.A.R.V.I.S. will appear here.
                </div>
              )}
              {recentVoiceMessages.map((m, idx) => {
                const age = recentVoiceMessages.length - 1 - idx;
                const opacity = age === 0 ? 1 : age === 1 ? 0.88 : age === 2 ? 0.72 : 0.56;
                return (
                  <div key={m.id} className={`voice-turn ${m.role}`} style={{ opacity }}>
                    <div className="voice-turn-role">
                      {m.role === "user" ? "YOU" : "J.A.R.V.I.S."}
                    </div>
                    {m.tool_calls && m.tool_calls.length > 0 && (
                      <div style={{ display: "flex", flexDirection: "column", gap: 6, marginBottom: 6 }}>
                        {m.tool_calls.map((tc) => (
                          <ToolHoloCard
                            key={tc.id}
                            tool={tc}
                            onInspectCodingSession={(sid) => {
                              onCloseVoiceFocus();
                              onInspectCodingSession(sid);
                            }}
                          />
                        ))}
                      </div>
                    )}
                    {m.content && (
                      <div className="voice-turn-text">
                        {m.role === "assistant" ? (
                          <div
                            className="msg-prose"
                            dangerouslySetInnerHTML={{ __html: renderMarkdown(m.content) }}
                          />
                        ) : (
                          m.content
                        )}
                      </div>
                    )}
                  </div>
                );
              })}

              {isStreaming && (
                <div className="voice-turn assistant">
                  <div className="voice-turn-role">J.A.R.V.I.S. · LIVE</div>
                  {streamingTools.map((tc) => (
                    <ToolHoloCard
                      key={tc.id}
                      tool={tc}
                      onInspectCodingSession={(sid) => {
                        onCloseVoiceFocus();
                        onInspectCodingSession(sid);
                      }}
                    />
                  ))}
                  <div className="voice-turn-text">
                    {streamingContent ? (
                      <div
                        className="msg-prose"
                        dangerouslySetInnerHTML={{ __html: renderMarkdown(streamingContent) }}
                      />
                    ) : (
                      <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--amber)" }}>
                        {statusLine || "Thinking..."}
                      </span>
                    )}
                  </div>
                </div>
              )}
              <div ref={voiceFeedBottomRef} />
            </div>
          </div>

          <div className="voice-focus-controls">
            <button type="button" className="btn sm ghost" onClick={onNewThread} title="Start a fresh session">
              <Plus size={14} /> New
            </button>
            <div className="voice-mode-group">
              {(["ptt", "toggle"] as VoiceMode[]).map((m) => (
                <button
                  type="button"
                  key={m}
                  className={`voice-mode-btn ${settings.voice_mode === m ? "active" : ""}`}
                  style={{ padding: "8px 14px", fontSize: 11 }}
                  onClick={() => onChangeVoiceMode(m)}
                >
                  {m === "ptt" ? "Push-to-Talk" : "Toggle"}
                </button>
              ))}
            </div>
            {coreState === "speaking" && (
              <button type="button" className="btn sm amber" onClick={onInterruptSpeech}>
                Stop Audio
              </button>
            )}
            <button
              type="button"
              className={`btn ${coreState === "listening" ? "danger" : "primary"}`}
              style={{ padding: "10px 22px", borderRadius: 999, touchAction: "none", userSelect: "none" }}
              {...micButtonHandlers}
            >
              {coreState === "listening" ? <MicOff size={18} /> : <Mic size={18} />}
              {coreState === "listening" ? (isPtt ? "Release" : "Stop") : isPtt ? "Hold to Speak" : "Speak"}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
