import { useEffect, useMemo, useRef, useState } from "react";
import { marked } from "marked";
import {
  Code2,
  ExternalLink,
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
  onInspectCodingSession: (sessionId: string) => void;
  onOpenInOpenCode: (localUrl: string, tailscaleUrl: string) => void;
  onCloseMobileThreads: () => void;
}

marked.setOptions({ breaks: true, gfm: true });

function renderMarkdown(md: string): string {
  return marked.parse(md || "", { async: false }) as string;
}

function ToolHoloCard({
  tool,
  onInspectCodingSession,
  onOpenInOpenCode,
}: {
  tool: ToolCallRecord;
  onInspectCodingSession: (id: string) => void;
  onOpenInOpenCode: (localUrl: string, tailscaleUrl: string) => void;
}) {
  const isCoding = tool.name.includes("coding_session");
  const res = tool.result || {};
  const sessionId = typeof res.session_id === "string" ? res.session_id : null;
  const localUrl = typeof res.local_url === "string" ? res.local_url : "";
  const tailscaleUrl = typeof res.tailscale_url === "string" ? res.tailscale_url : "";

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
          <div style={{ fontSize: 12 }}>
            <strong>{String(res.title || sessionId)}</strong>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--text-muted)" }}>
              {String(res.project_dir || "")} · {String(res.model_id || "")}
            </div>
          </div>
          <div style={{ display: "flex", gap: 6 }}>
            <button className="btn sm amber" onClick={() => onInspectCodingSession(sessionId)}>
              Monitor / Control
            </button>
            {localUrl && window.jarvisDesktop && (
              <button className="btn sm primary" onClick={() => onOpenInOpenCode(localUrl, tailscaleUrl)}>
                <ExternalLink size={11} /> OpenCode IDE
              </button>
            )}
          </div>
        </div>
      )}

      {!sessionId && (
        <details style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--text-muted)" }}>
          <summary style={{ cursor: "pointer" }}>
            Payload &amp; output ({Object.keys(tool.arguments || {}).join(", ") || "no args"})
          </summary>
          <pre style={{ margin: "6px 0 0", maxHeight: 160, overflow: "auto", whiteSpace: "pre-wrap" }}>
            {JSON.stringify({ args: tool.arguments, result: tool.result }, null, 2)}
          </pre>
        </details>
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
  onInspectCodingSession,
  onOpenInOpenCode,
  onCloseMobileThreads,
}: ChatViewProps) {
  const [input, setInput] = useState("");
  const [images, setImages] = useState<string[]>([]);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, streamingContent, streamingReasoning, streamingTools.length]);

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
        onPointerDown: (e: React.PointerEvent) => {
          e.preventDefault();
          onStartMic();
        },
        onPointerUp: () => onStopMic(),
        onPointerLeave: () => {
          if (coreState === "listening") onStopMic();
        },
        onPointerCancel: () => onStopMic(),
      }
    : {
        onClick: onToggleMic,
      };

  return (
    <div className="chat-layout">
      {/* Left Thread History */}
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
              title="Open full-screen J.A.R.V.I.S. Voice Focus Mode"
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
                  onClick={onToggleMic}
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
              {msg.reasoning && (
                <details className="reasoning-trace">
                  <summary>NEURAL TRACE ({msg.reasoning.length} chars)</summary>
                  <div className="reasoning-body">{msg.reasoning}</div>
                </details>
              )}

              {msg.tool_calls && msg.tool_calls.length > 0 && (
                <div style={{ display: "flex", flexDirection: "column", gap: 6, width: "100%" }}>
                  {msg.tool_calls.map((tc) => (
                    <ToolHoloCard
                      key={tc.id}
                      tool={tc}
                      onInspectCodingSession={onInspectCodingSession}
                      onOpenInOpenCode={onOpenInOpenCode}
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
              {streamingReasoning && (
                <details className="reasoning-trace" open>
                  <summary>NEURAL TRACE · LIVE</summary>
                  <div className="reasoning-body">{streamingReasoning}</div>
                </details>
              )}
              {streamingTools.map((tc) => (
                <ToolHoloCard
                  key={tc.id}
                  tool={tc}
                  onInspectCodingSession={onInspectCodingSession}
                  onOpenInOpenCode={onOpenInOpenCode}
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

      {/* Full-Screen Voice Focus HUD (Fixed viewport overlay — desktop + phone) */}
      {voiceFocus && (
        <div className="voice-focus-overlay">
          <div style={{ width: "100%", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span className="pill">{coreState.toUpperCase()} · {settings.voice_mode.toUpperCase()}</span>
            <button type="button" className="btn sm" onClick={onCloseVoiceFocus}>
              <X size={14} /> Exit Voice HUD
            </button>
          </div>

          <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 14, maxWidth: 680, width: "100%" }}>
            <JarvisCore
              state={coreState}
              getAudioLevel={getAudioLevel}
              getSpectrum={getSpectrum}
              gpus={gpus}
              size={Math.min(250, Math.round(window.innerWidth * 0.58))}
              onClick={isPtt ? undefined : onToggleMic}
            />
            <div style={{ fontFamily: "var(--font-mono)", fontSize: 12, color: "var(--cyan)", letterSpacing: "0.14em" }}>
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
            <div style={{ fontSize: 16, lineHeight: 1.5, color: "var(--text-main)", maxHeight: 160, overflowY: "auto" }}>
              {streamingContent || messages[messages.length - 1]?.content || ""}
            </div>
          </div>

          <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
            <div className="voice-mode-group">
              {(["ptt", "toggle"] as VoiceMode[]).map((m) => (
                <button
                  key={m}
                  className={`voice-mode-btn ${settings.voice_mode === m ? "active" : ""}`}
                  style={{ padding: "8px 14px", fontSize: 11 }}
                  onClick={() => onChangeVoiceMode(m)}
                >
                  {m === "ptt" ? "Push-to-Talk" : "Toggle"}
                </button>
              ))}
            </div>
            <button
              className={`btn ${coreState === "listening" ? "danger" : "primary"}`}
              style={{ padding: "10px 20px", borderRadius: 999, touchAction: "none", userSelect: "none" }}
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
