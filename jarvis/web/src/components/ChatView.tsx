import { useEffect, useMemo, useRef, useState } from "react";
import {
  Bell,
  BellOff,
  Check,
  Code2,
  ImagePlus,
  Maximize2,
  Mic,
  MicOff,
  Plus,
  Send,
  ShieldCheck,
  ShieldOff,
  Square,
  Trash2,
  Volume2,
  VolumeX,
  X,
} from "lucide-react";
import { buildCoreSwarmNodes, JarvisCore } from "../core/JarvisCore";
import { renderSafeMarkdown } from "../utils/markdown";
import { ActiveAgentsStrip } from "./ActiveAgentsStrip";
import { ReasoningTraceCard, ToolHoloCard } from "./ToolCards";
import { VoiceFocusHud, type MicControlHandlers } from "./VoiceFocusHud";
import type {
  ChatMessage,
  ChatMode,
  CodingPermission,
  CodingSessionSummary,
  CoreState,
  GpuTelemetry,
  JarvisSettings,
  Mission,
  PeerTelemetry,
  PendingAction,
  ReasoningEffort,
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
  chatMode: ChatMode;
  confirmBeforeAction: boolean;
  pendingActions: PendingAction[];
  gpus: GpuTelemetry[];
  peers?: PeerTelemetry[];
  missions: Mission[];
  codingSessions: CodingSessionSummary[];
  codingPermissions: CodingPermission[];
  threadsOpen: boolean;
  mobileThreadsOpen: boolean;
  voiceFocus: boolean;
  draftTranscript?: string | null;
  onConsumeDraftTranscript?: () => void;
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
  onChangeChatMode: (mode: ChatMode) => void;
  onChangeReasoningEffort: (effort: ReasoningEffort) => void;
  onToggleConfirmBeforeAction: () => void;
  onApproveAction: (actionId: string) => void;
  onRejectAction: (actionId: string) => void;
  onToggleTts: () => void;
  onToggleAgentNotifyMode: () => void;
  onInspectCodingSession: (sessionId: string) => void;
  onOpenAgentsTab: () => void;
  onOpenStudio?: () => void;
  onCloseMobileThreads: () => void;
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
  chatMode,
  confirmBeforeAction,
  pendingActions,
  gpus,
  peers = [],
  missions,
  codingSessions,
  codingPermissions,
  threadsOpen,
  mobileThreadsOpen,
  voiceFocus,
  draftTranscript,
  onConsumeDraftTranscript,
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
  onChangeChatMode,
  onChangeReasoningEffort,
  onToggleConfirmBeforeAction,
  onApproveAction,
  onRejectAction,
  onToggleTts,
  onToggleAgentNotifyMode,
  onInspectCodingSession,
  onOpenAgentsTab,
  onOpenStudio,
  onCloseMobileThreads,
}: ChatViewProps) {
  const [input, setInput] = useState("");
  const [images, setImages] = useState<string[]>([]);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (draftTranscript) {
      setInput((prev) => (prev ? `${prev} ${draftTranscript}` : draftTranscript));
      onConsumeDraftTranscript?.();
    }
  }, [draftTranscript, onConsumeDraftTranscript]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, streamingContent, streamingReasoning, streamingTools.length]);

  const chatModels = useMemo(
    () => models.filter((m) => m.engine !== "sd.cpp" && m.modality !== "image" && m.modality !== "video"),
    [models],
  );
  const activeModel = useMemo(
    () => chatModels.find((m) => m.id === activeModelId) ?? null,
    [chatModels, activeModelId],
  );
  const supportsDynamicEffort = useMemo(() => {
    const low = activeModelId.toLowerCase();
    return low.includes("qwen4") && !/(?:-low|-off|-xhigh|-medium)$/.test(low);
  }, [activeModelId]);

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
  const swarmNodes = useMemo(
    () => buildCoreSwarmNodes(missions, codingSessions, peers, models, codingPermissions),
    [missions, codingSessions, peers, models, codingPermissions],
  );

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

  const micButtonHandlers: MicControlHandlers = isPtt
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
              {chatModels.map((m) => (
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
            {supportsDynamicEffort && (
              <select
                className="select desktop-only"
                style={{ width: "auto", padding: "3px 8px", fontSize: 10.5, fontFamily: "var(--font-mono)" }}
                value={settings.reasoning_effort ?? "auto"}
                onChange={(e) => onChangeReasoningEffort(e.target.value as ReasoningEffort)}
                title="Per-turn reasoning effort (zero model reload)"
              >
                <option value="auto">THINK: AUTO</option>
                <option value="high">THINK: HIGH</option>
                <option value="xhigh">THINK: XHIGH</option>
                <option value="low">THINK: LOW</option>
                <option value="off">THINK: OFF</option>
              </select>
            )}
          </div>

          <div className="chat-header-controls">
            <div className="voice-mode-group" title="Interaction Mode (Alt+P): Plan (read-only) vs Act">
              {(["plan", "act"] as ChatMode[]).map((m) => (
                <button
                  type="button"
                  key={m}
                  className={`voice-mode-btn ${chatMode === m ? "active" : ""}`}
                  onClick={() => onChangeChatMode(m)}
                >
                  {m === "plan" ? "PLAN" : "ACT"}
                </button>
              ))}
            </div>
            <button
              type="button"
              className={`btn sm ${confirmBeforeAction ? "amber" : "ghost"}`}
              onClick={onToggleConfirmBeforeAction}
              title={
                confirmBeforeAction
                  ? "Always Confirm: ON — J.A.R.V.I.S. asks for approval before executing actions (click to disable)"
                  : "Always Confirm: OFF — J.A.R.V.I.S. executes actions directly in Act mode (click to enable)"
              }
            >
              {confirmBeforeAction ? <ShieldCheck size={13} /> : <ShieldOff size={13} />}
              <span className="desktop-only" style={{ fontSize: 10 }}>
                {confirmBeforeAction ? "Confirm" : "Auto"}
              </span>
            </button>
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

        {/* Live Agents & Swarm Status Strip (only visible when agents/swarms are active) */}
        <ActiveAgentsStrip
          missions={missions}
          sessions={codingSessions}
          permissions={codingPermissions}
          models={models}
          onInspectSession={onInspectCodingSession}
          onOpenAgentsTab={onOpenAgentsTab}
        />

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
                  swarmNodes={swarmNodes}
                  size={160}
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
                      pendingActions={pendingActions}
                      onInspectCodingSession={onInspectCodingSession}
                      onOpenStudio={onOpenStudio}
                      onApproveAction={onApproveAction}
                      onRejectAction={onRejectAction}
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
                      dangerouslySetInnerHTML={{ __html: renderSafeMarkdown(msg.content) }}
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
                  {msg.meta.reasoning_effort && <span>think:{msg.meta.reasoning_effort}</span>}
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
                  pendingActions={pendingActions}
                  onInspectCodingSession={onInspectCodingSession}
                  onOpenStudio={onOpenStudio}
                  onApproveAction={onApproveAction}
                  onRejectAction={onRejectAction}
                />
              ))}
              <div className="msg-bubble">
                {streamingContent ? (
                  <div
                    className="msg-prose"
                    dangerouslySetInnerHTML={{ __html: renderSafeMarkdown(streamingContent) }}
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

        {/* Pending Action Confirmations */}
        {pendingActions.some((a) => a.status === "pending") && (
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 6,
              padding: "8px 14px",
              borderTop: "1px solid var(--border-subtle)",
              background: "rgba(245, 158, 11, 0.08)",
            }}
          >
            {pendingActions
              .filter((a) => a.status === "pending")
              .map((act) => (
                <div
                  key={act.id}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 10,
                    flexWrap: "wrap",
                    fontSize: 12.5,
                  }}
                >
                  <div>
                    <ShieldCheck
                      size={13}
                      style={{ verticalAlign: "-2px", marginRight: 6, color: "var(--amber)" }}
                    />
                    <strong>Awaiting confirmation:</strong> {act.summary}
                    <span
                      style={{
                        marginLeft: 8,
                        fontFamily: "var(--font-mono)",
                        fontSize: 10,
                        color: "var(--text-muted)",
                      }}
                    >
                      ({act.tool_name})
                    </span>
                  </div>
                  <div style={{ display: "flex", gap: 6 }}>
                    <button
                      type="button"
                      className="btn sm primary"
                      onClick={() => onApproveAction(act.id)}
                    >
                      <Check size={12} /> Approve &amp; Run
                    </button>
                    <button
                      type="button"
                      className="btn sm ghost"
                      onClick={() => onRejectAction(act.id)}
                    >
                      <X size={12} /> Cancel
                    </button>
                  </div>
                </div>
              ))}
          </div>
        )}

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
                placeholder={
                  chatMode === "plan"
                    ? "Plan mode (read-only) — brainstorm, ask J.A.R.V.I.S. to inspect code and propose a plan..."
                    : confirmBeforeAction
                      ? "Act mode (Always Confirm ON) — address J.A.R.V.I.S. or discuss ideas..."
                      : "Address J.A.R.V.I.S. — or ask to open an OpenCode session..."
                }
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

      {/* Full-Screen Voice Focus HUD */}
      {voiceFocus && (
        <VoiceFocusHud
          messages={messages}
          streamingContent={streamingContent}
          streamingTools={streamingTools}
          isStreaming={isStreaming}
          coreState={coreState}
          statusLine={statusLine}
          settings={settings}
          activeModelId={activeModelId}
          chatMode={chatMode}
          confirmBeforeAction={confirmBeforeAction}
          pendingActions={pendingActions}
          gpus={gpus}
          peers={peers}
          models={models}
          missions={missions}
          codingSessions={codingSessions}
          codingPermissions={codingPermissions}
          isPtt={isPtt}
          micButtonHandlers={micButtonHandlers}
          getAudioLevel={getAudioLevel}
          getSpectrum={getSpectrum}
          onClose={onCloseVoiceFocus}
          onNewThread={onNewThread}
          onChangeVoiceMode={onChangeVoiceMode}
          onChangeChatMode={onChangeChatMode}
          onToggleConfirmBeforeAction={onToggleConfirmBeforeAction}
          onApproveAction={onApproveAction}
          onRejectAction={onRejectAction}
          onToggleAgentNotifyMode={onToggleAgentNotifyMode}
          onInterruptSpeech={onInterruptSpeech}
          onInspectCodingSession={onInspectCodingSession}
          onOpenAgentsTab={onOpenAgentsTab}
        />
      )}
    </div>
  );
}
