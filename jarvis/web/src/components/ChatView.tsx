import type { ChatMetrics, CoordinatorTurn, LiveTurnSnapshot } from "../types";
import { TurnActivity, TurnTimelineToggle, type TurnPhase } from "./TurnActivity";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useMediaQuery } from "../hooks/useMediaQuery";
import {
  ChevronDown,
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
  AlertTriangle,
  ArrowDown,
  Loader2,
  RotateCcw,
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
  /** The last turn's context use and speed, shown under the composer. */
  lastMetrics?: Partial<ChatMetrics> | null;
  /** What the current turn is doing (queued, loading, reading, thinking, tool...). */
  turnPhase?: TurnPhase | null;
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
  /** Background coordinator turns queued or running. */
  coordinatorTurns?: CoordinatorTurn[];
  /** Re-run the last user message after a stopped or failed turn. */
  onRetry?: () => void;
  /** A turn is running on the server for this thread, but not streaming to this device. */
  backgroundTurn?: boolean;
  /** Its progress so far, broadcast by the server. */
  liveTurn?: LiveTurnSnapshot;
  /** Ask him to actually make the tool call he announced. */
  onDoAnnouncedAction?: () => void;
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
  /** Approve and stop asking for this tool. */
  onAlwaysAllowAction?: (actionId: string, toolName: string) => void;
  onToggleTts: () => void;
  onToggleAgentNotifyMode: () => void;
  onInspectCodingSession: (sessionId: string) => void;
  onOpenAgentsTab: () => void;
  onOpenStudio?: () => void;
  /** Telemetry push time, for the voice HUD's machines. */
  telemetryTs?: number;
  /** Open Systems → Machines at one machine (from the voice HUD). */
  onOpenMachine?: (key: string) => void;
  onCloseMobileThreads: () => void;
}

export function ChatView({
  threads,
  lastMetrics = null,
  activeThreadId,
  messages,
  streamingReasoning,
  streamingContent,
  streamingTools,
  isStreaming,
  coreState,
  statusLine,
  turnPhase = null,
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
  coordinatorTurns = [],
  onRetry,
  backgroundTurn = false,
  liveTurn,
  onDoAnnouncedAction,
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
  onAlwaysAllowAction,
  onToggleTts,
  onToggleAgentNotifyMode,
  onInspectCodingSession,
  onOpenAgentsTab,
  onOpenStudio,
  telemetryTs,
  onOpenMachine,
  onCloseMobileThreads,
}: ChatViewProps) {
  const [input, setInput] = useState("");
  const [images, setImages] = useState<string[]>([]);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  // Phone layout (narrow) and touch keyboards (coarse pointer) are separate questions:
  // a narrow desktop window should still send on Enter.
  const narrow = useMediaQuery("(max-width: 900px)");
  const touchFirst = useMediaQuery("(pointer: coarse)");
  const [optionsOpen, setOptionsOpen] = useState(false);
  const [otherApprovalsOpen, setOtherApprovalsOpen] = useState(false);

  // Grow the message box with its text, up to about a third of the visible screen
  // (the on-screen keyboard excluded), then scroll. Shrinks back when it empties.
  useLayoutEffect(() => {
    const el = inputRef.current;
    if (!el) return;
    el.style.height = "auto";
    const viewport = window.visualViewport?.height ?? window.innerHeight;
    const cap = Math.max(80, viewport * (narrow ? 0.35 : 0.4));
    el.style.height = `${Math.min(el.scrollHeight, cap)}px`;
    el.style.overflowY = el.scrollHeight > cap ? "auto" : "hidden";
  }, [input, narrow]);

  useEffect(() => {
    if (draftTranscript) {
      setInput((prev) => (prev ? `${prev} ${draftTranscript}` : draftTranscript));
      onConsumeDraftTranscript?.();
    }
  }, [draftTranscript, onConsumeDraftTranscript]);

  // Follow new output only while you're at the bottom: scrolling up to read stays put.
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const followRef = useRef(true);
  const [showJump, setShowJump] = useState(false);
  const scrollToBottom = () => {
    const el = scrollRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
      lastScrollTopRef.current = el.scrollTop;
    }
    followRef.current = true;
    setShowJump(false);
  };
  const lastScrollTopRef = useRef(0);
  const touchingRef = useRef(false);
  const onMessagesScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const movedUp = el.scrollTop < lastScrollTopRef.current - 2;
    lastScrollTopRef.current = el.scrollTop;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
    // Any move up means you're reading: stop following until you're back at the bottom.
    followRef.current = movedUp ? false : atBottom || followRef.current && !touchingRef.current;
    if (atBottom && !touchingRef.current) followRef.current = true;
    setShowJump(!followRef.current);
  };
  const lastMessage = messages[messages.length - 1];
  useEffect(() => {
    // Your own new message, or another session: go to the bottom.
    scrollToBottom();
  }, [activeThreadId, lastMessage?.role === "user" ? lastMessage.id : null]);
  useEffect(() => {
    if (followRef.current && !touchingRef.current) {
      const el = scrollRef.current;
      if (el) {
        el.scrollTop = el.scrollHeight;
        lastScrollTopRef.current = el.scrollTop;
      }
    }
  }, [
    messages.length,
    streamingContent,
    streamingReasoning,
    streamingTools.length,
    turnPhase?.message,
    liveTurn?.content,
    liveTurn?.tools.length,
  ]);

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
    return (low.includes("qwen4") || low.includes("flash-next")) && !/(?:-low|-off|-xhigh|-medium)$/.test(low);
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

  const [dismissedNudges, setDismissedNudges] = useState<string[]>([]);
  const waiting = pendingActions.filter((a) => a.status === "pending");
  const currentPending = waiting.filter((a) => !a.thread_id || a.thread_id === activeThreadId);
  const otherPending = waiting.filter((a) => a.thread_id && a.thread_id !== activeThreadId);
  const pendingByThread = new Map<string, number>();
  for (const a of waiting) {
    if (a.thread_id) pendingByThread.set(a.thread_id, (pendingByThread.get(a.thread_id) ?? 0) + 1);
  }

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
              {(pendingByThread.get(t.id) ?? 0) > 0 && (
                <span
                  className="thread-approval-badge"
                  title={`${pendingByThread.get(t.id)} action(s) waiting for your approval`}
                >
                  <ShieldCheck size={10} /> {pendingByThread.get(t.id)}
                </span>
              )}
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
                  {narrow ? m.id : `[${m.device}] ${m.id}`}
                </option>
              ))}
            </select>
            {activeModel?.device === "ALL" && (
              <span className="pill crimson desktop-only">DUAL-CARD · EVICTS SYCL0+1</span>
            )}
          </div>

          <div className="chat-header-controls">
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
              className="btn sm ghost mobile-only"
              onClick={onOpenVoiceFocus}
              title="Expand Voice HUD (Alt+V)"
            >
              <Maximize2 size={14} />
            </button>
          </div>
        </div>

        {/* Live Agents & Swarm Status Strip (only visible when agents/swarms are active) */}
        <ActiveAgentsStrip
          missions={missions}
          sessions={codingSessions}
          permissions={codingPermissions}
          coordinatorTurns={coordinatorTurns}
          models={models}
          collapsible
          onInspectSession={onInspectCodingSession}
          onOpenAgentsTab={onOpenAgentsTab}
        />

        {/* Messages */}
        <div
          className="chat-messages"
          ref={scrollRef}
          onScroll={onMessagesScroll}
          onWheel={(e) => {
            if (e.deltaY < 0) {
              followRef.current = false;
              setShowJump(true);
            }
          }}
          onTouchStart={() => {
            touchingRef.current = true;
          }}
          onTouchEnd={() => {
            touchingRef.current = false;
            onMessagesScroll();
          }}
        >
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

          {messages.map((msg, idx) =>
            msg.meta?.kind === "action_followup" ? (
              <div key={msg.id} className="msg-row assistant">
                <details className="action-followup">
                  <summary>
                    <AlertTriangle size={12} />
                    Told J.A.R.V.I.S. the approved action failed, so he can fix it or explain.
                  </summary>
                  <pre>{msg.content}</pre>
                </details>
              </div>
            ) : (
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

              {msg.meta?.stop_reason && idx < messages.length - 1 && (
                <div className="turn-stopped past">
                  <AlertTriangle size={12} />
                  <span>{msg.meta.stop_reason}</span>
                </div>
              )}

              {msg.role === "assistant" && msg.meta?.proactive && msg.meta?.session_id && (
                <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  <span
                    className={`pill ${
                      msg.meta.kind === "coding_permission" || msg.meta.kind === "coding_question" ? "crimson" : "amber"
                    }`}
                  >
                    {msg.meta.kind === "coding_permission"
                      ? "AGENT APPROVAL NEEDED"
                      : msg.meta.kind === "coding_question"
                        ? "AGENT QUESTION"
                        : "AGENT DEBRIEF"}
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
                <div style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--text-dim)", display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
                  <span>{msg.meta.model_id}</span>
                  {msg.meta.reasoning_effort && <span>think:{msg.meta.reasoning_effort}</span>}
                  {msg.meta.tokens_per_sec && <span>{msg.meta.tokens_per_sec} t/s</span>}
                  {msg.meta.elapsed_s && <span>{msg.meta.elapsed_s}s</span>}
                  {msg.meta.timeline && msg.meta.timeline.length > 1 && (
                    <TurnTimelineToggle entries={msg.meta.timeline} />
                  )}
                </div>
              )}
            </div>
            ),
          )}

          {/* He said he'd act but called no tool: offer to make him do it */}
          {!isStreaming && onDoAnnouncedAction && messages.length > 0 && (() => {
            const last = messages[messages.length - 1];
            const said = last.role === "assistant" ? last.meta?.announced_action : undefined;
            if (!said || dismissedNudges.includes(last.id)) return null;
            return (
              <div className="msg-row assistant">
                <div className="turn-stopped" role="status">
                  <AlertTriangle size={13} />
                  <span>
                    He said &ldquo;{said}&rdquo; but didn&apos;t run anything.
                  </span>
                  <button type="button" className="btn sm amber" onClick={onDoAnnouncedAction} title="Ask him to make the tool call now">
                    <Check size={12} /> Do it
                  </button>
                  <button
                    type="button"
                    className="btn sm ghost"
                    onClick={() => setDismissedNudges((prev) => [...prev, last.id])}
                    title="It was just talk; hide this"
                  >
                    <X size={12} /> Dismiss
                  </button>
                </div>
              </div>
            );
          })()}

          {/* Still running on the server after this device lost the stream */}
          {backgroundTurn && liveTurn && (
            <div className="msg-row assistant">
              {liveTurn.status.message ? (
                <TurnActivity
                  status={{
                    phase: liveTurn.status.phase || "",
                    message: liveTurn.status.message,
                    progress: liveTurn.status.progress ?? null,
                    turnStarted: liveTurn.started_at * 1000,
                  }}
                  onStop={onAbortStream}
                />
              ) : null}
              {liveTurn.reasoning && <ReasoningTraceCard reasoning={liveTurn.reasoning} live />}
              {liveTurn.tools.map((tc) => (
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
              {liveTurn.content ? (
                <div className="msg-bubble">
                  <div className="msg-prose" dangerouslySetInnerHTML={{ __html: renderSafeMarkdown(liveTurn.content) }} />
                </div>
              ) : !liveTurn.status.message ? (
                <div className="turn-activity" role="status">
                  <Loader2 size={13} className="turn-activity-icon spin" />
                  <div className="turn-activity-body">
                    <span className="turn-activity-text">J.A.R.V.I.S. is working on this.</span>
                  </div>
                  <button type="button" className="btn ghost sm turn-activity-stop" onClick={onAbortStream}>
                    <Square size={11} /> Stop
                  </button>
                </div>
              ) : null}
            </div>
          )}

          {backgroundTurn && !liveTurn && (
            <div className="msg-row assistant">
              <div className="turn-activity" role="status">
                <Loader2 size={13} className="turn-activity-icon spin" />
                <div className="turn-activity-body">
                  <span className="turn-activity-text">
                    J.A.R.V.I.S. is still working on this. The reply will appear here when it&apos;s ready.
                  </span>
                </div>
                <button type="button" className="btn ghost sm turn-activity-stop" onClick={onAbortStream} title="Stop this turn">
                  <Square size={11} /> Stop
                </button>
              </div>
            </div>
          )}

          {/* A turn that ended without an answer: say why, offer Retry */}
          {!isStreaming && !backgroundTurn && onRetry && messages.length > 0 && (() => {
            const last = messages[messages.length - 1];
            // Only when this window saw the turn end (an error or Stop): a reply may still be
            // coming from a turn started on another device.
            const unanswered =
              last.role === "user" && (statusLine.startsWith("Error") || statusLine.startsWith("Stopped"));
            const stopped = last.role === "assistant" && Boolean(last.meta?.aborted);
            if (!unanswered && !stopped) return null;
            const reason =
              last.meta?.stop_reason ||
              (unanswered ? statusLine : "You stopped this reply.");
            return (
              <div className="msg-row assistant">
                <div className="turn-stopped" role="status">
                  <AlertTriangle size={13} />
                  <span>{reason}</span>
                  <button type="button" className="btn sm amber" onClick={onRetry} title="Run your last message again">
                    <RotateCcw size={12} /> Retry
                  </button>
                </div>
              </div>
            );
          })()}

          {/* Active Streaming Turn */}
          {isStreaming && (
            <div className="msg-row assistant">
              {turnPhase && turnPhase.message && <TurnActivity status={turnPhase} onStop={onAbortStream} />}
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
                    {turnPhase?.message ? "…" : statusLine || "Processing..."}
                  </span>
                )}
              </div>
            </div>
          )}

          <div ref={bottomRef} />
          {showJump && (
            <button type="button" className="btn sm chat-jump-latest" onClick={scrollToBottom} title="Back to the latest">
              <ArrowDown size={12} /> Latest
            </button>
          )}
        </div>

        {/* Approvals waiting in other sessions: never hidden by being in another thread */}
        {otherPending.length > 0 && (
          <div className="other-approvals">
            {narrow ? (
              // On a phone this folds to one line; tap to see and answer them.
              <button
                type="button"
                className="other-approvals-head other-approvals-toggle"
                aria-expanded={otherApprovalsOpen}
                onClick={() => setOtherApprovalsOpen((v) => !v)}
              >
                <ShieldCheck size={12} /> {otherPending.length} approval{otherPending.length > 1 ? "s" : ""} in other
                sessions
                <ChevronDown size={12} className={otherApprovalsOpen ? "flip" : ""} />
              </button>
            ) : (
              <div className="other-approvals-head">
                <ShieldCheck size={12} /> Waiting for your approval in other sessions
              </div>
            )}
            {(!narrow || otherApprovalsOpen) && otherPending.slice(0, 3).map((act) => (
              <div key={act.id} className="other-approvals-row">
                <span className="other-approvals-what">
                  {act.summary}
                  <span className="other-approvals-thread">
                    {" · "}
                    {threads.find((t) => t.id === act.thread_id)?.title || "another session"}
                  </span>
                </span>
                <button type="button" className="btn sm ghost" onClick={() => act.thread_id && onSelectThread(act.thread_id)}>
                  Open
                </button>
                <button type="button" className="btn sm primary" onClick={() => onApproveAction(act.id)}>
                  <Check size={12} /> Approve
                </button>
                <button type="button" className="btn sm ghost" onClick={() => onRejectAction(act.id)}>
                  <X size={12} /> Cancel
                </button>
              </div>
            ))}
            {otherPending.length > 3 && (!narrow || otherApprovalsOpen) && (
              <div className="other-approvals-more">
                +{otherPending.length - 3} more; the sessions list shows which ones.
              </div>
            )}
          </div>
        )}

        {/* Pending Action Confirmations */}
        {currentPending.length > 0 && (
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
            {currentPending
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
                    {onAlwaysAllowAction && (
                      <button
                        type="button"
                        className="btn sm ghost"
                        onClick={() => onAlwaysAllowAction(act.id, act.tool_name)}
                        title={`Run this now, and run ${act.tool_name} without asking from now on (undo in Settings > General)`}
                      >
                        <ShieldOff size={12} /> Always allow
                      </button>
                    )}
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
                ref={inputRef}
                className="composer-input"
                rows={1}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onPaste={(e) => handleFiles(e.clipboardData.files)}
                // On a touch keyboard Enter makes a new line and the send button sends.
                enterKeyHint={touchFirst ? "enter" : "send"}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey && !touchFirst && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    handleSubmit();
                  }
                }}
                placeholder={
                  narrow
                    ? chatMode === "plan"
                      ? "Plan with J.A.R.V.I.S. (read-only)"
                      : "Message J.A.R.V.I.S."
                    : chatMode === "plan"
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

            <div className="composer-toolbar">
              {narrow ? (
                <div className="composer-options">
                  <button
                    type="button"
                    className="btn ghost sm composer-options-btn"
                    aria-expanded={optionsOpen}
                    onClick={() => setOptionsOpen((v) => !v)}
                    title="Mode, confirmation and thinking"
                  >
                    {chatMode === "plan" ? "Plan" : "Act"} · {confirmBeforeAction ? "Confirm" : "Auto"}
                    {supportsDynamicEffort ? ` · Think ${settings.reasoning_effort ?? "auto"}` : ""}
                    <ChevronDown size={12} />
                  </button>
                  {optionsOpen && (
                    <>
                      <div className="composer-options-backdrop" onClick={() => setOptionsOpen(false)} />
                      <div className="composer-options-sheet" role="dialog" aria-label="Chat options">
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
                      ? "Always Confirm: ON — asks before executing actions"
                      : "Always Confirm: OFF — executes actions directly in Act mode"
                  }
                >
                  {confirmBeforeAction ? <ShieldCheck size={12} /> : <ShieldOff size={12} />}
                  <span style={{ fontSize: 10 }}>{confirmBeforeAction ? "Confirm" : "Auto"}</span>
                </button>
                {supportsDynamicEffort && (
                  <select
                    className="composer-effort-select"
                    value={settings.reasoning_effort ?? "auto"}
                    onChange={(e) => onChangeReasoningEffort(e.target.value as ReasoningEffort)}
                    title="Per-turn reasoning effort (zero model reload)"
                  >
                    <option value="auto">Think: Auto</option>
                    <option value="xhigh">Think: XHigh</option>
                    <option value="high">Think: High</option>
                    <option value="medium">Think: Medium</option>
                    <option value="low">Think: Low</option>
                    <option value="off">Think: Off</option>
                  </select>
                )}
                                    </div>
                    </>
                  )}
                </div>
              ) : (
                <div className="composer-toolbar-left">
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
                      ? "Always Confirm: ON — asks before executing actions"
                      : "Always Confirm: OFF — executes actions directly in Act mode"
                  }
                >
                  {confirmBeforeAction ? <ShieldCheck size={12} /> : <ShieldOff size={12} />}
                  <span style={{ fontSize: 10 }}>{confirmBeforeAction ? "Confirm" : "Auto"}</span>
                </button>
                {supportsDynamicEffort && (
                  <select
                    className="composer-effort-select"
                    value={settings.reasoning_effort ?? "auto"}
                    onChange={(e) => onChangeReasoningEffort(e.target.value as ReasoningEffort)}
                    title="Per-turn reasoning effort (zero model reload)"
                  >
                    <option value="auto">Think: Auto</option>
                    <option value="xhigh">Think: XHigh</option>
                    <option value="high">Think: High</option>
                    <option value="medium">Think: Medium</option>
                    <option value="low">Think: Low</option>
                    <option value="off">Think: Off</option>
                  </select>
                )}
                              </div>
              )}
              {lastMetrics && (lastMetrics.prompt_tokens || lastMetrics.tokens_per_sec) ? (
                <ContextMeter metrics={lastMetrics} />
              ) : (
                <span className="composer-hint desktop-only">Alt+P mode · Ctrl+K commands</span>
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
          coordinatorTurns={coordinatorTurns}
          statusLine={statusLine}
          settings={settings}
          activeModelId={activeModelId}
          chatMode={chatMode}
          supportsDynamicEffort={supportsDynamicEffort}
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
          onChangeReasoningEffort={onChangeReasoningEffort}
          onToggleConfirmBeforeAction={onToggleConfirmBeforeAction}
          onApproveAction={onApproveAction}
          onRejectAction={onRejectAction}
          onToggleAgentNotifyMode={onToggleAgentNotifyMode}
          onInterruptSpeech={onInterruptSpeech}
          onInspectCodingSession={onInspectCodingSession}
          onOpenAgentsTab={onOpenAgentsTab}
          telemetryTs={telemetryTs}
          onOpenMachine={onOpenMachine}
        />
      )}
    </div>
  );
}

function fmtTokens(n: number): string {
  return n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k` : String(n);
}

/** Context used by the last turn, and its decode speed. */
function ContextMeter({ metrics }: { metrics: Partial<ChatMetrics> }) {
  const pct = Math.min(100, Math.max(0, metrics.context_pct ?? 0));
  const used = metrics.prompt_tokens ?? 0;
  const total = metrics.slot_context ?? 0;
  const level = pct >= 85 ? "high" : pct >= 60 ? "mid" : "";
  return (
    <span
      className={`context-meter ${level}`}
      title={`Last turn: ${used.toLocaleString()} of ${total.toLocaleString()} context tokens (${pct}%)${
        metrics.tokens_per_sec ? ` · ${metrics.tokens_per_sec} tokens/s` : ""
      }`}
    >
      {total > 0 && (
        <>
          <span className="context-meter-bar">
            <span style={{ width: `${pct}%` }} />
          </span>
          <span>
            {fmtTokens(used)} / {fmtTokens(total)}
          </span>
        </>
      )}
      {metrics.tokens_per_sec ? <span className="context-meter-tps">{metrics.tokens_per_sec} t/s</span> : null}
    </span>
  );
}
