import type { CoordinatorTurn } from "../types";
import { useEffect, useMemo, useRef, useState, type PointerEventHandler } from "react";
import { Check, MessageSquare, Mic, MicOff, PanelRightClose, Plus, ShieldCheck, ShieldOff, X } from "lucide-react";
import { CoreConstellation } from "./CoreConstellation";
import { renderSafeMarkdown } from "../utils/markdown";
import { ActiveAgentsStrip } from "./ActiveAgentsStrip";
import { ToolHoloCard } from "./ToolCards";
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
  ToolCallRecord,
  VoiceMode,
} from "../types";

export type MicControlHandlers =
  | {
      onPointerDown: PointerEventHandler<HTMLElement>;
      onPointerUp: PointerEventHandler<HTMLElement>;
      onPointerCancel: () => void;
    }
  | {
      onClick: () => void;
    };

interface VoiceFocusHudProps {
  messages: ChatMessage[];
  streamingContent: string;
  streamingTools: ToolCallRecord[];
  isStreaming: boolean;
  coreState: CoreState;
  statusLine: string;
  settings: JarvisSettings;
  activeModelId: string;
  chatMode: ChatMode;
  supportsDynamicEffort?: boolean;
  confirmBeforeAction: boolean;
  pendingActions: PendingAction[];
  gpus: GpuTelemetry[];
  peers?: PeerTelemetry[];
  models: RegistryModel[];
  missions: Mission[];
  codingSessions: CodingSessionSummary[];
  codingPermissions: CodingPermission[];
  /** Background coordinator turns queued or running. */
  coordinatorTurns?: CoordinatorTurn[];
  isPtt: boolean;
  micButtonHandlers: MicControlHandlers;
  getAudioLevel: () => number;
  getSpectrum: () => Uint8Array | null;
  onClose: () => void;
  onNewThread: () => void;
  onChangeVoiceMode: (mode: VoiceMode) => void;
  onChangeChatMode: (mode: ChatMode) => void;
  onChangeReasoningEffort?: (effort: ReasoningEffort) => void;
  onToggleConfirmBeforeAction: () => void;
  onApproveAction: (actionId: string) => void;
  onRejectAction: (actionId: string) => void;
  onToggleAgentNotifyMode: () => void;
  onInterruptSpeech: () => void;
  onInspectCodingSession: (sessionId: string) => void;
  onOpenAgentsTab: () => void;
  /** Telemetry push time, so the machines refresh with it. */
  telemetryTs?: number;
  /** Close the HUD and open Systems → Machines at this machine. */
  onOpenMachine?: (key: string) => void;
}

export function VoiceFocusHud({
  messages,
  streamingContent,
  streamingTools,
  isStreaming,
  coreState,
  statusLine,
  settings,
  activeModelId,
  chatMode,
  supportsDynamicEffort = false,
  confirmBeforeAction,
  pendingActions,
  gpus,
  peers = [],
  models,
  missions,
  codingSessions,
  codingPermissions,
  coordinatorTurns = [],
  isPtt,
  micButtonHandlers,
  getAudioLevel,
  getSpectrum,
  onClose,
  onNewThread,
  onChangeVoiceMode,
  onChangeChatMode,
  onChangeReasoningEffort,
  onToggleConfirmBeforeAction,
  onApproveAction,
  onRejectAction,
  onToggleAgentNotifyMode,
  onInterruptSpeech,
  onInspectCodingSession,
  onOpenAgentsTab,
  telemetryTs,
  onOpenMachine,
}: VoiceFocusHudProps) {
  // The conversation panel starts open; it can be folded away to give the constellation the screen.
  const [feedOpen, setFeedOpen] = useState(true);
  const feedBottomRef = useRef<HTMLDivElement | null>(null);
  const recentVoiceMessages = useMemo(() => messages.slice(-6), [messages]);

  useEffect(() => {
    feedBottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, streamingContent, streamingTools.length]);

  return (
    <div className="voice-focus-overlay">
      <div className="voice-focus-top">
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span className="pill">
            {coreState.toUpperCase()} · {settings.voice_mode.toUpperCase()}
          </span>
          <span className="pill muted desktop-only">{activeModelId}</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <div className="voice-mode-group" title="Interaction Mode (Alt+P)">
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
          {supportsDynamicEffort && onChangeReasoningEffort && (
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
          <button
            type="button"
            className={`btn sm ${confirmBeforeAction ? "amber" : "ghost"}`}
            onClick={onToggleConfirmBeforeAction}
            title={
              confirmBeforeAction
                ? "Always Confirm: ON — asks before running actions"
                : "Always Confirm: OFF — executes actions directly in Act mode"
            }
          >
            {confirmBeforeAction ? <ShieldCheck size={13} /> : <ShieldOff size={13} />}
            {confirmBeforeAction ? "Confirm" : "Auto"}
          </button>
          <button
            type="button"
            className="btn sm"
            onClick={onClose}
            title="Exit Voice HUD (Alt+V or Esc)"
          >
            <X size={14} /> Exit
          </button>
        </div>
      </div>

      <div className={`voice-focus-body ${feedOpen ? "feed-open" : "feed-closed"}`}>
        <div className="voice-focus-core-col">
          <CoreConstellation
            coreState={coreState}
            getAudioLevel={getAudioLevel}
            getSpectrum={getSpectrum}
            gpus={gpus}
            telemetryTs={telemetryTs}
            missions={missions}
            sessions={codingSessions}
            permissions={codingPermissions}
            models={models}
            coreHandlers={micButtonHandlers}
            onOpenMachine={
              onOpenMachine
                ? (key) => {
                    onClose();
                    onOpenMachine(key);
                  }
                : undefined
            }
          />
          <div className="voice-focus-status">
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
          <ActiveAgentsStrip
            missions={missions}
            sessions={codingSessions}
            permissions={codingPermissions}
          coordinatorTurns={coordinatorTurns}
            models={models}
            compact
            onInspectSession={(sid) => {
              onClose();
              onInspectCodingSession(sid);
            }}
            onOpenAgentsTab={() => {
              onClose();
              onOpenAgentsTab();
            }}
          />
        </div>

        {!feedOpen && (
          <button type="button" className="voice-feed-open btn sm" onClick={() => setFeedOpen(true)} title="Show the conversation">
            <MessageSquare size={13} /> Conversation
          </button>
        )}
        <div className="voice-feed" hidden={!feedOpen}>
          <button
            type="button"
            className="voice-feed-close btn ghost sm"
            onClick={() => setFeedOpen(false)}
            title="Hide the conversation"
            aria-label="Hide the conversation"
          >
            <PanelRightClose size={13} />
          </button>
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
                        pendingActions={pendingActions}
                        onInspectCodingSession={(sid) => {
                          onClose();
                          onInspectCodingSession(sid);
                        }}
                        onApproveAction={onApproveAction}
                        onRejectAction={onRejectAction}
                      />
                    ))}
                  </div>
                )}
                {m.content && (
                  <div className="voice-turn-text">
                    {m.role === "assistant" ? (
                      <div
                        className="msg-prose"
                        dangerouslySetInnerHTML={{ __html: renderSafeMarkdown(m.content) }}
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
                  pendingActions={pendingActions}
                  onInspectCodingSession={(sid) => {
                    onClose();
                    onInspectCodingSession(sid);
                  }}
                  onApproveAction={onApproveAction}
                  onRejectAction={onRejectAction}
                />
              ))}
              <div className="voice-turn-text">
                {streamingContent ? (
                  <div
                    className="msg-prose"
                    dangerouslySetInnerHTML={{ __html: renderSafeMarkdown(streamingContent) }}
                  />
                ) : (
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--amber)" }}>
                    {statusLine || "Thinking..."}
                  </span>
                )}
              </div>
            </div>
          )}
          <div ref={feedBottomRef} />
        </div>
      </div>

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
            .slice(0, 3)
            .map((act) => (
              <div
                key={act.id}
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 10,
                  flexWrap: "wrap",
                  fontSize: 12,
                }}
              >
                <span>
                  <ShieldCheck size={13} style={{ verticalAlign: "-2px", marginRight: 6, color: "var(--amber)" }} />
                  <strong>Confirm:</strong> {act.summary}
                </span>
                <div style={{ display: "flex", gap: 6 }}>
                  <button type="button" className="btn sm primary" onClick={() => onApproveAction(act.id)}>
                    <Check size={12} /> Approve
                  </button>
                  <button type="button" className="btn sm ghost" onClick={() => onRejectAction(act.id)}>
                    <X size={12} /> Cancel
                  </button>
                </div>
              </div>
            ))}
        </div>
      )}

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
  );
}
