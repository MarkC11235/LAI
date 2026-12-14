import { useEffect, useMemo, useRef, type PointerEventHandler } from "react";
import { Bell, BellOff, Check, Mic, MicOff, Plus, ShieldCheck, ShieldOff, X } from "lucide-react";
import { buildCoreSwarmNodes, JarvisCore } from "../core/JarvisCore";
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
  confirmBeforeAction: boolean;
  pendingActions: PendingAction[];
  gpus: GpuTelemetry[];
  peers?: PeerTelemetry[];
  models: RegistryModel[];
  missions: Mission[];
  codingSessions: CodingSessionSummary[];
  codingPermissions: CodingPermission[];
  isPtt: boolean;
  micButtonHandlers: MicControlHandlers;
  getAudioLevel: () => number;
  getSpectrum: () => Uint8Array | null;
  onClose: () => void;
  onNewThread: () => void;
  onChangeVoiceMode: (mode: VoiceMode) => void;
  onChangeChatMode: (mode: ChatMode) => void;
  onToggleConfirmBeforeAction: () => void;
  onApproveAction: (actionId: string) => void;
  onRejectAction: (actionId: string) => void;
  onToggleAgentNotifyMode: () => void;
  onInterruptSpeech: () => void;
  onInspectCodingSession: (sessionId: string) => void;
  onOpenAgentsTab: () => void;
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
  confirmBeforeAction,
  pendingActions,
  gpus,
  peers = [],
  models,
  missions,
  codingSessions,
  codingPermissions,
  isPtt,
  micButtonHandlers,
  getAudioLevel,
  getSpectrum,
  onClose,
  onNewThread,
  onChangeVoiceMode,
  onChangeChatMode,
  onToggleConfirmBeforeAction,
  onApproveAction,
  onRejectAction,
  onToggleAgentNotifyMode,
  onInterruptSpeech,
  onInspectCodingSession,
  onOpenAgentsTab,
}: VoiceFocusHudProps) {
  const feedBottomRef = useRef<HTMLDivElement | null>(null);
  const recentVoiceMessages = useMemo(() => messages.slice(-6), [messages]);
  const swarmNodes = useMemo(
    () => buildCoreSwarmNodes(missions, codingSessions, peers, models, codingPermissions),
    [missions, codingSessions, peers, models, codingPermissions],
  );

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
          <span className="pill muted desktop-only">JARVIS: {activeModelId}</span>
          <span className="pill amber desktop-only">AGENT: {settings.default_coding_model}</span>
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
          <button
            type="button"
            className={`btn sm ${confirmBeforeAction ? "amber" : "ghost"}`}
            onClick={onToggleConfirmBeforeAction}
            title={
              confirmBeforeAction
                ? "Always Confirm: ON — J.A.R.V.I.S. asks before running actions"
                : "Always Confirm: OFF — J.A.R.V.I.S. executes actions directly in Act mode"
            }
          >
            {confirmBeforeAction ? <ShieldCheck size={13} /> : <ShieldOff size={13} />}
            {confirmBeforeAction ? "Confirm: ON" : "Confirm: OFF"}
          </button>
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
            onClick={onClose}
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
            swarmNodes={swarmNodes}
            size={Math.min(248, Math.round(window.innerWidth * 0.54))}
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
          <ActiveAgentsStrip
            missions={missions}
            sessions={codingSessions}
            permissions={codingPermissions}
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
