import { useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronRight,
  ClipboardList,
  Code2,
  Download,
  Film,
  Image as ImageIcon,
  ShieldCheck,
  Sparkles,
  Wrench,
  X,
} from "lucide-react";
import type { PendingAction, ToolCallRecord } from "../types";

export function ReasoningTraceCard({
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

export function ToolHoloCard({
  tool,
  pendingActions = [],
  onInspectCodingSession,
  onOpenStudio,
  onApproveAction,
  onRejectAction,
}: {
  tool: ToolCallRecord;
  pendingActions?: PendingAction[];
  onInspectCodingSession: (id: string) => void;
  onOpenStudio?: () => void;
  onApproveAction?: (actionId: string) => void;
  onRejectAction?: (actionId: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const isCoding = tool.name.includes("coding_session");
  const isPlan = tool.name === "propose_plan";
  const isMedia = tool.name === "generate_image" || tool.name === "generate_video" || tool.name === "check_media_job";
  const res = tool.result || {};
  const sessionId = typeof res.session_id === "string" ? res.session_id : null;
  const actionId = typeof res.action_id === "string" ? res.action_id : null;
  const liveAction = actionId ? pendingActions.find((a) => a.id === actionId) : undefined;
  const isAwaitingConfirm = Boolean(res.awaiting_confirmation && actionId);
  const actionStillPending = liveAction ? liveAction.status === "pending" : isAwaitingConfirm;
  const planSteps = Array.isArray(res.steps) ? (res.steps as unknown[]).map(String) : [];
  const planQuestions = Array.isArray(res.questions) ? (res.questions as unknown[]).map(String) : [];
  const mediaFileUrl = typeof res.file_url === "string" && res.file_url.startsWith("/api/media/") ? res.file_url : null;
  const mediaKind = res.kind === "video" ? "video" : "image";
  const mediaJobId = typeof res.job_id === "string" ? res.job_id : typeof res.id === "string" && isMedia ? res.id : null;
  const argKeys = Object.keys(tool.arguments || {});
  const isCompactReadOnly =
    !tool.pending &&
    !res.error &&
    !isPlan &&
    !isAwaitingConfirm &&
    !sessionId &&
    !mediaFileUrl &&
    !(isMedia && mediaJobId);

  if (isCompactReadOnly) {
    const hint =
      typeof tool.arguments?.path === "string"
        ? tool.arguments.path
        : typeof tool.arguments?.query === "string"
          ? `"${tool.arguments.query}"`
          : typeof tool.arguments?.project === "string"
            ? tool.arguments.project
            : typeof tool.arguments?.location === "string"
              ? tool.arguments.location
              : "";
    const countNote =
      typeof res.count === "number" ? ` · ${res.count} hit${res.count === 1 ? "" : "s"}` : "";
    return (
      <div className="tool-chip">
        <button
          type="button"
          className="tool-chip-trigger"
          onClick={() => setOpen((v) => !v)}
        >
          <span style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
            <Check size={11} style={{ color: "var(--emerald)", flexShrink: 0 }} />
            <span style={{ color: "var(--cyan)" }}>{tool.name}</span>
            {hint && (
              <span style={{ color: "var(--text-dim)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                {hint}
                {countNote}
              </span>
            )}
          </span>
          {open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
        </button>
        {open && (
          <pre className="tool-holo-pre">
            {JSON.stringify({ args: tool.arguments, result: tool.result ?? "(pending)" }, null, 2)}
          </pre>
        )}
      </div>
    );
  }

  const statusPillClass = tool.pending
    ? "amber"
    : res.error
      ? "crimson"
      : liveAction?.status === "rejected"
        ? "muted"
        : liveAction?.status === "executed"
          ? "emerald"
          : isAwaitingConfirm
            ? "amber"
            : "emerald";
  const statusPillText = tool.pending
    ? "executing"
    : res.error
      ? "error"
      : liveAction
        ? liveAction.status
        : isAwaitingConfirm
          ? "awaiting approval"
          : String(res.status || "complete");

  return (
    <div className={`tool-holo-card ${isCoding || isAwaitingConfirm ? "coding" : ""}`}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
        <span
          style={{
            display: "flex",
            alignItems: "center",
            gap: 6,
            fontFamily: "var(--font-mono)",
            fontSize: 11,
            color: isAwaitingConfirm || isCoding ? "var(--amber)" : "var(--cyan)",
          }}
        >
          {isPlan ? (
            <ClipboardList size={13} />
          ) : isAwaitingConfirm ? (
            <ShieldCheck size={13} />
          ) : isCoding ? (
            <Code2 size={13} />
          ) : isMedia ? (
            mediaKind === "video" ? <Film size={13} /> : <ImageIcon size={13} />
          ) : (
            <Wrench size={12} />
          )}
          {tool.name}
        </span>
        <span className={`pill ${statusPillClass}`}>{statusPillText}</span>
      </div>

      {isPlan && (
        <div style={{ display: "flex", flexDirection: "column", gap: 6, paddingTop: 4, fontSize: 12.5 }}>
          <div>
            <strong>{String(res.title || "Proposed Plan")}</strong>
            {typeof res.project === "string" && res.project && (
              <span className="pill muted" style={{ marginLeft: 8, fontSize: 10 }}>
                {res.project}
              </span>
            )}
          </div>
          {typeof res.goal === "string" && res.goal && (
            <div style={{ color: "var(--text-muted)" }}>{res.goal}</div>
          )}
          {planSteps.length > 0 && (
            <ol style={{ margin: "2px 0", paddingLeft: 18, display: "flex", flexDirection: "column", gap: 3 }}>
              {planSteps.map((s, idx) => (
                <li key={idx}>{s}</li>
              ))}
            </ol>
          )}
          {planQuestions.length > 0 && (
            <div style={{ color: "var(--amber)", fontSize: 12 }}>
              <div style={{ fontFamily: "var(--font-mono)", fontSize: 10, letterSpacing: "0.08em" }}>
                OPEN QUESTIONS
              </div>
              <ul style={{ margin: "2px 0", paddingLeft: 18 }}>
                {planQuestions.map((q, idx) => (
                  <li key={idx}>{q}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}

      {isAwaitingConfirm && actionId && (
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 8,
            paddingTop: 4,
          }}
        >
          <div style={{ fontSize: 12.5 }}>
            <strong>{String(res.recommended_summary || res.summary || tool.name)}</strong>
            <div style={{ fontFamily: "var(--font-mono)", fontSize: 10.5, color: "var(--text-muted)" }}>
              {String(res.recommended_tool || res.tool || tool.name)} · {actionId}
            </div>
          </div>
          {actionStillPending && onApproveAction && onRejectAction && (
            <div style={{ display: "flex", gap: 6 }}>
              <button
                type="button"
                className="btn sm primary"
                onClick={() => onApproveAction(actionId)}
              >
                <Check size={12} /> Approve &amp; Run
              </button>
              <button
                type="button"
                className="btn sm ghost"
                onClick={() => onRejectAction(actionId)}
              >
                <X size={12} /> Cancel
              </button>
            </div>
          )}
        </div>
      )}

      {sessionId && (
        <div
          style={{
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 8,
            paddingTop: 2,
          }}
        >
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

      {isMedia && mediaFileUrl && (
        <div style={{ display: "flex", flexDirection: "column", gap: 8, paddingTop: 6 }}>
          {mediaKind === "video" ? (
            <video
              src={mediaFileUrl}
              controls
              playsInline
              loop
              style={{
                width: "100%",
                maxWidth: 460,
                borderRadius: 8,
                border: "1px solid var(--border-subtle)",
                background: "#000",
              }}
            />
          ) : (
            <a href={mediaFileUrl} target="_blank" rel="noopener noreferrer" style={{ display: "inline-block", maxWidth: 460 }}>
              <img
                src={mediaFileUrl}
                alt={String(res.prompt || "Generated image")}
                style={{
                  width: "100%",
                  maxHeight: 380,
                  objectFit: "contain",
                  borderRadius: 8,
                  border: "1px solid var(--border-subtle)",
                  display: "block",
                }}
              />
            </a>
          )}
          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
            <span style={{ fontFamily: "var(--font-mono)", fontSize: 10.5, color: "var(--text-muted)" }}>
              {String(res.model_id || "")}
              {mediaJobId ? ` · #${mediaJobId}` : ""}
            </span>
            <div style={{ display: "flex", gap: 6 }}>
              <a className="btn sm ghost" href={mediaFileUrl} download>
                <Download size={12} /> Save
              </a>
              {onOpenStudio && (
                <button type="button" className="btn sm primary" onClick={onOpenStudio}>
                  <Sparkles size={12} /> Open Studio
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {isMedia && !mediaFileUrl && mediaJobId && !res.error && (
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, paddingTop: 4 }}>
          <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
            <span style={{ fontFamily: "var(--font-mono)", color: "var(--cyan)" }}>{String(res.model_id || "")}</span>
            {" · "}
            {String(res.note || `Job ${mediaJobId} (${String(res.status || "running")})`)}
          </div>
          {onOpenStudio && (
            <button type="button" className="btn sm primary" onClick={onOpenStudio}>
              <Sparkles size={12} /> Watch in Studio
            </button>
          )}
        </div>
      )}

      {!sessionId && !mediaFileUrl && (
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
