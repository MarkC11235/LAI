import { useState } from "react";
import { ChevronDown, ChevronRight, Code2, Wrench } from "lucide-react";
import type { ToolCallRecord } from "../types";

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
        <span
          style={{
            display: "flex",
            alignItems: "center",
            gap: 6,
            fontFamily: "var(--font-mono)",
            fontSize: 11,
            color: isCoding ? "var(--amber)" : "var(--cyan)",
          }}
        >
          {isCoding ? <Code2 size={13} /> : <Wrench size={12} />}
          {tool.name}
        </span>
        <span className={`pill ${tool.pending ? "amber" : res.error ? "crimson" : "emerald"}`}>
          {tool.pending ? "executing" : res.error ? "error" : "complete"}
        </span>
      </div>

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
