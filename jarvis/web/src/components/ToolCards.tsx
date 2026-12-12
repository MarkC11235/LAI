import { useState } from "react";
import { ChevronDown, ChevronRight, Code2, Download, Film, Image as ImageIcon, Sparkles, Wrench } from "lucide-react";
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
  onOpenStudio,
}: {
  tool: ToolCallRecord;
  onInspectCodingSession: (id: string) => void;
  onOpenStudio?: () => void;
}) {
  const [open, setOpen] = useState(false);
  const isCoding = tool.name.includes("coding_session");
  const isMedia = tool.name === "generate_image" || tool.name === "generate_video" || tool.name === "check_media_job";
  const res = tool.result || {};
  const sessionId = typeof res.session_id === "string" ? res.session_id : null;
  const mediaFileUrl = typeof res.file_url === "string" && res.file_url.startsWith("/api/media/") ? res.file_url : null;
  const mediaKind = res.kind === "video" ? "video" : "image";
  const mediaJobId = typeof res.job_id === "string" ? res.job_id : typeof res.id === "string" && isMedia ? res.id : null;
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
          {isCoding ? (
            <Code2 size={13} />
          ) : isMedia ? (
            mediaKind === "video" ? <Film size={13} /> : <ImageIcon size={13} />
          ) : (
            <Wrench size={12} />
          )}
          {tool.name}
        </span>
        <span className={`pill ${tool.pending ? "amber" : res.error ? "crimson" : "emerald"}`}>
          {tool.pending ? "executing" : res.error ? "error" : String(res.status || "complete")}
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
