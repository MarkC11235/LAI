import { useEffect, useState } from "react";
import {
  BookOpen,
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Download,
  Hourglass,
  ListTree,
  OctagonX,
  PenLine,
  Send,
  Square,
  Wrench,
} from "lucide-react";

/** What a chat turn is doing right now (from the server's `status` events). */
export interface TurnPhase {
  phase: string;
  message: string;
  progress?: { done: number; total: number } | null;
  /** When the turn started (ms), for the running timer. */
  turnStarted: number;
  /** Stages so far, same shape the server saves on the reply (meta.timeline). */
  history?: TimelineEntry[];
}

/** One stage of a turn: seconds from its start, as saved by the server's TurnTimeline. */
export interface TimelineEntry {
  at: number;
  until?: number;
  phase: string;
  message: string;
  tool?: string;
}

/** Add a status update to the live history, merging repeats of the same stage (as the server does). */
export function addToHistory(
  history: TimelineEntry[] | undefined,
  update: { phase: string; message: string; tool?: string },
  atSeconds: number,
): TimelineEntry[] {
  const list = history ? [...history] : [];
  const message = update.phase === "writing" ? update.message || "Writing the answer." : update.message;
  if (!update.phase || !message) return list;
  const last = list[list.length - 1];
  const at = Math.round(atSeconds * 10) / 10;
  if (last && last.phase === update.phase && (last.tool ?? "") === (update.tool ?? "")) {
    list[list.length - 1] = { ...last, message, until: at };
    return list;
  }
  if (last && last.until === undefined) list[list.length - 1] = { ...last, until: at };
  list.push({ at, phase: update.phase, message, ...(update.tool ? { tool: update.tool } : {}) });
  return list.slice(-80);
}

function fmtSpan(e: TimelineEntry): string {
  const from = `${e.at.toFixed(0)}s`;
  if (e.until === undefined || e.until - e.at < 1) return from;
  return `${from}–${e.until.toFixed(0)}s (${(e.until - e.at).toFixed(0)}s)`;
}

/** The stages a turn went through, with times: "why did that take so long?". */
export function TurnTimelineList({ entries }: { entries: TimelineEntry[] }) {
  return (
    <ol className="turn-timeline">
      {entries.map((e, i) => {
        const Icon = ICONS[e.phase] ?? Hourglass;
        return (
          <li key={`${e.at}-${i}`} className={`turn-timeline-item phase-${e.phase}`}>
            <Icon size={11} />
            <span className="turn-timeline-time">{fmtSpan(e)}</span>
            <span className="turn-timeline-msg">{e.message}</span>
          </li>
        );
      })}
    </ol>
  );
}

/** A collapsed "Timeline" toggle for a finished reply. */
export function TurnTimelineToggle({ entries }: { entries: TimelineEntry[] }) {
  const [open, setOpen] = useState(false);
  if (!entries.length) return null;
  return (
    <span className="turn-timeline-toggle">
      <button type="button" className="btn ghost sm" onClick={() => setOpen((v) => !v)} title="What this turn waited on, and for how long">
        <ListTree size={11} /> {open ? "Hide timeline" : "Timeline"}
      </button>
      {open && <TurnTimelineList entries={entries} />}
    </span>
  );
}

const ICONS: Record<string, typeof Hourglass> = {
  sending: Send,
  loading_model: Download,
  queued: Hourglass,
  waiting: Hourglass,
  starting: Hourglass,
  reading: BookOpen,
  thinking: Brain,
  tool: Wrench,
  tool_writing: PenLine,
  writing: PenLine,
  silent: Hourglass,
  done: CheckCircle2,
  stopped: OctagonX,
};

function fmtElapsed(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

/** One line under the user's message: an icon per stage, the reason, a bar while reading, a timer. */
export function TurnActivity({ status, onStop }: { status: TurnPhase; onStop?: () => void }) {
  const [now, setNow] = useState(() => Date.now());
  const [showHistory, setShowHistory] = useState(false);
  useEffect(() => {
    const t = window.setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);
  if (!status.message) return null;
  const Icon = ICONS[status.phase] ?? Hourglass;
  const waiting = ["queued", "loading_model", "waiting", "silent"].includes(status.phase);
  const pct =
    status.progress && status.progress.total > 0
      ? Math.min(100, Math.round((status.progress.done / status.progress.total) * 100))
      : null;
  const history = status.history ?? [];
  return (
    <div className="turn-activity-wrap">
    <div className={`turn-activity ${waiting ? "waiting" : ""}`} role="status" aria-live="polite">
      <Icon size={13} className="turn-activity-icon" />
      <div className="turn-activity-body">
        <span className="turn-activity-text">{status.message}</span>
        {pct !== null && (
          <span className="turn-activity-bar" aria-label={`${pct}% read`}>
            <span style={{ width: `${pct}%` }} />
          </span>
        )}
      </div>
      <span className="turn-activity-time" title="Time since you sent this">
        {fmtElapsed(now - status.turnStarted)}
      </span>
      {history.length > 1 && (
        <button
          type="button"
          className="btn ghost sm turn-activity-stop"
          onClick={() => setShowHistory((v) => !v)}
          title="Every stage of this turn so far, with times"
          aria-expanded={showHistory}
        >
          {showHistory ? <ChevronDown size={11} /> : <ChevronRight size={11} />} Why?
        </button>
      )}
      {onStop && (
        <button type="button" className="btn ghost sm turn-activity-stop" onClick={onStop} title="Stop this turn">
          <Square size={11} /> Stop
        </button>
      )}
    </div>
    {showHistory && history.length > 1 && <TurnTimelineList entries={history} />}
    </div>
  );
}
