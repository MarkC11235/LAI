import { useEffect, useState } from "react";
import { BookOpen, Brain, Download, Hourglass, PenLine, Send, Wrench } from "lucide-react";

/** What a chat turn is doing right now (from the server's `status` events). */
export interface TurnPhase {
  phase: string;
  message: string;
  progress?: { done: number; total: number } | null;
  /** When the turn started (ms), for the running timer. */
  turnStarted: number;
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
};

function fmtElapsed(ms: number): string {
  const s = Math.max(0, Math.floor(ms / 1000));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

/** One line under the user's message: an icon per stage, the reason, a bar while reading, a timer. */
export function TurnActivity({ status }: { status: TurnPhase }) {
  const [now, setNow] = useState(() => Date.now());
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
  return (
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
    </div>
  );
}
