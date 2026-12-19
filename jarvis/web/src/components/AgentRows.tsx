import type { ReactNode } from "react";
import { ChevronDown, ChevronRight, Cpu, FolderGit2, GitBranch, Layers } from "lucide-react";
import type { AgentLine } from "../utils/agentStatus";

export interface AgentMeta {
  repo?: string;
  machine?: string;
  model?: string;
  branch?: string;
  time?: string;
}

interface AgentRowProps {
  title: string;
  line: AgentLine;
  meta: AgentMeta;
  selected?: boolean;
  hidden?: boolean;
  /** A worker inside a swarm: indented, no repo. */
  nested?: boolean;
  disabled?: boolean;
  /** Buttons shown on hover (hide, delete, check now). */
  actions?: ReactNode;
  tooltip?: string;
  onOpen: () => void;
}

/** One agent as a sentence: what it is doing, where, and on what. */
export function AgentRow({ title, line, meta, selected, hidden, nested, disabled, actions, tooltip, onOpen }: AgentRowProps) {
  const open = () => {
    if (!disabled) onOpen();
  };
  return (
    <div
      role="button"
      tabIndex={disabled ? -1 : 0}
      aria-disabled={disabled || undefined}
      className={`agent-row tone-${line.tone} ${selected ? "selected" : ""} ${hidden ? "is-hidden" : ""} ${
        nested ? "nested" : ""
      } ${disabled ? "disabled" : ""}`}
      onClick={open}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          open();
        }
      }}
      title={tooltip}
    >
      <span className="agent-row-dot" />
      <div className="agent-row-body">
        <div className="agent-row-top">
          <span className="agent-row-title">{title}</span>
          {hidden && <span className="agent-row-tag">hidden</span>}
          {meta.time && <span className="agent-row-time">{meta.time}</span>}
          {actions && (
            <span className="agent-row-actions" onClick={(e) => e.stopPropagation()}>
              {actions}
            </span>
          )}
        </div>
        <div className="agent-row-line">
          <span className="agent-row-label">{line.label}</span>
          <span className="agent-row-text">{line.text}</span>
        </div>
        {(meta.repo || meta.machine || meta.model || meta.branch) && (
          <div className="agent-row-meta">
            {meta.repo && (
              <span>
                <FolderGit2 size={10} /> {meta.repo}
              </span>
            )}
            {meta.machine && (
              <span className="agent-row-machine">
                <Cpu size={10} /> {meta.machine}
              </span>
            )}
            {meta.model && <span className="agent-row-model">{meta.model}</span>}
            {meta.branch && (
              <span className="agent-row-branch">
                <GitBranch size={10} /> {meta.branch}
              </span>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

interface SwarmGroupProps {
  title: string;
  project: string;
  line: AgentLine;
  done: number;
  total: number;
  selected?: boolean;
  hidden?: boolean;
  expanded: boolean;
  actions?: ReactNode;
  onToggle: () => void;
  onOpen: () => void;
  children?: ReactNode;
}

/** A swarm: its own state and progress, with its workers nested under it. */
export function SwarmGroup({
  title,
  project,
  line,
  done,
  total,
  selected,
  hidden,
  expanded,
  actions,
  onToggle,
  onOpen,
  children,
}: SwarmGroupProps) {
  const pct = total ? Math.round((done / total) * 100) : 0;
  return (
    <div className={`swarm-group tone-${line.tone} ${selected ? "selected" : ""} ${hidden ? "is-hidden" : ""}`}>
      <div
        role="button"
        tabIndex={0}
        className="swarm-group-head"
        onClick={onOpen}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            onOpen();
          }
        }}
      >
        <button
          type="button"
          className="swarm-group-toggle"
          onClick={(e) => {
            e.stopPropagation();
            onToggle();
          }}
          aria-label={expanded ? "Collapse workers" : "Expand workers"}
          aria-expanded={expanded}
        >
          {expanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
        </button>
        <div className="agent-row-body">
          <div className="agent-row-top">
            <Layers size={12} className="swarm-group-icon" />
            <span className="agent-row-title">{title}</span>
            {hidden && <span className="agent-row-tag">hidden</span>}
            <span className="agent-row-time">
              {done}/{total}
            </span>
            {actions && (
              <span className="agent-row-actions" onClick={(e) => e.stopPropagation()}>
                {actions}
              </span>
            )}
          </div>
          <div className="swarm-progress">
            <span style={{ width: `${pct}%` }} />
          </div>
          <div className="agent-row-line">
            <span className="agent-row-label">{line.label}</span>
            <span className="agent-row-text">{line.text}</span>
          </div>
          <div className="agent-row-meta">
            <span>
              <FolderGit2 size={10} /> {project}
            </span>
          </div>
        </div>
      </div>
      {expanded && children && <div className="swarm-group-workers">{children}</div>}
    </div>
  );
}
