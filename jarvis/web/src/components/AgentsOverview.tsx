import { Cpu, Plus } from "lucide-react";
import { type AgentLine, type AttentionGroup, GROUP_LABEL, GROUP_ORDER } from "../utils/agentStatus";

export interface OverviewItem {
  key: string;
  title: string;
  /** Swarm title for a worker. */
  context?: string;
  line: AgentLine;
  machine: string;
  onOpen?: () => void;
}

interface AgentsOverviewProps {
  counts: Record<AttentionGroup, number>;
  /** Every agent (sessions and workers) plus swarms waiting on the user. */
  items: OverviewItem[];
  watcherHealth: string;
  opencodeUp: boolean;
  onLaunch: () => void;
}

/** What every agent is doing, when no session or swarm is open. */
export function AgentsOverview({ counts, items, watcherHealth, opencodeUp, onLaunch }: AgentsOverviewProps) {
  const needs = items.filter((i) => i.line.group === "needs");
  const working = items.filter((i) => i.line.group === "working");
  const byMachine = new Map<string, OverviewItem[]>();
  for (const i of working) {
    const m = i.machine || "Unassigned";
    byMachine.set(m, [...(byMachine.get(m) ?? []), i]);
  }
  const queued = items.filter((i) => i.line.group === "queued");

  return (
    <div className="agents-overview">
      <div className="agents-overview-head">
        <div>
          <div className="agents-overview-title">Agents</div>
          <div className="agents-overview-sub">
            <span className={`hud-dot ${opencodeUp ? "emerald" : "off"}`} />
            {opencodeUp ? "OpenCode online" : "OpenCode in standby"} · {watcherHealth}
          </div>
        </div>
        <button type="button" className="btn primary" onClick={onLaunch}>
          <Plus size={14} /> Launch agent or swarm
        </button>
      </div>

      <div className="agents-overview-stats">
        {GROUP_ORDER.map((g) => (
          <div key={g} className={`agents-overview-stat g-${g} ${counts[g] ? "" : "zero"}`}>
            <span className="agents-overview-stat-value">{counts[g]}</span>
            <span className="agents-overview-stat-label">{GROUP_LABEL[g]}</span>
          </div>
        ))}
      </div>

      {needs.length > 0 && (
        <section className="agents-overview-section">
          <div className="machine-section-label">Needs you</div>
          {needs.map((i) => (
            <OverviewRow key={i.key} item={i} />
          ))}
        </section>
      )}

      <section className="agents-overview-section">
        <div className="machine-section-label">Working, by machine</div>
        {byMachine.size === 0 && <div className="agents-overview-empty">Nothing is running right now.</div>}
        {Array.from(byMachine.entries()).map(([machine, list]) => (
          <div key={machine} className="agents-overview-machine">
            <div className="agents-overview-machine-name">
              <Cpu size={11} /> {machine}
              <span>{list.length}</span>
            </div>
            {list.map((i) => (
              <OverviewRow key={i.key} item={i} />
            ))}
          </div>
        ))}
      </section>

      {queued.length > 0 && (
        <section className="agents-overview-section">
          <div className="machine-section-label">Queued</div>
          {queued.map((i) => (
            <OverviewRow key={i.key} item={i} />
          ))}
        </section>
      )}
    </div>
  );
}

function OverviewRow({ item }: { item: OverviewItem }) {
  return (
    <button
      type="button"
      className={`agents-overview-row tone-${item.line.tone}`}
      onClick={item.onOpen}
      disabled={!item.onOpen}
    >
      <span className="agent-row-dot" />
      <span className="agents-overview-row-title">
        {item.title}
        {item.context && <span className="agents-overview-row-context"> · {item.context}</span>}
      </span>
      <span className="agents-overview-row-text">{item.line.text}</span>
    </button>
  );
}
