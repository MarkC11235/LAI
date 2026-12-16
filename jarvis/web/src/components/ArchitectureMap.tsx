import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ExternalLink, Network, Play, RefreshCw, RotateCw, Settings2, Square } from "lucide-react";
import { openSettings } from "../utils/openSettings";
import { api } from "../api";
import type {
  CodingPermission,
  CodingSessionSummary,
  Mission,
  RegistryModel,
  TelemetrySnapshot,
  Topology,
  TopologyNode,
  TopologyService,
  TopologyTraffic,
} from "../types";
import { type AgentBadge, agentsByNode, BADGE_STATE_LABEL } from "../utils/topologyAgents";

/** Live map of the LAI stack: clients → frontends → core services → cluster nodes. */

interface ArchitectureMapProps {
  telemetry: TelemetrySnapshot | null;
  missions?: Mission[];
  sessions?: CodingSessionSummary[];
  permissions?: CodingPermission[];
  models?: RegistryModel[];
  onInspectSession?: (sessionId: string) => void;
  onNotify: (text: string, kind?: "info" | "ok" | "error") => void;
}

interface Box {
  id: string;
  x: number;
  y: number;
  w: number;
  h: number;
  up: boolean | null;
}

const COLS = {
  clients: { x: 12, w: 150, title: "CLIENTS · TAILSCALE" },
  frontend: { x: 226, w: 196, title: "FRONTENDS · 127.0.0.1" },
  core: { x: 500, w: 204, title: "CORE SERVICES · 127.0.0.1" },
  nodes: { x: 786, w: 382, title: "CLUSTER NODES" },
};
const WIDTH = 1180;
const TOP = 40;
const SVC_H = 50;
const SVC_GAP = 12;
const NODE_GAP = 14;
const CARD_ROW = 30;
const REFRESH_MIN_MS = 4000;
const TRAFFIC_POLL_MS = 2000;

function clip(text: string, max: number): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

const CHIP_H = 20;
const CHIP_GAP = 6;
const NO_AGENTS: AgentBadge[] = [];

interface ChipPos {
  badge: AgentBadge;
  x: number;
  y: number;
  w: number;
  text: string;
}

/** Lay agent chips out in rows inside a node, relative to the block's top-left. */
function chipLayout(badges: AgentBadge[], width: number, showTarget: boolean): { chips: ChipPos[]; height: number } {
  const chips: ChipPos[] = [];
  let x = 0;
  let y = 0;
  for (const badge of badges) {
    const raw = `${showTarget && badge.target ? `${badge.target} ` : ""}${badge.label} · ${BADGE_STATE_LABEL[badge.state]}`;
    const text = clip(raw, Math.floor((width - 26) / 6.1));
    const w = Math.min(width, 24 + text.length * 6.1);
    if (x > 0 && x + w > width) {
      x = 0;
      y += CHIP_H + CHIP_GAP;
    }
    chips.push({ badge, x, y, w, text });
    x += w + CHIP_GAP;
  }
  return { chips, height: badges.length ? y + CHIP_H : 0 };
}

function agentBlockHeight(n: TopologyNode, badges: AgentBadge[]): number {
  if (!badges.length) return 0;
  return 14 + chipLayout(badges, COLS.nodes.w - 28, n.cards.length > 1).height;
}

function nodeHeight(n: TopologyNode, badges: AgentBadge[]): number {
  const base = 50;
  const cards = Math.max(1, n.cards.length) * CARD_ROW;
  const ram = n.ram_total_gb ? 22 : 0;
  const extra = n.extra_models && n.extra_models.length > 0 ? 18 : 0;
  return base + cards + ram + extra + agentBlockHeight(n, badges) + 8;
}

/** Swap nearly full means the node is short of RAM: flag it. */
function swapClass(n: TopologyNode): string {
  if (!n.swap_total_gb) return "";
  const pct = (n.swap_used_gb ?? 0) / n.swap_total_gb;
  return pct >= 0.9 ? "arch-warn hot" : pct >= 0.6 ? "arch-warn" : "";
}

function statusColor(up: boolean | null): string {
  if (up === null) return "var(--text-dim)";
  return up ? "var(--emerald)" : "var(--crimson)";
}

function layout(topo: Topology, agents: Map<string, AgentBadge[]>): { boxes: Map<string, Box>; height: number } {
  const boxes = new Map<string, Box>();
  const place = (list: TopologyService[], col: { x: number; w: number }) => {
    list.forEach((s, i) => {
      boxes.set(s.id, { id: s.id, x: col.x, y: TOP + i * (SVC_H + SVC_GAP), w: col.w, h: SVC_H, up: s.up });
    });
    return TOP + list.length * (SVC_H + SVC_GAP) - SVC_GAP;
  };
  const frontBottom = place(topo.services.filter((s) => s.layer === "frontend"), COLS.frontend);
  const coreBottom = place(topo.services.filter((s) => s.layer === "core"), COLS.core);
  let y = TOP;
  for (const n of topo.nodes) {
    const h = nodeHeight(n, agents.get(n.id) ?? NO_AGENTS);
    boxes.set(n.id, { id: n.id, x: COLS.nodes.x, y, w: COLS.nodes.w, h, up: n.up });
    y += h + NODE_GAP;
  }
  const nodesBottom = y - NODE_GAP;
  boxes.set(topo.clients.id, {
    id: topo.clients.id,
    x: COLS.clients.x,
    y: TOP,
    w: COLS.clients.w,
    h: frontBottom - TOP,
    up: true,
  });
  return { boxes, height: Math.max(frontBottom, coreBottom, nodesBottom) + 16 };
}

/** Spread each box's edge endpoints along its side so lines don't pile up. */
function edgePorts(topo: Topology, boxes: Map<string, Box>): Map<number, { y1: number; y2: number }> {
  const outgoing = new Map<string, number[]>();
  const incoming = new Map<string, number[]>();
  topo.edges.forEach((e, i) => {
    if (!boxes.has(e.from) || !boxes.has(e.to)) return;
    outgoing.set(e.from, [...(outgoing.get(e.from) ?? []), i]);
    incoming.set(e.to, [...(incoming.get(e.to) ?? []), i]);
  });
  const ports = new Map<number, { y1: number; y2: number }>();
  const spread = (list: number[], box: Box, key: "y1" | "y2", other: (i: number) => Box) => {
    const sorted = [...list].sort((a, b) => other(a).y - other(b).y);
    const pad = Math.min(12, box.h / 4);
    sorted.forEach((idx, k) => {
      const y = sorted.length === 1 ? box.y + box.h / 2 : box.y + pad + ((box.h - 2 * pad) * k) / (sorted.length - 1);
      const cur = ports.get(idx) ?? { y1: 0, y2: 0 };
      cur[key] = y;
      ports.set(idx, cur);
    });
  };
  for (const [id, list] of outgoing) spread(list, boxes.get(id)!, "y1", (i) => boxes.get(topo.edges[i].to)!);
  for (const [id, list] of incoming) spread(list, boxes.get(id)!, "y2", (i) => boxes.get(topo.edges[i].from)!);
  return ports;
}

export function ArchitectureMap({
  telemetry,
  missions = [],
  sessions = [],
  permissions = [],
  models = [],
  onInspectSession,
  onNotify,
}: ArchitectureMapProps) {
  const [topo, setTopo] = useState<Topology | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [traffic, setTraffic] = useState<TopologyTraffic | null>(null);
  const lastFetch = useRef(0);
  const agents = useMemo(
    () => (topo ? agentsByNode(topo, missions, sessions, permissions, models) : NO_AGENT_MAP),
    [topo, missions, sessions, permissions, models],
  );
  const inFlight = useRef(false);

  const load = useCallback(async (force = false) => {
    const now = Date.now();
    if (inFlight.current || (!force && now - lastFetch.current < REFRESH_MIN_MS)) return;
    inFlight.current = true;
    lastFetch.current = now;
    try {
      setTopo(await api.getTopology());
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      inFlight.current = false;
    }
  }, []);

  // Refresh when a telemetry push arrives, and on a slow timer as a fallback.
  useEffect(() => {
    void load(false);
  }, [load, telemetry?.ts]);
  // Live traffic: poll only while this map is mounted and the page is visible.
  useEffect(() => {
    let stopped = false;
    let busy = false;
    const poll = async () => {
      if (busy || document.visibilityState !== "visible") return;
      busy = true;
      try {
        const t = await api.getTopologyTraffic();
        if (!stopped) setTraffic(t);
      } catch {
        if (!stopped) setTraffic(null);
      } finally {
        busy = false;
      }
    };
    void poll();
    const t = window.setInterval(() => void poll(), TRAFFIC_POLL_MS);
    return () => {
      stopped = true;
      clearInterval(t);
    };
  }, []);
  useEffect(() => {
    void load(true);
    const t = window.setInterval(() => void load(false), 15000);
    return () => clearInterval(t);
  }, [load]);


  const control = async (svc: TopologyService, action: "start" | "stop" | "restart") => {
    if (action !== "start" && !window.confirm(`${action === "stop" ? "Stop" : "Restart"} ${svc.label}?`)) return;
    setBusy(svc.id);
    onNotify(`${action[0].toUpperCase()}${action.slice(1)}ing ${svc.label}...`, "info");
    try {
      await api.controlService(svc.id, action);
      onNotify(`${svc.label}: ${action} done`, "ok");
    } catch (err) {
      onNotify(`${svc.label} ${action} failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setBusy(null);
      void load(true);
    }
  };

  if (!topo) {
    return (
      <div className="hud-card arch-card">
        <div className="hud-label">
          <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <Network size={13} /> LAI ARCHITECTURE
          </span>
        </div>
        <div style={{ fontSize: 12, color: error ? "var(--crimson)" : "var(--text-muted)", padding: 12 }}>
          {error ? `Topology unavailable: ${error}` : "Mapping the stack..."}
        </div>
      </div>
    );
  }

  const services = new Map(topo.services.map((s) => [s.id, s]));
  const nodes = new Map(topo.nodes.map((n) => [n.id, n]));
  const upCount = topo.services.filter((s) => s.up).length;
  const nodesUp = topo.nodes.filter((n) => n.up).length;
  const generating = traffic ? Object.values(traffic.models).filter((m) => (m.processing ?? 0) > 0).length : 0;


  return (
    <div className="hud-card arch-card">
      <div className="hud-label">
        <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <Network size={13} /> LAI ARCHITECTURE · LIVE
        </span>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <span className={`pill ${upCount === topo.services.length ? "emerald" : "muted"}`} style={{ fontSize: 10 }}>
            {upCount}/{topo.services.length} SERVICES
          </span>
          <span className={`pill ${nodesUp === topo.nodes.length ? "emerald" : "muted"}`} style={{ fontSize: 10 }}>
            {nodesUp}/{topo.nodes.length} NODES
          </span>
          {traffic && (
            <span
              className={`pill ${generating > 0 ? "amber" : "muted"}`}
              style={{ fontSize: 10 }}
              title="Models generating right now (from llama.cpp /slots)"
            >
              {generating > 0 ? `${generating} GENERATING` : "IDLE"}
            </span>
          )}
          <button type="button" className="btn ghost sm" onClick={() => void load(true)} title="Refresh map">
            <RefreshCw size={12} />
          </button>
        </div>
      </div>

      <div className="arch-scroll">
        <ArchitectureDiagram
          topo={topo}
          selected={selected}
          hovered={hovered}
          busy={busy}
          onSelect={(id) => setSelected((cur) => (id === null || cur === id ? null : id))}
          onHover={setHovered}
          agents={agents}
          onAgent={onInspectSession}
          traffic={traffic}
        />
      </div>

      <div className="arch-legend">
        <span><i style={{ background: "var(--emerald)" }} /> up</span>
        <span><i style={{ background: "var(--crimson)" }} /> down</span>
        <span><i style={{ background: "var(--cyan)" }} /> ◆ J.A.R.V.I.S.&apos;s model</span>
        <span>Moving dashes: a request in progress. Dashed lines: one end is down. Click a box for details.</span>
      </div>

      {selected && (
        <Inspector
          topo={topo}
          service={services.get(selected) ?? null}
          node={nodes.get(selected) ?? null}
          busy={busy}
          agents={agents.get(selected) ?? NO_AGENTS}
          onAgent={onInspectSession}
          onControl={(s, a) => void control(s, a)}
          onClose={() => setSelected(null)}
        />
      )}
    </div>
  );
}

interface Flow {
  /** A request is in progress on this edge right now. */
  active: boolean;
  label?: string;
  title?: string;
}

/**
 * Which edges carry traffic. llama-swap → node: a model there is generating (or
 * finished requests in the last minute). J.A.R.V.I.S. → llama-swap: its own calls.
 * OpenCode → llama-swap: a coding agent is running. Other callers can't be told
 * apart, since llama-swap doesn't log who sent a request.
 */
function activeFlows(
  topo: Topology,
  traffic: TopologyTraffic | null,
  agents: Map<string, AgentBadge[]>,
): Map<string, Flow> {
  const flows = new Map<string, Flow>();
  if (!traffic) return flows;
  for (const n of topo.nodes) {
    const t = traffic.nodes[n.id];
    if (!t) continue;
    const r = t.recent;
    if (t.processing) {
      const busy = t.models.filter((m) => (traffic.models[m]?.processing ?? 0) > 0);
      flows.set(`llama-swap>${n.id}`, {
        active: true,
        // The gap between columns fits ~12 characters.
        label: r?.last_tps ? `▶ ${Math.round(r.last_tps)} tok/s` : "▶ generating",
        title: `Generating: ${busy.join(", ")}${r?.last_tps ? ` (last request ${r.last_tps} tok/s)` : ""}`,
      });
    } else if (r && r.requests > 0) {
      flows.set(`llama-swap>${n.id}`, {
        active: false,
        label: `${r.requests} req/min`,
        title: `${r.requests} requests, ${r.output_tokens} output tokens in the last ${traffic.window_s}s`,
      });
    }
  }
  if (traffic.jarvis_inflight > 0) {
    flows.set("jarvis>llama-swap", {
      active: true,
      title: `J.A.R.V.I.S. calling ${traffic.jarvis_models.join(", ")}`,
    });
  }
  const coding = [...agents.values()].flat().filter((a) => a.state === "running");
  if (coding.length > 0) {
    flows.set("opencode>llama-swap", { active: true, title: `${coding.length} coding agent(s) running` });
  }
  return flows;
}

interface ArchitectureDiagramProps {
  topo: Topology;
  selected?: string | null;
  hovered?: string | null;
  busy?: string | null;
  onSelect?: (id: string | null) => void;
  onHover?: (id: string | null) => void;
  /** Live coding agents per node id (see utils/topologyAgents). */
  agents?: Map<string, AgentBadge[]>;
  onAgent?: (sessionId: string) => void;
  /** Live request traffic (see jarvis/server/traffic.py); null hides pulses. */
  traffic?: TopologyTraffic | null;
}

const NO_AGENT_MAP = new Map<string, AgentBadge[]>();

/** The map itself: pure SVG from a topology, so it can render without a server. */
export function ArchitectureDiagram({
  topo,
  selected = null,
  hovered = null,
  busy = null,
  onSelect,
  onHover,
  agents = NO_AGENT_MAP,
  onAgent,
  traffic = null,
}: ArchitectureDiagramProps) {
  const geo = useMemo(() => layout(topo, agents), [topo, agents]);
  const ports = useMemo(() => edgePorts(topo, geo.boxes), [topo, geo]);
  const focus = hovered ?? selected;
  const flows = useMemo(() => activeFlows(topo, traffic, agents), [topo, traffic, agents]);
  const upOf = (id: string): boolean | null => geo.boxes.get(id)?.up ?? null;
  const boxProps = (id: string, label: string) => ({
    role: "button",
    tabIndex: 0,
    "aria-label": label,
    className: `arch-box ${selected === id ? "selected" : ""}`,
    onClick: () => onSelect?.(id),
    onKeyDown: (e: React.KeyboardEvent) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        onSelect?.(id);
      }
    },
    onMouseEnter: () => onHover?.(id),
    onMouseLeave: () => onHover?.(null),
  });

  return (
    <svg
      className="arch-svg"
      viewBox={`0 0 ${WIDTH} ${geo.height}`}
      style={{ minWidth: 900 }}
      onClick={(e) => {
        if (e.target === e.currentTarget) onSelect?.(null);
      }}
    >
      <defs>
        <marker id="arch-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M0,0 L8,4 L0,8 z" fill="var(--cyan-dim)" />
        </marker>
      </defs>

      {Object.values(COLS).map((c) => (
        <text key={c.title} x={c.x} y={22} className="arch-col-title">
          {c.title}
        </text>
      ))}

      {/* Edges first, so boxes draw over their ends. */}
      {topo.edges.map((e, i) => {
        const a = geo.boxes.get(e.from);
        const b = geo.boxes.get(e.to);
        const p = ports.get(i);
        if (!a || !b || !p) return null;
        const live = upOf(e.from) !== false && upOf(e.to) !== false;
        const hot = focus !== null && (e.from === focus || e.to === focus);
        const dim = focus !== null && !hot;
        let d: string;
        let lx: number;
        let ly: number;
        if (a.x === b.x) {
          // Same column: loop out to the left.
          const x = a.x;
          d = `M${x},${p.y1} C${x - 36},${p.y1} ${x - 36},${p.y2} ${x},${p.y2}`;
          lx = x - 30;
          ly = (p.y1 + p.y2) / 2;
        } else {
          const x1 = a.x + a.w;
          const x2 = b.x;
          const mx = (x1 + x2) / 2;
          d = `M${x1},${p.y1} C${mx},${p.y1} ${mx},${p.y2} ${x2 - 2},${p.y2}`;
          lx = mx;
          ly = (p.y1 + p.y2) / 2 - 4;
        }
        const flow = flows.get(`${e.from}>${e.to}`);
        const toNode = e.from === "llama-swap" && e.to.startsWith("node:");
        const showLabel = hot || e.from === topo.clients.id || toNode || Boolean(flow?.label);
        return (
          <g
            key={`${e.from}-${e.to}`}
            className={`arch-edge ${live ? "live" : "dead"} ${hot ? "hot" : ""} ${dim ? "dim" : ""} ${
              flow ? (flow.active ? "flowing" : "recent") : ""
            }`}
          >
            <path d={d} markerEnd="url(#arch-arrow)">
              <title>{`${e.from} → ${e.to}: ${e.label}${flow?.title ? `\n${flow.title}` : ""}`}</title>
            </path>
            {flow?.active && <path d={d} className="arch-flow" />}
            {showLabel && (
              <text x={lx} y={ly} textAnchor="middle" className={`arch-edge-label ${flow?.active ? "flowing" : ""}`}>
                {flow?.label ?? e.label}
              </text>
            )}
          </g>
        );
      })}

      {/* Clients */}
      {(() => {
        const b = geo.boxes.get(topo.clients.id)!;
        return (
          <g {...boxProps(topo.clients.id, "Clients")}>
            <rect x={b.x} y={b.y} width={b.w} height={b.h} rx={10} className="arch-rect clients" />
            <text x={b.x + b.w / 2} y={b.y + b.h / 2 - 14} textAnchor="middle" className="arch-title">
              {topo.clients.label}
            </text>
            <text x={b.x + b.w / 2} y={b.y + b.h / 2 + 4} textAnchor="middle" className="arch-sub">
              Tailscale HTTPS
            </text>
            <text x={b.x + b.w / 2} y={b.y + b.h / 2 + 18} textAnchor="middle" className="arch-mono">
              {clip(topo.tailscale_dns?.split(".")[0] ?? "tailnet", 20)}
            </text>
          </g>
        );
      })()}

      {/* Services */}
      {topo.services.map((s) => {
        const b = geo.boxes.get(s.id)!;
        return (
          <g key={s.id} {...boxProps(s.id, `${s.label} ${s.up ? "up" : "down"}`)}>
            <rect
              x={b.x}
              y={b.y}
              width={b.w}
              height={b.h}
              rx={8}
              className={`arch-rect ${s.layer} ${s.up === false ? "down" : ""} ${busy === s.id ? "busy" : ""}`}
            />
            <circle cx={b.x + 14} cy={b.y + 17} r={4.5} fill={statusColor(s.up)} />
            <text x={b.x + 26} y={b.y + 21} className={`arch-title ${s.up === false ? "off" : ""}`}>
              {s.label}
              <tspan className="arch-mono" dx={6}>:{s.port}</tspan>
            </text>
            <text x={b.x + 14} y={b.y + 38} className="arch-sub">
              {clip(s.detail && s.id === "llama-swap" ? s.detail : s.role, Math.floor(b.w / 6.2))}
            </text>
            <title>{`${s.label} — ${s.role}\n${s.url}${s.remote_url ? `\n${s.remote_url}` : ""}${s.detail ? `\n${s.detail}` : ""}`}</title>
          </g>
        );
      })}

      {/* Nodes */}
      {topo.nodes.map((n) => {
        const b = geo.boxes.get(n.id)!;
        let y = b.y + 48;
        return (
          <g key={n.id} {...boxProps(n.id, `${n.label} ${n.up ? "online" : "offline"}`)}>
            <rect x={b.x} y={b.y} width={b.w} height={b.h} rx={10} className={`arch-rect node ${n.up ? "" : "down"}`} />
            <circle cx={b.x + 14} cy={b.y + 18} r={5} fill={statusColor(n.up)} />
            <text x={b.x + 26} y={b.y + 22} className={`arch-title ${n.up ? "" : "off"}`}>
              {n.label}
              <tspan className="arch-sub" dx={8}>{n.role}</tspan>
            </text>
            <text x={b.x + b.w - 12} y={b.y + 22} textAnchor="end" className="arch-mono">
              {n.link}
            </text>
            <text x={b.x + 14} y={b.y + 38} className="arch-sub">
              {clip(n.cpu ?? (n.up ? "llama-swap reachable" : "unreachable"), 60)}
            </text>
            {(n.cards.length > 0 ? n.cards : [null]).map((c, i) => {
              const rowY = y + i * CARD_ROW;
              if (!c) {
                return (
                  <text key="none" x={b.x + 14} y={rowY + 16} className="arch-sub">
                    No GPU cards in its registry
                  </text>
                );
              }
              const cap = c.capacity_gb ?? 0;
              const pct = cap > 0 ? Math.min(1, c.used_gb / cap) : 0;
              const barX = b.x + 74;
              const barW = 110;
              return (
                <g key={c.id}>
                  <text x={b.x + 14} y={rowY + 15} className={`arch-mono ${c.jarvis ? "jarvis" : ""}`}>
                    {c.id}
                  </text>
                  <rect x={barX} y={rowY + 6} width={barW} height={10} rx={3} className="arch-bar-bg" />
                  <rect
                    x={barX}
                    y={rowY + 6}
                    width={barW * pct}
                    height={10}
                    rx={3}
                    className={`arch-bar ${c.jarvis ? "jarvis" : ""}`}
                  />
                  <text x={barX + barW + 8} y={rowY + 15} className="arch-mono">
                    {c.used_gb.toFixed(0)}/{cap.toFixed(0)}G
                  </text>
                  <text x={barX + barW + 64} y={rowY + 15} className={`arch-model ${c.model_id ? "" : "idle"}`}>
                    {c.jarvis ? "◆ " : ""}
                    {clip(c.model_id ?? "idle", 20)}
                  </text>
                  {c.model_id && (traffic?.models[c.model_id]?.processing ?? 0) > 0 && (
                    <circle cx={b.x + b.w - 14} cy={rowY + 11} r={4} className="arch-gen-dot">
                      <title>Generating now</title>
                    </circle>
                  )}
                </g>
              );
            })}
            {(() => {
              y += Math.max(1, n.cards.length) * CARD_ROW;
              const parts = [];
              if (n.extra_models && n.extra_models.length > 0) {
                parts.push(
                  <text key="extra" x={b.x + 14} y={y + 12} className="arch-sub">
                    {clip(`also loaded: ${n.extra_models.join(", ")}`, 60)}
                  </text>,
                );
                y += 18;
              }
              if (n.ram_total_gb) {
                const pct = Math.min(1, (n.ram_used_gb ?? 0) / n.ram_total_gb);
                parts.push(
                  <g key="ram">
                    <text x={b.x + 14} y={y + 14} className="arch-mono">RAM</text>
                    <rect x={b.x + 74} y={y + 5} width={110} height={10} rx={3} className="arch-bar-bg" />
                    <rect x={b.x + 74} y={y + 5} width={110 * pct} height={10} rx={3} className="arch-bar ram" />
                    <text x={b.x + 192} y={y + 14} className="arch-mono">
                      {(n.ram_used_gb ?? 0).toFixed(0)}/{n.ram_total_gb.toFixed(0)}G
                      {n.swap_total_gb ? (
                        <tspan className={swapClass(n)}>
                          {` · swap ${(n.swap_used_gb ?? 0).toFixed(0)}/${n.swap_total_gb.toFixed(0)}G`}
                        </tspan>
                      ) : null}
                      {n.cpu_pct !== null ? ` · CPU ${Math.round(n.cpu_pct)}%` : ""}
                    </text>
                  </g>,
                );
              }
              return parts;
            })()}
            {(() => {
              const badges = agents.get(n.id) ?? NO_AGENTS;
              if (!badges.length) return null;
              const blockTop = b.y + b.h - 8 - agentBlockHeight(n, badges);
              const { chips } = chipLayout(badges, b.w - 28, n.cards.length > 1);
              return (
                <g>
                  <line x1={b.x + 14} x2={b.x + b.w - 14} y1={blockTop + 4} y2={blockTop + 4} className="arch-divider" />
                  {chips.map((c) => {
                    const x = b.x + 14 + c.x;
                    const y = blockTop + 14 + c.y;
                    const open = (e: React.SyntheticEvent) => {
                      e.stopPropagation();
                      if (c.badge.sessionId) onAgent?.(c.badge.sessionId);
                    };
                    return (
                      <g
                        key={c.badge.key}
                        className={`arch-agent ${c.badge.state} ${c.badge.sessionId ? "" : "nosession"}`}
                        role="button"
                        tabIndex={0}
                        aria-label={c.badge.title}
                        onClick={open}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            open(e);
                          }
                        }}
                      >
                        <rect x={x} y={y} width={c.w} height={CHIP_H} rx={CHIP_H / 2} />
                        <circle cx={x + 10} cy={y + CHIP_H / 2} r={3.5} />
                        <text x={x + 18} y={y + 14}>{c.text}</text>
                        <title>{`${c.badge.title}${c.badge.sessionId ? "\nClick to open the session" : ""}`}</title>
                      </g>
                    );
                  })}
                </g>
              );
            })()}
          </g>
        );
      })}
    </svg>
  );
}

function Inspector({
  topo,
  service,
  node,
  busy,
  agents,
  onAgent,
  onControl,
  onClose,
}: {
  topo: Topology;
  service: TopologyService | null;
  node: TopologyNode | null;
  busy: string | null;
  agents: AgentBadge[];
  onAgent?: (sessionId: string) => void;
  onControl: (s: TopologyService, action: "start" | "stop" | "restart") => void;
  onClose: () => void;
}) {
  const rows: [string, React.ReactNode][] = [];
  let title = topo.clients.label;
  let up: boolean | null = true;
  if (service) {
    title = `${service.label} :${service.port}`;
    up = service.up;
    rows.push(["Role", service.role], ["Local", <code key="l">{service.url}</code>]);
    rows.push([
      "Tailscale",
      service.remote_url ? (
        <a key="r" href={service.remote_url} target="_blank" rel="noreferrer">
          {service.remote_url} <ExternalLink size={10} />
        </a>
      ) : (
        "loopback only"
      ),
    ]);
    if (service.detail) rows.push(["Detail", service.detail]);
    const callers = topo.edges.filter((e) => e.to === service.id).map((e) => `${e.from} (${e.label})`);
    const calls = topo.edges.filter((e) => e.from === service.id).map((e) => `${e.to} (${e.label})`);
    if (callers.length) rows.push(["Called by", callers.join(", ")]);
    if (calls.length) rows.push(["Calls", calls.join(", ")]);
  } else if (node) {
    title = node.label;
    up = node.up;
    rows.push(["Role", node.role], ["Link", node.link]);
    if (node.url) rows.push(["llama-swap", <code key="u">{node.url}</code>]);
    if (node.cpu) rows.push(["CPU", node.cpu]);
    if (node.ram_total_gb) {
      rows.push([
        "Memory",
        `RAM ${(node.ram_used_gb ?? 0).toFixed(1)}/${node.ram_total_gb.toFixed(1)} GiB${
          node.swap_total_gb ? ` · swap ${(node.swap_used_gb ?? 0).toFixed(1)}/${node.swap_total_gb.toFixed(1)} GiB` : ""
        }${node.cpu_pct !== null ? ` · CPU ${Math.round(node.cpu_pct)}%` : ""}${
          node.cpu_threads ? ` of ${node.cpu_threads} threads` : ""
        }`,
      ]);
    } else if (node.key !== "local" && node.up) {
      rows.push(["Memory", "not reported (this peer's llama-swap has no /metrics)"]);
    }
    for (const c of node.cards) {
      rows.push([
        c.id,
        `${c.model_name ?? c.model_id ?? "idle"} · ${c.used_gb.toFixed(1)}/${(c.capacity_gb ?? 0).toFixed(1)} GiB${
          c.temp_c !== null ? ` · ${c.temp_c}°C` : ""
        }${c.power_w !== null ? ` · ${c.power_w} W` : ""}${c.jarvis ? " · J.A.R.V.I.S." : ""}`,
      ]);
    }
    // Where this machine's models are assigned: one click to the right setting.
    const targets = node.key === "local" ? node.cards.map((c) => c.id) : [node.key.toUpperCase()];
    rows.push([
      "Settings",
      <span key="s" style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
        {targets.map((t) => (
          <button
            key={t}
            type="button"
            className="btn ghost sm"
            onClick={() => openSettings(`agent_models_by_target:${t}`)}
            title={`Choose the coding agent model and task size for ${t}`}
          >
            <Settings2 size={11} /> Agent model on {t}
          </button>
        ))}
        {node.cards.some((c) => c.jarvis) && (
          <button
            type="button"
            className="btn ghost sm"
            onClick={() => openSettings("default_model")}
            title="Choose the model J.A.R.V.I.S. himself uses"
          >
            <Settings2 size={11} /> J.A.R.V.I.S.&apos;s model
          </button>
        )}
      </span>,
    ]);
    rows.push([
      "Agents",
      agents.length === 0 ? (
        "none active"
      ) : (
        <span key="a" style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
          {agents.map((a) => (
            <button
              key={a.key}
              type="button"
              className="btn ghost sm"
              disabled={!a.sessionId}
              onClick={() => a.sessionId && onAgent?.(a.sessionId)}
              title={a.title}
            >
              <span className={`arch-agent-dot ${a.state}`} /> {a.target ? `${a.target} · ` : ""}
              {a.label} · {BADGE_STATE_LABEL[a.state]}
            </button>
          ))}
        </span>
      ),
    ]);
  } else {
    rows.push(["Access", topo.clients.detail]);
    if (topo.tailscale_dns) rows.push(["Host", <code key="d">{topo.tailscale_dns}</code>]);
  }

  return (
    <div className="arch-inspector">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
        <strong style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span className="hud-dot" style={{ background: statusColor(up) }} />
          {title}
        </strong>
        <div style={{ display: "flex", gap: 6 }}>
          {service?.controllable &&
            (service.up ? (
              <>
                {service.id !== "ldr" && (
                  <button type="button" className="btn ghost sm" disabled={busy !== null} onClick={() => onControl(service, "restart")}>
                    <RotateCw size={12} /> Restart
                  </button>
                )}
                <button type="button" className="btn danger sm" disabled={busy !== null} onClick={() => onControl(service, "stop")}>
                  <Square size={12} /> Stop
                </button>
              </>
            ) : (
              <button type="button" className="btn sm" disabled={busy !== null} onClick={() => onControl(service, "start")}>
                <Play size={12} /> Start
              </button>
            ))}
          <button type="button" className="btn ghost sm" onClick={onClose}>
            Close
          </button>
        </div>
      </div>
      <dl className="arch-dl">
        {rows.map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}
