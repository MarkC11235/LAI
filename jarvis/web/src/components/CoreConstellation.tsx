import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { JarvisCore } from "../core/JarvisCore";
import { useTopology, useTopologyTraffic } from "../hooks/useTopology";
import { type AgentBadge, agentsByNode, BADGE_STATE_LABEL } from "../utils/topologyAgents";
import type {
  CodingPermission,
  CodingSessionSummary,
  CoordinatorTurn,
  CoreState,
  GpuTelemetry,
  Mission,
  RegistryModel,
  TopologyNode,
  TopologyTraffic,
} from "../types";
import type { MicControlHandlers } from "./VoiceFocusHud";

interface CoreConstellationProps {
  coreState: CoreState;
  getAudioLevel: () => number;
  getSpectrum: () => Uint8Array | null;
  gpus: GpuTelemetry[];
  /** Telemetry push time, so the topology refreshes with it. */
  telemetryTs?: number;
  missions: Mission[];
  sessions: CodingSessionSummary[];
  permissions: CodingPermission[];
  models: RegistryModel[];
  /** His background turns (reviews, answers), shown on his link. */
  coordinatorTurns?: CoordinatorTurn[];
  /** Tap or hold the core to talk, as on the rest of the HUD. */
  coreHandlers: MicControlHandlers;
  onOpenMachine?: (key: string) => void;
  onInspectSession?: (sessionId: string) => void;
}

const CARD_W = 168;
const CARD_H = 86;
const CARD_W_NARROW = 128;
const CARD_H_NARROW = 64;
/** Strands drawn per machine; the rest are counted on its chip row. */
const MAX_STRANDS = 5;
const MAX_CHIPS = 4;
const STRAND_GAP = 11;

/** The core's colour per state, matching the title-bar core. */
const STATE_COLOR: Record<CoreState, string> = {
  idle: "var(--cyan)",
  speaking: "var(--cyan)",
  listening: "var(--emerald)",
  thinking: "var(--amber)",
  loading: "var(--amber)",
  alert: "var(--crimson)",
};

interface Pt {
  x: number;
  y: number;
}

interface Placed {
  node: TopologyNode;
  /** Card centre. */
  e: Pt;
  /** Where the link leaves the core's rim. */
  s: Pt;
  /** Quadratic control point of the machine link. */
  c: Pt;
  /** Unit normal to the link, for fanning strands either side. */
  n: Pt;
}

/**
 * Spread n machines over an arc centred on the top, leaving the bottom free for
 * the status line: 1 on top, 2 left and right, more fanned up to ±135°.
 */
function anglesFor(n: number): number[] {
  if (n <= 0) return [];
  if (n === 1) return [0];
  const span = n === 2 ? 90 : Math.min(135, 45 * (n - 1));
  return Array.from({ length: n }, (_, i) => -span + (2 * span * i) / (n - 1));
}

function shortModel(id: string | null | undefined): string {
  if (!id) return "idle";
  return id.replace("-mtp", "").replace(/^[^/]+\//, "");
}

function quad(s: Pt, c: Pt, e: Pt): string {
  return `M ${s.x.toFixed(1)} ${s.y.toFixed(1)} Q ${c.x.toFixed(1)} ${c.y.toFixed(1)} ${e.x.toFixed(1)} ${e.y.toFixed(1)}`;
}

/** Offsets for k strands, alternating sides of the machine link: +1, -1, +2, -2, ... */
function strandOffsets(k: number): number[] {
  return Array.from({ length: k }, (_, i) => (i % 2 === 0 ? 1 : -1) * Math.ceil((i + 1) / 2) * STRAND_GAP);
}

/** Seconds per dash cycle: faster with more tokens per second, within limits. */
function flowSeconds(tps: number | null | undefined): number {
  if (!tps || tps <= 0) return 1.6;
  return Math.max(0.45, Math.min(2.4, 30 / tps));
}

function fmtElapsed(startedAt: number): string {
  const secs = Math.max(0, Math.round(Date.now() / 1000 - startedAt));
  return secs < 60 ? `${secs}s` : `${Math.floor(secs / 60)} min`;
}

function machineLive(node: TopologyNode, traffic: TopologyTraffic | null): boolean {
  return Boolean(traffic?.nodes[node.id]?.processing);
}

/** J.A.R.V.I.S. in the middle with every machine around him, linked by live connections. */
export function CoreConstellation({
  coreState,
  getAudioLevel,
  getSpectrum,
  gpus,
  telemetryTs,
  missions,
  sessions,
  permissions,
  models,
  coordinatorTurns = [],
  coreHandlers,
  onOpenMachine,
  onInspectSession,
}: CoreConstellationProps) {
  const { topo } = useTopology(telemetryTs);
  const traffic = useTopologyTraffic();
  const stageRef = useRef<HTMLDivElement | null>(null);
  const [box, setBox] = useState({ w: 0, h: 0 });
  // Re-render each second while background turns run, so their elapsed time moves.
  const [, setTick] = useState(0);
  useEffect(() => {
    if (coordinatorTurns.length === 0) return;
    const t = window.setInterval(() => setTick((v) => v + 1), 1000);
    return () => clearInterval(t);
  }, [coordinatorTurns.length]);

  useLayoutEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const measure = () => setBox({ w: el.clientWidth, h: el.clientHeight });
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const agents = useMemo(
    () => (topo ? agentsByNode(topo, missions, sessions, permissions, models) : new Map<string, AgentBadge[]>()),
    [topo, missions, sessions, permissions, models],
  );

  const narrow = box.w > 0 && box.w < 640;
  const cardW = narrow ? CARD_W_NARROW : CARD_W;
  const cardH = narrow ? CARD_H_NARROW : CARD_H;
  const nodes = topo?.nodes ?? [];
  // The core shrinks when the stage is small, but never below a readable size.
  const coreSize = Math.round(Math.max(140, Math.min(260, box.w * 0.3, box.h * 0.42)));
  const cx = box.w / 2;
  const cy = box.h * 0.5;
  // Far enough out to clear the core, but not flung to the edges of a wide screen.
  const clamp = (lo: number, v: number, hi: number) => Math.max(lo, Math.min(v, hi));
  const rx = clamp(coreSize / 2 + cardW / 2 + 24, coreSize * 1.6, box.w / 2 - cardW / 2 - 12);
  const ry = clamp(coreSize / 2 + cardH / 2 + 16, coreSize * 1.1, box.h / 2 - cardH / 2 - 10);

  const placed: Placed[] = useMemo(() => {
    const angles = anglesFor(nodes.length);
    const r = coreSize / 2 - 6;
    return nodes.map((node, i) => {
      const a = (angles[i] * Math.PI) / 180;
      const e = { x: cx + rx * Math.sin(a), y: cy - ry * Math.cos(a) };
      const len = Math.hypot(e.x - cx, e.y - cy) || 1;
      const u = { x: (e.x - cx) / len, y: (e.y - cy) / len };
      const s = { x: cx + u.x * r, y: cy + u.y * r };
      const n = { x: -u.y, y: u.x };
      // A gentle bow, always to the same side, so links read as orbiting.
      const bow = len * 0.08;
      const c = { x: (s.x + e.x) / 2 + n.x * bow, y: (s.y + e.y) / 2 + n.y * bow };
      return { node, e, s, c, n };
    });
  }, [nodes, cx, cy, rx, ry, coreSize]);

  const coreColor = STATE_COLOR[coreState];
  const jarvisBusy =
    (traffic?.jarvis_inflight ?? 0) > 0 || coreState === "thinking" || coreState === "loading" || coreState === "speaking";
  const jarvisModel = topo?.jarvis_model ?? "";
  const runningTurns = coordinatorTurns.filter((t) => t.state === "running");

  return (
    <div className="constellation" ref={stageRef} style={{ ["--core-color" as string]: coreColor }}>
      {box.w > 0 && (
        <svg className="constellation-links" width={box.w} height={box.h} aria-hidden="true">
          {placed.map(({ node, s, c, e, n }) => {
            const jarvis = node.cards.some((card) => card.jarvis);
            const live = machineLive(node, traffic);
            const d = quad(s, c, e);
            const list = agents.get(node.id) ?? [];
            const offsets = strandOffsets(Math.min(list.length, MAX_STRANDS));
            const dur = `${flowSeconds(traffic?.nodes[node.id]?.recent?.last_tps)}s`;
            const cls = ["constellation-link", node.up ? "up" : "down", live ? "live" : "", jarvis ? "jarvis" : ""]
              .filter(Boolean)
              .join(" ");
            return (
              <g key={node.id} className={cls} style={{ ["--flow" as string]: dur }}>
                {jarvis && <path className="link-glow" d={d} />}
                <path className="link-line" d={d} />
                {jarvis && <path className="link-core" d={d} />}
                {live && <path className="link-flow" d={d} />}

                {offsets.map((off, i) => {
                  const a = list[i];
                  const sd = quad(
                    { x: s.x + n.x * off * 0.3, y: s.y + n.y * off * 0.3 },
                    { x: c.x + n.x * off * 2.2, y: c.y + n.y * off * 2.2 },
                    { x: e.x + n.x * off * 0.6, y: e.y + n.y * off * 0.6 },
                  );
                  return (
                    <g key={a.key} className={`constellation-strand state-${a.state}`}>
                      <path className="strand-line" d={sd} />
                      <path className="strand-flow" d={sd} />
                    </g>
                  );
                })}

                {jarvis && jarvisBusy && (
                  <g className="jarvis-particles">
                    {[0, 0.4, 0.8].map((delay) => (
                      <circle key={delay} r={2.6}>
                        {/* Card -> core: answers flowing back to him. */}
                        <animateMotion
                          dur="1.2s"
                          begin={`${delay}s`}
                          repeatCount="indefinite"
                          path={d}
                          keyPoints="1;0"
                          keyTimes="0;1"
                          calcMode="linear"
                        />
                      </circle>
                    ))}
                  </g>
                )}
              </g>
            );
          })}
        </svg>
      )}

      <div className="constellation-core" style={{ left: cx, top: cy }}>
        {box.w > 0 && (
          <JarvisCore
            state={coreState}
            getAudioLevel={getAudioLevel}
            getSpectrum={getSpectrum}
            gpus={gpus}
            swarmNodes={[]}
            size={coreSize}
            {...coreHandlers}
          />
        )}
      </div>

      {placed.map(({ node, s, c, e, n }) => {
        if (!node.cards.some((card) => card.jarvis)) return null;
        // Beside his link, a little nearer the core than the card (quadratic at t = 0.45),
        // pushed off the line along its normal so it never covers the link or the card's chips.
        const t = 0.45;
        const px = (1 - t) ** 2 * s.x + 2 * t * (1 - t) * c.x + t * t * e.x;
        const py = (1 - t) ** 2 * s.y + 2 * t * (1 - t) * c.y + t * t * e.y;
        const gap = 14;
        const side = Math.abs(n.x) >= Math.abs(n.y);
        const transform = side
          ? `translate(${n.x >= 0 ? "0" : "-100%"}, -50%)`
          : `translate(-50%, ${n.y >= 0 ? "0" : "-100%"})`;
        const tps = traffic?.nodes[node.id]?.recent?.last_tps;
        return (
          <div
            key={`label:${node.id}`}
            className="constellation-jarvis-label"
            style={{ left: px + n.x * gap, top: py + n.y * gap, transform }}
          >
            <div className="constellation-jarvis-label-main">
              J.A.R.V.I.S. · {shortModel(jarvisModel)}
              {tps ? ` · ${tps} t/s` : ""}
            </div>
            {runningTurns.slice(0, 2).map((t) => (
              <div key={t.id} className="constellation-jarvis-label-turn" title={t.mission_title}>
                {t.label} · {fmtElapsed(t.started_at)}
              </div>
            ))}
            {coordinatorTurns.length > runningTurns.length && (
              <div className="constellation-jarvis-label-turn queued">
                +{coordinatorTurns.length - runningTurns.length} queued
              </div>
            )}
          </div>
        );
      })}

      {placed.map(({ node, e }) => {
        const jarvisCard = node.cards.find((card) => card.jarvis);
        const list = agents.get(node.id) ?? [];
        const live = machineLive(node, traffic);
        // Chips hang below the card (for the top card, that's the gap toward the core),
        // except for cards below the core, where below would run off the stage.
        const below = e.y <= cy + 4;
        return (
          <div
            key={node.id}
            className={`constellation-machine-wrap ${below ? "chips-below" : "chips-above"}`}
            style={{ left: e.x, top: e.y, width: cardW }}
          >
            <button
              type="button"
              className={`constellation-machine ${node.up ? "" : "offline"} ${jarvisCard ? "jarvis" : ""} ${
                live ? "live" : ""
              }`}
              style={{ minHeight: cardH }}
              onClick={() => onOpenMachine?.(node.key)}
              title={`${node.label} · ${node.role}\nOpen in Systems`}
            >
              <div className="constellation-machine-head">
                <span className={`title-machine-dot ${!node.up ? "down" : live || list.length ? "busy" : "up"}`} />
                <span className="constellation-machine-name">{node.label}</span>
                {jarvisCard && (
                  <span className="constellation-star" title="Runs J.A.R.V.I.S.">
                    ★
                  </span>
                )}
              </div>
              {!node.up ? (
                <div className="constellation-machine-sub">offline</div>
              ) : (
                <>
                  {!narrow &&
                    node.cards.map((card) => (
                      <div key={card.id} className={`constellation-gpu ${card.jarvis ? "jarvis" : ""}`}>
                        <span className="constellation-gpu-bar">
                          <span
                            style={{
                              width: `${
                                card.capacity_gb ? Math.min(100, Math.round((card.used_gb / card.capacity_gb) * 100)) : 0
                              }%`,
                            }}
                          />
                        </span>
                        <span className="constellation-gpu-model" title={card.model_id ?? undefined}>
                          {shortModel(card.model_id)}
                        </span>
                      </div>
                    ))}
                  <div className="constellation-machine-sub">
                    {list.length ? `${list.length} agent${list.length > 1 ? "s" : ""}` : live ? "generating" : "idle"}
                  </div>
                </>
              )}
            </button>
            {list.length > 0 && (
              <div className="constellation-chips">
                {list.slice(0, MAX_CHIPS).map((a) => (
                  <button
                    type="button"
                    key={a.key}
                    className={`constellation-chip state-${a.state}`}
                    title={a.title}
                    disabled={!a.sessionId || !onInspectSession}
                    onClick={() => a.sessionId && onInspectSession?.(a.sessionId)}
                  >
                    <span className="constellation-chip-dot" />
                    <span className="constellation-chip-label">{a.label}</span>
                    {a.state !== "running" && <span className="constellation-chip-state">{BADGE_STATE_LABEL[a.state]}</span>}
                  </button>
                ))}
                {list.length > MAX_CHIPS && <span className="constellation-chip more">+{list.length - MAX_CHIPS}</span>}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
