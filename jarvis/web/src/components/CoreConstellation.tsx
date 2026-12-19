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
  TopologyCard,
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

/** Strands drawn per machine; the rest are counted on its plate. */
const MAX_STRANDS = 5;
const MAX_CHIPS = 4;
const STRAND_GAP = 10;
const SAMPLES = 28;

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
  /** Emblem radius, from the machine's RAM + VRAM. */
  r: number;
  /** RAM + VRAM in GB, for the tooltip. */
  mem: number;
  /** Emblem centre. */
  p: Pt;
  /** Unit vector core -> machine. */
  u: Pt;
  /** Unit normal to u, for fanning strands. */
  n: Pt;
  /** Inside the core (where the conduit ends), on the core's rim, and at the emblem's rim. */
  deep: Pt;
  rim: Pt;
  end: Pt;
  /** Control point of the outer curve. */
  c: Pt;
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

const f = (v: number) => v.toFixed(1);

function qAt(s: Pt, c: Pt, e: Pt, t: number): Pt {
  const a = (1 - t) * (1 - t);
  const b = 2 * t * (1 - t);
  const d = t * t;
  return { x: a * s.x + b * c.x + d * e.x, y: a * s.y + b * c.y + d * e.y };
}

/** Deep point -> rim (straight, inside the core) -> curved out to the emblem. */
function conduitPath(deep: Pt, rim: Pt, c: Pt, end: Pt): string {
  return `M ${f(deep.x)} ${f(deep.y)} L ${f(rim.x)} ${f(rim.y)} Q ${f(c.x)} ${f(c.y)} ${f(end.x)} ${f(end.y)}`;
}

/**
 * A filament twisting around the outer curve: offset along the curve's normal by
 * a sine that vanishes at both ends, so it leaves the core and lands on the emblem.
 * Same command count for every phase, so SMIL can morph between them.
 */
function filament(deep: Pt, rim: Pt, c: Pt, end: Pt, amp: number, turns: number, phase: number): string {
  const pts: string[] = [`M ${f(deep.x)} ${f(deep.y)}`, `L ${f(rim.x)} ${f(rim.y)}`];
  for (let i = 1; i <= SAMPLES; i += 1) {
    const t = i / SAMPLES;
    const p = qAt(rim, c, end, t);
    const tx = 2 * (1 - t) * (c.x - rim.x) + 2 * t * (end.x - c.x);
    const ty = 2 * (1 - t) * (c.y - rim.y) + 2 * t * (end.y - c.y);
    const tl = Math.hypot(tx, ty) || 1;
    const off = amp * Math.sin(Math.PI * t) * Math.sin(2 * Math.PI * turns * t + phase);
    pts.push(`L ${f(p.x - (ty / tl) * off)} ${f(p.y + (tx / tl) * off)}`);
  }
  return pts.join(" ");
}

/** SMIL keyframes of one filament turning once around the curve. */
function twistValues(deep: Pt, rim: Pt, c: Pt, end: Pt, amp: number, turns: number, phase: number): string {
  return [0, 0.5, 1, 1.5, 2].map((k) => filament(deep, rim, c, end, amp, turns, phase + k * Math.PI)).join(";");
}

/** A machine's memory: system RAM plus every GPU's VRAM (GB). */
function machineMemory(node: TopologyNode): number {
  return (node.ram_total_gb ?? 0) + node.cards.reduce((sum, card) => sum + (card.capacity_gb ?? 0), 0);
}

/** Seconds per twist or packet trip: slow when quiet, faster with more tokens per second. */
function flowSeconds(tps: number | null | undefined, busy: boolean): number {
  if (!busy) return 3.2;
  if (!tps || tps <= 0) return 1.6;
  return Math.max(0.5, Math.min(2.4, 30 / tps));
}

function fmtElapsed(startedAt: number): string {
  const secs = Math.max(0, Math.round(Date.now() / 1000 - startedAt));
  return secs < 60 ? `${secs}s` : `${Math.floor(secs / 60)} min`;
}

function machineLive(node: TopologyNode, traffic: TopologyTraffic | null): boolean {
  return Boolean(traffic?.nodes[node.id]?.processing);
}

/** SMIL animations ignore the CSS media query, so they are left out when motion is reduced. */
function useReducedMotion(): boolean {
  const query = "(prefers-reduced-motion: reduce)";
  const [reduced, setReduced] = useState(() => window.matchMedia?.(query).matches ?? false);
  useEffect(() => {
    const mq = window.matchMedia?.(query);
    if (!mq) return;
    const on = () => setReduced(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  return reduced;
}

/** J.A.R.V.I.S. in the middle with every machine around him, linked by live conduits into his core. */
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
  const reduced = useReducedMotion();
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
  // Emblem radius by RAM + VRAM, on a square-root scale (area follows memory).
  const emMin = narrow ? 15 : 22;
  const emMax = narrow ? 30 : 46;
  const em = emMax; // the largest, for keeping everything on stage
  const plateW = narrow ? 112 : 152;
  const plateH = narrow ? 52 : 74;
  const nodes = topo?.nodes ?? [];
  const coreSize = Math.round(Math.max(140, Math.min(260, box.w * 0.28, box.h * 0.4)));
  const coreR = coreSize * 0.41; // the core's bezel: JarvisCore draws its sphere at 0.4 × size
  // With 3 machines or fewer none sit below the core, so it moves down to give the
  // conduits above it room; with more, some fan below and it stays near the middle.
  const anyBelow = nodes.length > 3;
  const cx = box.w / 2;
  const cy = box.h * (anyBelow ? 0.5 : 0.62);
  // Far enough out to clear the core, close enough to keep each plate on stage.
  const clamp = (lo: number, v: number, hi: number) => Math.max(lo, Math.min(v, hi));
  // On a narrow stage plates hang under (or over) their emblem instead of beside it,
  // so the machines can spread wider.
  const rx = clamp(
    coreR + em + 60,
    coreSize * 1.5,
    narrow ? box.w / 2 - Math.max(em, plateW / 2) - 8 : box.w / 2 - em - plateW - 14,
  );
  // The top machine's plate sits above its emblem, so leave its whole height free;
  // machines below the core (at most ±135°) reach 0.71 × ry down.
  const topRoom = cy - em - 8 - plateH - 6;
  const bottomRoom = anyBelow ? (box.h - cy - em - plateH / 2 - 8) / 0.71 : Infinity;
  const ry = clamp(coreR + em + 50, coreSize * 1.25, Math.min(topRoom, bottomRoom));

  const placed: Placed[] = useMemo(() => {
    const angles = anglesFor(nodes.length);
    const maxMem = Math.max(0, ...nodes.map(machineMemory));
    return nodes.map((node, i) => {
      const mem = machineMemory(node);
      const r = maxMem > 0 ? emMin + (emMax - emMin) * Math.sqrt(mem / maxMem) : (emMin + emMax) / 2;
      const a = (angles[i] * Math.PI) / 180;
      const p = { x: cx + rx * Math.sin(a), y: cy - ry * Math.cos(a) };
      const len = Math.hypot(p.x - cx, p.y - cy) || 1;
      const u = { x: (p.x - cx) / len, y: (p.y - cy) / len };
      const n = { x: -u.y, y: u.x };
      const jarvis = node.cards.some((card) => card.jarvis);
      // His conduit runs to the very heart; the others stop just short of it.
      const depth = jarvis ? 0.02 : 0.1;
      const deep = { x: cx + u.x * coreSize * depth, y: cy + u.y * coreSize * depth };
      const rim = { x: cx + u.x * coreR, y: cy + u.y * coreR };
      const end = { x: p.x - u.x * (r + 3), y: p.y - u.y * (r + 3) };
      const bow = (len - coreR - r) * 0.12;
      const c = { x: (rim.x + end.x) / 2 + n.x * bow, y: (rim.y + end.y) / 2 + n.y * bow };
      return { node, r, mem, p, u, n, deep, rim, end, c };
    });
  }, [nodes, cx, cy, rx, ry, coreSize, coreR, emMin, emMax]);

  const coreColor = STATE_COLOR[coreState];
  const jarvisBusy =
    (traffic?.jarvis_inflight ?? 0) > 0 || coreState === "thinking" || coreState === "loading" || coreState === "speaking";
  const jarvisModel = topo?.jarvis_model ?? "";
  const runningTurns = coordinatorTurns.filter((t) => t.state === "running");
  const hasJarvisLink = placed.some(({ node }) => node.cards.some((card) => card.jarvis));

  return (
    <div className="constellation" ref={stageRef} style={{ ["--core-color" as string]: coreColor }}>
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

      {/* Above the core and blended as light, so the conduits show running into it. */}
      {box.w > 0 && (
        <svg className="constellation-links" width={box.w} height={box.h} aria-hidden="true">
          <defs>
            {/* Inside the core, conduits dim toward the centre, as if seen through the sphere. */}
            <radialGradient id="cc-fade" cx={cx} cy={cy} r={coreR * 1.05} gradientUnits="userSpaceOnUse">
              <stop offset="0" stopColor="#fff" stopOpacity="0.15" />
              <stop offset="0.75" stopColor="#fff" stopOpacity="0.7" />
              <stop offset="1" stopColor="#fff" stopOpacity="1" />
            </radialGradient>
            <mask id="cc-mask" maskUnits="userSpaceOnUse" x="0" y="0" width={box.w} height={box.h}>
              <rect x="0" y="0" width={box.w} height={box.h} fill="#fff" />
              <circle cx={cx} cy={cy} r={coreR * 1.05} fill="#000" />
              <circle cx={cx} cy={cy} r={coreR * 1.05} fill="url(#cc-fade)" />
            </mask>
          </defs>

          {placed.map(({ node, deep, rim, c, end, n }) => {
            const jarvis = node.cards.some((card) => card.jarvis);
            const live = machineLive(node, traffic);
            const list = agents.get(node.id) ?? [];
            const busy = live || list.length > 0 || (jarvis && jarvisBusy);
            const dur = flowSeconds(traffic?.nodes[node.id]?.recent?.last_tps, busy);
            const d = conduitPath(deep, rim, c, end);
            const len = Math.hypot(end.x - rim.x, end.y - rim.y);
            const turns = Math.max(2, len / 60);
            const amp = jarvis ? 9 : 6;
            const phases = !node.up ? [] : jarvis ? [0, (2 * Math.PI) / 3, (4 * Math.PI) / 3] : [0, Math.PI];
            const cls = ["conduit", node.up ? "up" : "down", live ? "live" : "", busy ? "busy" : "", jarvis ? "jarvis" : ""]
              .filter(Boolean)
              .join(" ");
            const offsets = Array.from(
              { length: Math.min(list.length, MAX_STRANDS) },
              (_, i) => (i % 2 === 0 ? 1 : -1) * Math.ceil((i + 1) / 2) * STRAND_GAP,
            );
            const packetDur = Math.max(0.9, dur);
            return (
              <g key={node.id} className={cls} mask={jarvis ? undefined : "url(#cc-mask)"}>
                <path className="conduit-sheath" d={d} />
                <path className="conduit-ticks" d={d} />
                {phases.map((ph) => (
                  <path key={ph} className="conduit-filament" d={filament(deep, rim, c, end, amp, turns, ph)}>
                    {!reduced && (
                      <animate
                        attributeName="d"
                        dur={`${dur * 1.5}s`}
                        repeatCount="indefinite"
                        values={twistValues(deep, rim, c, end, amp, turns, ph)}
                      />
                    )}
                  </path>
                ))}
                <path className="conduit-spine" d={d} />
                {node.up && (
                  <path
                    className="conduit-comet"
                    d={d}
                    pathLength={100}
                    style={{ animationDuration: `${busy ? Math.max(0.8, dur) : 3.4}s` }}
                  />
                )}

                {offsets.map((off, i) => {
                  const a = list[i];
                  const sd = conduitPath(
                    deep,
                    { x: rim.x + n.x * off * 0.35, y: rim.y + n.y * off * 0.35 },
                    { x: c.x + n.x * off * 2.4, y: c.y + n.y * off * 2.4 },
                    { x: end.x + n.x * off * 0.5, y: end.y + n.y * off * 0.5 },
                  );
                  return (
                    <g key={a.key} className={`strand state-${a.state}`}>
                      <path className="strand-line" d={sd} />
                      {!reduced && (a.state === "running" || a.state === "review") && (
                        <circle className="strand-packet" r={1.8}>
                          {/* Core -> machine: the work he handed out. */}
                          <animateMotion dur="2.6s" begin={`${i * 0.45}s`} repeatCount="indefinite" path={sd} />
                        </circle>
                      )}
                    </g>
                  );
                })}

                {/* Three packets while it generates; a slow heartbeat when it's quiet. */}
                {!reduced &&
                  node.up &&
                  (live || (jarvis && jarvisBusy) ? [0, 0.33, 0.66] : [0]).map((k) => (
                    <circle
                      key={k}
                      className={`conduit-packet ${live || (jarvis && jarvisBusy) ? "" : "idle"}`}
                      r={jarvis ? 3.2 : 2.6}
                    >
                      {/* Machine -> core: tokens coming back. */}
                      <animateMotion
                        dur={`${live || (jarvis && jarvisBusy) ? packetDur : 4}s`}
                        begin={`${k * packetDur}s`}
                        repeatCount="indefinite"
                        path={d}
                        keyPoints="1;0"
                        keyTimes="0;1"
                        calcMode="linear"
                      />
                    </circle>
                  ))}
              </g>
            );
          })}

          {/* His synapse: where his conduit lands, at the heart of the core. */}
          {hasJarvisLink && (
            <g className={`core-synapse ${jarvisBusy ? "busy" : ""}`}>
              <circle className="dot" cx={cx} cy={cy} r={coreSize * 0.035} />
              <circle className="ring" cx={cx} cy={cy} r={coreSize * 0.08} />
            </g>
          )}
        </svg>
      )}

      {placed.map(({ node, rim, c, end, n }) => {
        if (!node.cards.some((card) => card.jarvis)) return null;
        // Beside his conduit, a little nearer the core than the emblem, off the line along its normal.
        const pt = qAt(rim, c, end, 0.45);
        const gap = 16;
        const side = Math.abs(n.x) >= Math.abs(n.y);
        const transform = side
          ? `translate(${n.x >= 0 ? "0" : "-100%"}, -50%)`
          : `translate(-50%, ${n.y >= 0 ? "0" : "-100%"})`;
        const tps = traffic?.nodes[node.id]?.recent?.last_tps;
        return (
          <div
            key={`label:${node.id}`}
            className="constellation-jarvis-label"
            style={{ left: pt.x + n.x * gap, top: pt.y + n.y * gap, transform }}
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

      {placed.map(({ node, p, u, r, mem }) => {
        const jarvisCard = node.cards.find((card) => card.jarvis);
        const list = agents.get(node.id) ?? [];
        const live = machineLive(node, traffic);
        const state = !node.up ? "down" : live ? "live" : list.length || jarvisCard ? "busy" : "idle";
        // The plate goes on the far side of the emblem from the core, so it never covers a conduit.
        const horiz = !narrow && Math.abs(u.x) >= Math.abs(u.y);
        const plateTransform = horiz
          ? `translate(${u.x >= 0 ? "0" : "-100%"}, -50%)`
          : `translate(-50%, ${u.y >= -0.3 ? "0" : "-100%"})`;
        // Vertical plates start just past the emblem's edge, straight above or below it.
        const plateAt = horiz
          ? { x: p.x + u.x * (r + 8), y: p.y + u.y * (r + 8) }
          : { x: p.x, y: p.y + (u.y >= -0.3 ? r + 6 : -(r + 6)) };
        const open = () => onOpenMachine?.(node.key);
        return (
          <div key={node.id} className="machine-node">
            <button
              type="button"
              className={`machine-emblem state-${state} ${jarvisCard ? "jarvis" : ""}`}
              style={{ left: p.x, top: p.y, width: r * 2, height: r * 2 }}
              onClick={open}
              title={`${node.label} · ${node.role}\n${mem ? `${Math.round(mem)} GB RAM + VRAM\n` : ""}Open in Systems`}
              aria-label={`${node.label}: open in Systems`}
            >
              <MachineEmblem cards={node.cards} up={node.up} />
            </button>
            <div
              className={`machine-plate ${node.up ? "" : "offline"} ${jarvisCard ? "jarvis" : ""}`}
              style={{ left: plateAt.x, top: plateAt.y, width: plateW, transform: plateTransform }}
              onClick={open}
            >
              <div className="machine-plate-head">
                <span className="machine-plate-name">{node.label}</span>
                {jarvisCard && (
                  <span className="constellation-star" title="Runs J.A.R.V.I.S.">
                    ★
                  </span>
                )}
              </div>
              <div className="machine-plate-sub">
                {!node.up
                  ? "offline"
                  : node.cards
                      .filter((card) => card.model_id)
                      .map((card) => shortModel(card.model_id))
                      .join(" · ") || (live ? "generating" : "idle")}
              </div>
              {list.length > 0 && (
                <div className="machine-plate-chips">
                  {list.slice(0, MAX_CHIPS).map((a) => (
                    <button
                      type="button"
                      key={a.key}
                      className={`constellation-chip state-${a.state}`}
                      title={a.title}
                      disabled={!a.sessionId || !onInspectSession}
                      onClick={(ev) => {
                        ev.stopPropagation();
                        if (a.sessionId) onInspectSession?.(a.sessionId);
                      }}
                    >
                      <span className="constellation-chip-dot" />
                      <span className="constellation-chip-label">{a.label}</span>
                      {a.state !== "running" && (
                        <span className="constellation-chip-state">{BADGE_STATE_LABEL[a.state]}</span>
                      )}
                    </button>
                  ))}
                  {list.length > MAX_CHIPS && <span className="constellation-chip more">+{list.length - MAX_CHIPS}</span>}
                </div>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}

/**
 * A machine as a small instrument: a rotating tick ring (its speed set by CSS
 * from the machine's state), one VRAM arc per GPU (his card in the core's
 * colour), a radar sweep while generating, and a pulsing heart.
 */
function MachineEmblem({ cards, up }: { cards: TopologyCard[]; up: boolean }) {
  return (
    <svg viewBox="-50 -50 100 100" className="emblem-svg" aria-hidden="true">
      <g className="emblem-ticks">
        {Array.from({ length: 36 }, (_, i) => (
          <line
            key={i}
            x1="0"
            y1={i % 3 === 0 ? -48 : -46}
            x2="0"
            y2="-42"
            transform={`rotate(${i * 10})`}
            className={i % 9 === 0 ? "major" : ""}
          />
        ))}
      </g>
      <circle className="emblem-bezel" r="39" />
      {up && (
        <g className="emblem-sweep">
          <path d="M 0 0 L 0 -37 A 37 37 0 0 1 26.2 -26.2 Z" />
        </g>
      )}
      {cards.slice(0, 3).map((card, i) => {
        const r = 32 - i * 7;
        const pct = card.capacity_gb ? Math.min(100, Math.round((card.used_gb / card.capacity_gb) * 100)) : 0;
        return (
          <g key={card.id} className={`emblem-gpu ${card.jarvis ? "jarvis" : ""} ${card.model_id ? "loaded" : ""}`}>
            <circle className="track" r={r} />
            <circle className="fill" r={r} pathLength={100} strokeDasharray={`${pct} 100`} transform="rotate(-90)" />
          </g>
        );
      })}
      <circle className="emblem-heart" r="7" />
      <circle className="emblem-heart-ring" r="11" />
    </svg>
  );
}
