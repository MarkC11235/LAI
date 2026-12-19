import { useLayoutEffect, useMemo, useRef, useState } from "react";
import { JarvisCore } from "../core/JarvisCore";
import { useTopology, useTopologyTraffic } from "../hooks/useTopology";
import { agentsByNode } from "../utils/topologyAgents";
import type {
  CodingPermission,
  CodingSessionSummary,
  CoreState,
  GpuTelemetry,
  Mission,
  RegistryModel,
  TopologyNode,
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
  /** Tap or hold the core to talk, as on the rest of the HUD. */
  coreHandlers: MicControlHandlers;
  onOpenMachine?: (key: string) => void;
}

const CARD_W = 168;
const CARD_H = 86;
const CARD_W_NARROW = 128;
const CARD_H_NARROW = 64;

/** The core's colour per state, matching the title-bar core. */
const STATE_COLOR: Record<CoreState, string> = {
  idle: "var(--cyan)",
  speaking: "var(--cyan)",
  listening: "var(--emerald)",
  thinking: "var(--amber)",
  loading: "var(--amber)",
  alert: "var(--crimson)",
};

interface Placed {
  node: TopologyNode;
  x: number;
  y: number;
  /** Where the link leaves the core's rim. */
  sx: number;
  sy: number;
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
  coreHandlers,
  onOpenMachine,
}: CoreConstellationProps) {
  const { topo } = useTopology(telemetryTs);
  const traffic = useTopologyTraffic();
  const stageRef = useRef<HTMLDivElement | null>(null);
  const [box, setBox] = useState({ w: 0, h: 0 });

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
    () => (topo ? agentsByNode(topo, missions, sessions, permissions, models) : new Map()),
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
      const x = cx + rx * Math.sin(a);
      const y = cy - ry * Math.cos(a);
      const len = Math.hypot(x - cx, y - cy) || 1;
      return { node, x, y, sx: cx + ((x - cx) / len) * r, sy: cy + ((y - cy) / len) * r };
    });
  }, [nodes, cx, cy, rx, ry, coreSize]);

  const coreColor = STATE_COLOR[coreState];

  return (
    <div className="constellation" ref={stageRef} style={{ ["--core-color" as string]: coreColor }}>
      {box.w > 0 && (
        <svg className="constellation-links" width={box.w} height={box.h} aria-hidden="true">
          {placed.map(({ node, x, y, sx, sy }) => {
            const jarvis = node.cards.some((c) => c.jarvis);
            const generating = Boolean(traffic?.nodes[node.id]?.processing);
            // A gentle curve: control point pulled toward the stage centre line.
            const mx = (sx + x) / 2 + (cy - (sy + y) / 2) * 0.12;
            const my = (sy + y) / 2 - (cx - (sx + x) / 2) * 0.12;
            const d = `M ${sx} ${sy} Q ${mx} ${my} ${x} ${y}`;
            const cls = ["constellation-link", node.up ? "up" : "down", generating ? "live" : "", jarvis ? "jarvis" : ""]
              .filter(Boolean)
              .join(" ");
            return (
              <g key={node.id} className={cls}>
                {jarvis && <path className="link-glow" d={d} />}
                <path className="link-line" d={d} />
                {jarvis && <path className="link-core" d={d} />}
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

      {placed.map(({ node, x, y }) => {
        const jarvisCard = node.cards.find((c) => c.jarvis);
        const count = agents.get(node.id)?.length ?? 0;
        const generating = Boolean(traffic?.nodes[node.id]?.processing);
        return (
          <button
            type="button"
            key={node.id}
            className={`constellation-machine ${node.up ? "" : "offline"} ${jarvisCard ? "jarvis" : ""} ${
              generating ? "live" : ""
            }`}
            style={{ left: x, top: y, width: cardW, minHeight: cardH }}
            onClick={() => onOpenMachine?.(node.key)}
            title={`${node.label} · ${node.role}\nOpen in Systems`}
          >
            <div className="constellation-machine-head">
              <span className={`title-machine-dot ${!node.up ? "down" : generating || count ? "busy" : "up"}`} />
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
                  node.cards.map((c) => (
                    <div key={c.id} className={`constellation-gpu ${c.jarvis ? "jarvis" : ""}`}>
                      <span className="constellation-gpu-bar">
                        <span
                          style={{
                            width: `${c.capacity_gb ? Math.min(100, Math.round((c.used_gb / c.capacity_gb) * 100)) : 0}%`,
                          }}
                        />
                      </span>
                      <span className="constellation-gpu-model" title={c.model_id ?? undefined}>
                        {shortModel(c.model_id)}
                      </span>
                    </div>
                  ))}
                <div className="constellation-machine-sub">
                  {count ? `${count} agent${count > 1 ? "s" : ""}` : generating ? "generating" : "idle"}
                </div>
              </>
            )}
          </button>
        );
      })}
    </div>
  );
}
