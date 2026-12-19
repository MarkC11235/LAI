import { useEffect, useMemo, useRef, useState } from "react";
import { Bot, RefreshCw, Trash2 } from "lucide-react";
import { api } from "../api";
import { useTopology, useTopologyTraffic } from "../hooks/useTopology";
import { type AgentBadge, agentsByNode, BADGE_STATE_LABEL } from "../utils/topologyAgents";
import type {
  CodingPermission,
  CodingSessionSummary,
  GpuTelemetry,
  Mission,
  RegistryModel,
  TelemetrySnapshot,
  Topology,
  TopologyCard,
  TopologyNode,
  TopologyTraffic,
} from "../types";

/** Asks the Machines view to scroll to one machine; `n` makes repeat clicks count. */
export interface MachineFocus {
  key: string;
  n: number;
}

interface MachinesViewProps {
  telemetry: TelemetrySnapshot | null;
  missions?: Mission[];
  sessions?: CodingSessionSummary[];
  permissions?: CodingPermission[];
  models?: RegistryModel[];
  focus?: MachineFocus | null;
  onInspectSession?: (sessionId: string) => void;
  onNotify: (text: string, kind?: "info" | "ok" | "error") => void;
}

const NO_AGENTS = new Map<string, AgentBadge[]>();

function pct(used: number | null | undefined, total: number | null | undefined): number {
  if (used == null || !total) return 0;
  return Math.min(100, Math.max(0, Math.round((used / total) * 100)));
}

function gb(n: number | null | undefined): string {
  if (n == null) return "--";
  return n >= 10 ? n.toFixed(0) : n.toFixed(1);
}

function shortCpu(name: string | null | undefined): string {
  if (!name) return "CPU";
  return name
    .replace(/\(R\)|\(TM\)/gi, "")
    .replace(/\s+\d+-Core Processor/i, "")
    .replace(/\s+Processor/i, "")
    .replace(/\s+/g, " ")
    .trim();
}

function fmtCount(n: number): string {
  return n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k` : String(n);
}

/** The local node's numbers come from the live telemetry push, which is fresher than the topology poll. */
function withLiveLocal(node: TopologyNode, telemetry: TelemetrySnapshot | null): TopologyNode {
  if (node.key !== "local" || !telemetry) return node;
  const h = telemetry.host;
  const gpus = new Map(telemetry.gpus.map((g) => [g.id, g]));
  return {
    ...node,
    up: telemetry.swap_up,
    cpu: h?.cpu_model ?? node.cpu,
    cpu_pct: h?.cpu_pct ?? node.cpu_pct,
    cpu_threads: h?.cpu_threads ?? node.cpu_threads,
    ram_used_gb: h?.ram_used_gb ?? node.ram_used_gb,
    ram_total_gb: h?.ram_total_gb ?? node.ram_total_gb,
    cards: node.cards.map((c) => {
      const g = gpus.get(c.id);
      return g
        ? { ...c, used_gb: g.vram_used_est_gb, model_id: g.model_id, model_name: g.model_name, temp_c: g.pkg_temp_c, power_w: g.power_w }
        : c;
    }),
  };
}

function isGenerating(modelId: string | null | undefined, traffic: TopologyTraffic | null): boolean {
  return Boolean(modelId && (traffic?.models[modelId]?.processing ?? 0) > 0);
}

export function MachinesView({
  telemetry,
  missions = [],
  sessions = [],
  permissions = [],
  models = [],
  focus = null,
  onInspectSession,
  onNotify,
}: MachinesViewProps) {
  const { topo, error, reload } = useTopology(telemetry?.ts);
  const traffic = useTopologyTraffic();
  const [busy, setBusy] = useState<Record<string, boolean>>({});
  const [flash, setFlash] = useState<string | null>(null);
  const handledFocus = useRef(0);

  const agents = useMemo(
    () => (topo ? agentsByNode(topo, missions, sessions, permissions, models) : NO_AGENTS),
    [topo, missions, sessions, permissions, models],
  );
  const nodes = useMemo(() => (topo?.nodes ?? []).map((n) => withLiveLocal(n, telemetry)), [topo, telemetry]);

  useEffect(() => {
    // Once per request, after the first topology load; this view remounts on every visit.
    if (!focus || !topo || handledFocus.current === focus.n || Date.now() - focus.n > 8000) return;
    handledFocus.current = focus.n;
    document.getElementById(`machine-${focus.key}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    setFlash(focus.key);
    window.setTimeout(() => setFlash(null), 1600);
  }, [focus, topo]);

  const unload = async (id?: string) => {
    const key = id ?? "__all__";
    if (!id && !window.confirm("Unload every model on every machine?")) return;
    setBusy((b) => ({ ...b, [key]: true }));
    onNotify(id ? `Unloading ${id}…` : "Unloading all models…", "info");
    try {
      await api.unloadModels(id);
      onNotify(id ? `Unloaded ${id}` : "All models unloaded", "ok");
      void reload(true);
    } catch (err) {
      onNotify(`Unload failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setBusy((b) => {
        const next = { ...b };
        delete next[key];
        return next;
      });
    }
  };

  const online = nodes.filter((n) => n.up).length;
  const generating = traffic ? Object.entries(traffic.models).filter(([, m]) => (m.processing ?? 0) > 0) : [];
  const agentCount = Array.from(agents.values()).reduce((sum, list) => sum + list.length, 0);
  const loadedCount = telemetry?.loaded_models.length ?? 0;

  return (
    <div className="machines-view">
      <div className="machines-summary">
        <SummaryStat
          label="llama-swap"
          value={telemetry ? (telemetry.swap_up ? "Online" : "Down") : "--"}
          tone={telemetry ? (telemetry.swap_up ? "ok" : "bad") : ""}
        />
        <SummaryStat label="Machines" value={topo ? `${online} / ${nodes.length} online` : "--"} tone={topo && online < nodes.length ? "warn" : ""} />
        <SummaryStat
          label="Generating"
          value={traffic ? (generating.length ? generating.map(([id]) => id.replace("-mtp", "")).join(", ") : "Quiet") : "--"}
          tone={generating.length ? "warn" : ""}
        />
        <SummaryStat label="Agents" value={topo ? (agentCount ? `${agentCount} active` : "None active") : "--"} />
        <div className="machines-summary-actions">
          <button type="button" className="btn ghost sm" onClick={() => void reload(true)} title="Refresh">
            <RefreshCw size={12} />
          </button>
          {loadedCount > 0 && (
            <button type="button" className="btn danger sm" onClick={() => void unload()} disabled={Boolean(busy.__all__)}>
              <Trash2 size={12} /> {busy.__all__ ? "Unloading…" : "Unload all"}
            </button>
          )}
        </div>
      </div>

      {error && !topo && <div className="machines-error">Couldn't load machines: {error}</div>}

      <div className="machines-grid">
        {!topo && !error && [0, 1].map((i) => <div key={i} className="machine-card skeleton" />)}
        {nodes.map((node) => (
          <MachineCard
            key={node.id}
            node={node}
            topo={topo}
            telemetry={node.key === "local" ? telemetry : null}
            traffic={traffic}
            agents={agents.get(node.id) ?? []}
            busy={busy}
            flash={flash === node.key}
            onUnload={(id) => void unload(id)}
            onInspectSession={onInspectSession}
          />
        ))}
      </div>
    </div>
  );
}

function SummaryStat({ label, value, tone = "" }: { label: string; value: string; tone?: string }) {
  return (
    <div className="machines-stat">
      <span className="machines-stat-label">{label}</span>
      <span className={`machines-stat-value ${tone}`} title={value}>
        {value}
      </span>
    </div>
  );
}

function Meter({ label, value, percent, sub }: { label: string; value: string; percent: number; sub?: string }) {
  const level = percent >= 90 ? "high" : percent >= 70 ? "mid" : "";
  return (
    <div className="machine-meter">
      <div className="machine-meter-top">
        <span className="machine-meter-label" title={label}>
          {label}
        </span>
        <span className="machine-meter-value">{value}</span>
      </div>
      <div className={`machine-bar ${level}`}>
        <span style={{ width: `${percent}%` }} />
      </div>
      {sub && <div className="machine-meter-sub">{sub}</div>}
    </div>
  );
}

interface MachineCardProps {
  node: TopologyNode;
  topo: Topology | null;
  /** Live telemetry, for the local node only (sensors, services). */
  telemetry: TelemetrySnapshot | null;
  traffic: TopologyTraffic | null;
  agents: AgentBadge[];
  busy: Record<string, boolean>;
  flash: boolean;
  onUnload: (modelId: string) => void;
  onInspectSession?: (sessionId: string) => void;
}

function MachineCard({ node, topo, telemetry, traffic, agents, busy, flash, onUnload, onInspectSession }: MachineCardProps) {
  const t = traffic?.nodes[node.id];
  const working = Boolean(t?.processing) || node.cards.some((c) => isGenerating(c.model_id, traffic));
  const voice = node.kind === "voice";
  const loaded = node.cards.some((c) => c.model_id) || (node.extra_models?.length ?? 0) > 0;
  const state = !node.up ? "down" : working || loaded ? "busy" : "up";
  const host = telemetry?.host;
  const gpuSensors = new Map((telemetry?.gpus ?? []).map((g) => [g.id, g]));
  const services = node.key === "local" ? (topo?.services ?? []) : [];

  return (
    <section id={`machine-${node.key}`} className={`machine-card ${node.up ? "" : "offline"} ${flash ? "flash" : ""}`}>
      <header className="machine-head">
        <span className={`title-machine-dot ${state}`} />
        <div className="machine-title">
          <div className="machine-name">{node.label}</div>
          <div className="machine-sub">
            {node.role} · {node.link}
          </div>
        </div>
        <span className={`pill ${!node.up ? "crimson" : working ? "amber" : "emerald"}`}>
          {!node.up ? "Offline" : working ? "Generating" : "Online"}
        </span>
      </header>

      {!node.up ? (
        <div className="machine-empty">Unreachable{node.url ? ` · ${node.url}` : ""}</div>
      ) : voice ? (
        <div className="machine-section">
          <div className="machine-section-label">Voice services</div>
          {(node.voice_services ?? []).map((s) => (
            <div key={s.name} className="machine-extra">
              <span className="machine-gpu-model">
                {s.name} · {s.role} · :{s.port}
              </span>
              <span className={`pill ${s.up ? "emerald" : "crimson"}`}>{s.up ? "Up" : "Down"}</span>
            </div>
          ))}
        </div>
      ) : (
        <>
          <div className="machine-resources">
            <Meter
              label={shortCpu(node.cpu)}
              value={node.cpu_pct != null ? `${node.cpu_pct}%` : "--"}
              percent={node.cpu_pct ?? 0}
              sub={[
                node.cpu_threads ? `${node.cpu_threads} threads` : "",
                host?.cpu_temp_c != null ? `${host.cpu_temp_c}°C` : "",
                host?.cpu_ghz != null ? `${host.cpu_ghz} GHz` : "",
                host?.load_1m != null ? `load ${host.load_1m}` : "",
              ]
                .filter(Boolean)
                .join(" · ")}
            />
            <Meter
              label={`RAM${host?.ram_temp_c != null ? ` · ${host.ram_temp_c}°C` : ""}`}
              value={`${gb(node.ram_used_gb)} / ${gb(node.ram_total_gb)} GB`}
              percent={pct(node.ram_used_gb, node.ram_total_gb)}
            />
            {(node.swap_total_gb ?? 0) > 0 && (
              <Meter
                label="Swap"
                value={`${gb(node.swap_used_gb)} / ${gb(node.swap_total_gb)} GB`}
                percent={pct(node.swap_used_gb, node.swap_total_gb)}
              />
            )}
          </div>

          {node.cards.length > 0 && (
            <div className="machine-section">
              <div className="machine-section-label">GPUs</div>
              {node.cards.map((c) => (
                <GpuRow
                  key={c.id}
                  card={c}
                  sensors={gpuSensors.get(c.id)}
                  generating={isGenerating(c.model_id, traffic)}
                  unloading={Boolean(c.model_id && busy[c.model_id])}
                  onUnload={onUnload}
                />
              ))}
            </div>
          )}

          {(node.extra_models?.length ?? 0) > 0 && (
            <div className="machine-section">
              <div className="machine-section-label">Also loaded</div>
              {node.extra_models!.map((m) => (
                <div key={m} className="machine-extra">
                  <span className="machine-gpu-model">{m}</span>
                  <button type="button" className="btn ghost sm" onClick={() => onUnload(m)} disabled={Boolean(busy[m])}>
                    {busy[m] ? "…" : "Unload"}
                  </button>
                </div>
              ))}
            </div>
          )}

          <div className="machine-section">
            <div className="machine-section-label">Now</div>
            <div className="machine-now">
              {t?.processing ? <span className="machine-live">Generating</span> : <span className="machine-quiet">Quiet</span>}
              {t?.recent && t.recent.requests > 0 && traffic && (
                <span>
                  {t.recent.requests} req · {fmtCount(t.recent.output_tokens)} tokens in {traffic.window_s < 120 ? `${traffic.window_s}s` : `${Math.round(traffic.window_s / 60)} min`}
                  {t.recent.last_tps ? ` · last ${t.recent.last_tps} t/s` : ""}
                </span>
              )}
            </div>
            {agents.length > 0 && (
              <div className="machine-agents">
                {agents.map((a) => (
                  <button
                    type="button"
                    key={a.key}
                    className={`machine-agent ${a.state}`}
                    title={a.title}
                    disabled={!a.sessionId || !onInspectSession}
                    onClick={() => a.sessionId && onInspectSession?.(a.sessionId)}
                  >
                    <Bot size={11} />
                    <span className="machine-agent-label">{a.label}</span>
                    <span className="machine-agent-state">{BADGE_STATE_LABEL[a.state]}</span>
                  </button>
                ))}
              </div>
            )}
          </div>

          {host && (
            <details className="machine-sensors">
              <summary>Sensors</summary>
              <div className="telemetry-grid">
                <div className="telemetry-cell">
                  <span>CPU package</span>
                  <strong>{host.cpu_temp_c != null ? `${host.cpu_temp_c}°C` : "--"}</strong>
                </div>
                <div className="telemetry-cell">
                  <span>CCD1 / CCD2</span>
                  <strong>
                    {host.ccd1_temp_c != null ? `${host.ccd1_temp_c}°` : "--"} / {host.ccd2_temp_c != null ? `${host.ccd2_temp_c}°` : "--"}
                  </strong>
                </div>
                <div className="telemetry-cell">
                  <span>Clock</span>
                  <strong>
                    {host.cpu_ghz != null ? `${host.cpu_ghz}` : "--"}
                    {host.cpu_max_ghz != null ? ` / ${host.cpu_max_ghz}` : ""} GHz
                  </strong>
                </div>
                <div className="telemetry-cell">
                  <span>Load 1 · 5 · 15</span>
                  <strong>
                    {host.load_1m ?? "--"} · {host.load_5m ?? "--"} · {host.load_15m ?? "--"}
                  </strong>
                </div>
              </div>
            </details>
          )}

          {services.length > 0 && (
            <div className="machine-services">
              {services.map((s) => (
                <span key={s.id} className="machine-service" title={`${s.role}${s.detail ? `\n${s.detail}` : ""}`}>
                  <span className={`hud-dot ${s.up === null ? "off" : s.up ? "emerald" : "crimson"}`} />
                  {s.label}
                </span>
              ))}
            </div>
          )}
        </>
      )}
    </section>
  );
}

interface GpuRowProps {
  card: TopologyCard;
  sensors?: GpuTelemetry;
  generating: boolean;
  unloading: boolean;
  onUnload: (modelId: string) => void;
}

function GpuRow({ card, sensors, generating, unloading, onUnload }: GpuRowProps) {
  const percent = pct(card.used_gb, card.capacity_gb);
  const details = [
    card.temp_c != null ? `${card.temp_c}°C` : "",
    sensors?.vram_temp_c != null ? `VRAM ${sensors.vram_temp_c}°C` : "",
    card.power_w != null ? `${card.power_w} W` : "",
    sensors?.freq_mhz != null ? `${sensors.freq_mhz} MHz` : "",
    sensors?.fan_rpm != null ? `${sensors.fan_rpm} rpm` : "",
  ].filter(Boolean);
  return (
    <div className={`machine-gpu ${generating ? "generating" : ""}`}>
      <div className="machine-gpu-top">
        <span className="machine-gpu-id">{card.id}</span>
        {card.jarvis && <span className="pill">J.A.R.V.I.S.</span>}
        {generating && <span className="pill amber">generating</span>}
        <span className="machine-gpu-vram">
          {gb(card.used_gb)} / {gb(card.capacity_gb)} GB
        </span>
      </div>
      <div className={`machine-bar ${generating ? "live" : ""}`}>
        <span style={{ width: `${percent}%` }} />
      </div>
      <div className="machine-gpu-bottom">
        <span className={`machine-gpu-model ${card.model_id ? "" : "idle"}`} title={card.model_id ?? undefined}>
          {card.model_name || card.model_id || "Idle"}
        </span>
        {details.length > 0 && <span className="machine-gpu-sensors">{details.join(" · ")}</span>}
        {card.model_id && (
          <button type="button" className="btn ghost sm" onClick={() => onUnload(card.model_id!)} disabled={unloading}>
            {unloading ? "…" : "Unload"}
          </button>
        )}
      </div>
    </div>
  );
}
