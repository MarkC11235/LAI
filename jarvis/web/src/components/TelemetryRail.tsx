import { useMemo, useState } from "react";
import { Activity, ArrowUpRight, Cpu, Maximize2, Server, Trash2 } from "lucide-react";
import { api } from "../api";
import { buildCoreSwarmNodes, JarvisCore } from "../core/JarvisCore";
import type {
  ChatMetrics,
  CodingPermission,
  CodingSessionSummary,
  CoreState,
  Mission,
  RegistryModel,
  TelemetrySnapshot,
  VoiceMode,
} from "../types";

interface TelemetryRailProps {
  coreState: CoreState;
  statusLine: string;
  telemetry: TelemetrySnapshot | null;
  models: RegistryModel[];
  missions?: Mission[];
  codingSessions?: CodingSessionSummary[];
  codingPermissions?: CodingPermission[];
  voiceMode: VoiceMode;
  lastMetrics: Partial<ChatMetrics> | null;
  getAudioLevel: () => number;
  getSpectrum: () => Uint8Array | null;
  onStartMic: () => void;
  onStopMic: () => void;
  onToggleMic: () => void;
  onOpenVoiceFocus: () => void;
  onOpenSystems?: () => void;
  onNotify: (text: string, kind?: "info" | "ok" | "error") => void;
  className?: string;
}

const CARD_ROLES: Record<string, string> = {
  SYCL0: "Display · J.A.R.V.I.S.",
  SYCL1: "Compute · Coding Agents",
};

export function TelemetryRail({
  coreState,
  statusLine,
  telemetry,
  models,
  missions = [],
  codingSessions = [],
  codingPermissions = [],
  voiceMode,
  lastMetrics,
  getAudioLevel,
  getSpectrum,
  onStartMic,
  onStopMic,
  onToggleMic,
  onOpenVoiceFocus,
  onOpenSystems,
  onNotify,
  className = "",
}: TelemetryRailProps) {
  const [busyModels, setBusyModels] = useState<Record<string, boolean>>({});
  const [sensorsExpanded, setSensorsExpanded] = useState(false);

  const gpus = telemetry?.gpus ?? [];
  const peers = telemetry?.peers ?? [];
  const loaded = new Set(telemetry?.loaded_models ?? []);
  const swarmNodes = useMemo(
    () => buildCoreSwarmNodes(missions, codingSessions, peers, models, codingPermissions),
    [missions, codingSessions, peers, models, codingPermissions],
  );

  const setModelBusy = (key: string, val: boolean) => {
    setBusyModels((prev) => {
      const next = { ...prev };
      if (val) next[key] = true;
      else delete next[key];
      return next;
    });
  };

  const handleUnload = async (id?: string) => {
    const key = id ?? "__all__";
    setModelBusy(key, true);
    onNotify(id ? `Unloading ${id}...` : "Freeing all GPU VRAM...", "info");
    try {
      await api.unloadModels(id);
      onNotify(id ? `Unloaded ${id}` : "All GPU VRAM freed", "ok");
    } catch (err) {
      onNotify(`Unload failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setModelBusy(key, false);
    }
  };

  const coreHandlers =
    voiceMode === "ptt"
      ? {
          onPointerDown: (e: React.PointerEvent<HTMLCanvasElement>) => {
            e.preventDefault();
            try {
              e.currentTarget.setPointerCapture(e.pointerId);
            } catch {
              /* ignore */
            }
            onStartMic();
          },
          onPointerUp: (e: React.PointerEvent<HTMLCanvasElement>) => {
            try {
              if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                e.currentTarget.releasePointerCapture(e.pointerId);
              }
            } catch {
              /* ignore */
            }
            onStopMic();
          },
          onPointerCancel: () => onStopMic(),
        }
      : {
          onClick: onToggleMic,
        };

  const statePillClass =
    coreState === "thinking" || coreState === "loading"
      ? "amber"
      : coreState === "alert"
        ? "crimson"
        : coreState === "listening"
          ? "emerald"
          : "";

  return (
    <aside className={`hud-rail ${className}`}>
      {/* JARVIS Core */}
      <div className="hud-card" style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 6 }}>
        <div className="hud-label" style={{ width: "100%", marginBottom: 0 }}>
          <span>J.A.R.V.I.S. CORE</span>
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <span className={`pill ${statePillClass}`}>{coreState}</span>
            <button
              type="button"
              className="btn ghost sm"
              style={{ padding: "2px 6px" }}
              onClick={onOpenVoiceFocus}
              title="Expand full-screen Voice HUD (Alt+V)"
            >
              <Maximize2 size={12} />
            </button>
          </div>
        </div>
        <JarvisCore
          state={coreState}
          getAudioLevel={getAudioLevel}
          getSpectrum={getSpectrum}
          gpus={gpus}
          swarmNodes={swarmNodes}
          size={156}
          {...coreHandlers}
        />
        <div
          style={{
            fontFamily: "var(--font-mono)",
            fontSize: 10,
            color: "var(--text-muted)",
            textAlign: "center",
            minHeight: 14,
          }}
        >
          {statusLine || (telemetry?.swap_up ? "DUAL ARC B70 MATRIX NOMINAL" : "WAITING FOR TELEMETRY...")}
        </div>
      </div>

      {/* Dual Intel Arc Pro B70 Telemetry */}
      <div className="hud-card">
        <div className="hud-label">
          <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
            <Cpu size={12} /> GPUs &amp; PEERS
          </span>
          <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
            <button
              type="button"
              className="btn ghost sm"
              style={{ padding: "1px 5px", fontSize: 9.5 }}
              onClick={() => setSensorsExpanded((v) => !v)}
              title="Toggle detailed GPU & CPU sensor readouts"
            >
              {sensorsExpanded ? "Less" : "Sensors"}
            </button>
            {loaded.size > 0 && (
              <button
                type="button"
                className="btn ghost sm"
                onClick={() => void handleUnload()}
                disabled={Boolean(busyModels.__all__)}
                title="Unload all models to free VRAM"
              >
                <Trash2 size={11} /> {busyModels.__all__ ? "..." : "Free"}
              </button>
            )}
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 9 }}>
          {gpus.length === 0 && (
            <div style={{ fontSize: 11, color: "var(--text-dim)", fontFamily: "var(--font-mono)" }}>
              Connecting to GPU sensors...
            </div>
          )}
          {gpus.map((gpu) => {
            const pct = Math.min(100, Math.round((gpu.vram_used_est_gb / Math.max(1, gpu.capacity_gb)) * 100));
            const role = CARD_ROLES[gpu.id] ?? gpu.drm ?? "GPU Slot";
            return (
              <div className="gpu-box" key={gpu.id}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 6 }}>
                  <div style={{ display: "flex", flexDirection: "column" }}>
                    <span
                      style={{
                        fontFamily: "var(--font-mono)",
                        fontSize: 11,
                        fontWeight: 700,
                        color: gpu.id === "SYCL0" ? "var(--cyan)" : "var(--amber)",
                      }}
                    >
                      {gpu.id}
                    </span>
                    <span style={{ fontSize: 10, color: "var(--text-dim)" }}>{role}</span>
                  </div>
                  <div style={{ textAlign: "right", fontFamily: "var(--font-mono)", fontSize: 10 }}>
                    <div style={{ color: "var(--text-main)" }}>
                      {gpu.vram_used_est_gb.toFixed(0)} / {gpu.capacity_gb.toFixed(0)} GB
                    </div>
                    <div style={{ color: "var(--text-dim)" }}>{pct}% VRAM</div>
                  </div>
                </div>

                <div className="gpu-bar">
                  <div className="gpu-bar-fill" style={{ width: `${pct}%` }} />
                </div>

                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                  <div style={{ minWidth: 0 }}>
                    <div
                      style={{
                        fontSize: 11,
                        fontWeight: 600,
                        color: gpu.model_id ? "var(--text-main)" : "var(--text-dim)",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      }}
                      title={gpu.model_name ?? "No model loaded"}
                    >
                      {gpu.model_id ? gpu.model_name || gpu.model_id : "Standby (VRAM Free)"}
                    </div>
                    {gpu.model_id && (
                      <div style={{ fontFamily: "var(--font-mono)", fontSize: 9, color: "var(--cyan)" }}>
                        {gpu.model_id}
                      </div>
                    )}
                  </div>
                  {gpu.model_id && (
                    <button
                      type="button"
                      className="btn ghost sm"
                      onClick={() => void handleUnload(gpu.model_id!)}
                      disabled={Boolean(busyModels[gpu.model_id!])}
                      style={{ padding: "2px 6px", fontSize: 10, flexShrink: 0 }}
                    >
                      {busyModels[gpu.model_id!] ? "..." : "Unload"}
                    </button>
                  )}
                </div>

                {sensorsExpanded ? (
                  <div className="telemetry-grid">
                    <div className="telemetry-cell">
                      <span>Core Temp</span>
                      <strong>{gpu.pkg_temp_c !== null ? `${gpu.pkg_temp_c}°C` : "--"}</strong>
                    </div>
                    <div className="telemetry-cell">
                      <span>VRAM Temp</span>
                      <strong>{gpu.vram_temp_c !== null ? `${gpu.vram_temp_c}°C` : "--"}</strong>
                    </div>
                    <div className="telemetry-cell">
                      <span>Board Power</span>
                      <strong>{gpu.power_w !== null ? `${gpu.power_w} W` : "--"}</strong>
                    </div>
                    <div className="telemetry-cell">
                      <span>Fan / Clock</span>
                      <strong>
                        {gpu.fan_rpm !== null ? `${gpu.fan_rpm} RPM` : "--"}
                        {gpu.freq_mhz !== null ? ` · ${gpu.freq_mhz}MHz` : ""}
                      </strong>
                    </div>
                  </div>
                ) : (
                  <div className="gpu-stats" style={{ justifyContent: "space-between", fontSize: 9.5 }}>
                    <span>{gpu.pkg_temp_c !== null ? `${gpu.pkg_temp_c}°C` : "--"}</span>
                    <span>{gpu.power_w !== null ? `${gpu.power_w}W` : "--"}</span>
                    <span>{gpu.freq_mhz !== null ? `${gpu.freq_mhz}MHz` : "--"}</span>
                  </div>
                )}
              </div>
            );
          })}

          {peers.map((peer) => {
            const resident = peer.loaded_models[0] ?? null;
            return (
              <div className="gpu-box" key={peer.id}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
                    <span className={`hud-dot ${peer.up ? "emerald" : "off"}`} />
                    <div style={{ minWidth: 0 }}>
                      <div
                        style={{
                          fontFamily: "var(--font-mono)",
                          fontSize: 11,
                          fontWeight: 700,
                          color: peer.up ? "var(--emerald)" : "var(--text-muted)",
                          display: "flex",
                          alignItems: "center",
                          gap: 5,
                        }}
                      >
                        <Server size={11} />
                        <span>{peer.id}</span>
                      </div>
                      <div style={{ fontSize: 10, color: "var(--text-dim)" }}>
                        {peer.label} · Remote Compute Node
                      </div>
                    </div>
                  </div>
                  <span className={`pill ${peer.up ? "emerald" : "muted"}`} style={{ fontSize: 9 }}>
                    {peer.up ? "ONLINE" : "OFFLINE"}
                  </span>
                </div>

                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                  <div style={{ minWidth: 0 }}>
                    <div
                      style={{
                        fontSize: 11,
                        fontWeight: 600,
                        color: resident ? "var(--text-main)" : "var(--text-dim)",
                        overflow: "hidden",
                        textOverflow: "ellipsis",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {resident || (peer.up ? "Standby (VRAM Free)" : "Unreachable")}
                    </div>
                  </div>
                  {resident && (
                    <button
                      type="button"
                      className="btn ghost sm"
                      onClick={() => void handleUnload(resident)}
                      disabled={Boolean(busyModels[resident])}
                      style={{ padding: "2px 6px", fontSize: 10, flexShrink: 0 }}
                    >
                      {busyModels[resident] ? "..." : "Unload"}
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Host CPU & DDR5 Memory Card */}
      {telemetry?.host && (
        <div className="hud-card">
          <div className="hud-label">
            <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
              <Activity size={12} /> HOST CPU &amp; MEMORY
            </span>
            {telemetry.host.cpu_threads && (
              <span style={{ fontSize: 9, color: "var(--text-dim)" }}>
                {telemetry.host.cpu_threads}T
              </span>
            )}
          </div>

          <div className="gpu-box">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: 6 }}>
              <div
                style={{
                  fontSize: 11,
                  fontWeight: 600,
                  color: "var(--text-main)",
                  overflow: "hidden",
                  textOverflow: "ellipsis",
                  whiteSpace: "nowrap",
                }}
                title={telemetry.host.cpu_model ?? "Host CPU"}
              >
                {telemetry.host.cpu_model?.replace(" 12-Core Processor", "") || "Host CPU"}
              </div>
              <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, color: "var(--cyan)", flexShrink: 0 }}>
                {telemetry.host.cpu_pct !== null ? `${telemetry.host.cpu_pct}%` : "--"}
              </span>
            </div>

            <div className="gpu-bar">
              <div
                className="gpu-bar-fill"
                style={{ width: `${Math.min(100, telemetry.host.cpu_pct ?? 0)}%` }}
              />
            </div>

            {sensorsExpanded && (
              <div className="telemetry-grid">
                <div className="telemetry-cell">
                  <span>Package Temp</span>
                  <strong>
                    {telemetry.host.cpu_temp_c !== null ? `${telemetry.host.cpu_temp_c}°C` : "--"}
                  </strong>
                </div>
                <div className="telemetry-cell">
                  <span>Clock Speed</span>
                  <strong>
                    {telemetry.host.cpu_ghz !== null ? `${telemetry.host.cpu_ghz} GHz` : "--"}
                    {telemetry.host.cpu_max_ghz !== null ? ` / ${telemetry.host.cpu_max_ghz}` : ""}
                  </strong>
                </div>
                <div className="telemetry-cell">
                  <span>CCD1 / CCD2</span>
                  <strong>
                    {telemetry.host.ccd1_temp_c !== null ? `${telemetry.host.ccd1_temp_c}°` : "--"}
                    {" / "}
                    {telemetry.host.ccd2_temp_c !== null ? `${telemetry.host.ccd2_temp_c}°` : "--"}
                  </strong>
                </div>
                <div className="telemetry-cell">
                  <span>Load Avg</span>
                  <strong>
                    {telemetry.host.load_1m ?? "--"} · {telemetry.host.load_5m ?? "--"}
                  </strong>
                </div>
              </div>
            )}
            {!sensorsExpanded && (
              <div className="gpu-stats" style={{ justifyContent: "space-between", fontSize: 9.5 }}>
                <span>{telemetry.host.cpu_temp_c !== null ? `${telemetry.host.cpu_temp_c}°C` : "--"}</span>
                <span>{telemetry.host.cpu_ghz !== null ? `${telemetry.host.cpu_ghz} GHz` : "--"}</span>
                <span>load {telemetry.host.load_1m ?? "--"}</span>
              </div>
            )}

            <div style={{ marginTop: 4 }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontFamily: "var(--font-mono)", fontSize: 10, marginBottom: 4 }}>
                <span style={{ color: "var(--text-muted)" }}>
                  DDR5 RAM{telemetry.host.ram_temp_c !== null ? ` · ${telemetry.host.ram_temp_c}°C` : ""}
                </span>
                <span style={{ color: "var(--text-main)" }}>
                  {telemetry.host.ram_used_gb ?? "--"} / {telemetry.host.ram_total_gb ?? "--"} GB
                </span>
              </div>
              <div className="gpu-bar">
                <div
                  className="gpu-bar-fill"
                  style={{ width: `${Math.min(100, telemetry.host.ram_pct ?? 0)}%` }}
                />
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Context & Throughput Meter */}
      {lastMetrics && (lastMetrics.prompt_tokens || lastMetrics.tokens_per_sec) && (
        <div className="hud-card">
          <div className="hud-label">
            <span>ACTIVE CONTEXT &amp; SPEED</span>
            {lastMetrics.tokens_per_sec && <span className="pill emerald">{lastMetrics.tokens_per_sec} t/s</span>}
          </div>
          <div className="gpu-bar" style={{ marginBottom: 6 }}>
            <div
              className="gpu-bar-fill"
              style={{ width: `${Math.min(100, lastMetrics.context_pct ?? 0)}%` }}
            />
          </div>
          <div className="gpu-stats" style={{ justifyContent: "space-between" }}>
            <span>
              {(lastMetrics.prompt_tokens ?? 0).toLocaleString()} / {(lastMetrics.slot_context ?? 0).toLocaleString()} tok
            </span>
            <span>{lastMetrics.context_pct ?? 0}% used</span>
          </div>
        </div>
      )}

      {onOpenSystems && (
        <button
          type="button"
          className="btn ghost sm"
          onClick={onOpenSystems}
          style={{ width: "100%", justifyContent: "space-between", padding: "8px 11px", fontSize: 11 }}
        >
          <span>Manage Models &amp; Stack Services</span>
          <ArrowUpRight size={13} />
        </button>
      )}
    </aside>
  );
}
