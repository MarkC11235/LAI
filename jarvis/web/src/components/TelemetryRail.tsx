import { useEffect, useState } from "react";
import { Cpu, Power, RefreshCw, Terminal, Trash2 } from "lucide-react";
import { api, openEventStream } from "../api";
import { JarvisCore } from "../core/JarvisCore";
import type { ChatMetrics, CoreState, RegistryModel, TelemetrySnapshot } from "../types";

interface TelemetryRailProps {
  coreState: CoreState;
  statusLine: string;
  telemetry: TelemetrySnapshot | null;
  models: RegistryModel[];
  activeModelId: string;
  lastMetrics: Partial<ChatMetrics> | null;
  getAudioLevel: () => number;
  getSpectrum: () => Uint8Array | null;
  onCoreClick: () => void;
  onSelectModel: (id: string) => void;
  className?: string;
}

export function TelemetryRail({
  coreState,
  statusLine,
  telemetry,
  models,
  activeModelId,
  lastMetrics,
  getAudioLevel,
  getSpectrum,
  onCoreClick,
  onSelectModel,
  className = "",
}: TelemetryRailProps) {
  const [busyModel, setBusyModel] = useState<string | null>(null);
  const [busyService, setBusyService] = useState<string | null>(null);
  const [logsOpen, setLogsOpen] = useState(false);
  const [logLines, setLogLines] = useState<string[]>([]);

  useEffect(() => {
    if (!logsOpen) return;
    const close = openEventStream("/api/logs/stream", (ev, data) => {
      if (ev === "log" && data && typeof data === "object" && "line" in data) {
        const line = String((data as { line: string }).line);
        setLogLines((prev) => [...prev.slice(-140), line]);
      }
    });
    return close;
  }, [logsOpen]);

  const gpus = telemetry?.gpus ?? [];
  const loaded = new Set(telemetry?.loaded_models ?? []);

  const grouped: Record<string, RegistryModel[]> = { SYCL0: [], SYCL1: [], ALL: [] };
  for (const m of models) {
    const key = m.device === "SYCL0" || m.device === "SYCL1" ? m.device : "ALL";
    grouped[key].push(m);
  }

  const handleLoad = async (id: string) => {
    setBusyModel(id);
    try {
      await api.loadModel(id);
    } finally {
      setBusyModel(null);
    }
  };

  const handleUnload = async (id?: string) => {
    setBusyModel(id ?? "__all__");
    try {
      await api.unloadModels(id);
    } finally {
      setBusyModel(null);
    }
  };

  const handleServiceToggle = async (name: string, up: boolean) => {
    setBusyService(name);
    try {
      await api.controlService(name, up ? "stop" : "start");
    } catch {
      /* surfaced on next telemetry tick */
    } finally {
      setBusyService(null);
    }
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
          <span className={`pill ${statePillClass}`}>{coreState}</span>
        </div>
        <JarvisCore
          state={coreState}
          getAudioLevel={getAudioLevel}
          getSpectrum={getSpectrum}
          gpus={gpus}
          size={176}
          onClick={onCoreClick}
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
          {statusLine || (telemetry?.swap_up ? "DUAL B70 MATRIX NOMINAL" : "LLAMA-SWAP OFFLINE")}
        </div>
      </div>

      {/* Dual Intel Arc Pro B70 Telemetry */}
      <div className="hud-card">
        <div className="hud-label">
          <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
            <Cpu size={12} /> ARC PRO B70 ARRAY
          </span>
          {loaded.size > 0 && (
            <button
              className="btn ghost sm"
              onClick={() => void handleUnload()}
              disabled={busyModel !== null}
              title="Unload all models to free VRAM"
            >
              <Trash2 size={11} /> Free All
            </button>
          )}
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          {gpus.map((gpu) => {
            const pct = Math.min(100, Math.round((gpu.vram_used_est_gb / Math.max(1, gpu.capacity_gb)) * 100));
            return (
              <div className="gpu-box" key={gpu.id}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: 11, fontWeight: 700, color: gpu.id === "SYCL0" ? "var(--cyan)" : "var(--amber)" }}>
                    {gpu.id}
                  </span>
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--text-muted)" }}>
                    {gpu.vram_used_est_gb.toFixed(0)}/{gpu.capacity_gb.toFixed(0)} GB
                  </span>
                </div>
                <div className="gpu-bar">
                  <div className="gpu-bar-fill" style={{ width: `${pct}%` }} />
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                  <span
                    style={{
                      fontFamily: "var(--font-mono)",
                      fontSize: 10,
                      color: gpu.model_id ? "var(--text-main)" : "var(--text-dim)",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                      whiteSpace: "nowrap",
                    }}
                  >
                    {gpu.model_id ?? "idle"}
                  </span>
                  {gpu.model_id && (
                    <button
                      className="btn ghost sm"
                      onClick={() => void handleUnload(gpu.model_id!)}
                      disabled={busyModel !== null}
                      style={{ padding: "1px 5px", fontSize: 10 }}
                    >
                      unload
                    </button>
                  )}
                </div>
                <div className="gpu-stats">
                  {gpu.pkg_temp_c !== null && <span>PKG {gpu.pkg_temp_c}°C</span>}
                  {gpu.vram_temp_c !== null && <span>MEM {gpu.vram_temp_c}°C</span>}
                  {gpu.power_w !== null && <span>{gpu.power_w}W</span>}
                  {gpu.fan_rpm !== null && <span>{gpu.fan_rpm} RPM</span>}
                  {gpu.freq_mhz !== null && <span>{gpu.freq_mhz} MHz</span>}
                </div>
              </div>
            );
          })}
        </div>

        {telemetry?.host && (
          <div className="gpu-stats" style={{ marginTop: 8, justifyContent: "space-between" }}>
            <span>CPU {telemetry.host.cpu_pct ?? "--"}%</span>
            <span>
              RAM {telemetry.host.ram_used_gb ?? "--"}/{telemetry.host.ram_total_gb ?? "--"} GB
            </span>
          </div>
        )}
      </div>

      {/* Context & Throughput Meter */}
      {lastMetrics && (lastMetrics.prompt_tokens || lastMetrics.tokens_per_sec) && (
        <div className="hud-card">
          <div className="hud-label">
            <span>CONTEXT & THROUGHPUT</span>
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
            <span>{lastMetrics.context_pct ?? 0}%</span>
          </div>
        </div>
      )}

      {/* Co-Residency Model Matrix */}
      <div className="hud-card">
        <div className="hud-label">
          <span>CO-RESIDENCY MATRIX</span>
          <span style={{ fontSize: 9, color: "var(--text-dim)" }}>SYCL0 + SYCL1</span>
        </div>
        {(["SYCL0", "SYCL1", "ALL"] as const).map((group) =>
          grouped[group].length > 0 ? (
            <div key={group} style={{ marginBottom: 8 }}>
              <div
                style={{
                  fontFamily: "var(--font-mono)",
                  fontSize: 9,
                  letterSpacing: "0.1em",
                  color: group === "ALL" ? "var(--crimson)" : group === "SYCL0" ? "var(--cyan)" : "var(--amber)",
                  marginBottom: 4,
                }}
              >
                {group === "ALL" ? "DUAL-CARD (EVICTS BOTH CARDS)" : `${group} SLOT`}
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                {grouped[group].map((m) => {
                  const isLoaded = loaded.has(m.id);
                  const isActive = activeModelId === m.id;
                  return (
                    <div
                      key={m.id}
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 6,
                        padding: "5px 7px",
                        borderRadius: 6,
                        border: `1px solid ${isActive ? "var(--border-bright)" : "rgba(56,232,255,0.1)"}`,
                        background: isActive ? "rgba(56,232,255,0.11)" : "rgba(4,10,16,0.5)",
                      }}
                    >
                      <span className={`hud-dot ${isLoaded ? "emerald" : "off"}`} />
                      <button
                        onClick={() => onSelectModel(m.id)}
                        style={{
                          flex: 1,
                          background: "transparent",
                          border: "none",
                          textAlign: "left",
                          cursor: "pointer",
                          minWidth: 0,
                          padding: 0,
                        }}
                        title={m.name}
                      >
                        <div
                          style={{
                            fontFamily: "var(--font-mono)",
                            fontSize: 11,
                            color: isActive ? "var(--cyan)" : "var(--text-main)",
                            overflow: "hidden",
                            textOverflow: "ellipsis",
                            whiteSpace: "nowrap",
                          }}
                        >
                          {m.id}
                        </div>
                        <div style={{ fontSize: 9, color: "var(--text-dim)" }}>
                          {m.vram_gb}G · {(m.slot_context / 1024).toFixed(0)}k{m.vision ? " · VIS" : ""}
                        </div>
                      </button>
                      {!isLoaded && (
                        <button
                          className="btn ghost sm"
                          onClick={() => void handleLoad(m.id)}
                          disabled={busyModel !== null}
                          title="Pre-load model into VRAM"
                          style={{ padding: "2px 5px", fontSize: 10 }}
                        >
                          {busyModel === m.id ? <RefreshCw size={10} /> : "load"}
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          ) : null,
        )}
      </div>

      {/* LAI Stack Services */}
      <div className="hud-card">
        <div className="hud-label">
          <span>LAI SUBSYSTEMS</span>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
          {(telemetry?.services ?? []).map((svc) => (
            <button
              key={svc.name}
              onClick={() => svc.name !== "jarvis" && void handleServiceToggle(svc.name, svc.up)}
              disabled={busyService === svc.name || svc.name === "jarvis"}
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 6,
                padding: "5px 7px",
                borderRadius: 6,
                border: "1px solid rgba(56,232,255,0.12)",
                background: "rgba(4,10,16,0.55)",
                cursor: svc.name === "jarvis" ? "default" : "pointer",
                fontFamily: "var(--font-mono)",
                fontSize: 10,
              }}
              title={`${svc.url}${svc.detail ? ` — ${svc.detail}` : ""}`}
            >
              <span style={{ display: "flex", alignItems: "center", gap: 5, overflow: "hidden" }}>
                <span className={`hud-dot ${svc.up ? "emerald" : "off"}`} />
                <span style={{ overflow: "hidden", textOverflow: "ellipsis" }}>{svc.name}</span>
              </span>
              {svc.name !== "jarvis" && <Power size={10} style={{ opacity: 0.55, flexShrink: 0 }} />}
            </button>
          ))}
        </div>
      </div>

      {/* Live llama-swap Log Drawer */}
      <div className="hud-card">
        <div className="hud-label" style={{ marginBottom: logsOpen ? 8 : 0 }}>
          <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
            <Terminal size={12} /> SWAP TELEMETRY LOG
          </span>
          <button className="btn ghost sm" onClick={() => setLogsOpen((v) => !v)}>
            {logsOpen ? "Hide" : "Stream"}
          </button>
        </div>
        {logsOpen && (
          <pre
            style={{
              margin: 0,
              maxHeight: 180,
              overflowY: "auto",
              fontFamily: "var(--font-mono)",
              fontSize: 10,
              lineHeight: 1.4,
              color: "var(--text-muted)",
              background: "#020509",
              padding: 8,
              borderRadius: 6,
              whiteSpace: "pre-wrap",
              wordBreak: "break-all",
            }}
          >
            {logLines.length > 0 ? logLines.join("\n") : "Connecting to llama-swap /logs/stream..."}
          </pre>
        )}
      </div>
    </aside>
  );
}
