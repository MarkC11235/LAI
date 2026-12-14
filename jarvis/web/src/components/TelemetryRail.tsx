import { useMemo, useState } from "react";
import { Activity, ChevronDown, ChevronRight, Cpu, Maximize2, Power, RefreshCw, Server, Trash2 } from "lucide-react";
import { api } from "../api";
import { buildCoreSwarmNodes, JarvisCore } from "../core/JarvisCore";
import { groupModelsByTarget, resolveEffectiveTargetModels } from "../utils/targets";
import type {
  ChatMetrics,
  CodingPermission,
  CodingSessionSummary,
  CoreState,
  JarvisSettings,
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
  settings: JarvisSettings;
  jarvisModelId: string;
  agentModelId: string;
  voiceMode: VoiceMode;
  lastMetrics: Partial<ChatMetrics> | null;
  getAudioLevel: () => number;
  getSpectrum: () => Uint8Array | null;
  onStartMic: () => void;
  onStopMic: () => void;
  onToggleMic: () => void;
  onOpenVoiceFocus: () => void;
  onAssignJarvis: (id: string) => void;
  onAssignAgent: (id: string) => void;
  onAssignTargetAgent: (targetId: string, modelId: string) => void;
  onNotify: (text: string, kind?: "info" | "ok" | "error") => void;
  className?: string;
}

const SERVICE_META: Record<string, { label: string; port: string }> = {
  "llama-swap": { label: "Inference Proxy", port: ":9090" },
  jarvis: { label: "J.A.R.V.I.S. Core", port: ":3100" },
  opencode: { label: "OpenCode Agent", port: ":4096" },
  speaches: { label: "Whisper STT / Kokoro", port: ":8001" },
  "jarvis-tts": { label: "J.A.R.V.I.S. Piper TTS", port: ":8003" },
  chatterbox: { label: "Chatterbox Turbo TTS", port: ":8004" },
  mcpo: { label: "MCP Tool Bridge", port: ":8002" },
  searxng: { label: "SearXNG Search", port: ":8888" },
  ldr: { label: "Deep Research", port: ":5000" },
  "open-webui": { label: "Open WebUI (Backup)", port: ":3000" },
};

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
  settings,
  jarvisModelId,
  agentModelId,
  voiceMode,
  lastMetrics,
  getAudioLevel,
  getSpectrum,
  onStartMic,
  onStopMic,
  onToggleMic,
  onOpenVoiceFocus,
  onAssignJarvis,
  onAssignAgent,
  onAssignTargetAgent,
  onNotify,
  className = "",
}: TelemetryRailProps) {
  const [busyModels, setBusyModels] = useState<Record<string, boolean>>({});
  const [busyServices, setBusyServices] = useState<Record<string, boolean>>({});
  const [sensorsExpanded, setSensorsExpanded] = useState(false);
  const [modelsOpen, setModelsOpen] = useState(false);
  const [servicesOpen, setServicesOpen] = useState(false);

  const gpus = telemetry?.gpus ?? [];
  const peers = telemetry?.peers ?? [];
  const loaded = new Set(telemetry?.loaded_models ?? []);
  const swarmNodes = useMemo(
    () => buildCoreSwarmNodes(missions, codingSessions, peers, models, codingPermissions),
    [missions, codingSessions, peers, models, codingPermissions],
  );

  const targetGroups = groupModelsByTarget(models, peers);
  const effectiveTargets = resolveEffectiveTargetModels(settings, models);
  const localServices = (telemetry?.services ?? []).filter((svc) => !svc.name.startsWith("peer:"));
  const upServiceCount = localServices.filter((svc) => svc.up).length;

  const setModelBusy = (key: string, val: boolean) => {
    setBusyModels((prev) => {
      const next = { ...prev };
      if (val) next[key] = true;
      else delete next[key];
      return next;
    });
  };

  const setServiceBusy = (key: string, val: boolean) => {
    setBusyServices((prev) => {
      const next = { ...prev };
      if (val) next[key] = true;
      else delete next[key];
      return next;
    });
  };

  const handleLoad = async (id: string) => {
    setModelBusy(id, true);
    onNotify(`Loading ${id} into VRAM...`, "info");
    try {
      await api.loadModel(id);
      onNotify(`Loaded ${id}`, "ok");
    } catch (err) {
      onNotify(`Load ${id} failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setModelBusy(id, false);
    }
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

  const handleServiceToggle = async (name: string, up: boolean) => {
    const action = up ? "stop" : "start";
    setServiceBusy(name, true);
    onNotify(`${action === "start" ? "Starting" : "Stopping"} ${name}...`, "info");
    try {
      await api.controlService(name, action);
      onNotify(`${name} ${action === "start" ? "started" : "stopped"}`, "ok");
    } catch (err) {
      onNotify(`${name} ${action} failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setServiceBusy(name, false);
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

      {/* Per-Machine Model Assignment — collapsed by default (full view in Systems tab) */}
      <div className="hud-card">
        <button
          type="button"
          className="rail-accordion-trigger"
          onClick={() => setModelsOpen((v) => !v)}
        >
          <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
            {modelsOpen ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
            MODEL ASSIGNMENT
          </span>
          <span className="pill muted" style={{ fontSize: 9 }}>
            {loaded.size} loaded
          </span>
        </button>

        {modelsOpen && (
        <div style={{ marginTop: 10 }}>
        <div className="telemetry-grid" style={{ marginBottom: 8 }}>
          <div className="telemetry-cell">
            <span style={{ color: "var(--cyan)" }}>J.A.R.V.I.S.</span>
            <strong style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
              {jarvisModelId}
            </strong>
          </div>
          <div className="telemetry-cell">
            <span style={{ color: "var(--amber)" }}>DEFAULT AGENT</span>
            <strong style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
              {agentModelId}
            </strong>
          </div>
        </div>

        {targetGroups.filter((g) => g.id !== "SYCL0" && g.id !== "ALL").length > 0 && (
          <div
            style={{
              display: "flex",
              flexWrap: "wrap",
              gap: 4,
              marginBottom: 10,
            }}
          >
            {targetGroups
              .filter((g) => g.id !== "SYCL0" && g.id !== "ALL")
              .map((g) => {
                const assigned = effectiveTargets[g.id];
                if (!assigned) return null;
                return (
                  <span
                    key={g.id}
                    className={`pill ${g.isPeer ? "emerald" : "amber"}`}
                    style={{ fontSize: 9, padding: "2px 6px" }}
                    title={`Say "do task on ${g.id}" to run ${assigned}`}
                  >
                    {g.id}: {assigned}
                  </span>
                );
              })}
          </div>
        )}

        {targetGroups.map((group) => {
          const headerColor =
            group.tone === "crimson"
              ? "var(--crimson)"
              : group.tone === "cyan"
                ? "var(--cyan)"
                : group.tone === "emerald"
                  ? "var(--emerald)"
                  : "var(--amber)";
          const targetAssignedId = effectiveTargets[group.id];
          return (
            <div key={group.id} style={{ marginBottom: 9 }}>
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 6,
                  fontFamily: "var(--font-mono)",
                  fontSize: 9,
                  letterSpacing: "0.08em",
                  color: headerColor,
                  marginBottom: 4,
                }}
              >
                <span>{group.subtitle}</span>
                {group.isPeer && group.peerUp !== undefined && (
                  <span style={{ color: group.peerUp ? "var(--emerald)" : "var(--text-dim)" }}>
                    {group.peerUp ? "UP" : "OFF"}
                  </span>
                )}
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
                {group.models.map((m) => {
                  const isLoaded = loaded.has(m.id);
                  const isJarvis = jarvisModelId === m.id;
                  const isDefaultAgent = agentModelId === m.id;
                  const isTargetAgent = targetAssignedId === m.id && group.id !== "SYCL0";
                  const defaultClick = () => {
                    if (group.id === "SYCL0") onAssignJarvis(m.id);
                    else if (group.id === "ALL") onAssignJarvis(m.id);
                    else onAssignTargetAgent(group.id, m.id);
                  };
                  const borderColor = isJarvis
                    ? "var(--border-bright)"
                    : isTargetAgent || isDefaultAgent
                      ? group.isPeer
                        ? "rgba(46,229,157,0.55)"
                        : "rgba(245,166,35,0.55)"
                      : "rgba(56,232,255,0.1)";
                  const bgColor = isJarvis
                    ? "rgba(56,232,255,0.12)"
                    : isTargetAgent || isDefaultAgent
                      ? group.isPeer
                        ? "rgba(46,229,157,0.09)"
                        : "rgba(245,166,35,0.1)"
                      : "rgba(4,10,16,0.55)";
                  const nameColor = isJarvis
                    ? "var(--cyan)"
                    : isTargetAgent || isDefaultAgent
                      ? group.isPeer
                        ? "var(--emerald)"
                        : "var(--amber)"
                      : "var(--text-main)";
                  return (
                    <div
                      key={m.id}
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 7,
                        padding: "6px 8px",
                        borderRadius: 7,
                        border: `1px solid ${borderColor}`,
                        background: bgColor,
                      }}
                    >
                      <span className={`hud-dot ${isLoaded ? "emerald" : "off"}`} />
                      <button
                        type="button"
                        onClick={defaultClick}
                        style={{
                          flex: 1,
                          background: "transparent",
                          border: "none",
                          textAlign: "left",
                          cursor: "pointer",
                          minWidth: 0,
                          padding: 0,
                        }}
                        title={
                          group.id === "SYCL0"
                            ? `Click to assign J.A.R.V.I.S. · ${m.notes || m.name}`
                            : `Click to assign ${group.id} Agent · ${m.notes || m.name}`
                        }
                      >
                        <div
                          style={{
                            fontSize: 11.5,
                            fontWeight: 600,
                            color: nameColor,
                            overflow: "hidden",
                            textOverflow: "ellipsis",
                            whiteSpace: "nowrap",
                          }}
                        >
                          {m.id}
                        </div>
                        <div style={{ fontFamily: "var(--font-mono)", fontSize: 9.5, color: "var(--text-muted)" }}>
                          {m.vram_gb}GB · {(m.slot_context / 1024).toFixed(0)}k ctx
                          {m.vision ? " · Vision" : ""}
                        </div>
                      </button>

                      <div style={{ display: "flex", alignItems: "center", gap: 4, flexShrink: 0 }}>
                        {group.id === "ALL" ? (
                          <>
                            <button
                              type="button"
                              className={`btn sm ${isJarvis ? "primary" : "ghost"}`}
                              style={{ padding: "1px 5px", fontSize: 9 }}
                              onClick={() => onAssignJarvis(m.id)}
                              title="Assign to J.A.R.V.I.S."
                            >
                              J
                            </button>
                            <button
                              type="button"
                              className={`btn sm ${isDefaultAgent ? "amber" : "ghost"}`}
                              style={{ padding: "1px 5px", fontSize: 9 }}
                              onClick={() => onAssignAgent(m.id)}
                              title="Assign to Coding Agents"
                            >
                              A
                            </button>
                          </>
                        ) : (
                          <>
                            {isJarvis && (
                              <span className="pill" style={{ fontSize: 8, padding: "1px 5px" }}>
                                JARVIS
                              </span>
                            )}
                            {isTargetAgent && (
                              <span
                                className={`pill ${group.isPeer ? "emerald" : "amber"}`}
                                style={{ fontSize: 8, padding: "1px 5px" }}
                                title={`Assigned coding model for ${group.id}`}
                              >
                                {group.id}
                              </span>
                            )}
                            {isDefaultAgent ? (
                              <span
                                className="pill amber"
                                style={{ fontSize: 8, padding: "1px 5px" }}
                                title="Default coding agent when no machine is specified"
                              >
                                DEF
                              </span>
                            ) : (
                              group.id !== "SYCL0" && (
                                <button
                                  type="button"
                                  className="btn ghost sm"
                                  style={{ padding: "1px 5px", fontSize: 8.5 }}
                                  onClick={() => onAssignAgent(m.id)}
                                  title="Set as Default Coding Agent (used when no machine is specified)"
                                >
                                  DEF
                                </button>
                              )
                            )}
                          </>
                        )}
                        {isLoaded ? (
                          <button
                            type="button"
                            className="btn ghost sm"
                            onClick={() => void handleUnload(m.id)}
                            disabled={Boolean(busyModels[m.id])}
                            title="Unload model from VRAM"
                            style={{ padding: "2px 6px", fontSize: 10 }}
                          >
                            {busyModels[m.id] ? <RefreshCw size={10} /> : "Unload"}
                          </button>
                        ) : (
                          <button
                            type="button"
                            className="btn ghost sm"
                            onClick={() => void handleLoad(m.id)}
                            disabled={Boolean(busyModels[m.id])}
                            title="Pre-load model into VRAM"
                            style={{ padding: "2px 6px", fontSize: 10 }}
                          >
                            {busyModels[m.id] ? <RefreshCw size={10} /> : "Load"}
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
        </div>
        )}
      </div>

      {/* LAI Stack Services — collapsed by default */}
      <div className="hud-card">
        <button
          type="button"
          className="rail-accordion-trigger"
          onClick={() => setServicesOpen((v) => !v)}
        >
          <span style={{ display: "flex", alignItems: "center", gap: 5 }}>
            {servicesOpen ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
            STACK SERVICES
          </span>
          <span className={`pill ${upServiceCount === localServices.length && localServices.length > 0 ? "emerald" : "muted"}`} style={{ fontSize: 9 }}>
            {upServiceCount}/{localServices.length} up
          </span>
        </button>
        {servicesOpen && (
        <div style={{ display: "flex", flexDirection: "column", gap: 5, marginTop: 10 }}>
          {localServices.map((svc) => {
            const meta = SERVICE_META[svc.name] ?? { label: svc.name, port: "" };
            return (
              <button
                type="button"
                key={svc.name}
                onClick={() => svc.name !== "jarvis" && void handleServiceToggle(svc.name, svc.up)}
                disabled={Boolean(busyServices[svc.name]) || svc.name === "jarvis"}
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 8,
                  padding: "6px 8px",
                  borderRadius: 7,
                  border: `1px solid ${svc.up ? "rgba(46,229,157,0.22)" : "rgba(56,232,255,0.1)"}`,
                  background: "rgba(4,10,16,0.6)",
                  cursor: svc.name === "jarvis" ? "default" : "pointer",
                  textAlign: "left",
                }}
                title={`${svc.url}${svc.detail ? ` — ${svc.detail}` : ""}`}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 7, minWidth: 0 }}>
                  <span className={`hud-dot ${svc.up ? "emerald" : "off"}`} />
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontSize: 11, fontWeight: 600, color: svc.up ? "var(--text-main)" : "var(--text-muted)" }}>
                      {meta.label}{" "}
                      <span style={{ fontFamily: "var(--font-mono)", fontSize: 9, color: "var(--text-dim)" }}>
                        {meta.port}
                      </span>
                    </div>
                    {svc.detail && (
                      <div
                        style={{
                          fontFamily: "var(--font-mono)",
                          fontSize: 9,
                          color: "var(--cyan-dim)",
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                          whiteSpace: "nowrap",
                        }}
                      >
                        {svc.detail}
                      </div>
                    )}
                  </div>
                </div>
                <span style={{ display: "flex", alignItems: "center", gap: 5, flexShrink: 0 }}>
                  <span
                    style={{
                      fontFamily: "var(--font-mono)",
                      fontSize: 9,
                      color: svc.up ? "var(--emerald)" : "var(--text-dim)",
                    }}
                  >
                    {busyServices[svc.name] ? "..." : svc.up ? "UP" : "OFF"}
                  </span>
                  {svc.name !== "jarvis" && <Power size={11} style={{ opacity: 0.6 }} />}
                </span>
              </button>
            );
          })}
        </div>
        )}
      </div>
    </aside>
  );
}
