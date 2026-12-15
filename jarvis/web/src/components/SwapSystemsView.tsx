import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Activity, Cpu, Pause, Play, Power, RefreshCw, Server, Terminal, Trash2 } from "lucide-react";
import { api, openEventStream } from "../api";
import { isTextModel, modelTargetId, resolveEffectiveTargetModels } from "../utils/targets";
import type {
  JarvisSettings,
  RegistryModel,
  SwapActivityResponse,
  TelemetrySnapshot,
} from "../types";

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

interface SwapSystemsViewProps {
  telemetry: TelemetrySnapshot | null;
  models: RegistryModel[];
  settings: JarvisSettings;
  onAssignJarvis: (modelId: string) => void;
  onAssignAgent: (modelId: string) => void;
  onAssignTargetAgent: (targetId: string, modelId: string) => void;
  onNotify: (text: string, kind?: "info" | "ok" | "error") => void;
}

function fmtNum(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 10_000) return `${(n / 1_000).toFixed(1)}k`;
  return n.toLocaleString();
}

function fmtTime(ts: number): string {
  if (!ts) return "--";
  const d = new Date(ts * 1000);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function SwapSystemsView({
  telemetry,
  models,
  settings,
  onAssignJarvis,
  onAssignAgent,
  onAssignTargetAgent,
  onNotify,
}: SwapSystemsViewProps) {
  const [activity, setActivity] = useState<SwapActivityResponse | null>(null);
  const [modelFilter, setModelFilter] = useState<string>("");
  const [busyModels, setBusyModels] = useState<Record<string, boolean>>({});
  const [busyServices, setBusyServices] = useState<Record<string, boolean>>({});
  const [refreshing, setRefreshing] = useState(false);

  // Full-width live log console (collapsed by default so Systems doesn't consume
  // an extra permanent SSE connection until the user clicks "Stream Logs")
  const [logLines, setLogLines] = useState<string[]>([]);
  const [logFilter, setLogFilter] = useState("");
  const [logPaused, setLogPaused] = useState(false);
  const [logsExpanded, setLogsExpanded] = useState(false);
  const logPausedRef = useRef(false);
  const refreshInFlightRef = useRef(false);
  const logPreRef = useRef<HTMLPreElement | null>(null);
  logPausedRef.current = logPaused;

  const refresh = useCallback(
    async (manual = false) => {
      if (refreshInFlightRef.current) return;
      refreshInFlightRef.current = true;
      if (manual) setRefreshing(true);
      try {
        const data = await api.getSwapActivity(250, modelFilter || undefined);
        setActivity(data);
        if (manual) onNotify("Systems telemetry refreshed", "ok");
      } catch (err) {
        if (manual) {
          onNotify(`Refresh failed: ${err instanceof Error ? err.message : String(err)}`, "error");
        }
      } finally {
        refreshInFlightRef.current = false;
        if (manual) setRefreshing(false);
      }
    },
    [modelFilter, onNotify],
  );

  useEffect(() => {
    void refresh(false);
    const timer = window.setInterval(() => void refresh(false), 6000);
    return () => clearInterval(timer);
  }, [refresh]);

  useEffect(() => {
    if (!logsExpanded) return;
    const close = openEventStream("/api/logs/stream", (ev, data) => {
      if (logPausedRef.current) return;
      if (ev === "log" && data && typeof data === "object" && "line" in data) {
        const line = String((data as { line: string }).line);
        setLogLines((prev) => [...prev.slice(-300), line]);
      }
    });
    return close;
  }, [logsExpanded]);

  useEffect(() => {
    if (!logPaused && logPreRef.current) {
      logPreRef.current.scrollTop = logPreRef.current.scrollHeight;
    }
  }, [logLines.length, logPaused]);

  const filteredLogs = useMemo(() => {
    const q = logFilter.trim().toLowerCase();
    if (!q) return logLines;
    return logLines.filter((l) => l.toLowerCase().includes(q));
  }, [logLines, logFilter]);

  const loaded = new Set(telemetry?.loaded_models ?? []);
  const peers = telemetry?.peers ?? [];
  const localServices = (telemetry?.services ?? []).filter((svc) => !svc.name.startsWith("peer:"));
  const upServiceCount = localServices.filter((svc) => svc.up).length;
  const modelById = useMemo(() => new Map(models.map((m) => [m.id, m])), [models]);
  const effectiveTargets = useMemo(() => resolveEffectiveTargetModels(settings, models), [settings, models]);

  const setServiceBusy = (key: string, val: boolean) => {
    setBusyServices((prev) => {
      const next = { ...prev };
      if (val) next[key] = true;
      else delete next[key];
      return next;
    });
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

  const setModelBusy = (key: string, val: boolean) => {
    setBusyModels((prev) => {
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
      void refresh(false);
    } catch (err) {
      onNotify(`Load ${id} failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setModelBusy(id, false);
    }
  };

  const handleUnload = async (id?: string) => {
    const key = id ?? "__all__";
    setModelBusy(key, true);
    onNotify(id ? `Unloading ${id}...` : "Unloading all models...", "info");
    try {
      await api.unloadModels(id);
      onNotify(id ? `Unloaded ${id}` : "All GPU VRAM freed", "ok");
      void refresh(false);
    } catch (err) {
      onNotify(`Unload failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setModelBusy(key, false);
    }
  };

  const summary = activity?.summary;

  return (
    <div className="systems-view">
      {/* Top KPI Bar */}
      <div className="kpi-grid">
        <div className="hud-card kpi-card">
          <span className="kpi-label">TOTAL RUNS</span>
          <strong className="kpi-value">{summary ? fmtNum(summary.total_runs) : "--"}</strong>
          <span className="kpi-sub">Source: {activity?.source ?? "connecting"}</span>
        </div>
        <div className="hud-card kpi-card">
          <span className="kpi-label">TOTAL TOKENS</span>
          <strong className="kpi-value">{summary ? fmtNum(summary.total_tokens) : "--"}</strong>
          <span className="kpi-sub">
            {summary
              ? `${fmtNum(summary.total_prompt_tokens)} in · ${fmtNum(summary.total_output_tokens)} out${
                  summary.total_cached_tokens ? ` · ${fmtNum(summary.total_cached_tokens)} cache` : ""
                }`
              : "--"}
          </span>
        </div>
        <div className="hud-card kpi-card">
          <span className="kpi-label">AVG DECODE SPEED</span>
          <strong className="kpi-value" style={{ color: "var(--emerald)" }}>
            {summary?.avg_decode_tps ? `${summary.avg_decode_tps} t/s` : "--"}
          </strong>
          <span className="kpi-sub">
            {summary?.peak_decode_tps ? `Peak ${summary.peak_decode_tps} t/s` : "No decode samples yet"}
          </span>
        </div>
        <div className="hud-card kpi-card">
          <span className="kpi-label">AVG PREFILL SPEED</span>
          <strong className="kpi-value" style={{ color: "var(--cyan)" }}>
            {summary?.avg_prefill_tps ? `${summary.avg_prefill_tps} t/s` : "--"}
          </strong>
          <span className="kpi-sub">Prompt processing rate</span>
        </div>
        <div className="hud-card kpi-card">
          <span className="kpi-label">LLAMA-SWAP :9090</span>
          <strong className="kpi-value" style={{ color: telemetry?.swap_up ? "var(--emerald)" : "var(--crimson)" }}>
            {telemetry?.swap_up ? "ONLINE" : "DOWN"}
          </strong>
          <span className="kpi-sub">
            {loaded.size > 0 ? `${loaded.size} model(s) resident` : "All slots idle"}
          </span>
        </div>
      </div>

      {/* Live Dual-GPU Active Slots */}
      <div className="hud-card">
        <div className="hud-label">
          <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <Cpu size={13} /> LIVE GPU SLOTS &amp; ROLE ASSIGNMENT
          </span>
          <div style={{ display: "flex", gap: 6 }}>
            <button type="button" className="btn ghost sm" onClick={() => void refresh(true)} disabled={refreshing}>
              <RefreshCw size={12} /> {refreshing ? "Refreshing..." : "Refresh"}
            </button>
            {loaded.size > 0 && (
              <button
                type="button"
                className="btn danger sm"
                onClick={() => void handleUnload()}
                disabled={Boolean(busyModels.__all__)}
              >
                <Trash2 size={12} /> {busyModels.__all__ ? "Unloading..." : "Unload All"}
              </button>
            )}
          </div>
        </div>
        <div className="systems-gpu-row">
          {(telemetry?.gpus ?? []).map((g) => {
            const pct = Math.min(100, Math.round((g.vram_used_est_gb / Math.max(1, g.capacity_gb)) * 100));
            return (
              <div className="gpu-box" key={g.id} style={{ flex: 1 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontFamily: "var(--font-mono)", fontWeight: 700, color: g.id === "SYCL0" ? "var(--cyan)" : "var(--amber)" }}>
                    {g.id} · {g.id === "SYCL0" ? "J.A.R.V.I.S. SLOT" : "CODING AGENT SLOT"}
                  </span>
                  <span style={{ fontFamily: "var(--font-mono)", fontSize: 11 }}>
                    {g.vram_used_est_gb.toFixed(0)}/{g.capacity_gb.toFixed(0)} GB ({pct}%)
                  </span>
                </div>
                <div className="gpu-bar">
                  <div className="gpu-bar-fill" style={{ width: `${pct}%` }} />
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                  <span style={{ fontSize: 12, fontWeight: 600 }}>
                    {g.model_id ? g.model_name || g.model_id : "Idle (VRAM Free)"}
                  </span>
                  {g.model_id && (
                    <button
                      type="button"
                      className="btn ghost sm"
                      onClick={() => void handleUnload(g.model_id!)}
                      disabled={Boolean(busyModels[g.model_id!])}
                    >
                      {busyModels[g.model_id!] ? "..." : "Unload"}
                    </button>
                  )}
                </div>
                <div className="gpu-stats">
                  <span>Core {g.pkg_temp_c ?? "--"}°C</span>
                  <span>VRAM {g.vram_temp_c ?? "--"}°C</span>
                  <span>{g.power_w ?? "--"} W</span>
                  <span>{g.fan_rpm ?? "--"} RPM</span>
                  <span>{g.freq_mhz ?? "--"} MHz</span>
                </div>
              </div>
            );
          })}
          {peers.map((peer) => {
            const resident = peer.loaded_models[0] ?? null;
            const assigned = effectiveTargets[peer.id] ?? null;
            return (
              <div className="gpu-box" key={peer.id} style={{ flex: 1 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span
                    style={{
                      fontFamily: "var(--font-mono)",
                      fontWeight: 700,
                      color: peer.up ? "var(--emerald)" : "var(--text-muted)",
                      display: "flex",
                      alignItems: "center",
                      gap: 5,
                    }}
                  >
                    <Server size={12} /> {peer.id} · {peer.label}
                  </span>
                  <span className={`pill ${peer.up ? "emerald" : "muted"}`} style={{ fontSize: 10 }}>
                    {peer.up ? "REMOTE ONLINE" : "OFFLINE"}
                  </span>
                </div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, marginTop: 6 }}>
                  <span style={{ fontSize: 12, fontWeight: 600 }}>
                    {resident || (peer.up ? "Idle (VRAM Free)" : "Unreachable")}
                  </span>
                  {resident && (
                    <button
                      type="button"
                      className="btn ghost sm"
                      onClick={() => void handleUnload(resident)}
                      disabled={Boolean(busyModels[resident])}
                    >
                      {busyModels[resident] ? "..." : "Unload"}
                    </button>
                  )}
                </div>
                <div className="gpu-stats">
                  <span>Assigned: {assigned ?? "--"}</span>
                  <span>{peer.url}</span>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Per-Model Performance Stats & Role Controls */}
      <div className="hud-card">
        <div className="hud-label">
          <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <Activity size={13} /> PER-MODEL PERFORMANCE &amp; ROLE ASSIGNMENT
          </span>
          <span style={{ fontSize: 10, color: "var(--text-muted)" }}>
            JARVIS: <strong style={{ color: "var(--cyan)" }}>{settings.default_model}</strong> · AGENT:{" "}
            <strong style={{ color: "var(--amber)" }}>{settings.default_coding_model}</strong>
          </span>
        </div>
        <div className="table-scroll systems-desktop-table">
          <table className="hud-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Card</th>
                <th>Runs</th>
                <th>Prompt Tok</th>
                <th>Output Tok</th>
                <th>Avg Decode</th>
                <th>Peak Decode</th>
                <th>Avg Prefill</th>
                <th>Role / Actions</th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => {
                const stat = activity?.by_model.find((b) => b.model_id === m.id);
                const isLoaded = loaded.has(m.id);
                const isText = isTextModel(m);
                const targetId = modelTargetId(m);
                const isPeer = Boolean(m.peer);
                const isJarvis = settings.default_model === m.id;
                const isDefaultAgent = settings.default_coding_model === m.id;
                const isTargetAgent = isText && effectiveTargets[targetId] === m.id;
                const badgeClass =
                  targetId === "SYCL0"
                    ? ""
                    : targetId === "SYCL1"
                      ? "amber"
                      : isPeer
                        ? "emerald"
                        : "crimson";
                return (
                  <tr key={m.id}>
                    <td>
                      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                        <span className={`hud-dot ${isLoaded ? "emerald" : "off"}`} />
                        <div>
                          <div style={{ fontFamily: "var(--font-mono)", fontWeight: 600, fontSize: 12 }}>
                            {m.id}
                          </div>
                          <div style={{ fontSize: 10, color: "var(--text-dim)" }}>
                            {m.vram_gb}G
                            {isText
                              ? ` · ${(m.slot_context / 1024).toFixed(0)}k ctx`
                              : ` · ${m.modality || "media"}`}
                          </div>
                        </div>
                      </div>
                    </td>
                    <td>
                      <span className={`pill ${badgeClass}`} title={m.peer_label || m.device}>
                        {targetId}
                      </span>
                    </td>
                    <td className="mono">{stat ? stat.runs : 0}</td>
                    <td className="mono">{stat ? fmtNum(stat.prompt_tokens) : "--"}</td>
                    <td className="mono">{stat ? fmtNum(stat.output_tokens) : "--"}</td>
                    <td className="mono" style={{ color: "var(--emerald)" }}>
                      {stat?.avg_decode_tps ? `${stat.avg_decode_tps} t/s` : "--"}
                    </td>
                    <td className="mono">{stat?.peak_decode_tps ? `${stat.peak_decode_tps} t/s` : "--"}</td>
                    <td className="mono" style={{ color: "var(--cyan)" }}>
                      {stat?.avg_prefill_tps ? `${stat.avg_prefill_tps} t/s` : "--"}
                    </td>
                    <td>
                      <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                        {isText ? (
                          <>
                            <button
                              type="button"
                              className={`btn sm ${isJarvis ? "primary" : "ghost"}`}
                              onClick={() => onAssignJarvis(m.id)}
                            >
                              JARVIS
                            </button>
                            <button
                              type="button"
                              className={`btn sm ${isTargetAgent ? (isPeer ? "primary" : "amber") : "ghost"}`}
                              onClick={() => onAssignTargetAgent(targetId, m.id)}
                              title={`Assign as ${targetId} coding agent model`}
                            >
                              {targetId} AGENT
                            </button>
                            <button
                              type="button"
                              className={`btn sm ${isDefaultAgent ? "amber" : "ghost"}`}
                              onClick={() => onAssignAgent(m.id)}
                              title="Set as default coding agent when no machine is specified"
                            >
                              DEFAULT
                            </button>
                          </>
                        ) : (
                          <span className="pill muted" style={{ fontSize: 10 }}>
                            STUDIO ({m.modality || "media"})
                          </span>
                        )}
                        {isLoaded ? (
                          <button
                            type="button"
                            className="btn ghost sm"
                            onClick={() => void handleUnload(m.id)}
                            disabled={Boolean(busyModels[m.id])}
                          >
                            {busyModels[m.id] ? "..." : "Unload"}
                          </button>
                        ) : (
                          <button
                            type="button"
                            className="btn ghost sm"
                            onClick={() => void handleLoad(m.id)}
                            disabled={Boolean(busyModels[m.id])}
                          >
                            {busyModels[m.id] ? "..." : "Load"}
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Mobile Card Roster (replaces 9-column table on phones) */}
        <div className="systems-mobile-cards">
          {models.map((m) => {
            const stat = activity?.by_model.find((b) => b.model_id === m.id);
            const isLoaded = loaded.has(m.id);
            const isText = isTextModel(m);
            const targetId = modelTargetId(m);
            const isPeer = Boolean(m.peer);
            const isJarvis = settings.default_model === m.id;
            const isDefaultAgent = settings.default_coding_model === m.id;
            const isTargetAgent = isText && effectiveTargets[targetId] === m.id;
            const badgeClass =
              targetId === "SYCL0" ? "" : targetId === "SYCL1" ? "amber" : isPeer ? "emerald" : "crimson";
            return (
              <div key={m.id} className="systems-model-card">
                <div className="systems-model-card-top">
                  <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
                    <span className={`hud-dot ${isLoaded ? "emerald" : "off"}`} />
                    <span className="mono" style={{ fontWeight: 600, fontSize: 12, overflow: "hidden", textOverflow: "ellipsis" }}>
                      {m.id}
                    </span>
                  </div>
                  <span className={`pill ${badgeClass}`} style={{ fontSize: 9 }}>
                    {targetId}
                  </span>
                </div>
                <div className="systems-model-card-meta">
                  <span>{m.vram_gb}G · {isText ? `${(m.slot_context / 1024).toFixed(0)}k ctx` : (m.modality || "media")}</span>
                  {stat?.avg_decode_tps ? <span style={{ color: "var(--emerald)" }}>{stat.avg_decode_tps} t/s</span> : null}
                  {stat?.runs ? <span>{stat.runs} runs</span> : null}
                </div>
                <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                  {isText ? (
                    <>
                      <button type="button" className={`btn sm ${isJarvis ? "primary" : "ghost"}`} onClick={() => onAssignJarvis(m.id)}>
                        JARVIS
                      </button>
                      <button
                        type="button"
                        className={`btn sm ${isTargetAgent ? (isPeer ? "primary" : "amber") : "ghost"}`}
                        onClick={() => onAssignTargetAgent(targetId, m.id)}
                      >
                        {targetId}
                      </button>
                      <button type="button" className={`btn sm ${isDefaultAgent ? "amber" : "ghost"}`} onClick={() => onAssignAgent(m.id)}>
                        DEF
                      </button>
                    </>
                  ) : (
                    <span className="pill muted" style={{ fontSize: 10 }}>STUDIO</span>
                  )}
                  {isLoaded ? (
                    <button type="button" className="btn ghost sm" onClick={() => void handleUnload(m.id)} disabled={Boolean(busyModels[m.id])}>
                      {busyModels[m.id] ? "..." : "Unload"}
                    </button>
                  ) : (
                    <button type="button" className="btn ghost sm" onClick={() => void handleLoad(m.id)} disabled={Boolean(busyModels[m.id])}>
                      {busyModels[m.id] ? "..." : "Load"}
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* LAI Stack Services Control Grid */}
      <div className="hud-card">
        <div className="hud-label">
          <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <Power size={13} /> LAI STACK SERVICES
          </span>
          <span
            className={`pill ${upServiceCount === localServices.length && localServices.length > 0 ? "emerald" : "muted"}`}
            style={{ fontSize: 10 }}
          >
            {upServiceCount}/{localServices.length} UP
          </span>
        </div>
        <div className="systems-services-grid">
          {localServices.map((svc) => {
            const meta = SERVICE_META[svc.name] ?? { label: svc.name, port: "" };
            return (
              <button
                type="button"
                key={svc.name}
                className={`systems-service-card ${svc.up ? "up" : ""}`}
                onClick={() => svc.name !== "jarvis" && void handleServiceToggle(svc.name, svc.up)}
                disabled={Boolean(busyServices[svc.name]) || svc.name === "jarvis"}
                title={`${svc.url}${svc.detail ? ` — ${svc.detail}` : ""}`}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
                  <span className={`hud-dot ${svc.up ? "emerald" : "off"}`} />
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontSize: 12, fontWeight: 600, color: svc.up ? "var(--text-main)" : "var(--text-muted)" }}>
                      {meta.label}{" "}
                      <span style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--text-dim)" }}>
                        {meta.port}
                      </span>
                    </div>
                    {svc.detail && (
                      <div
                        style={{
                          fontFamily: "var(--font-mono)",
                          fontSize: 9.5,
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
                      fontSize: 10,
                      color: svc.up ? "var(--emerald)" : "var(--text-dim)",
                    }}
                  >
                    {busyServices[svc.name] ? "..." : svc.up ? "UP" : "OFF"}
                  </span>
                  {svc.name !== "jarvis" && <Power size={12} style={{ opacity: 0.65 }} />}
                </span>
              </button>
            );
          })}
          {localServices.length === 0 && (
            <div style={{ fontSize: 12, color: "var(--text-dim)" }}>Probing stack services...</div>
          )}
        </div>
      </div>

      {/* Run History Table */}
      <div className="hud-card">
        <div className="hud-label">
          <span>INFERENCE RUN HISTORY ({activity?.runs.length ?? 0})</span>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <select
              className="select"
              style={{ width: "auto", padding: "3px 8px", fontSize: 11, fontFamily: "var(--font-mono)" }}
              value={modelFilter}
              onChange={(e) => setModelFilter(e.target.value)}
            >
              <option value="">All models</option>
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.id}
                </option>
              ))}
            </select>
          </div>
        </div>
        <div className="table-scroll" style={{ maxHeight: 320 }}>
          <table className="hud-table">
            <thead>
              <tr>
                <th>Time</th>
                <th>Model</th>
                <th>Prompt Tok</th>
                <th>Output Tok</th>
                <th>Cached</th>
                <th>Prefill</th>
                <th>Decode</th>
                <th>Duration</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {(activity?.runs ?? []).map((r) => {
                const dev = modelById.get(r.model_id)?.device;
                return (
                  <tr key={r.id}>
                    <td className="mono" style={{ color: "var(--text-muted)" }}>
                      {fmtTime(r.ts)}
                    </td>
                    <td>
                      <span className="mono" style={{ fontWeight: 600 }}>
                        {r.model_id}
                      </span>
                      {dev && (
                        <span style={{ fontSize: 9, color: "var(--text-dim)", marginLeft: 5 }}>{dev}</span>
                      )}
                    </td>
                    <td className="mono">{r.prompt_tokens.toLocaleString()}</td>
                    <td className="mono">{r.output_tokens.toLocaleString()}</td>
                    <td className="mono" style={{ color: "var(--text-muted)" }}>
                      {r.cached_tokens ? r.cached_tokens.toLocaleString() : "--"}
                    </td>
                    <td className="mono" style={{ color: "var(--cyan)" }}>
                      {r.prefill_tps ? `${r.prefill_tps} t/s` : "--"}
                    </td>
                    <td className="mono" style={{ color: "var(--emerald)" }}>
                      {r.decode_tps ? `${r.decode_tps} t/s` : "--"}
                    </td>
                    <td className="mono">{r.duration_s !== null ? `${r.duration_s}s` : "--"}</td>
                    <td>
                      <span className={`pill ${String(r.status).startsWith("2") ? "emerald" : "crimson"}`}>
                        {r.status}
                      </span>
                    </td>
                  </tr>
                );
              })}
              {(!activity || activity.runs.length === 0) && (
                <tr>
                  <td colSpan={9} style={{ textAlign: "center", color: "var(--text-dim)", padding: 18 }}>
                    No inference runs recorded yet. Send a message to J.A.R.V.I.S. or run an OpenCode session.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>

        {/* Mobile Card Roster (replaces 9-column table on phones) */}
        <div className="systems-mobile-cards">
          {models.map((m) => {
            const stat = activity?.by_model.find((b) => b.model_id === m.id);
            const isLoaded = loaded.has(m.id);
            const isText = isTextModel(m);
            const targetId = modelTargetId(m);
            const isPeer = Boolean(m.peer);
            const isJarvis = settings.default_model === m.id;
            const isDefaultAgent = settings.default_coding_model === m.id;
            const isTargetAgent = isText && effectiveTargets[targetId] === m.id;
            const badgeClass =
              targetId === "SYCL0" ? "" : targetId === "SYCL1" ? "amber" : isPeer ? "emerald" : "crimson";
            return (
              <div key={m.id} className="systems-model-card">
                <div className="systems-model-card-top">
                  <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0 }}>
                    <span className={`hud-dot ${isLoaded ? "emerald" : "off"}`} />
                    <span className="mono" style={{ fontWeight: 600, fontSize: 12, overflow: "hidden", textOverflow: "ellipsis" }}>
                      {m.id}
                    </span>
                  </div>
                  <span className={`pill ${badgeClass}`} style={{ fontSize: 9 }}>
                    {targetId}
                  </span>
                </div>
                <div className="systems-model-card-meta">
                  <span>{m.vram_gb}G · {isText ? `${(m.slot_context / 1024).toFixed(0)}k ctx` : (m.modality || "media")}</span>
                  {stat?.avg_decode_tps ? <span style={{ color: "var(--emerald)" }}>{stat.avg_decode_tps} t/s</span> : null}
                  {stat?.runs ? <span>{stat.runs} runs</span> : null}
                </div>
                <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                  {isText ? (
                    <>
                      <button type="button" className={`btn sm ${isJarvis ? "primary" : "ghost"}`} onClick={() => onAssignJarvis(m.id)}>
                        JARVIS
                      </button>
                      <button
                        type="button"
                        className={`btn sm ${isTargetAgent ? (isPeer ? "primary" : "amber") : "ghost"}`}
                        onClick={() => onAssignTargetAgent(targetId, m.id)}
                      >
                        {targetId}
                      </button>
                      <button type="button" className={`btn sm ${isDefaultAgent ? "amber" : "ghost"}`} onClick={() => onAssignAgent(m.id)}>
                        DEF
                      </button>
                    </>
                  ) : (
                    <span className="pill muted" style={{ fontSize: 10 }}>STUDIO</span>
                  )}
                  {isLoaded ? (
                    <button type="button" className="btn ghost sm" onClick={() => void handleUnload(m.id)} disabled={Boolean(busyModels[m.id])}>
                      {busyModels[m.id] ? "..." : "Unload"}
                    </button>
                  ) : (
                    <button type="button" className="btn ghost sm" onClick={() => void handleLoad(m.id)} disabled={Boolean(busyModels[m.id])}>
                      {busyModels[m.id] ? "..." : "Load"}
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* LAI Stack Services Control Grid */}
      <div className="hud-card">
        <div className="hud-label">
          <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <Power size={13} /> LAI STACK SERVICES
          </span>
          <span
            className={`pill ${upServiceCount === localServices.length && localServices.length > 0 ? "emerald" : "muted"}`}
            style={{ fontSize: 10 }}
          >
            {upServiceCount}/{localServices.length} UP
          </span>
        </div>
        <div className="systems-services-grid">
          {localServices.map((svc) => {
            const meta = SERVICE_META[svc.name] ?? { label: svc.name, port: "" };
            return (
              <button
                type="button"
                key={svc.name}
                className={`systems-service-card ${svc.up ? "up" : ""}`}
                onClick={() => svc.name !== "jarvis" && void handleServiceToggle(svc.name, svc.up)}
                disabled={Boolean(busyServices[svc.name]) || svc.name === "jarvis"}
                title={`${svc.url}${svc.detail ? ` — ${svc.detail}` : ""}`}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 8, minWidth: 0 }}>
                  <span className={`hud-dot ${svc.up ? "emerald" : "off"}`} />
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontSize: 12, fontWeight: 600, color: svc.up ? "var(--text-main)" : "var(--text-muted)" }}>
                      {meta.label}{" "}
                      <span style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--text-dim)" }}>
                        {meta.port}
                      </span>
                    </div>
                    {svc.detail && (
                      <div
                        style={{
                          fontFamily: "var(--font-mono)",
                          fontSize: 9.5,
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
                      fontSize: 10,
                      color: svc.up ? "var(--emerald)" : "var(--text-dim)",
                    }}
                  >
                    {busyServices[svc.name] ? "..." : svc.up ? "UP" : "OFF"}
                  </span>
                  {svc.name !== "jarvis" && <Power size={12} style={{ opacity: 0.65 }} />}
                </span>
              </button>
            );
          })}
          {localServices.length === 0 && (
            <div style={{ fontSize: 12, color: "var(--text-dim)" }}>Probing stack services...</div>
          )}
        </div>
      </div>

      {/* Full-Width Live llama-swap Log Stream */}
      <div className="hud-card">
        <div className="hud-label">
          <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <Terminal size={13} /> LIVE LLAMA-SWAP LOG STREAM
          </span>
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <input
              className="input"
              style={{ width: 180, padding: "3px 8px", fontSize: 11 }}
              value={logFilter}
              onChange={(e) => setLogFilter(e.target.value)}
              placeholder="Filter logs..."
            />
            <button type="button" className="btn ghost sm" onClick={() => setLogPaused((v) => !v)}>
              {logPaused ? <Play size={11} /> : <Pause size={11} />} {logPaused ? "Resume" : "Pause"}
            </button>
            <button type="button" className="btn ghost sm" onClick={() => setLogLines([])}>
              Clear
            </button>
            <button type="button" className={`btn sm ${logsExpanded ? "ghost" : "primary"}`} onClick={() => setLogsExpanded((v) => !v)}>
              {logsExpanded ? "Stop Stream" : "Stream Logs"}
            </button>
          </div>
        </div>
        {logsExpanded && (
          <pre ref={logPreRef} className="systems-log-pre">
            {filteredLogs.length > 0
              ? filteredLogs.join("\n")
              : "Connecting to llama-swap /logs/stream..."}
          </pre>
        )}
      </div>
    </div>
  );
}
