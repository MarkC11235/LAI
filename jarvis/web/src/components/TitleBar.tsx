import { Command, Menu, Minus, Settings, Square, X } from "lucide-react";
import type { StreamState } from "../api";
import type { CoreState, TelemetrySnapshot } from "../types";

interface TitleBarProps {
  coreState: CoreState;
  statusLine: string;
  sseState: StreamState;
  telemetry: TelemetrySnapshot | null;
  isDesktop: boolean;
  onToggleThreads: () => void;
  onOpenPalette: () => void;
  onOpenSettings: () => void;
  onOpenVoiceFocus: () => void;
  /** Open Systems → Machines at one machine ("local" or a peer key). */
  onOpenMachine: (key: string) => void;
}

interface MachineDot {
  key: string;
  label: string;
  state: "up" | "busy" | "down";
  detail: string;
}

const STATE_LABEL: Record<CoreState, string> = {
  idle: "Standing by",
  listening: "Listening",
  thinking: "Thinking",
  speaking: "Speaking",
  loading: "Loading model",
  alert: "llama-swap is down",
};

/** One dot per machine: this host (its GPU cards) and each remote peer. */
function machineDots(telemetry: TelemetrySnapshot | null): MachineDot[] {
  if (!telemetry) return [];
  const gpus = telemetry.gpus ?? [];
  const local: MachineDot = {
    key: "local",
    label: "This host",
    state: !telemetry.swap_up ? "down" : gpus.some((g) => g.model_id) ? "busy" : "up",
    detail: gpus.length
      ? gpus
          .map((g) => {
            const temp = g.pkg_temp_c !== null ? ` · ${g.pkg_temp_c}°C` : "";
            return `${g.id}: ${g.model_id ? g.model_id.replace("-mtp", "") : "idle"}${temp}`;
          })
          .join("\n")
      : telemetry.swap_up
        ? "llama-swap online"
        : "llama-swap down",
  };
  const peers = (telemetry.peers ?? []).map<MachineDot>((p) => {
    if (p.role === "voice") {
      const services = p.voice_services ?? [];
      return {
        key: p.key,
        label: p.label || p.id,
        state: p.up ? "up" : "down",
        detail: !p.up
          ? "Voice node unreachable"
          : `Voice node · ${services.map((s) => `${s.name} ${s.up ? "up" : "down"}`).join(", ")}`,
      };
    }
    return {
      key: p.key,
      label: p.label || p.id,
      state: !p.up ? "down" : p.loaded_models.length ? "busy" : "up",
      detail: !p.up ? "Unreachable" : p.loaded_models.length ? p.loaded_models.join(", ") : "Idle",
    };
  });
  return [local, ...peers];
}

export function TitleBar({
  coreState,
  statusLine,
  sseState,
  telemetry,
  isDesktop,
  onToggleThreads,
  onOpenPalette,
  onOpenSettings,
  onOpenVoiceFocus,
  onOpenMachine,
}: TitleBarProps) {
  const status = statusLine || STATE_LABEL[coreState];
  const dots = machineDots(telemetry);

  return (
    <header className="hud-titlebar">
      <div className="hud-titlebar-left">
        <button type="button" className="btn ghost sm" onClick={onToggleThreads} title="Toggle Sessions Sidebar">
          <Menu size={14} />
        </button>
        <button
          type="button"
          className={`title-core state-${coreState}`}
          onClick={onOpenVoiceFocus}
          title={`${status}\nOpen the voice HUD (Alt+V)`}
          aria-label={`J.A.R.V.I.S. ${status}. Open the voice HUD`}
        >
          <span className="title-core-ring" />
          <span className="title-core-ring outer" />
          <span className="title-core-dot" />
        </button>
        <div className="hud-brand">
          J.A.R.V.I.S.
          {sseState === "reconnecting" && <span className="pill amber title-pill">RECONNECTING…</span>}
        </div>
        {coreState !== "idle" && (
          <span className={`title-status desktop-only state-${coreState}`} title={status}>
            {status}
          </span>
        )}
      </div>

      <div className="hud-drag-spacer" />

      {dots.length > 0 && (
        <div className="title-machines">
          {dots.map((d) => (
            <button
              type="button"
              key={d.key}
              className="title-machine"
              title={`${d.label}\n${d.detail}`}
              onClick={() => onOpenMachine(d.key)}
            >
              <span className={`title-machine-dot ${d.state}`} />
              <span className="title-machine-label desktop-only">{d.label}</span>
            </button>
          ))}
        </div>
      )}

      <div className="hud-drag-spacer" />

      <div className="hud-titlebar-right">
        <button className="btn ghost sm desktop-only" onClick={onOpenPalette} title="Command Palette (Ctrl+K)">
          <Command size={13} /> <span className="title-kbd">Ctrl+K</span>
        </button>
        <button className="btn ghost sm" onClick={onOpenSettings} title="Settings">
          <Settings size={14} />
        </button>
        {isDesktop && (
          <div className="title-window-controls">
            <button className="btn ghost sm" onClick={() => void window.jarvisDesktop?.windowAction("minimize")}>
              <Minus size={13} />
            </button>
            <button className="btn ghost sm" onClick={() => void window.jarvisDesktop?.windowAction("maximize")}>
              <Square size={11} />
            </button>
            <button className="btn ghost sm" onClick={() => void window.jarvisDesktop?.windowAction("close")}>
              <X size={13} />
            </button>
          </div>
        )}
      </div>
    </header>
  );
}
