import { useMemo, useState } from "react";
import { X } from "lucide-react";
import { groupModelsByTarget, resolveEffectiveTargetModels } from "../utils/targets";
import type {
  AgentNotifyMode,
  ChatMode,
  JarvisSettings,
  OrchestratorMode,
  RegistryModel,
  VoiceMode,
} from "../types";

interface SettingsModalProps {
  settings: JarvisSettings;
  models: RegistryModel[];
  onSave: (patch: Partial<JarvisSettings>) => Promise<void>;
  onClose: () => void;
}

export function SettingsModal({ settings, models, onSave, onClose }: SettingsModalProps) {
  const [form, setForm] = useState<JarvisSettings>(settings);
  const [saving, setSaving] = useState(false);

  const textModels = models.filter((m) => m.engine !== "sd.cpp" && m.modality !== "image" && m.modality !== "video");
  const imageModels = models.filter((m) => m.engine === "sd.cpp" && m.modality === "image");
  const videoModels = models.filter((m) => m.engine === "sd.cpp" && m.modality === "video");
  const targetGroups = useMemo(() => groupModelsByTarget(models), [models]);
  const effectiveTargets = useMemo(() => resolveEffectiveTargetModels(form, models), [form, models]);

  const handleSubmit = async () => {
    setSaving(true);
    try {
      await onSave(form);
      onClose();
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-panel" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
          <span style={{ fontFamily: "var(--font-mono)", fontSize: 13, color: "var(--cyan)", letterSpacing: "0.14em" }}>
            J.A.R.V.I.S. CONFIGURATION
          </span>
          <button className="btn ghost sm" onClick={onClose}>
            <X size={15} />
          </button>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <div>
            <label className="hud-label" style={{ marginBottom: 4 }}>
              Default J.A.R.V.I.S. Model (recommended: SYCL0)
            </label>
            <select
              className="select"
              value={form.default_model}
              onChange={(e) => setForm({ ...form, default_model: e.target.value })}
            >
              {textModels.map((m) => (
                <option key={m.id} value={m.id}>
                  [{m.device}] {m.id} — {m.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="hud-label" style={{ marginBottom: 4 }}>
              Default Coding Agent Model (used when no machine is specified)
            </label>
            <select
              className="select"
              value={form.default_coding_model}
              onChange={(e) => setForm({ ...form, default_coding_model: e.target.value })}
            >
              {textModels.map((m) => (
                <option key={m.id} value={m.id}>
                  [{m.device}] {m.id} — {m.name}
                </option>
              ))}
            </select>
          </div>

          {targetGroups.length > 0 && (
            <div>
              <label className="hud-label" style={{ marginBottom: 4 }}>
                Coding Agent Model by Machine / Target (e.g. &ldquo;do task on HP&rdquo; or &ldquo;on SYCL1&rdquo;)
              </label>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                {targetGroups.map((g) => (
                  <div key={g.id}>
                    <div style={{ fontSize: 10, color: "var(--text-muted)", marginBottom: 3, fontFamily: "var(--font-mono)" }}>
                      {g.label}
                    </div>
                    <select
                      className="select"
                      value={effectiveTargets[g.id] ?? g.models[0]?.id ?? ""}
                      onChange={(e) =>
                        setForm({
                          ...form,
                          agent_models_by_target: {
                            ...(form.agent_models_by_target ?? {}),
                            [g.id]: e.target.value,
                          },
                        })
                      }
                    >
                      {g.models.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.id}
                        </option>
                      ))}
                    </select>
                  </div>
                ))}
              </div>
            </div>
          )}

          {(imageModels.length > 0 || videoModels.length > 0) && (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
              <div>
                <label className="hud-label" style={{ marginBottom: 4 }}>
                  Default Image Model (SYCL1)
                </label>
                <select
                  className="select"
                  value={form.default_image_model ?? ""}
                  onChange={(e) => setForm({ ...form, default_image_model: e.target.value })}
                  disabled={imageModels.length === 0}
                >
                  {imageModels.length === 0 ? (
                    <option value="">None enabled</option>
                  ) : (
                    imageModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.id}
                      </option>
                    ))
                  )}
                </select>
              </div>
              <div>
                <label className="hud-label" style={{ marginBottom: 4 }}>
                  Default Video Model (SYCL1)
                </label>
                <select
                  className="select"
                  value={form.default_video_model ?? ""}
                  onChange={(e) => setForm({ ...form, default_video_model: e.target.value })}
                  disabled={videoModels.length === 0}
                >
                  {videoModels.length === 0 ? (
                    <option value="">None enabled</option>
                  ) : (
                    videoModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.id}
                      </option>
                    ))
                  )}
                </select>
              </div>
            </div>
          )}

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
            <div>
              <label className="hud-label" style={{ marginBottom: 4 }}>
                Default Projects Root (editable)
              </label>
              <input
                className="input"
                value={form.projects_root}
                onChange={(e) => setForm({ ...form, projects_root: e.target.value })}
                placeholder="~/projects"
              />
            </div>
            <div>
              <label className="hud-label" style={{ marginBottom: 4 }}>
                Default Location (for weather · local only)
              </label>
              <input
                className="input"
                value={form.default_location ?? ""}
                onChange={(e) => setForm({ ...form, default_location: e.target.value })}
                placeholder="e.g. Austin, TX"
              />
            </div>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
            <div>
              <label className="hud-label" style={{ marginBottom: 4 }}>
                Default Voice Mode
              </label>
              <select
                className="select"
                value={form.voice_mode}
                onChange={(e) => setForm({ ...form, voice_mode: e.target.value as VoiceMode })}
              >
                <option value="ptt">Push-to-Talk (Hold to Speak)</option>
                <option value="toggle">Toggle (Tap to Start / Stop)</option>
              </select>
            </div>
            <div>
              <label className="hud-label" style={{ marginBottom: 4 }}>
                TTS Voice (CPU, 0 GB VRAM)
              </label>
              <select
                className="select"
                value={`${form.tts_engine}:${form.tts_voice}`}
                onChange={(e) => {
                  const [eng, voice] = e.target.value.split(":");
                  setForm({
                    ...form,
                    tts_engine: eng as "jarvis" | "kokoro" | "chatterbox",
                    tts_voice: voice,
                  });
                }}
              >
                <option value="chatterbox:jarvis">J.A.R.V.I.S. Chatterbox Turbo (CPU Clone · :8004)</option>
                <option value="jarvis:jarvis">J.A.R.V.I.S. Piper (Laso244 F5-distilled · :8003)</option>
                <option value="jarvis:jarvis-v1">J.A.R.V.I.S. Piper v1 (jgkawell high · :8003)</option>
                <option value="kokoro:bm_george">Kokoro · George (British Male · :8001)</option>
                <option value="kokoro:bm_daniel">Kokoro · Daniel (British Male · :8001)</option>
                <option value="kokoro:bm_lewis">Kokoro · Lewis (British Male · :8001)</option>
              </select>
            </div>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
            <div>
              <label className="hud-label" style={{ marginBottom: 4 }}>
                Speech-to-Text (STT) Model (CPU · :8001)
              </label>
              <select
                className="select"
                value={form.stt_model ?? "Systran/faster-distil-whisper-medium.en"}
                onChange={(e) => setForm({ ...form, stt_model: e.target.value })}
              >
                <option value="Systran/faster-distil-whisper-medium.en">Distil-Whisper Medium.en (Balanced · ~0.4s · Recommended)</option>
                <option value="Systran/faster-distil-whisper-small.en">Distil-Whisper Small.en (Fastest · ~0.2s)</option>
                <option value="Systran/faster-whisper-base.en">Whisper Base.en (Ultra-Fast · ~0.12s)</option>
                <option value="Systran/faster-distil-whisper-large-v3">Distil-Whisper Large-v3 (Max Accuracy · ~2s)</option>
              </select>
            </div>
            <div>
              <label className="hud-label" style={{ marginBottom: 4 }}>
                Coding Agent Completion Alerts
              </label>
              <select
                className="select"
                value={form.agent_notify_mode ?? "vocal"}
                onChange={(e) => setForm({ ...form, agent_notify_mode: e.target.value as AgentNotifyMode })}
              >
                <option value="vocal">Vocal — Post debrief in chat, chime &amp; speak aloud</option>
                <option value="quiet">Quiet — Post debrief in chat &amp; HUD toast only</option>
              </select>
            </div>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
            <div>
              <label className="hud-label" style={{ marginBottom: 4 }}>
                Default Interaction Mode (New Sessions)
              </label>
              <select
                className="select"
                value={form.default_chat_mode ?? "act"}
                onChange={(e) => setForm({ ...form, default_chat_mode: e.target.value as ChatMode })}
              >
                <option value="act">Act — Full tools enabled (default)</option>
                <option value="plan">Plan — Read-only discussion &amp; planning first</option>
              </select>
            </div>
            <div>
              <label className="hud-label" style={{ marginBottom: 4 }}>
                Multi-Agent Orchestrator Mode
              </label>
              <select
                className="select"
                value={form.orchestrator_mode ?? "supervised"}
                onChange={(e) => setForm({ ...form, orchestrator_mode: e.target.value as OrchestratorMode })}
              >
                <option value="supervised">
                  Supervised — You approve branch merges
                </option>
                <option value="autonomous">
                  Autonomous — Auto-merge clean worktrees
                </option>
              </select>
            </div>
          </div>

          <div style={{ display: "flex", gap: 16, flexWrap: "wrap", fontSize: 12 }}>
            <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={form.confirm_before_action ?? true}
                onChange={(e) => setForm({ ...form, confirm_before_action: e.target.checked })}
              />
              Always Confirm Before Acting
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={form.tts_enabled}
                onChange={(e) => setForm({ ...form, tts_enabled: e.target.checked })}
              />
              Voice Replies (TTS)
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={form.voice_dsp}
                onChange={(e) => setForm({ ...form, voice_dsp: e.target.checked })}
              />
              Stark Comms Voice EQ
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={form.sfx_enabled}
                onChange={(e) => setForm({ ...form, sfx_enabled: e.target.checked })}
              />
              HUD Chimes (SFX)
            </label>
            <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={form.auto_open_coding_tab}
                onChange={(e) => setForm({ ...form, auto_open_coding_tab: e.target.checked })}
              />
              Auto-surface Coding Card
            </label>
          </div>

          <div>
            <label className="hud-label" style={{ marginBottom: 4 }}>
              <span>J.A.R.V.I.S. System Persona</span>
              <button
                type="button"
                className="btn ghost sm"
                onClick={async () => {
                  await onSave({ system_prompt: null as unknown as string });
                  onClose();
                }}
                title="Reset to the latest built-in J.A.R.V.I.S. persona prompt"
              >
                Reset to Default
              </button>
            </label>
            <textarea
              className="textarea"
              rows={6}
              value={form.system_prompt}
              onChange={(e) => setForm({ ...form, system_prompt: e.target.value })}
            />
          </div>

          <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 4 }}>
            <button className="btn ghost" onClick={onClose}>
              Cancel
            </button>
            <button className="btn primary" onClick={() => void handleSubmit()} disabled={saving}>
              {saving ? "Saving..." : "Save Configuration"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
