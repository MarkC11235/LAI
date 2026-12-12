import { useState } from "react";
import { X } from "lucide-react";
import type { JarvisSettings, RegistryModel, VoiceMode } from "../types";

interface SettingsModalProps {
  settings: JarvisSettings;
  models: RegistryModel[];
  onSave: (patch: Partial<JarvisSettings>) => Promise<void>;
  onClose: () => void;
}

export function SettingsModal({ settings, models, onSave, onClose }: SettingsModalProps) {
  const [form, setForm] = useState<JarvisSettings>(settings);
  const [saving, setSaving] = useState(false);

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
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  [{m.device}] {m.id} — {m.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="hud-label" style={{ marginBottom: 4 }}>
              Default Coding Agent Model (recommended: SYCL1)
            </label>
            <select
              className="select"
              value={form.default_coding_model}
              onChange={(e) => setForm({ ...form, default_coding_model: e.target.value })}
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  [{m.device}] {m.id} — {m.name}
                </option>
              ))}
            </select>
          </div>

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
                TTS Engine (CPU, 0 GB VRAM)
              </label>
              <select
                className="select"
                value={form.tts_engine}
                onChange={(e) => {
                  const eng = e.target.value as "jarvis" | "kokoro";
                  setForm({ ...form, tts_engine: eng, tts_voice: eng === "jarvis" ? "jarvis" : "bm_george" });
                }}
              >
                <option value="jarvis">jarvis-tts (:8003 Piper J.A.R.V.I.S.)</option>
                <option value="kokoro">Speaches (:8001 Kokoro British)</option>
              </select>
            </div>
          </div>

          <div style={{ display: "flex", gap: 16, flexWrap: "wrap", fontSize: 12 }}>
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
              J.A.R.V.I.S. System Persona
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
