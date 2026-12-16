import { useEffect, useMemo, useState } from "react";
import { Plus, Trash2, X } from "lucide-react";
import { api } from "../api";
import { groupModelsByTarget, resolveEffectiveTargetModels } from "../utils/targets";
import type {
  AgentNotifyMode,
  ChatMode,
  JarvisSettings,
  MemoryCategory,
  MemoryItem,
  OrchestratorMode,
  ReasoningEffort,
  RegistryModel,
  VoiceMode,
} from "../types";

type SettingsTab = "general" | "models" | "voice" | "memory";

interface SettingsModalProps {
  settings: JarvisSettings;
  models: RegistryModel[];
  onSave: (patch: Partial<JarvisSettings>) => Promise<void>;
  onClose: () => void;
}

export function SettingsModal({ settings, models, onSave, onClose }: SettingsModalProps) {
  const [tab, setTab] = useState<SettingsTab>("general");
  const [form, setForm] = useState<JarvisSettings>(settings);
  const [saving, setSaving] = useState(false);
  const [memories, setMemories] = useState<MemoryItem[]>([]);
  const [memContent, setMemContent] = useState("");
  const [memCategory, setMemCategory] = useState<MemoryCategory>("preference");
  const [memProject, setMemProject] = useState("");

  useEffect(() => {
    void api.listMemories().then(setMemories).catch(() => {});
  }, []);

  const handleAddMemory = async () => {
    const trimmed = memContent.trim();
    if (!trimmed) return;
    try {
      const created = await api.createMemory({
        content: trimmed,
        category: memCategory,
        project: memProject.trim(),
      });
      setMemories((prev) => [created, ...prev.filter((m) => m.id !== created.id)]);
      setMemContent("");
      setMemProject("");
    } catch {
      /* ignore transient error */
    }
  };

  const handleDeleteMemory = async (id: string) => {
    try {
      await api.deleteMemory(id);
      setMemories((prev) => prev.filter((m) => m.id !== id));
    } catch {
      /* ignore */
    }
  };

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
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
          <span style={{ fontFamily: "var(--font-mono)", fontSize: 13, color: "var(--cyan)", letterSpacing: "0.14em" }}>
            J.A.R.V.I.S. CONFIGURATION
          </span>
          <button className="btn ghost sm" onClick={onClose}>
            <X size={15} />
          </button>
        </div>

        <div className="settings-tabs">
          {(
            [
              ["general", "General"],
              ["models", "Models"],
              ["voice", "Voice"],
              ["memory", `Memory (${memories.length})`],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              className={`settings-tab-btn ${tab === id ? "active" : ""}`}
              onClick={() => setTab(id)}
            >
              {label}
            </button>
          ))}
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 12, minHeight: 330 }}>
          {tab === "general" && (
            <>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                <div>
                  <label className="hud-label" style={{ marginBottom: 4 }}>
                    Default Interaction Mode
                  </label>
                  <select
                    className="select"
                    value={form.default_chat_mode ?? "act"}
                    onChange={(e) => setForm({ ...form, default_chat_mode: e.target.value as ChatMode })}
                  >
                    <option value="act">Act — Full tools (default)</option>
                    <option value="plan">Plan — Read-only first</option>
                  </select>
                </div>
                <div>
                  <label className="hud-label" style={{ marginBottom: 4 }}>
                    Reasoning Effort (0-reload)
                  </label>
                  <select
                    className="select"
                    value={form.reasoning_effort ?? "auto"}
                    onChange={(e) => setForm({ ...form, reasoning_effort: e.target.value as ReasoningEffort })}
                  >
                    <option value="auto">Auto (Low voice · Med/High typed · XHigh Plan)</option>
                    <option value="xhigh">XHigh (Deepest reasoning)</option>
                    <option value="high">High (Deep reasoning)</option>
                    <option value="medium">Medium (Balanced Flash-Next)</option>
                    <option value="low">Low (Fastest thinking)</option>
                    <option value="off">Off (No thinking tokens)</option>
                  </select>
                </div>
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                <div>
                  <label className="hud-label" style={{ marginBottom: 4 }}>
                    Projects Root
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
                    Default Location (weather · local only)
                  </label>
                  <input
                    className="input"
                    value={form.default_location ?? ""}
                    onChange={(e) => setForm({ ...form, default_location: e.target.value })}
                    placeholder="e.g. Austin, TX"
                  />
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
                    checked={form.auto_open_coding_tab}
                    onChange={(e) => setForm({ ...form, auto_open_coding_tab: e.target.checked })}
                  />
                  Auto-surface Coding Card
                </label>
              </div>

              {(form.auto_approve_tools ?? []).length > 0 && (
                <div>
                  <label className="hud-label" style={{ marginBottom: 4 }}>
                    Runs Without Asking (Always Allow)
                  </label>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    {(form.auto_approve_tools ?? []).map((tool) => (
                      <span key={tool} className="pill amber" style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                        {tool}
                        <button
                          type="button"
                          className="btn ghost sm"
                          style={{ padding: "0 4px" }}
                          title={`Ask before ${tool} again`}
                          onClick={() =>
                            setForm({
                              ...form,
                              auto_approve_tools: (form.auto_approve_tools ?? []).filter((t) => t !== tool),
                            })
                          }
                        >
                          ×
                        </button>
                      </span>
                    ))}
                  </div>
                  <div style={{ fontSize: 10.5, color: "var(--text-muted)", marginTop: 3 }}>
                    Added with &quot;Always allow&quot; on an approval card. Remove one to be asked again.
                  </div>
                </div>
              )}

              <div>
                <label className="hud-label" style={{ marginBottom: 4 }}>
                  <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    System Persona
                    <span
                      className={`pill ${settings.system_prompt_customized ? "amber" : "muted"}`}
                      style={{ fontSize: 9.5 }}
                      title={
                        settings.system_prompt_customized
                          ? "A saved custom prompt is in use; built-in prompt updates won't apply until you reset."
                          : "Using the built-in prompt; it updates automatically with J.A.R.V.I.S."
                      }
                    >
                      {settings.system_prompt_customized ? "CUSTOM" : "BUILT-IN"}
                    </span>
                  </span>
                  <button
                    type="button"
                    className="btn ghost sm"
                    onClick={async () => {
                      if (
                        settings.system_prompt_customized &&
                        !window.confirm("Discard your custom system prompt and use the built-in default?")
                      ) {
                        return;
                      }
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
                  rows={7}
                  value={form.system_prompt}
                  onChange={(e) => setForm({ ...form, system_prompt: e.target.value })}
                />
              </div>
            </>
          )}

          {tab === "models" && (
            <>
              <div>
                <label className="hud-label" style={{ marginBottom: 4 }}>
                  Default J.A.R.V.I.S. Model (recommended: qwen4-35b-c0)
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

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                <div>
                  <label className="hud-label" style={{ marginBottom: 4 }}>
                    Default Coding Agent Model
                  </label>
                  <select
                    className="select"
                    value={form.default_coding_model}
                    onChange={(e) => setForm({ ...form, default_coding_model: e.target.value })}
                  >
                    {textModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        [{m.device}] {m.id}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="hud-label" style={{ marginBottom: 4 }}>
                    Multi-Agent Orchestrator
                  </label>
                  <select
                    className="select"
                    value={form.orchestrator_mode ?? "supervised"}
                    onChange={(e) => setForm({ ...form, orchestrator_mode: e.target.value as OrchestratorMode })}
                  >
                    <option value="supervised">Supervised (Approve merges)</option>
                    <option value="autonomous">Autonomous (Auto-merge)</option>
                  </select>
                </div>
              </div>

              <div style={{ fontSize: 12 }}>
                <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={form.review_mission_tasks ?? true}
                    onChange={(e) => setForm({ ...form, review_mission_tasks: e.target.checked })}
                  />
                  Review Each Agent Task Before Dependents Start
                </label>
                <div style={{ fontSize: 10.5, color: "var(--text-muted)", marginTop: 3, marginLeft: 22 }}>
                  J.A.R.V.I.S. runs the project&apos;s tests, reads the diff, and approves or sends work back.
                  Adds one coordinator turn per task.
                </div>
              </div>

              <div>
                <label className="hud-label" style={{ marginBottom: 4 }}>
                  Lend J.A.R.V.I.S.&apos;s Model to a Coding Agent
                </label>
                <select
                  className="select"
                  value={form.lend_jarvis_model ?? "when_idle"}
                  onChange={(e) =>
                    setForm({ ...form, lend_jarvis_model: e.target.value as "off" | "when_idle" | "always" })
                  }
                >
                  <option value="when_idle">When I&apos;m away ({form.jarvis_idle_minutes ?? 20} min without chat)</option>
                  <option value="always">Always</option>
                  <option value="off">Off</option>
                </select>
                <div style={{ fontSize: 10.5, color: "var(--text-muted)", marginTop: 3 }}>
                  One mission task may run on his model when the other machines are busy. His replies wait
                  behind its requests (up to about a minute), so overnight runs suit it best.
                </div>
              </div>

              <div>
                <label className="hud-label" style={{ marginBottom: 4 }}>
                  Give Up Waiting for a Model After (minutes)
                </label>
                <input
                  className="input"
                  type="number"
                  min={0}
                  max={120}
                  value={form.chat_wait_limit_minutes ?? 15}
                  onChange={(e) =>
                    setForm({ ...form, chat_wait_limit_minutes: Math.max(0, Number(e.target.value) || 0) })
                  }
                  style={{ maxWidth: 120 }}
                />
                <div style={{ fontSize: 10.5, color: "var(--text-muted)", marginTop: 3 }}>
                  A reply still waiting for its model (loading, or busy with a coding agent) after this long is
                  stopped with the reason and a Retry button. 0 waits forever.
                </div>
              </div>

              {targetGroups.length > 0 && (
                <div>
                  <label className="hud-label" style={{ marginBottom: 4 }}>
                    Coding Agent Model by Machine / Target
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
            </>
          )}

          {tab === "voice" && (
            <>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                <div>
                  <label className="hud-label" style={{ marginBottom: 4 }}>
                    Voice Input Mode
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
                    <option value="Systran/faster-distil-whisper-medium.en">Distil-Whisper Medium.en (Balanced · ~0.4s)</option>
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
                    <option value="vocal">Vocal — Chat debrief, chime &amp; speech</option>
                    <option value="quiet">Quiet — Chat debrief &amp; toast only</option>
                  </select>
                </div>
              </div>

              <div style={{ display: "flex", gap: 16, flexWrap: "wrap", fontSize: 12, paddingTop: 4 }}>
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
              </div>
            </>
          )}

          {tab === "memory" && (
            <>
              <div style={{ fontSize: 12, color: "var(--text-muted)" }}>
                Durable preferences, architecture decisions, and project facts injected automatically across threads.
              </div>
              <div style={{ display: "flex", gap: 6 }}>
                <select
                  className="select"
                  style={{ width: 120, flexShrink: 0 }}
                  value={memCategory}
                  onChange={(e) => setMemCategory(e.target.value as MemoryCategory)}
                >
                  <option value="preference">preference</option>
                  <option value="project">project</option>
                  <option value="workflow">workflow</option>
                  <option value="hardware">hardware</option>
                  <option value="general">general</option>
                </select>
                <input
                  className="input"
                  style={{ width: 110, flexShrink: 0 }}
                  value={memProject}
                  onChange={(e) => setMemProject(e.target.value)}
                  placeholder="Project"
                />
                <input
                  className="input"
                  style={{ flex: 1 }}
                  value={memContent}
                  onChange={(e) => setMemContent(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      void handleAddMemory();
                    }
                  }}
                  placeholder="Add a durable preference or project note..."
                />
                <button
                  type="button"
                  className="btn sm primary"
                  onClick={() => void handleAddMemory()}
                  disabled={!memContent.trim()}
                >
                  <Plus size={13} /> Add
                </button>
              </div>

              {memories.length > 0 ? (
                <div
                  style={{
                    flex: 1,
                    maxHeight: 260,
                    overflowY: "auto",
                    display: "flex",
                    flexDirection: "column",
                    gap: 6,
                    padding: 8,
                    borderRadius: 8,
                    border: "1px solid var(--border-subtle)",
                    background: "rgba(0,0,0,0.22)",
                  }}
                >
                  {memories.map((mem) => (
                    <div
                      key={mem.id}
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 8,
                        fontSize: 12,
                      }}
                    >
                      <div style={{ minWidth: 0 }}>
                        <span className="pill muted" style={{ fontSize: 9.5, marginRight: 6 }}>
                          {mem.category}
                          {mem.project ? `/${mem.project}` : ""}
                        </span>
                        <span>{mem.content}</span>
                      </div>
                      <button
                        type="button"
                        className="btn ghost sm"
                        style={{ padding: "2px 5px", flexShrink: 0 }}
                        onClick={() => void handleDeleteMemory(mem.id)}
                        title="Delete memory"
                      >
                        <Trash2 size={12} />
                      </button>
                    </div>
                  ))}
                </div>
              ) : (
                <div style={{ fontSize: 12, color: "var(--text-dim)", padding: "12px 0" }}>
                  No saved memories yet. J.A.R.V.I.S. can save durable preferences here or you can add them above.
                </div>
              )}
            </>
          )}
        </div>

        <div style={{ display: "flex", justifyContent: "flex-end", alignItems: "center", gap: 8, marginTop: 14 }}>
          <span
            style={{ marginRight: "auto", fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--text-dim)" }}
            title="When this copy of the HUD was built (UTC). After an update, it should match the server's build."
          >
            HUD build {__BUILD_TIME__} UTC
          </span>
          <button className="btn ghost" onClick={onClose}>
            Cancel
          </button>
          <button className="btn primary" onClick={() => void handleSubmit()} disabled={saving}>
            {saving ? "Saving..." : "Save Configuration"}
          </button>
        </div>
      </div>
    </div>
  );
}
