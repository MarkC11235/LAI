import { createContext, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Plus, Search, Trash2, X } from "lucide-react";
import { api } from "../api";
import { groupModelsByTarget, resolveEffectiveTargetModels } from "../utils/targets";
import {
  SETTINGS,
  SETTINGS_BY_ID,
  SETTINGS_TABS,
  settingMatches,
  type SettingsTab,
} from "../utils/settingsRegistry";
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

interface SettingsModalProps {
  settings: JarvisSettings;
  models: RegistryModel[];
  onSave: (patch: Partial<JarvisSettings>) => Promise<void>;
  onClose: () => void;
  /**
   * Open at one setting and highlight it: a registry id, optionally with a machine,
   * e.g. "review_mission_tasks" or "agent_models_by_target:HP".
   */
  focus?: string;
}

const FieldContext = createContext<{ query: string; focus: string }>({ query: "", focus: "" });

/** One setting: its label, its control, and the plain sentence on what it does. */
function Field({ id, children, check = false }: { id: string; children: ReactNode; check?: boolean }) {
  const { query, focus } = useContext(FieldContext);
  const info = SETTINGS_BY_ID[id];
  if (!info) return <>{children}</>;
  if (query && !settingMatches(info, query)) return null;
  const focused = focus.split(":")[0] === id;
  return (
    <div id={`setting-${id}`} className={`setting-field ${focused ? "focused" : ""}`}>
      {check ? (
        <label className="setting-check">
          {children}
          <span>{info.label}</span>
        </label>
      ) : (
        <>
          <label className="hud-label setting-label">{info.label}</label>
          {children}
        </>
      )}
      <div className="setting-help">{info.help}</div>
    </div>
  );
}

const TIER_LABELS: Record<string, string> = { auto: "Auto", "1": "Hard tasks", "2": "Light tasks" };

export function SettingsModal({ settings, models, onSave, onClose, focus = "" }: SettingsModalProps) {
  const focusTab = SETTINGS_BY_ID[focus.split(":")[0]]?.tab;
  const [tab, setTab] = useState<SettingsTab>(focusTab ?? "general");
  const [query, setQuery] = useState("");
  const [highlight, setHighlight] = useState(focus);
  const [form, setForm] = useState<JarvisSettings>(settings);
  const [saving, setSaving] = useState(false);
  const [memories, setMemories] = useState<MemoryItem[]>([]);
  const [memContent, setMemContent] = useState("");
  const [memCategory, setMemCategory] = useState<MemoryCategory>("preference");
  const [memProject, setMemProject] = useState("");
  const [newCheckProject, setNewCheckProject] = useState("");
  const bodyRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    void api.listMemories().then(setMemories).catch(() => {});
  }, []);

  // Bring a linked setting into view and flash it.
  useEffect(() => {
    if (!focus) return;
    const [base, target] = focus.split(":");
    const el =
      (target && document.getElementById(`setting-${base}-${target}`)) || document.getElementById(`setting-${base}`);
    el?.scrollIntoView({ block: "center" });
    const t = window.setTimeout(() => setHighlight(""), 2500);
    return () => clearTimeout(t);
  }, [focus]);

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
  const checkCommands = form.worktree_check_commands ?? {};
  const tiers = form.target_tiers ?? {};

  const handleSubmit = async () => {
    setSaving(true);
    try {
      // Blank lines aren't commands; a project left with none goes back to detected ones.
      const checks: Record<string, string[]> = {};
      for (const [project, cmds] of Object.entries(form.worktree_check_commands ?? {})) {
        const kept = cmds.map((c) => c.trim()).filter(Boolean);
        if (kept.length) checks[project] = kept;
      }
      await onSave({ ...form, worktree_check_commands: checks });
      onClose();
    } finally {
      setSaving(false);
    }
  };

  const renderTab = (id: SettingsTab): ReactNode => {
    switch (id) {
      case "general":
        return (
          <>
            <Field id="default_chat_mode">
              <select
                className="select"
                value={form.default_chat_mode ?? "act"}
                onChange={(e) => setForm({ ...form, default_chat_mode: e.target.value as ChatMode })}
              >
                <option value="act">Act: use tools</option>
                <option value="plan">Plan: read and plan only</option>
              </select>
            </Field>
            <Field id="confirm_before_action" check>
              <input
                type="checkbox"
                checked={form.confirm_before_action ?? true}
                onChange={(e) => setForm({ ...form, confirm_before_action: e.target.checked })}
              />
            </Field>
            <Field id="auto_approve_tools">
              {(form.auto_approve_tools ?? []).length > 0 ? (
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
              ) : (
                <div className="setting-empty">None: he asks before every action.</div>
              )}
            </Field>
            <Field id="chat_wait_limit_minutes">
              <input
                className="input"
                type="number"
                min={0}
                max={120}
                value={form.chat_wait_limit_minutes ?? 15}
                onChange={(e) => setForm({ ...form, chat_wait_limit_minutes: Math.max(0, Number(e.target.value) || 0) })}
                style={{ maxWidth: 120 }}
              />
            </Field>
            <Field id="auto_open_coding_tab" check>
              <input
                type="checkbox"
                checked={form.auto_open_coding_tab}
                onChange={(e) => setForm({ ...form, auto_open_coding_tab: e.target.checked })}
              />
            </Field>
            <Field id="projects_root">
              <input
                className="input"
                value={form.projects_root}
                onChange={(e) => setForm({ ...form, projects_root: e.target.value })}
                placeholder="~/projects"
              />
            </Field>
            <Field id="default_location">
              <input
                className="input"
                value={form.default_location ?? ""}
                onChange={(e) => setForm({ ...form, default_location: e.target.value })}
                placeholder="e.g. Austin, TX"
              />
            </Field>
          </>
        );

      case "jarvis":
        return (
          <>
            <Field id="default_model">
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
            </Field>
            <Field id="reasoning_effort">
              <select
                className="select"
                value={form.reasoning_effort ?? "auto"}
                onChange={(e) => setForm({ ...form, reasoning_effort: e.target.value as ReasoningEffort })}
              >
                <option value="auto">Auto (brief for voice, more when typed, most in Plan)</option>
                <option value="xhigh">Extra high</option>
                <option value="high">High</option>
                <option value="medium">Medium</option>
                <option value="low">Low</option>
                <option value="off">Off (no thinking)</option>
              </select>
            </Field>
            <Field id="system_prompt">
              <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 4 }}>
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
                  Reset to built-in
                </button>
              </div>
              <textarea
                className="textarea"
                rows={9}
                value={form.system_prompt}
                onChange={(e) => setForm({ ...form, system_prompt: e.target.value })}
              />
            </Field>
          </>
        );

      case "agents":
        return (
          <>
            <Field id="agent_models_by_target">
              {targetGroups.length > 0 ? (
                <div className="setting-machines">
                  {targetGroups.map((g) => (
                    <div
                      key={g.id}
                      id={`setting-agent_models_by_target-${g.id}`}
                      className={`setting-machine-row ${highlight === `agent_models_by_target:${g.id}` ? "focused" : ""}`}
                    >
                      <span className="setting-machine-name">{g.label}</span>
                      <select
                        className="select"
                        aria-label={`${g.label} coding agent model`}
                        value={effectiveTargets[g.id] ?? g.models[0]?.id ?? ""}
                        onChange={(e) =>
                          setForm({
                            ...form,
                            agent_models_by_target: { ...(form.agent_models_by_target ?? {}), [g.id]: e.target.value },
                          })
                        }
                      >
                        {g.models.map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.id}
                          </option>
                        ))}
                      </select>
                      <select
                        className="select"
                        aria-label={`${g.label} task size`}
                        title="Hard tasks go to machines marked for them first; Auto guesses from the model"
                        value={String(tiers[g.id] ?? "auto")}
                        onChange={(e) => {
                          const next = { ...tiers };
                          if (e.target.value === "auto") delete next[g.id];
                          else next[g.id] = Number(e.target.value);
                          setForm({ ...form, target_tiers: next });
                        }}
                      >
                        {Object.entries(TIER_LABELS).map(([v, label]) => (
                          <option key={v} value={v}>
                            {label}
                          </option>
                        ))}
                      </select>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="setting-empty">No machines with text models found.</div>
              )}
            </Field>
            <Field id="default_coding_model">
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
            </Field>
            <Field id="orchestrator_mode">
              <select
                className="select"
                value={form.orchestrator_mode ?? "supervised"}
                onChange={(e) => setForm({ ...form, orchestrator_mode: e.target.value as OrchestratorMode })}
              >
                <option value="supervised">Supervised: I approve the merge</option>
                <option value="autonomous">Autonomous: he merges when it passes</option>
              </select>
            </Field>
            <Field id="review_mission_tasks" check>
              <input
                type="checkbox"
                checked={form.review_mission_tasks ?? true}
                onChange={(e) => setForm({ ...form, review_mission_tasks: e.target.checked })}
              />
            </Field>
            <Field id="worktree_check_commands">
              <div className="setting-checks">
                {Object.entries(checkCommands).map(([project, cmds]) => (
                  <div key={project} className="setting-check-row">
                    <span className="setting-machine-name">{project}</span>
                    <textarea
                      className="textarea"
                      rows={Math.max(1, cmds.length)}
                      aria-label={`${project} test commands, one per line`}
                      value={cmds.join("\n")}
                      onChange={(e) =>
                        setForm({
                          ...form,
                          worktree_check_commands: { ...checkCommands, [project]: e.target.value.split("\n") },
                        })
                      }
                      placeholder="One command per line, e.g. bash test.sh"
                    />
                    <button
                      type="button"
                      className="btn ghost sm"
                      title={`Use detected commands for ${project} again`}
                      onClick={() => {
                        const next = { ...checkCommands };
                        delete next[project];
                        setForm({ ...form, worktree_check_commands: next });
                      }}
                    >
                      <Trash2 size={12} />
                    </button>
                  </div>
                ))}
                <div className="setting-check-row">
                  <input
                    className="input"
                    value={newCheckProject}
                    onChange={(e) => setNewCheckProject(e.target.value)}
                    placeholder="Project name, e.g. Monster Survival"
                  />
                  <button
                    type="button"
                    className="btn sm"
                    disabled={!newCheckProject.trim() || newCheckProject.trim() in checkCommands}
                    onClick={() => {
                      setForm({ ...form, worktree_check_commands: { ...checkCommands, [newCheckProject.trim()]: [""] } });
                      setNewCheckProject("");
                    }}
                  >
                    <Plus size={12} /> Add project
                  </button>
                </div>
              </div>
            </Field>
            <Field id="lend_jarvis_model">
              <select
                className="select"
                value={form.lend_jarvis_model ?? "when_idle"}
                onChange={(e) => setForm({ ...form, lend_jarvis_model: e.target.value as "off" | "when_idle" | "always" })}
              >
                <option value="when_idle">When I&apos;m away</option>
                <option value="always">Always</option>
                <option value="off">Never</option>
              </select>
            </Field>
            <Field id="jarvis_idle_minutes">
              <input
                className="input"
                type="number"
                min={1}
                max={720}
                value={form.jarvis_idle_minutes ?? 20}
                disabled={(form.lend_jarvis_model ?? "when_idle") !== "when_idle"}
                onChange={(e) => setForm({ ...form, jarvis_idle_minutes: Math.max(1, Number(e.target.value) || 1) })}
                style={{ maxWidth: 120 }}
              />
            </Field>
            <Field id="agent_notify_mode">
              <select
                className="select"
                value={form.agent_notify_mode ?? "vocal"}
                onChange={(e) => setForm({ ...form, agent_notify_mode: e.target.value as AgentNotifyMode })}
              >
                <option value="vocal">Vocal: chime and spoken debrief</option>
                <option value="quiet">Quiet: chat message and notification</option>
              </select>
            </Field>
          </>
        );

      case "voice":
        return (
          <>
            <Field id="voice_mode">
              <select
                className="select"
                value={form.voice_mode}
                onChange={(e) => setForm({ ...form, voice_mode: e.target.value as VoiceMode })}
              >
                <option value="ptt">Hold to talk</option>
                <option value="toggle">Tap to start, tap to stop</option>
              </select>
            </Field>
            <Field id="tts_enabled" check>
              <input
                type="checkbox"
                checked={form.tts_enabled}
                onChange={(e) => setForm({ ...form, tts_enabled: e.target.checked })}
              />
            </Field>
            <Field id="tts_voice">
              <select
                className="select"
                value={`${form.tts_engine}:${form.tts_voice}`}
                onChange={(e) => {
                  const [eng, voice] = e.target.value.split(":");
                  setForm({ ...form, tts_engine: eng as "jarvis" | "kokoro" | "chatterbox", tts_voice: voice });
                }}
              >
                <option value="chatterbox:jarvis">J.A.R.V.I.S. (Chatterbox Turbo clone, fp16 on the voice node)</option>
                <option value="jarvis:jarvis">J.A.R.V.I.S. (Piper, F5-distilled)</option>
                <option value="jarvis:jarvis-v1">J.A.R.V.I.S. (Piper v1)</option>
                <option value="kokoro:bm_george">Kokoro · George (British male)</option>
                <option value="kokoro:bm_daniel">Kokoro · Daniel (British male)</option>
                <option value="kokoro:bm_lewis">Kokoro · Lewis (British male)</option>
              </select>
            </Field>
            <Field id="stt_model">
              <select
                className="select"
                value={form.stt_model ?? "deepdml/faster-whisper-large-v3-turbo-ct2"}
                onChange={(e) => setForm({ ...form, stt_model: e.target.value })}
              >
                <option value="deepdml/faster-whisper-large-v3-turbo-ct2">Whisper Large v3 Turbo (voice node GPU, most accurate)</option>
                <option value="Systran/faster-distil-whisper-medium.en">Distil-Whisper Medium (balanced, ~0.4 s)</option>
                <option value="Systran/faster-distil-whisper-small.en">Distil-Whisper Small (faster, ~0.2 s)</option>
                <option value="Systran/faster-whisper-base.en">Whisper Base (fastest, ~0.12 s)</option>
                <option value="Systran/faster-distil-whisper-large-v3">Distil-Whisper Large v3 (most accurate, ~2 s)</option>
              </select>
            </Field>
            <Field id="voice_dsp" check>
              <input
                type="checkbox"
                checked={form.voice_dsp}
                onChange={(e) => setForm({ ...form, voice_dsp: e.target.checked })}
              />
            </Field>
            <Field id="sfx_enabled" check>
              <input
                type="checkbox"
                checked={form.sfx_enabled}
                onChange={(e) => setForm({ ...form, sfx_enabled: e.target.checked })}
              />
            </Field>
          </>
        );

      case "media":
        return (
          <>
            <Field id="default_image_model">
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
                      [{m.device}] {m.id}
                    </option>
                  ))
                )}
              </select>
            </Field>
            <Field id="default_video_model">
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
                      [{m.device}] {m.id}
                    </option>
                  ))
                )}
              </select>
            </Field>
          </>
        );

      case "memory":
        return (
          <Field id="memories">
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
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
                style={{ flex: 1, minWidth: 160 }}
                value={memContent}
                onChange={(e) => setMemContent(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    e.preventDefault();
                    void handleAddMemory();
                  }
                }}
                placeholder="Add a preference or project note..."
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
              <div className="setting-memories">
                {memories.map((mem) => (
                  <div key={mem.id} className="setting-memory-row">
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
              <div className="setting-empty">No saved memories yet.</div>
            )}
          </Field>
        );
    }
  };

  const searching = query.trim().length > 0;
  const matchingTabs = searching
    ? SETTINGS_TABS.filter((t) => SETTINGS.some((s) => s.tab === t.id && settingMatches(s, query)))
    : [];

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-panel settings-panel" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
          <span style={{ fontFamily: "var(--font-mono)", fontSize: 13, color: "var(--cyan)", letterSpacing: "0.14em" }}>
            SETTINGS
          </span>
          <button className="btn ghost sm" onClick={onClose} aria-label="Close settings">
            <X size={15} />
          </button>
        </div>

        <div className="settings-search">
          <Search size={13} />
          <input
            className="input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search settings (e.g. approve, voice, HP, tests)"
            aria-label="Search settings"
          />
          {searching && (
            <button type="button" className="btn ghost sm" onClick={() => setQuery("")} aria-label="Clear search">
              <X size={12} />
            </button>
          )}
        </div>

        {!searching && (
          <div className="settings-tabs">
            {SETTINGS_TABS.map((t) => (
              <button
                key={t.id}
                type="button"
                className={`settings-tab-btn ${tab === t.id ? "active" : ""}`}
                onClick={() => setTab(t.id)}
              >
                {t.id === "memory" ? `${t.label} (${memories.length})` : t.label}
              </button>
            ))}
          </div>
        )}

        <FieldContext.Provider value={{ query: searching ? query : "", focus: highlight }}>
          <div className="settings-body" ref={bodyRef}>
            {searching ? (
              matchingTabs.length > 0 ? (
                matchingTabs.map((t) => (
                  <section key={t.id} className="settings-search-group">
                    <div className="settings-search-heading">{t.label}</div>
                    {renderTab(t.id)}
                  </section>
                ))
              ) : (
                <div className="setting-empty">No setting matches &ldquo;{query}&rdquo;.</div>
              )
            ) : (
              renderTab(tab)
            )}
          </div>
        </FieldContext.Provider>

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
            {saving ? "Saving..." : "Save"}
          </button>
        </div>
      </div>
    </div>
  );
}
