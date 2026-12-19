/**
 * Every setting the Settings window shows: where it lives, what it's called, one plain
 * sentence on what it does, and extra words to find it by. The window, its search box and
 * the command palette all read this list, so a setting is described in one place.
 */

export type SettingsTab = "general" | "jarvis" | "agents" | "voice" | "media" | "memory";

export const SETTINGS_TABS: { id: SettingsTab; label: string }[] = [
  { id: "general", label: "General" },
  { id: "jarvis", label: "J.A.R.V.I.S." },
  { id: "agents", label: "Agents & Missions" },
  { id: "voice", label: "Voice" },
  { id: "media", label: "Media" },
  { id: "memory", label: "Memory" },
];

export interface SettingInfo {
  id: string;
  tab: SettingsTab;
  label: string;
  help: string;
  keywords?: string;
}

export const SETTINGS: SettingInfo[] = [
  // General
  {
    id: "default_chat_mode",
    tab: "general",
    label: "Default mode for new sessions",
    help: "Act lets him use every tool; Plan keeps him to reading and planning until you switch.",
    keywords: "plan act interaction",
  },
  {
    id: "confirm_before_action",
    tab: "general",
    label: "Ask before acting",
    help: "Actions (opening sessions, starting missions, merging...) wait for your Approve on a card.",
    keywords: "approve approval confirm always",
  },
  {
    id: "auto_approve_tools",
    tab: "general",
    label: "Runs without asking",
    help: "Tools you chose \"Always allow\" for on an approval card. Remove one to be asked again.",
    keywords: "always allow approve auto",
  },
  {
    id: "chat_wait_limit_minutes",
    tab: "general",
    label: "Give up waiting for a model after (minutes)",
    help: "A reply still waiting for its model (loading, or busy with an agent) this long is stopped with the reason and a Retry button. 0 waits forever.",
    keywords: "timeout stuck limit wait",
  },
  {
    id: "auto_open_coding_tab",
    tab: "general",
    label: "Show the coding card when a session opens",
    help: "Opens the coding session's card as soon as he starts one.",
    keywords: "coding card surface",
  },
  {
    id: "projects_root",
    tab: "general",
    label: "Projects folder",
    help: "Where your projects live; he finds a project by its folder name here.",
    keywords: "projects root path directory",
  },
  {
    id: "default_location",
    tab: "general",
    label: "Your location (weather)",
    help: "Used for weather when you don't name a place. Stays on this machine.",
    keywords: "weather city location",
  },

  // J.A.R.V.I.S.
  {
    id: "default_model",
    tab: "jarvis",
    label: "His model",
    help: "The model J.A.R.V.I.S. himself chats and coordinates missions with.",
    keywords: "jarvis model llm default chat",
  },
  {
    id: "reasoning_effort",
    tab: "jarvis",
    label: "Thinking effort",
    help: "How long he thinks before answering. Auto: brief for voice, more for typed questions, most in Plan mode. Changes take effect without reloading the model.",
    keywords: "reasoning effort thinking think",
  },
  {
    id: "system_prompt",
    tab: "jarvis",
    label: "Persona and instructions",
    help: "His system prompt. Edits replace the built-in one, which then stops updating; Reset brings it back.",
    keywords: "system prompt persona instructions personality",
  },

  // Agents & Missions
  {
    id: "default_coding_model",
    tab: "agents",
    label: "Default coding agent model",
    help: "Used for a coding session when no machine is chosen.",
    keywords: "coding agent model opencode default",
  },
  {
    id: "agent_models_by_target",
    tab: "agents",
    label: "Model and role per machine",
    help: "Which model a coding agent uses on each machine, and whether that machine takes hard tasks or light ones (Auto guesses from the model).",
    keywords: "machine target hp victus sycl peer tier model assign",
  },
  {
    id: "orchestrator_mode",
    tab: "agents",
    label: "Missions merge",
    help: "Supervised: you approve merging a finished mission. Autonomous: he merges it himself when everything passes.",
    keywords: "orchestrator supervised autonomous merge mission",
  },
  {
    id: "review_mission_tasks",
    tab: "agents",
    label: "Review each task before the next starts",
    help: "He runs the project's tests, reads the diff, and approves or sends work back before dependent tasks begin.",
    keywords: "review tests diff mission task",
  },
  {
    id: "worktree_check_commands",
    tab: "agents",
    label: "Test commands per project",
    help: "What a review runs to check a task. Projects not listed get detected commands (test.sh, make test, npm test, pytest, ruff).",
    keywords: "checks tests commands review worktree",
  },
  {
    id: "lend_jarvis_model",
    tab: "agents",
    label: "Lend his model to a coding agent",
    help: "One mission task may run on his model when the other machines are busy. His replies wait behind its requests, so this suits overnight runs.",
    keywords: "lend idle away jarvis model agent",
  },
  {
    id: "jarvis_idle_minutes",
    tab: "agents",
    label: "Away after (minutes without chat)",
    help: "For \"When I'm away\": how long since your last message before his model may be lent.",
    keywords: "idle away minutes lend",
  },
  {
    id: "agent_notify_mode",
    tab: "agents",
    label: "When an agent finishes",
    help: "Vocal: a chime and a spoken debrief. Quiet: a chat message and a notification only.",
    keywords: "alerts notify debrief chime vocal quiet",
  },

  // Voice
  {
    id: "voice_mode",
    tab: "voice",
    label: "Microphone button",
    help: "Hold to talk, or tap once to start and again to stop.",
    keywords: "push to talk ptt toggle mic microphone",
  },
  {
    id: "tts_enabled",
    tab: "voice",
    label: "Speak replies",
    help: "Reads his replies aloud.",
    keywords: "tts speech voice replies",
  },
  {
    id: "tts_voice",
    tab: "voice",
    label: "His voice",
    help: "The text-to-speech voice. Chatterbox and Kokoro run on the voice node's GPU (Victus) when it's up, and on this machine's CPU otherwise; Piper always fits on a CPU.",
    keywords: "tts voice chatterbox piper kokoro",
  },
  {
    id: "stt_model",
    tab: "voice",
    label: "Speech recognition",
    help: "The model that turns your speech into text on the voice node (Victus). Smaller is faster, larger is more accurate. If the voice node is down, this machine always uses Distil-Whisper Medium.",
    keywords: "stt whisper speech recognition transcription",
  },
  {
    id: "voice_dsp",
    tab: "voice",
    label: "Comms filter on his voice",
    help: "A subtle radio-style EQ on his speech.",
    keywords: "dsp eq filter stark",
  },
  {
    id: "sfx_enabled",
    tab: "voice",
    label: "Interface sounds",
    help: "Chimes for tool calls, approvals and finished work.",
    keywords: "sfx sounds chimes",
  },

  // Media
  {
    id: "default_image_model",
    tab: "media",
    label: "Image model",
    help: "Used when you ask for an image without naming a model.",
    keywords: "image picture generate",
  },
  {
    id: "default_video_model",
    tab: "media",
    label: "Video model",
    help: "Used when you ask for a video without naming a model.",
    keywords: "video generate clip",
  },

  // Memory
  {
    id: "memories",
    tab: "memory",
    label: "Saved memories",
    help: "Preferences and project facts he applies in every session. He adds some himself; you can add or delete them.",
    keywords: "memory remember preferences facts",
  },
];

export const SETTINGS_BY_ID: Record<string, SettingInfo> = Object.fromEntries(SETTINGS.map((s) => [s.id, s]));

/** Does a setting match a search query (every word must appear somewhere in it)? */
export function settingMatches(info: SettingInfo, query: string): boolean {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean);
  if (!words.length) return true;
  const tabLabel = SETTINGS_TABS.find((t) => t.id === info.tab)?.label ?? "";
  const hay = `${info.label} ${info.help} ${info.keywords ?? ""} ${tabLabel} ${info.id}`.toLowerCase();
  return words.every((w) => hay.includes(w));
}
