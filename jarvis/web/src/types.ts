export type CoreState =
  | "idle"
  | "listening"
  | "loading"
  | "thinking"
  | "speaking"
  | "alert";

export type VoiceMode = "ptt" | "toggle";

export type ChatMode = "plan" | "act";

export type ReasoningEffort = "auto" | "off" | "low" | "medium" | "high" | "xhigh";

export type MemoryCategory = "general" | "preference" | "project" | "workflow" | "hardware";

export interface MemoryItem {
  id: string;
  category: MemoryCategory | string;
  key: string;
  content: string;
  project: string;
  source: string;
  created_at: number;
  updated_at: number;
}

export type AgentNotifyMode = "vocal" | "quiet";

export type OrchestratorMode = "supervised" | "autonomous";

export type WorkspaceTab = "jarvis" | "coding" | "studio" | "calendar" | "todos" | "systems";

export type MediaKind = "image" | "video";
export type MediaJobStatus = "queued" | "running" | "completed" | "failed" | "cancelled";

export interface MediaJob {
  id: string;
  kind: MediaKind;
  model_id: string;
  prompt: string;
  negative_prompt: string;
  params: Record<string, unknown>;
  status: MediaJobStatus;
  progress: number;
  stage?: string;
  upstream_job_id: string;
  file_name: string;
  file_url: string | null;
  mime_type: string;
  error: string;
  thread_id: string | null;
  created_at: number;
  updated_at: number;
  completed_at: number | null;
}

export type CalendarCategory = "general" | "work" | "personal" | "deadline" | "reminder";

export interface CalendarEvent {
  id: string;
  title: string;
  start_time: string;
  end_time: string;
  all_day: boolean;
  location: string;
  notes: string;
  category: CalendarCategory;
  created_at: number;
  updated_at: number;
}

export type TodoStatus = "open" | "in_progress" | "done" | "blocked";
export type TodoPriority = "low" | "normal" | "high" | "urgent";
export type TodoAssignee = "user" | "jarvis";

export interface TodoItem {
  id: string;
  title: string;
  notes: string;
  status: TodoStatus;
  priority: TodoPriority;
  due_date: string;
  project: string;
  assignee: TodoAssignee;
  auto_eligible: boolean;
  coding_session_id: string;
  created_at: number;
  updated_at: number;
  completed_at: number | null;
}

export interface JarvisSettings {
  default_model: string;
  default_coding_model: string;
  agent_models_by_target?: Record<string, string>;
  default_image_model?: string;
  default_video_model?: string;
  projects_root: string;
  default_location: string;
  tts_enabled: boolean;
  tts_engine: "jarvis" | "kokoro" | "chatterbox";
  tts_voice: string;
  stt_model: string;
  voice_dsp: boolean;
  voice_mode: VoiceMode;
  sfx_enabled: boolean;
  auto_open_coding_tab: boolean;
  agent_notify_mode: AgentNotifyMode;
  orchestrator_mode?: OrchestratorMode;
  /** J.A.R.V.I.S. reviews each finished worktree task before its dependents start. */
  review_mission_tasks?: boolean;
  /** Lend J.A.R.V.I.S.'s own model to one coding agent (the JARVIS target). */
  lend_jarvis_model?: "off" | "when_idle" | "always";
  jarvis_idle_minutes?: number;
  /** Per-project commands a task review runs, e.g. {"Monster Survival": ["bash test.sh"]}. */
  worktree_check_commands?: Record<string, string[]>;
  /** Per-machine task size: 1 = hard tasks first, 2 = light tasks. Missing = guessed. */
  target_tiers?: Record<string, number>;
  /** Stop a chat turn still waiting for its model after this many minutes (0 = never). */
  chat_wait_limit_minutes?: number;
  default_chat_mode?: ChatMode;
  reasoning_effort?: ReasoningEffort;
  confirm_before_action?: boolean;
  /** Action tools that run without an approval card ("Always allow"). */
  auto_approve_tools?: string[];
  system_prompt: string;
  /** Read-only: true when a saved prompt overrides the built-in default. */
  system_prompt_customized?: boolean;
}

export interface RegistryModel {
  id: string;
  name: string;
  engine: string;
  modality?: "text" | "image" | "video";
  device: string;
  peer?: string | null;
  peer_label?: string | null;
  peer_url?: string | null;
  vram_gb: number;
  context: number;
  slot_context: number;
  max_output: number;
  vision: boolean;
  tools: boolean;
  reasoning_field: string | null;
  ttl: number;
  notes: string;
}

export interface VoiceServiceStatus {
  name: string;
  port: number;
  role: string;
  up: boolean;
}

export interface PeerTelemetry {
  key: string;
  id: string;
  label: string;
  url: string;
  up: boolean;
  loaded_models: string[];
  cards?: Record<string, number>;
  /** "voice": a Settings.voice_peers node (no LLMs); "compute": a llama-swap peer. */
  role?: "compute" | "voice";
  voice_services?: VoiceServiceStatus[];
}

export interface GpuTelemetry {
  id: string;
  drm: string | null;
  capacity_gb: number;
  vram_used_est_gb: number;
  model_id: string | null;
  model_name: string | null;
  pkg_temp_c: number | null;
  vram_temp_c: number | null;
  fan_rpm: number | null;
  power_w: number | null;
  freq_mhz: number | null;
  max_freq_mhz: number | null;
}

export interface ServiceStatus {
  name: string;
  url: string;
  up: boolean;
  detail: string;
}

export interface TopologyService {
  id: string;
  label: string;
  role: string;
  layer: "frontend" | "core";
  port: number;
  url: string;
  remote_url: string | null;
  /** null until the first full service probe has run. */
  up: boolean | null;
  detail: string;
  controllable: boolean;
}

export interface TopologyCard {
  id: string;
  capacity_gb: number | null;
  used_gb: number;
  model_id: string | null;
  model_name: string | null;
  jarvis: boolean;
  temp_c: number | null;
  power_w: number | null;
}

export interface TopologyNode {
  id: string;
  key: string;
  label: string;
  role: string;
  up: boolean;
  link: string;
  url: string | null;
  cpu: string | null;
  cpu_pct: number | null;
  ram_used_gb: number | null;
  ram_total_gb: number | null;
  swap_used_gb?: number | null;
  swap_total_gb?: number | null;
  cpu_threads?: number | null;
  cards: TopologyCard[];
  extra_models?: string[];
  kind?: "main" | "compute" | "voice";
  voice_services?: VoiceServiceStatus[];
}

export interface TopologyEdge {
  from: string;
  to: string;
  label: string;
}

export interface TrafficModel {
  /** Slots generating now; null when the engine has no /slots (vLLM, sd.cpp). */
  processing: number | null;
  slots: number | null;
  state: string;
  node: string;
}

export interface TrafficNode {
  processing: boolean;
  models: string[];
  recent?: { requests: number; output_tokens: number; last_tps: number | null; last_model: string | null };
}

export interface TopologyTraffic {
  ts: number;
  window_s: number;
  models: Record<string, TrafficModel>;
  nodes: Record<string, TrafficNode>;
  jarvis_inflight: number;
  jarvis_models: string[];
}

export interface Topology {
  tailscale_dns: string | null;
  clients: { id: string; label: string; detail: string };
  services: TopologyService[];
  nodes: TopologyNode[];
  edges: TopologyEdge[];
  jarvis_model: string;
}

export interface TelemetrySnapshot {
  ts: number;
  swap_up: boolean;
  loaded_models: string[];
  gpus: GpuTelemetry[];
  peers?: PeerTelemetry[];
  host: {
    cpu_model: string | null;
    cpu_threads: number | null;
    cpu_pct: number | null;
    cpu_ghz: number | null;
    cpu_max_ghz: number | null;
    cpu_temp_c: number | null;
    ccd1_temp_c: number | null;
    ccd2_temp_c: number | null;
    load_1m: number | null;
    load_5m: number | null;
    load_15m: number | null;
    ram_used_gb: number | null;
    ram_total_gb: number | null;
    ram_pct: number | null;
    ram_temp_c: number | null;
  };
  services: ServiceStatus[];
  tailscale_dns: string | null;
}

export interface Thread {
  id: string;
  title: string;
  model_id: string;
  mode?: ChatMode;
  created_at: number;
  updated_at: number;
  message_count?: number;
}

export interface PendingAction {
  id: string;
  thread_id: string | null;
  tool_name: string;
  arguments: Record<string, unknown>;
  summary: string;
  status: "pending" | "approved" | "rejected" | "executed" | "failed";
  result: Record<string, unknown>;
  error: string;
  created_at: number;
  updated_at: number;
}

export interface ToolCallRecord {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
  result?: Record<string, unknown>;
  pending?: boolean;
}

export interface ChatMetrics {
  model_id: string;
  reasoning_effort?: string | null;
  prompt_tokens: number;
  completion_tokens: number;
  slot_context: number;
  context_pct: number;
  tokens_per_sec: number | null;
  elapsed_s: number;
}

export interface ChatMessageMeta extends Partial<ChatMetrics> {
  proactive?: boolean;
  kind?: string;
  session_id?: string;
  permission_id?: string;
  project?: string;
  changed_files?: string[];
  /** The turn was stopped (by you, or by the server with stop_reason). */
  aborted?: boolean;
  /** He announced this action but called no tool for it (the HUD offers "Do it"). */
  announced_action?: string;
  /** The approved action an `action_followup` message reports as failed. */
  action_id?: string;
  /** Why the server stopped the turn (waited or stalled too long). */
  stop_reason?: string;
  /** Each stage of the turn with times (seconds from its start). */
  timeline?: { at: number; until?: number; phase: string; message: string; tool?: string }[];
}

export interface ChatMessage {
  id: string;
  thread_id: string;
  role: "user" | "assistant";
  content: string;
  reasoning: string;
  tool_calls: ToolCallRecord[];
  images: string[];
  meta: ChatMessageMeta;
  created_at: number;
}

export interface CodingSessionSummary {
  watch?: { state: string; age: number; observed: number; next_check: number; alert: boolean };
  id: string;
  title: string;
  project_dir: string;
  repo_dir?: string;
  worktree_dir?: string;
  branch_name?: string;
  base_commit?: string;
  target?: string;
  mission_id?: string;
  role?: string;
  /** When the user hid it from the chat (display only); null = shown. Tracked sessions only. */
  hidden_at?: number | null;
  model_id: string;
  thread_id: string | null;
  updated_at: number;
  status: { type?: string; message?: string };
  tracked: boolean;
  local_url: string;
  tailscale_url: string;
}

export interface WorktreeInfo {
  session_id: string;
  title?: string;
  target?: string | null;
  repo_dir: string;
  worktree_dir: string;
  branch_name: string;
  base_commit: string;
  exists: boolean;
  branch_exists: boolean;
  main_repo_clean: boolean;
  commits: string[];
  uncommitted_files: string[];
  has_changes: boolean;
  diff_stat: string;
  diff_preview: string;
  merge_check: { clean: boolean; conflicts: string[] };
}

export type MissionComplexity = "high" | "medium" | "low";
export type MissionStatus = "running" | "reviewing" | "awaiting_user" | "completed" | "failed" | "aborted";
export type MissionTaskStatus = "queued" | "running" | "waiting_permission" | "waiting_input" | "in_review" | "done" | "failed" | "aborted";

export interface MissionTask {
  id: string;
  mission_id: string;
  role: string;
  title: string;
  prompt: string;
  complexity: MissionComplexity;
  target: string;
  resolved_target: string;
  model_id: string;
  depends_on: string[];
  use_worktree: boolean;
  opencode_session_id: string;
  worktree_dir: string;
  branch_name: string;
  status: MissionTaskStatus;
  result_summary: string;
  changed_files: string[];
  error: string;
  /** Why a queued task hasn't started, from the dispatcher (empty once it runs). */
  wait_reason?: string;
  created_at: number;
  updated_at: number;
  completed_at: number | null;
}

export interface MissionNote {
  id: string;
  mission_id: string;
  author: string;
  content: string;
  created_at: number;
}

export interface Mission {
  id: string;
  thread_id: string | null;
  title: string;
  goal: string;
  project: string;
  repo_dir: string;
  base_branch: string;
  base_commit: string;
  mode: OrchestratorMode;
  status: MissionStatus;
  coordinator_turns: number;
  max_turns: number;
  summary: string;
  tasks: MissionTask[];
  notes: MissionNote[];
  created_at: number;
  updated_at: number;
  completed_at: number | null;
  /** When the user hid it from the chat (display only); null = shown. */
  hidden_at?: number | null;
}

export interface MissionStatusResponse {
  mission: Mission;
  worktrees: Record<string, WorktreeInfo>;
  fleet: Array<{
    target: string;
    model_id: string;
    tier: number;
    online: boolean;
    busy: boolean;
  }>;
}

export interface CodingPermission {
  id: string;
  sessionID?: string;
  title?: string;
  permission?: string;
  patterns?: string[];
  metadata?: Record<string, unknown>;
}

export interface CodingSessionDetail {
  id: string;
  local_url: string;
  tailscale_url: string;
  session: Record<string, unknown>;
  status: { type?: string; message?: string };
  messages: Array<{
    info?: { id?: string; role?: string; time?: { created?: number } };
    parts?: Array<{
      type?: string;
      text?: string;
      tool?: string;
      state?: {
        status?: string;
        title?: string;
        input?: unknown;
        output?: string;
        error?: string;
        metadata?: Record<string, unknown>;
      };
    }>;
  }>;
  diffs: Array<{ file?: string; path?: string; additions?: number; deletions?: number }>;
  permissions: CodingPermission[];
}

export interface ProjectEntry {
  name: string;
  path: string;
  is_git: boolean;
}

export interface SwapRunRecord {
  id: string;
  ts: number;
  model_id: string;
  prompt_tokens: number;
  output_tokens: number;
  cached_tokens: number;
  prefill_tps: number | null;
  decode_tps: number | null;
  duration_s: number | null;
  status: number | string;
  source: string;
}

export interface SwapModelStats {
  model_id: string;
  runs: number;
  prompt_tokens: number;
  output_tokens: number;
  avg_decode_tps: number | null;
  peak_decode_tps: number | null;
  avg_prefill_tps: number | null;
  avg_duration_s: number | null;
  last_ts: number;
}

export interface SwapActivityResponse {
  source: string;
  summary: {
    total_runs: number;
    total_prompt_tokens: number;
    total_output_tokens: number;
    total_cached_tokens?: number;
    total_tokens: number;
    avg_decode_tps: number | null;
    peak_decode_tps: number | null;
    avg_prefill_tps: number | null;
  };
  by_model: SwapModelStats[];
  runs: SwapRunRecord[];
}

export interface DesktopBridge {
  isDesktop: true;
  getToken: () => Promise<string | null>;
  windowAction: (action: "minimize" | "maximize" | "close") => Promise<void>;
  onGlobalPtt: (cb: () => void) => () => void;
}

declare global {
  interface Window {
    jarvisDesktop?: DesktopBridge;
  }
}

/** A background coordinator turn (review, answering a worker, wrap-up), from the orchestrator. */
export interface CoordinatorTurn {
  id: string;
  mission_id: string;
  mission_title: string;
  trigger: string;
  role: string;
  label: string;
  state: "queued" | "running";
  started_at: number;
}

/** A running chat turn as other devices see it (`chat_turn_live`, /api/chat/live). */
export interface LiveTurnSnapshot {
  thread_id: string;
  /** Unix seconds. */
  started_at: number;
  status: { phase?: string; message?: string; progress?: { done: number; total: number } | null; tool?: string };
  content: string;
  reasoning: string;
  tools: ToolCallRecord[];
}
