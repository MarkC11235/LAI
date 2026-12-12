export type CoreState =
  | "idle"
  | "listening"
  | "loading"
  | "thinking"
  | "speaking"
  | "alert";

export type VoiceMode = "ptt" | "toggle";

export type WorkspaceTab =
  | "jarvis"
  | "coding"
  | "opencode"
  | "ldr"
  | "webui"
  | "swap";

export interface JarvisSettings {
  default_model: string;
  default_coding_model: string;
  projects_root: string;
  tts_enabled: boolean;
  tts_engine: "jarvis" | "kokoro" | "chatterbox";
  tts_voice: string;
  voice_dsp: boolean;
  voice_mode: VoiceMode;
  sfx_enabled: boolean;
  auto_open_coding_tab: boolean;
  system_prompt: string;
}

export interface RegistryModel {
  id: string;
  name: string;
  engine: string;
  device: string;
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

export interface TelemetrySnapshot {
  ts: number;
  swap_up: boolean;
  loaded_models: string[];
  gpus: GpuTelemetry[];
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
  created_at: number;
  updated_at: number;
  message_count?: number;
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
  prompt_tokens: number;
  completion_tokens: number;
  slot_context: number;
  context_pct: number;
  tokens_per_sec: number | null;
  elapsed_s: number;
}

export interface ChatMessage {
  id: string;
  thread_id: string;
  role: "user" | "assistant";
  content: string;
  reasoning: string;
  tool_calls: ToolCallRecord[];
  images: string[];
  meta: Partial<ChatMetrics>;
  created_at: number;
}

export interface CodingSessionSummary {
  id: string;
  title: string;
  project_dir: string;
  model_id: string;
  thread_id: string | null;
  updated_at: number;
  status: { type?: string; message?: string };
  tracked: boolean;
  local_url: string;
  tailscale_url: string;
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
      state?: { status?: string; title?: string; input?: unknown; output?: string };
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

export interface DesktopBridge {
  isDesktop: true;
  getToken: () => Promise<string | null>;
  setTab: (tab: WorkspaceTab, options?: { url?: string; rightRailOpen?: boolean }) => Promise<void>;
  setRightRail: (open: boolean) => Promise<void>;
  windowAction: (action: "minimize" | "maximize" | "close") => Promise<void>;
  onGlobalPtt: (cb: () => void) => () => void;
  onTabChange: (cb: (tab: WorkspaceTab) => void) => () => void;
}

declare global {
  interface Window {
    jarvisDesktop?: DesktopBridge;
  }
}
