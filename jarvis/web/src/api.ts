import type {
  CoordinatorTurn,
  LiveTurnSnapshot,
  CalendarEvent,
  ChatMessage,
  ChatMode,
  CodingPermission,
  CodingSessionDetail,
  CodingSessionSummary,
  JarvisSettings,
  MediaJob,
  MediaKind,
  MemoryItem,
  Mission,
  MissionNote,
  MissionStatusResponse,
  PendingAction,
  ProjectEntry,
  ReasoningEffort,
  RegistryModel,
  SwapActivityResponse,
  TelemetrySnapshot,
  Topology,
  TopologyTraffic,
  Thread,
  TodoItem,
  WorktreeInfo,
} from "./types";

let bearerToken: string | null = null;

export function setAuthToken(token: string | null): void {
  bearerToken = token;
}

export function getAuthToken(): string | null {
  return bearerToken;
}

function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const h: Record<string, string> = { ...extra };
  if (bearerToken) {
    h["Authorization"] = `Bearer ${bearerToken}`;
  }
  return h;
}

async function req<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = authHeaders(
    init.body && !(init.body instanceof FormData)
      ? { "Content-Type": "application/json", ...(init.headers as Record<string, string> | undefined) }
      : (init.headers as Record<string, string> | undefined),
  );
  const res = await fetch(path, { ...init, headers, credentials: "include" });
  if (!res.ok) {
    const text = await res.text().catch(() => "");
    let detail = text;
    try {
      const parsed = JSON.parse(text);
      if (parsed.detail) detail = parsed.detail;
    } catch {
      /* raw text */
    }
    if (res.status === 405 && (init.method === "DELETE" || init.method === "PATCH")) {
      throw new Error(
        "the running J.A.R.V.I.S. server doesn't have this endpoint yet — restart it (systemctl --user restart lai-jarvis)",
      );
    }
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  authStatus: () => req<{ authenticated: boolean }>("/api/auth/status"),
  login: (token: string) =>
    req<{ ok: boolean }>("/api/auth/login", { method: "POST", body: JSON.stringify({ token }) }),
  logout: () => req<{ ok: boolean }>("/api/auth/logout", { method: "POST" }),

  getSettings: () => req<JarvisSettings>("/api/settings"),
  patchSettings: (patch: Partial<JarvisSettings>) =>
    req<JarvisSettings>("/api/settings", { method: "PATCH", body: JSON.stringify(patch) }),

  getModels: () =>
    req<{ cards: Record<string, number>; models: RegistryModel[]; loaded: string[] }>("/api/models"),
  loadModel: (id: string) =>
    req<{ ok: boolean }>(`/api/models/${id.split("/").map(encodeURIComponent).join("/")}/load`, {
      method: "POST",
    }),
  unloadModels: (id?: string) =>
    req<{ ok: boolean }>(
      id ? `/api/models/unload?model_id=${encodeURIComponent(id)}` : "/api/models/unload",
      { method: "POST" },
    ),

  getTelemetry: () => req<TelemetrySnapshot>("/api/telemetry"),
  getTopology: () => req<Topology>("/api/topology"),
  getTopologyTraffic: () => req<TopologyTraffic>("/api/topology/traffic"),
  coordinatorTurns: () => req<{ turns: CoordinatorTurn[] }>("/api/coordinator/turns"),
  getSwapActivity: (limit = 200, model?: string) =>
    req<SwapActivityResponse>(
      `/api/swap/activity?limit=${limit}${model ? `&model=${encodeURIComponent(model)}` : ""}`,
    ),
  getDiagnostics: (opts?: { since?: string; failures?: boolean; target?: string }) => {
    const qs = new URLSearchParams();
    if (opts?.since) qs.set("since", opts.since);
    if (opts?.failures) qs.set("failures", "true");
    if (opts?.target) qs.set("target", opts.target);
    const q = qs.toString();
    return req<{
      generated_at: string;
      services: Array<{ name: string; up: boolean; detail: string }>;
      memory_mib: Record<string, number>;
      registry: { errors: string[]; warnings: string[]; stale_gen: boolean; active_models: number };
      hints: Array<{ match: string; cause: string; fix: string }>;
      swap_log_tail: string[];
      journal_tails: Record<string, string[]>;
      events: Array<{
        at: string;
        kind: string;
        target: string;
        ok: boolean;
        duration_s?: number;
        summary?: string;
        log_tail?: string[];
      }>;
    }>(`/api/diagnostics${q ? `?${q}` : ""}`);
  },
  getDiagnosticsMarkdown: (opts?: { since?: string; failures?: boolean; target?: string }) => {
    const qs = new URLSearchParams();
    if (opts?.since) qs.set("since", opts.since);
    if (opts?.failures) qs.set("failures", "true");
    if (opts?.target) qs.set("target", opts.target);
    const q = qs.toString();
    return req<{ generated_at: string; markdown: string }>(
      `/api/diagnostics/markdown${q ? `?${q}` : ""}`,
    );
  },
  getLogsSnapshot: (source = "all", lines = 120) =>
    req<{ source: string; lines: string[]; text: string; generated_at: string }>(
      `/api/logs/snapshot?source=${encodeURIComponent(source)}&lines=${lines}`,
    ),
  controlService: (name: string, action: "start" | "stop" | "restart") =>
    req<{ ok: boolean }>(`/api/stack/service/${encodeURIComponent(name)}/${action}`, { method: "POST" }),

  listThreads: () => req<Thread[]>("/api/threads"),
  createThread: (title?: string, model_id?: string, mode?: ChatMode) =>
    req<Thread>("/api/threads", {
      method: "POST",
      body: JSON.stringify({ title: title || "New Session", model_id, mode }),
    }),
  updateThread: (id: string, patch: { title?: string; model_id?: string; mode?: ChatMode }) =>
    req<Thread>(`/api/threads/${encodeURIComponent(id)}`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),
  deleteThread: (id: string) =>
    req<{ ok: boolean }>(`/api/threads/${encodeURIComponent(id)}`, { method: "DELETE" }),
  listMessages: (threadId: string) =>
    req<ChatMessage[]>(`/api/threads/${encodeURIComponent(threadId)}/messages`),

  listPendingActions: (threadId?: string, status = "pending") => {
    const qs = new URLSearchParams({ status });
    if (threadId) qs.set("thread_id", threadId);
    return req<PendingAction[]>(`/api/actions/pending?${qs.toString()}`);
  },
  approveAction: (id: string) =>
    req<{ ok: boolean; action: PendingAction; result: Record<string, unknown>; follow_up?: boolean }>(
      `/api/actions/${encodeURIComponent(id)}/approve`,
      { method: "POST" },
    ),
  /** Stop the turn running in a thread (leaving the page does not stop it). */
  stopChat: (threadId: string) =>
    req<{ ok: boolean; running: boolean }>("/api/chat/stop", {
      method: "POST",
      body: JSON.stringify({ thread_id: threadId }),
    }),
  /** Threads with a turn running on the server now. */
  activeChats: () => req<{ thread_ids: string[] }>("/api/chat/active"),
  /** What the running turn in a thread has produced so far. */
  liveChat: (threadId: string) =>
    req<{ live: LiveTurnSnapshot | null }>(`/api/chat/live/${encodeURIComponent(threadId)}`),
  rejectAction: (id: string) =>
    req<{ ok: boolean; action: PendingAction }>(`/api/actions/${encodeURIComponent(id)}/reject`, {
      method: "POST",
    }),

  listMemories: (params?: { category?: string; project?: string; q?: string }) => {
    const qs = new URLSearchParams();
    if (params?.category) qs.set("category", params.category);
    if (params?.project) qs.set("project", params.project);
    if (params?.q) qs.set("q", params.q);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return req<MemoryItem[]>(`/api/memories${suffix}`);
  },
  createMemory: (body: { content: string; category?: string; key?: string; project?: string }) =>
    req<MemoryItem>("/api/memories", { method: "POST", body: JSON.stringify(body) }),
  deleteMemory: (id: string) =>
    req<{ ok: boolean }>(`/api/memories/${encodeURIComponent(id)}`, { method: "DELETE" }),

  transcribe: async (
    blob: Blob,
    filename = "speech.wav",
  ): Promise<{ text: string; suspicious?: boolean; elapsed_ms?: number }> => {
    const fd = new FormData();
    fd.append("file", blob, filename);
    return req<{ text: string; suspicious?: boolean; elapsed_ms?: number }>("/api/voice/stt", {
      method: "POST",
      body: fd,
    });
  },

  synthesize: async (text: string, engine?: string, voice?: string): Promise<ArrayBuffer> => {
    const res = await fetch("/api/voice/tts", {
      method: "POST",
      headers: authHeaders({ "Content-Type": "application/json" }),
      credentials: "include",
      body: JSON.stringify({ text, engine, voice }),
    });
    if (!res.ok) throw new Error(`TTS HTTP ${res.status}`);
    return res.arrayBuffer();
  },

  codingProjects: () =>
    req<{ projects_root: string; projects: ProjectEntry[] }>("/api/coding/projects"),
  supervision: () => req<{ last_poll: number; errors: number }>("/api/supervision"),
  checkAgent: (sid: string) => req<{ ok: boolean }>(
    `/api/supervision/${encodeURIComponent(sid)}/check`, { method: "POST" },
  ),
  codingSessions: () =>
    req<{ opencode_up: boolean; sessions: CodingSessionSummary[]; permissions: CodingPermission[] }>(
      "/api/coding/sessions",
    ),
  createCodingSession: (body: {
    project: string;
    task: string;
    model_id?: string;
    target?: string;
    title?: string;
    thread_id?: string;
    worktree?: boolean;
  }) =>
    req<Record<string, unknown>>("/api/coding/sessions", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  codingWorktree: (id: string) =>
    req<WorktreeInfo>(`/api/coding/sessions/${encodeURIComponent(id)}/worktree`),
  mergeCodingWorktree: (
    id: string,
    body: { commit_uncommitted?: boolean; commit_message?: string; cleanup?: boolean } = {},
  ) =>
    req<{ ok: boolean; merged_commit?: string; cleaned_up?: boolean }>(
      `/api/coding/sessions/${encodeURIComponent(id)}/worktree/merge`,
      { method: "POST", body: JSON.stringify(body) },
    ),
  cleanupCodingWorktree: (
    id: string,
    body: { delete_branch?: boolean; force?: boolean } = {},
  ) =>
    req<{ ok: boolean; removed_dir?: boolean; deleted_branch?: boolean }>(
      `/api/coding/sessions/${encodeURIComponent(id)}/worktree/cleanup`,
      { method: "POST", body: JSON.stringify(body) },
    ),

  // Multi-agent Missions (Mini-Swarms)
  listMissions: (status?: string, limit = 30) => {
    const qs = new URLSearchParams({ limit: String(limit) });
    if (status) qs.set("status", status);
    return req<Mission[]>(`/api/missions?${qs.toString()}`);
  },
  getMission: (id: string) =>
    req<MissionStatusResponse>(`/api/missions/${encodeURIComponent(id)}`),
  createMission: (body: {
    project: string;
    goal: string;
    title?: string;
    mode?: "supervised" | "autonomous";
    initial_note?: string;
    tasks: Array<{
      role: string;
      title?: string;
      prompt: string;
      complexity?: "high" | "medium" | "low";
      target?: string;
      depends_on?: string[];
      worktree?: boolean;
    }>;
  }) =>
    req<{ ok: boolean; mission: Mission; dispatched: unknown[] }>("/api/missions", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  dispatchMission: (id: string) =>
    req<{ ok: boolean; dispatched: unknown[] }>(`/api/missions/${encodeURIComponent(id)}/dispatch`, {
      method: "POST",
    }),
  addMissionNote: (id: string, content: string, author = "user") =>
    req<MissionNote>(`/api/missions/${encodeURIComponent(id)}/notes`, {
      method: "POST",
      body: JSON.stringify({ content, author }),
    }),
  mergeMission: (id: string, body: { commit_uncommitted?: boolean; cleanup?: boolean } = {}) =>
    req<{ ok: boolean; merged?: unknown[]; mission?: Mission; error?: string }>(
      `/api/missions/${encodeURIComponent(id)}/merge`,
      { method: "POST", body: JSON.stringify(body) },
    ),
  abortMission: (id: string) =>
    req<{ ok: boolean; mission: Mission }>(`/api/missions/${encodeURIComponent(id)}/abort`, {
      method: "POST",
    }),
  setMissionMode: (id: string, mode: "supervised" | "autonomous") =>
    req<Mission>(`/api/missions/${encodeURIComponent(id)}/mode`, {
      method: "POST",
      body: JSON.stringify({ mode }),
    }),
  // Hiding only clears an item from the chat; nothing is stopped, merged or deleted.
  hideMission: (id: string) =>
    req<Mission>(`/api/missions/${encodeURIComponent(id)}/hide`, { method: "POST" }),
  unhideMission: (id: string) =>
    req<Mission>(`/api/missions/${encodeURIComponent(id)}/unhide`, { method: "POST" }),
  hideCodingSession: (id: string) =>
    req<{ hidden_at: number | null }>(`/api/coding/sessions/${encodeURIComponent(id)}/hide`, { method: "POST" }),
  unhideCodingSession: (id: string) =>
    req<{ hidden_at: number | null }>(`/api/coding/sessions/${encodeURIComponent(id)}/unhide`, { method: "POST" }),
  hideFinished: () =>
    req<{ ok: boolean; missions_hidden: number; sessions_hidden: number }>("/api/missions/hide-finished", {
      method: "POST",
    }),
  deleteMission: (id: string) =>
    req<{ ok: boolean; id: string }>(`/api/missions/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),
  codingSessionDetail: (id: string) =>
    req<CodingSessionDetail>(`/api/coding/sessions/${encodeURIComponent(id)}`),
  sendCodingMessage: (id: string, prompt: string, model_id?: string, target?: string) =>
    req<{ ok: boolean }>(`/api/coding/sessions/${encodeURIComponent(id)}/message`, {
      method: "POST",
      body: JSON.stringify({ prompt, model_id, target }),
    }),
  abortCodingSession: (id: string) =>
    req<{ aborted: boolean }>(`/api/coding/sessions/${encodeURIComponent(id)}/abort`, {
      method: "POST",
    }),
  deleteCodingSession: (id: string, directory?: string) => {
    const qs = directory ? `?directory=${encodeURIComponent(directory)}` : "";
    return req<{ ok: boolean; id: string }>(
      `/api/coding/sessions/${encodeURIComponent(id)}${qs}`,
      { method: "DELETE" },
    );
  },
  replyCodingPermission: (sessionId: string, permissionId: string, decision: "once" | "always" | "reject") =>
    req<{ ok: boolean }>(
      `/api/coding/sessions/${encodeURIComponent(sessionId)}/permissions/${encodeURIComponent(permissionId)}`,
      { method: "POST", body: JSON.stringify({ decision }) },
    ),

  // Calendar & TODOs
  listCalendar: (params?: { start?: string; end?: string; q?: string }) => {
    const qs = new URLSearchParams();
    if (params?.start) qs.set("start", params.start);
    if (params?.end) qs.set("end", params.end);
    if (params?.q) qs.set("q", params.q);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return req<CalendarEvent[]>(`/api/calendar${suffix}`);
  },
  createCalendarEvent: (body: {
    title: string;
    start_time: string;
    end_time?: string;
    all_day?: boolean;
    location?: string;
    notes?: string;
    category?: string;
  }) => req<CalendarEvent>("/api/calendar", { method: "POST", body: JSON.stringify(body) }),
  updateCalendarEvent: (id: string, patch: Partial<CalendarEvent>) =>
    req<CalendarEvent>(`/api/calendar/${encodeURIComponent(id)}`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),
  deleteCalendarEvent: (id: string) =>
    req<{ ok: boolean }>(`/api/calendar/${encodeURIComponent(id)}`, { method: "DELETE" }),

  listTodos: (params?: { status?: string; assignee?: string; project?: string; include_done?: boolean }) => {
    const qs = new URLSearchParams();
    if (params?.status) qs.set("status", params.status);
    if (params?.assignee) qs.set("assignee", params.assignee);
    if (params?.project) qs.set("project", params.project);
    if (params?.include_done !== undefined) qs.set("include_done", String(params.include_done));
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return req<TodoItem[]>(`/api/todos${suffix}`);
  },
  createTodo: (body: {
    title: string;
    notes?: string;
    status?: string;
    priority?: string;
    due_date?: string;
    project?: string;
    assignee?: string;
    auto_eligible?: boolean;
  }) => req<TodoItem>("/api/todos", { method: "POST", body: JSON.stringify(body) }),
  updateTodo: (id: string, patch: Partial<TodoItem>) =>
    req<TodoItem>(`/api/todos/${encodeURIComponent(id)}`, {
      method: "PATCH",
      body: JSON.stringify(patch),
    }),
  deleteTodo: (id: string) =>
    req<{ ok: boolean }>(`/api/todos/${encodeURIComponent(id)}`, { method: "DELETE" }),

  // Media Studio (Image & Video)
  listMedia: (params?: { kind?: MediaKind; limit?: number }) => {
    const qs = new URLSearchParams();
    if (params?.kind) qs.set("kind", params.kind);
    if (params?.limit) qs.set("limit", String(params.limit));
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return req<{ jobs: MediaJob[]; image_models: RegistryModel[]; video_models: RegistryModel[] }>(
      `/api/media${suffix}`,
    );
  },
  generateMedia: (body: {
    kind: MediaKind;
    prompt: string;
    model_id?: string;
    negative_prompt?: string;
    width?: number;
    height?: number;
    steps?: number;
    cfg_scale?: number;
    seed?: number;
    video_frames?: number;
    fps?: number;
    thread_id?: string;
  }) => req<MediaJob>("/api/media/generate", { method: "POST", body: JSON.stringify(body) }),
  getMediaJob: (id: string) => req<MediaJob>(`/api/media/${encodeURIComponent(id)}`),
  cancelMediaJob: (id: string) =>
    req<MediaJob>(`/api/media/${encodeURIComponent(id)}/cancel`, { method: "POST" }),
  deleteMediaJob: (id: string) =>
    req<{ ok: boolean }>(`/api/media/${encodeURIComponent(id)}`, { method: "DELETE" }),
};

export type StreamState = "connecting" | "connected" | "reconnecting";

/**
 * EventSource cannot send an Authorization header, so streams authenticate with the
 * httpOnly session cookie only (the server no longer accepts ?token= in URLs, which
 * would leak the secret into history and logs). The desktop shell gets that cookie by
 * logging in with its injected token at startup.
 */
export function openEventStream(
  path: string,
  onEvent: (event: string, data: unknown) => void,
  onStateChange?: (state: StreamState, reconnected: boolean) => void,
): () => void {
  let es: EventSource;
  let openedOnce = false;
  let wasDisconnected = false;
  let hiddenAt = 0;
  let closed = false;

  const markConnected = () => {
    const reconnected = openedOnce && wasDisconnected;
    openedOnce = true;
    wasDisconnected = false;
    onStateChange?.("connected", reconnected);
  };

  const connect = () => {
    es = new EventSource(path, { withCredentials: true });
    es.onopen = markConnected;
    es.addEventListener("connected", markConnected);
    es.onerror = () => {
      if (openedOnce) {
        wasDisconnected = true;
      }
      onStateChange?.("reconnecting", false);
    };
    for (const name of EVENT_NAMES) {
      es.addEventListener(name, (ev) => {
        try {
          onEvent(name, JSON.parse((ev as MessageEvent).data));
        } catch {
          onEvent(name, (ev as MessageEvent).data);
        }
      });
    }
  };

  // Phones leave an EventSource "open" but dead after time in the background, so
  // events stop arriving without an error. Coming back after a while, start afresh
  // (the "connected" event then reports a reconnect, which resyncs the HUD).
  const onVisibility = () => {
    if (document.visibilityState === "hidden") {
      hiddenAt = Date.now();
      return;
    }
    const away = hiddenAt ? Date.now() - hiddenAt : 0;
    hiddenAt = 0;
    if (!closed && away > 5000) {
      es.close();
      wasDisconnected = true;
      onStateChange?.("reconnecting", false);
      connect();
    }
  };

  onStateChange?.("connecting", false);
  connect();
  document.addEventListener("visibilitychange", onVisibility);
  return () => {
    closed = true;
    document.removeEventListener("visibilitychange", onVisibility);
    es.close();
  };
}

/** Every named server event the HUD listens for (a test checks this against the server). */
const EVENT_NAMES = [
    "telemetry",
    "log",
    "coding_session_opened",
    "coding_session_completed",
    "coding_permission_needed",
    "coding_question",
    "mission_created",
    "mission_updated",
    "mission_completed",
    "calendar_updated",
    "todos_updated",
    "media_job_updated",
    "media_job_completed",
    "media_job_failed",
    "media_job_deleted",
    "settings_updated",
    "thread_created",
    "thread_updated",
    "thread_deleted",
    "message_added",
    "action_proposed",
    "action_updated",
    "memories_updated",
    "message_deleted",
    "mission_deleted",
    "coding_session_deleted",
    "coding_session_updated",
    "agent_supervision",
    "coordinator_turns",
    "chat_turn_started",
    "chat_turn_live",
    "chat_turn_finished",
    "error",
  ];

export async function streamChat(
  body: {
    thread_id: string;
    message: string;
    model_id?: string;
    mode?: ChatMode;
    reasoning_effort?: ReasoningEffort;
    confirm_before_action?: boolean;
    images?: string[];
    enable_tools?: boolean;
    spoken?: boolean;
    retry?: boolean;
    follow_up_action_id?: string;
  },
  onEvent: (event: string, data: Record<string, unknown>) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: authHeaders({ "Content-Type": "application/json" }),
    credentials: "include",
    body: JSON.stringify(body),
    signal,
  });
  if (!res.ok || !res.body) {
    const err = await res.text().catch(() => "");
    throw new Error(err || `Chat HTTP ${res.status}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let currentEvent = "message";
  let sawTerminal = false;

  const processLine = (rawLine: string) => {
    const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
    if (line === "") {
      currentEvent = "message";
      return;
    }
    if (line.startsWith("event:")) {
      currentEvent = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      const raw = line.slice(5).trim();
      if (!raw) return;
      try {
        const parsed = JSON.parse(raw) as Record<string, unknown>;
        if (currentEvent === "done" || currentEvent === "error") {
          sawTerminal = true;
        }
        onEvent(currentEvent, parsed);
      } catch {
        /* ignore malformed/partial JSON chunk */
      }
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      processLine(line);
    }
  }
  buffer += decoder.decode();
  if (buffer.trim()) {
    for (const line of buffer.split("\n")) {
      processLine(line);
    }
  }
  if (!sawTerminal && !signal?.aborted) {
    onEvent("error", { message: "Stream ended unexpectedly (server connection dropped)." });
  }
}
