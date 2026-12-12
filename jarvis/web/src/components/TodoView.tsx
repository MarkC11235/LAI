import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Bot,
  Calendar,
  Check,
  CheckSquare,
  FolderGit2,
  Play,
  Plus,
  Search,
  Sparkles,
  Square,
  Trash2,
  User,
} from "lucide-react";
import { api } from "../api";
import type {
  JarvisSettings,
  ProjectEntry,
  TodoAssignee,
  TodoItem,
  TodoPriority,
  TodoStatus,
} from "../types";

interface TodoViewProps {
  syncVersion: number;
  settings: JarvisSettings;
  onNotify: (text: string, kind?: "info" | "ok" | "error") => void;
  onDispatchCodingSession: (sessionId: string) => void;
}

type FilterTab = "open" | "jarvis" | "all" | "done";

const PRIORITIES: TodoPriority[] = ["urgent", "high", "normal", "low"];

function priorityTone(p: TodoPriority): string {
  if (p === "urgent") return "crimson";
  if (p === "high") return "amber";
  if (p === "normal") return "";
  return "muted";
}

export function TodoView({
  syncVersion,
  settings,
  onNotify,
  onDispatchCodingSession,
}: TodoViewProps) {
  const [todos, setTodos] = useState<TodoItem[]>([]);
  const [projects, setProjects] = useState<ProjectEntry[]>([]);
  const [filterTab, setFilterTab] = useState<FilterTab>("open");
  const [search, setSearch] = useState("");
  const [dispatchingId, setDispatchingId] = useState<string | null>(null);

  // Quick-add form
  const [title, setTitle] = useState("");
  const [notes, setNotes] = useState("");
  const [priority, setPriority] = useState<TodoPriority>("normal");
  const [assignee, setAssignee] = useState<TodoAssignee>("user");
  const [project, setProject] = useState("");
  const [dueDate, setDueDate] = useState("");
  const [adding, setAdding] = useState(false);

  const loadData = useCallback(async () => {
    try {
      const [items, proj] = await Promise.all([
        api.listTodos({ include_done: true }),
        api.codingProjects().catch(() => ({ projects_root: "", projects: [] })),
      ]);
      setTodos(items);
      setProjects(proj.projects);
    } catch (err) {
      onNotify(`TODO load failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    }
  }, [onNotify]);

  useEffect(() => {
    void loadData();
  }, [loadData, syncVersion]);

  const counts = useMemo(() => {
    let open = 0;
    let inProgress = 0;
    let jarvisQueued = 0;
    let done = 0;
    for (const t of todos) {
      if (t.status === "done") done++;
      else {
        open++;
        if (t.status === "in_progress") inProgress++;
        if (t.assignee === "jarvis" || t.auto_eligible) jarvisQueued++;
      }
    }
    return { open, inProgress, jarvisQueued, done };
  }, [todos]);

  const visible = useMemo(() => {
    const q = search.trim().toLowerCase();
    return todos.filter((t) => {
      if (filterTab === "open" && t.status === "done") return false;
      if (filterTab === "done" && t.status !== "done") return false;
      if (filterTab === "jarvis" && (t.status === "done" || (t.assignee !== "jarvis" && !t.auto_eligible))) {
        return false;
      }
      if (q) {
        return (
          t.title.toLowerCase().includes(q) ||
          t.notes.toLowerCase().includes(q) ||
          t.project.toLowerCase().includes(q)
        );
      }
      return true;
    });
  }, [todos, filterTab, search]);

  const handleAdd = async () => {
    if (!title.trim()) return;
    setAdding(true);
    try {
      await api.createTodo({
        title: title.trim(),
        notes: notes.trim(),
        priority,
        assignee,
        auto_eligible: assignee === "jarvis",
        project: project.trim(),
        due_date: dueDate,
      });
      setTitle("");
      setNotes("");
      setDueDate("");
      onNotify("TODO added", "ok");
      await loadData();
    } catch (err) {
      onNotify(`Add failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setAdding(false);
    }
  };

  const handleToggleDone = async (item: TodoItem) => {
    const nextStatus: TodoStatus = item.status === "done" ? "open" : "done";
    try {
      await api.updateTodo(item.id, { status: nextStatus });
      await loadData();
    } catch (err) {
      onNotify(`Update failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    }
  };

  const handleToggleAssignee = async (item: TodoItem) => {
    const nextAssignee: TodoAssignee = item.assignee === "jarvis" ? "user" : "jarvis";
    try {
      await api.updateTodo(item.id, {
        assignee: nextAssignee,
        auto_eligible: nextAssignee === "jarvis",
      });
      onNotify(
        nextAssignee === "jarvis" ? "Queued for J.A.R.V.I.S. (idle-eligible)" : "Assigned back to you",
        "ok",
      );
      await loadData();
    } catch (err) {
      onNotify(`Update failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    }
  };

  const handleCyclePriority = async (item: TodoItem) => {
    const idx = PRIORITIES.indexOf(item.priority);
    const next = PRIORITIES[(idx + 1) % PRIORITIES.length];
    try {
      await api.updateTodo(item.id, { priority: next });
      await loadData();
    } catch (err) {
      onNotify(`Update failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteTodo(id);
      onNotify("TODO deleted", "ok");
      await loadData();
    } catch (err) {
      onNotify(`Delete failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    }
  };

  const handleDispatchNow = async (item: TodoItem) => {
    const targetProject = item.project || projects[0]?.name || "";
    if (!targetProject) {
      onNotify("Set a project folder on this TODO before dispatching to an agent", "error");
      return;
    }
    setDispatchingId(item.id);
    onNotify(`Dispatching "${item.title}" to OpenCode on ${targetProject}...`, "info");
    try {
      const taskPrompt = item.notes ? `${item.title}\n\nDetails:\n${item.notes}` : item.title;
      const res = await api.createCodingSession({
        project: targetProject,
        task: taskPrompt,
        model_id: settings.default_coding_model,
        title: item.title.slice(0, 64),
      });
      const sid = String(res.session_id || "");
      await api.updateTodo(item.id, {
        status: "in_progress",
        assignee: "jarvis",
        coding_session_id: sid,
      });
      onNotify("Coding agent dispatched", "ok");
      await loadData();
      if (sid) onDispatchCodingSession(sid);
    } catch (err) {
      onNotify(`Dispatch failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setDispatchingId(null);
    }
  };

  return (
    <div className="todo-view">
      {/* KPI Summary Strip */}
      <div className="kpi-grid">
        <div className="hud-card kpi-card">
          <span className="kpi-label">OPEN TASKS</span>
          <strong className="kpi-value">{counts.open}</strong>
          <span className="kpi-sub">{counts.inProgress} in progress</span>
        </div>
        <div className="hud-card kpi-card">
          <span className="kpi-label">J.A.R.V.I.S. IDLE QUEUE</span>
          <strong className="kpi-value" style={{ color: "var(--amber)" }}>
            {counts.jarvisQueued}
          </strong>
          <span className="kpi-sub">Ready for future Idle Mode</span>
        </div>
        <div className="hud-card kpi-card">
          <span className="kpi-label">COMPLETED</span>
          <strong className="kpi-value" style={{ color: "var(--emerald)" }}>
            {counts.done}
          </strong>
          <span className="kpi-sub">Tracked locally in jarvis.db</span>
        </div>
      </div>

      {/* Quick-Add Composer */}
      <div className="hud-card todo-composer">
        <div className="hud-label" style={{ marginBottom: 4 }}>
          <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <CheckSquare size={13} /> ADD TASK (OR TELL J.A.R.V.I.S. IN COMMS)
          </span>
        </div>
        <div className="todo-composer-row">
          <input
            className="input"
            style={{ flex: 2, minWidth: 200 }}
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && !e.shiftKey && void handleAdd()}
            placeholder="What needs to get done?"
          />
          <select
            className="select"
            style={{ width: 120 }}
            value={priority}
            onChange={(e) => setPriority(e.target.value as TodoPriority)}
          >
            {PRIORITIES.map((p) => (
              <option key={p} value={p}>
                {p.toUpperCase()}
              </option>
            ))}
          </select>
          <select
            className="select"
            style={{ width: 145 }}
            value={assignee}
            onChange={(e) => setAssignee(e.target.value as TodoAssignee)}
          >
            <option value="user">Assignee: Me</option>
            <option value="jarvis">Assignee: J.A.R.V.I.S.</option>
          </select>
          <input
            className="input"
            style={{ width: 130 }}
            list="todo-projects-list"
            value={project}
            onChange={(e) => setProject(e.target.value)}
            placeholder="Project (opt.)"
          />
          <datalist id="todo-projects-list">
            {projects.map((p) => (
              <option key={p.path} value={p.name} />
            ))}
          </datalist>
          <input
            type="date"
            className="input"
            style={{ width: 142 }}
            value={dueDate}
            onChange={(e) => setDueDate(e.target.value)}
            title="Optional due date (also shown on Calendar)"
          />
          <button
            type="button"
            className="btn primary"
            disabled={adding || !title.trim()}
            onClick={() => void handleAdd()}
          >
            <Plus size={14} /> Add
          </button>
        </div>
        <input
          className="input"
          style={{ marginTop: 6, fontSize: 12 }}
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          placeholder="Optional details / acceptance criteria..."
        />
      </div>

      {/* Filter Bar & List */}
      <div className="hud-card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <div className="voice-mode-group">
            {(
              [
                ["open", `Open (${counts.open})`],
                ["jarvis", `J.A.R.V.I.S. Queue (${counts.jarvisQueued})`],
                ["all", `All (${todos.length})`],
                ["done", `Done (${counts.done})`],
              ] as Array<[FilterTab, string]>
            ).map(([tab, label]) => (
              <button
                type="button"
                key={tab}
                className={`voice-mode-btn ${filterTab === tab ? "active" : ""}`}
                onClick={() => setFilterTab(tab)}
              >
                {label}
              </button>
            ))}
          </div>
          <div className="coding-search-wrap" style={{ width: 220 }}>
            <Search size={12} className="coding-search-icon" />
            <input
              className="input coding-search-input"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter tasks..."
            />
          </div>
        </div>

        <div className="todo-list">
          {visible.map((item) => {
            const done = item.status === "done";
            const isJarvis = item.assignee === "jarvis";
            return (
              <div key={item.id} className={`todo-row ${done ? "done" : ""} ${isJarvis ? "jarvis" : ""}`}>
                <button
                  type="button"
                  className={`todo-check ${done ? "checked" : ""}`}
                  onClick={() => void handleToggleDone(item)}
                  title={done ? "Reopen task" : "Mark done"}
                >
                  {done ? <Check size={13} /> : <Square size={13} />}
                </button>

                <div style={{ flex: 1, minWidth: 0 }}>
                  <div className="todo-title">{item.title}</div>
                  {item.notes && <div className="todo-notes">{item.notes}</div>}
                  <div className="todo-meta">
                    <button
                      type="button"
                      className={`pill ${priorityTone(item.priority)}`}
                      style={{ cursor: "pointer", fontSize: 9 }}
                      onClick={() => void handleCyclePriority(item)}
                      title="Click to cycle priority"
                    >
                      {item.priority}
                    </button>
                    {item.status === "in_progress" && (
                      <span className="pill amber" style={{ fontSize: 9 }}>
                        IN PROGRESS
                      </span>
                    )}
                    <button
                      type="button"
                      className={`pill ${isJarvis ? "amber" : "muted"}`}
                      style={{ cursor: "pointer", fontSize: 9 }}
                      onClick={() => void handleToggleAssignee(item)}
                      title="Click to toggle between Me and J.A.R.V.I.S. Idle Queue"
                    >
                      {isJarvis ? <Bot size={10} /> : <User size={10} />}
                      {isJarvis ? "J.A.R.V.I.S." : "Me"}
                      {item.auto_eligible && <Sparkles size={9} />}
                    </button>
                    {item.project && (
                      <span className="coding-meta-chip">
                        <FolderGit2 size={10} /> {item.project}
                      </span>
                    )}
                    {item.due_date && (
                      <span className="coding-meta-chip muted">
                        <Calendar size={10} /> {item.due_date}
                      </span>
                    )}
                  </div>
                </div>

                <div style={{ display: "flex", alignItems: "center", gap: 5, flexShrink: 0 }}>
                  {!done && item.project && (
                    <button
                      type="button"
                      className="btn sm amber"
                      disabled={dispatchingId === item.id}
                      onClick={() => void handleDispatchNow(item)}
                      title={`Run this task now with OpenCode on ${item.project}`}
                    >
                      <Play size={11} /> {dispatchingId === item.id ? "..." : "Run"}
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn ghost sm"
                    onClick={() => void handleDelete(item.id)}
                    title="Delete TODO"
                  >
                    <Trash2 size={12} />
                  </button>
                </div>
              </div>
            );
          })}
          {visible.length === 0 && (
            <div style={{ textAlign: "center", color: "var(--text-dim)", fontSize: 12.5, padding: 20 }}>
              No tasks here. Add one above or tell J.A.R.V.I.S. to add a TODO.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
