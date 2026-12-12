import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Calendar as CalendarIcon,
  CheckSquare,
  ChevronLeft,
  ChevronRight,
  Clock,
  MapPin,
  Pencil,
  Plus,
  Trash2,
  X,
} from "lucide-react";
import { api } from "../api";
import type { CalendarCategory, CalendarEvent, TodoItem } from "../types";

interface CalendarViewProps {
  syncVersion: number;
  onNotify: (text: string, kind?: "info" | "ok" | "error") => void;
}

const WEEKDAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const CATEGORIES: CalendarCategory[] = ["general", "work", "personal", "deadline", "reminder"];

function pad2(n: number): string {
  return String(n).padStart(2, "0");
}

function toIsoDate(d: Date): string {
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())}`;
}

function eventDateKey(startTime: string): string {
  return startTime.slice(0, 10);
}

function fmtTimeRange(ev: CalendarEvent): string {
  if (ev.all_day || ev.start_time.length <= 10) return "All day";
  const st = ev.start_time.slice(11, 16);
  const en = ev.end_time.length >= 16 ? ev.end_time.slice(11, 16) : "";
  return en ? `${st} – ${en}` : st;
}

function categoryTone(cat: string): string {
  if (cat === "deadline") return "crimson";
  if (cat === "work") return "amber";
  if (cat === "personal") return "emerald";
  return "";
}

export function CalendarView({ syncVersion, onNotify }: CalendarViewProps) {
  const todayIso = useMemo(() => toIsoDate(new Date()), []);
  const [cursor, setCursor] = useState(() => {
    const now = new Date();
    return new Date(now.getFullYear(), now.getMonth(), 1);
  });
  const [selectedDay, setSelectedDay] = useState<string>(todayIso);
  const [events, setEvents] = useState<CalendarEvent[]>([]);
  const [todos, setTodos] = useState<TodoItem[]>([]);
  const [loading, setLoading] = useState(false);

  // Create / edit drawer state
  const [editingId, setEditingId] = useState<string | null>(null);
  const [formOpen, setFormOpen] = useState(false);
  const [title, setTitle] = useState("");
  const [dateInput, setDateInput] = useState(todayIso);
  const [startClock, setStartClock] = useState("09:00");
  const [endClock, setEndClock] = useState("10:00");
  const [allDay, setAllDay] = useState(false);
  const [category, setCategory] = useState<CalendarCategory>("general");
  const [location, setLocation] = useState("");
  const [notes, setNotes] = useState("");
  const [saving, setSaving] = useState(false);

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      const [evList, todoList] = await Promise.all([
        api.listCalendar(),
        api.listTodos({ include_done: false }),
      ]);
      setEvents(evList);
      setTodos(todoList.filter((t) => Boolean(t.due_date)));
    } catch (err) {
      onNotify(`Calendar load failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setLoading(false);
    }
  }, [onNotify]);

  useEffect(() => {
    void loadData();
  }, [loadData, syncVersion]);

  const monthCells = useMemo(() => {
    const year = cursor.getFullYear();
    const month = cursor.getMonth();
    const first = new Date(year, month, 1);
    const startOffset = first.getDay();
    const gridStart = new Date(year, month, 1 - startOffset);
    const cells: Array<{ iso: string; day: number; inMonth: boolean }> = [];
    for (let i = 0; i < 42; i++) {
      const d = new Date(gridStart.getFullYear(), gridStart.getMonth(), gridStart.getDate() + i);
      cells.push({
        iso: toIsoDate(d),
        day: d.getDate(),
        inMonth: d.getMonth() === month,
      });
    }
    return cells;
  }, [cursor]);

  const eventsByDay = useMemo(() => {
    const map = new Map<string, CalendarEvent[]>();
    for (const ev of events) {
      const key = eventDateKey(ev.start_time);
      const list = map.get(key) ?? [];
      list.push(ev);
      map.set(key, list);
    }
    return map;
  }, [events]);

  const todosByDay = useMemo(() => {
    const map = new Map<string, TodoItem[]>();
    for (const t of todos) {
      if (!t.due_date) continue;
      const key = t.due_date.slice(0, 10);
      const list = map.get(key) ?? [];
      list.push(t);
      map.set(key, list);
    }
    return map;
  }, [todos]);

  const selectedEvents = eventsByDay.get(selectedDay) ?? [];
  const selectedDueTodos = todosByDay.get(selectedDay) ?? [];
  const upcomingEvents = useMemo(
    () => events.filter((ev) => eventDateKey(ev.start_time) >= todayIso).slice(0, 8),
    [events, todayIso],
  );

  const openCreateForm = (dayIso: string) => {
    setEditingId(null);
    setTitle("");
    setDateInput(dayIso);
    setStartClock("09:00");
    setEndClock("10:00");
    setAllDay(false);
    setCategory("general");
    setLocation("");
    setNotes("");
    setFormOpen(true);
  };

  const openEditForm = (ev: CalendarEvent) => {
    setEditingId(ev.id);
    setTitle(ev.title);
    setDateInput(eventDateKey(ev.start_time));
    setStartClock(ev.start_time.length >= 16 ? ev.start_time.slice(11, 16) : "09:00");
    setEndClock(ev.end_time.length >= 16 ? ev.end_time.slice(11, 16) : "");
    setAllDay(ev.all_day);
    setCategory(ev.category || "general");
    setLocation(ev.location || "");
    setNotes(ev.notes || "");
    setFormOpen(true);
  };

  const handleSave = async () => {
    if (!title.trim() || !dateInput) return;
    setSaving(true);
    const start_time = allDay ? dateInput : `${dateInput}T${startClock || "09:00"}`;
    const end_time = allDay || !endClock ? "" : `${dateInput}T${endClock}`;
    try {
      if (editingId) {
        await api.updateCalendarEvent(editingId, {
          title: title.trim(),
          start_time,
          end_time,
          all_day: allDay,
          category,
          location: location.trim(),
          notes: notes.trim(),
        });
        onNotify("Calendar event updated", "ok");
      } else {
        await api.createCalendarEvent({
          title: title.trim(),
          start_time,
          end_time,
          all_day: allDay,
          category,
          location: location.trim(),
          notes: notes.trim(),
        });
        onNotify("Calendar event added", "ok");
      }
      setFormOpen(false);
      setSelectedDay(dateInput);
      await loadData();
    } catch (err) {
      onNotify(`Save failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async (id: string) => {
    try {
      await api.deleteCalendarEvent(id);
      onNotify("Event deleted", "ok");
      if (editingId === id) setFormOpen(false);
      await loadData();
    } catch (err) {
      onNotify(`Delete failed: ${err instanceof Error ? err.message : String(err)}`, "error");
    }
  };

  const monthTitle = cursor.toLocaleDateString(undefined, { month: "long", year: "numeric" });

  return (
    <div className="planner-layout">
      {/* Main Month Grid */}
      <div className="calendar-main">
        <div className="hud-card calendar-toolbar">
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <CalendarIcon size={16} style={{ color: "var(--cyan)" }} />
            <span className="calendar-month-title">{monthTitle}</span>
            {loading && <span className="pill muted">syncing</span>}
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <button
              type="button"
              className="btn ghost sm"
              onClick={() => setCursor(new Date(cursor.getFullYear(), cursor.getMonth() - 1, 1))}
              title="Previous month"
            >
              <ChevronLeft size={14} />
            </button>
            <button
              type="button"
              className="btn ghost sm"
              onClick={() => {
                const now = new Date();
                setCursor(new Date(now.getFullYear(), now.getMonth(), 1));
                setSelectedDay(todayIso);
              }}
            >
              Today
            </button>
            <button
              type="button"
              className="btn ghost sm"
              onClick={() => setCursor(new Date(cursor.getFullYear(), cursor.getMonth() + 1, 1))}
              title="Next month"
            >
              <ChevronRight size={14} />
            </button>
            <button
              type="button"
              className="btn primary sm"
              onClick={() => openCreateForm(selectedDay)}
            >
              <Plus size={13} /> Add Event
            </button>
          </div>
        </div>

        <div className="hud-card calendar-grid-card">
          <div className="calendar-weekdays">
            {WEEKDAYS.map((w) => (
              <div key={w} className="calendar-weekday">
                {w}
              </div>
            ))}
          </div>
          <div className="calendar-grid">
            {monthCells.map((cell) => {
              const dayEvents = eventsByDay.get(cell.iso) ?? [];
              const dayTodos = todosByDay.get(cell.iso) ?? [];
              const isToday = cell.iso === todayIso;
              const isSelected = cell.iso === selectedDay;
              return (
                <button
                  type="button"
                  key={cell.iso}
                  className={`calendar-cell ${cell.inMonth ? "" : "outside"} ${isToday ? "today" : ""} ${isSelected ? "selected" : ""}`}
                  onClick={() => setSelectedDay(cell.iso)}
                  onDoubleClick={() => openCreateForm(cell.iso)}
                >
                  <div className="calendar-cell-top">
                    <span className="calendar-day-num">{cell.day}</span>
                    {dayTodos.length > 0 && (
                      <span className="calendar-todo-dot" title={`${dayTodos.length} TODO(s) due`}>
                        {dayTodos.length}T
                      </span>
                    )}
                  </div>
                  <div className="calendar-cell-items">
                    {dayEvents.slice(0, 3).map((ev) => (
                      <div key={ev.id} className={`calendar-chip ${categoryTone(ev.category)}`}>
                        {ev.all_day ? "" : `${ev.start_time.slice(11, 16)} `}
                        {ev.title}
                      </div>
                    ))}
                    {dayEvents.length > 3 && (
                      <div className="calendar-more">+{dayEvents.length - 3} more</div>
                    )}
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* Right Agenda & Event Editor */}
      <aside className="planner-side">
        {formOpen && (
          <div className="hud-card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div className="hud-label" style={{ marginBottom: 0 }}>
              <span>{editingId ? "EDIT EVENT" : "NEW CALENDAR EVENT"}</span>
              <button type="button" className="btn ghost sm" onClick={() => setFormOpen(false)}>
                <X size={13} />
              </button>
            </div>
            <input
              className="input"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="Event title (or ask J.A.R.V.I.S. by voice)"
            />
            <div style={{ display: "grid", gridTemplateColumns: "1fr auto", gap: 8, alignItems: "center" }}>
              <input
                type="date"
                className="input"
                value={dateInput}
                onChange={(e) => setDateInput(e.target.value)}
              />
              <label style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 11, cursor: "pointer" }}>
                <input type="checkbox" checked={allDay} onChange={(e) => setAllDay(e.target.checked)} />
                All day
              </label>
            </div>
            {!allDay && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                <input
                  type="time"
                  className="input"
                  value={startClock}
                  onChange={(e) => setStartClock(e.target.value)}
                />
                <input
                  type="time"
                  className="input"
                  value={endClock}
                  onChange={(e) => setEndClock(e.target.value)}
                />
              </div>
            )}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
              <select
                className="select"
                value={category}
                onChange={(e) => setCategory(e.target.value as CalendarCategory)}
              >
                {CATEGORIES.map((c) => (
                  <option key={c} value={c}>
                    {c.toUpperCase()}
                  </option>
                ))}
              </select>
              <input
                className="input"
                value={location}
                onChange={(e) => setLocation(e.target.value)}
                placeholder="Location"
              />
            </div>
            <textarea
              className="textarea"
              rows={2}
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Notes..."
            />
            <div style={{ display: "flex", justifyContent: "flex-end", gap: 6 }}>
              <button type="button" className="btn ghost sm" onClick={() => setFormOpen(false)}>
                Cancel
              </button>
              <button
                type="button"
                className="btn primary sm"
                disabled={saving || !title.trim()}
                onClick={() => void handleSave()}
              >
                {saving ? "Saving..." : editingId ? "Update" : "Add Event"}
              </button>
            </div>
          </div>
        )}

        <div className="hud-card">
          <div className="hud-label">
            <span>AGENDA · {selectedDay}</span>
            <button type="button" className="btn ghost sm" onClick={() => openCreateForm(selectedDay)}>
              <Plus size={12} /> Add
            </button>
          </div>
          {selectedEvents.length === 0 && selectedDueTodos.length === 0 && (
            <div style={{ fontSize: 12, color: "var(--text-dim)", padding: "8px 0" }}>
              Clear schedule. Double-click any day or tell J.A.R.V.I.S. to schedule something.
            </div>
          )}
          <div style={{ display: "flex", flexDirection: "column", gap: 7 }}>
            {selectedEvents.map((ev) => (
              <div key={ev.id} className="agenda-item">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 6 }}>
                  <div style={{ minWidth: 0 }}>
                    <div style={{ fontWeight: 600, fontSize: 13 }}>{ev.title}</div>
                    <div className="agenda-meta">
                      <span>
                        <Clock size={10} /> {fmtTimeRange(ev)}
                      </span>
                      <span className={`pill ${categoryTone(ev.category)}`} style={{ fontSize: 8.5, padding: "0 5px" }}>
                        {ev.category}
                      </span>
                    </div>
                    {ev.location && (
                      <div className="agenda-meta">
                        <MapPin size={10} /> {ev.location}
                      </div>
                    )}
                    {ev.notes && <div className="agenda-notes">{ev.notes}</div>}
                  </div>
                  <div style={{ display: "flex", gap: 3, flexShrink: 0 }}>
                    <button type="button" className="btn ghost sm" onClick={() => openEditForm(ev)} title="Edit">
                      <Pencil size={11} />
                    </button>
                    <button type="button" className="btn ghost sm" onClick={() => void handleDelete(ev.id)} title="Delete">
                      <Trash2 size={11} />
                    </button>
                  </div>
                </div>
              </div>
            ))}
            {selectedDueTodos.map((t) => (
              <div key={t.id} className="agenda-item todo-due">
                <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 12 }}>
                  <CheckSquare size={12} style={{ color: "var(--amber)", flexShrink: 0 }} />
                  <span style={{ fontWeight: 600 }}>{t.title}</span>
                  <span className="pill amber" style={{ marginLeft: "auto", fontSize: 8.5 }}>
                    TODO DUE
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="hud-card">
          <div className="hud-label">
            <span>UPCOMING ({upcomingEvents.length})</span>
          </div>
          {upcomingEvents.length === 0 ? (
            <div style={{ fontSize: 12, color: "var(--text-dim)" }}>No upcoming events scheduled.</div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {upcomingEvents.map((ev) => (
                <button
                  type="button"
                  key={ev.id}
                  className="upcoming-row"
                  onClick={() => setSelectedDay(eventDateKey(ev.start_time))}
                >
                  <span className="upcoming-date">{eventDateKey(ev.start_time)}</span>
                  <span className="upcoming-title">{ev.title}</span>
                  <span className="upcoming-time">{fmtTimeRange(ev)}</span>
                </button>
              ))}
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}
