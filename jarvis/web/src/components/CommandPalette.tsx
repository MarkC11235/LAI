import { useEffect, useMemo, useState } from "react";
import { Command } from "lucide-react";

export interface PaletteAction {
  id: string;
  label: string;
  hint?: string;
  category: string;
  run: () => void;
}

interface CommandPaletteProps {
  actions: PaletteAction[];
  onClose: () => void;
}

export function CommandPalette({ actions, onClose }: CommandPaletteProps) {
  const [query, setQuery] = useState("");
  const [idx, setIdx] = useState(0);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return actions;
    return actions.filter(
      (a) =>
        a.label.toLowerCase().includes(q) ||
        a.category.toLowerCase().includes(q) ||
        (a.hint || "").toLowerCase().includes(q),
    );
  }, [actions, query]);

  useEffect(() => {
    setIdx(0);
  }, [query]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      else if (e.key === "ArrowDown") {
        e.preventDefault();
        setIdx((i) => Math.min(filtered.length - 1, i + 1));
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setIdx((i) => Math.max(0, i - 1));
      } else if (e.key === "Enter" && filtered[idx]) {
        e.preventDefault();
        filtered[idx].run();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [filtered, idx, onClose]);

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-panel" style={{ maxWidth: 520, padding: 14 }} onClick={(e) => e.stopPropagation()}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 10 }}>
          <Command size={15} color="var(--cyan)" />
          <input
            autoFocus
            className="input"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Type a J.A.R.V.I.S. command, workspace, or model..."
          />
        </div>
        <div style={{ maxHeight: 340, overflowY: "auto", display: "flex", flexDirection: "column", gap: 4 }}>
          {filtered.map((a, i) => (
            <button
              key={a.id}
              onClick={() => {
                a.run();
                onClose();
              }}
              style={{
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                padding: "8px 10px",
                borderRadius: 7,
                border: `1px solid ${i === idx ? "var(--cyan)" : "transparent"}`,
                background: i === idx ? "rgba(56,232,255,0.14)" : "transparent",
                cursor: "pointer",
                textAlign: "left",
              }}
            >
              <div>
                <div style={{ fontSize: 13 }}>{a.label}</div>
                <div style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--text-dim)" }}>
                  {a.category}
                </div>
              </div>
              {a.hint && (
                <span style={{ fontFamily: "var(--font-mono)", fontSize: 10, color: "var(--text-muted)" }}>
                  {a.hint}
                </span>
              )}
            </button>
          ))}
          {filtered.length === 0 && (
            <div style={{ padding: 16, textAlign: "center", color: "var(--text-dim)", fontSize: 12 }}>
              No matching commands
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
