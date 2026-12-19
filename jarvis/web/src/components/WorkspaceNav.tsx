import { Activity, Bot, Calendar, CheckSquare, Code2, Sparkles, type LucideIcon } from "lucide-react";
import type { WorkspaceTab } from "../types";

interface NavItem {
  id: WorkspaceTab;
  label: string;
  /** Shorter label for the phone dock. */
  short: string;
  title: string;
  icon: LucideIcon;
}

/** The workspace tabs, in Ctrl+1..6 order. */
export const WORKSPACE_NAV: NavItem[] = [
  { id: "jarvis", label: "Comms", short: "Comms", title: "J.A.R.V.I.S. Comms", icon: Bot },
  { id: "coding", label: "Agents", short: "Agents", title: "Coding agents and swarms", icon: Code2 },
  { id: "studio", label: "Studio", short: "Studio", title: "Media Studio · Image & Video", icon: Sparkles },
  { id: "calendar", label: "Cal", short: "Cal", title: "Calendar & Schedule", icon: Calendar },
  { id: "todos", label: "Tasks", short: "Tasks", title: "Tasks & J.A.R.V.I.S. TODO Queue", icon: CheckSquare },
  { id: "systems", label: "Systems", short: "Sys", title: "Systems · machines, map and run stats", icon: Activity },
];

interface WorkspaceNavProps {
  variant: "rail" | "dock";
  active: WorkspaceTab;
  /** Tabs to mark with a dot (e.g. an agent session to look at). */
  badges?: Partial<Record<WorkspaceTab, boolean>>;
  onSelect: (tab: WorkspaceTab) => void;
}

/** The desktop side rail and the phone bottom dock, from one list. */
export function WorkspaceNav({ variant, active, badges = {}, onSelect }: WorkspaceNavProps) {
  return (
    <nav className={variant === "rail" ? "hud-nav" : "mobile-dock"} aria-label="Workspaces">
      {WORKSPACE_NAV.map((item, i) => {
        const Icon = item.icon;
        return (
          <button
            type="button"
            key={item.id}
            className={`nav-btn ${active === item.id ? "active" : ""}`}
            aria-current={active === item.id ? "page" : undefined}
            onClick={() => onSelect(item.id)}
            title={variant === "rail" ? `${item.title} (Ctrl+${i + 1})` : item.title}
          >
            <Icon size={18} />
            <span>{variant === "rail" ? item.label : item.short}</span>
            {badges[item.id] && <span className="nav-badge" />}
          </button>
        );
      })}
    </nav>
  );
}
