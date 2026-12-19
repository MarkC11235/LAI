import type { ReactNode } from "react";
import { TabActiveContext } from "../hooks/useTabActive";
import { ErrorBoundary } from "./ErrorBoundary";

/** One workspace tab: kept mounted once visited, hidden while another tab is on screen. */
export function TabPane({ id, active, children }: { id: string; active: boolean; children: ReactNode }) {
  return (
    <TabActiveContext.Provider value={active}>
      <div className="hud-tab" hidden={!active} data-tab={id}>
        <ErrorBoundary label={`${id} workspace`}>{children}</ErrorBoundary>
      </div>
    </TabActiveContext.Provider>
  );
}
