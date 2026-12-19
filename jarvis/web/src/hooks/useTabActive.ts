import { createContext, useContext } from "react";

/**
 * Whether the workspace tab around a component is the one on screen. Tabs stay
 * mounted after their first visit (so switching back is instant); timers and
 * streams use this to pause while their tab is hidden. True outside any tab.
 */
export const TabActiveContext = createContext(true);

export function useTabActive(): boolean {
  return useContext(TabActiveContext);
}
