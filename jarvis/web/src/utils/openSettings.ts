/**
 * Open the Settings window from anywhere (mission board, architecture map...) without
 * threading a callback through every component. App listens for the event.
 *
 * `focus` is a settings registry id, optionally with a machine, e.g.
 * "review_mission_tasks" or "agent_models_by_target:HP". Empty opens the first tab.
 */
export const OPEN_SETTINGS_EVENT = "jarvis:open-settings";

export function openSettings(focus = ""): void {
  window.dispatchEvent(new CustomEvent<string>(OPEN_SETTINGS_EVENT, { detail: focus }));
}
