const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("jarvisDesktop", {
  isDesktop: true,
  getToken: () => ipcRenderer.invoke("jarvis:get-token"),
  setTab: (tab, options = {}) => ipcRenderer.invoke("jarvis:set-tab", tab, options),
  setRightRail: (open) => ipcRenderer.invoke("jarvis:set-right-rail", open),
  windowAction: (action) => ipcRenderer.invoke("jarvis:window-action", action),
  onGlobalPtt: (cb) => {
    const handler = () => cb();
    ipcRenderer.on("jarvis:global-ptt", handler);
    return () => ipcRenderer.removeListener("jarvis:global-ptt", handler);
  },
  onTabChange: (cb) => {
    const handler = (_ev, tab) => cb(tab);
    ipcRenderer.on("jarvis:tab-change", handler);
    return () => ipcRenderer.removeListener("jarvis:tab-change", handler);
  },
});
