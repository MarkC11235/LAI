const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("jarvisDesktop", {
  isDesktop: true,
  getToken: () => ipcRenderer.invoke("jarvis:get-token"),
  windowAction: (action) => ipcRenderer.invoke("jarvis:window-action", action),
  onGlobalPtt: (cb) => {
    const handler = () => cb();
    ipcRenderer.on("jarvis:global-ptt", handler);
    return () => ipcRenderer.removeListener("jarvis:global-ptt", handler);
  },
});
