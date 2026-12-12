const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {
  app,
  BrowserWindow,
  globalShortcut,
  ipcMain,
  session,
} = require("electron");

// Use Skia CPU software rendering on Linux/Intel Arc B70:
// 1. Avoids Chromium 132 + Intel Battlemage (xe) GPU glyph-atlas & compositing glitches.
// 2. Keeps 100% of SYCL0 VRAM free for qwen4-35b-c0-low.
app.disableHardwareAcceleration();

const JARVIS_PORT = Number(process.env.LAI_JARVIS_PORT || "3100");
const JARVIS_URL = `http://127.0.0.1:${JARVIS_PORT}/`;
const CONFIG_DIR = path.join(os.homedir(), ".config", "lai");
const SECRET_FILE = path.join(CONFIG_DIR, "jarvis.secret");
const PIDFILE =
  process.env.LAI_JARVIS_DESKTOP_PIDFILE ||
  path.join(os.homedir(), ".local", "share", "lai-jarvis", "desktop.pid");

function readTrimmed(filePath) {
  try {
    return fs.readFileSync(filePath, "utf8").trim() || null;
  } catch {
    return null;
  }
}

function writePidfile() {
  try {
    fs.mkdirSync(path.dirname(PIDFILE), { recursive: true });
    fs.writeFileSync(PIDFILE, `${process.pid}\n`, "utf8");
  } catch {
    /* ignore */
  }
}

function removePidfile() {
  try {
    if (readTrimmed(PIDFILE) === String(process.pid)) {
      fs.unlinkSync(PIDFILE);
    }
  } catch {
    /* ignore */
  }
}

// Single-instance lock: if a second launch occurs, focus the existing HUD
const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
}

let mainWindow = null;

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1560,
    height: 960,
    minWidth: 960,
    minHeight: 640,
    frame: false,
    backgroundColor: "#04080d",
    title: "J.A.R.V.I.S. // LAI Command HUD",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  // Allow F12 / Ctrl+Shift+I to open DevTools for quick inspection
  mainWindow.webContents.on("before-input-event", (_ev, input) => {
    if (
      input.type === "keyDown" &&
      (input.key === "F12" || ((input.control || input.meta) && input.shift && input.key.toLowerCase() === "i"))
    ) {
      mainWindow.webContents.toggleDevTools();
    }
  });

  // Clear stale HTTP cache on launch so rebuilt HUD assets always load fresh
  void mainWindow.webContents.session.clearCache().then(() => {
    void mainWindow.loadURL(JARVIS_URL);
  });
}

app.on("second-instance", () => {
  if (mainWindow) {
    if (mainWindow.isMinimized()) mainWindow.restore();
    mainWindow.show();
    mainWindow.focus();
  }
});

app.whenReady().then(() => {
  writePidfile();

  // Permit microphone & media capture cleanly on loopback origins
  session.defaultSession.setPermissionRequestHandler((_wc, permission, callback, details) => {
    const allowed = new Set(["media", "microphone", "audioCapture", "clipboard-read", "notifications"]);
    const isLocal = (details.requestingUrl || "").startsWith("http://127.0.0.1:");
    callback(isLocal && allowed.has(permission));
  });

  ipcMain.handle("jarvis:get-token", () => readTrimmed(SECRET_FILE));

  ipcMain.handle("jarvis:window-action", (_ev, action) => {
    if (!mainWindow) return;
    if (action === "minimize") mainWindow.minimize();
    else if (action === "maximize") {
      if (mainWindow.isMaximized()) mainWindow.unmaximize();
      else mainWindow.maximize();
    } else if (action === "close") mainWindow.close();
  });

  createWindow();

  // Global Push-to-Talk shortcut (Super+Space, falling back to Alt+Space)
  const triggerPtt = () => {
    if (!mainWindow) return;
    if (mainWindow.isMinimized()) mainWindow.restore();
    mainWindow.show();
    mainWindow.focus();
    mainWindow.webContents.send("jarvis:global-ptt");
  };
  if (!globalShortcut.register("Super+Space", triggerPtt)) {
    globalShortcut.register("Alt+Space", triggerPtt);
  }
});

for (const sig of ["SIGTERM", "SIGINT"]) {
  process.on(sig, () => {
    removePidfile();
    app.quit();
  });
}

app.on("will-quit", () => {
  globalShortcut.unregisterAll();
  removePidfile();
});

app.on("window-all-closed", () => {
  removePidfile();
  app.quit();
});
