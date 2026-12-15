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
let reloadTimer = null;

function retryPageHtml(attempt, reason) {
  const safeReason = String(reason || "Server unavailable").replace(/[<>&"]/g, "");
  return (
    "data:text/html;charset=utf-8," +
    encodeURIComponent(`<!doctype html>
<html>
<head><meta charset="utf-8"><title>J.A.R.V.I.S. — Connecting</title>
<style>
  body { margin:0; height:100vh; display:flex; align-items:center; justify-content:center;
    background:#04080d; color:#d8eefc; font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }
  .box { border:1px solid rgba(56,189,248,0.35); border-radius:10px; padding:20px 26px;
    background:rgba(10,19,31,0.92); max-width:440px; text-align:center; }
  .title { color:#38bdf8; letter-spacing:0.14em; font-size:13px; margin-bottom:10px; }
  .sub { font-size:12px; opacity:0.8; line-height:1.5; }
</style></head>
<body><div class="box">
  <div class="title">J.A.R.V.I.S. // CONNECTING</div>
  <div class="sub">Waiting for local HUD server at 127.0.0.1:${JARVIS_PORT} (attempt ${attempt})…<br/>${safeReason}</div>
</div></body></html>`)
  );
}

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

  let failCount = 0;
  mainWindow.webContents.on("did-finish-load", () => {
    if ((mainWindow?.webContents.getURL() || "").startsWith(JARVIS_URL)) {
      failCount = 0;
      if (reloadTimer) {
        clearTimeout(reloadTimer);
        reloadTimer = null;
      }
    }
  });

  mainWindow.webContents.on("did-fail-load", (_ev, errorCode, errorDesc, validatedURL, isMainFrame) => {
    if (!isMainFrame || errorCode === -3 || !mainWindow || mainWindow.isDestroyed()) return;
    if (validatedURL && !validatedURL.startsWith(JARVIS_URL)) return;
    failCount += 1;
    const delayMs = Math.min(5000, 1200 + failCount * 400);
    void mainWindow.loadURL(retryPageHtml(failCount, errorDesc));
    if (reloadTimer) clearTimeout(reloadTimer);
    reloadTimer = setTimeout(() => {
      reloadTimer = null;
      if (mainWindow && !mainWindow.isDestroyed()) {
        void mainWindow.loadURL(JARVIS_URL);
      }
    }, delayMs);
  });

  mainWindow.webContents.on("render-process-gone", (_ev, details) => {
    if (details.reason === "clean-exit" || !mainWindow || mainWindow.isDestroyed()) return;
    setTimeout(() => {
      if (mainWindow && !mainWindow.isDestroyed()) {
        void mainWindow.loadURL(JARVIS_URL);
      }
    }, 1000);
  });

  mainWindow.on("closed", () => {
    if (reloadTimer) {
      clearTimeout(reloadTimer);
      reloadTimer = null;
    }
    mainWindow = null;
  });

  // Clear stale HTTP cache on launch so rebuilt HUD assets always load fresh
  void mainWindow.webContents.session.clearCache().then(() => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      void mainWindow.loadURL(JARVIS_URL);
    }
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
