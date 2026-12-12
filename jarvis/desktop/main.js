const fs = require("node:fs");
const http = require("node:http");
const os = require("node:os");
const path = require("node:path");
const {
  app,
  BrowserWindow,
  WebContentsView,
  globalShortcut,
  ipcMain,
  session,
} = require("electron");

// Use Skia CPU software rendering on Linux/Intel Arc B70:
// 1. Avoids Chromium 132 + Intel Battlemage (xe) GPU glyph-atlas & compositing glitches.
// 2. Keeps 100% of SYCL0 VRAM free for qwen4-35b-c0 (29/31 GB).
app.disableHardwareAcceleration();

const JARVIS_PORT = Number(process.env.LAI_JARVIS_PORT || "3100");
const JARVIS_URL = `http://127.0.0.1:${JARVIS_PORT}/`;
const CONFIG_DIR = path.join(os.homedir(), ".config", "lai");
const SECRET_FILE = path.join(CONFIG_DIR, "jarvis.secret");
const OPENCODE_PW_FILE = path.join(CONFIG_DIR, "opencode.password");

const TITLEBAR_H = 40;
const LEFT_RAIL_W = 58;
const RIGHT_RAIL_W = 348;

const EMBEDDED_URLS = {
  opencode: "http://127.0.0.1:4096/",
  ldr: "http://127.0.0.1:5000/",
  webui: "http://127.0.0.1:3000/",
  swap: "http://127.0.0.1:9090/ui/",
};

const SERVICE_NAMES = {
  opencode: "opencode",
  ldr: "ldr",
  webui: "open-webui",
  swap: "llama-swap",
};

function readTrimmed(filePath) {
  try {
    return fs.readFileSync(filePath, "utf8").trim() || null;
  } catch {
    return null;
  }
}

function probeHttp(url) {
  return new Promise((resolve) => {
    const req = http.get(url, { timeout: 1500 }, (res) => {
      res.resume();
      resolve(res.statusCode >= 200 && res.statusCode < 500);
    });
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      req.destroy();
      resolve(false);
    });
  });
}

function triggerServiceStart(serviceName, token) {
  return new Promise((resolve) => {
    const req = http.request(
      {
        hostname: "127.0.0.1",
        port: JARVIS_PORT,
        path: `/api/stack/service/${encodeURIComponent(serviceName)}/start`,
        method: "POST",
        headers: token ? { Authorization: `Bearer ${token}` } : {},
        timeout: 15000,
      },
      (res) => {
        res.resume();
        resolve(res.statusCode < 400);
      },
    );
    req.on("error", () => resolve(false));
    req.end();
  });
}

let mainWindow = null;
const embeddedViews = new Map();
let activeTab = "jarvis";
let rightRailOpen = true;

function computeEmbeddedBounds() {
  if (!mainWindow) return { x: LEFT_RAIL_W, y: TITLEBAR_H, width: 800, height: 600 };
  const [winW, winH] = mainWindow.getContentSize();
  const rightW = rightRailOpen && winW > 900 ? RIGHT_RAIL_W : 0;
  const leftW = winW > 900 ? LEFT_RAIL_W : 0;
  return {
    x: leftW,
    y: TITLEBAR_H,
    width: Math.max(200, winW - leftW - rightW),
    height: Math.max(200, winH - TITLEBAR_H),
  };
}

function layoutEmbeddedViews() {
  if (!mainWindow) return;
  const bounds = computeEmbeddedBounds();
  for (const [name, view] of embeddedViews.entries()) {
    if (name === activeTab) {
      view.setVisible(true);
      view.setBounds(bounds);
    } else {
      view.setVisible(false);
    }
  }
}

async function ensureEmbeddedView(tab, targetUrl) {
  const defaultUrl = EMBEDDED_URLS[tab];
  if (!defaultUrl || !mainWindow) return;
  const url = targetUrl || defaultUrl;

  // Wake the loopback service on demand if it is currently down
  const reachable = await probeHttp(defaultUrl);
  if (!reachable && SERVICE_NAMES[tab]) {
    const token = readTrimmed(SECRET_FILE);
    await triggerServiceStart(SERVICE_NAMES[tab], token);
    for (let i = 0; i < 20; i += 1) {
      if (await probeHttp(defaultUrl)) break;
      await new Promise((r) => setTimeout(r, 400));
    }
  }

  let view = embeddedViews.get(tab);
  if (!view) {
    view = new WebContentsView({
      webPreferences: {
        contextIsolation: true,
        sandbox: true,
        partition: `persist:lai-${tab}`,
      },
    });
    // Keep loopback navigation inside the JARVIS HUD rather than popping out to an external browser
    view.webContents.setWindowOpenHandler(({ url: nextUrl }) => {
      if (nextUrl.startsWith("http://127.0.0.1:") || nextUrl.startsWith("http://localhost:")) {
        void view.webContents.loadURL(nextUrl);
      }
      return { action: "deny" };
    });
    // Retry once if the service is still finishing startup when clicked
    view.webContents.on("did-fail-load", (_ev, code, _desc, failedUrl) => {
      if (code === -102 && failedUrl.startsWith("http://127.0.0.1:")) {
        setTimeout(() => {
          if (activeTab === tab && !view.webContents.isDestroyed()) {
            void view.webContents.loadURL(failedUrl);
          }
        }, 1200);
      }
    });
    // Subtle dark HUD scrollbar styling so embedded apps feel cohesive inside JARVIS
    view.webContents.on("dom-ready", () => {
      void view.webContents.insertCSS(`
        ::-webkit-scrollbar { width: 6px; height: 6px; }
        ::-webkit-scrollbar-track { background: #04080d; }
        ::-webkit-scrollbar-thumb { background: rgba(56, 232, 255, 0.25); border-radius: 3px; }
      `);
    });
    mainWindow.contentView.addChildView(view);
    embeddedViews.set(tab, view);
    try {
      await view.webContents.loadURL(url);
    } catch {
      /* did-fail-load handler retries if service is still starting */
    }
  } else if (targetUrl && view.webContents.getURL() !== targetUrl) {
    try {
      await view.webContents.loadURL(targetUrl);
    } catch {
      /* ignore navigation race */
    }
  }
  layoutEmbeddedViews();
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1520,
    height: 940,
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

  mainWindow.on("resize", layoutEmbeddedViews);
  mainWindow.on("maximize", layoutEmbeddedViews);
  mainWindow.on("unmaximize", layoutEmbeddedViews);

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

// Auto-inject Basic Auth for local loopback OpenCode (:4096) so the user never sees an auth popup
app.on("login", (event, _webContents, details, authInfo, callback) => {
  if (authInfo.host === "127.0.0.1" && authInfo.port === 4096) {
    const pw = readTrimmed(OPENCODE_PW_FILE);
    if (pw) {
      event.preventDefault();
      callback("opencode", pw);
    }
  }
});

app.whenReady().then(() => {
  // Permit microphone & media capture cleanly on loopback origins
  session.defaultSession.setPermissionRequestHandler((_wc, permission, callback, details) => {
    const allowed = new Set(["media", "microphone", "audioCapture", "clipboard-read", "notifications"]);
    const isLocal = (details.requestingUrl || "").startsWith("http://127.0.0.1:");
    callback(isLocal && allowed.has(permission));
  });

  ipcMain.handle("jarvis:get-token", () => readTrimmed(SECRET_FILE));

  ipcMain.handle("jarvis:set-tab", async (_ev, tab, options = {}) => {
    activeTab = tab;
    if (typeof options.rightRailOpen === "boolean") {
      rightRailOpen = options.rightRailOpen;
    }
    if (EMBEDDED_URLS[tab]) {
      await ensureEmbeddedView(tab, options.url);
    } else {
      layoutEmbeddedViews();
    }
  });

  ipcMain.handle("jarvis:set-right-rail", (_ev, open) => {
    rightRailOpen = Boolean(open);
    layoutEmbeddedViews();
  });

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
    activeTab = "jarvis";
    layoutEmbeddedViews();
    mainWindow.webContents.send("jarvis:global-ptt");
  };
  if (!globalShortcut.register("Super+Space", triggerPtt)) {
    globalShortcut.register("Alt+Space", triggerPtt);
  }
});

app.on("will-quit", () => {
  globalShortcut.unregisterAll();
});

app.on("window-all-closed", () => {
  app.quit();
});
