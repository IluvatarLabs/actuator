// @ts-check
// Actuator's desktop app: one window over the page `actuator serve` serves on this computer, and
// what a long local job needs around it. It decides nothing of its own; each thing it does is
// what a person does in a terminal, or the operating system's own service.
//
//   Install. The first time a version of the app starts, it installs the Actuator it carries with
//     the installer that comes with it: `sh install.sh --source WHEEL --constraints FILE --dir DIR`,
//     the wheel, the versions uv.lock records and a folder of the app's own per version. Its page
//     shows the installer's step and download lines and, under Details, everything it prints.
//   Start. It starts the server as `actuator ui` does, `python -m actuator.cli serve`, in the
//     person's login-shell environment, so the server and its jobs see what a terminal would.
//     When a server already serves the same jobs folder (a terminal's `actuator ui`, or one an
//     earlier run of this app left when it was killed), nothing is started and the window opens
//     that one.
//   Find. It finds the server as any program does: by the file `actuator serve` writes in its
//     runtime folder, `serve-<pid>.json` (url, port, pid, token, root), for the jobs folder the
//     installed Actuator names, and by `GET /v0/version` answering with that token. The window
//     then opens `<url>?token=<token>`, the server's first-visit address, which sets its cookie.
//   Watch. While a job is queued or running (`GET /v0/jobs`) it keeps the computer from sleeping;
//     when a training job ends it says in a notification whether training finished or stopped
//     (nothing for one the person cancelled); when the server stops it says why, with its log,
//     and offers to start it again.
//   Stop. It stops its server when it quits: the one this run started, or one an earlier run of the
//     app started and left running when it was killed, known by the pid and token that run kept
//     (`server.json`). A server a person started is left running. While a job of its server runs,
//     closing or quitting asks first (on macOS, closing leaves the app in the Dock), and the job can
//     go on in the background, the app open without its window.
"use strict";

const {
  app, BrowserWindow, Menu, Notification, clipboard, dialog, ipcMain, nativeTheme, powerSaveBlocker,
  protocol, session, shell,
} = require("electron");
const { execFile, spawn } = require("node:child_process");
const fs = require("node:fs");
const net = require("node:net");
const os = require("node:os");
const path = require("node:path");

/** The file written into an installed Actuator's folder once the installer has exited 0. */
const COMPLETE = ".installed";
/** A stop that gave no sentence of its own: the words Actuator's page uses for a failure whose
 * reason is not known. */
const UNKNOWN = "The reason isn't known.";
/** Seconds the app waits for a server it stops to cancel its jobs and exit. */
const STOP_WAIT = 30;
/** The port `actuator serve` takes by default, tried when the last port the app used is taken. */
const SERVE_PORT = 8765;
/** Where the app's own page is served from (`page`), and the page. */
const PAGES = "app://pages";
const STATUS = `${PAGES}/status.html`;
/**
 * What the installed Python runs before the server, as `python -c CLEAN_START -m actuator.cli
 * serve ...`: it closes every descriptor above the three standard streams, then becomes the server
 * (`os.execv`: the same process, the same pid). This app's process holds descriptors Chromium
 * opened without close-on-exec, and Node's spawn closes none it was not given, so a server would
 * otherwise inherit them; a server holding the other end of one of Chromium's sockets keeps the
 * Chromium process at that end alive after the app is killed. It is what Python's subprocess does
 * for every child (close_fds), and Chromium's own launcher for its children.
 */
const CLEAN_START = "import os, sys; os.closerange(3, max(map(int, os.listdir('/dev/fd'))) + 1); " +
  "os.execv(sys.executable, [sys.executable, *sys.argv[1:]])";
/** The job kinds whose one run trains (`KEEPS` in actuator/server/jobs.py): their end is notified. */
const TRAINS = new Set(["train", "recipe", "resume"]);
/** The page's own routes, as its sidebar and its "..." menu link them, for the Go menu. */
const ROUTES = [
  ["New Model", "#/new"], ["Runs", "#/runs"], ["Chat", "#/chat"], ["Models", "#/models"],
  ["Open Recipe File…", "#/open-recipe"], ["Run Search…", "#/search"], ["Run Workflow…", "#/workflow"],
  ["Check This Computer", "#/computer"], ["Settings", "#/settings"],
];

/**
 * @typedef {{id: string, label: string}} Action
 * @typedef {{title: string, note: string, steps: string[], download: string, failure: string,
 *   lines: string, open: boolean, actions: Action[]}} State
 * @typedef {{url: string, token: string, pid: number, version: string}} Found
 * @typedef {{url: string, token: string, pid: number, own: boolean}} Server
 * @typedef {{id: string, kind: string, status: string, exit_code: number | null, cancelled: boolean,
 *   outcome?: string | null}} Job A job as `GET /v0/jobs` lists it, in the fields read here
 * @typedef {{root?: string, hfHome?: string, offline?: boolean, port?: number}} Settings
 */

/** @type {BrowserWindow | null} */
let win = null;
/** What the window shows: "status", the app's own page; "server", the server's page. */
let view = "";
/** The origin of the server the window shows; the window navigates nowhere else. */
let allowed = "";
/** @type {State} */
let state = blank();
/** @type {((id: string) => void) | null} Resolves the choice the app's own page offers. */
let choosing = null;
/**
 * What starting a server needs, known once Actuator is installed.
 * @type {{env: NodeJS.ProcessEnv, home: string, data: string, log: string, note: string,
 *   core: string, version: string, root: string} | null}
 */
let setup = null;
/** @type {Settings} The server-start settings, kept in the app's own settings file. */
let settings = {};
/** @type {Server | null} The server the window shows. */
let server = null;
/** @type {Set<import("node:child_process").ChildProcess>} The `actuator serve` processes this run started that still run. */
const started = new Set();
/** @type {Found | null} The server an earlier run of this app started and this one took over. */
let adopted = null;
/** @type {import("node:child_process").ChildProcess | null} The installer, while it runs. */
let installer = null;
let cancelled = false;
/** @type {ReturnType<typeof setInterval> | null} */
let watch = null;
let checking = false;
/** @type {Map<string, string>} Each job's status at the last look. */
let statuses = new Map();
/** @type {number | null} The power save blocker held while a job runs. */
let blocker = null;
/** The window was closed while a job of this app's server runs, and the app stays for it. */
let background = false;
let falling = false;
let quitting = false;
/** @type {Promise<void> | null} */
let leaving = null;

protocol.registerSchemesAsPrivileged([{ scheme: "app", privileges: { standard: true, secure: true } }]);
// The window draws form pages; the GPU is left whole to training.
app.disableHardwareAcceleration();
// Electron's own files (the settings file, the window's cookies and caches, the single-instance
// lock) go in its userData folder, ~/.config/Actuator on Linux by default; they go in the
// platform data folder instead, with everything else the app writes. On macOS it is the folder
// userData already is. Set before the lock is taken, since the lock is in userData, from the app's
// own environment as Electron's default is; sessionData follows userData by default.
const ownData = dataFolder(process.env, os.homedir());
fs.mkdirSync(ownData, { recursive: true, mode: 0o700 });
app.setPath("userData", ownData);

if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on("second-instance", () => { reopen(""); });
  app.on("activate", () => { reopen(""); });
  app.on("before-quit", (event) => {
    if (!quitting) {
      event.preventDefault();
      quit(false);
    }
  });
  app.on("window-all-closed", () => { if (!background) app.quit(); });
  app.whenReady().then(start).catch(fail);
}

async function start() {
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    ...(process.platform === "darwin" ? [{ role: /** @type {const} */ ("appMenu") }] : []),
    { role: "fileMenu" }, { role: "editMenu" }, { role: "viewMenu" },
    { label: "Go", submenu: ROUTES.map(([label, hash]) => ({ label, click: () => navigate(hash) })) },
    { role: "windowMenu" },
  ]));
  // One permission, to the server's page only: writing text to the clipboard (its Copy buttons,
  // navigator.clipboard.writeText), which Chromium sanitizes and which reads nothing back.
  // Everything else is refused to both pages; notifications come from this process.
  session.defaultSession.setPermissionRequestHandler((_contents, permission, callback, details) =>
    callback(copyOnly(permission, details.requestingUrl)));
  session.defaultSession.setPermissionCheckHandler((_contents, permission, requestingOrigin) =>
    copyOnly(permission, requestingOrigin));
  protocol.handle("app", page);
  ipcMain.handle("shell:state", (event) => { from(event, PAGES); return state; });
  ipcMain.handle("shell:act", (event, id) => { from(event, PAGES); act(String(id)); });
  ipcMain.handle("desktop:reveal", (event, target) => { from(event, allowed); reveal(target); });
  ipcMain.handle("desktop:relaunch", (event, wanted) => { from(event, allowed); return relaunch(wanted); });
  createWindow();
  await showStatus({ title: "Starting Actuator" });
  const login = await loginEnvironment();
  const read = readSettings();
  settings = read.settings;
  const note = [login.note, read.note].filter(Boolean).join("\n");
  const home = login.env.HOME || os.homedir();
  const data = dataFolder(login.env, home);
  const logs = path.join(data, "logs");
  // The server prints its address with its key, so its log is readable by this user only.
  fs.mkdirSync(logs, { recursive: true, mode: 0o700 });
  fs.chmodSync(logs, 0o700);
  const core = await installed(login.env, data, logs, note);
  if (core === null) return;
  setup = { env: login.env, home, data, log: path.join(logs, "serve.log"), note, ...core, root: "" };
  setup.root = await jobsFolder();
  await serve();
}

/**
 * A failure nothing here can act on: said in a dialog with its reason, then the app quits.
 * @param {unknown} error
 */
async function fail(error) {
  if (quitting) return;
  await ask({
    type: "error", message: "Actuator could not start.",
    detail: error instanceof Error ? error.message : String(error), buttons: ["Quit"],
  });
  quit(true);
}

// ---------------------------------------------------------------- the window

function createWindow() {
  const shown = new BrowserWindow({
    width: 1100,
    height: 820,
    minWidth: 480,
    minHeight: 400,
    show: false,
    backgroundColor: nativeTheme.shouldUseDarkColors ? "#12191b" : "#f5f7f6", // the page's paper
    // A Linux task bar or window switcher shows the icon a window carries itself (_NET_WM_ICON),
    // so on Linux the window carries the app's icon, as VS Code's windows do (VS Code 1.148.0
    // src/vs/platform/windows/electron-main/windows.ts, defaultBrowserWindowOptions); macOS takes
    // the icon from the app. electron-builder.yml's files packs the file into the app.
    ...(process.platform === "linux" ? { icon: path.join(__dirname, "..", "build", "icons", "icon.png") } : {}),
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
      spellcheck: false,
    },
  });
  win = shown;
  view = "";
  shown.once("ready-to-show", () => shown.show());
  shown.on("close", (event) => {
    if (quitting) return;
    event.preventDefault();
    closeWindow();
  });
  shown.on("closed", () => {
    if (win === shown) {
      win = null;
      view = "";
    }
  });
  // The window stays on the server's page; a link to an outside address opens in the system
  // browser instead, and no new window is made.
  shown.webContents.on("will-navigate", (event) => {
    if (allowed && originOf(event.url) === allowed) return;
    event.preventDefault();
    outside(event.url);
  });
  shown.webContents.setWindowOpenHandler(({ url }) => {
    outside(url);
    return { action: "deny" };
  });
}

/**
 * The origin of `url`, or "" when it is not a URL.
 * @param {string} url
 */
function originOf(url) {
  try {
    return new URL(url).origin;
  } catch {
    return "";
  }
}

/**
 * Whether the page at `url` may have `permission`: only the clipboard write, only from the
 * server's own origin.
 * @param {string} permission
 * @param {string} url
 */
function copyOnly(permission, url) {
  return permission === "clipboard-sanitized-write" && Boolean(allowed) && originOf(url) === allowed;
}

/**
 * An outside address a page opened, in the system browser: `https:` only, and never the server's
 * own origin (the system browser has not its cookie).
 * @param {string} url
 */
function outside(url) {
  let parsed;
  try {
    parsed = new URL(url);
  } catch {
    return;
  }
  if (parsed.protocol === "https:" && parsed.origin !== allowed) {
    shell.openExternal(parsed.href).catch((error) => ask({
      type: "warning", message: "That link could not be opened", detail: `${parsed.href}\n\n${error instanceof Error ? error.message : String(error)}`,
    }));
  }
}

/**
 * The window again, from a second start, the Dock, the Go menu or a notification: focused, or
 * made again after it was closed for a job in the background; on the page route `hash` when
 * one is given. With no window and no job in the background the app is still starting, and its
 * window is on its way.
 * @param {string} hash
 */
async function reopen(hash) {
  if (quitting) return;
  if (win !== null) {
    if (win.isMinimized()) win.restore();
    win.focus();
    if (hash) navigate(hash);
    return;
  }
  if (!background) return;
  background = false;
  createWindow();
  if (server !== null) await openServer(hash);
  else await showStatus(state);
}

/**
 * The server's page on route `hash` (a page route such as `#/runs`), when a server is shown.
 * @param {string} hash
 */
function navigate(hash) {
  if (server === null) return;
  if (win === null) {
    reopen(hash);
    return;
  }
  if (view === "server") {
    win.webContents.executeJavaScript(`location.hash = ${JSON.stringify(hash)}`).catch(() => {
      // the page is being replaced; the route is not needed then
    });
  }
}

/**
 * The window on the shown server's page, through its first-visit address, on route `hash`
 * (a redirect keeps the fragment of the address it answers, RFC 9110 section 10.2.2).
 * @param {string} hash
 */
async function openServer(hash) {
  const shown = /** @type {Server} */ (server);
  view = "server";
  allowed = new URL(shown.url).origin;
  try {
    await win?.loadURL(`${shown.url}?token=${encodeURIComponent(shown.token)}${hash}`);
  } catch (error) {
    if (server === shown) {
      fell(`Actuator's page did not load: ${error instanceof Error ? error.message : error}.`,
        shown.own ? setup?.log ?? null : null);
    }
  }
}

/**
 * The app's own page, `app://pages/<name>`, from the files beside this one; anything else is
 * not found.
 * @param {Request} request
 */
function page(request) {
  const url = new URL(request.url);
  const name = path.basename(url.pathname);
  /** @type {Record<string, string>} */
  const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css" };
  const type = types[path.extname(name)];
  if (url.host !== "pages" || url.pathname !== `/${name}` || !type) return new Response("Not found", { status: 404 });
  try {
    return new Response(fs.readFileSync(path.join(__dirname, "pages", name)), {
      headers: { "Content-Type": `${type}; charset=utf-8` },
    });
  } catch {
    return new Response("Not found", { status: 404 });
  }
}

/**
 * Refuses a message that is not from the window's top frame on `prefix`: the app's own page, or
 * the server page the window shows (an empty prefix refuses all).
 * @param {Electron.IpcMainInvokeEvent} event
 * @param {string} prefix
 */
function from(event, prefix) {
  const frame = event.senderFrame;
  const url = frame ? frame.url : "";
  if (!prefix || win === null || event.sender !== win.webContents || frame === null || frame.parent !== null
      || !(url === prefix || url.startsWith(`${prefix}/`))) {
    throw new Error("This request did not come from Actuator's own page.");
  }
}

// ---------------------------------------------------------------- the app's own page

/** @returns {State} */
function blank() {
  return { title: "", note: "", steps: [], download: "", failure: "", lines: "", open: false, actions: [] };
}

/**
 * The app's own page in the window, showing `next` from a fresh state.
 * @param {Partial<State>} next
 */
async function showStatus(next) {
  state = { ...blank(), ...next };
  allowed = "";
  if (win === null) return;
  if (view === "status") {
    send("shell:state", state);
    return;
  }
  view = "status";
  try {
    await win.loadURL(STATUS); // the page asks for the state once it has loaded
  } catch {
    // another page took its place before it loaded
  }
}

/** @param {Partial<State>} patch */
function setState(patch) {
  state = { ...state, ...patch };
  send("shell:state", state);
}

/**
 * Appends `text` to the lines the app's own page shows (the same text is in a log file).
 * @param {string} text
 */
function addLines(text) {
  state.lines = (state.lines + text).slice(-200000);
  send("shell:lines", text);
}

/**
 * @param {string} channel
 * @param {unknown} value
 */
function send(channel, value) {
  if (win !== null && view === "status") win.webContents.send(channel, value);
}

/**
 * The page offers `patch`'s actions; the action chosen. Copy Details and Cancel act at once and
 * leave the choice open.
 * @param {Partial<State>} patch
 * @returns {Promise<string>}
 */
function choose(patch) {
  const chosen = new Promise((resolve) => { choosing = resolve; });
  setState(patch);
  return /** @type {Promise<string>} */ (chosen);
}

/**
 * An action the app's own page offers, chosen there.
 * @param {string} id
 */
function act(id) {
  if (!state.actions.some((action) => action.id === id)) return;
  if (id === "copy") {
    clipboard.writeText(details());
    return;
  }
  if (id === "cancel") {
    if (installer === null) return;
    cancelled = true;
    stopGroup(installer);
    return;
  }
  const resolve = choosing;
  choosing = null;
  setState({ actions: [] });
  if (resolve !== null) resolve(id);
}

/** What Copy Details copies: what the page says and shows, with the versions, any key hidden. */
function details() {
  const versions = [
    `Actuator app ${app.getVersion()}`, setup ? `Actuator ${setup.version}` : "",
    `${os.type()} ${os.release()} ${process.arch}`, `Electron ${process.versions.electron}`,
  ].filter(Boolean).join(", ");
  return hideKeys([state.title, state.note, state.failure, versions, "", state.lines].filter(Boolean).join("\n"));
}

/**
 * `text` with every `token=` value hidden: a server's address carries its key.
 * @param {string} text
 */
function hideKeys(text) {
  return text.replace(/([?&]token=)[^\s&"']+/g, "$1(hidden)");
}

// ---------------------------------------------------------------- the environment and folders

/**
 * The environment of the person's login shell, as a terminal gives it: an app started from the
 * Dock or the app grid gets a bare one without the PATH entries and variables the shell's files
 * set (Ollama in /opt/homebrew/bin, HF_HOME, ACTUATOR_HOME). Read the way VS Code reads it
 * (src/vs/platform/shell/node/shellEnv.ts): the shell, run as an interactive login shell, starts
 * this app's own executable as Node (ELECTRON_RUN_AS_NODE), which prints its environment as JSON
 * between two marks. ELECTRON_* variables are dropped. When the shell does not give it within ten
 * seconds, the app's own environment is used and `note` says so, for the window and the logs.
 * @returns {Promise<{env: NodeJS.ProcessEnv, note: string}>}
 */
function loginEnvironment() {
  const shellPath = process.env.SHELL || "/bin/sh";
  const mark = `__actuator_env_${process.pid}__`;
  const quoted = `'${process.execPath.replace(/'/g, "'\\''")}'`;
  const command = `${quoted} -p '"${mark}" + JSON.stringify(process.env) + "${mark}"'`;
  const clean = (/** @type {NodeJS.ProcessEnv} */ env) =>
    Object.fromEntries(Object.entries(env).filter(([key]) => !key.startsWith("ELECTRON_")));
  return new Promise((resolve) => {
    let out = "";
    let settled = false;
    /** @type {ReturnType<typeof setTimeout> | undefined} */
    let timer;
    const finish = (/** @type {string} */ why) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      const found = out.split(mark);
      if (found.length >= 3) {
        try {
          resolve({ env: clean(JSON.parse(found[1])), note: "" });
          return;
        } catch {
          // not JSON: something else was printed between the marks
        }
      }
      resolve({
        env: clean(process.env),
        note: `The login shell (${shellPath}) did not give its environment (${why}), so Actuator ` +
          "started with the app's own; a program or a variable your shell's files set may be missing.",
      });
    };
    // A session of its own, so an interactive shell never takes a terminal the app was started from.
    const child = spawn(shellPath, ["-i", "-l", "-c", command], {
      detached: true,
      stdio: ["ignore", "pipe", "ignore"],
      env: { ...process.env, ELECTRON_RUN_AS_NODE: "1", ELECTRON_NO_ATTACH_CONSOLE: "1" },
    });
    timer = setTimeout(() => {
      stopGroup(child, "SIGKILL");
      finish("it did not answer within ten seconds");
    }, 10000);
    child.stdout?.on("data", (chunk) => { out += chunk; });
    child.on("error", (error) => finish(error.message));
    child.on("close", (code) => finish(`it exited with code ${code}`));
  });
}

/**
 * The folder the app keeps the installed Actuator, its caches, its logs and its own data in, which
 * also holds the runtime folder `actuator serve` writes its files in (`runtime_dir` in
 * actuator/server/cli.py): on macOS ~/Library/Application Support/Actuator, elsewhere
 * ${XDG_DATA_HOME:-~/.local/share}/actuator, an empty XDG_DATA_HOME read as unset. The app needs
 * it before any Python is installed, so it follows that rule here, in the environment it is given:
 * the server's, for every folder the server also reads.
 * @param {NodeJS.ProcessEnv} env
 * @param {string} home
 */
function dataFolder(env, home) {
  if (process.platform === "darwin") return path.join(home, "Library", "Application Support", "Actuator");
  return path.join(env.XDG_DATA_HOME || path.join(home, ".local", "share"), "actuator");
}

/** The app's settings file, in Electron's folder for the app's own data (the platform data folder). */
function settingsFile() {
  return path.join(app.getPath("userData"), "settings.json");
}

/**
 * The settings file as saved: the jobs folder (`root`), the models folder (`hfHome`) and
 * offline, each given to the server when it starts, and the last port. No file is no settings;
 * a file that cannot be read is said in `note` and the settings are the usual ones.
 * @returns {{settings: Settings, note: string}}
 */
function readSettings() {
  const file = settingsFile();
  try {
    const read = JSON.parse(fs.readFileSync(file, "utf8")) ?? {};
    /** @type {Settings} */
    const kept = {};
    const folder = (/** @type {unknown} */ value) => typeof value === "string" && path.isAbsolute(value);
    if (folder(read.root)) kept.root = read.root;
    if (folder(read.hfHome)) kept.hfHome = read.hfHome;
    if (read.offline === true) kept.offline = true;
    if (Number.isInteger(read.port) && read.port > 0 && read.port < 65536) kept.port = read.port;
    return { settings: kept, note: "" };
  } catch (error) {
    if (/** @type {NodeJS.ErrnoException} */ (error).code === "ENOENT") return { settings: {}, note: "" };
    return {
      settings: {},
      note: `The app's settings file ${file} could not be read (${error instanceof Error ? error.message : error}), so the usual folders are used.`,
    };
  }
}

function writeSettings() {
  fs.mkdirSync(path.dirname(settingsFile()), { recursive: true });
  fs.writeFileSync(settingsFile(), `${JSON.stringify(settings, null, 2)}\n`);
}

/**
 * The file that says which server the app started, its pid and token, beside the settings: a run
 * that is killed cannot stop its server, so the next run knows it by this and stops it when it
 * quits. Ollama's app keeps the pid of the `ollama serve` it starts for the same reason
 * (`pidFile`, app/server/server.go). With the token, made new at each start, a server a person
 * started never matches, and neither does a process that has taken the pid since.
 */
function serverFile() {
  return path.join(app.getPath("userData"), "server.json");
}

/**
 * Whether an earlier run of this app started the server `found`. With no file, or one cut short,
 * it is not known to have, and the server is left as a person's.
 * @param {Found} found
 */
function keptServer(found) {
  try {
    const kept = JSON.parse(fs.readFileSync(serverFile(), "utf8"));
    return kept.pid === found.pid && kept.token === found.token;
  } catch {
    return false;
  }
}

// ---------------------------------------------------------------- installing

/**
 * What build.sh put in the app for the installer: the wheel, the constraints file and the
 * installer itself, or null when they are missing (an app run from a folder build.sh has not
 * filled). The version is the wheel's, its file name's second field.
 */
function bundledCore() {
  const folder = app.isPackaged ? path.join(process.resourcesPath, "core") : path.join(__dirname, "..", "core");
  let names = [];
  try {
    names = fs.readdirSync(folder);
  } catch {
    return null;
  }
  const wheel = names.map((name) => name.match(/^actuator-(\d[\w.+!]*)-.+\.whl$/)).find(Boolean);
  if (!wheel || !names.includes("constraints.txt") || !names.includes("install.sh")) return null;
  return { folder, wheel: path.join(folder, wheel[0]), version: wheel[1] };
}

/**
 * The installed Actuator to start, `<data>/core/<version>`: this version, installed first when
 * it is not. The installer runs on the folder emptied (it refuses a folder that is not empty, and
 * one an install left unfinished is not complete), its output on the page and in
 * `<logs>/install.log`. Cancel stops it; when it stops, the page says why and offers to try again,
 * to copy the details and, when another version is installed, to start that one. Null when the
 * app is quitting.
 * @param {NodeJS.ProcessEnv} env
 * @param {string} data
 * @param {string} logs
 * @param {string} note
 * @returns {Promise<{core: string, version: string} | null>}
 */
async function installed(env, data, logs, note) {
  const bundled = bundledCore();
  if (bundled === null) {
    throw new Error("This copy of the app holds no Actuator to install. Build it with desktop/build.sh, which puts Actuator in it.");
  }
  const parent = path.join(data, "core");
  const folder = path.join(parent, bundled.version);
  if (fs.existsSync(path.join(folder, COMPLETE))) return { core: folder, version: bundled.version };
  const log = path.join(logs, "install.log");
  for (;;) {
    fs.rmSync(folder, { recursive: true, force: true });
    fs.mkdirSync(parent, { recursive: true });
    cancelled = false;
    await showStatus({
      title: "Setting up Actuator",
      note: `Actuator ${bundled.version} is being installed in ${data}, with what fits this computer. ` +
        "This happens once for each version and downloads what it needs, so it can take a while. What it " +
        "installs stays in that folder; on Linux, this app also makes the certificate store that " +
        "Chromium-based apps share, if this account has none.",
      actions: [{ id: "cancel", label: "Cancel" }],
    });
    if (note) addLines(`${note}\n`);
    // uv's download cache (UV_CACHE_DIR, uv's own setting) in the same folder, which a retry and
    // the next version's install reuse, and which the installed environment hard-links into.
    const { code, failure } = await runInstaller(
      [path.join(bundled.folder, "install.sh"), "--source", bundled.wheel,
        "--constraints", path.join(bundled.folder, "constraints.txt"), "--dir", folder],
      { ...env, UV_CACHE_DIR: path.join(data, "uv-cache") }, data, log, note);
    if (quitting) return null;
    if (code === 0 && !cancelled) {
      fs.writeFileSync(path.join(folder, COMPLETE), "");
      return { core: folder, version: bundled.version };
    }
    // The half-made folder goes, as the installer says it must before it runs again.
    fs.rmSync(folder, { recursive: true, force: true });
    const previous = earlierCore(parent, bundled.version);
    const chosen = await choose({
      title: cancelled ? "Setting up was cancelled" : "Setting up stopped",
      failure: cancelled ? "" : `${failure} Everything the installer printed is under Details and in ${log}.`,
      actions: [
        { id: "retry", label: "Try Again" },
        { id: "copy", label: "Copy Details" },
        ...(previous ? [{ id: "previous", label: `Use Actuator ${previous}` }] : []),
      ],
    });
    if (quitting) return null;
    if (chosen === "previous" && previous) return { core: path.join(parent, previous), version: previous };
  }
}

/**
 * The newest installed Actuator other than `version` (by when its install completed), or "".
 * @param {string} parent
 * @param {string} version
 */
function earlierCore(parent, version) {
  let names = [];
  try {
    names = fs.readdirSync(parent);
  } catch {
    return "";
  }
  const done = names.filter((name) => name !== version && fs.existsSync(path.join(parent, name, COMPLETE)));
  const when = (/** @type {string} */ name) => fs.statSync(path.join(parent, name, COMPLETE)).mtimeMs;
  return done.sort((a, b) => when(b) - when(a))[0] || "";
}

/**
 * `sh install.sh ...` in a process group of its own (so Cancel and quitting stop every program it
 * started), its output on the page and in `log`; the installer's `step` and `download` lines also
 * go to the page's steps. Its exit code, and its own sentence for a stop: the first line `die`
 * prints ("actuator install: ..."), with the full stop the installer leaves off, not the one its
 * exit trap adds after any failure ("stopped; delete DIR before running again", which this app does
 * itself). No other line is ever the stop's sentence: what a program the installer ran printed last
 * (curl's error, a hint of uv's) stays with the rest of the output under Details, and without the
 * installer's own sentence the reason is not known; how the installer ended is added under Details.
 * @param {string[]} args
 * @param {NodeJS.ProcessEnv} env
 * @param {string} cwd
 * @param {string} log
 * @param {string} note
 * @returns {Promise<{code: number | null, failure: string}>}
 */
function runInstaller(args, env, cwd, log, note) {
  const file = fs.openSync(log, "w", 0o600);
  if (note) fs.writeSync(file, `${note}\n`);
  return new Promise((resolve) => {
    let stop = "";
    let settled = false;
    const child = spawn("/bin/sh", args, { cwd, env, detached: true, stdio: ["ignore", "pipe", "pipe"] });
    installer = child;
    const own = "actuator install: ";
    /** @param {import("node:stream").Readable | null} stream */
    const read = (stream) => {
      let pending = "";
      stream?.setEncoding("utf8"); // a character split between two reads is decoded whole
      stream?.on("data", (/** @type {string} */ text) => {
        fs.writeSync(file, text);
        addLines(text);
        const lines = (pending + text).split("\n");
        pending = lines.pop() ?? "";
        for (const line of lines) {
          const said = line.match(/^\s*(step|download)\s+(.+)$/);
          if (said && said[1] === "step") setState({ steps: [...state.steps, said[2]] });
          if (said && said[1] === "download") setState({ download: said[2] });
          if (!stop && line.startsWith(own) && !line.startsWith(`${own}stopped; delete `)) {
            stop = `${line.slice(own.length)}.`;
          }
        }
      });
    };
    read(child.stdout);
    read(child.stderr);
    const done = (/** @type {number | null} */ code, /** @type {string} */ ended, /** @type {string} */ why) => {
      if (settled) return;
      settled = true;
      installer = null;
      if (ended) {
        fs.writeSync(file, `${ended}\n`);
        addLines(`${ended}\n`);
      }
      fs.closeSync(file);
      resolve({ code, failure: why || stop || UNKNOWN });
    };
    child.on("error", (error) => done(null, "", `The installer could not be started: ${error.message}.`));
    child.on("close", (code, signal) => done(code,
      code === 0 ? "" : signal ? `The installer was ended by ${signal}.` : `The installer exited with code ${code}.`, ""));
  });
}

// ---------------------------------------------------------------- the server

/**
 * The jobs folder the server serves, as `actuator serve` makes it absolute: the settings' jobs
 * folder, else `home()` (actuator/recipes/hardware.py), expanded and resolved as `JobStore`
 * resolves it. Asked of the installed Actuator, in the server's environment and working folder,
 * so the app holds no copy of that rule. It picks the server's runtime file.
 * @returns {Promise<string>}
 */
function jobsFolder() {
  const ready = /** @type {NonNullable<typeof setup>} */ (setup);
  const code = "import json, sys; from pathlib import Path; from actuator.recipes.hardware import home; " +
    "root = Path(sys.argv[1]) if len(sys.argv) > 1 else home(); print(json.dumps(str(root.expanduser().resolve())))";
  const args = ["-c", code, ...(settings.root ? [settings.root] : [])];
  return new Promise((resolve, reject) => {
    execFile(path.join(ready.core, "bin", "python"), args, { env: serverEnv(), cwd: ready.home }, (error, stdout, stderr) => {
      if (error) {
        reject(new Error(`The installed Actuator did not say where its jobs are kept: ${stderr.trim() || error.message}`));
        return;
      }
      try {
        resolve(JSON.parse(stdout));
      } catch {
        reject(new Error(`The installed Actuator did not say where its jobs are kept; it printed: ${stdout.trim()}`));
      }
    });
  });
}

/**
 * The server's environment: the login shell's, with the settings' models folder (`HF_HOME`) and
 * offline (`HF_HUB_OFFLINE=1`) when they are set; every job the server starts inherits it. The
 * caches its jobs' libraries keep in the home folder by default, Triton's compiled kernels
 * (~/.triton/cache) and the CUDA driver's compiled code (~/.nv/ComputeCache), go in the platform
 * data folder, each through its own setting (`TRITON_CACHE_DIR`, `CUDA_CACHE_PATH`), unless the
 * login shell already sets it.
 */
function serverEnv() {
  const ready = /** @type {NonNullable<typeof setup>} */ (setup);
  return {
    TRITON_CACHE_DIR: path.join(ready.data, "triton-cache"),
    CUDA_CACHE_PATH: path.join(ready.data, "cuda-cache"),
    ...ready.env,
    ...(settings.hfHome ? { HF_HOME: settings.hfHome } : {}),
    ...(settings.offline ? { HF_HUB_OFFLINE: "1" } : {}),
  };
}

/** Starts a server and shows it; when it stops before it serves, says why and offers to restart. */
async function serve() {
  for (;;) {
    const stop = await launch();
    if (stop === null || quitting) return;
    await offerRestart(stop.why, stop.log);
    if (quitting) return;
  }
}

/**
 * The server for the jobs folder shown: one that already serves it, whose log is then left as it
 * is, else `python -m actuator.cli serve --port PORT [--root DIR]` from the installed Actuator,
 * holding no descriptor of this app's (`CLEAN_START`); when another server takes the folder in the
 * meantime, it exits 0, having started nothing, and that one is shown. Its output goes to the
 * server's log, never to a pipe, so a server outlives this app if the app ends without stopping
 * it. The port is the last one a server of this app took, else `actuator serve`'s own, else one
 * the system says is free (0). Null once a server is shown; why it stopped, when it stopped before
 * it served.
 * @returns {Promise<{why: string, log: string} | null>}
 */
async function launch() {
  const ready = /** @type {NonNullable<typeof setup>} */ (setup);
  await showStatus({ title: "Starting Actuator", note: "The first start after setting up takes longer." });
  const runtime = path.join(ready.data, "runtime");
  const running = await findServer(runtime, ready.root);
  if (quitting) return null;
  if (running !== null) return take(running);
  const port = await choosePort();
  const file = fs.openSync(ready.log, "w", 0o600);
  fs.fchmodSync(file, 0o600);
  if (ready.note) fs.writeSync(file, `${ready.note}\n`);
  /** @type {{code: number | null, failure: string} | null} */
  let ended = null;
  const args = ["-c", CLEAN_START, "-m", "actuator.cli", "serve", "--port", String(port),
    ...(settings.root ? ["--root", settings.root] : [])];
  const child = spawn(path.join(ready.core, "bin", "python"), args, {
    cwd: ready.home, env: serverEnv(), detached: true, stdio: ["ignore", file, file],
  });
  fs.closeSync(file);
  started.add(child);
  child.on("error", (error) => {
    started.delete(child);
    ended = { code: null, failure: `it could not be started: ${error.message}` };
  });
  child.on("exit", (code, signal) => {
    started.delete(child);
    ended = { code, failure: signal ? `it was ended by ${signal}` : `it exited with code ${code}` };
  });
  for (;;) {
    if (quitting) return null;
    const found = await findServer(runtime, ready.root);
    if (quitting) return null;
    if (found !== null) return take(found);
    const over = /** @type {{code: number | null, failure: string} | null} */ (ended);
    // Exit 0 before serving: another server held the folder, and its file is read once more.
    if (over !== null && (over.code !== 0 || (await findServer(runtime, ready.root)) === null)) {
      return { why: `Actuator's server stopped before it served: ${over.failure}.`, log: ready.log };
    }
    await sleep(250);
  }
}

/**
 * Shows the running server `found`. It is the app's when this run started it, which is then kept
 * for a later run (`serverFile`), or when an earlier run did, which this one takes over: either is
 * stopped when the app quits. One this run started must be the installed version; one taken over
 * may be another, from before the app was updated, and keeps its folder while it serves.
 * Null once it is shown; why not, when its version is wrong.
 * @param {Found} found
 * @returns {{why: string, log: string} | null}
 */
function take(found) {
  const ready = /** @type {NonNullable<typeof setup>} */ (setup);
  const child = [...started].find((each) => each.pid === found.pid);
  if (child && found.version !== ready.version) {
    child.kill("SIGTERM");
    return { why: `The server reports Actuator ${found.version}, not the ${ready.version} installed for this app.`, log: ready.log };
  }
  if (child) fs.writeFileSync(serverFile(), `${JSON.stringify({ pid: found.pid, token: found.token })}\n`, { mode: 0o600 });
  else if (keptServer(found)) adopted = found;
  const own = child !== undefined || adopted === found;
  show({ url: found.url, token: found.token, pid: found.pid, own });
  if (own && found.version === ready.version) settled(Number(new URL(found.url).port));
  return null;
}

/** The port to give `actuator serve`: the last one, else its default, when free; else 0. */
async function choosePort() {
  for (const port of [settings.port, SERVE_PORT]) {
    if (Number.isInteger(port) && /** @type {number} */ (port) > 0 && (await portFree(/** @type {number} */ (port)))) {
      return /** @type {number} */ (port);
    }
  }
  return 0;
}

/**
 * Whether `port` on 127.0.0.1 can be bound now.
 * @param {number} port
 */
function portFree(port) {
  return new Promise((resolve) => {
    const probe = net.createServer();
    probe.once("error", () => resolve(false));
    probe.listen(port, "127.0.0.1", () => probe.close(() => resolve(true)));
  });
}

/**
 * A server this app started serves, from the installed version: its port is kept for the next
 * start (the page's origin, and what it keeps, stay the same), and the folders of other installed
 * versions go, since this one now serves. A folder that cannot be removed now is tried again at
 * the next start.
 * @param {number} port
 */
function settled(port) {
  const ready = /** @type {NonNullable<typeof setup>} */ (setup);
  if (settings.port !== port) {
    settings.port = port;
    writeSettings();
  }
  const parent = path.dirname(ready.core);
  for (const name of fs.readdirSync(parent)) {
    if (name !== ready.version && /^\d[\w.+!]*$/.test(name)) {
      fs.promises.rm(path.join(parent, name), { recursive: true, force: true }).catch(() => {
        // tried again at the next start
      });
    }
  }
}

/**
 * The running server for the jobs folder `root`: a `serve-<pid>.json` in the runtime folder that
 * names `root`, whose process is alive and which answers `GET /v0/version` with its token as the
 * API v0, read as Jupyter Server lists its servers (a file being written, or of a process that has
 * ended, is passed over). Null when there is none.
 * @param {string} runtime
 * @param {string} root
 * @returns {Promise<Found | null>}
 */
async function findServer(runtime, root) {
  let names = [];
  try {
    names = fs.readdirSync(runtime).filter((name) => /^serve-\d+\.json$/.test(name)).sort();
  } catch {
    return null; // no server has written one yet
  }
  for (const name of names) {
    let info;
    try {
      info = JSON.parse(fs.readFileSync(path.join(runtime, name), "utf8"));
    } catch {
      continue; // being written, or not a server's file
    }
    if (!info || info.root !== root || typeof info.url !== "string" || typeof info.token !== "string"
        || !Number.isInteger(info.pid) || !alive(info.pid)) continue;
    const answer = await request(info.url, info.token, "v0/version");
    if (answer && answer.api === "v0") return { url: info.url, token: info.token, pid: info.pid, version: String(answer.actuator) };
  }
  return null;
}

/**
 * `GET <url><route>` with the server's token: its JSON answer, or null when it does not answer
 * 200. Only the server that made the token can.
 * @param {string} url
 * @param {string} token
 * @param {string} route
 * @returns {Promise<any>}
 */
async function request(url, token, route) {
  try {
    const response = await fetch(new URL(route, url), {
      headers: { Authorization: `Bearer ${token}` }, signal: AbortSignal.timeout(5000),
    });
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

/**
 * The window on a server's page, and a watch on it every three seconds: its process, and its
 * jobs (`GET /v0/jobs`), for the power save blocker, the notification when a training job ends,
 * and the end of a job the app stayed open for in the background.
 * @param {Server} found
 */
function show(found) {
  server = found;
  statuses = new Map();
  if (win !== null) openServer("");
  watch = setInterval(check, 3000);
}

async function check() {
  const shown = server;
  if (shown === null || checking || quitting) return;
  if (!alive(shown.pid)) {
    fell(shown.own ? "Actuator's server stopped."
      : "The Actuator server this window showed, which another program started, has stopped.",
    shown.own ? setup?.log ?? null : null);
    return;
  }
  checking = true;
  try {
    const answer = await request(shown.url, shown.token, "v0/jobs");
    if (answer === null || server !== shown || !Array.isArray(answer.jobs)) return;
    /** @type {Job[]} */
    const jobs = answer.jobs;
    for (const job of jobs) {
      const before = statuses.get(job.id);
      if (before !== undefined && before !== "finished" && job.status === "finished" && TRAINS.has(job.kind)) {
        await notify(shown, job);
      }
    }
    if (server !== shown) return; // another server was shown while a notification was read
    statuses = new Map(jobs.map((job) => [job.id, job.status]));
    const running = jobs.some((job) => job.status !== "finished");
    hold(running);
    if (background && !running) quit(true);
  } finally {
    checking = false;
  }
}

/**
 * Keeps the computer from sleeping while `running` (`prevent-app-suspension`: the system stays
 * up, the screen may still turn off), and lets it sleep again after.
 * @param {boolean} running
 */
function hold(running) {
  if (running && blocker === null) blocker = powerSaveBlocker.start("prevent-app-suspension");
  if (!running && blocker !== null) {
    powerSaveBlocker.stop(blocker);
    blocker = null;
  }
}

/**
 * Says that training job `job` of `target` has ended, and nothing of its result, which the run's
 * page shows; a click opens that page. How it ended is read as the page reads it (`statusWord` and
 * `endOf` in actuator/ui/static/app.js): a run the person cancelled says nothing; one that exited
 * 0, or has an outcome word, or a report and no refusal record, trained, and says "Training
 * finished"; any other was refused or failed, and says "Training stopped", with the first clause
 * of its refusal record's sentence when it has one.
 * @param {Server} target
 * @param {Job} job
 */
async function notify(target, job) {
  if (job.cancelled || !Notification.isSupported()) return;
  let title = "Training finished";
  let body = "";
  if (job.exit_code !== 0 && !job.outcome) {
    const docs = await request(target.url, target.token, `v0/jobs/${encodeURIComponent(job.id)}/documents`);
    if (docs?.refusal || !(docs?.receipt || docs?.qualification || docs?.search)) {
      title = "Training stopped";
      if (typeof docs?.refusal?.message === "string") body = firstClause(docs.refusal.message);
    }
  }
  const note = new Notification({ title, body });
  note.on("click", () => { reopen(`#/runs/${encodeURIComponent(job.id)}`); });
  note.show();
}

/**
 * A refusal's sentence up to its first colon, semicolon or full stop followed by a space or the
 * end: the problem it names, before the fix ("... is gated: request access ...").
 * @param {string} sentence
 */
function firstClause(sentence) {
  return sentence.split(/[:;.](?:\s|$)/)[0].trim();
}

/** Stops the watch on the shown server. */
function retire() {
  if (watch !== null) clearInterval(watch);
  watch = null;
  server = null;
  allowed = "";
  hold(false);
}

/**
 * The server the window showed stopped, or its page did not load: once per stop, the app's page
 * says so and offers to start a server again.
 * @param {string} why
 * @param {string | null} log
 */
function fell(why, log) {
  if (quitting || falling) return;
  falling = true;
  retire();
  offerRestart(why, log)
    .then(() => (quitting ? undefined : serve()))
    .catch(fail)
    .finally(() => { falling = false; });
}

/**
 * The page that says the server stopped, with the last lines of its log when it is this app's
 * (any key in them hidden), and its actions: restart, copy the details and, when a setting is not
 * the usual one, restart with the usual settings. Resolves once a restart is chosen.
 * @param {string} why
 * @param {string | null} log
 */
async function offerRestart(why, log) {
  if (win === null) {
    createWindow();
    background = false;
  }
  let lines = "";
  if (log) {
    try {
      lines = `${hideKeys(lastLines(fs.readFileSync(log, "utf8"), 30))}\n`;
    } catch (error) {
      lines = `The log could not be read: ${error instanceof Error ? error.message : error}\n`;
    }
  }
  await showStatus({
    title: "Actuator stopped",
    note: log ? `${why} The last lines of its log are below; the whole log is ${log}.` : why,
    lines,
    open: true,
  });
  const usual = !settings.root && !settings.hfHome && !settings.offline;
  const chosen = await choose({
    actions: [
      { id: "restart", label: "Restart" },
      { id: "copy", label: "Copy Details" },
      ...(usual ? [] : [{ id: "defaults", label: "Restart With the Usual Settings" }]),
    ],
  });
  if (chosen === "defaults") {
    delete settings.root;
    delete settings.hfHome;
    delete settings.offline;
    writeSettings();
    /** @type {NonNullable<typeof setup>} */ (setup).root = await jobsFolder();
  }
}

// ---------------------------------------------------------------- the page bridge

/**
 * Shows `target`, an absolute path that exists, in the file manager.
 * @param {unknown} target
 */
function reveal(target) {
  if (typeof target !== "string" || !path.isAbsolute(target) || !fs.existsSync(target)) {
    throw new Error("Give the full path of a file or folder on this computer to show it.");
  }
  shell.showItemInFolder(target);
}

/**
 * Settings › Storage and Offline: the jobs folder, the models folder and offline are given to the
 * server when it starts (`actuator ui --root DIR`, `HF_HOME`, `HF_HUB_OFFLINE=1` in a terminal),
 * so they are saved and the server this app started is started again with them. Refused while a
 * job is queued or running, and for a server another program started. Each of `root` and
 * `hfHome` is a full path, or null for the usual folder; `offline` is true or false.
 * @param {unknown} wanted
 */
async function relaunch(wanted) {
  const given = /** @type {Record<string, unknown>} */ (wanted && typeof wanted === "object" ? wanted : {});
  for (const key of ["root", "hfHome"]) {
    const value = given[key];
    if (value !== undefined && value !== null && (typeof value !== "string" || !path.isAbsolute(value))) {
      throw new Error(`${key} is the full path of a folder on this computer, or null for the usual one.`);
    }
  }
  if (given.offline !== undefined && typeof given.offline !== "boolean") throw new Error("offline is true or false.");
  const shown = server;
  if (shown === null || !shown.own) {
    throw new Error("This window shows a server another program started, so these are that program's to change: stop it, then change them here.");
  }
  if (await busyServer(shown)) throw new Error("A job is running or waiting to run; change these when it ends.");
  const before = { ...settings };
  for (const key of /** @type {const} */ (["root", "hfHome", "offline"])) {
    const value = given[key];
    if (value === null || value === false) delete settings[key];
    else if (value !== undefined) settings[key] = /** @type {any} */ (value);
  }
  let root = "";
  try {
    root = await jobsFolder();
  } catch (error) {
    settings = before; // nothing is changed when the new jobs folder cannot be named
    throw error;
  }
  writeSettings();
  retire();
  await stopStarted();
  /** @type {NonNullable<typeof setup>} */ (setup).root = root;
  serve().catch(fail); // the page that asked is replaced by the new server's
}

// ---------------------------------------------------------------- closing and quitting

/** The window closed: asks first, as `leave` does, while a job of this app's server runs. */
async function closeWindow() {
  if (await ownBusy()) {
    // macOS keeps an app in the Dock without its window: the job goes on, as Keep does elsewhere.
    const choice = process.platform === "darwin" ? "keep" : await keepOrStop();
    if (choice === "keep") toBackground();
    if (choice !== "stop") return;
  }
  quit(true);
}

/**
 * Quit, through `leave`, one request at a time: another while the first asks is the same one.
 * `asked`: the person already chose to stop a running job.
 * @param {boolean} asked
 */
function quit(asked) {
  if (leaving === null) leaving = leave(asked).finally(() => { leaving = null; });
}

/**
 * Asks first while a job of this app's server is queued or running, since stopping the server
 * cancels it: keep it running in the background, stop it and quit, or cancel. Then stops the
 * installer and every server this app started, and quits.
 * @param {boolean} asked
 */
async function leave(asked) {
  if (!asked && (await ownBusy())) {
    const choice = await keepOrStop();
    if (choice === "keep") toBackground();
    if (choice !== "stop") return;
  }
  quitting = true;
  if (watch !== null) clearInterval(watch);
  hold(false);
  stopGroup(installer);
  await stopStarted();
  app.quit();
}

/** Whether the server the window shows is this app's and has a job queued or running. */
async function ownBusy() {
  return server !== null && server.own && alive(server.pid) && busyServer(server);
}

/**
 * Whether `target` has a job queued or running: any job whose status is not `finished`. A server
 * that does not answer has none this app could keep.
 * @param {Server} target
 */
async function busyServer(target) {
  const answer = await request(target.url, target.token, "v0/jobs");
  return Boolean(answer && Array.isArray(answer.jobs) && answer.jobs.some((/** @type {{status: string}} */ job) => job.status !== "finished"));
}

/** @returns {Promise<"keep" | "stop" | "cancel">} */
async function keepOrStop() {
  const { response } = await ask({
    type: "warning",
    message: "A job is running or waiting to run.",
    detail: "Keep it running in the background: Actuator stays open without its window until the job " +
      "ends, keeps the computer awake, and says when training finishes. Or stop the job and quit; what " +
      "it has done so far is lost.",
    buttons: ["Keep Running in the Background", "Stop the Job and Quit", "Cancel"],
    defaultId: 0,
    cancelId: 2,
    noLink: true,
  });
  return /** @type {const} */ (["keep", "stop", "cancel"])[response] ?? "cancel";
}

/** The window goes; the app stays for the running job, reopened from a second start or the Dock. */
function toBackground() {
  background = true;
  win?.destroy();
}

/**
 * SIGTERM to every server this app started: in this run, each still its running child (so its pid
 * is its own); in an earlier run, the one this run took over. A server cancels and records its
 * jobs, closes chat and removes its runtime files on it. Waits for them to exit, at most
 * `STOP_WAIT` seconds.
 */
async function stopStarted() {
  const exits = [...started].map((child) => {
    const exited = new Promise((resolve) => child.once("exit", resolve));
    child.kill("SIGTERM");
    return exited;
  });
  if (adopted !== null) exits.push(stopAdopted(adopted));
  adopted = null;
  await Promise.race([Promise.all(exits), sleep(STOP_WAIT * 1000)]);
}

/**
 * SIGTERM to a server that is not this run's child, only once it has answered with its token, so
 * that a pid another process has taken since is never signalled; resolves when it has exited.
 * @param {Found} target
 */
async function stopAdopted(target) {
  if ((await request(target.url, target.token, "v0/version")) === null) return;
  try {
    process.kill(target.pid, "SIGTERM");
  } catch {
    return; // it ended in the meantime
  }
  while (alive(target.pid)) await sleep(100);
}

// ---------------------------------------------------------------- small helpers

/**
 * A message box on the window, or on its own when there is no window.
 * @param {Electron.MessageBoxOptions} options
 */
function ask(options) {
  return win !== null && !win.isDestroyed() ? dialog.showMessageBox(win, options) : dialog.showMessageBox(options);
}

/**
 * `signal` to the process group of `child`, started in a group of its own.
 * @param {import("node:child_process").ChildProcess | null} child
 * @param {NodeJS.Signals} [signal]
 */
function stopGroup(child, signal = "SIGTERM") {
  try {
    if (child !== null && child.pid !== undefined && child.exitCode === null && child.signalCode === null) {
      process.kill(-child.pid, signal);
    }
  } catch {
    // it ended in the meantime
  }
}

/**
 * Whether process `pid` is alive: signal 0 asks without sending, as jupyter_core's `check_pid`
 * does; a process of another user answers EPERM and is alive.
 * @param {number} pid
 */
function alive(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return /** @type {NodeJS.ErrnoException} */ (error).code === "EPERM";
  }
}

/**
 * @param {string} text
 * @param {number} count
 */
function lastLines(text, count) {
  return text.trimEnd().split("\n").slice(-count).join("\n");
}

/** @param {number} ms */
function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
