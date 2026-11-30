// @ts-check
// What the window's pages may ask of the app, and nothing more (the page runs sandboxed, with
// context isolation and no Node). The main process checks that each request comes from the page
// it is meant for.
//
// The app's own page (app://pages) gets `actuatorShell`: the state it shows and the actions it
// offers (Try Again, Cancel, Copy Details, Restart).
//
// The server's page gets `actuatorDesktop`, which a page feature-detects (a browser has none):
//   pathOf(file)  the path on this computer of a file the person chose or dropped, so the page can
//                 send `source_path` instead of the file's text (Electron's webUtils.getPathForFile);
//   reveal(path)  shows a file or folder in the file manager;
//   relaunch({root, hfHome, offline})  saves the jobs folder, the models folder and offline, and
//                 starts the server this app started again with them, when no job runs.
"use strict";

const { contextBridge, ipcRenderer, webUtils } = require("electron");

if (location.protocol === "app:") {
  contextBridge.exposeInMainWorld("actuatorShell", {
    state: () => ipcRenderer.invoke("shell:state"),
    act: (/** @type {string} */ id) => ipcRenderer.invoke("shell:act", String(id)),
    onState: (/** @type {(state: unknown) => void} */ callback) => {
      ipcRenderer.on("shell:state", (_event, state) => callback(state));
    },
    onLines: (/** @type {(text: string) => void} */ callback) => {
      ipcRenderer.on("shell:lines", (_event, text) => callback(String(text)));
    },
  });
} else {
  contextBridge.exposeInMainWorld("actuatorDesktop", {
    pathOf: (/** @type {File} */ file) => webUtils.getPathForFile(file),
    reveal: (/** @type {string} */ target) => ipcRenderer.invoke("desktop:reveal", String(target)),
    relaunch: (/** @type {{root?: string | null, hfHome?: string | null, offline?: boolean}} */ wanted) =>
      ipcRenderer.invoke("desktop:relaunch", {
        root: wanted?.root, hfHome: wanted?.hfHome, offline: wanted?.offline,
      }),
  });
}
