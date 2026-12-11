// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// What the desktop shell gives the page and what the page may ask of
// it. In a plain browser none of this exists and every caller works without it.

interface TauriWindow {
  __ACTUATOR_DESKTOP__?: { platform?: string; version?: string };
  __TAURI__?: {
    core?: { invoke?: <T>(cmd: string, args?: Record<string, unknown>) => Promise<T> };
  };
}

const w = window as unknown as TauriWindow;

export const desktop = w.__ACTUATOR_DESKTOP__ ?? null;
export const platform: string | null = desktop?.platform ?? null;
export const isDesktop = platform !== null;

/** macOS takes ⌘, everything else Ctrl; never both. */
export const isMac = platform ? platform === "macos" : /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
export const MOD = isMac ? "⌘" : "Ctrl+";
export const ALT = isMac ? "⌥" : "Alt+";

export type DesktopCommand =
  | "get_server_info"
  | "reveal_path"
  | "restart_backend"
  | "get_diagnostics"
  | "set_run_in_front"
  | "check_for_update"
  | "plugin:dialog|open"
  | "plugin:shell|open"
  | "plugin:window|set_theme";

export function canInvoke(): boolean {
  return Boolean(w.__TAURI__?.core?.invoke);
}

export async function invoke<T = unknown>(cmd: DesktopCommand, args?: Record<string, unknown>): Promise<T> {
  const fn = w.__TAURI__?.core?.invoke;
  if (!fn) throw new Error("This needs the desktop app.");
  return fn<T>(cmd, args);
}

/** The window's appearance set to the page's (Tauri's window `set_theme`), so the system's
 * sidebar material behind the page matches it; `null` follows the system, as the page then does.
 * In a browser there is no window to set. */
export function setWindowTheme(theme: "light" | "dark" | null): void {
  if (!canInvoke()) return;
  invoke("plugin:window|set_theme", { label: "main", value: theme }).catch((err) => console.warn("The window's appearance was not set:", err));
}

/** Show in Finder (Explorer, Files) can be asked of the shell: inside the desktop app. It is
 * offered only where the files are on this computer too (`filesHere`). */
export const canReveal = canInvoke();

/** Whether a server's files are on this computer as far as the page can tell: the desktop app
 * using its own server. A browser cannot tell (its server may be across a tunnel or a proxy, as
 * on Colab), and a server attached by address is taken to be another computer. */
export function filesHere(mode: "local" | "remote"): boolean {
  return canReveal && mode === "local";
}
export const REVEAL_LABEL = isMac ? "Show in Finder" : platform === "windows" ? "Show in Explorer" : "Show in Files";

export function reveal(path: string): Promise<unknown> {
  return invoke("reveal_path", { path });
}

/** Where the files are on this computer (`filesHere`), show the file or folder in Finder; elsewhere
 * (a browser, or the desktop app attached to another computer), copy its path and say which. */
export function revealOrCopy(path: string, here: boolean, say: (text: string, tone?: "bad" | "neutral") => void): void {
  if (here) {
    reveal(path).catch((err) => say(err instanceof Error ? err.message : String(err)));
    return;
  }
  navigator.clipboard.writeText(path).then(
    () => say(`Copied ${path}`, "neutral"),
    () => say(`Could not copy. The path is ${path}`),
  );
}

/** Open an external URL in the user's browser via Tauri's shell plugin. */
export function openExternal(url: string): Promise<unknown> {
  return invoke("plugin:shell|open", { path: url });
}

/** The system's folder picker (the dialog plugin's `open`): the folder chosen, or null. */
export function chooseFolder(title: string, defaultPath?: string): Promise<string | null> {
  return invoke<string | null>("plugin:dialog|open", {
    options: { directory: true, multiple: false, canCreateDirectories: true, title, ...(defaultPath ? { defaultPath } : {}) },
  });
}

/** Listen for one of the shell's events: a DOM event on the window, its payload in `detail`. */
export function onShellEvent(name: string, handler: (detail: unknown) => void): () => void {
  const listener = (ev: Event) => handler((ev as CustomEvent).detail);
  window.addEventListener(name, listener);
  return () => window.removeEventListener(name, listener);
}
