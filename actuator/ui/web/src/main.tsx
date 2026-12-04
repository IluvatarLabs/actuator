import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./styles.css";

// Set data-desktop synchronously before first paint so macOS traffic-light clearance never flashes.
const desktopWin = window as unknown as {
  __TAURI__?: unknown;
  __TAURI_INTERNALS__?: unknown;
  __ACTUATOR_DESKTOP__?: { platform?: string };
};
if (desktopWin.__ACTUATOR_DESKTOP__?.platform) {
  document.documentElement.dataset.desktop = desktopWin.__ACTUATOR_DESKTOP__.platform;
} else if (desktopWin.__TAURI__ || desktopWin.__TAURI_INTERNALS__) {
  const ua = navigator.userAgent || "";
  document.documentElement.dataset.desktop = /Mac/i.test(ua)
    ? "macos"
    : /Win/i.test(ua)
      ? "windows"
      : "linux";
}

const rootEl = document.getElementById("root");
if (rootEl) {
  createRoot(rootEl).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}
