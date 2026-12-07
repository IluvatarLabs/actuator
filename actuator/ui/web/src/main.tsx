// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { platform } from "./desktop";
import "./styles.css";

// Before the first render: the shell's platform, and the appearance last chosen, so neither flashes.
const root = document.documentElement;
if (platform) root.dataset.desktop = platform;
try {
  const theme = localStorage.getItem("actuator.theme");
  root.dataset.theme =
    theme === "light" || theme === "dark" ? theme : window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
} catch {
  // Storage unavailable: the app sets the appearance once it starts.
}

const rootEl = document.getElementById("root");
if (rootEl) {
  createRoot(rootEl).render(
    <StrictMode>
      <App />
    </StrictMode>,
  );
}
