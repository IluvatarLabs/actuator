// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useApp } from "../context";
import { addonTitle } from "../components/AddonSheet";
import { formatBytes, stripPaths } from "../strings";

const STATUS_WORDS: Record<string, string> = {
  installed: "Installed",
  installing: "Installing…",
  failed: "Install failed",
  not_installed: "Not installed",
};

/** Optional parts installed with one click, each with what it is for and its size. */
export function AddonsView() {
  const { addons, requestAddon, everySetting } = useApp();
  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>Add-ons</h1>
          <p className="subline">Parts installed only when you need what they do.</p>
        </div>
      </header>
      {addons.length === 0 ? (
        <div className="empty-card">Actuator lists no add-ons here.</div>
      ) : (
        <div className="list list-cards">
          {addons.map((a) => (
            <div key={a.name} className="list-row">
              <div className="list-main">
                <div className="cell-strong">{a.name === "engine" ? "Training Engine" : a.title}</div>
                <div className="muted">{a.description}</div>
                <div className="muted">
                  {[a.for ? `For ${a.for}` : null, !a.installed && a.download_bytes ? `${formatBytes(a.download_bytes)} to download` : null, a.version ? `Version ${a.version}` : null]
                    .filter(Boolean)
                    .join(" · ")}
                </div>
                {a.available === false && a.unavailable_reason && <div className="muted">{stripPaths(a.unavailable_reason)}</div>}
                {a.status === "failed" && a.error && <div className="tone-bad">{stripPaths(a.error)}</div>}
                {everySetting && a.packages.length > 0 && <code className="flag">{a.packages.join(" ")}</code>}
              </div>
              <span className={a.installed ? "tone-good" : a.status === "failed" ? "tone-bad" : "muted"}>
                {a.available === false
                  ? "Not available"
                  : a.ready && !a.installed && a.status === "not_installed"
                    ? "Partly installed"
                    : (STATUS_WORDS[a.status] ?? a.status)}
              </span>
              {!a.installed && a.available !== false && (
                <button type="button" className="btn btn-sm" onClick={() => requestAddon(a.name)} aria-label={`Install ${addonTitle(a)}`}>
                  {a.status === "installing" ? "Show Progress" : a.status === "failed" ? "Try Again…" : "Install…"}
                </button>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
