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
  const { addons, requestAddon, everySetting, settings, go } = useApp();
  const allowAbliteration = settings?.allow_abliteration?.value === true;
  const isLocked = (a: (typeof addons)[number]) => a.locked === true || (a.name === "heretic" && !allowAbliteration);
  // Hide locked add-ons while not installed; if already installed on disk from earlier, show as locked.
  const visible = addons.filter((a) => !(isLocked(a) && !a.installed));
  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>Add-ons</h1>
          <p className="subline">Parts installed only when you need what they do.</p>
        </div>
      </header>
      {visible.length === 0 ? (
        <div className="empty-card">Actuator lists no add-ons here.</div>
      ) : (
        <div className="list list-cards">
          {visible.map((a) => {
            const locked = isLocked(a);
            return (
              <div key={a.name} className="list-row">
                <div className="list-main">
                  <div className="cell-strong">{a.name === "engine" ? "Training Engine" : a.title}</div>
                  <div className="muted">{a.description}</div>
                  <div className="muted">
                    {[a.for ? `For ${a.for}` : null, !a.installed && a.download_bytes ? `${formatBytes(a.download_bytes)} to download` : null, a.version ? `Version ${a.version}` : null]
                      .filter(Boolean)
                      .join(" · ")}
                  </div>
                  {locked && (
                    <div className="tone-warn">
                      {a.locked_reason || "Locked by default. Enable Allow Refusal Removal in Settings → For Experts to use it."}
                    </div>
                  )}
                  {!locked && a.available === false && a.unavailable_reason && <div className="muted">{stripPaths(a.unavailable_reason)}</div>}
                  {a.status === "failed" && a.error && <div className="tone-bad">{stripPaths(a.error)}</div>}
                  {everySetting && a.packages.length > 0 && <code className="flag">{a.packages.join(" ")}</code>}
                </div>
                <span className={locked ? "tone-warn" : a.installed ? "tone-good" : a.status === "failed" ? "tone-bad" : "muted"}>
                  {locked
                    ? "Locked"
                    : a.available === false
                      ? "Not available"
                      : a.ready && !a.installed && a.status === "not_installed"
                        ? "Partly installed"
                        : (STATUS_WORDS[a.status] ?? a.status)}
                </span>
                {locked ? (
                  <button type="button" className="btn btn-sm" onClick={() => go({ to: "library", page: "settings" })}>
                    Settings…
                  </button>
                ) : (
                  !a.installed && a.available !== false && (
                    <button type="button" className="btn btn-sm" onClick={() => requestAddon(a.name)} aria-label={`Install ${addonTitle(a)}`}>
                      {a.status === "installing" ? "Show Progress" : a.status === "failed" ? "Try Again…" : "Install…"}
                    </button>
                  )
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
