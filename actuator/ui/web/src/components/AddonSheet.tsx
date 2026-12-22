// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useCallback, useEffect, useRef, useState } from "react";
import { useApp } from "../context";
import { errorText, formatBytes, stripPaths } from "../strings";
import type { AddonInfo } from "../types";
import { Sheet } from "./Sheet";

interface AddonSheetProps {
  addon: AddonInfo;
  onClose: () => void;
  onReady: () => void;
  /** Train on another computer instead: attach a remote server. */
  onRemote: () => void;
}

export function addonTitle(addon: AddonInfo): string {
  return addon.name === "engine" ? "the training engine" : addon.title;
}

/** The button that opens an add-on's install: its progress while it installs. */
export function installLabel(addon: AddonInfo): string {
  if (addon.status === "installing") return "Show Progress";
  return addon.name === "engine" ? "Install the Training Engine" : `Install ${addon.title}…`;
}

/**
 * Installs an add-on with its live output: shows the target machine and download size beforehand,
 * keeps the log one click away during installation, and offers Try Again on failure.
 */
export function AddonSheet({ addon, onClose, onReady, onRemote }: AddonSheetProps) {
  const { client, refreshAddons, everySetting, go } = useApp();
  const [state, setState] = useState<"idle" | "installing" | "installed" | "failed">(
    addon.installed ? "installed" : addon.status === "installing" ? "installing" : "idle",
  );
  const [lines, setLines] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(addon.status === "failed" ? addon.error : null);
  const [logOpen, setLogOpen] = useState(false);
  const ctrl = useRef<AbortController | null>(null);
  const logRef = useRef<HTMLPreElement | null>(null);
  const engine = addon.name === "engine";

  const follow = useCallback(async () => {
    ctrl.current?.abort();
    const c = new AbortController();
    ctrl.current = c;
    try {
      await client.consumeSse(`/v0/addons/${encodeURIComponent(addon.name)}/stream`, {
        signal: c.signal,
        onEvent: (ev) => {
          const data = (ev.data || {}) as { line?: string; status?: string; error?: string };
          if (ev.event === "log" && typeof data.line === "string") {
            setLines((prev) => [...prev.slice(-400), data.line as string]);
          } else if (ev.event === "done") {
            refreshAddons();
            if (data.status === "installed") setState("installed");
            else {
              setState("failed");
              setError(data.error || "The install did not finish.");
            }
          }
        },
      });
    } catch (err) {
      if ((err as Error).name === "AbortError") return;
      setState("failed");
      setError(errorText(err));
    }
  }, [addon.name, client, refreshAddons]);

  const initialInstalling = useRef(addon.status === "installing");
  useEffect(() => {
    if (initialInstalling.current) void follow();
    return () => ctrl.current?.abort();
  }, [follow]);

  useEffect(() => {
    const el = logRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [lines, logOpen]);

  const install = async () => {
    setState("installing");
    setError(null);
    setLines([]);
    try {
      const started = await client.installAddon(addon.name);
      if (started.already_installed) {
        refreshAddons();
        setState("installed");
        return;
      }
      await follow();
    } catch (err) {
      setState("failed");
      setError(errorText(err));
    }
  };

  const title = engine ? "Install the Training Engine" : `Install ${addon.title}`;
  // What will be downloaded: only before an install, and only a real figure from the server.
  const size =
    !addon.installed && state !== "installed" && typeof addon.download_bytes === "number" && addon.download_bytes > 0
      ? formatBytes(addon.download_bytes)
      : "";
  const last = lines[lines.length - 1];
  const unavailable = addon.available === false;

  return (
    <Sheet
      title={title}
      onClose={onClose}
      actions={
        <>
          {engine && state !== "installed" && (
            <button type="button" className="btn btn-plain" onClick={onRemote}>
              Train on Another Computer…
            </button>
          )}
          <span className="spacer" />
          {lines.length > 0 && (
            <button type="button" className="btn" onClick={() => setLogOpen((v) => !v)}>
              {logOpen ? "Hide Log" : "Show Log"}
            </button>
          )}
          {state === "installed" ? (
            <button type="button" className="btn btn-primary" onClick={onReady}>
              Continue
            </button>
          ) : addon.locked ? (
            <>
              <button type="button" className="btn" onClick={onClose}>
                Close
              </button>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => {
                  onClose();
                  go({ to: "library", page: "settings" });
                }}
              >
                Open Settings
              </button>
            </>
          ) : (
            <>
              <button type="button" className="btn" onClick={onClose}>
                {state === "installing" ? "Close" : "Cancel"}
              </button>
              <button type="button" className="btn btn-primary" disabled={state === "installing" || unavailable} onClick={install}>
                {state === "failed" ? "Try Again" : state === "installing" ? "Installing…" : "Install"}
              </button>
            </>
          )}
        </>
      }
    >
      {addon.description && <p>{addon.description}</p>}
      <dl className="kv">
        {addon.for && (
          <div className="kv-row">
            <dt>For</dt>
            <dd>{addon.for}</dd>
          </div>
        )}
        {size && (
          <div className="kv-row">
            <dt>Download</dt>
            <dd>{size}</dd>
          </div>
        )}
        {everySetting && (addon.packages || []).length > 0 && (
          <div className="kv-row">
            <dt>Packages</dt>
            <dd>
              <code>{addon.packages.join(" ")}</code>
            </dd>
          </div>
        )}
      </dl>
      {addon.locked && (
        <div className="banner banner-warn">
          {addon.locked_reason || "This add-on is locked by default. Enable Allow Refusal Removal in Settings → For Experts to use it."}
        </div>
      )}
      {unavailable && (
        <div className="banner banner-warn">
          {addon.unavailable_reason ? stripPaths(addon.unavailable_reason) : `${addon.title} is not available on this computer.`}
        </div>
      )}
      {state === "installing" && (
        <div className="install-progress" aria-live="polite">
          <div className="meter is-busy">
            <span />
          </div>
          <span className="muted truncate">{last ? stripPaths(last) : "Starting…"}</span>
        </div>
      )}
      {state === "installed" && <div className="banner banner-good">{engine ? "The training engine is installed. You can train now." : `${addon.title} is installed.`}</div>}
      {state === "failed" && error && <div className="banner banner-bad">{stripPaths(error)}</div>}
      {state === "installing" && engine && <p className="muted">You can close this; the install goes on and Setup shows when it is done.</p>}
      {logOpen && lines.length > 0 && (
        <pre ref={logRef} className="log log-short">
          {lines.join("\n")}
        </pre>
      )}
    </Sheet>
  );
}
