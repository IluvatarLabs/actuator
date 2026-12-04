import { useEffect, useRef, useState } from "react";
import type { ActuatorClient } from "../api";
import type { AddonInfo } from "../types";
import { IconCheck, IconPuzzle } from "./Icons";

interface AddonInstallModalProps {
  client: ActuatorClient;
  addon: AddonInfo | null;
  onClose: () => void;
  onInstalled: (addonName: string) => void;
}

export function AddonInstallModal({
  client,
  addon,
  onClose,
  onInstalled,
}: AddonInstallModalProps) {
  const [status, setStatus] = useState<"idle" | "installing" | "installed" | "failed">("idle");
  const [logs, setLogs] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    setStatus(addon?.installed ? "installed" : "idle");
    setLogs([]);
    setError(null);
    return () => abortRef.current?.abort();
  }, [addon?.name, addon?.installed]);

  if (!addon) return null;

  const startInstall = async () => {
    setStatus("installing");
    setError(null);
    setLogs([`Starting installation for ${addon.title}...`]);
    try {
      const started = await client.installAddon(addon.name);
      if (started.already_installed) {
        setStatus("installed");
        onInstalled(addon.name);
        return;
      }
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      await client.consumeSse(`/v0/addons/${encodeURIComponent(addon.name)}/stream`, {
        signal: ctrl.signal,
        onEvent: (ev) => {
          const payload = ev.data as Record<string, unknown>;
          if (ev.event === "log" && typeof payload?.line === "string") {
            setLogs((prev) => [...prev.slice(-150), payload.line as string]);
          } else if (ev.event === "done") {
            if (payload?.status === "installed") {
              setStatus("installed");
              onInstalled(addon.name);
            } else {
              setStatus("failed");
              setError(String(payload?.error || "Installation did not complete."));
            }
          }
        },
      });
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setStatus("failed");
        setError((err as Error).message || "Failed to install add-on.");
      }
    }
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="addon-modal-title">
      <div className="modal-card">
        <div className="modal-head">
          <div className="modal-title-row">
            <IconPuzzle size={18} />
            <h2 id="addon-modal-title">Install {addon.title}</h2>
          </div>
          <button type="button" className="btn btn-ghost btn-sm" onClick={onClose}>
            Close
          </button>
        </div>

        <p className="muted">{addon.description}</p>

        <div className="kv-row">
          <span className="muted">Packages</span>
          <code>{addon.packages.join(", ")}</code>
        </div>

        {logs.length > 0 && (
          <pre className="log-box log-box-compact" aria-live="polite">
            {logs.join("\n")}
          </pre>
        )}

        {error && <div className="banner banner-bad">{error}</div>}
        {status === "installed" && (
          <div className="banner banner-good">
            <IconCheck size={16} />
            <span>{addon.title} is installed and ready to use.</span>
          </div>
        )}

        <div className="modal-actions">
          <button type="button" className="btn btn-secondary" onClick={onClose}>
            {status === "installed" ? "Continue" : "Cancel"}
          </button>
          {status !== "installed" && (
            <button
              type="button"
              className="btn btn-primary"
              disabled={status === "installing"}
              onClick={startInstall}
            >
              {status === "installing" ? "Installing..." : "Install Add-on"}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
