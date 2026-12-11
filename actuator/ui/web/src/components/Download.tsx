// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useState } from "react";
import { useApp } from "../context";
import { canInvoke, filesHere, openExternal } from "../desktop";
import type { JobSummary, ServerConnection } from "../types";

/** A Download is offered for a completed export that still has its files, wherever those files
 * may not be on this computer: in a browser (Colab, a tunnel, another computer) and in the
 * desktop app attached to another computer. The desktop app on its own server shows them in
 * Finder instead (`PathAction`). */
export function downloadable(job: JobSummary, connection: ServerConnection): boolean {
  return job.kind === "export" && job.ended === "completed" && Boolean(job.artifact) && !filesHere(connection.mode);
}

/** Download: the browser saves the export's file, or its folder as one .zip, where it saves
 * downloads. The desktop app hands the address to the web browser, which shows the download and
 * where it went (the app's own window keeps to its page). */
export function DownloadButton({ job, className = "btn btn-sm" }: { job: JobSummary; className?: string }) {
  const { client, say, fail } = useApp();
  const [busy, setBusy] = useState(false);
  if (!downloadable(job, client.connection)) return null;
  const folder = !(job.artifact?.path ?? "").toLowerCase().endsWith(".gguf");
  const start = async () => {
    setBusy(true);
    try {
      const url = await client.artifactUrl(job.id);
      if (canInvoke()) {
        await openExternal(url);
        say("The download opens in your web browser.", "neutral");
      } else {
        const link = document.createElement("a");
        link.href = url;
        link.setAttribute("download", "");
        link.rel = "noopener";
        document.body.appendChild(link);
        link.click();
        link.remove();
      }
    } catch (err) {
      fail(err, { failed: "Can't download" });
    } finally {
      setBusy(false);
    }
  };
  return (
    <button
      type="button"
      className={className}
      disabled={busy}
      title={folder ? "Save its files to this computer as one .zip file" : "Save the file to this computer"}
      onClick={() => void start()}
    >
      Download
    </button>
  );
}
