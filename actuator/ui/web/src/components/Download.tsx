// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useState } from "react";
import { useApp } from "../context";
import { canInvoke, filesHere, openExternal } from "../desktop";
import type { JobSummary, ServerConnection } from "../types";

/** Download is offered for completed exports and finished pipelines with a downloadable artifact
 * wherever the files are not local (browser, Colab, tunnel, or desktop attached to a remote). */
export function downloadable(job: JobSummary, connection: ServerConnection): boolean {
  if (filesHere(connection.mode) || !job.artifact || job.outcome === "unverified") return false;
  if (job.kind === "export") return job.ended === "completed";
  return (job.kind === "pipeline" || job.kind === "resume") && (job.ended === "completed" || job.ended === "stopped");
}

export function useArtifactDownload(jobId: string, failed = "Can't download"): { busy: boolean; start: () => Promise<void> } {
  const { client, say, fail } = useApp();
  const [busy, setBusy] = useState(false);
  const start = async () => {
    setBusy(true);
    try {
      const url = await client.artifactUrl(jobId);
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
      fail(err, { failed });
    } finally {
      setBusy(false);
    }
  };
  return { busy, start };
}

export function DownloadButton({ job, className = "btn btn-sm" }: { job: JobSummary; className?: string }) {
  const { client } = useApp();
  const { busy, start } = useArtifactDownload(job.id);
  if (!downloadable(job, client.connection)) return null;
  const folder = !(job.artifact?.path ?? "").toLowerCase().endsWith(".gguf");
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
