// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useState } from "react";
import { useApp } from "../context";
import { filesHere, REVEAL_LABEL, reveal } from "../desktop";
import { errorText } from "../strings";

interface PathActionProps {
  path: string;
  onError: (message: string) => void;
  /** The row already prints the path: a browser then needs only the Copy button. */
  pathShown?: boolean;
}

/** Show in Finder where the files are on this computer (the desktop app on its own server);
 * elsewhere (a browser, or the desktop app attached to another computer) the path and Copy. */
export function PathAction({ path, onError, pathShown = false }: PathActionProps) {
  const { client } = useApp();
  const [copied, setCopied] = useState(false);
  if (filesHere(client.connection.mode)) {
    return (
      <button type="button" className="btn btn-sm" onClick={() => reveal(path).catch((err) => onError(errorText(err)))}>
        {REVEAL_LABEL}
      </button>
    );
  }
  const copy = () =>
    navigator.clipboard.writeText(path).then(
      () => {
        setCopied(true);
        setTimeout(() => setCopied(false), 1500);
      },
      () => onError("Could not copy the path."),
    );
  return (
    <span className="path-action">
      {!pathShown && (
        <code className="path-text truncate" title={path}>
          <bdi>{path}</bdi>
        </code>
      )}
      <button type="button" className="btn btn-sm" onClick={copy}>
        {copied ? "Copied" : "Copy"}
      </button>
    </span>
  );
}
