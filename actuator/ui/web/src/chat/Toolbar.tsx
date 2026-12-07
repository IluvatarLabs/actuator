// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// The model switcher (Unsloth's model chip with LM Studio's Eject) and New Chat, which sit in
// the window's toolbar, and the context meter, which sits in the composer.

import { useEffect, useRef, useState } from "react";
import { IconCheck, IconChevronRight, IconFolder, IconPlus } from "../components/Icons";
import type { JobSummary } from "../types";

export function usePopover() {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);
  return { open, setOpen, ref };
}

const KIND_LABEL: Record<string, string> = {
  merge: "Merged model",
  abliterate: "Refusals removed",
  search: "Search",
};

function finishedWhen(job: JobSummary): string {
  const at = job.finished_at || job.created_at;
  const date = new Date(at);
  if (Number.isNaN(date.getTime())) return job.id.slice(0, 8);
  const today = new Date();
  const time = date.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
  if (date.toDateString() === today.toDateString()) return `Today, ${time}`;
  return `${date.toLocaleDateString(undefined, { month: "short", day: "numeric" })}, ${time}`;
}

export function folderName(path: string): string {
  const parts = path.replace(/[\\/]+$/, "").split(/[\\/]/);
  return parts[parts.length - 1] || path;
}

interface SwitcherProps {
  label: string;
  /** Loaded in memory, by the server's account. */
  warm: boolean;
  runs: JobSummary[];
  currentJobId: string | null;
  folder: string | null;
  canPickRun: boolean;
  onPickRun: (job: JobSummary) => void;
  onPickFolder: (path: string) => void;
  onUnload: (() => void) | null;
  popover: ReturnType<typeof usePopover>;
}

export function ModelSwitcher({
  label,
  warm,
  runs,
  currentJobId,
  folder,
  canPickRun,
  onPickRun,
  onPickFolder,
  onUnload,
  popover,
}: SwitcherProps) {
  const { open, setOpen, ref } = popover;
  const [typing, setTyping] = useState(false);
  const [path, setPath] = useState("");

  const groups: { project: string; runs: JobSummary[] }[] = [];
  for (const run of canPickRun ? runs : []) {
    const project = run.project || "Default Project";
    let group = groups.find((g) => g.project === project);
    if (!group) groups.push((group = { project, runs: [] }));
    group.runs.push(run);
  }

  const choose = (fn: () => void) => {
    fn();
    setOpen(false);
    setTyping(false);
  };

  return (
    <div className="cv-switcher" ref={ref}>
      <button
        type="button"
        className="cv-model-pill"
        aria-haspopup="menu"
        aria-expanded={open}
        title={warm ? `${label} is loaded in memory` : label}
        onClick={() => setOpen((v) => !v)}
      >
        <span className={`cv-model-dot ${warm ? "is-warm" : ""}`} aria-hidden="true" />
        <span className="cv-model-name">{label}</span>
        <IconChevronRight size={11} className="cv-model-chevron" />
      </button>
      {open && (
        <div className="cv-menu cv-switcher-menu" role="menu">
          {groups.map((group) => (
            <div key={group.project} className="cv-menu-group">
              <div className="cv-menu-heading">{group.project}</div>
              {group.runs.map((run) => {
                const current = !folder && run.id === currentJobId;
                return (
                  <button
                    key={run.id}
                    type="button"
                    role="menuitemradio"
                    aria-checked={current}
                    className="cv-menu-item"
                    onClick={() => choose(() => onPickRun(run))}
                  >
                    <span className="cv-menu-check">{current && <IconCheck size={13} />}</span>
                    <span>{finishedWhen(run)}</span>
                    {KIND_LABEL[run.kind] && <span className="cv-menu-aside">{KIND_LABEL[run.kind]}</span>}
                  </button>
                );
              })}
            </div>
          ))}
          {groups.length > 0 && <div className="cv-menu-rule" />}
          {typing ? (
            <form
              className="cv-menu-folder"
              onSubmit={(e) => {
                e.preventDefault();
                if (path.trim()) choose(() => onPickFolder(path.trim()));
              }}
            >
              <input
                autoFocus
                className="cv-field"
                placeholder="Path to a model folder"
                aria-label="Path to a model folder"
                value={path}
                onChange={(e) => setPath(e.target.value)}
              />
              <button type="submit" className="cv-button" disabled={!path.trim()}>
                Open
              </button>
            </form>
          ) : (
            <button
              type="button"
              role="menuitem"
              className="cv-menu-item"
              onClick={() => {
                setPath(folder ?? "");
                setTyping(true);
              }}
            >
              <span className="cv-menu-check">{folder ? <IconCheck size={13} /> : <IconFolder size={13} />}</span>
              <span>{folder ? folderName(folder) : "A Model Folder…"}</span>
            </button>
          )}
          {onUnload && (
            <>
              <div className="cv-menu-rule" />
              <button type="button" role="menuitem" className="cv-menu-item" onClick={() => choose(onUnload)}>
                <span className="cv-menu-check" />
                <span>Unload from Memory</span>
              </button>
            </>
          )}
        </div>
      )}
    </div>
  );
}

function compact(n: number): string {
  if (n < 1000) return String(n);
  if (n < 100_000) return `${(n / 1000).toFixed(1).replace(/\.0$/, "")}k`;
  return `${Math.round(n / 1000)}k`;
}

/** How long the conversation is against the length the model declares it was made for: the
 * latest turn's conversation and reply, by the server's count. A plain reading: the model is
 * not cut off there, so it never warns. */
export function ContextMeter({ used, length }: { used: number; length: number }) {
  const fraction = Math.min(1, used / length);
  return (
    <div
      className="cv-meter"
      role="meter"
      aria-valuemin={0}
      aria-valuemax={length}
      aria-valuenow={used}
      aria-label="Conversation length"
      title={`This conversation is ${used.toLocaleString()} tokens long. This model was made for conversations up to ${length.toLocaleString()} tokens.`}
    >
      <span>
        {compact(used)} / {compact(length)}
      </span>
      <span className="cv-meter-track">
        <span style={{ width: `${Math.max(2, fraction * 100)}%` }} />
      </span>
    </div>
  );
}

export function NewChatButton({ onClick, disabled }: { onClick: () => void; disabled: boolean }) {
  return (
    <button type="button" className="cv-pill" onClick={onClick} disabled={disabled} title="Start a fresh chat">
      <IconPlus size={13} />
      <span>New Chat</span>
    </button>
  );
}
