// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// The conversation: the person's messages, each reply with its thought, its actions and its
// speed, and the scroll area that follows a reply as it arrives.

import { memo, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { IconChevronRight, IconCompare, IconRefresh } from "../components/Icons";
import { CopyButton, Prose } from "./Markdown";
import type { PlainError, Remedy, Usage } from "./server";
import { splitThinking, type Reply, type Turn } from "./store";

const REMEDY_LABEL: Record<Remedy, string> = {
  retry: "Try Again",
  switch: "Choose Another Model",
  "remove-image": "Remove Picture",
  "compare-off": "Ask with Compare Off",
  "compare-with": "Choose a Model to Compare With",
  "new-chat": "New Chat",
  "install-engine": "Install the Training Engine",
  "thinking-default": "Ask Without the Thinking Setting",
};

/** The actions that ask the turn again, which only the last turn can, when nothing runs. */
const ASKS_AGAIN: Remedy[] = ["retry", "remove-image", "compare-off", "thinking-default"];

export function ErrorNote({ error, onRemedy }: { error: PlainError; onRemedy?: (remedy: Remedy) => void }) {
  return (
    <div className="cv-error" role="alert">
      <p>{error.text}</p>
      {error.remedy && onRemedy && (
        <button type="button" className="cv-button" onClick={() => onRemedy(error.remedy!)}>
          {REMEDY_LABEL[error.remedy]}
        </button>
      )}
    </div>
  );
}

const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const rate = (tps: number) => `${tps < 10 ? tps.toFixed(1) : Math.round(tps)} tok/s`;
const seconds = (v: number) => `${v < 1 ? v.toFixed(2) : v < 10 ? v.toFixed(1) : Math.round(v)} s`;

function speedOf(usage?: Usage): string {
  if (!usage) return "";
  const parts: string[] = [];
  if (num(usage.tokens_per_second)) parts.push(rate(usage.tokens_per_second));
  if (num(usage.first_token_seconds)) parts.push(`${seconds(usage.first_token_seconds)} to first token`);
  return parts.join(" · ");
}

export function latestSpeed(turns: Turn[], side: "mine" | "original"): string {
  for (let i = turns.length - 1; i >= 0; i -= 1) {
    const tps = (side === "mine" ? turns[i].mine : turns[i].original)?.usage?.tokens_per_second;
    if (num(tps)) return rate(tps);
  }
  return "";
}

/** A reply's thought, closed until asked for. Also the held-back examples' "Reasoning" (`name`). */
export function Thought({ text, live, duration, name = "Thought" }: { text: string; live: boolean; duration: number | null; name?: string }) {
  const [open, setOpen] = useState(false);
  const label = live ? "Thinking…" : duration !== null ? `Thought for ${duration.toFixed(1)} seconds` : name;
  return (
    <div className="cv-thought">
      <button type="button" className="cv-thought-toggle" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
        <IconChevronRight size={12} className={open ? "is-open" : undefined} />
        <span>{label}</span>
      </button>
      {open && <div className="cv-thought-body">{text}</div>}
    </div>
  );
}

export function UserMessage({ text, image }: { text: string; image?: string }) {
  return (
    <div className="cv-user">
      <div className="cv-user-bubble">
        {image && <img src={image} alt="" className="cv-user-image" />}
        {text}
      </div>
    </div>
  );
}

interface ReplyViewProps {
  turnId: string;
  reply: Reply;
  label?: string;
  /** Shown while this reply waits for its turn, or for the model to load. */
  waitingNote: string;
  /** This turn can be asked again: the last one, with nothing running. */
  canRegenerate: boolean;
  /** Regenerate under the reply; none where the turn is asked again from elsewhere. */
  onRegenerate?: (turnId: string) => void;
  onRemedy: (remedy: Remedy, turnId: string) => void;
  /** Compare with Original under a reply asked of yours alone. */
  onCompare?: (turnId: string) => void;
}

export const ReplyView = memo(function ReplyView({
  turnId,
  reply,
  label,
  waitingNote,
  canRegenerate,
  onRegenerate,
  onRemedy,
  onCompare,
}: ReplyViewProps) {
  const { thought, answer, thinking } = splitThinking(reply.text);
  const live = reply.status === "waiting" || reply.status === "streaming";
  const thoughtSeconds =
    reply.firstAt !== undefined && reply.thoughtEndAt !== undefined
      ? Math.max(0, (reply.thoughtEndAt - reply.firstAt) / 1000)
      : null;
  const speed = speedOf(reply.usage);
  // A failed reply whose own button asks again needs no second Regenerate beside it, and
  // only the last turn, when nothing is being asked, can be asked again in its place.
  const errorAsksAgain = reply.status === "failed" && ASKS_AGAIN.includes(reply.error?.remedy as Remedy);
  // Asking again fails the same way in a conversation the model cannot read whole, and where
  // the one way on is another model (this one cannot answer here).
  const full = reply.status === "failed" && (reply.error?.remedy === "new-chat" || reply.error?.remedy === "switch");
  return (
    <div className="cv-reply" aria-busy={live}>
      {label && <div className="cv-reply-label">{label}</div>}
      {thought !== null && <Thought text={thought} live={thinking && live} duration={thoughtSeconds} />}
      {answer.trim() ? (
        <Prose text={answer} />
      ) : reply.status === "waiting" || (live && !thinking) ? (
        <div className="cv-waiting">
          <span className="cv-dots" aria-hidden="true">
            <i />
            <i />
            <i />
          </span>
          {reply.status === "waiting" && waitingNote && <span>{waitingNote}</span>}
        </div>
      ) : reply.status !== "failed" ? (
        // It finished (or was stopped) without writing an answer: said, never left blank.
        <p className="cv-not-asked">{thought !== null ? "It thought, but wrote no answer." : "It wrote nothing."}</p>
      ) : null}
      {reply.status === "failed" && reply.error && (
        <ErrorNote
          error={reply.error}
          onRemedy={errorAsksAgain && !canRegenerate ? undefined : (remedy) => onRemedy(remedy, turnId)}
        />
      )}
      {!live && (
        <div className="cv-actions">
          {answer && <CopyButton text={answer} />}
          {onRegenerate && canRegenerate && !errorAsksAgain && !full && (
            <button type="button" onClick={() => onRegenerate(turnId)}>
              <IconRefresh size={13} />
              <span>Regenerate</span>
            </button>
          )}
          {onCompare && (
            <button type="button" onClick={() => onCompare(turnId)}>
              <IconCompare size={13} />
              <span>Compare with Original</span>
            </button>
          )}
          {reply.status === "stopped" && <span className="cv-actions-note">Stopped</span>}
          {speed && <span className="cv-speed">{speed}</span>}
        </div>
      )}
    </div>
  );
});

/** A scroll area that follows new output while at the bottom, and otherwise keeps the user's
 * scroll position with a "Scroll to bottom" button. */
export function ScrollPane({
  className,
  follow,
  pin,
  children,
}: {
  className: string;
  /** Anything that changes as a reply arrives. */
  follow: unknown;
  /** Changes when the person asks something: back to the newest line. */
  pin: unknown;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDivElement | null>(null);
  const atBottom = useRef(true);
  const [away, setAway] = useState(false);

  useLayoutEffect(() => {
    atBottom.current = true;
    setAway(false);
  }, [pin]);

  useLayoutEffect(() => {
    const el = ref.current;
    if (el && atBottom.current) el.scrollTop = el.scrollHeight;
  }, [follow, pin]);

  return (
    <div
      ref={ref}
      className={className}
      onScroll={(e) => {
        const el = e.currentTarget;
        const bottom = el.scrollHeight - el.scrollTop - el.clientHeight < 48;
        atBottom.current = bottom;
        if (bottom === away) setAway(!bottom);
      }}
    >
      {children}
      {away && (
        <button
          type="button"
          className="cv-jump"
          onClick={() => {
            const el = ref.current;
            if (!el) return;
            atBottom.current = true;
            setAway(false);
            el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
          }}
        >
          Jump to Latest
        </button>
      )}
    </div>
  );
}
