// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// Held-back examples as a list of short rows that open in place: the Verdict screen's and Compare
// Runs'. A row's line is its marks and the question as written; a row opens only where it holds
// more than its line shows (the expected answer, the written replies, or a question the line cuts),
// each long text cut to a few screens' worth behind "Show full". Long lists go in pages of PAGE.

import { useEffect, useId, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { Prose } from "../chat/Markdown";
import { splitThinking } from "../chat/store";
import { Thought } from "../chat/Thread";
import { IconAlert, IconArrowUp, IconChat, IconChevronRight, IconEqual } from "./Icons";

const PAGE = 20;

export interface Mark {
  /** better / same / worse, or a problem with the written answer. */
  kind: "better" | "same" | "worse" | "problem";
  word: string;
  tone: "good" | "bad" | "neutral" | "warn";
  /** Whose mark, where a row holds more than one (Compare Runs). */
  who?: string;
}

export interface ExampleItem {
  /** Stable for the example within its list, so its open state follows it. */
  key: string;
  prompt: string;
  expected?: string | null;
  marks: Mark[];
  /** The two written replies, where the record kept them. */
  replies?: { original?: string; trained?: string } | null;
}

/** Which rows are open, per list, for as long as the page is loaded. */
const OPENED = new Map<string, Set<string>>();

/** The question on one line: the person's own text, its runs of white space as one space. */
function oneLine(text: string): string {
  return text.replace(/\s+/g, " ").trim();
}

function repliesOf(item: ExampleItem): ExampleItem["replies"] {
  return item.replies && (item.replies.original !== undefined || item.replies.trained !== undefined) ? item.replies : null;
}

/** What a row holds beyond its line, its question's cutting aside (that is measured on the row). */
function holdsMore(item: ExampleItem): boolean {
  return Boolean(repliesOf(item) || item.expected || /\n/.test(item.prompt.trim()));
}

function MarkView({ mark }: { mark: Mark }) {
  const icon =
    mark.kind === "problem" ? (
      <IconAlert size={12} />
    ) : mark.kind === "same" ? (
      <IconEqual size={12} />
    ) : (
      <IconArrowUp size={12} className={mark.kind === "worse" ? "is-down" : undefined} />
    );
  return (
    <span className={`ex-mark is-${mark.tone}`}>
      {mark.who && <span className="ex-who">{mark.who}</span>}
      <span className="ex-mark-pill">
        {icon}
        {mark.word}
      </span>
    </span>
  );
}

/** Text cut to about `lines` lines, with a control that shows the whole of it; never a scroll box. */
export function Capped({ lines, more, children }: { lines: number; more: string; children: ReactNode }) {
  const box = useRef<HTMLDivElement>(null);
  const inner = useRef<HTMLDivElement>(null);
  const [cap, setCap] = useState<number | null>(null);
  const [full, setFull] = useState(false);
  useLayoutEffect(() => {
    const el = inner.current;
    if (!el) return;
    const measure = () => {
      const lh = parseFloat(getComputedStyle(el.firstElementChild ?? el).lineHeight) || 22;
      const px = Math.round(lh * lines);
      // Cut only where it saves a real amount: a fifth more than the cap shows whole.
      setCap(el.offsetHeight > px * 1.2 ? px : null);
    };
    measure();
    const seen = new ResizeObserver(measure);
    seen.observe(el);
    return () => seen.disconnect();
  }, [lines]);
  const cut = cap !== null && !full;
  return (
    <div className="capped">
      <div ref={box} className={cut ? "capped-box is-cut" : "capped-box"} style={cut ? { maxHeight: cap } : undefined}>
        <div ref={inner}>{children}</div>
      </div>
      {cap !== null && (
        <button
          type="button"
          className="capped-toggle"
          aria-expanded={full}
          onClick={() => {
            setFull((v) => !v);
            // Showing less from far below: bring the text's start back into view.
            if (full && box.current && box.current.getBoundingClientRect().top < 0) box.current.scrollIntoView({ block: "start" });
          }}
        >
          {full ? "Show less" : more}
        </button>
      )}
    </div>
  );
}

/** Formatted, or the exact text where Raw is on. The same Capped either way, so a text opened in
 * full stays open when Raw is turned on or off. */
function Text({ text, raw, lines, more }: { text: string; raw: boolean; lines: number; more: string }) {
  return <Capped lines={lines} more={more}>{raw ? <div className="ex-raw">{text}</div> : <Prose text={text} />}</Capped>;
}

function Reply({ text, raw, lines }: { text: string | undefined; raw: boolean; lines: number }) {
  if (text === undefined) return <p className="ex-none">Not kept</p>;
  if (!text.trim()) return <p className="ex-none">Blank: it wrote nothing</p>;
  // Raw shows the exact text, reasoning included; formatted, the reasoning folds above the answer.
  const { thought, answer } = raw ? { thought: null, answer: text } : splitThinking(text);
  return (
    <>
      {thought !== null ? <Thought text={thought} live={false} duration={null} name="Reasoning" /> : null}
      {answer.trim() ? <Text text={answer} raw={raw} lines={lines} more="Show full reply" /> : <p className="ex-none">No answer after its reasoning</p>}
    </>
  );
}

interface ListProps {
  title: string;
  items: ExampleItem[];
  /** Which list this is, so its open rows stay open when the person comes back to it. */
  remember: string;
  /** The filter, shown beside the list's own controls. */
  filter?: ReactNode;
  /** The two replies' column labels. */
  heads?: { original: string; trained: string };
  /** A control on each row, outside its open-and-close button. */
  action?: (item: ExampleItem) => ReactNode;
  empty?: ReactNode;
  /** A line above the list. */
  note?: ReactNode;
}

/** A list starts afresh for each list it shows (another run, another set of compared runs). */
export function ExampleList(props: ListProps) {
  return <List key={props.remember} {...props} />;
}

function List({ title, items, remember, filter, heads, action, empty, note }: ListProps) {
  const [open, setOpen] = useState<Set<string>>(() => new Set(OPENED.get(remember) ?? []));
  const [raw, setRaw] = useState(false);
  const [page, setPage] = useState(0);
  /** Rows whose question the line cuts, as measured on the rows shown. */
  const [cut, setCut] = useState<Set<string>>(() => new Set());
  const listRef = useRef<HTMLElement>(null);
  const prevRef = useRef<HTMLButtonElement>(null);
  const nextRef = useRef<HTMLButtonElement>(null);
  const pages = Math.max(1, Math.ceil(items.length / PAGE));
  const at = Math.min(page, pages - 1);
  // A new filter starts at its first page.
  const signature = items.map((i) => i.key).join("\n");
  useEffect(() => setPage(0), [signature]);
  const shown = items.slice(at * PAGE, at * PAGE + PAGE);
  const canOpen = (i: ExampleItem) => holdsMore(i) || cut.has(i.key);
  const anyText = items.some((i) => repliesOf(i) || i.expected);
  const openable = shown.filter(canOpen);
  const allOpen = openable.length > 0 && openable.every((i) => open.has(i.key));

  const change = (next: Set<string>) => {
    OPENED.set(remember, next);
    setOpen(next);
  };
  const toggle = (key: string) => {
    const next = new Set(open);
    if (next.has(key)) next.delete(key);
    else next.add(key);
    change(next);
  };
  const measured = (key: string, isCut: boolean) =>
    setCut((prev) => {
      if (prev.has(key) === isCut) return prev;
      const next = new Set(prev);
      if (isCut) next.add(key);
      else next.delete(key);
      return next;
    });
  const turn = (to: number) => {
    setPage(to);
    // The control pressed may be disabled on the new page: focus stays in the pager.
    const pressed = document.activeElement;
    window.requestAnimationFrame(() => {
      if (pressed === nextRef.current && to >= pages - 1) prevRef.current?.focus();
      if (pressed === prevRef.current && to <= 0) nextRef.current?.focus();
    });
    const top = listRef.current?.getBoundingClientRect().top ?? 0;
    if (top < 0) listRef.current?.scrollIntoView({ block: "start" });
  };
  const onKey = (e: KeyboardEvent<HTMLUListElement>) => {
    if (!["ArrowDown", "ArrowUp", "Home", "End"].includes(e.key)) return;
    const heads = Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>("button.ex-head"));
    const i = heads.indexOf(document.activeElement as HTMLButtonElement);
    if (i === -1) return;
    e.preventDefault();
    const to = e.key === "Home" ? 0 : e.key === "End" ? heads.length - 1 : Math.max(0, Math.min(heads.length - 1, i + (e.key === "ArrowDown" ? 1 : -1)));
    heads[to].focus();
  };

  return (
    <section className="evidence" ref={listRef}>
      <div className="evidence-bar">
        <h2>{title}</h2>
        <div className="ex-tools">
          {filter}
          {anyText && (
            <label className="ex-raw-switch">
              <input type="checkbox" role="switch" className="switch" checked={raw} onChange={(e) => setRaw(e.target.checked)} />
              Raw
            </label>
          )}
          {openable.length > 0 && (
            <button type="button" className="btn btn-sm" onClick={() => change(allOpen ? new Set() : new Set([...open, ...items.map((i) => i.key)]))}>
              {allOpen ? "Collapse All" : "Expand All"}
            </button>
          )}
        </div>
      </div>
      {note}
      <div className="ex-list">
        {shown.length === 0 ? (
          <p className="ex-empty">{empty}</p>
        ) : (
          <ul onKeyDown={onKey}>
            {shown.map((item) => (
              <Row
                key={item.key}
                item={item}
                canOpen={canOpen(item)}
                open={canOpen(item) && open.has(item.key)}
                onToggle={() => toggle(item.key)}
                onMeasured={(isCut) => measured(item.key, isCut)}
                raw={raw}
                heads={heads}
                action={action}
              />
            ))}
          </ul>
        )}
        {items.length > PAGE && (
          <div className="ex-pager">
            <span>
              {at * PAGE + 1}–{Math.min(items.length, at * PAGE + PAGE)} of {items.length}
            </span>
            <button ref={prevRef} type="button" className="btn btn-sm" disabled={at === 0} onClick={() => turn(at - 1)}>
              Previous
            </button>
            <button ref={nextRef} type="button" className="btn btn-sm" disabled={at >= pages - 1} onClick={() => turn(at + 1)}>
              Next
            </button>
          </div>
        )}
      </div>
    </section>
  );
}

interface RowProps {
  item: ExampleItem;
  /** Opening shows something the line does not. */
  canOpen: boolean;
  open: boolean;
  onToggle: () => void;
  /** Whether the line cuts the question, each time that changes. */
  onMeasured: (cut: boolean) => void;
  raw: boolean;
  heads?: { original: string; trained: string };
  action?: (item: ExampleItem) => ReactNode;
}

function Row({ item, canOpen, open, onToggle, onMeasured, raw, heads, action }: RowProps) {
  const replies = repliesOf(item);
  const bodyId = useId();
  // With replies under them, the question and the expected answer are held shorter, so an open
  // example with its replies cut fits on one screen.
  const short = replies ? 6 : 12;
  const qRef = useRef<HTMLSpanElement>(null);
  const [lineCut, setLineCut] = useState(false);
  const report = useRef(onMeasured);
  report.current = onMeasured;
  useLayoutEffect(() => {
    const el = qRef.current;
    if (!el) return;
    const measure = () => {
      // A line left behind when the row turns into a toggle (or back) is no longer the row's.
      if (!el.isConnected) return;
      const isCut = el.scrollHeight > el.clientHeight + 1;
      setLineCut(isCut);
      report.current(isCut);
    };
    measure();
    const seen = new ResizeObserver(measure);
    seen.observe(el);
    return () => seen.disconnect();
  }, [item.prompt, canOpen]);
  const line = (
    <>
      <span className="ex-marks">
        {item.marks.map((m, i) => (
          <MarkView key={i} mark={m} />
        ))}
      </span>
      <span ref={qRef} className="ex-q">
        {oneLine(item.prompt)}
      </span>
      {replies && (
        <span className="ex-has" title="Both models' written replies are inside">
          <IconChat size={13} />
          Replies
        </span>
      )}
    </>
  );
  return (
    <li className={open ? "ex-row is-open" : "ex-row"}>
      <div className={canOpen ? "ex-line" : "ex-line is-plain"}>
        {canOpen ? (
          <button type="button" className="ex-head" aria-expanded={open} aria-controls={open ? bodyId : undefined} onClick={onToggle}>
            <IconChevronRight size={13} className="ex-caret" />
            {line}
          </button>
        ) : (
          // Nothing more to show: no caret and no toggle; the space the caret takes keeps it in line.
          <div className="ex-head">
            <span className="ex-caret-space" aria-hidden="true" />
            {line}
          </div>
        )}
        {action && <div className="ex-action">{action(item)}</div>}
      </div>
      {open && (
        <div className="ex-body" id={bodyId}>
          {(lineCut || /\n/.test(item.prompt.trim())) && (
            <div className="ex-block">
              <div className="ex-label">Question</div>
              {/* The person's own words, exactly as written: never formatted. */}
              <Capped lines={short} more="Show full question">
                <div className="ex-question">{item.prompt}</div>
              </Capped>
            </div>
          )}
          {item.expected && (
            <div className="ex-block is-expected">
              <div className="ex-label">Expected answer</div>
              <Text text={item.expected} raw={raw} lines={short} more="Show full answer" />
            </div>
          )}
          {replies && (
            <div className="ex-replies">
              <div className="ex-reply">
                <div className="ex-label">{heads?.original ?? "The original"}</div>
                <Reply text={replies.original} raw={raw} lines={18} />
              </div>
              <div className="ex-reply is-yours">
                <div className="ex-label">{heads?.trained ?? "Your model"}</div>
                <Reply text={replies.trained} raw={raw} lines={18} />
              </div>
            </div>
          )}
        </div>
      )}
    </li>
  );
}
