// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useState, type ReactNode } from "react";
import { IconAlert, IconCheck, IconChevronRight, IconX } from "../components/Icons";
import { Refusal, useTryAgain } from "../components/Refusal";
import { useApp, usePrimary } from "../context";
import { emptyDraft, reportFile } from "../draft";
import { CONVERT_CHECK_FLAGS, convertKernelsWords, readRun, runName } from "../run";
import { errorText, formatFactor, formatNumber, formatWhen, stripPaths, took } from "../strings";
import type { ConvertChatCheck, ConvertDocuments, ConvertLengthRecall, ConvertNiah, ConvertNiahSpeed, JobDocuments, JobSummary } from "../types";

type CheckState = "passed" | "blocked" | "skipped" | "missing" | "unreadable";

const STATE_BADGE: Record<CheckState, { word: string; cls: string }> = {
  passed: { word: "Passed", cls: "badge-good" },
  blocked: { word: "Held it back", cls: "badge-bad" },
  skipped: { word: "Skipped", cls: "badge-neutral" },
  missing: { word: "Not run", cls: "badge-neutral" },
  unreadable: { word: "Can't be checked", cls: "badge-warn" },
};

/** The checks' settings that turn each off, in the order this page lists them. */
const CHECK_FLAGS = [CONVERT_CHECK_FLAGS[0], CONVERT_CHECK_FLAGS[1], CONVERT_CHECK_FLAGS[2]];

type Sanity = Record<string, unknown> & { passed: boolean };

/** "15 of 16": how many first reply words matched the original's in one thinking mode. */
function agreed(mode: ConvertChatCheck["modes"][string]): string {
  return `${mode.prompts - mode.first_token_disagreements} of ${mode.prompts}`;
}

/** How one model's replies went wrong: how many were blank, repeating themselves, unreadable, or did not stop. */
function faults(sanity: Sanity, side: "trained" | "base", n: number): string[] {
  const count = (what: string) => (typeof sanity[`${what}_count_${side}`] === "number" ? (sanity[`${what}_count_${side}`] as number) : 0);
  const rate = sanity[`eos_rate_${side}`];
  const unstopped = typeof rate === "number" ? Math.round((1 - rate) * n) : 0;
  return [
    count("empty") ? `${count("empty")} blank` : null,
    count("loop") ? `${count("loop")} repeating themselves` : null,
    count("garbage") ? `${count("garbage")} unreadable` : null,
    unstopped ? `${unstopped} not stopping on their own` : null,
  ].filter((part): part is string => part !== null);
}

/** The chat check in sentences: whether its first reply words match the original's in each
 * thinking mode, and what the reply check found (blank, repeating, unreadable, not stopping). */
function chatWords(check: ConvertChatCheck): string[] {
  const modeMap = check.modes ?? {};
  const modes = Object.entries(modeMap).filter(([, entry]) => entry != null);
  const lines: string[] = [];
  if (modes.length > 0) {
    const named = modes.every(([mode]) => mode === "off" || mode === "on");
    lines.push(
      named
        ? `Its first word matched the original's on ${modes.map(([mode, entry]) => `${agreed(entry)} held-back conversations with thinking ${mode}`).join(", and ")}.`
        : `Its first word matched the original's on ${modes.map(([, entry]) => agreed(entry)).join(" and ")} held-back conversations.`,
    );
    const collapsed = modes.filter(([, entry]) => 2 * entry.first_token_disagreements >= entry.prompts);
    if (collapsed.length > 0) {
      lines.push(`Half or more of its first words differ from the original's ${collapsed.map(([mode, entry]) => `with thinking ${mode} (${entry.first_token_disagreements} of ${entry.prompts})`).join(" and ")}.`);
    }
  }
  const sanity = ((modeMap.off ?? modes[0]?.[1])?.sanity ?? null) as Sanity | null;
  if (sanity && typeof sanity.n_examples === "number" && sanity.n_examples > 0) {
    const n = sanity.n_examples;
    const mine = faults(sanity, "trained", n);
    const theirs = faults(sanity, "base", n);
    lines.push(
      mine.length === 0
        ? `Of its ${n} replies, none was blank, repeating itself, unreadable or unable to stop.`
        : `Of its ${n} replies, ${mine.join(", ")}${theirs.length > 0 ? ` (the original's: ${theirs.join(", ")})` : ""}: ${sanity.passed ? "which the check takes as no worse than the original's" : "which is worse than the original's"}.`,
    );
  }
  if (typeof check.conversations_asked === "number" && check.conversations < check.conversations_asked) {
    lines.push(`The chat data held out only ${check.conversations} conversations for this check, fewer than the ${check.conversations_asked} its settings ask for.`);
  }
  return lines;
}

/** A percentage as a whole. */
function pct(x: number): string {
  return `${Math.round(x * 100)}%`;
}

/** The command line's plain line, as a sentence on the page (its lines carry no full stop). */
function sentence(line: string): string {
  const text = stripPaths(line).trim();
  return !text || /[.!?)]$/.test(text) ? text : `${text}.`;
}

/** The check's own words, without this computer's paths and its name for a text (a "needle"). */
function plain(text: string): string {
  return stripPaths(text.replace(/\bneedles\b/g, "texts").replace(/\bneedle\b/g, "text").replace(/\s+/g, " "));
}

/** One model's recall at one length, as a table cell: found of asked; where some texts could not
 * be measured, how many were and how many were not; never a count where none was measured. */
function recallWords(recall: ConvertLengthRecall | null | undefined): string {
  if (!recall) return "Not measured";
  const m = recall.measured ?? recall.needles;
  if (m === 0) return "Not measured";
  if (m >= recall.needles) return `${recall.hits} of ${recall.needles}`;
  return `${recall.hits} of ${m} measured · ${recall.needles - m} not measured`;
}

/** Each length's recall for one model, from the check's own table of them, else counted from its rows. */
function byLength(niah: ConvertNiah, side: "base" | "converted"): Map<number, ConvertLengthRecall> {
  const out = new Map<number, ConvertLengthRecall>();
  const listed = niah.by_length ?? {};
  if (Object.keys(listed).length > 0 && Object.values(listed).some((row) => row?.[side])) {
    for (const [length, row] of Object.entries(listed)) {
      if (row?.[side]) out.set(Number(length), row[side] as ConvertLengthRecall);
    }
    return out;
  }
  for (const cell of niah[side]?.cells ?? []) {
    const at = out.get(cell.target_tokens) ?? { needles: 0, measured: 0, hits: 0, recall: null };
    at.needles += 1;
    if (cell.matched != null) {
      at.measured += 1;
      if (cell.matched) at.hits += 1;
    }
    out.set(cell.target_tokens, at);
  }
  return out;
}

/** The texts both models were measured on, and how many each found the number in: the check's own
 * comparison. Its rows are one per text asked, in the same order for both models; a text either
 * was not measured on is left out, never counted as found or missed. */
function bothAsked(niah: ConvertNiah): { asked: number; base: number; converted: number } | null {
  const base = niah.base?.cells ?? [];
  const converted = niah.converted?.cells ?? [];
  if (base.length === 0 || base.length !== converted.length) return null;
  const found = { asked: 0, base: 0, converted: 0 };
  base.forEach((cell, i) => {
    const other = converted[i];
    if (cell.matched == null || other.matched == null) return;
    found.asked += 1;
    if (cell.matched) found.base += 1;
    if (other.matched) found.converted += 1;
  });
  return found;
}

/** Every length a model was not measured at, with the check's own reason: the first it wrote for
 * that model and length, in its notes or on one of that length's rows. `noted` says the check's
 * own notes name it (its reasons then say it too). */
function unmeasured(niah: ConvertNiah): { length: number; who: string; why: string; noted: boolean }[] {
  const out: { length: number; who: string; why: string; noted: boolean }[] = [];
  const seen = new Set<string>();
  const add = (model: string | undefined, length: number, why: unknown, fallback: string, noted: boolean) => {
    const key = `${model ?? ""}|${length}`;
    const text = typeof why === "string" && why.trim() ? why : fallback;
    if (seen.has(key) || !text) return;
    seen.add(key);
    out.push({
      length,
      who: model === "original" ? "The original" : model === "converted" ? "The converted model" : "A model",
      why: text,
      noted,
    });
  };
  for (const note of niah.not_measured ?? []) add(note.model, note.length, note.reason, "", true);
  for (const [model, side] of [
    ["original", niah.base],
    ["converted", niah.converted],
  ] as const) {
    for (const cell of side?.cells ?? []) if (cell.matched == null) add(model, cell.target_tokens, cell.not_measured, "", false);
  }
  for (const [model, side] of [
    ["original", "base"],
    ["converted", "converted"],
  ] as const) {
    for (const [length, recall] of byLength(niah, side)) {
      if (recall.measured < recall.needles) add(model, length, null, "it could not be measured on this computer", false);
    }
  }
  return out.sort((a, b) => a.length - b.length);
}

/** "1.5× less" or "1.2× more" from the check's ratio (the converted model's memory over the original's). */
function compared(ratio: number | null): string {
  if (!ratio || Math.abs(ratio - 1) < 0.05) return "";
  return ` (${formatFactor(ratio < 1 ? 1 / ratio : ratio)} ${ratio < 1 ? "less" : "more"})`;
}

function Check({ name, state, children }: { name: string; state: CheckState; children: ReactNode }) {
  const badge = STATE_BADGE[state];
  return (
    <div className="g-row is-top">
      <span className="g-label">{name}</span>
      <div className="stack-sm">{children}</div>
      <span className={`badge ${badge.cls}`}>{badge.word}</span>
    </div>
  );
}

function NotRun({ on }: { on: boolean }) {
  return <p className="muted">{on ? "This check was turned off in its settings, so how the converted model does on it is not known." : "This check wrote no report."}</p>;
}

/** Each check the conversion ran, what it found and whether it held the model back. Nothing is
 * counted from a fixed number of lengths, texts or conversations: whatever each report holds. */
function Checks({ job, docs, unverified }: { job: JobSummary; docs: ConvertDocuments; unverified: boolean }) {
  const req = (job.request || {}) as Record<string, unknown>;
  const chat = docs.chat_check;
  const niah = docs.niah;
  const verdict = docs.verdict;
  const original = docs.manifest?.source_model ?? "the original";
  const stateOf = (report: unknown, blocks: boolean | null | undefined, flag: string): CheckState =>
    report ? (blocks === true ? "blocked" : blocks === false ? "passed" : "unreadable") : req[flag] === true ? "skipped" : "missing";
  const states: Record<string, CheckState> = {
    chat: stateOf(chat, chat?.blocks_export, CHECK_FLAGS[0]),
    long_context: stateOf(niah, niah?.blocks_export, CHECK_FLAGS[1]),
    verdict: unverified ? "unreadable" : stateOf(verdict, verdict?.blocks_export, CHECK_FLAGS[2]),
  };

  const base = niah ? byLength(niah, "base") : null;
  const conv = niah ? byLength(niah, "converted") : null;
  const lengths = base && conv ? [...new Set([...base.keys(), ...conv.keys()])].sort((a, b) => a - b) : [];
  const both = niah ? bothAsked(niah) : null;
  // Why the check blocked is the check's own account, shown as it comes; where a report holds
  // none, the counts below it say what they can.
  const reasons = (niah?.reasons ?? []).filter((r): r is string => typeof r === "string" && r.trim().length > 0);
  let alike = "";
  if (niah && niah.base && niah.converted) {
    const measured = (side: "base" | "converted") => niah[side]?.measured ?? niah[side]?.total ?? 0;
    const unmeasuredCount = (side: "base" | "converted") => Math.max(0, (niah[side]?.total ?? 0) - measured(side));
    const leftOut = [unmeasuredCount("base") > 0 ? `${unmeasuredCount("base")} for the original` : null, unmeasuredCount("converted") > 0 ? `${unmeasuredCount("converted")} for the converted model` : null]
      .filter(Boolean)
      .join(" and ");
    // How many texts each model was not measured on, said inside the sentence.
    const leftOutWords = leftOut ? ` (${leftOut} not measured)` : "";
    if (both && both.asked > 0) {
      const drop = both.base > 0 ? (both.base - both.converted) / both.base : 0;
      // Where the report holds no account of its own, the counts say what they can.
      const said =
        both.converted === 0 && both.base === 0
          ? "Neither found it, so this check cannot show that the converted model kept its memory of long texts."
          : both.converted === 0 && both.base > 0
            ? "The converted model found none of them."
            : `${pct(drop)} fewer than the original, more than the ${pct(niah.max_drop)} drop allowed.`;
      alike = `On the ${both.asked} texts both models were asked, the converted model found the hidden number ${both.converted} times and ${original} ${both.base} times${leftOutWords}.`;
      if (!niah.blocks_export) alike += ` That is within the ${pct(niah.max_drop)} drop allowed.`;
      else if (reasons.length === 0) alike += ` ${said}`;
    } else if (both) {
      alike = "No text could be checked on both models on this computer.";
    } else if (measured("converted") > 0 || measured("base") > 0) {
      alike = `The converted model found the hidden number ${niah.converted.hits ?? 0} of the ${measured("converted")} times it was measured; ${original} found it ${niah.base.hits ?? 0} of ${measured("base")} times${leftOutWords}.`;
    } else {
      alike = "Neither model could be checked here.";
    }
  }
  // A length no note of the check's explains (one after the first that did not fit).
  const notMeasured = niah ? unmeasured(niah).filter((note) => reasons.length === 0 || !note.noted) : [];
  const anyUnmeasured = Boolean(niah && ((niah.not_measured?.length ?? 0) > 0 || unmeasured(niah).length > 0));

  const speed = Object.entries<ConvertNiahSpeed>(niah?.speed_comparison ?? {}).sort((a, b) => Number(a[0]) - Number(b[0]));
  // Memory is a number only where it was measured (an NVIDIA graphics card); elsewhere it is null.
  const cacheMeasured = speed.some(([, s]) => (s.base_cache_mib ?? 0) > 0 && (s.converted_cache_mib ?? 0) > 0);
  const readMeasured = speed.some(([, s]) => typeof s.base_prefill_tok_s === "number" && typeof s.converted_prefill_tok_s === "number");
  const designFactor = docs.manifest?.kv_cache_reduction_factor;
  const speedWords = cacheMeasured
    ? "What a conversation of each length takes in memory on top of the model's own weight, and how fast each model reads it and writes a reply, measured here:"
    : [
        "How fast each model",
        readMeasured ? "reads a text and" : null,
        "writes a reply, measured here. Memory was not measured on this device: it is measured only on an NVIDIA graphics card.",
        designFactor ? `By its design, a long conversation needs about ${formatFactor(designFactor)} less memory.` : null,
      ]
        .filter(Boolean)
        .join(" ");
  const kernels = convertKernelsWords(docs.kernels);

  return (
    <div className="group">
      <Check name="Chats like the original" state={states.chat}>
        {chat ? (
          <>
            {chatWords(chat).map((line) => (
              <p key={line}>{line}</p>
            ))}
            {chat.blocks_export && <p className="tone-bad">It is held back when half or more of its first words differ from the original's in a thinking mode, or when its replies go wrong more often than the original's.</p>}
            {Object.values(chat.modes ?? {}).some((m) => (m?.examples || []).length > 0) && (
              <details className="fold">
                <summary>
                  <IconChevronRight size={13} className="fold-caret" />
                  Some of its replies beside the original's
                </summary>
                <dl className="facts">
                  {Object.entries(chat.modes ?? {}).flatMap(([mode, m]) =>
                    (m?.examples || []).map((ex, i) => (
                      <div key={`${mode}-${i}`} className="facts-row">
                        <dt>{Object.keys(chat.modes ?? {}).length > 1 ? `Thinking ${mode}` : `Reply ${i + 1}`}</dt>
                        <dd>
                          <p className="facts-prose">
                            <strong>The original:</strong> {ex.original || <em>Blank</em>}
                          </p>
                          <p className="facts-prose">
                            <strong>Converted:</strong> {ex.converted || <em>Blank</em>}
                          </p>
                        </dd>
                      </div>
                    )),
                  )}
                </dl>
              </details>
            )}
          </>
        ) : (
          <NotRun on={states.chat === "skipped"} />
        )}
      </Check>

      <Check name="Remembers long texts" state={states.long_context}>
        {niah ? (
          <>
            {alike && <p>{alike}</p>}
            {niah.blocks_export &&
              reasons.map((reason) => (
                <p key={reason} className="tone-bad">
                  {plain(reason)}
                </p>
              ))}
            {lengths.length > 0 && base && conv && (
              <>
                <p className="muted">Times each found the hidden number, by how long the text was:</p>
                <div className="table-wrap">
                  <table className="table table-compact">
                    <thead>
                      <tr>
                        <th>Text length</th>
                        <th className="num">The original</th>
                        <th className="num">Converted</th>
                      </tr>
                    </thead>
                    <tbody>
                      {lengths.map((len) => (
                        <tr key={len}>
                          <td>{formatNumber(len)} tokens</td>
                          <td className="num">{recallWords(base.get(len))}</td>
                          <td className="num">{recallWords(conv.get(len))}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
            {notMeasured.map((note) => (
              <p key={`${note.who}-${note.length}-${note.why}`} className="muted">
                {note.who} was not measured at {formatNumber(note.length)} tokens: {plain(note.why)}
              </p>
            ))}
            {niah.blocks_export && anyUnmeasured && <p className="tone-bad">A length that could not be measured holds the model back: it is not known whether it remembers there.</p>}
          </>
        ) : (
          <NotRun on={states.long_context === "skipped"} />
        )}
      </Check>

      <Check name="Answers as the original" state={states.verdict}>
        {verdict ? (
          <>
            {!unverified && job.counts && (
              <p>
                On {job.counts.n} of your examples: better than the original on {job.counts.better}, the same on {job.counts.same}, worse on {job.counts.worse}.
              </p>
            )}
            {!unverified &&
              verdict.plain.map((line) => (
                <p key={line}>{sentence(line)}</p>
              ))}
            {verdict.unreadable && <p className="tone-bad">Its record cannot be read, so this check cannot be verified: {verdict.unreadable}</p>}
            {unverified && !verdict.unreadable && (
              <p className="tone-bad">Its record does not verify against the files it rests on, so this check cannot be trusted.</p>
            )}
          </>
        ) : unverified ? (
          <p className="tone-bad">Its record does not verify against the files it rests on, so this check cannot be trusted.</p>
        ) : (
          <NotRun on={states.verdict === "skipped"} />
        )}
      </Check>

      {(speed.length > 0 || kernels) && (
        <div className="g-row is-top">
          <span className="g-label">Memory and speed</span>
          <div className="stack-sm">
            <p>
              {speedWords}
              {kernels && <span className="muted"> {kernels}</span>}
            </p>
            {speed.length > 0 && (
              <div className="table-wrap">
                <table className="table table-compact">
                  <thead>
                    <tr>
                      <th>Text length</th>
                      {cacheMeasured && <th className="num">Memory, original → converted</th>}
                      {readMeasured && <th className="num">Reading speed, original → converted</th>}
                      <th className="num">Reply speed, original → converted</th>
                    </tr>
                  </thead>
                  <tbody>
                    {speed.map(([len, s]) => (
                      <tr key={len}>
                        <td>{formatNumber(Number(len))} tokens</td>
                        {cacheMeasured && (
                          <td className="num">
                            {typeof s.base_cache_mib === "number" && typeof s.converted_cache_mib === "number"
                              ? `${formatNumber(s.base_cache_mib)} → ${formatNumber(s.converted_cache_mib)} MiB${compared(s.cache_ratio)}`
                              : "Not measured"}
                          </td>
                        )}
                        {readMeasured && (
                          <td className="num">
                            {typeof s.base_prefill_tok_s === "number" && typeof s.converted_prefill_tok_s === "number"
                              ? `${formatNumber(s.base_prefill_tok_s)} → ${formatNumber(s.converted_prefill_tok_s)} tokens a second`
                              : "Not measured"}
                          </td>
                        )}
                        <td className="num">
                          {typeof s.base_decode_tok_s === "number" && typeof s.converted_decode_tok_s === "number"
                            ? `${formatNumber(s.base_decode_tok_s)} → ${formatNumber(s.converted_decode_tok_s)} tokens a second`
                            : "Not measured"}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
          <span />
        </div>
      )}
    </div>
  );
}

function VerdictIcon({ tone }: { tone: string }) {
  return (
    <span className={`verdict-icon is-${tone}`} aria-hidden="true">
      {tone === "good" ? <IconCheck size={15} /> : tone === "bad" ? <IconX size={14} /> : <IconAlert size={14} />}
    </span>
  );
}

/** A conversion's result: each check and what it found, and what to do with the model; for one
 * that ended before its checks, where it stopped and that Resume carries on from there. */
export function ConvertResultsView({ job, onResume }: { job: JobSummary; onResume: () => void }) {
  const { client, doctor, go, startDraft } = useApp();
  const reading = readRun(job);
  const [docs, setDocs] = useState<JobDocuments | null>(null);
  const [docsError, setDocsError] = useState<string | null>(null);
  const [logTail, setLogTail] = useState<string[] | null>(null);
  const broke = reading.ended === "failed" || reading.ended === "lost";
  const again = useTryAgain(job);

  useEffect(() => {
    if (reading.phase !== "ended") return;
    let live = true;
    client.jobDocuments(job.id).then(
      (d) => live && (setDocs(d), setDocsError(null)),
      (err) => live && setDocsError(errorText(err)),
    );
    if (broke) {
      client.jobLog(job.id).then(
        (r) => live && setLogTail(r.lines.filter((l) => l.trim()).slice(-14)),
        () => {},
      );
    }
    return () => {
      live = false;
    };
  }, [client, job.id, reading.phase, broke, job.finished_at]);

  const trainOn = () => {
    const d = emptyDraft(job.project || "");
    // On a Mac the training setup would pick the MLX engine, which cannot train this kind of model: Actuator's own engine is chosen for it there, so its plan stands the first time.
    d.values = { model: reportFile(job, "model"), ...(doctor?.device === "mps" ? { engine: "actuator" } : {}) };
    startDraft(d);
  };
  usePrimary(
    reading.canResume ? "Resume" : reading.hasModel ? "Open in Chat" : null,
    reading.canResume ? onResume : () => go({ to: "run", jobId: job.id, stage: "chat" }),
  );

  const convert = docs?.convert ?? null;
  const source = convert?.manifest?.source_model ?? job.source;
  const done = reading.ended === "completed" && reading.outcome;
  const req = (job.request || {}) as Record<string, unknown>;
  const off = CONVERT_CHECK_FLAGS.filter((flag) => req[flag] === true);
  const stoppedWithoutPlace = reading.phase === "ended" && !reading.canResume && ["paused", "cancelled", "lost"].includes(String(reading.ended));
  // What held it back, as its headline names it ("the chat check and the long-text check", or "its checks").
  const heldWords = reading.headline.replace(/^Held back by /, "");
  const sub = [source, job.finished_at ? `ended ${formatWhen(job.finished_at)}` : null, took(job.started_at, job.finished_at) ? `took ${took(job.started_at, job.finished_at)}` : null]
    .filter(Boolean)
    .join(" · ");

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>
            {job.project} — {runName(job)}
          </h1>
          <p className="subline">{sub}</p>
        </div>
        <div className="head-actions">
          {reading.canExport && (
            <button type="button" className="btn" onClick={trainOn}>
              Train on It
            </button>
          )}
          {reading.canExport && (
            <button type="button" className="btn" onClick={() => go({ to: "run", jobId: job.id, stage: "export" })}>
              Export Model
            </button>
          )}
        </div>
      </header>

      <section className="verdict" aria-label="Result">
        <div className="verdict-row">
          <VerdictIcon tone={reading.phase === "ended" ? reading.tone : "neutral"} />
          <h2 className="verdict-headline">{reading.phase === "ended" ? reading.headline : "The result comes when its checks are done"}</h2>
        </div>

        {reading.phase !== "ended" && (
          <p className="verdict-prose">
            <button type="button" className="link" onClick={() => go({ to: "run", jobId: job.id, stage: "training" })}>
              Watch it convert
            </button>
          </p>
        )}

        {reading.reason && <p className="verdict-prose">{reading.reason}</p>}

        {done === "passed" && off.length === 0 && (
          <p className="verdict-prose">
            It passed every check, on what each of them measured. Chat with it, train it further on your own examples, or export it. Apple's MLX cannot load this kind of model yet: MLX is not offered
            when exporting it, and training it on a Mac uses Actuator's own engine instead, which is chosen for you.
          </p>
        )}
        {done === "passed" && off.length > 0 && (
          <p className="verdict-prose">
            {off.length === CONVERT_CHECK_FLAGS.length
              ? "None of its checks was run, so this page cannot say how it compares with the original: each was turned off in its settings."
              : "The checks it ran passed, on what each of them measured. The checks it did not run say nothing about it, so how it does on those is not known."}
          </p>
        )}
        {done === "blocked" && (
          <p className="verdict-prose">
            {heldWords[0].toUpperCase()}
            {heldWords.slice(1)} held it back, so it is not offered for export. The model is kept in its folder: chat with it to see the difference, or start another
            conversion with a larger token budget.
          </p>
        )}
        {done === "unverified" && <p className="verdict-prose">Its comparison with the original cannot be checked against the files it was worked out from, so it is not offered for export.</p>}

        {(reading.canResume || stoppedWithoutPlace) && (
          <p className="verdict-prose">
            {reading.canResume
              ? "It saved its place, so Resume carries on from there, even after Actuator or this computer restarts."
              : "It saved no place to carry on from, so there is nothing to resume: set up a new conversion to try again."}
          </p>
        )}

        {(reading.ended === "refused" || reading.ended === "failed") && docs?.refusal && <Refusal record={docs.refusal} where={reading.ended === "refused" ? "start" : "stopped"} retry={again} />}

        {broke && logTail && logTail.length > 0 && (
          <details className="fold">
            <summary>
              <IconChevronRight size={13} className="fold-caret" />
              Last lines printed
            </summary>
            <pre className="log log-short">{logTail.join("\n")}</pre>
            <button type="button" className="link" onClick={() => go({ to: "run", jobId: job.id, stage: "training" })}>
              Everything It Printed
            </button>
          </details>
        )}
        {docsError && <p className="muted">{docsError}</p>}
      </section>

      {reading.ended === "completed" && convert && <Checks job={job} docs={convert} unverified={reading.unverified} />}
    </div>
  );
}
