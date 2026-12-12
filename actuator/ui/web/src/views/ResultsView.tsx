// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useMemo, useState } from "react";
import { failedSentence, originalSaid, PROBLEM_WORDS, PROBLEMS, problemsSaid, readAnswerCheck, whyNotCounted, type AnswerCheck, type Problem } from "../answers";
import { CopyButton } from "../chat/Markdown";
import { Capped, ExampleList, type ExampleItem } from "../components/Examples";
import { IconAlert, IconCheck, IconChevronRight, IconX } from "../components/Icons";
import { ModelDiffPanel } from "../components/ModelDiffPanel";
import { Refusal, useRunRemedies, useTryAgain } from "../components/Refusal";
import { hasBehavioralVerdict, SafetyAuditCard } from "../components/SafetyAuditCard";
import { isScienceCanary, ScienceAuditCard } from "../components/ScienceAuditCard";
import { examplesName } from "../draft";
import { useApp, usePrimary } from "../context";
import { countsSentence, fitWord, outcomeWords, projectRuns, readRun, resumeWords, runName, type Tone } from "../run";
import { showValue } from "../settings";
import { errorText, formatDuration, formatNumber, formatWhen, modelShort, plural, productName, stripPaths, took, words } from "../strings";
import type { CanaryResult, Ended, HeldOutcome, JobDocuments, JobSummary } from "../types";

interface ResultsViewProps {
  job: JobSummary;
  onAskBoth: (prompt: string) => void;
  onResume: () => void;
}

interface Shown {
  prompt: string;
  reference?: string;
  original?: string;
  trained?: string;
}

/** What each held-back measure is (`eval.heldout.METRICS`, `PAIRWISE`, `TASK_REWARD`), in plain
 * words, and which way is better (`heldout.HIGHER_IS_BETTER`). */
const MEASURES: Record<string, { name: string; lowerBetter: boolean }> = {
  nll: { name: "how closely it predicts the expected answer, as a loss", lowerBetter: true },
  margin: { name: "how much more it prefers the better answer of each pair", lowerBetter: false },
  reward: { name: "the score its answers get", lowerBetter: false },
  pairwise_accuracy: { name: "whether it scores the better answer of each pair above the worse one", lowerBetter: false },
  task_reward: { name: "the score it gets on each task", lowerBetter: false },
};

/** The export check's state (`ship_gate.status`) in words; its finding is the server's `gate_plain`. */
const GATE_WORDS: Record<string, string> = {
  certified: "Passed",
  generation_warning: "Answers failed a check",
  not_applicable: "Not checked",
  regressed: "Worse",
  indeterminate: "Too few examples to tell",
  blocked: "Holds the model back from export",
};

/** How a run ended, as the time it ended is said: "cancelled today 4:07 PM". */
const ENDED_WORD: Record<Ended, string> = {
  completed: "finished",
  stopped: "finished",
  paused: "paused",
  cancelled: "cancelled",
  refused: "refused",
  failed: "failed",
  lost: "ended",
};

/** `P(X >= k)` for `X ~ Binomial(d, 1/2)`: the exact sign test's one-sided tail (`stats._binomial_tail`),
 * summed in logs so a long run of examples does not underflow. */
function binomialTail(k: number, d: number): number {
  if (k <= 0) return 1;
  if (k > d) return 0;
  let logC = 0; // log C(d, i), from i = 0
  const half = d * Math.log(2);
  const logs: number[] = [];
  for (let i = 0; i <= d; i += 1) {
    if (i >= k) logs.push(logC - half);
    logC += Math.log(d - i) - Math.log(i + 1);
  }
  const top = Math.max(...logs);
  return Math.min(1, Math.exp(top) * logs.reduce((sum, l) => sum + Math.exp(l - top), 0));
}

/** The range the average change likely lies in, in the measure's direction of better. */
function rangeWords(low: number, high: number): string {
  if (low > 0) return `between ${formatNumber(low)} and ${formatNumber(high)} better on average`;
  if (high < 0) return `between ${formatNumber(-high)} and ${formatNumber(-low)} worse on average`;
  return `from ${formatNumber(-low)} worse to ${formatNumber(high)} better on average, so not clearly either`;
}

/** The verdict's interval rule applies from this many scored examples (`stats._BOOTSTRAP_GATE_MIN_N`). */
const RANGE_FROM = 10;

function VerdictIcon({ tone }: { tone: Tone }) {
  return (
    <span className={`verdict-icon is-${tone}`} aria-hidden="true">
      {tone === "good" ? <IconCheck size={15} /> : tone === "bad" ? <IconX size={14} /> : <IconAlert size={14} />}
    </span>
  );
}

/** Better / same / worse as ticks (approved layout), one per scored example, drawn from the counts.
 * Where the run's answers failed their check, closer / same / further, drawn faint. */
function Tally({ better, same, worse, n, outcome }: { better: number; same: number; worse: number; n: number; outcome: string | null }) {
  const ticks = n <= 200;
  const unsure = outcome === "generation_warning";
  return (
    <div className={`tally ${unsure ? "is-unsure" : ""}`}>
      {ticks ? (
        <div className="ticks" aria-hidden="true">
          {Array.from({ length: better }, (_, i) => <span key={`b${i}`} className="tick is-better" />)}
          {better > 0 && same + worse > 0 && <span className="tick-gap" />}
          {Array.from({ length: same }, (_, i) => <span key={`s${i}`} className="tick is-same" />)}
          {same > 0 && worse > 0 && <span className="tick-gap" />}
          {Array.from({ length: worse }, (_, i) => <span key={`w${i}`} className="tick is-worse" />)}
        </div>
      ) : (
        <div className="tally-bar" aria-hidden="true">
          <span className="is-better" style={{ flex: better }} />
          <span className="is-same" style={{ flex: same }} />
          <span className="is-worse" style={{ flex: worse }} />
        </div>
      )}
      <div className="tally-meta">
        <span>
          <strong>{better}</strong> {fitWord("better", outcome).toLowerCase()}
        </span>
        <span>
          <strong>{same}</strong> {fitWord("same", outcome).toLowerCase()}
        </span>
        <span>
          <strong>{worse}</strong> {fitWord("worse", outcome).toLowerCase()}
        </span>
        <span>of {n} held-back examples</span>
      </div>
    </div>
  );
}

/** The answer check as tiles: how many of its answers had each problem, beside the original's. */
function AnswerTiles({ check }: { check: AnswerCheck }) {
  return (
    <div className="stats" aria-label="Answer check">
      {PROBLEMS.map((p) => {
        const c = check.counts[p];
        const flagged = check.failedOn.includes(p);
        return (
          <div key={p} className="stat">
            <div className="stat-label">{PROBLEM_WORDS[p].tile}</div>
            <div className={`stat-value ${flagged ? "tone-warn" : ""}`}>{c.trained === null ? "Not recorded" : `${c.trained} of ${check.n}`}</div>
            {c.trained !== null && c.original !== null && <div className="stat-note">The original: {c.original} of {check.n}</div>}
          </div>
        );
      })}
    </div>
  );
}

function capital(text: string): string {
  return text ? text[0].toUpperCase() + text.slice(1) : text;
}

/** The answer check in sentences, for a run whose answers passed it, or whose verdict already
 * says it is not better (worse): every problem found, each answer once, why a problem that did not
 * fail the check does not count, and where stopping was not recorded. The check reads how an
 * answer is written, never whether it is right, and says so. */
function answersLine(check: AnswerCheck, original: string): string {
  const found = PROBLEMS.filter((p) => (check.counts[p].trained ?? 0) > 0);
  const stopNote = check.stopRecorded ? "" : " Whether each answer stopped on its own was not recorded on this computer.";
  const how = "(this checks how an answer is written, not whether it is right)";
  if (found.length === 0) {
    return check.stopRecorded
      ? `It also answered ${check.n} of these questions, and none of its answers was blank, repeated itself or was unreadable, and each stopped on its own ${how}.`
      : `It also answered ${check.n} of these questions, and none of its answers was blank, repeated itself or was unreadable ${how}.${stopNote}`;
  }
  if (check.failed) {
    return `It also answered ${check.n} of these questions, and its answers failed the check: ${problemsSaid(check)}${originalSaid(check, found, original)}.${stopNote}`;
  }
  const why = whyNotCounted(check);
  return `It also answered ${check.n} of these questions: ${problemsSaid(check)}${why ? "" : originalSaid(check, found, original)}.${why ? ` ${why}` : ""}${stopNote}`;
}

/** The counts of a run whose answers failed their check, said for what they measure. */
function fitDespite(metric: string | null, original: string, c: { n: number; better: number; same: number; worse: number }): string {
  const on = `on ${c.better} of ${c.n} examples held back from training, the same on ${c.same}`;
  if (metric === "nll") {
    return `It did predict the expected answers more closely than ${original} ${on} and less closely on ${c.worse}, but that measures how closely it predicts the wording of your examples, not the answers it writes.`;
  }
  if (metric === "margin") {
    return `It did prefer the better answer of each pair more strongly than ${original} ${on} and less strongly on ${c.worse}, but that measures which answer it prefers, not the answers it writes.`;
  }
  return `It scored higher than ${original} ${on} and lower on ${c.worse}, but its own answers failed their check.`;
}

/** What a verdict on how closely it predicts the expected text rests on, where no answer was checked. */
const FIT_ALONE: Record<string, string> = {
  nll: "how closely it predicts the expected text of your held-back examples",
  margin: "how much more strongly it prefers the preferred answers in your held-back examples",
};

/** Honest note about the model precision judged in memory (e.g. 4-bit base + adapter vs 16-bit export). */
function judgedPrecisionNote(
  receipt: Record<string, unknown> | null,
  held: Record<string, unknown> | null,
): { precision: string | null; note: string | null } {
  const rawPrecision = held?.judged_precision ?? receipt?.judged_precision;
  const precision = typeof rawPrecision === "string" && rawPrecision.trim() ? rawPrecision.trim() : null;
  const rawNote = held?.judged_model_note ?? receipt?.judged_model_note;
  if (typeof rawNote === "string" && rawNote.trim()) {
    return { precision, note: stripPaths(rawNote.trim()) };
  }
  if (precision) {
    const low = precision.toLowerCase();
    if (low.includes("4-bit") || low.includes("4bit") || low === "nf4" || low === "affine4") {
      return {
        precision,
        note: "This check judged the 4-bit loaded model with its adapter in memory; a merged export writes 16-bit weights.",
      };
    }
    return { precision, note: null };
  }
  return { precision: null, note: null };
}

/** Parse optional general-capability canary results from a verified receipt. */
function readCanary(receipt: Record<string, unknown> | null): {
  regressed: boolean;
  hasWarning: boolean;
  improved: boolean;
  countsText: string | null;
  detail: string | null;
  categories: [string, number][];
} | null {
  const raw = receipt?.canary;
  if (!raw || typeof raw !== "object" || isScienceCanary(raw)) return null;
  const c = raw as CanaryResult;
  const orig = c.original && typeof c.original === "object" ? c.original : null;
  const trained = c.trained && typeof c.trained === "object" ? c.trained : null;
  const hasCounts =
    typeof orig?.hits === "number" &&
    typeof orig?.n === "number" &&
    orig.n > 0 &&
    typeof trained?.hits === "number" &&
    typeof trained?.n === "number" &&
    trained.n > 0;
  const regressed = c.significant_regression === true || c.regressed === true;
  const warning = typeof c.warning === "string" && c.warning.trim() ? stripPaths(c.warning.trim()) : null;
  const summary = typeof c.summary === "string" && c.summary.trim() ? stripPaths(c.summary.trim()) : null;
  const hasWarning = Boolean(warning);
  const improved = c.improved === true && !regressed && !hasWarning;
  if (!hasCounts && !warning && !summary) return null;
  const pct = typeof c.delta === "number" ? ` (${c.delta >= 0 ? "+" : ""}${(c.delta * 100).toFixed(1)}%)` : "";
  const countsText = hasCounts
    ? `${trained!.hits} of ${trained!.n} passed (original: ${orig!.hits} of ${orig!.n})${pct}`
    : null;
  const categories =
    c.by_category_delta && typeof c.by_category_delta === "object"
      ? Object.entries(c.by_category_delta).filter(([, v]) => typeof v === "number")
      : [];
  return {
    regressed,
    hasWarning,
    improved,
    countsText,
    detail: warning ?? summary,
    categories,
  };
}

export function ResultsView({ job, onAskBoth, onResume }: ResultsViewProps) {
  const { client, jobs, go, trainAgain, everySetting } = useApp();
  const reading = readRun(job);
  const [docs, setDocs] = useState<JobDocuments | null>(null);
  const [docsError, setDocsError] = useState<string | null>(null);
  const [filter, setFilter] = useState<"all" | "better" | "same" | "worse">("all");
  const [logTail, setLogTail] = useState<string[] | null>(null);
  /** Only a run that broke shows the last lines it printed; a finished run that came out worse does not. */
  const broke = reading.ended === "failed" || reading.ended === "lost";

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
  }, [client, job.id, reading.phase, broke]);

  usePrimary(reading.hasModel ? "Open in Chat" : null, () => go({ to: "run", jobId: job.id, stage: "chat" }));

  const req = (job.request || {}) as Record<string, unknown>;
  const name = runName(job);
  const receipt = docs?.receipt ?? null;
  const originalName = startingModel(job, jobs, receipt);
  const original = originalName ?? "the original";
  // A search's result is its own record: what it found, in the core's sentences (`plain`).
  const search = job.kind === "search" ? docs?.search ?? null : null;
  const found = Array.isArray(search?.plain) ? (search!.plain as string[]) : null;
  const problems = ((receipt ?? search)?.integrity_problems as string[] | undefined) ?? [];
  const unverified = reading.unverified || problems.length > 0;
  const held = (!unverified && receipt?.heldout ? receipt.heldout : null) as Record<string, unknown> | null;
  const counts = unverified ? null : reading.counts;
  const outcomes = (Array.isArray(held?.outcomes) ? held!.outcomes : null) as HeldOutcome[] | null;
  const shownExamples = (Array.isArray(held?.examples) ? held!.examples : []) as Shown[];
  const gate = (!unverified && receipt?.ship_gate ? receipt.ship_gate : null) as Record<string, unknown> | null;
  const training = (!unverified && receipt?.training ? receipt.training : null) as Record<string, unknown> | null;
  const source = typeof req.source_name === "string" ? req.source_name : typeof req.source_hub === "string" ? examplesName(req.source_hub) : null;
  const runs = job.project ? projectRuns(jobs, job.project) : [];
  const selfIndex = runs.findIndex((r) => r.id === job.id);
  const comparable = (r: JobSummary) => {
    const rr = readRun(r);
    return rr.ended === "completed" || rr.ended === "stopped";
  };
  const earlier = selfIndex > 0 && comparable(job) ? runs.slice(0, selfIndex).filter(comparable) : [];

  const check = useMemo(() => readAnswerCheck(held), [held]);
  const precision = useMemo(() => (unverified ? { precision: null, note: null } : judgedPrecisionNote(receipt, held)), [unverified, receipt, held]);
  const canary = useMemo(() => (unverified ? null : readCanary(receipt)), [unverified, receipt]);
  /** The run's answers failed their check: its counts are never called better here. */
  const answersBad = reading.outcome === "generation_warning";

  const items = useMemo(() => {
    // Each shown answer goes with the first scored example that asks the same, once: held-back rows
    // can repeat a question, and the answers are the record's first ones, in its order.
    const used = new Set<number>();
    const shown = (prompt: string) => {
      const i = shownExamples.findIndex((e, j) => !used.has(j) && e.prompt === prompt);
      if (i !== -1) used.add(i);
      return i;
    };
    const problem = (i: number): Problem | null => (i === -1 ? null : check?.perAnswer[i] ?? null);
    const rows: { prompt: string; expected: string | null; outcome: HeldOutcome["outcome"] | null; answers: Shown | null; problem: Problem | null }[] = outcomes
      ? outcomes.map((o) => {
          const i = shown(o.prompt);
          const answers = i === -1 ? null : shownExamples[i];
          return { prompt: o.prompt, expected: o.expected ?? answers?.reference ?? null, outcome: o.outcome, answers, problem: problem(i) };
        })
      : shownExamples.map((e, i) => ({ prompt: e.prompt, expected: e.reference ?? null, outcome: null, answers: e, problem: problem(i) }));
    return rows.map((r, i): ExampleItem & { outcome: HeldOutcome["outcome"] | null } => ({
      key: String(i),
      prompt: r.prompt,
      expected: r.expected,
      outcome: r.outcome,
      replies: r.answers ? { original: r.answers.original, trained: r.answers.trained } : null,
      // An answer with a problem is tagged with it, never with how the example scored.
      marks: r.problem
        ? [{ kind: "problem", word: PROBLEM_WORDS[r.problem].tag, tone: "warn" }]
        : r.outcome
          ? [{ kind: r.outcome, word: fitWord(r.outcome, reading.outcome), tone: answersBad ? "neutral" : r.outcome === "better" ? "good" : r.outcome === "worse" ? "bad" : "neutral" }]
          : [],
    }));
  }, [outcomes, shownExamples, check, reading.outcome, answersBad]);
  const filtered = filter === "all" || !outcomes ? items : items.filter((i) => i.outcome === filter);

  const remedies = useRunRemedies(job);
  const again = useTryAgain(job);

  const sub = [
    originalName,
    source,
    job.finished_at
      ? reading.stop
        ? `${reading.stop} · ended ${formatWhen(job.finished_at)}`
        : `${reading.ended ? ENDED_WORD[reading.ended] : "ended"} ${formatWhen(job.finished_at)}`
      : null,
    took(job.started_at, job.finished_at) ? `took ${took(job.started_at, job.finished_at)}` : null,
  ]
    .filter(Boolean)
    .join(" · ");

  const metric = typeof held?.metric === "string" ? held.metric : null;
  const metricWords = metric ? MEASURES[metric] : undefined;
  // The tests the verdict rests on (`narrate.heldout_outcome`): where the block has a Wilcoxon
  // test, its two tails and, from RANGE_FROM examples, the bootstrap range of the average change
  // (`stats.continuous_significant_*`); else the exact sign test on the counts, both ways
  // (`stats.significant_regression` and `significant_improvement`). The sign test's `p_value` is not
  // shown where the verdict did not use it.
  const wilcoxon = (held?.wilcoxon && typeof held.wilcoxon === "object" ? held.wilcoxon : null) as Record<string, unknown> | null;
  const tails: { worse: number | null; better: number | null; worseWords: string; betterWords: string } | null = !held
    ? null
    : wilcoxon
      ? {
          worse: typeof wilcoxon.p_regression === "number" ? wilcoxon.p_regression : null,
          better: typeof wilcoxon.p_improvement === "number" ? wilcoxon.p_improvement : null,
          worseWords: "how often a drop at least this large would appear if training had changed nothing",
          betterWords: "how often an improvement at least this large would appear if training had changed nothing",
        }
      : typeof held.better === "number" && typeof held.worse === "number"
        ? {
            worse: typeof held.p_value === "number" ? held.p_value : null,
            better: binomialTail(held.better, held.better + held.worse),
            worseWords: "how often at least this many examples would come out worse if training had changed nothing",
            betterWords: "how often at least this many examples would come out better if training had changed nothing",
          }
        : null;
  const range =
    wilcoxon && typeof held?.n === "number" && held.n >= RANGE_FROM && Array.isArray(held.bootstrap_ci) && held.bootstrap_ci.every((v) => typeof v === "number")
      ? (held.bootstrap_ci as [number, number])
      : null;
  const confidence = typeof held?.confidence === "number" ? `${Math.round(held.confidence * 100)}%` : null;
  const broken = typeof held?.non_finite_candidate === "number" ? held.non_finite_candidate : 0;
  const gatePlain = typeof docs?.gate_plain === "string" && docs.gate_plain ? docs.gate_plain : null;
  // How training went: what a person reads at a glance; every recorded field under Every Setting.
  const esMeanReward = training
    ? typeof training.final_reward_mean === "number"
      ? training.final_reward_mean
      : typeof training.reward_mean === "number"
        ? training.reward_mean
        : null
    : null;
  const esBestReward = training && typeof training.best_reward_mean === "number" ? training.best_reward_mean : null;
  const esEvalReward = training
    ? typeof training.best_eval_reward === "number"
      ? training.best_eval_reward
      : typeof training.eval_reward === "number"
        ? training.eval_reward
        : null
    : null;
  const zeroVarianceSteps = training
    ? typeof training.zero_variance_steps === "number"
      ? training.zero_variance_steps
      : typeof training.zero_var_skipped === "number"
        ? training.zero_var_skipped
        : null
    : null;
  const trainRuntimeS = training
    ? typeof training.train_runtime_s === "number"
      ? training.train_runtime_s
      : typeof training.elapsed_seconds === "number"
        ? training.elapsed_seconds
        : null
    : null;
  const trainingRows: [string, string][] = training
    ? (
        [
          [
            "Steps",
            typeof (training.steps_completed ?? training.max_steps ?? training.steps) === "number"
              ? String(training.steps_completed ?? training.max_steps ?? training.steps)
              : null,
          ],
          ["Training took", trainRuntimeS !== null ? formatDuration(trainRuntimeS) : null],
          [
            "Text it read",
            typeof training.tokens_seen === "number" && training.tokens_seen > 0
              ? `about ${plural(Math.max(1, Math.round(training.tokens_seen * 0.75)), "word")}`
              : null,
          ],
          ["Final mean reward", esMeanReward !== null ? formatNumber(esMeanReward) : null],
          ["Best mean reward", esBestReward !== null ? formatNumber(esBestReward) : null],
          ["Eval reward", esEvalReward !== null ? formatNumber(esEvalReward) : null],
          ["Total rollouts", typeof training.total_rollouts === "number" ? training.total_rollouts.toLocaleString() : null],
          ["Zero-variance skipped", zeroVarianceSteps !== null ? String(zeroVarianceSteps) : null],
          ["Learning rate", typeof training.learning_rate === "number" ? showValue(training.learning_rate) : null],
          ["Training engine", typeof training.training_engine === "string" ? productName(training.training_engine) : null],
        ] as [string, string | null][]
      ).filter((row): row is [string, string] => row[1] !== null && row[1] !== "")
    : [];
  const failedWords = answersBad && check ? failedSentence(check) : null;
  // The verdict's own headline: what its answers did where they failed their check, else the
  // verdict; a run stopped early says where it stopped in its own line below.
  const headline =
    reading.phase !== "ended"
      ? "The verdict comes when training ends"
      : unverified
        ? "Record does not verify"
        : failedWords
          ? capital(failedWords)
          : reading.stop && reading.outcome
            ? outcomeWords(reading.outcome).headline
            : reading.headline;
  const fitAlone = !unverified && counts && !check && metric ? FIT_ALONE[metric] : undefined;
  const showSeparateBehaviorCard = !unverified && reading.phase === "ended" && hasBehavioralVerdict(receipt);

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>
            {job.project} — {name}
          </h1>
          <p className="subline">{sub}</p>
        </div>
        <div className="head-actions">
          {reading.canResume && (
            <button type="button" className="btn" onClick={onResume}>
              Resume
            </button>
          )}
          {reading.phase === "ended" && ["train", "recipe"].includes(job.kind) && (
            <button type="button" className="btn" onClick={() => trainAgain(job)}>
              Train Again
            </button>
          )}
          {reading.hasModel && !unverified && (
            <button type="button" className="btn" onClick={() => go({ to: "run", jobId: job.id, stage: "export" })}>
              Export Model
            </button>
          )}
        </div>
      </header>

      <section className="verdict" aria-label={showSeparateBehaviorCard ? "Performance Verdict" : "Verdict"}>
        {showSeparateBehaviorCard && (
          <div className="panel-head" style={{ marginBottom: "8px" }}>
            <span className="badge badge-neutral">Performance Verdict</span>
            <span className="muted" style={{ fontSize: "0.85em" }}>
              Did task quality hold? Separate from target topic &amp; safety checks below.
            </span>
          </div>
        )}
        <div className="verdict-row">
          <VerdictIcon tone={unverified ? "bad" : reading.phase === "ended" ? reading.tone : "neutral"} />
          <h2 className="verdict-headline">{headline}</h2>
        </div>

        {reading.stop && !unverified && (
          <p className="verdict-prose">
            {capital(reading.stop)}: what it had learned by then was kept{held ? " and judged" : ""}.
          </p>
        )}

        {/* Why it ended, where the summary says more than the headline, and that it can go on. */}
        {(reading.reason || reading.canResume) && (
          <p className="verdict-prose">
            {[reading.reason, reading.canResume ? resumeWords(job, docs?.refusal, Boolean(docs?.refusal)) : null].filter(Boolean).join(" ")}
          </p>
        )}

        {reading.phase !== "ended" && (
          <p className="verdict-prose">
            <button type="button" className="link" onClick={() => go({ to: "run", jobId: job.id, stage: "training" })}>
              Watch it train
            </button>
          </p>
        )}

        {unverified && (
          <div className="verdict-prose">
            <p>This verdict cannot be checked against the files it was worked out from, so none of its figures are shown.</p>
            {problems.length > 0 && (
              <ul className="plain-list">
                {[...new Set(problems.map(problemWords))].map((p) => (
                  <li key={p}>{p}</li>
                ))}
              </ul>
            )}
          </div>
        )}

        {/* Answers that failed their check come first: they are why the figures below do not count as better. */}
        {!unverified && reading.phase === "ended" && answersBad && (
          <p className="verdict-prose">
            {check && failedWords
              ? `It was asked ${check.n} of the questions held back from training${originalSaid(check, check.failedOn, original)}. A model that answers like this is not an improvement, so do not use it yet.`
              : "Its answers to the questions held back from training failed the answer check, so this is not an improvement; do not use it yet. What the check found is under The numbers behind it."}
          </p>
        )}

        {!unverified && counts && (
          <>
            <p className="verdict-prose">
              {answersBad ? (
                fitDespite(metric, original, counts)
              ) : (
                <>
                  On {counts.n}
                  {counts.held_back && counts.held_back > counts.n ? ` of the ${counts.held_back}` : ""} examples held back from training, {name} was better than {original} on {counts.better}, the same on {counts.same} and worse on {counts.worse}.
                </>
              )}
              {check && !answersBad && ` ${answersLine(check, original)}`}
              {fitAlone && ` No answers were written or checked, so this result rests on fit alone: ${fitAlone}, not how well it answers questions.`}
            </p>
            <Tally better={counts.better} same={counts.same} worse={counts.worse} n={counts.n} outcome={reading.outcome} />
          </>
        )}

        {!unverified && found && (
          <div className="verdict-prose">
            {found.map((line) => (
              <p key={line}>{stripPaths(line)}</p>
            ))}
          </div>
        )}

        {!unverified && !search && !answersBad && reading.ended && ["completed", "stopped"].includes(reading.ended) && !counts && docs && (
          <p className="verdict-prose">{held ? "This record's counts are not listed." : "This run kept no verdict: nothing was held back to judge it on."}</p>
        )}

        {/* Why it could not start, or why it stopped, and what fixes it. */}
        {(reading.ended === "refused" || reading.ended === "failed") && docs?.refusal && (
          <Refusal record={docs.refusal} where={reading.ended === "refused" ? "start" : "stopped"} act={remedies} retry={again} />
        )}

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

        {!unverified && check && <AnswerTiles check={check} />}
        {!unverified && precision.note && <p className="verdict-prose muted">{precision.note}</p>}
        {!unverified && canary && (
          <div
            className={`banner ${canary.regressed ? "banner-bad" : canary.hasWarning ? "banner-warn" : canary.improved ? "banner-good" : "banner-note"}`}
            role={canary.regressed || canary.hasWarning ? "alert" : "status"}
          >
            <strong>
              {canary.regressed
                ? "General Skills Canary — Forgetting detected"
                : canary.hasWarning
                  ? "General Skills Canary — Drop detected"
                  : canary.improved
                    ? "General Skills Canary — Improved"
                    : "General Skills Canary"}
            </strong>
            {canary.countsText && <span> · {canary.countsText}</span>}
            {canary.detail && <p>{canary.detail}</p>}
          </div>
        )}
        {docsError && <p className="muted">{docsError}</p>}
      </section>

      {!unverified && reading.phase === "ended" && (
        <>
          <SafetyAuditCard receipt={receipt} />
          <ScienceAuditCard receipt={receipt} />
          <ModelDiffPanel job={job} hasModel={reading.hasModel} />
        </>
      )}

      {!unverified && items.length > 0 && (
        <ExampleList
          title="Held-Back Examples"
          remember={`verdict:${job.id}`}
          items={filtered}
          heads={{ original: originalName ? `The original · ${originalName}` : "The original", trained: `Your model · ${name}` }}
          action={reading.hasModel ? (it) => (
            <button type="button" className="btn btn-sm btn-quiet" onClick={() => onAskBoth(it.prompt)}>
              Ask Both in Chat
            </button>
          ) : undefined}
          empty={filter !== "all" ? `No example came out ${fitWord(filter, reading.outcome).toLowerCase()}.` : null}
          filter={
            outcomes && (
              <div className="seg" role="radiogroup" aria-label="Show">
                {(["all", "better", "same", "worse"] as const).map((f) => {
                  const n = f === "all" ? items.length : items.filter((i) => i.outcome === f).length;
                  return (
                    <button key={f} type="button" role="radio" aria-checked={filter === f} className={filter === f ? "is-active" : ""} onClick={() => setFilter(f)}>
                      {f === "all" ? "All" : fitWord(f, reading.outcome)} ({n})
                    </button>
                  );
                })}
              </div>
            )
          }
        />
      )}

      {!unverified && reading.phase === "ended" && (
        <div className="folds">
          {(held || gate) && (
            <details className="fold">
              <summary>
                <IconChevronRight size={13} className="fold-caret" />
                The numbers behind it
              </summary>
              <dl className="facts">
                {gate && typeof gate.status === "string" && (
                  <div className="facts-row">
                    <dt>Export check</dt>
                    <dd>
                      <span className={gate.blocks_export ? "tone-bad" : undefined}>
                        {gate.blocks_export ? GATE_WORDS.blocked : GATE_WORDS[gate.status] ?? words(gate.status)}
                      </span>
                      {gatePlain && <p className="facts-prose">{stripPaths(gatePlain)}</p>}
                    </dd>
                  </div>
                )}
                {counts && (
                  <div className="facts-row">
                    <dt>Counted</dt>
                    <dd>{countsSentence(counts, reading.outcome)}</dd>
                  </div>
                )}
                {metric && (
                  <div className="facts-row">
                    <dt>Measured by</dt>
                    <dd>{metricWords ? `${metricWords.name} (${metricWords.lowerBetter ? "lower is better" : "higher is better"})` : words(metric)}</dd>
                  </div>
                )}
                {typeof held?.mean_original === "number" && typeof held?.mean_trained === "number" && (
                  <div className="facts-row">
                    <dt>Average</dt>
                    <dd>
                      {formatNumber(held.mean_original)} for the original, {formatNumber(held.mean_trained)} for yours
                    </dd>
                  </div>
                )}
                {typeof held?.mean_raw_delta === "number" && typeof held?.mean_delta === "number" && (
                  <div className="facts-row">
                    <dt>Average change</dt>
                    <dd>
                      {/* mean_raw_delta: yours minus the original, in the measure's units; mean_delta: the same change, positive when better. */}
                      {held.mean_raw_delta > 0 ? "+" : ""}
                      {formatNumber(held.mean_raw_delta)} ({held.mean_delta > 0 ? "better" : held.mean_delta < 0 ? "worse" : "no change"} on average)
                    </dd>
                  </div>
                )}
                {tails && tails.worse !== null && (
                  <div className="facts-row">
                    <dt>Worse by chance</dt>
                    <dd>
                      p = {formatNumber(tails.worse)}: {tails.worseWords}
                    </dd>
                  </div>
                )}
                {tails && tails.better !== null && (
                  <div className="facts-row">
                    <dt>Better by chance</dt>
                    <dd>
                      p = {formatNumber(tails.better)}: {tails.betterWords}
                    </dd>
                  </div>
                )}
                {range && (
                  <div className="facts-row">
                    <dt>Likely range of the change</dt>
                    <dd>
                      {rangeWords(range[0], range[1])}
                      {confidence ? ` (${confidence} of resamplings of these examples fall in this range)` : ""}
                    </dd>
                  </div>
                )}
                {broken > 0 && (
                  <div className="facts-row">
                    <dt>Scores that broke</dt>
                    <dd>{plural(broken, "of its scores was not a number", "of its scores were not numbers")}, which counts as worse</dd>
                  </div>
                )}
                {precision.precision && (
                  <div className="facts-row">
                    <dt>Judged precision</dt>
                    <dd>{precision.precision}</dd>
                  </div>
                )}
                {canary && (canary.countsText || canary.detail) && (
                  <div className="facts-row">
                    <dt>General skills canary</dt>
                    <dd>
                      <span className={canary.regressed ? "tone-bad" : canary.hasWarning ? "tone-warn" : undefined}>
                        {canary.countsText ?? canary.detail}
                      </span>
                      {canary.categories.length > 0 && (
                        <p className="facts-prose">
                          {canary.categories
                            .map(([cat, d]) => `${words(cat)}: ${d >= 0 ? "+" : ""}${(d * 100).toFixed(1)}%`)
                            .join(" · ")}
                        </p>
                      )}
                    </dd>
                  </div>
                )}
                {everySetting &&
                  held &&
                  Object.entries(held)
                    .filter(([k, v]) => !["examples", "outcomes", "generation_sanity"].includes(k) && (typeof v !== "object" || v === null))
                    .map(([k, v]) => (
                      <div key={k} className="facts-row">
                        <dt className="mono">{k}</dt>
                        <dd className="mono">{showValue(v)}</dd>
                      </div>
                    ))}
              </dl>
            </details>
          )}
          {training && (trainingRows.length > 0 || everySetting) && (
            <details className="fold">
              <summary>
                <IconChevronRight size={13} className="fold-caret" />
                How training went
              </summary>
              <dl className="facts">
                {trainingRows.map(([label, value]) => (
                  <div key={label} className="facts-row">
                    <dt>{label}</dt>
                    <dd>{value}</dd>
                  </div>
                ))}
                {everySetting &&
                  Object.entries(training)
                    .filter(([, v]) => v !== null)
                    .map(([k, v]) => (
                      <div key={k} className="facts-row">
                        <dt className="mono">{k}</dt>
                        <dd className="mono">{showValue(v)}</dd>
                      </div>
                    ))}
              </dl>
            </details>
          )}
          {receipt && <WholeReport jobId={job.id} />}
        </div>
      )}

      {reading.phase === "ended" && (
        <div className="view-foot">
          {reading.hasModel && (
            <button type="button" className="btn" onClick={() => go({ to: "setup", project: job.project ?? null, kind: "eval", from: job.id })}>
              Judge on Another Test…
            </button>
          )}
          {earlier.length > 0 && (
            <button type="button" className="btn" onClick={() => go({ to: "compare", project: job.project!, ids: [earlier[earlier.length - 1].id, job.id] })}>
              Compare with {runName(earlier[earlier.length - 1])}
            </button>
          )}
        </div>
      )}
    </div>
  );
}

function WholeReport({ jobId }: { jobId: string }) {
  const { client } = useApp();
  const [open, setOpen] = useState(false);
  const [lines, setLines] = useState<string[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!open || lines) return;
    client.jobExplain(jobId).then(
      (r) => setLines(r.lines),
      (err) => setError(errorText(err)),
    );
  }, [client, jobId, open, lines]);
  return (
    <details className="fold" onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
      <summary>
        <IconChevronRight size={13} className="fold-caret" />
        The whole report
      </summary>
      {error ? (
        <p className="muted">{error}</p>
      ) : lines ? (
        <div>
          <div className="report-head">
            <CopyButton text={lines.join("\n")} className="btn btn-sm" />
          </div>
          <Capped lines={24} more="Show full report">
            <pre className="report-text">{lines.join("\n")}</pre>
          </Capped>
        </div>
      ) : (
        <p className="muted">Reading…</p>
      )}
    </details>
  );
}

/** The server's integrity problems (file: recorded sha256:…, found sha256:…) in plain words; anything else as written. */
function problemWords(p: string): string {
  if (/^audit row \d+/.test(p)) return "The training log does not match what was recorded.";
  const m = /^(.+?): (recorded sha256:\S+, found sha256:\S+|missing|unreadable \((.*)\))$/.exec(p);
  if (!m) return stripPaths(p);
  const file = m[1].split(/[\\/]/).pop() || m[1];
  if (m[2] === "missing") return `${file} is missing.`;
  if (m[3] !== undefined) return `${file} cannot be read (${stripPaths(m[3])}).`;
  return `${file} has changed since the verdict was written.`;
}

/** The model a run started from, by name: its request's, else its record's (`run.model`: for a
 * judging, the model it was judged against), else, for a resumed run, the run it carried on. */
function startingModel(job: JobSummary, jobs: JobSummary[], receipt: Record<string, unknown> | null): string | null {
  const run = receipt?.run as Record<string, unknown> | undefined;
  if (typeof job.request?.model === "string") return modelShort(job.request.model);
  if (typeof run?.model === "string" && run.model) return modelShort(run.model);
  const seen = new Set<string>([job.id]);
  for (let j: JobSummary | undefined = job; j && j.kind === "resume"; ) {
    const from: unknown = j.request?.job;
    j = typeof from === "string" && !seen.has(from) ? jobs.find((x) => x.id === from) : undefined;
    if (!j) break;
    seen.add(j.id);
    if (typeof j.request?.model === "string") return modelShort(j.request.model);
  }
  return null;
}
