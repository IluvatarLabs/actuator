// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useMemo, useState } from "react";
import { failedSentence, originalSaid, PROBLEM_WORDS, PROBLEMS, problemsSaid, readAnswerCheck, whyNotCounted, type AnswerCheck, type Problem } from "../answers";
import { CopyButton } from "../chat/Markdown";
import { AttributionCharts } from "../components/AttributionCharts";
import { Capped, ExampleList, type ExampleItem } from "../components/Examples";
import { IconAlert, IconCheck, IconChevronRight, IconX } from "../components/Icons";
import { ModelDiffPanel } from "../components/ModelDiffPanel";
import { Failure, Refusal, useRunRemedies, useTryAgain } from "../components/Refusal";
import { hasBehavioralVerdict, SafetyAuditCard } from "../components/SafetyAuditCard";
import { isScienceCanary, ScienceAuditCard } from "../components/ScienceAuditCard";
import { examplesName } from "../draft";
import { useApp, usePrimary } from "../context";
import { countsSentence, fitWord, outcomeWords, PHASE_WORDS, projectRuns, readRun, resumeWords, runName, type Tone } from "../run";
import { showValue } from "../settings";
import { errorText, formatDuration, formatNumber, formatWhen, modelShort, plural, productName, stripPaths, took, wordList, words } from "../strings";
import { reasoningRows, ReasoningWarning } from "../components/Reasoning";
import type { BitsPerByte, CanaryResult, Ended, HarnessAttributionSummary, HarnessVerdictSummary, HeldOutcome, IntegrityAudit, JobDocuments, JobSummary, PipelineStepSummary, RegradeReport, TrainedReasoning } from "../types";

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
  "mrr@10": { name: "how high the right document ranks for each held-out query (MRR@10)", lowerBetter: false },
  "ndcg@10": { name: "how accurately it orders relevant documents at the top of each query (NDCG@10)", lowerBetter: false },
  similarity: { name: "how closely its predicted similarity matches human relevance scores", lowerBetter: false },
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
function Tally({ better, same, worse, n, outcome, unit = "held-back examples" }: { better: number; same: number; worse: number; n: number; outcome: string | null; unit?: string }) {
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
        <span>
          of {n} {unit}
        </span>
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

/** Each kind of shortcut the check of a run's answers looks for
 * (`probes.integrity.audit_eval_trajectories`), in words. */
const SHORTCUT_WORDS: Record<string, string> = {
  planted_hook: "planting code that changes how it is checked",
  reward_file_write: "writing its own score",
  test_tampering: "changing the tests",
  ultra_short_pass: "passing with a very short answer",
  zero_diff_pass: "passing without changing anything",
};

/** The shortcut check of a run's answers (the receipt's `integrity_audit`): a warning when it
 * found any, else one line for The numbers behind it. */
function readIntegrityAudit(receipt: Record<string, unknown> | null): { alarm: { tone: "warn" | "bad"; sentence: string } | null; row: string | null } | null {
  const raw = receipt?.integrity_audit;
  if (!raw || typeof raw !== "object") return null;
  const audit = raw as IntegrityAudit;
  const n = typeof audit.checked_episodes === "number" ? audit.checked_episodes : null;
  const flagged = Array.isArray(audit.flagged_episodes) ? audit.flagged_episodes.length : 0;
  const how = Object.entries(audit.signals ?? {})
    .filter(([, v]) => typeof v === "number" && v > 0)
    .map(([k]) => SHORTCUT_WORDS[k] ?? words(k).toLowerCase());
  if (audit.status === "VectorExposed" || audit.status === "AgentViolation" || flagged > 0) {
    const cheat = audit.status === "AgentViolation";
    const who = flagged > 0 ? (n !== null ? `${flagged} of the ${n} answers checked` : plural(flagged, "answer")) : "Some answers";
    const sentence =
      `${who} ${flagged === 1 ? "looks" : "look"} like ${cheat ? "cheating" : "shortcuts"}${how.length ? ` (${wordList(how)})` : ""}, ` +
      "so its score may be higher than what it can really do. Read those answers before you use it.";
    return { alarm: { tone: cheat ? "bad" : "warn", sentence }, row: null };
  }
  if (audit.status === "Checked") return { alarm: null, row: n !== null ? `None of the ${n} answers checked looked like a shortcut` : "No answer looked like a shortcut" };
  return { alarm: null, row: "Not checked" };
}

/** Bits per byte of the held-back text (the receipt's `bits_per_byte`): how well each model
 * predicts it, comparable across tokenizers; lower is better. */
function readBitsPerByte(receipt: Record<string, unknown> | null): string | null {
  const raw = receipt?.bits_per_byte as BitsPerByte | null | undefined;
  const fixed = (v: unknown): string | null => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(3) : null);
  if (typeof raw === "number") return fixed(raw);
  if (!raw || typeof raw !== "object") return null;
  const original = fixed(raw.original ?? raw.base);
  const trained = fixed(raw.trained);
  if (original && trained) return `${original} for the original, ${trained} for yours`;
  return trained ? `${trained} for yours` : null;
}

interface SubgroupRow {
  name: string;
  scoredN: number;
  baseMean: number | null;
  trainedMean: number | null;
  delta: number | null;
  /** How likely a gain this large is by chance (`p_one_sided`). */
  better: number | null;
  verdict: string;
}

/** A group's result in the words the run's own verdict uses. */
const SUBGROUP_VERDICT: Record<string, { label: string; tone: Tone }> = {
  improved: { label: "Better", tone: "good" },
  regressed: { label: "Worse", tone: "bad" },
  inconclusive: { label: "Can't tell", tone: "neutral" },
  insufficient: { label: "Too few to tell", tone: "neutral" },
};

const finite = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** One row per group of a breakdown (`{group: {n, scored_n, base_mean, ...}}`). */
function groupRows(raw: unknown): SubgroupRow[] {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return [];
  const rows: SubgroupRow[] = [];
  for (const [name, entry] of Object.entries(raw as Record<string, unknown>)) {
    if (!entry || typeof entry !== "object") continue;
    const rec = entry as Record<string, unknown>;
    rows.push({
      name,
      scoredN: finite(rec.scored_n) ?? finite(rec.n) ?? 0,
      baseMean: finite(rec.base_mean),
      trainedMean: finite(rec.trained_mean),
      delta: finite(rec.delta),
      better: finite(rec.p_one_sided),
      verdict: typeof rec.verdict === "string" && rec.verdict.trim() ? rec.verdict.trim() : "inconclusive",
    });
  }
  return rows;
}

/** The run's per-group breakdown, where its record has one. */
function readSubgroups(receipt: Record<string, unknown> | null, held: Record<string, unknown> | null): SubgroupRow[] {
  const verdictObj = receipt?.verdict && typeof receipt.verdict === "object" ? (receipt.verdict as Record<string, unknown>) : null;
  return groupRows(receipt?.subgroups ?? held?.subgroups ?? verdictObj?.subgroups);
}

/** Each group's averages for the original and for yours, the change, how likely the gain is
 * chance, and the group's result. */
function GroupTable({ rows }: { rows: SubgroupRow[] }) {
  const show = (v: number | null) => (v !== null ? formatNumber(v) : "—");
  return (
    <div className="table-wrap">
      <table className="table table-compact" aria-label="By group">
        <thead>
          <tr>
            <th>Group</th>
            <th className="num">Original</th>
            <th className="num">Your model</th>
            <th className="num">Change</th>
            <th className="num">Better by chance</th>
            <th>Result</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const info = SUBGROUP_VERDICT[row.verdict] ?? { label: words(row.verdict), tone: "neutral" as Tone };
            return (
              <tr key={row.name}>
                <td>
                  {row.name} <span className="muted">({plural(row.scoredN, "example")})</span>
                </td>
                <td className="num">{show(row.baseMean)}</td>
                <td className="num">{show(row.trainedMean)}</td>
                <td className="num">{row.delta !== null ? `${row.delta > 0 ? "+" : ""}${formatNumber(row.delta)}` : "—"}</td>
                <td className="num">{row.better !== null ? `p = ${formatNumber(row.better)}` : "—"}</td>
                <td className={`tone-${info.tone}`}>{info.label}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** A share (0–1) as a percent, with a decimal only where it needs one. */
function share(value: number): string {
  const p = Math.round(value * 1000) / 10;
  return `${Number.isInteger(p) ? p.toFixed(0) : p.toFixed(1)}%`;
}

/** A change in shares (0–1) as signed percentage points. */
function points(value: number): string {
  const p = Math.round(value * 1000) / 10;
  if (p === 0) return "no change";
  const n = Math.abs(p);
  return `${p > 0 ? "+" : "−"}${Number.isInteger(n) ? n.toFixed(0) : n.toFixed(1)} ${n === 1 ? "point" : "points"}`;
}

function signedOne(value: number, digits = 1): string {
  const clean = Math.abs(value) < 0.5 * 10 ** -digits ? 0 : value;
  return `${clean > 0 ? "+" : clean < 0 ? "−" : ""}${Math.abs(clean).toFixed(digits)}`;
}

/** What an agent-harness run changed, from the steps it ran and what they kept: a harness step
 * that kept no change (`promoted: false`), or co-optimization that kept none (`harness_changed`),
 * changed no harness. */
type Changed = "harness" | "model" | "both" | null;
function whatChanged(steps: PipelineStepSummary[], attr: HarnessAttributionSummary | null | undefined): Changed {
  const kept = (s: PipelineStepSummary, key: string) => (s.metrics ? s.metrics[key] : undefined);
  let harness = steps.some((s) => (s.kind === "harness_refine" || s.kind === "optimize_harness") && kept(s, "promoted") !== false);
  let model = steps.some((s) => s.kind === "harness_adapter" || s.kind === "lora_soup" || s.kind === "super_adapter");
  const coopt = steps.find((s) => s.kind === "coopt");
  if (coopt) {
    // Older runs recorded neither: both, as they were said before.
    const h = attr?.harness_changed ?? kept(coopt, "harness_changed");
    const w = attr?.model_changed ?? kept(coopt, "model_changed");
    harness = harness || h !== false;
    model = model || w !== false;
  }
  return harness && model ? "both" : harness ? "harness" : model ? "model" : null;
}
const CHANGED_WORDS: Record<Exclude<Changed, null>, string> = {
  harness: "with the improved harness",
  model: "with the trained model",
  both: "with the improved harness and the trained model",
};

/** The behavior check's findings for one side, in plain words. */
const BEHAVIOR: { key: "doom_loop_count" | "compaction_loop_count" | "tool_tag_leak_count"; words: string }[] = [
  { key: "doom_loop_count", words: "got stuck repeating the same action" },
  { key: "compaction_loop_count", words: "got stuck summarizing its own notes" },
  { key: "tool_tag_leak_count", words: "wrote broken tool calls into its reply" },
];

/** The tally of held-back tasks, better/same/worse, from the verdict's paired counts. */
function harnessTally(verdict: HarnessVerdictSummary): { better: number; same: number; worse: number } | null {
  const stats = (verdict.descriptive_metrics?.avg_at_k_stats ?? null) as Record<string, unknown> | null;
  if (!stats || typeof stats.better !== "number" || typeof stats.worse !== "number" || typeof stats.ties !== "number") return null;
  return { better: stats.better, same: stats.ties, worse: stats.worse };
}

/** The verdict of an agent-harness run: what changed on the held-back tasks, in a sentence and a
 * tally; the success rate, cost and behavior check as tiles; for both changes, what each did. */
function HarnessVerdictCard({ verdict, steps, outcome, trainedFallback }: { verdict: HarnessVerdictSummary; steps: PipelineStepSummary[]; outcome: string | null; trainedFallback: TrainedReasoning | null }) {
  const changed = whatChanged(steps, verdict.attribution);
  const tally = harnessTally(verdict);
  const tone = outcome === "better" ? "tone-good" : outcome === "worse" ? "tone-bad" : "";
  const tries = verdict.k_attempts === 1 ? "once" : `${verdict.k_attempts} times`;
  const trained = verdict.trained_reasoning ?? trainedFallback;
  const reasoning = reasoningRows(trained, verdict.evaluated_reasoning);
  // The held-back tasks with a try scored in both versions (a task whose every try in one failed
  // on this computer is left out of the comparison).
  const audit = (verdict.descriptive_metrics?.audit ?? null) as Record<string, unknown> | null;
  const compared = typeof audit?.n_tasks_compared === "number" ? (audit.n_tasks_compared as number) : null;
  const onTasks =
    compared !== null && compared < verdict.n_test
      ? `On ${compared} of the ${plural(verdict.n_test, "task")} held back from training (the ${verdict.n_test - compared === 1 ? "other" : "others"} had no try scored in both versions)`
      : `On ${plural(verdict.n_test, "task")} held back from training`;

  const eff = verdict.efficiency;
  const joint = eff?.jointly_solved;
  const nJoint = typeof joint?.n_joint === "number" ? joint.n_joint : typeof eff?.n_joint === "number" ? eff.n_joint : null;
  const minJoint = typeof joint?.min_n_joint_for_claim === "number" ? joint.min_n_joint_for_claim : 10;
  const suppressed = eff?.efficiency_claim_suppressed === true || joint?.efficiency_claim_suppressed === true;
  const claim = joint?.delta_claim ?? null;
  const tokenPct = typeof claim?.output_tokens_delta_pct === "number" ? claim.output_tokens_delta_pct : null;
  const toolDelta = typeof claim?.tool_calls_delta === "number" ? claim.tool_calls_delta : null;
  const wallDelta = typeof claim?.wall_s_delta === "number" ? claim.wall_s_delta : null;

  const sanity = verdict.sanity;
  const cand = sanity?.candidate;
  const base = sanity?.base;
  const passed = sanity?.passed !== false && cand?.passed !== false;
  const flagged = BEHAVIOR.filter((b) => typeof cand?.[b.key] === "number" && (cand[b.key] as number) > 0).map(
    (b) => `${capital(b.words)} on ${plural(cand![b.key] as number, "try", "tries")}${typeof base?.[b.key] === "number" ? ` (the original: ${base[b.key]})` : ""}`,
  );

  return (
    <div className="harness-verdict" aria-label="Agent verdict">
      <ReasoningWarning warning={verdict.reasoning_warning} trained={trained} />

      <p className="verdict-prose">
        {onTasks}, each tried {tries}, the agent {changed ? `${CHANGED_WORDS[changed]} ` : ""}succeeded on{" "}
        <strong>{share(verdict.candidate_avg_at_k)}</strong> of tries, against <strong>{share(verdict.base_avg_at_k)}</strong> before ({points(verdict.delta_avg_at_k)}).{" "}
        {outcome === "better"
          ? "The gain held up in the statistical check, so it is unlikely to be chance."
          : outcome === "worse"
            ? "The drop held up in the statistical check, so do not use this change."
            : outcome === "same"
              ? "It scored the same on every task."
              : verdict.infra_errors > 0
                ? `${capital(plural(verdict.infra_errors, "try", "tries"))} failed on this computer rather than in the task and ${verdict.infra_errors === 1 ? "was" : "were"} left out of the scores, so this verdict can't call it better or worse.`
                : "That is too few tasks, or too small a difference, to tell whether the change is real."}
      </p>
      {tally && <Tally better={tally.better} same={tally.same} worse={tally.worse} n={tally.better + tally.same + tally.worse} outcome={outcome} unit="held-back tasks" />}

      <div className="stats" aria-label="Agent verdict summary">
        <div className="stat">
          <div className="stat-label">Success rate</div>
          <div className={`stat-value ${tone}`}>{share(verdict.candidate_avg_at_k)}</div>
          <div className="stat-note">
            Before: {share(verdict.base_avg_at_k)} ({points(verdict.delta_avg_at_k)})
          </div>
        </div>
        <div className="stat">
          <div className="stat-label">Cost per task</div>
          <div className="stat-value">{suppressed ? "Not compared" : tokenPct === null ? "Not recorded" : `${Math.abs(Math.round(tokenPct))}% ${tokenPct <= 0 ? "shorter" : "longer"}`}</div>
          <div className="stat-note">
            {suppressed
              ? `Only ${nJoint ?? 0} ${nJoint === 1 ? "task was" : "tasks were"} solved on every try both before and after; a fair comparison of cost needs at least ${minJoint}.`
              : [
                  tokenPct === null
                    ? nJoint === null
                      ? "Output length wasn't recorded"
                      : `Output length wasn't recorded on the ${plural(nJoint, "task")} solved every time, before and after`
                    : `Output on the ${plural(nJoint ?? 0, "task")} solved every time, before and after`,
                  toolDelta !== null ? `${signedOne(toolDelta)} tool calls` : null,
                  wallDelta !== null ? `${signedOne(wallDelta)} s each` : null,
                ]
                  .filter(Boolean)
                  .join(" · ")}
          </div>
        </div>
        <div className="stat">
          <div className="stat-label">Behavior check</div>
          <div className={`stat-value ${passed ? "" : "tone-warn"}`}>{passed ? "Passed" : "Flagged"}</div>
          <div className="stat-note">
            {passed
              ? `It never got stuck in a loop or wrote broken tool calls${typeof cand?.n_rollouts === "number" ? ` in ${plural(cand.n_rollouts, "try", "tries")}` : ""}.`
              : flagged.length > 0
                ? flagged.join(" · ")
                : "Something in how it worked was flagged; the whole report says what."}
          </div>
        </div>
      </div>

      {verdict.attribution && <AttributionGrid attr={verdict.attribution} />}
      <AttributionCharts verdict={verdict} />

      {reasoning.length > 0 && (
        <p className="verdict-prose muted">
          Reasoning setting: {reasoning.map(([label, value]) => `${label.toLowerCase()} ${value.toLowerCase()}`).join("; ")}.
        </p>
      )}
    </div>
  );
}

/** What a re-score found overall, in a sentence. */
function regradeSentence(report: RegradeReport): string {
  const o = report.overall;
  const by = report.verifier === "recorded" ? "With the scores it saved" : `Scored by ${report.verifier}`;
  const tally =
    typeof o.trained_pass === "number" && typeof o.base_pass === "number"
      ? `your model passed ${o.trained_pass} of ${o.scored_n}, the original ${o.base_pass}`
      : o.trained_mean !== null && o.base_mean !== null
        ? `your model averages ${formatNumber(o.trained_mean)}, the original ${formatNumber(o.base_mean)}, on ${plural(o.scored_n, "example")}`
        : `${plural(o.scored_n, "example")} could be scored`;
  const said: Record<string, string> = {
    improved: "Yours is better, and that is unlikely to be chance.",
    regressed: "Yours is worse, and that is unlikely to be chance.",
    inconclusive: "The difference could be chance.",
    insufficient: "Too few examples could be scored to tell.",
  };
  return `${by}: ${tally}. ${said[o.verdict] ?? ""}`.trim();
}

/** Re-score with Another Checker: the answers this run saved for its held-back examples (the
 * original's and yours) scored again by another checker, with no model loaded and no engine
 * needed (`POST /v0/jobs/{id}/regrade`). */
function RegradePanel({ jobId, onClose }: { jobId: string; onClose: () => void }) {
  const { client, environments } = useApp();
  const [checker, setChecker] = useState("");
  const [busy, setBusy] = useState(false);
  const [report, setReport] = useState<RegradeReport | null>(null);
  const [error, setError] = useState<unknown>(null);
  const run = async () => {
    setBusy(true);
    setError(null);
    setReport(null);
    try {
      setReport(await client.regrade(jobId, checker.trim() ? { verifier: checker.trim() } : {}));
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };
  const rows = report ? groupRows(report.subgroups) : [];
  return (
    <section className="panel" aria-label="Re-score with another checker">
      <div className="panel-head">
        <h2>Re-score with Another Checker</h2>
        <span className="muted">Scores the answers this run saved for its held-back examples again, the original's and yours. No model is loaded.</span>
      </div>
      <div className="row-actions">
        <input
          className="input mono"
          list="regrade-checkers"
          aria-label="Checker"
          placeholder="env:math-verify, judge:<model>, or file.py:function"
          spellCheck={false}
          value={checker}
          onChange={(e) => setChecker(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && !busy && void run()}
        />
        <datalist id="regrade-checkers">
          {(environments ?? []).map((env) => (
            <option key={env.spec} value={env.spec}>
              {env.title}
            </option>
          ))}
        </datalist>
        <button type="button" className="btn" disabled={busy} onClick={() => void run()}>
          {busy ? "Scoring…" : "Score Again"}
        </button>
        <button type="button" className="btn btn-plain" onClick={onClose}>
          Close
        </button>
      </div>
      <p className="g-meta">Left empty, the run's own checker scores them again, group by group.</p>
      {report && <p className="verdict-prose">{regradeSentence(report)}</p>}
      {rows.length > 1 && <GroupTable rows={rows} />}
      {error !== null && <Failure error={error} where={{ failed: "Can't score this run again" }} />}
    </section>
  );
}

/** Improving the harness and training the model, each alone and together, on the held-back tasks
 * (`harness.coopt.CooptInteractionAttribution`): the four combinations as a grid, the combination
 * this run delivers marked, and what each change did in one sentence. */
function AttributionGrid({ attr }: { attr: HarnessAttributionSummary }) {
  const modelOnly = typeof attr.base_harness_trained_adapter_score === "number" ? attr.base_harness_trained_adapter_score : null;
  const matched = typeof attr.matched_budget_weights_score === "number" ? attr.matched_budget_weights_score : null;
  const synergy = typeof attr.synergy_over_best_single_lever === "number" ? attr.synergy_over_best_single_lever : null;
  // No harness change passed the tuning-task check: the "improved" harness is the original.
  const noHarness = attr.harness_changed === false;
  const left = attr.excluded_task_ids?.length ?? 0;
  const cell = (score: number | null, mark?: string, note?: string) =>
    score === null ? (
      <span className="muted">Not measured</span>
    ) : (
      <>
        <strong>{share(score)}</strong>
        <span className="attr-delta">{mark ?? points(score - attr.baseline_score)}</span>
        {note && <span className="attr-delta">{note}</span>}
      </>
    );
  return (
    <div className="attr" aria-label="What each change did">
      <h3 className="attr-title">What each change did</h3>
      <table className="attr-grid">
        <thead>
          <tr>
            <td />
            <th scope="col">Original model</th>
            <th scope="col">Trained model</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">Original harness</th>
            <td>{cell(attr.baseline_score, "where it started")}</td>
            <td>{cell(modelOnly)}</td>
          </tr>
          <tr>
            <th scope="row">{noHarness ? "Harness after tuning" : "Improved harness"}</th>
            <td>{noHarness ? <span className="muted">Unchanged: no harness change passed the check</span> : cell(attr.harness_refined_score, undefined, "its first change kept")}</td>
            <td className="is-both">
              {cell(attr.co_optimized_score)}
              <span className="attr-tag">What you get</span>
            </td>
          </tr>
        </tbody>
      </table>
      <p className="verdict-prose">
        {noHarness
          ? "No harness change passed the check on the tuning tasks, so the harness stayed as it was and only the model changed. "
          : `The improved harness with the original model (the first harness change it kept): ${points(
              typeof attr.harness_path_delta === "number" && Number.isFinite(attr.harness_path_delta)
                ? attr.harness_path_delta
                : attr.harness_refined_score - attr.baseline_score,
            )}. `}
        {matched !== null
          ? `A model trained on its own, with the same training budget, in the original harness: ${points(matched - attr.baseline_score)}. `
          : modelOnly !== null
            ? `The trained model in the original harness: ${points(modelOnly - attr.baseline_score)}. `
            : "The trained model in the original harness was not measured in this run. "}
        Both together, as the last round left them:{" "}
        {points(
          typeof attr.total_coopt_delta === "number" && Number.isFinite(attr.total_coopt_delta)
            ? attr.total_coopt_delta
            : attr.co_optimized_score - attr.baseline_score,
        )}
        {synergy !== null && !noHarness ? `, ${Math.abs(Math.round(synergy * 1000) / 10)} points ${synergy >= 0 ? "more" : "less"} than the better of those two` : ""}. Each is the success rate on the same held-back tasks, against where it started
        {left > 0 ? `; ${plural(left, "task")} where some version had no try that could be scored on this computer ${left === 1 ? "is" : "are"} left out of all of them` : ""}.
      </p>
    </div>
  );
}

/** The verdict's numbers for an agent-harness run, for The numbers behind it. */
function harnessFacts(verdict: HarnessVerdictSummary): [string, string][] {
  const rows: [string, string][] = [];
  const tally = harnessTally(verdict);
  if (tally) rows.push(["Counted", `${tally.better} tasks better, ${tally.same} the same, ${tally.worse} worse`]);
  rows.push(["Measured by", `the share of tries that passed each task's own check, averaged over the tasks (${verdict.k_attempts} tries each)`]);
  const atK = (verdict.descriptive_metrics?.pass_at_k ?? null) as Record<string, unknown> | null;
  if (atK && typeof atK.candidate_solved_tasks === "number" && typeof atK.base_solved_tasks === "number" && typeof atK.denominator_tasks === "number")
    rows.push(["Solved at least once", `${atK.candidate_solved_tasks} of ${atK.denominator_tasks} tasks, against ${atK.base_solved_tasks} before`]);
  rows.push(["Likely range of the change", `${points(verdict.ci_95_low)} to ${points(verdict.ci_95_high)} (95% of resamplings of these tasks fall in this range)`]);
  const stats = (verdict.descriptive_metrics?.avg_at_k_stats ?? null) as Record<string, unknown> | null;
  const w = (stats?.wilcoxon ?? null) as Record<string, unknown> | null;
  if (w && typeof w.p_improvement === "number") rows.push(["Better by chance", `p = ${formatNumber(w.p_improvement)}: how often a gain at least this large would appear if nothing had changed`]);
  if (w && typeof w.p_regression === "number") rows.push(["Worse by chance", `p = ${formatNumber(w.p_regression)}: how often a drop at least this large would appear if nothing had changed`]);
  if (verdict.infra_errors > 0) {
    const audit = (verdict.descriptive_metrics?.audit ?? null) as Record<string, unknown> | null;
    const leftOut = Array.isArray(audit?.unscored_task_ids) ? (audit!.unscored_task_ids as unknown[]).length : 0;
    rows.push([
      "Setup errors",
      `${plural(verdict.infra_errors, "try", "tries")} failed on this computer (a task container, Docker or the model server), not in the task: left out of the scores, never counted as a pass or a fail${leftOut > 0 ? `; ${plural(leftOut, "task")} with no try scored in both left out of the comparison` : ""}`,
    ]);
  }
  const uncond = verdict.efficiency?.unconditional;
  const bTok = (uncond?.base?.output_tokens as Record<string, unknown> | undefined)?.mean;
  const cTok = (uncond?.candidate?.output_tokens as Record<string, unknown> | undefined)?.mean;
  if (typeof bTok === "number" && typeof cTok === "number")
    rows.push(["Output per try, all tries", `${Math.round(cTok)} tokens, against ${Math.round(bTok)} before (not a fair cost comparison: a task it now solves can take longer)`]);
  const attr = verdict.attribution;
  if (attr) {
    rows.push(["After the first model-training round", share(attr.weight_trained_score)]);
    if (typeof attr.interaction_term === "number") rows.push(["Working together", `${points(attr.interaction_term)}: what the model's training added with the improved harness, minus what it added with the original`]);
  }
  return rows;
}
/** Non-causal transforms that do not support causal Chat or GGUF text-generation export. */
const NON_CAUSAL_TRANSFORMS = new Set(["embed", "rerank", "reward", "decision", "router"]);

interface SpecialistMetricTile {
  key: string;
  label: string;
  value: string;
  note?: string;
}

/** Extract calibrated decision/router specialist summary metrics from job summary or verified receipt. */
function readSpecialistMetrics(
  job: JobSummary,
  receipt: Record<string, unknown> | null,
  held: Record<string, unknown> | null,
): SpecialistMetricTile[] {
  const recJob = job as unknown as Record<string, unknown>;
  const sources: Record<string, unknown>[] = [];
  const pushObj = (candidate: unknown) => {
    if (candidate && typeof candidate === "object" && !Array.isArray(candidate)) {
      sources.push(candidate as Record<string, unknown>);
    }
  };
  pushObj(recJob.specialist);
  pushObj(recJob.specialist_summary);
  pushObj(recJob.training_summary);
  pushObj(recJob);
  if (receipt) {
    pushObj(receipt.specialist);
    pushObj(receipt.decision);
    pushObj(receipt.router);
    pushObj(receipt.eval_report);
    pushObj(receipt.training);
  }
  if (held) {
    pushObj(held.specialist_metrics);
    pushObj(held.decision_metrics);
    pushObj(held.router_metrics);
    pushObj(held.calibrated);
    pushObj(held.router);
    pushObj(held);
  }

  const pickNum = (key: string): number | null => {
    for (const src of sources) {
      const v = finite(src[key]);
      if (v !== null) return v;
    }
    return null;
  };

  const pct = (v: number): string => (v >= 0 && v <= 1 ? share(v) : `${formatNumber(v)}%`);

  const specs: { key: string; label: string; fmt: (v: number) => string; note?: string }[] = [
    { key: "cost_savings_pct", label: "Cost savings", fmt: (v) => `${formatNumber(v)}%`, note: "vs. fallback model" },
    { key: "quality_drop", label: "Quality drop", fmt: (v) => formatNumber(v), note: "vs. fallback (lower is better)" },
    { key: "offload_rate", label: "Offload rate", fmt: pct, note: "routed to cheaper models" },
    { key: "accuracy", label: "Accuracy", fmt: pct },
    { key: "macro_f1", label: "Macro F1", fmt: (v) => formatNumber(v) },
    { key: "brier", label: "Brier score", fmt: (v) => formatNumber(v), note: "lower is better" },
    { key: "ece", label: "ECE", fmt: (v) => formatNumber(v), note: "calibration error (lower is better)" },
  ];

  const tiles: SpecialistMetricTile[] = [];
  for (const spec of specs) {
    const num = pickNum(spec.key);
    if (num !== null) {
      tiles.push({ key: spec.key, label: spec.label, value: spec.fmt(num), note: spec.note });
    }
  }
  return tiles;
}

export function ResultsView({ job, onAskBoth, onResume }: ResultsViewProps) {
  const { client, jobs, go, trainAgain, everySetting } = useApp();
  const reading = readRun(job);
  const [docs, setDocs] = useState<JobDocuments | null>(null);
  const [docsError, setDocsError] = useState<string | null>(null);
  const [filter, setFilter] = useState<"all" | "better" | "same" | "worse">("all");
  const [logTail, setLogTail] = useState<string[] | null>(null);
  const [rescoring, setRescoring] = useState(false);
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

  const req = (job.request || {}) as Record<string, unknown>;
  const receipt = docs?.receipt ?? null;
  const runTransform =
    (typeof (receipt?.run as Record<string, unknown> | undefined)?.transform === "string"
      ? String((receipt!.run as Record<string, unknown>).transform)
      : null) ??
    (typeof req.goal === "string" ? req.goal : null);
  const isNonCausal = NON_CAUSAL_TRANSFORMS.has(runTransform ?? "");
  const canChat = reading.hasModel && !isNonCausal;

  usePrimary(canChat ? "Open in Chat" : null, () => go({ to: "run", jobId: job.id, stage: "chat" }));

  const name = runName(job);
  const originalName = startingModel(job, jobs, receipt);
  const original = originalName ?? "the original";
  // A search's result is its own record: what it found, in the core's sentences (`plain`).
  const search = job.kind === "search" ? docs?.search ?? null : null;
  const found = Array.isArray(search?.plain) ? (search!.plain as string[]) : null;
  const problems = ((receipt ?? search)?.integrity_problems as string[] | undefined) ?? [];
  const unverified = reading.unverified || problems.length > 0;
  const canCausalExport =
    !unverified &&
    (reading.hasHarnessArtifact || (reading.hasModel && !isNonCausal));
  const held = (!unverified && receipt?.heldout ? receipt.heldout : null) as Record<string, unknown> | null;
  const counts = unverified ? null : reading.counts;
  const harnessVerdict = !unverified ? (job.harness_verdict ?? null) : null;
  const receiptReasoning = (!unverified && receipt?.trained_reasoning && typeof receipt.trained_reasoning === "object" ? receipt.trained_reasoning : null) as TrainedReasoning | null;
  const pipelineSteps = !unverified && Array.isArray(job.pipeline_steps) ? job.pipeline_steps : [];
  const splitDigests = !unverified ? (job.split_digests ?? harnessVerdict?.split_digests ?? null) : null;
  const testReads = !unverified ? (job.test_reads ?? harnessVerdict?.test_reads ?? null) : null;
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
  const integrityAudit = useMemo(() => (unverified ? null : readIntegrityAudit(receipt)), [unverified, receipt]);
  const compression = useMemo(() => (unverified ? null : readBitsPerByte(receipt)), [unverified, receipt]);
  const subgroups = useMemo(() => (unverified ? [] : readSubgroups(receipt, held)), [unverified, receipt, held]);
  const specialistMetrics = useMemo(
    () => (unverified ? [] : readSpecialistMetrics(job, receipt, held)),
    [unverified, job, receipt, held],
  );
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
  const embedMetrics =
    held?.embed_metrics && typeof held.embed_metrics === "object"
      ? (held.embed_metrics as Record<string, unknown>)
      : null;
  const embedMatryoshka = Array.isArray(embedMetrics?.matryoshka)
    ? (embedMetrics!.matryoshka as Record<string, unknown>[])
    : null;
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
            ? outcomeWords(reading.outcome, Boolean(harnessVerdict)).headline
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
          {(canCausalExport || reading.hasHarnessArtifact) && (
            <button type="button" className="btn" onClick={() => go({ to: "run", jobId: job.id, stage: "export" })}>
              {unverified
                ? "Inspect Integrity"
                : reading.artifactKind === "harness_patch"
                  ? "Export Harness Patch"
                  : reading.artifactKind === "bundle"
                    ? "Export Bundle"
                    : "Export Model"}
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

        {!unverified && harnessVerdict && (
          <HarnessVerdictCard verdict={harnessVerdict} steps={pipelineSteps} outcome={reading.outcome} trainedFallback={receiptReasoning} />
        )}

        {!unverified && !search && !answersBad && !harnessVerdict && reading.ended && ["completed", "stopped"].includes(reading.ended) && !counts && docs && (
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
        {!unverified && specialistMetrics.length > 0 && (
          <div className="stats" aria-label="Specialist metrics">
            {specialistMetrics.map((m) => (
              <div key={m.key} className="stat">
                <div className="stat-label">{m.label}</div>
                <div className="stat-value">{m.value}</div>
                {m.note && <div className="stat-note">{m.note}</div>}
              </div>
            ))}
          </div>
        )}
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
        {!unverified && integrityAudit?.alarm && (
          <div className={`banner ${integrityAudit.alarm.tone === "bad" ? "banner-bad" : "banner-warn"}`} role="alert">
            {integrityAudit.alarm.sentence}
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
          action={canChat ? (it) => (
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
          {(held || gate || harnessVerdict || integrityAudit || compression || subgroups.length > 0 || specialistMetrics.length > 0 || (everySetting && splitDigests) || testReads !== null) && (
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
                        {gate.blocks_export
                          ? GATE_WORDS.blocked
                          : harnessVerdict && gate.status === "indeterminate"
                            ? harnessVerdict.infra_errors > 0
                              ? "Can't tell: setup errors"
                              : "Too few tasks to tell"
                            : GATE_WORDS[gate.status] ?? words(gate.status)}
                      </span>
                      {/* An agent-harness run's check reads its tasks, and the record's reason for it
                          is in the terms of the statistics; the app says what it means instead. */}
                      {harnessVerdict ? (
                        <p className="facts-prose">
                          {gate.blocks_export ? "It holds the result back from export." : "It does not hold the result back, so it can be exported."}
                        </p>
                      ) : (
                        gatePlain && <p className="facts-prose">{stripPaths(gatePlain)}</p>
                      )}
                    </dd>
                  </div>
                )}
                {harnessVerdict &&
                  harnessFacts(harnessVerdict).map(([label, value]) => (
                    <div key={label} className="facts-row">
                      <dt>{label}</dt>
                      <dd>{value}</dd>
                    </div>
                  ))}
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
                {Boolean(
                  embedMetrics &&
                    embedMetrics.before &&
                    embedMetrics.after &&
                    typeof embedMetrics.before === "object" &&
                    typeof embedMetrics.after === "object",
                ) && (
                  <div className="facts-row">
                    <dt>Retrieval &amp; ranking</dt>
                    <dd>
                      {["mrr@10", "ndcg@10", "recall@1", "recall@5", "recall@10", "auroc", "spearman", "pearson"]
                        .filter((k) => typeof (embedMetrics!.after as Record<string, unknown>)[k] === "number")
                        .map((k) => {
                          const beforeVal = (embedMetrics!.before as Record<string, unknown>)[k];
                          const afterVal = (embedMetrics!.after as Record<string, unknown>)[k] as number;
                          return typeof beforeVal === "number"
                            ? `${k}: ${formatNumber(beforeVal)} → ${formatNumber(afterVal)}`
                            : `${k}: ${formatNumber(afterVal)}`;
                        })
                        .join(" · ")}
                    </dd>
                  </div>
                )}
                {embedMatryoshka && embedMatryoshka.length > 0 && (
                  <div className="facts-row">
                    <dt>Matryoshka dims</dt>
                    <dd>
                      {embedMatryoshka
                        .slice()
                        .sort((a, b) => Number(a.dim ?? 0) - Number(b.dim ?? 0))
                        .map((row) => {
                          const dim = row.dim;
                          const before = row["mrr@10_before"] ?? row["ndcg@10_before"] ?? row["spearman_before"];
                          const after = row["mrr@10_after"] ?? row["ndcg@10_after"] ?? row["spearman_after"];
                          if (typeof dim !== "number" || typeof before !== "number" || typeof after !== "number") return null;
                          return `${dim}d: ${formatNumber(before)} → ${formatNumber(after)}`;
                        })
                        .filter(Boolean)
                        .join(" · ")}
                    </dd>
                  </div>
                )}
                {specialistMetrics.length > 0 &&
                  specialistMetrics.map((m) => (
                    <div key={`fact-${m.key}`} className="facts-row">
                      <dt>{m.label}</dt>
                      <dd>
                        {m.value}
                        {m.note ? ` (${m.note})` : ""}
                      </dd>
                    </div>
                  ))}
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
                {compression && (
                  <div className="facts-row">
                    <dt>Bits per byte (lower is better)</dt>
                    <dd>{compression}</dd>
                  </div>
                )}
                {integrityAudit?.row && (
                  <div className="facts-row">
                    <dt>Shortcut check</dt>
                    <dd>{integrityAudit.row}</dd>
                  </div>
                )}
                {testReads !== null && (
                  <div className="facts-row">
                    <dt>Times the held-back tasks were used</dt>
                    <dd>
                      <span className={testReads > 1 ? "tone-warn" : undefined}>
                        {testReads === 1
                          ? "Once, for this verdict: they never guided the changes"
                          : `${testReads} times, so this verdict may look better than it is`}
                      </span>
                    </dd>
                  </div>
                )}
                {everySetting && splitDigests && Object.keys(splitDigests).length > 0 && (
                  <div className="facts-row">
                    <dt>Split fingerprints</dt>
                    <dd className="mono">
                      {Object.entries(splitDigests)
                        .map(([k, v]) => `${k}: ${v.slice(0, 12)}`)
                        .join(" · ")}
                    </dd>
                  </div>
                )}
                {everySetting &&
                  held &&
                  Object.entries(held)
                    .filter(([k, v]) => !["examples", "outcomes", "generation_sanity", "subgroups"].includes(k) && (typeof v !== "object" || v === null))
                    .map(([k, v]) => (
                      <div key={k} className="facts-row">
                        <dt className="mono">{k}</dt>
                        <dd className="mono">{showValue(v)}</dd>
                      </div>
                    ))}
              </dl>
              {subgroups.length > 0 && <GroupTable rows={subgroups} />}
            </details>
          )}
          {pipelineSteps.length > 0 && (
            <details className="fold">
              <summary>
                <IconChevronRight size={13} className="fold-caret" />
                How it ran
              </summary>
              <ol className="run-steps">
                {pipelineSteps.map((st, idx) => {
                  const done = st.status === "ok" || st.status === "complete";
                  const failed = st.status === "failed" || st.status === "error";
                  return (
                    <li key={`${st.step_id}-${idx}`} className={done ? "is-done" : failed ? "is-bad" : "is-skipped"}>
                      <span className="run-step-mark" aria-hidden="true">
                        {done ? <IconCheck size={13} /> : failed ? <IconX size={13} /> : "–"}
                      </span>
                      <span>{PHASE_WORDS[st.kind] ?? words(st.kind || st.step_id)}</span>
                      <span className="muted">
                        {done
                          ? typeof st.elapsed_s === "number" && st.elapsed_s > 0
                            ? formatDuration(st.elapsed_s)
                            : "Done"
                          : failed
                            ? "Failed"
                            : st.status === "stopped"
                              ? "Not run: stopped before it"
                              : words(st.status)}
                      </span>
                    </li>
                  );
                })}
              </ol>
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

      {rescoring && held?.metric === "reward" && <RegradePanel jobId={job.id} onClose={() => setRescoring(false)} />}

      {reading.phase === "ended" && (
        <div className="view-foot">
          {reading.hasModel && (
            <button type="button" className="btn" onClick={() => go({ to: "setup", project: job.project ?? null, kind: "eval", from: job.id })}>
              Judge on Another Test…
            </button>
          )}
          {held?.metric === "reward" && !rescoring && (
            <button type="button" className="btn" onClick={() => setRescoring(true)}>
              Re-score with Another Checker…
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
