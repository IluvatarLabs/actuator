// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useMemo, useState } from "react";
import { failedSentence, originalSaid, PROBLEM_WORDS, PROBLEMS, problemsSaid, readAnswerCheck, whyNotCounted, type AnswerCheck, type Problem } from "../answers";
import { ExampleList, type ExampleItem } from "../components/Examples";
import { CloseVerdict, StageList } from "../components/ExportWidgets";
import { IconAlert, IconCheck, IconChevronRight, IconX } from "../components/Icons";
import { ModelDiffPanel } from "../components/ModelDiffPanel";
import { Refusal, useRunRemedies, useTryAgain } from "../components/Refusal";
import {
  AnswerTiles, GroupTable, harnessFacts, HarnessVerdictCard, judgedPrecisionNote, readBitsPerByte,
  readCanary, readIntegrityAudit, readSpecialistMetrics, readSubgroups, RegradePanel, Tally, WholeReport,
} from "../components/results/ResultAudits";
import { hasBehavioralVerdict, SafetyAuditCard } from "../components/SafetyAuditCard";
import { ScienceAuditCard } from "../components/ScienceAuditCard";
import { useApp, usePrimary } from "../context";
import { examplesName } from "../draft";
import { canTrainAgain } from "../exportHelpers";
import { countsSentence, fitWord, outcomeWords, PHASE_WORDS, projectRuns, readRun, resumeWords, runName, type Tone } from "../run";
import { showValue } from "../settings";
import { errorText, formatDuration, formatNumber, formatWhen, modelShort, plural, productName, stripPaths, took, words } from "../strings";
import type { Ended, HeldOutcome, JobDocuments, JobSummary, TrainedReasoning } from "../types";

interface ResultsViewProps { job: JobSummary; onAskBoth: (prompt: string) => void; onResume: () => void; }
interface Shown { prompt: string; reference?: string; original?: string; trained?: string; }

const MEASURES: Record<string, { name: string; lowerBetter: boolean }> = {
  nll: { name: "how closely it predicts the expected answer, as a loss", lowerBetter: true },
  margin: { name: "how much more it prefers the better answer of each pair", lowerBetter: false },
  reward: { name: "the score its answers get", lowerBetter: false },
  pairwise_accuracy: { name: "whether it scores the better answer above the worse one", lowerBetter: false },
  task_reward: { name: "the score it gets on each task", lowerBetter: false },
  "mrr@10": { name: "MRR@10", lowerBetter: false },
  "ndcg@10": { name: "NDCG@10", lowerBetter: false },
  similarity: { name: "predicted similarity vs human relevance", lowerBetter: false },
};
const GATE_WORDS: Record<string, string> = { certified: "Passed", generation_warning: "Answers failed a check", not_applicable: "Not checked", regressed: "Worse", indeterminate: "Too few examples to tell", blocked: "Holds the model back from export" };
const ENDED_WORD: Record<Ended, string> = { completed: "finished", stopped: "finished", paused: "paused", cancelled: "cancelled", refused: "refused", failed: "failed", lost: "ended" };
const FIT_ALONE: Record<string, string> = { nll: "how closely it predicts expected text", margin: "how strongly it prefers preferred answers" };
const NON_CAUSAL = new Set(["embed", "rerank", "reward", "decision", "router"]);
const capital = (t: string) => (t ? t[0].toUpperCase() + t.slice(1) : t);

function binomialTail(k: number, d: number): number {
  if (k <= 0) return 1;
  if (k > d) return 0;
  let logC = 0;
  const half = d * Math.log(2), logs: number[] = [];
  for (let i = 0; i <= d; i += 1) { if (i >= k) logs.push(logC - half); logC += Math.log(d - i) - Math.log(i + 1); }
  const top = Math.max(...logs);
  return Math.min(1, Math.exp(top) * logs.reduce((s, l) => s + Math.exp(l - top), 0));
}

const rangeWords = (lo: number, hi: number) =>
  lo > 0 ? `between ${formatNumber(lo)} and ${formatNumber(hi)} better on average`
  : hi < 0 ? `between ${formatNumber(-hi)} and ${formatNumber(-lo)} worse on average`
  : `from ${formatNumber(-lo)} worse to ${formatNumber(hi)} better on average, not clearly either`;

function answersLine(check: AnswerCheck, original: string): string {
  const found = PROBLEMS.filter((p) => (check.counts[p].trained ?? 0) > 0);
  const stopNote = check.stopRecorded ? "" : " Stopping was not recorded here.";
  if (!found.length) return `It also answered ${check.n} questions with no blank, repeating, or unreadable replies.${stopNote}`;
  if (check.failed) return `It also answered ${check.n} questions, and its answers failed the check: ${problemsSaid(check)}${originalSaid(check, found, original)}.${stopNote}`;
  const why = whyNotCounted(check);
  return `It also answered ${check.n} questions: ${problemsSaid(check)}${why ? "" : originalSaid(check, found, original)}.${why ? ` ${why}` : ""}${stopNote}`;
}

function fitDespite(metric: string | null, original: string, c: { n: number; better: number; same: number; worse: number }): string {
  const on = `on ${c.better} of ${c.n} held-back examples, the same on ${c.same} and worse on ${c.worse}`;
  if (metric === "nll") return `It predicted expected wording more closely than ${original} ${on}, but its generated answers failed their check.`;
  if (metric === "margin") return `It preferred the better answer more strongly than ${original} ${on}, but its generated answers failed their check.`;
  return `It scored higher than ${original} ${on}, but its own answers failed their check.`;
}

function VerdictIcon({ tone }: { tone: Tone }) {
  return <span className={`verdict-icon is-${tone}`} aria-hidden="true">{tone === "good" ? <IconCheck size={15} /> : tone === "bad" ? <IconX size={14} /> : <IconAlert size={14} />}</span>;
}

function problemWords(p: string): string {
  if (/^audit row \d+/.test(p)) return "The training log does not match what was recorded.";
  const m = /^(.+?): (recorded sha256:\S+, found sha256:\S+|missing|unreadable \((.*)\))$/.exec(p);
  if (!m) return stripPaths(p);
  const file = m[1].split(/[\\/]/).pop() || m[1];
  return m[2] === "missing" ? `${file} is missing.` : m[3] !== undefined ? `${file} cannot be read (${stripPaths(m[3])}).` : `${file} has changed since the verdict was written.`;
}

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

export function ResultsView({ job, onAskBoth, onResume }: ResultsViewProps) {
  const { client, jobs, go, trainAgain, everySetting } = useApp();
  const reading = readRun(job);
  const [docs, setDocs] = useState<JobDocuments | null>(null);
  const [docsError, setDocsError] = useState<string | null>(null);
  const [filter, setFilter] = useState<"all" | "better" | "same" | "worse">("all");
  const [logTail, setLogTail] = useState<string[] | null>(null);
  const [rescoring, setRescoring] = useState(false);
  const broke = reading.ended === "failed" || reading.ended === "lost";

  useEffect(() => {
    if (reading.phase !== "ended") return;
    let live = true;
    client.jobDocuments(job.id).then((d) => live && (setDocs(d), setDocsError(null)), (err) => live && setDocsError(errorText(err)));
    if (broke) client.jobLog(job.id).then((r) => live && setLogTail(r.lines.filter((l) => l.trim()).slice(-14)), () => {});
    return () => { live = false; };
  }, [client, job.id, reading.phase, broke]);

  const req = (job.request || {}) as Record<string, unknown>, receipt = docs?.receipt ?? null;
  const runTransform = (typeof (receipt?.run as Record<string, unknown> | undefined)?.transform === "string" ? String((receipt!.run as Record<string, unknown>).transform) : null) ?? (typeof req.goal === "string" ? req.goal : null);
  const isNonCausal = NON_CAUSAL.has(runTransform ?? "");
  const canChat = reading.hasModel && !isNonCausal;
  usePrimary(canChat ? "Open in Chat" : null, () => go({ to: "run", jobId: job.id, stage: "chat" }));

  const name = runName(job), originalName = startingModel(job, jobs, receipt), original = originalName ?? "the original";
  const search = job.kind === "search" ? docs?.search ?? null : null;
  const found = Array.isArray(search?.plain) ? (search!.plain as string[]) : null;
  const problems = ((receipt ?? search)?.integrity_problems as string[] | undefined) ?? [];
  const unverified = reading.unverified || problems.length > 0;
  const canCausalExport = !unverified && (reading.hasHarnessArtifact || (reading.hasModel && !isNonCausal));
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
  const runs = job.project ? projectRuns(jobs, job.project) : [], selfIndex = runs.findIndex((r) => r.id === job.id);
  const comparable = (r: JobSummary) => { const rr = readRun(r); return rr.ended === "completed" || rr.ended === "stopped"; };
  const earlier = selfIndex > 0 && comparable(job) ? runs.slice(0, selfIndex).filter(comparable) : [];

  const check = useMemo(() => readAnswerCheck(held), [held]);
  const precision = useMemo(() => (unverified ? { precision: null, note: null } : judgedPrecisionNote(receipt, held)), [unverified, receipt, held]);
  const canary = useMemo(() => (unverified ? null : readCanary(receipt)), [unverified, receipt]);
  const integrityAudit = useMemo(() => (unverified ? null : readIntegrityAudit(receipt)), [unverified, receipt]);
  const compression = useMemo(() => (unverified ? null : readBitsPerByte(receipt)), [unverified, receipt]);
  const subgroups = useMemo(() => (unverified ? [] : readSubgroups(receipt, held)), [unverified, receipt, held]);
  const specialistMetrics = useMemo(() => (unverified ? [] : readSpecialistMetrics(job, receipt, held)), [unverified, job, receipt, held]);
  const answersBad = reading.outcome === "generation_warning";

  const items = useMemo(() => {
    const used = new Set<number>();
    const findShown = (prompt: string) => { const i = shownExamples.findIndex((e, j) => !used.has(j) && e.prompt === prompt); if (i !== -1) used.add(i); return i; };
    const prob = (i: number): Problem | null => (i === -1 ? null : check?.perAnswer[i] ?? null);
    const rows = outcomes
      ? outcomes.map((o) => { const i = findShown(o.prompt), a = i === -1 ? null : shownExamples[i]; return { prompt: o.prompt, expected: o.expected ?? a?.reference ?? null, outcome: o.outcome, answers: a, problem: prob(i) }; })
      : shownExamples.map((e, i) => ({ prompt: e.prompt, expected: e.reference ?? null, outcome: null as HeldOutcome["outcome"] | null, answers: e, problem: prob(i) }));
    return rows.map((r, i): ExampleItem & { outcome: HeldOutcome["outcome"] | null } => ({
      key: String(i), prompt: r.prompt, expected: r.expected, outcome: r.outcome,
      replies: r.answers ? { original: r.answers.original, trained: r.answers.trained } : null,
      marks: r.problem ? [{ kind: "problem", word: PROBLEM_WORDS[r.problem].tag, tone: "warn" }] : r.outcome ? [{ kind: r.outcome, word: fitWord(r.outcome, reading.outcome), tone: answersBad ? "neutral" : r.outcome === "better" ? "good" : r.outcome === "worse" ? "bad" : "neutral" }] : [],
    }));
  }, [outcomes, shownExamples, check, reading.outcome, answersBad]);
  const filtered = filter === "all" || !outcomes ? items : items.filter((i) => i.outcome === filter);
  const remedies = useRunRemedies(job), again = useTryAgain(job);

  const sub = [originalName, source, job.finished_at ? (reading.stop ? `${reading.stop} · ended ${formatWhen(job.finished_at)}` : `${reading.ended ? ENDED_WORD[reading.ended] : "ended"} ${formatWhen(job.finished_at)}`) : null, took(job.started_at, job.finished_at) ? `took ${took(job.started_at, job.finished_at)}` : null].filter(Boolean).join(" · ");
  const metric = typeof held?.metric === "string" ? held.metric : null, metricWords = metric ? MEASURES[metric] : undefined;
  const embedMetrics = held?.embed_metrics && typeof held.embed_metrics === "object" ? (held.embed_metrics as Record<string, unknown>) : null;
  const embedMatryoshka = Array.isArray(embedMetrics?.matryoshka) ? (embedMetrics!.matryoshka as Record<string, unknown>[]) : null;
  const wilcoxon = (held?.wilcoxon && typeof held.wilcoxon === "object" ? held.wilcoxon : null) as Record<string, unknown> | null;
  const tails = !held ? null : wilcoxon
    ? { worse: typeof wilcoxon.p_regression === "number" ? wilcoxon.p_regression : null, better: typeof wilcoxon.p_improvement === "number" ? wilcoxon.p_improvement : null }
    : typeof held.better === "number" && typeof held.worse === "number"
      ? { worse: typeof held.p_value === "number" ? held.p_value : null, better: binomialTail(held.better, held.better + held.worse) } : null;
  const range = wilcoxon && typeof held?.n === "number" && held.n >= 10 && Array.isArray(held.bootstrap_ci) && held.bootstrap_ci.every((v) => typeof v === "number") ? (held.bootstrap_ci as [number, number]) : null;
  const confidence = typeof held?.confidence === "number" ? `${Math.round(held.confidence * 100)}%` : null;
  const broken = typeof held?.non_finite_candidate === "number" ? held.non_finite_candidate : 0;
  const gatePlain = typeof docs?.gate_plain === "string" && docs.gate_plain ? docs.gate_plain : null;

  const numOf = (o: Record<string, unknown> | null, ...keys: string[]) => { for (const k of keys) if (typeof o?.[k] === "number") return o[k] as number; return null; };
  const trainingRows: [string, string][] = training ? (([
    ["Steps", numOf(training, "steps_completed", "max_steps", "steps") !== null ? String(numOf(training, "steps_completed", "max_steps", "steps")) : null],
    ["Training took", numOf(training, "train_runtime_s", "elapsed_seconds") !== null ? formatDuration(numOf(training, "train_runtime_s", "elapsed_seconds")!) : null],
    ["Text it read", typeof training.tokens_seen === "number" && training.tokens_seen > 0 ? `about ${plural(Math.max(1, Math.round(training.tokens_seen * 0.75)), "word")}` : null],
    ["Final mean reward", numOf(training, "final_reward_mean", "reward_mean") !== null ? formatNumber(numOf(training, "final_reward_mean", "reward_mean")!) : null],
    ["Best mean reward", numOf(training, "best_reward_mean") !== null ? formatNumber(numOf(training, "best_reward_mean")!) : null],
    ["Eval reward", numOf(training, "best_eval_reward", "eval_reward") !== null ? formatNumber(numOf(training, "best_eval_reward", "eval_reward")!) : null],
    ["Total rollouts", typeof training.total_rollouts === "number" ? training.total_rollouts.toLocaleString() : null],
    ["Zero-variance skipped", numOf(training, "zero_variance_steps", "zero_var_skipped") !== null ? String(numOf(training, "zero_variance_steps", "zero_var_skipped")) : null],
    ["Learning rate", typeof training.learning_rate === "number" ? showValue(training.learning_rate) : null],
    ["Training engine", typeof training.training_engine === "string" ? productName(training.training_engine) : null],
  ] as [string, string | null][]).filter((r): r is [string, string] => r[1] !== null && r[1] !== "")) : [];

  const failedWords = answersBad && check ? failedSentence(check) : null;
  const headline = reading.phase !== "ended" ? "The verdict comes when training ends" : unverified ? "Record does not verify" : failedWords ? capital(failedWords) : reading.stop && reading.outcome ? outcomeWords(reading.outcome, Boolean(harnessVerdict)).headline : reading.headline;
  const fitAlone = !unverified && counts && !check && metric ? FIT_ALONE[metric] : undefined;
  const showSeparateBehavior = !unverified && reading.phase === "ended" && hasBehavioralVerdict(receipt);

  return (
    <div className="view">
      <header className="view-head">
        <div><h1>{job.project} — {name}</h1><p className="subline">{sub}</p></div>
        <div className="head-actions">
          {reading.canResume && <button type="button" className="btn" onClick={onResume}>Resume</button>}
          {reading.phase === "ended" && canTrainAgain(job, jobs) && <button type="button" className="btn" onClick={() => trainAgain(job)}>Train Again</button>}
          {(canCausalExport || reading.hasHarnessArtifact) && (
            <button type="button" className="btn" onClick={() => go({ to: "run", jobId: job.id, stage: "export" })}>
              {unverified ? "Inspect Integrity" : reading.artifactKind === "harness_patch" ? "Export Harness Patch" : reading.artifactKind === "bundle" ? "Export Bundle" : "Export Model"}
            </button>
          )}
        </div>
      </header>

      <section className="verdict" aria-label={showSeparateBehavior ? "Performance Verdict" : "Verdict"}>
        {showSeparateBehavior && <div className="panel-head" style={{ marginBottom: "8px" }}><span className="badge badge-neutral">Performance Verdict</span><span className="muted" style={{ fontSize: "0.85em" }}>Separate from target topic &amp; safety checks below.</span></div>}
        <div className="verdict-row"><VerdictIcon tone={unverified ? "bad" : reading.phase === "ended" ? reading.tone : "neutral"} /><h2 className="verdict-headline">{headline}</h2></div>
        {reading.stop && !unverified && <p className="verdict-prose">{capital(reading.stop)}: what it had learned by then was kept{held ? " and judged" : ""}.</p>}
        {(reading.reason || reading.canResume) && <p className="verdict-prose">{[reading.reason, reading.canResume ? resumeWords(job, docs?.refusal, Boolean(docs?.refusal)) : null].filter(Boolean).join(" ")}</p>}
        {reading.phase !== "ended" && <p className="verdict-prose"><button type="button" className="link" onClick={() => go({ to: "run", jobId: job.id, stage: "training" })}>Watch it train</button></p>}
        {unverified && (
          <div className="verdict-prose">
            <p>This verdict cannot be checked against its source files, so none of its figures are shown.</p>
            {problems.length > 0 && <ul className="plain-list">{[...new Set(problems.map(problemWords))].map((p) => <li key={p}>{p}</li>)}</ul>}
          </div>
        )}
        {!unverified && reading.phase === "ended" && answersBad && (
          <p className="verdict-prose">{check && failedWords ? `Asked ${check.n} held-back questions${originalSaid(check, check.failedOn, original)}. Do not use yet.` : "Its held-back answers failed the answer check; do not use yet."}</p>
        )}
        {!unverified && counts && (
          <>
            <p className="verdict-prose">
              {answersBad ? fitDespite(metric, original, counts) : <>On {counts.n}{counts.held_back && counts.held_back > counts.n ? ` of ${counts.held_back}` : ""} held-back examples, {name} was better than {original} on {counts.better}, the same on {counts.same} and worse on {counts.worse}.</>}
              {check && !answersBad && ` ${answersLine(check, original)}`}
              {fitAlone && ` This rests on ${fitAlone} alone.`}
            </p>
            <Tally better={counts.better} same={counts.same} worse={counts.worse} n={counts.n} outcome={reading.outcome} />
          </>
        )}
        {!unverified && found && <div className="verdict-prose">{found.map((l) => <p key={l}>{stripPaths(l)}</p>)}</div>}
        {!unverified && harnessVerdict && <HarnessVerdictCard verdict={harnessVerdict} steps={pipelineSteps} outcome={reading.outcome} trainedFallback={receiptReasoning} />}
        {!unverified && !search && !answersBad && !harnessVerdict && !docs?.quantized && reading.ended && ["completed", "stopped"].includes(reading.ended) && !counts && docs && (
          <p className="verdict-prose">{held ? "This record's counts are not listed." : "This run kept no verdict: nothing was held back to judge it on."}</p>
        )}
        {(reading.ended === "refused" || reading.ended === "failed") && docs?.refusal && <Refusal record={docs.refusal} where={reading.ended === "refused" ? "start" : "stopped"} act={remedies} retry={again} />}
        {broke && logTail && logTail.length > 0 && (
          <details className="fold">
            <summary><IconChevronRight size={13} className="fold-caret" />Last lines printed</summary>
            <pre className="log log-short">{logTail.join("\n")}</pre>
            <button type="button" className="link" onClick={() => go({ to: "run", jobId: job.id, stage: "training" })}>Everything It Printed</button>
          </details>
        )}
        {!unverified && check && <AnswerTiles check={check} />}
        {!unverified && specialistMetrics.length > 0 && (
          <div className="stats" aria-label="Specialist metrics">
            {specialistMetrics.map((m) => <div key={m.key} className="stat"><div className="stat-label">{m.label}</div><div className="stat-value">{m.value}</div>{m.note && <div className="stat-note">{m.note}</div>}</div>)}
          </div>
        )}
        {!unverified && precision.note && <p className="verdict-prose muted">{precision.note}</p>}
        {!unverified && canary && (
          <div className={`banner ${canary.regressed ? "banner-bad" : canary.hasWarning ? "banner-warn" : canary.improved ? "banner-good" : "banner-note"}`} role={canary.regressed || canary.hasWarning ? "alert" : "status"}>
            <strong>{canary.regressed ? "General Skills Canary — Forgetting detected" : canary.hasWarning ? "General Skills Canary — Drop detected" : canary.improved ? "General Skills Canary — Improved" : "General Skills Canary"}</strong>
            {canary.countsText && <span> · {canary.countsText}</span>}{canary.detail && <p>{canary.detail}</p>}
          </div>
        )}
        {!unverified && reading.phase === "ended" && (reading.ended === "completed" || reading.ended === "stopped") && receipt && !canary && !isNonCausal && (Boolean(training) || job.kind === "train" || job.kind === "recipe" || job.kind === "resume") && (
          <p className="verdict-prose muted">
            Other skills were not checked.
            {reading.hasModel && (
              <>
                {" "}
                <button type="button" className="link" onClick={() => go({ to: "setup", project: job.project ?? null, kind: "eval", from: job.id })}>
                  Judge on Another Test…
                </button>
              </>
            )}
          </p>
        )}
        {!unverified && integrityAudit?.alarm && <div className={`banner ${integrityAudit.alarm.tone === "bad" ? "banner-bad" : "banner-warn"}`} role="alert">{integrityAudit.alarm.sentence}</div>}
        {docsError && <p className="muted">{docsError}</p>}
      </section>

      {!unverified && reading.phase === "ended" && docs?.quantized && <CloseVerdict doc={docs.quantized} size={job.artifact?.size_bytes ?? null} original={originalName} />}
      {!unverified && docs?.pipeline && docs.pipeline.stages.length > 0 && <section className="panel"><div className="panel-head"><h2>Pipeline Stages</h2></div><StageList plan={docs.pipeline} /></section>}

      {!unverified && reading.phase === "ended" && (<><SafetyAuditCard receipt={receipt} /><ScienceAuditCard receipt={receipt} /><ModelDiffPanel job={job} hasModel={reading.hasModel} /></>)}

      {!unverified && items.length > 0 && (
        <ExampleList
          title="Held-Back Examples" remember={`verdict:${job.id}`} items={filtered}
          heads={{ original: originalName ? `The original · ${originalName}` : "The original", trained: `Your model · ${name}` }}
          action={canChat ? (it) => <button type="button" className="btn btn-sm btn-quiet" onClick={() => onAskBoth(it.prompt)}>Ask Both in Chat</button> : undefined}
          empty={filter !== "all" ? `No example came out ${fitWord(filter, reading.outcome).toLowerCase()}.` : null}
          filter={outcomes && (
            <div className="seg" role="radiogroup" aria-label="Show">
              {(["all", "better", "same", "worse"] as const).map((f) => (
                <button key={f} type="button" role="radio" aria-checked={filter === f} className={filter === f ? "is-active" : ""} onClick={() => setFilter(f)}>
                  {f === "all" ? "All" : fitWord(f, reading.outcome)} ({f === "all" ? items.length : items.filter((i) => i.outcome === f).length})
                </button>
              ))}
            </div>
          )}
        />
      )}

      {!unverified && reading.phase === "ended" && (
        <div className="folds">
          {(held || gate || harnessVerdict || integrityAudit || compression || subgroups.length > 0 || specialistMetrics.length > 0 || (everySetting && splitDigests) || testReads !== null) && (
            <details className="fold">
              <summary><IconChevronRight size={13} className="fold-caret" />The numbers behind it</summary>
              <dl className="facts">
                {gate && typeof gate.status === "string" && (
                  <div className="facts-row"><dt>Export check</dt><dd><span className={gate.blocks_export ? "tone-bad" : undefined}>{gate.blocks_export ? GATE_WORDS.blocked : GATE_WORDS[gate.status] ?? words(gate.status)}</span>{!harnessVerdict && gatePlain && <p className="facts-prose">{stripPaths(gatePlain)}</p>}</dd></div>
                )}
                {harnessVerdict && harnessFacts(harnessVerdict).map(([l, v]) => <div key={l} className="facts-row"><dt>{l}</dt><dd>{v}</dd></div>)}
                {counts && <div className="facts-row"><dt>Counted</dt><dd>{countsSentence(counts, reading.outcome)}</dd></div>}
                {metric && <div className="facts-row"><dt>Measured by</dt><dd>{metricWords ? `${metricWords.name} (${metricWords.lowerBetter ? "lower is better" : "higher is better"})` : words(metric)}</dd></div>}
                {typeof held?.mean_original === "number" && typeof held?.mean_trained === "number" && <div className="facts-row"><dt>Average</dt><dd>{formatNumber(held.mean_original)} original, {formatNumber(held.mean_trained)} yours</dd></div>}
                {typeof held?.mean_raw_delta === "number" && typeof held?.mean_delta === "number" && <div className="facts-row"><dt>Average change</dt><dd>{held.mean_raw_delta > 0 ? "+" : ""}{formatNumber(held.mean_raw_delta)} ({held.mean_delta > 0 ? "better" : held.mean_delta < 0 ? "worse" : "no change"})</dd></div>}
                {Boolean(embedMetrics?.before && embedMetrics?.after && typeof embedMetrics.before === "object" && typeof embedMetrics.after === "object") && (
                  <div className="facts-row"><dt>Retrieval &amp; ranking</dt><dd>{["mrr@10", "ndcg@10", "recall@1", "recall@5", "recall@10", "auroc", "spearman", "pearson"].filter((k) => typeof (embedMetrics!.after as Record<string, unknown>)[k] === "number").map((k) => { const b = (embedMetrics!.before as Record<string, unknown>)[k], a = (embedMetrics!.after as Record<string, unknown>)[k] as number; return typeof b === "number" ? `${k}: ${formatNumber(b)} → ${formatNumber(a)}` : `${k}: ${formatNumber(a)}`; }).join(" · ")}</dd></div>
                )}
                {embedMatryoshka && embedMatryoshka.length > 0 && <div className="facts-row"><dt>Matryoshka dims</dt><dd>{embedMatryoshka.slice().sort((a, b) => Number(a.dim ?? 0) - Number(b.dim ?? 0)).map((r) => { const d = r.dim, b = r["mrr@10_before"] ?? r["ndcg@10_before"] ?? r["spearman_before"], a = r["mrr@10_after"] ?? r["ndcg@10_after"] ?? r["spearman_after"]; return typeof d === "number" && typeof b === "number" && typeof a === "number" ? `${d}d: ${formatNumber(b)} → ${formatNumber(a)}` : null; }).filter(Boolean).join(" · ")}</dd></div>}
                {specialistMetrics.map((m) => <div key={`fact-${m.key}`} className="facts-row"><dt>{m.label}</dt><dd>{m.value}{m.note ? ` (${m.note})` : ""}</dd></div>)}
                {tails && tails.worse !== null && <div className="facts-row"><dt>Worse by chance</dt><dd>p = {formatNumber(tails.worse)}</dd></div>}
                {tails && tails.better !== null && <div className="facts-row"><dt>Better by chance</dt><dd>p = {formatNumber(tails.better)}</dd></div>}
                {range && <div className="facts-row"><dt>Likely range</dt><dd>{rangeWords(range[0], range[1])}{confidence ? ` (${confidence} CI)` : ""}</dd></div>}
                {broken > 0 && <div className="facts-row"><dt>Non-finite scores</dt><dd>{broken} (counted as worse)</dd></div>}
                {precision.precision && <div className="facts-row"><dt>Judged precision</dt><dd>{precision.precision}</dd></div>}
                {canary && (canary.countsText || canary.detail) && <div className="facts-row"><dt>General skills canary</dt><dd><span className={canary.regressed ? "tone-bad" : canary.hasWarning ? "tone-warn" : undefined}>{canary.countsText ?? canary.detail}</span>{canary.categories.length > 0 && <p className="facts-prose">{canary.categories.map(([cat, d]) => `${words(cat)}: ${d >= 0 ? "+" : ""}${(d * 100).toFixed(1)}%`).join(" · ")}</p>}</dd></div>}
                {compression && <div className="facts-row"><dt>Bits per byte</dt><dd>{compression}</dd></div>}
                {integrityAudit?.row && <div className="facts-row"><dt>Shortcut check</dt><dd>{integrityAudit.row}</dd></div>}
                {testReads !== null && <div className="facts-row"><dt>Test split reads</dt><dd><span className={testReads > 1 ? "tone-warn" : undefined}>{testReads === 1 ? "Once (untouched during training)" : `${testReads} times`}</span></dd></div>}
                {everySetting && splitDigests && Object.keys(splitDigests).length > 0 && <div className="facts-row"><dt>Split fingerprints</dt><dd className="mono">{Object.entries(splitDigests).map(([k, v]) => `${k}: ${v.slice(0, 12)}`).join(" · ")}</dd></div>}
                {everySetting && held && Object.entries(held).filter(([k, v]) => !["examples", "outcomes", "generation_sanity", "subgroups"].includes(k) && (typeof v !== "object" || v === null)).map(([k, v]) => <div key={k} className="facts-row"><dt className="mono">{k}</dt><dd className="mono">{showValue(v)}</dd></div>)}
              </dl>
              {subgroups.length > 0 && <GroupTable rows={subgroups} />}
            </details>
          )}
          {pipelineSteps.length > 0 && (
            <details className="fold">
              <summary><IconChevronRight size={13} className="fold-caret" />How it ran</summary>
              <ol className="run-steps">
                {pipelineSteps.map((st, idx) => {
                  const done = st.status === "ok" || st.status === "complete", failed = st.status === "failed" || st.status === "error";
                  return (
                    <li key={`${st.step_id}-${idx}`} className={done ? "is-done" : failed ? "is-bad" : "is-skipped"}>
                      <span className="run-step-mark" aria-hidden="true">{done ? <IconCheck size={13} /> : failed ? <IconX size={13} /> : "–"}</span>
                      <span>{PHASE_WORDS[st.kind] ?? words(st.kind || st.step_id)}</span>
                      <span className="muted">{done ? (typeof st.elapsed_s === "number" && st.elapsed_s > 0 ? formatDuration(st.elapsed_s) : "Done") : failed ? "Failed" : st.status === "stopped" ? "Stopped before it" : words(st.status)}</span>
                    </li>
                  );
                })}
              </ol>
            </details>
          )}
          {training && (trainingRows.length > 0 || everySetting) && (
            <details className="fold">
              <summary><IconChevronRight size={13} className="fold-caret" />How training went</summary>
              <dl className="facts">
                {trainingRows.map(([l, v]) => <div key={l} className="facts-row"><dt>{l}</dt><dd>{v}</dd></div>)}
                {everySetting && Object.entries(training).filter(([, v]) => v !== null).map(([k, v]) => <div key={k} className="facts-row"><dt className="mono">{k}</dt><dd className="mono">{showValue(v)}</dd></div>)}
              </dl>
            </details>
          )}
          {receipt && <WholeReport jobId={job.id} />}
        </div>
      )}

      {rescoring && held?.metric === "reward" && <RegradePanel jobId={job.id} onClose={() => setRescoring(false)} />}

      {reading.phase === "ended" && (
        <div className="view-foot">
          {reading.hasModel && <button type="button" className="btn" onClick={() => go({ to: "setup", project: job.project ?? null, kind: "eval", from: job.id })}>Judge on Another Test…</button>}
          {held?.metric === "reward" && !rescoring && <button type="button" className="btn" onClick={() => setRescoring(true)}>Re-score with Another Checker…</button>}
          {earlier.length > 0 && <button type="button" className="btn" onClick={() => go({ to: "compare", project: job.project!, ids: [earlier[earlier.length - 1].id, job.id] })}>Compare with {runName(earlier[earlier.length - 1])}</button>}
        </div>
      )}
    </div>
  );
}
