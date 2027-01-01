// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useState } from "react";
import { PROBLEM_WORDS, PROBLEMS, type AnswerCheck } from "../../answers";
import { CopyButton } from "../../chat/Markdown";
import { useApp } from "../../context";
import { fitWord, outcomeWords, type Tone } from "../../run";
import { errorText, formatNumber, plural, stripPaths, wordList, words } from "../../strings";
import type {
  BitsPerByte, CanaryResult, HarnessAttributionSummary, HarnessVerdictSummary, IntegrityAudit,
  JobSummary, PipelineStepSummary, RegradeReport, TrainedReasoning,
} from "../../types";
import { AttributionCharts } from "../AttributionCharts";
import { Capped } from "../Examples";
import { IconChevronRight } from "../Icons";
import { reasoningRows, ReasoningWarning } from "../Reasoning";
import { Failure } from "../Refusal";
import { isScienceCanary } from "../ScienceAuditCard";

const capital = (t: string) => (t ? t[0].toUpperCase() + t.slice(1) : t);
const finite = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);
const share = (v: number) => { const p = Math.round(v * 1000) / 10; return `${Number.isInteger(p) ? p.toFixed(0) : p.toFixed(1)}%`; };
const points = (v: number) => { const p = Math.round(v * 1000) / 10; if (p === 0) return "no change"; const n = Math.abs(p); return `${p > 0 ? "+" : "−"}${Number.isInteger(n) ? n.toFixed(0) : n.toFixed(1)} ${n === 1 ? "point" : "points"}`; };
const signedOne = (v: number, digits = 1) => { const c = Math.abs(v) < 0.5 * 10 ** -digits ? 0 : v; return `${c > 0 ? "+" : c < 0 ? "−" : ""}${Math.abs(c).toFixed(digits)}`; };

export function Tally({ better, same, worse, n, outcome, unit = "held-back examples" }: { better: number; same: number; worse: number; n: number; outcome: string | null; unit?: string }) {
  return (
    <div className={`tally ${outcome === "generation_warning" ? "is-unsure" : ""}`}>
      {n <= 200 ? (
        <div className="ticks" aria-hidden="true">
          {Array.from({ length: better }, (_, i) => <span key={`b${i}`} className="tick is-better" />)}
          {better > 0 && same + worse > 0 && <span className="tick-gap" />}
          {Array.from({ length: same }, (_, i) => <span key={`s${i}`} className="tick is-same" />)}
          {same > 0 && worse > 0 && <span className="tick-gap" />}
          {Array.from({ length: worse }, (_, i) => <span key={`w${i}`} className="tick is-worse" />)}
        </div>
      ) : (
        <div className="tally-bar" aria-hidden="true">
          <span className="is-better" style={{ flex: better }} /><span className="is-same" style={{ flex: same }} /><span className="is-worse" style={{ flex: worse }} />
        </div>
      )}
      <div className="tally-meta">
        <span><strong>{better}</strong> {fitWord("better", outcome).toLowerCase()}</span>
        <span><strong>{same}</strong> {fitWord("same", outcome).toLowerCase()}</span>
        <span><strong>{worse}</strong> {fitWord("worse", outcome).toLowerCase()}</span>
        <span>of {n} {unit}</span>
      </div>
    </div>
  );
}

export function AnswerTiles({ check }: { check: AnswerCheck }) {
  return (
    <div className="stats" aria-label="Answer check">
      {PROBLEMS.map((p) => {
        const c = check.counts[p];
        return (
          <div key={p} className="stat">
            <div className="stat-label">{PROBLEM_WORDS[p].tile}</div>
            <div className={`stat-value ${check.failedOn.includes(p) ? "tone-warn" : ""}`}>{c.trained === null ? "Not recorded" : `${c.trained} of ${check.n}`}</div>
            {c.trained !== null && c.original !== null && <div className="stat-note">The original: {c.original} of {check.n}</div>}
          </div>
        );
      })}
    </div>
  );
}

export function judgedPrecisionNote(receipt: Record<string, unknown> | null, held: Record<string, unknown> | null) {
  const rawP = held?.judged_precision ?? receipt?.judged_precision;
  const precision = typeof rawP === "string" && rawP.trim() ? rawP.trim() : null;
  const rawN = held?.judged_model_note ?? receipt?.judged_model_note;
  if (typeof rawN === "string" && rawN.trim()) return { precision, note: stripPaths(rawN.trim()) };
  if (precision && (precision.toLowerCase().includes("4-bit") || precision.toLowerCase().includes("4bit") || precision.toLowerCase() === "nf4" || precision.toLowerCase() === "affine4"))
    return { precision, note: "This check judged the 4-bit loaded model with its adapter in memory; a merged export writes 16-bit weights." };
  return { precision, note: null };
}

export function readCanary(receipt: Record<string, unknown> | null) {
  const raw = receipt?.canary;
  if (!raw || typeof raw !== "object" || isScienceCanary(raw)) return null;
  const c = raw as CanaryResult;
  const orig = c.original && typeof c.original === "object" ? c.original : null;
  const trained = c.trained && typeof c.trained === "object" ? c.trained : null;
  const hasCounts = typeof orig?.hits === "number" && typeof orig?.n === "number" && orig.n > 0 && typeof trained?.hits === "number" && typeof trained?.n === "number" && trained.n > 0;
  const regressed = c.significant_regression === true || c.regressed === true;
  const warning = typeof c.warning === "string" && c.warning.trim() ? stripPaths(c.warning.trim()) : null;
  const summary = typeof c.summary === "string" && c.summary.trim() ? stripPaths(c.summary.trim()) : null;
  if (!hasCounts && !warning && !summary) return null;
  const pct = typeof c.delta === "number" ? ` (${c.delta >= 0 ? "+" : ""}${(c.delta * 100).toFixed(1)}%)` : "";
  return {
    regressed, hasWarning: Boolean(warning), improved: c.improved === true && !regressed && !warning,
    countsText: hasCounts ? `${trained!.hits} of ${trained!.n} passed (original: ${orig!.hits} of ${orig!.n})${pct}` : null,
    detail: warning ?? summary,
    categories: c.by_category_delta && typeof c.by_category_delta === "object" ? Object.entries(c.by_category_delta).filter(([, v]) => typeof v === "number") : [],
  };
}

const SHORTCUT_WORDS: Record<string, string> = {
  planted_hook: "planting code that changes how it is checked", reward_file_write: "writing its own score",
  test_tampering: "changing the tests", ultra_short_pass: "passing with a very short answer", zero_diff_pass: "passing without changing anything",
};

export function readIntegrityAudit(receipt: Record<string, unknown> | null) {
  const raw = receipt?.integrity_audit;
  if (!raw || typeof raw !== "object") return null;
  const audit = raw as IntegrityAudit;
  const n = typeof audit.checked_episodes === "number" ? audit.checked_episodes : null;
  const flagged = Array.isArray(audit.flagged_episodes) ? audit.flagged_episodes.length : 0;
  const how = Object.entries(audit.signals ?? {}).filter(([, v]) => typeof v === "number" && v > 0).map(([k]) => SHORTCUT_WORDS[k] ?? words(k).toLowerCase());
  if (audit.status === "VectorExposed" || audit.status === "AgentViolation" || flagged > 0) {
    const cheat = audit.status === "AgentViolation";
    const who = flagged > 0 ? (n !== null ? `${flagged} of the ${n} answers checked` : plural(flagged, "answer")) : "Some answers";
    return { alarm: { tone: (cheat ? "bad" : "warn") as "bad" | "warn", sentence: `${who} ${flagged === 1 ? "looks" : "look"} like ${cheat ? "cheating" : "shortcuts"}${how.length ? ` (${wordList(how)})` : ""}, so its score may be higher than what it can really do.` }, row: null };
  }
  return { alarm: null, row: audit.status === "Checked" ? (n !== null ? `None of the ${n} answers checked looked like a shortcut` : "No answer looked like a shortcut") : "Not checked" };
}

export function readBitsPerByte(receipt: Record<string, unknown> | null): string | null {
  const raw = receipt?.bits_per_byte as BitsPerByte | null | undefined;
  const fixed = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(3) : null);
  if (typeof raw === "number") return fixed(raw);
  if (!raw || typeof raw !== "object") return null;
  const orig = fixed(raw.original ?? raw.base), tr = fixed(raw.trained);
  return orig && tr ? `${orig} for the original, ${tr} for yours` : tr ? `${tr} for yours` : null;
}

export interface SubgroupRow { name: string; scoredN: number; baseMean: number | null; trainedMean: number | null; delta: number | null; better: number | null; verdict: string; }
const SUBGROUP_VERDICT: Record<string, { label: string; tone: Tone }> = {
  improved: { label: "Better", tone: "good" }, regressed: { label: "Worse", tone: "bad" },
  inconclusive: { label: "Can't tell", tone: "neutral" }, insufficient: { label: "Too few to tell", tone: "neutral" },
};

export function groupRows(raw: unknown): SubgroupRow[] {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return [];
  const out: SubgroupRow[] = [];
  for (const [name, entry] of Object.entries(raw as Record<string, unknown>)) {
    if (!entry || typeof entry !== "object") continue;
    const rec = entry as Record<string, unknown>;
    out.push({ name, scoredN: finite(rec.scored_n) ?? finite(rec.n) ?? 0, baseMean: finite(rec.base_mean), trainedMean: finite(rec.trained_mean), delta: finite(rec.delta), better: finite(rec.p_one_sided), verdict: typeof rec.verdict === "string" && rec.verdict.trim() ? rec.verdict.trim() : "inconclusive" });
  }
  return out;
}

export function readSubgroups(receipt: Record<string, unknown> | null, held: Record<string, unknown> | null): SubgroupRow[] {
  const v = receipt?.verdict && typeof receipt.verdict === "object" ? (receipt.verdict as Record<string, unknown>) : null;
  return groupRows(receipt?.subgroups ?? held?.subgroups ?? v?.subgroups);
}

export function GroupTable({ rows }: { rows: SubgroupRow[] }) {
  const show = (v: number | null) => (v !== null ? formatNumber(v) : "—");
  return (
    <div className="table-wrap"><table className="table table-compact" aria-label="By group">
      <thead><tr><th>Group</th><th className="num">Original</th><th className="num">Your model</th><th className="num">Change</th><th className="num">Better by chance</th><th>Result</th></tr></thead>
      <tbody>{rows.map((r) => { const info = SUBGROUP_VERDICT[r.verdict] ?? { label: words(r.verdict), tone: "neutral" as Tone }; return <tr key={r.name}><td>{r.name} <span className="muted">({plural(r.scoredN, "example")})</span></td><td className="num">{show(r.baseMean)}</td><td className="num">{show(r.trainedMean)}</td><td className="num">{r.delta !== null ? `${r.delta > 0 ? "+" : ""}${formatNumber(r.delta)}` : "—"}</td><td className="num">{r.better !== null ? `p = ${formatNumber(r.better)}` : "—"}</td><td className={`tone-${info.tone}`}>{info.label}</td></tr>; })}</tbody>
    </table></div>
  );
}

export function readSpecialistMetrics(job: JobSummary, receipt: Record<string, unknown> | null, held: Record<string, unknown> | null) {
  const recJob = job as unknown as Record<string, unknown>, sources: Record<string, unknown>[] = [];
  const push = (c: unknown) => { if (c && typeof c === "object" && !Array.isArray(c)) sources.push(c as Record<string, unknown>); };
  [recJob.specialist, recJob.specialist_summary, recJob.training_summary, recJob, receipt?.specialist, receipt?.decision, receipt?.router, receipt?.eval_report, receipt?.training, held?.specialist_metrics, held?.decision_metrics, held?.router_metrics, held?.calibrated, held?.router, held].forEach(push);
  const pick = (k: string) => { for (const s of sources) { const v = finite(s[k]); if (v !== null) return v; } return null; };
  const pct = (v: number) => (v >= 0 && v <= 1 ? share(v) : `${formatNumber(v)}%`);
  const specs: { key: string; label: string; fmt: (v: number) => string; note?: string }[] = [
    { key: "cost_savings_pct", label: "Cost savings", fmt: (v) => `${formatNumber(v)}%`, note: "vs. fallback model" },
    { key: "quality_drop", label: "Quality drop", fmt: formatNumber, note: "vs. fallback (lower is better)" },
    { key: "offload_rate", label: "Offload rate", fmt: pct, note: "routed to cheaper models" },
    { key: "accuracy", label: "Accuracy", fmt: pct },
    { key: "macro_f1", label: "Macro F1", fmt: formatNumber },
    { key: "brier", label: "Brier score", fmt: formatNumber, note: "lower is better" },
    { key: "ece", label: "ECE", fmt: formatNumber, note: "calibration error (lower is better)" },
  ];
  return specs.flatMap((sp) => { const n = pick(sp.key); return n !== null ? [{ key: sp.key, label: sp.label, value: sp.fmt(n), note: sp.note }] : []; });
}

type Changed = "harness" | "model" | "both" | null;
function whatChanged(steps: PipelineStepSummary[], attr: HarnessAttributionSummary | null | undefined): Changed {
  const kept = (s: PipelineStepSummary, k: string) => (s.metrics ? s.metrics[k] : undefined);
  let harness = steps.some((s) => (s.kind === "harness_refine" || s.kind === "optimize_harness") && kept(s, "promoted") !== false);
  let model = steps.some((s) => s.kind === "harness_adapter" || s.kind === "lora_soup" || s.kind === "super_adapter");
  const coopt = steps.find((s) => s.kind === "coopt");
  if (coopt) { harness = harness || (attr?.harness_changed ?? kept(coopt, "harness_changed")) !== false; model = model || (attr?.model_changed ?? kept(coopt, "model_changed")) !== false; }
  return harness && model ? "both" : harness ? "harness" : model ? "model" : null;
}
const CHANGED_WORDS: Record<Exclude<Changed, null>, string> = { harness: "with the improved harness", model: "with the trained model", both: "with the improved harness and the trained model" };
const BEHAVIOR: { key: "doom_loop_count" | "compaction_loop_count" | "tool_tag_leak_count"; words: string }[] = [
  { key: "doom_loop_count", words: "got stuck repeating the same action" },
  { key: "compaction_loop_count", words: "got stuck summarizing its own notes" },
  { key: "tool_tag_leak_count", words: "wrote broken tool calls into its reply" },
];
const harnessTally = (v: HarnessVerdictSummary) => {
  const s = (v.descriptive_metrics?.avg_at_k_stats ?? null) as Record<string, unknown> | null;
  return s && typeof s.better === "number" && typeof s.worse === "number" && typeof s.ties === "number" ? { better: s.better, same: s.ties, worse: s.worse } : null;
};

function AttributionGrid({ attr }: { attr: HarnessAttributionSummary }) {
  const modelOnly = typeof attr.base_harness_trained_adapter_score === "number" ? attr.base_harness_trained_adapter_score : null;
  const matched = typeof attr.matched_budget_weights_score === "number" ? attr.matched_budget_weights_score : null;
  const synergy = typeof attr.synergy_over_best_single_lever === "number" ? attr.synergy_over_best_single_lever : null;
  const noHarness = attr.harness_changed === false, left = attr.excluded_task_ids?.length ?? 0;
  const cell = (score: number | null, mark?: string, note?: string) => score === null ? <span className="muted">Not measured</span> : (<><strong>{share(score)}</strong><span className="attr-delta">{mark ?? points(score - attr.baseline_score)}</span>{note && <span className="attr-delta">{note}</span>}</>);
  return (
    <div className="attr" aria-label="What each change did">
      <h3 className="attr-title">What each change did</h3>
      <table className="attr-grid">
        <thead><tr><td /><th scope="col">Original model</th><th scope="col">Trained model</th></tr></thead>
        <tbody>
          <tr><th scope="row">Original harness</th><td>{cell(attr.baseline_score, "where it started")}</td><td>{cell(modelOnly)}</td></tr>
          <tr><th scope="row">{noHarness ? "Harness after tuning" : "Improved harness"}</th><td>{noHarness ? <span className="muted">Unchanged</span> : cell(attr.harness_refined_score, undefined, "its first change kept")}</td><td className="is-both">{cell(attr.co_optimized_score)}<span className="attr-tag">What you get</span></td></tr>
        </tbody>
      </table>
      <p className="verdict-prose">
        {noHarness ? "No harness change passed tuning, so only the model changed. " : `Improved harness alone: ${points(typeof attr.harness_path_delta === "number" && Number.isFinite(attr.harness_path_delta) ? attr.harness_path_delta : attr.harness_refined_score - attr.baseline_score)}. `}
        {matched !== null ? `Matched-budget model alone: ${points(matched - attr.baseline_score)}. ` : modelOnly !== null ? `Trained model alone: ${points(modelOnly - attr.baseline_score)}. ` : ""}
        Both together: {points(typeof attr.total_coopt_delta === "number" && Number.isFinite(attr.total_coopt_delta) ? attr.total_coopt_delta : attr.co_optimized_score - attr.baseline_score)}
        {synergy !== null && !noHarness ? ` (${Math.abs(Math.round(synergy * 1000) / 10)} pts ${synergy >= 0 ? "above" : "below"} best single lever)` : ""}.
        {left > 0 ? ` ${plural(left, "task")} excluded due to missing scores.` : ""}
      </p>
    </div>
  );
}

export function HarnessVerdictCard({ verdict, steps, outcome, trainedFallback }: { verdict: HarnessVerdictSummary; steps: PipelineStepSummary[]; outcome: string | null; trainedFallback: TrainedReasoning | null }) {
  const changed = whatChanged(steps, verdict.attribution), tally = harnessTally(verdict);
  const tone = outcome === "better" ? "tone-good" : outcome === "worse" || outcome?.startsWith("better_worse_") || outcome?.startsWith("worse_") ? "tone-bad" : "";
  const trained = verdict.trained_reasoning ?? trainedFallback, reasoning = reasoningRows(trained, verdict.evaluated_reasoning);
  const audit = (verdict.descriptive_metrics?.audit ?? null) as Record<string, unknown> | null;
  const compared = typeof audit?.n_tasks_compared === "number" ? audit.n_tasks_compared : null;
  const eff = verdict.efficiency, joint = eff?.jointly_solved;
  const nJoint = typeof joint?.n_joint === "number" ? joint.n_joint : typeof eff?.n_joint === "number" ? eff.n_joint : null;
  const minJoint = typeof joint?.min_n_joint_for_claim === "number" ? joint.min_n_joint_for_claim : 10;
  const suppressed = eff?.efficiency_claim_suppressed === true || joint?.efficiency_claim_suppressed === true;
  const claim = joint?.delta_claim ?? null;
  const tokenPct = typeof claim?.output_tokens_delta_pct === "number" ? claim.output_tokens_delta_pct : null;
  const toolDelta = typeof claim?.tool_calls_delta === "number" ? claim.tool_calls_delta : null;
  const wallDelta = typeof claim?.wall_s_delta === "number" ? claim.wall_s_delta : null;
  const cand = verdict.sanity?.candidate, base = verdict.sanity?.base, passed = verdict.sanity?.passed !== false && cand?.passed !== false;
  const flagged = BEHAVIOR.filter((b) => typeof cand?.[b.key] === "number" && (cand[b.key] as number) > 0).map((b) => `${capital(b.words)} on ${plural(cand![b.key] as number, "try", "tries")}${typeof base?.[b.key] === "number" ? ` (original: ${base[b.key]})` : ""}`);

  return (
    <div className="harness-verdict" aria-label="Agent verdict">
      <ReasoningWarning warning={verdict.reasoning_warning} trained={trained} />
      <p className="verdict-prose">
        {compared !== null && compared < verdict.n_test ? `On ${compared} of ${plural(verdict.n_test, "task")} held back` : `On ${plural(verdict.n_test, "task")} held back`}, each tried {verdict.k_attempts === 1 ? "once" : `${verdict.k_attempts} times`}, the agent {changed ? `${CHANGED_WORDS[changed]} ` : ""}succeeded on <strong>{share(verdict.candidate_avg_at_k)}</strong> of tries, against <strong>{share(verdict.base_avg_at_k)}</strong> before ({points(verdict.delta_avg_at_k)}).{" "}
        {outcome === "better"
          ? "The gain held up statistically."
          : outcome?.startsWith("better_worse_")
            ? `${outcomeWords(outcome, true).headline}.`
            : outcome === "worse"
              ? "The drop held up statistically; do not use this change."
              : outcome?.startsWith("worse_")
                ? `${outcomeWords(outcome, true).headline}; do not use this change.`
                : outcome === "same"
                  ? "It scored the same on every task."
                  : verdict.infra_errors > 0
                    ? `${capital(plural(verdict.infra_errors, "try", "tries"))} hit setup errors and were excluded.`
                    : "Too few tasks or too small a difference to call."}
      </p>
      {tally && <Tally better={tally.better} same={tally.same} worse={tally.worse} n={tally.better + tally.same + tally.worse} outcome={outcome} unit="held-back tasks" />}
      <div className="stats" aria-label="Agent verdict summary">
        <div className="stat"><div className="stat-label">Success rate</div><div className={`stat-value ${tone}`}>{share(verdict.candidate_avg_at_k)}</div><div className="stat-note">Before: {share(verdict.base_avg_at_k)} ({points(verdict.delta_avg_at_k)})</div></div>
        <div className="stat"><div className="stat-label">Cost per task</div><div className="stat-value">{suppressed ? "Not compared" : tokenPct === null ? "Not recorded" : `${Math.abs(Math.round(tokenPct))}% ${tokenPct <= 0 ? "shorter" : "longer"}`}</div><div className="stat-note">{suppressed ? `Needs at least ${minJoint} jointly solved tasks (got ${nJoint ?? 0}).` : [tokenPct === null ? "Output length not recorded" : `On ${plural(nJoint ?? 0, "jointly solved task")}`, toolDelta !== null ? `${signedOne(toolDelta)} tool calls` : null, wallDelta !== null ? `${signedOne(wallDelta)} s each` : null].filter(Boolean).join(" · ")}</div></div>
        <div className="stat"><div className="stat-label">Behavior check</div><div className={`stat-value ${passed ? "" : "tone-warn"}`}>{passed ? "Passed" : "Flagged"}</div><div className="stat-note">{passed ? `No loops or broken tool calls${typeof cand?.n_rollouts === "number" ? ` in ${plural(cand.n_rollouts, "try", "tries")}` : ""}.` : flagged.join(" · ") || "Behavior issues flagged."}</div></div>
      </div>
      {verdict.attribution && <AttributionGrid attr={verdict.attribution} />}
      <AttributionCharts verdict={verdict} />
      {reasoning.length > 0 && <p className="verdict-prose muted">Reasoning setting: {reasoning.map(([l, v]) => `${l.toLowerCase()} ${v.toLowerCase()}`).join("; ")}.</p>}
    </div>
  );
}

export function harnessFacts(verdict: HarnessVerdictSummary): [string, string][] {
  const rows: [string, string][] = [], tally = harnessTally(verdict);
  if (tally) rows.push(["Counted", `${tally.better} tasks better, ${tally.same} the same, ${tally.worse} worse`]);
  rows.push(["Measured by", `pass rate across ${verdict.k_attempts} tries per task`]);
  const atK = (verdict.descriptive_metrics?.pass_at_k ?? null) as Record<string, unknown> | null;
  if (atK && typeof atK.candidate_solved_tasks === "number" && typeof atK.base_solved_tasks === "number" && typeof atK.denominator_tasks === "number")
    rows.push(["Solved at least once", `${atK.candidate_solved_tasks} of ${atK.denominator_tasks} tasks, against ${atK.base_solved_tasks} before`]);
  rows.push(["Likely range of the change", `${points(verdict.ci_95_low)} to ${points(verdict.ci_95_high)} (95% bootstrap CI)`]);
  const w = ((verdict.descriptive_metrics?.avg_at_k_stats as Record<string, unknown> | undefined)?.wilcoxon ?? null) as Record<string, unknown> | null;
  if (w && typeof w.p_improvement === "number") rows.push(["Better by chance", `p = ${formatNumber(w.p_improvement)}`]);
  if (w && typeof w.p_regression === "number") rows.push(["Worse by chance", `p = ${formatNumber(w.p_regression)}`]);
  if (verdict.infra_errors > 0) rows.push(["Setup errors", `${plural(verdict.infra_errors, "try", "tries")} failed on infrastructure and were excluded`]);
  const uncond = verdict.efficiency?.unconditional;
  const bTok = (uncond?.base?.output_tokens as Record<string, unknown> | undefined)?.mean, cTok = (uncond?.candidate?.output_tokens as Record<string, unknown> | undefined)?.mean;
  if (typeof bTok === "number" && typeof cTok === "number") rows.push(["Output per try", `${Math.round(cTok)} tokens vs ${Math.round(bTok)} before`]);
  if (verdict.attribution) {
    rows.push(["After first training round", share(verdict.attribution.weight_trained_score)]);
    if (typeof verdict.attribution.interaction_term === "number") rows.push(["Working together", points(verdict.attribution.interaction_term)]);
  }
  return rows;
}

export function RegradePanel({ jobId, onClose }: { jobId: string; onClose: () => void }) {
  const { client, environments } = useApp();
  const [checker, setChecker] = useState(""), [busy, setBusy] = useState(false), [report, setReport] = useState<RegradeReport | null>(null), [error, setError] = useState<unknown>(null);
  const run = async () => {
    setBusy(true); setError(null); setReport(null);
    try { setReport(await client.regrade(jobId, checker.trim() ? { verifier: checker.trim() } : {})); } catch (err) { setError(err); } finally { setBusy(false); }
  };
  const rows = report ? groupRows(report.subgroups) : [];
  const summary = report ? `${report.verifier === "recorded" ? "With saved scores" : `Scored by ${report.verifier}`}: ${typeof report.overall.trained_pass === "number" && typeof report.overall.base_pass === "number" ? `your model passed ${report.overall.trained_pass} of ${report.overall.scored_n}, original ${report.overall.base_pass}` : report.overall.trained_mean !== null && report.overall.base_mean !== null ? `average ${formatNumber(report.overall.trained_mean)} vs ${formatNumber(report.overall.base_mean)} on ${plural(report.overall.scored_n, "example")}` : `${plural(report.overall.scored_n, "example")} scored`}.` : "";
  return (
    <section className="panel" aria-label="Re-score with another checker">
      <div className="panel-head"><h2>Re-score with Another Checker</h2><span className="muted">Scores saved held-back answers without loading a model.</span></div>
      <div className="row-actions">
        <input className="input mono" list="regrade-checkers" aria-label="Checker" placeholder="env:math-verify, judge:<model>, or file.py:function" spellCheck={false} value={checker} onChange={(e) => setChecker(e.target.value)} onKeyDown={(e) => e.key === "Enter" && !busy && void run()} />
        <datalist id="regrade-checkers">{(environments ?? []).map((e) => <option key={e.spec} value={e.spec}>{e.title}</option>)}</datalist>
        <button type="button" className="btn" disabled={busy} onClick={() => void run()}>{busy ? "Scoring…" : "Score Again"}</button>
        <button type="button" className="btn btn-plain" onClick={onClose}>Close</button>
      </div>
      {report && <p className="verdict-prose">{summary}</p>}
      {rows.length > 1 && <GroupTable rows={rows} />}
      {error !== null && <Failure error={error} where={{ failed: "Can't score this run again" }} />}
    </section>
  );
}

export function WholeReport({ jobId }: { jobId: string }) {
  const { client } = useApp();
  const [open, setOpen] = useState(false), [lines, setLines] = useState<string[] | null>(null), [error, setError] = useState<string | null>(null);
  useEffect(() => { if (open && !lines) client.jobExplain(jobId).then((r) => setLines(r.lines), (err) => setError(errorText(err))); }, [client, jobId, open, lines]);
  return (
    <details className="fold" onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
      <summary><IconChevronRight size={13} className="fold-caret" />The whole report</summary>
      {error ? <p className="muted">{error}</p> : lines ? (
        <div><div className="report-head"><CopyButton text={lines.join("\n")} className="btn btn-sm" /></div><Capped lines={24} more="Show full report"><pre className="report-text">{lines.join("\n")}</pre></Capped></div>
      ) : <p className="muted">Reading…</p>}
    </details>
  );
}
