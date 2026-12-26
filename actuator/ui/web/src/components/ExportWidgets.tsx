// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useState } from "react";
import { ApiError } from "../api";
import { CopyButton } from "../chat/Markdown";
import { useApp, usePrimary } from "../context";
import {
  closeFacts, entryLabel, isEvalOnlyShrink, issueWords, judgesCopy, percent, pipelineRoot,
  SAMPLE as SAMPLE_ID, SAMPLE_FILE, stageDetail, stageTitle, stepsOf, stripMarks, TARGETS, type Target,
} from "../exportHelpers";
import { readRun, runName } from "../run";
import { showValue } from "../settings";
import { errorText, formatBytes, formatNumber, formatWhen, lastPart, modelShort, stripPaths, took } from "../strings";
import type { CompatFinding, JobDocuments, JobSummary, PipelinePlan, PipelineStepSummary, Place, QuantizedDocument, QuantizedEntry, RefusalRecord, ValidateResponse } from "../types";
import { DownloadButton } from "./Download";
import { agentVerdictSummary, longContextSummary } from "./ExportQuality";
import { IconAlert, IconCheck, IconChevronRight, IconCompare, IconX } from "./Icons";
import { PathAction } from "./PathAction";
import { Failure, Refusal, useTryAgain } from "./Refusal";

export function modelWords(v: string, jobs: readonly JobSummary[], self?: string): string {
  const inside = (path: string, folder: string) => {
    const base = folder.replace(/[\\/]+$/, "");
    return path === base || path.startsWith(`${base}/`) || path.startsWith(`${base}\\`);
  };
  let maker: JobSummary | null = null;
  for (const j of jobs) {
    if (j.id !== self && j.report && inside(v, j.report) && (!maker || j.report.length > maker.report.length)) maker = j;
  }
  return maker ? `${maker.project ? `${maker.project} · ` : ""}${runName(maker)}` : modelShort(v);
}

export function againPlace(job: JobSummary, plan: PipelinePlan | null, jobs: readonly JobSummary[]): Place {
  const root = pipelineRoot(job, jobs);
  const fromCatalog = typeof (root?.request || {}).recipe === "string";
  if (root && plan && !fromCatalog && stepsOf(plan.stages) === null) return { to: "setup", project: job.project ?? null, kind: "recipe", from: root.id };
  return { to: "setup", project: job.project ?? null, kind: "compress", from: root?.id ?? job.id };
}

const cap = (s: string) => (s ? s[0].toUpperCase() + s.slice(1) : s);

export function useJobDocuments(job: JobSummary): { docs: JobDocuments | null; error: string | null } {
  const { client } = useApp();
  const [docs, setDocs] = useState<JobDocuments | null>(null);
  const [error, setError] = useState<string | null>(null);
  const stamp = `${job.status}:${job.ended ?? ""}:${job.progress?.phase ?? ""}`;
  useEffect(() => {
    let live = true;
    client.jobDocuments(job.id).then(
      (d) => live && (setDocs(d), setError(null)),
      (err) => live && setError(errorText(err)),
    );
    return () => { live = false; };
  }, [client, job.id, stamp]);
  return { docs, error };
}

function Mark({ tone }: { tone: "good" | "warn" | "bad" | "neutral" }) {
  return (
    <span className={`verdict-icon is-${tone}`} aria-hidden="true">
      {tone === "good" ? <IconCheck size={15} /> : tone === "bad" ? <IconX size={14} /> : tone === "warn" ? <IconAlert size={14} /> : <IconCompare size={14} />}
    </span>
  );
}

function Figures({ entry, size }: { entry: QuantizedEntry; size: number | null }) {
  const div = entry.divergence_at_32;
  const n = div?.n_prompts ?? 0;
  const tiles: { label: string; value: string; note?: string; tone?: string }[] = [];
  if (typeof entry.top_token_agreement === "number") tiles.push({ label: "Same next token", value: percent(entry.top_token_agreement), note: "of the time, on checked examples" });
  if (n > 0) tiles.push({ label: `Same first ${div?.rollout_tokens ?? 32} tokens of reply`, value: `${n - (div?.divergent_prompts ?? 0)} of ${n}`, note: "questions" });
  if (typeof entry.kld_mean === "number") {
    const spread = typeof entry.kld_stderr === "number" ? ` ± ${formatNumber(entry.kld_stderr)}` : "";
    tiles.push({ label: "Divergence", value: `${formatNumber(entry.kld_mean)}${spread}`, note: "0 means identical to the full model" });
  }
  if (entry.sanity && typeof entry.sanity.passed === "boolean")
    tiles.push({ label: "Reply check", value: entry.sanity.passed ? "Passed" : "Failed", tone: entry.sanity.passed ? undefined : "tone-warn" });
  const sz = size ?? (typeof entry.size_bytes === "number" ? entry.size_bytes : null);
  if (sz !== null) tiles.push({ label: "Size", value: formatBytes(sz) });
  if (typeof entry.generated_tokens_per_second === "number") {
    const on = entry.measured_on?.backends;
    tiles.push({ label: "Speed", value: Math.round(entry.generated_tokens_per_second).toLocaleString(), note: `tokens/s${on ? ` on ${on}` : ""}` });
  }
  return (
    <div className="stats" aria-label="How close it stays">
      {tiles.map((t) => (
        <div key={t.label} className="stat">
          <div className="stat-label">{t.label}</div>
          <div className={`stat-value ${t.tone ?? ""}`}>{t.value}</div>
          {t.note && <div className="stat-note">{t.note}</div>}
        </div>
      ))}
    </div>
  );
}

function problemWords(p: string): string {
  const m = /^(.+?): (recorded sha256:\S+, found sha256:\S+|missing|unreadable.*|holds no object)$/.exec(p);
  if (!m) return stripPaths(p);
  const file = m[1].split(/[\\/]/).pop() || m[1];
  if (m[2] === "missing") return `${file} is missing.`;
  if (m[2].startsWith("unreadable") || m[2] === "holds no object") return `${file} cannot be read.`;
  return `${file} has changed since the comparison was written.`;
}

export function CloseVerdict({ doc, size = null, original = null }: { doc: QuantizedDocument; size?: number | null; original?: string | null }) {
  const { everySetting } = useApp();
  const files = doc.files ?? [];
  const full = original ?? "the full model";
  if (doc.integrity_problems.length > 0) {
    return (
      <section className="verdict" aria-label="How close it stays">
        <div className="verdict-row"><Mark tone="bad" /><h2 className="verdict-headline">The comparison does not verify</h2></div>
        <div className="verdict-prose">
          <p>This comparison cannot be checked against the file it was written to, so none of its figures are shown.</p>
          <ul className="plain-list">{[...new Set(doc.integrity_problems.map(problemWords))].map((p) => <li key={p}>{p}</li>)}</ul>
        </div>
      </section>
    );
  }
  if (files.length === 0) {
    return (
      <section className="verdict" aria-label="How close it stays">
        <div className="verdict-row"><Mark tone="neutral" /><h2 className="verdict-headline">Nothing was compared</h2></div>
      </section>
    );
  }
  const lead = files[0];
  const facts = closeFacts(lead);
  const failed = files.some((f) => f.sanity?.passed === false);
  const rows = typeof doc.rows === "number" ? doc.rows : lead.rows;
  const docLongCtx = longContextSummary(doc.long_context_recall ?? (files.length === 1 ? lead.long_context_recall : null), everySetting);
  const docAgent = agentVerdictSummary(doc.agent_verdict ?? (files.length === 1 ? lead.agent_verdict : null), everySetting);
  const perFileExtras = files.length > 1
    ? files.map((f) => ({
        label: entryLabel(f),
        lc: f.long_context_recall ? longContextSummary(f.long_context_recall, everySetting) : null,
        ag: f.agent_verdict ? agentVerdictSummary(f.agent_verdict, everySetting) : null,
      })).filter((x) => x.lc || x.ag)
    : [];
  const honestyNotes = [
    ...new Set(
      (files.length === 1 ? [lead] : files)
        .flatMap((f) => [f.speed_note, ...(f.notes ?? [])])
        .filter((n): n is string => typeof n === "string" && n.trim().length > 0)
        .map((n) => stripPaths(n.trim())),
    ),
  ];
  const hasMultiSize = files.some((f) => typeof f.size_bytes === "number");
  const hasMultiSpeed = files.some((f) => typeof f.generated_tokens_per_second === "number");
  return (
    <section className="verdict" aria-label="How close it stays">
      <div className="verdict-row">
        <Mark tone={failed ? "warn" : "neutral"} />
        <h2 className="verdict-headline">
          {failed ? "Its replies failed the check" : files.length > 1 ? "How close each smaller file stays" : facts.headline ?? "Compared with the full model"}
        </h2>
      </div>
      <div className="verdict-prose">
        {files.length === 1 ? (
          <>
            <p>
              Compared with {full}{typeof rows === "number" ? ` on ${rows} examples` : ""}
              {failed && facts.headline ? `: it ${facts.headline[0].toLowerCase()}${facts.headline.slice(1)}.` : "."}
              {facts.replies ? ` ${facts.replies}` : ""}
            </p>
            {facts.check && <p className={facts.check.passed ? undefined : "tone-warn"}>{facts.check.words}</p>}
          </>
        ) : (
          <p>Compared with {full}{typeof rows === "number" ? ` on ${rows} examples` : ""}, each file on its own.</p>
        )}
        {docLongCtx && <p>{docLongCtx}</p>}
        {docAgent && <p className={docAgent.warn ? "tone-warn" : undefined}>{docAgent.text}</p>}
        {perFileExtras.map((x) => (
          <p key={x.label} className={x.ag?.warn ? "tone-warn" : undefined}>
            <strong>{x.label}:</strong> {[x.lc, x.ag?.text].filter(Boolean).join(" · ")}
          </p>
        ))}
        {failed && <p>A copy whose replies fail the check is not ready to use; try a larger size.</p>}
        {honestyNotes.map((note) => <p key={note} className="muted">{note}</p>)}
      </div>
      {files.length === 1 ? (
        <Figures entry={lead} size={size} />
      ) : (
        <div className="table-wrap close-table">
          <table className="table">
            <thead>
              <tr>
                <th>File</th>
                <th className="num">Same next token</th>
                <th className="num">Same first tokens</th>
                <th className="num">Divergence</th>
                {hasMultiSize && <th className="num">Size</th>}
                {hasMultiSpeed && <th className="num">Speed</th>}
                <th>Reply check</th>
              </tr>
            </thead>
            <tbody>
              {files.map((f) => {
                const d = f.divergence_at_32;
                const n = d?.n_prompts ?? 0;
                return (
                  <tr key={f.file ?? entryLabel(f)}>
                    <td className="cell-strong">{entryLabel(f)}</td>
                    <td className="num mono">{typeof f.top_token_agreement === "number" ? percent(f.top_token_agreement) : ""}</td>
                    <td className="num mono">{n > 0 ? `${n - (d?.divergent_prompts ?? 0)} of ${n}` : ""}</td>
                    <td className="num mono">
                      {typeof f.kld_mean === "number" ? `${formatNumber(f.kld_mean)}${typeof f.kld_stderr === "number" ? ` ± ${formatNumber(f.kld_stderr)}` : ""}` : ""}
                    </td>
                    {hasMultiSize && <td className="num mono">{typeof f.size_bytes === "number" ? formatBytes(f.size_bytes) : ""}</td>}
                    {hasMultiSpeed && <td className="num mono">{typeof f.generated_tokens_per_second === "number" ? `${Math.round(f.generated_tokens_per_second).toLocaleString()} tok/s` : ""}</td>}
                    <td className={f.sanity?.passed === false ? "tone-warn" : undefined}>{f.sanity ? (f.sanity.passed ? "Passed" : "Failed") : ""}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      <details className="fold close-numbers">
        <summary><IconChevronRight size={13} className="fold-caret" />The numbers behind it</summary>
        <dl className="facts">
          <div className="facts-row"><dt>Same next token</dt><dd>How often the smaller copy's most likely next token matches the full model's.</dd></div>
          <div className="facts-row"><dt>Divergence</dt><dd>Average KL divergence from the full model: 0 is identical, higher is further apart.</dd></div>
          <div className="facts-row"><dt>Same first tokens</dt><dd>Greedy replies whose opening tokens match exactly.</dd></div>
          {typeof doc.eval_context === "number" && (
            <div className="facts-row">
              <dt>Window</dt>
              <dd>
                {doc.eval_context.toLocaleString()} tokens
                {typeof doc.requested_context === "number" ? ` (asked ${doc.requested_context.toLocaleString()})` : ""}
                {doc.kv_quant != null ? `, KV cache in ${showValue(doc.kv_quant)}` : ""}
              </dd>
            </div>
          )}
          {doc.runtime && (
            <div className="facts-row">
              <dt>Run with</dt>
              <dd>{doc.runtime in TARGETS ? `${TARGETS[doc.runtime as Target].runs} (${doc.runtime})` : doc.runtime}</dd>
            </div>
          )}
          {files.map((f) => {
            const prefix = files.length > 1 ? `${entryLabel(f)} ` : "";
            const measured = f.measured_on ? [f.measured_on.backends, f.measured_on.device].filter((x): x is string => Boolean(x)).join(" · ") : "";
            return (
              <div key={`${f.file ?? entryLabel(f)}-meta`} style={{ display: "contents" }}>
                {measured && <div className="facts-row"><dt>{prefix ? `${prefix}measured on` : "Measured on"}</dt><dd>{measured}{typeof f.measured_on?.threads === "number" ? ` (${f.measured_on.threads} threads)` : ""}</dd></div>}
                {f.kld_engine && <div className="facts-row"><dt>{prefix}KLD engine</dt><dd className="mono">{f.kld_engine}</dd></div>}
                {f.rollout_engine && <div className="facts-row"><dt>{prefix}Rollout engine</dt><dd className="mono">{f.rollout_engine}</dd></div>}
                {(["kld_mean", "kld_stderr", "kld_max", "delta_ppl", "top_token_agreement", "top_token_agreement_stderr", "tokens_scored", "prompt_tokens_per_second", "generated_tokens_per_second"] as const)
                  .filter((k) => (k === "kld_stderr" || k === "kld_max" || everySetting) && typeof f[k] === "number")
                  .map((k) => <div key={`${f.file}-${k}`} className="facts-row"><dt className="mono">{prefix}{k}</dt><dd className="mono">{formatNumber(f[k] as number)}</dd></div>)}
              </div>
            );
          })}
        </dl>
      </details>
    </section>
  );
}

const STATE_MARK: Record<string, { mark: string; word: string; cls: string }> = {
  waiting: { mark: "○", word: "Waiting", cls: "is-waiting" },
  running: { mark: "●", word: "Running", cls: "is-now" },
  done: { mark: "✓", word: "Done", cls: "is-done" },
  resumed: { mark: "✓", word: "Done earlier", cls: "is-done" },
  failed: { mark: "✕", word: "Failed", cls: "is-failed" },
  stopped: { mark: "○", word: "Stopped", cls: "is-stopped" },
};

export function StageList({ plan }: { plan: PipelinePlan }) {
  return (
    <ol className="stage-list" aria-label="Steps">
      {plan.stages.map((s) => {
        const st = STATE_MARK[s.state] ?? STATE_MARK.waiting;
        const detail = stageDetail(s);
        return (
          <li key={s.stage_id} className={`stage ${st.cls}`}>
            <span className="stage-mark" aria-hidden="true">{s.state === "running" ? <span className="stage-spin" /> : st.mark}</span>
            <span className="stage-main">
              <span className="stage-title">{s.index}. {stageTitle(s)}</span>
              {detail && <span className="stage-detail">{detail}</span>}
            </span>
            <span className={`stage-state ${st.cls}`}>{st.word}</span>
          </li>
        );
      })}
    </ol>
  );
}

function RunIt({ path, runtime }: { path: string; runtime: string | null | undefined }) {
  if (path.toLowerCase().endsWith(".json")) return null;
  const gguf = path.toLowerCase().endsWith(".gguf") || runtime === "gguf";
  const line = gguf ? null : runtime === "mlx" ? `mlx_lm.chat --model ${JSON.stringify(path)}` : runtime === "vllm" || runtime === "compressed-tensors" ? `vllm serve ${JSON.stringify(path)}` : null;
  const words = gguf
    ? "Open the file in LM Studio, or add it to Ollama with the Modelfile beside it (ollama create NAME -f Modelfile)."
    : runtime === "mlx" ? "Open the folder in LM Studio on a Mac, or chat with it in mlx-lm:"
    : runtime === "vllm" || runtime === "compressed-tensors" ? "Serve the folder with vLLM on an NVIDIA GPU:" : null;
  if (!words) return null;
  return (
    <div className="run-it">
      <p className="muted">{words}</p>
      {line && <span className="export-run"><code>{line}</code><CopyButton text={line} className="link" /></span>}
    </div>
  );
}

export function ShrinkResult({ job, onResume }: { job: JobSummary; onResume: () => void }) {
  const { go, say, jobs } = useApp();
  const reading = readRun(job);
  const { docs, error } = useJobDocuments(job);
  const again = useTryAgain(job);
  const plan = docs?.pipeline ?? null;
  const close = docs?.quantized ?? null;
  const first = pipelineRoot(job, jobs);
  const req = ((first ?? job).request || {}) as Record<string, unknown>;
  const pipeline = first !== null || plan !== null;
  const model = typeof req.model === "string" ? req.model : plan?.model ?? null;
  const evalOnly = isEvalOnlyShrink(job, plan);
  const evalStages = (plan?.stages ?? []).filter((s) => s.kind === "eval_quantized" || s.kind === "eval");
  const checkedStage = (close?.stage ? evalStages.find((s) => s.stage_id === close.stage) : null) ?? evalStages[evalStages.length - 1] ?? null;
  const nonEmpty = (v: unknown) => (typeof v === "string" && v.trim() ? v : null);
  const matchedId = checkedStage?.stage_id ?? close?.stage ?? null;
  const recSteps = Array.isArray(job.pipeline_steps) ? job.pipeline_steps : (Array.isArray(docs?.receipt?.pipeline_steps) ? (docs.receipt.pipeline_steps as PipelineStepSummary[]) : []);
  const matchedStep = matchedId ? recSteps.find((s) => s.step_id === matchedId) : null;
  const originalPath = judgesCopy(job) ? nonEmpty(req.against) : (nonEmpty(checkedStage?.config?.against) ?? nonEmpty(matchedStep?.metrics?.against) ?? nonEmpty((close as { against?: unknown } | null)?.against) ?? nonEmpty(close?.reference?.model) ?? model);
  const original = originalPath ? modelWords(originalPath, jobs, job.id) : null;
  const comparedCopy = judgesCopy(job)
    ? (typeof req.artifact === "string" ? req.artifact : null)
    : (typeof checkedStage?.config?.model === "string" && checkedStage.config.model && !checkedStage.config.model.toLowerCase().endsWith(".json") ? checkedStage.config.model : null);
  const copyPath = evalOnly ? comparedCopy : (job.artifact?.path ?? null);
  const runtime = close?.runtime ?? plan?.final_artifact_kind ?? null;
  const failedStage = plan?.stages.find((s) => s.state === "failed" || s.state === "stopped") ?? null;
  const madeSoFar = reading.ended !== "completed" && reading.phase === "ended"
    ? [...(plan?.stages ?? [])].reverse().find((s) => (s.kind === "quantize" || s.kind === "export") && (s.state === "done" || s.state === "resumed") && s.output_artifact) ?? null
    : null;
  const hasCheck = Boolean(checkedStage);

  usePrimary(
    reading.phase !== "ended" ? null : reading.canResume ? "Resume" : evalOnly ? "Check Again" : pipeline ? "Shrink Again" : null,
    () => (reading.canResume ? onResume() : go(againPlace(job, plan, jobs))),
  );

  const copySize = (!evalOnly ? job.artifact?.size_bytes : undefined) ?? (copyPath ? jobs.find((j) => j.id !== job.id && j.artifact?.path === copyPath)?.artifact?.size_bytes ?? null : null);
  const sub = [model ? modelWords(model, jobs, job.id) : original, job.finished_at ? `ended ${formatWhen(job.finished_at)}` : null, took(job.started_at, job.finished_at) ? `took ${took(job.started_at, job.finished_at)}` : null].filter(Boolean).join(" · ");

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>{job.project ? `${job.project} — ` : ""}{runName(job)}</h1>
          <p className="subline">{sub}</p>
        </div>
      </header>
      {reading.phase !== "ended" && (
        <section className="verdict" aria-label="Result">
          <div className="verdict-row"><Mark tone="neutral" /><h2 className="verdict-headline">The result comes when every step ends</h2></div>
          <p className="verdict-prose"><button type="button" className="link" onClick={() => go({ to: "run", jobId: job.id, stage: "training" })}>Watch it run</button></p>
        </section>
      )}
      {reading.phase === "ended" && (reading.ended === "refused" || reading.ended === "failed" || reading.ended === "cancelled" || reading.ended === "lost") && (
        <section className="verdict" aria-label="Result">
          <div className="verdict-row">
            <Mark tone={reading.tone === "bad" ? "bad" : "neutral"} />
            <h2 className="verdict-headline">{failedStage ? `${reading.headline} at step ${failedStage.index}, ${stageTitle(failedStage).toLowerCase()}` : reading.headline}</h2>
          </div>
          {reading.canResume && <p className="verdict-prose">The steps it finished are kept, so Resume carries on from the step that did not.</p>}
          {reading.reason && <p className="verdict-prose">{reading.reason}</p>}
          {docs?.refusal && (reading.ended === "refused" || reading.ended === "failed") && <Refusal record={docs.refusal} where={reading.ended === "refused" ? "start" : "stopped"} retry={again} />}
        </section>
      )}
      {madeSoFar?.output_artifact && (
        <section className="panel">
          <div className="panel-head"><h2>Made Before It Stopped</h2></div>
          <div className="list"><div className="list-row">
            <span className="list-main">
              <span className="cell-strong">{stageTitle(madeSoFar)}</span>
              <code className="path-text truncate" title={madeSoFar.output_artifact}><bdi>{madeSoFar.output_artifact}</bdi></code>
            </span>
            <PathAction path={madeSoFar.output_artifact} onError={(m) => say(m)} pathShown />
          </div></div>
        </section>
      )}
      {reading.ended === "completed" && !reading.unverified && close && <CloseVerdict doc={close} size={copySize} original={original} />}
      {reading.ended === "completed" && (reading.unverified || (!close && docs && pipeline)) && (
        <section className="verdict" aria-label="Result">
          <div className="verdict-row"><Mark tone={reading.unverified ? "bad" : "neutral"} /><h2 className="verdict-headline">{reading.unverified ? "Record does not verify" : "Every step finished"}</h2></div>
          <p className="verdict-prose">{reading.unverified ? "This pipeline's record does not verify against the files it rests on, so none of its figures are shown." : hasCheck ? "Its comparison with the full model was not found." : "It was not compared with the full model. Add an evaluation step to compare it."}</p>
        </section>
      )}
      {reading.ended === "completed" && !reading.unverified && copyPath && (
        <section className="panel">
          <div className="panel-head"><h2>{evalOnly ? "The Smaller Copy Compared" : "The Smaller Copy"}</h2>{copySize != null && <span className="muted">{formatBytes(copySize)}</span>}</div>
          <div className="list"><div className="list-row">
            <span className="list-main">
              <span className="cell-strong">{runtime && runtime in TARGETS ? `${cap(TARGETS[runtime as Target].runs)} for ${TARGETS[runtime as Target].forWords}` : lastPart(copyPath)}</span>
              <code className="path-text truncate" title={copyPath}><bdi>{copyPath}</bdi></code>
            </span>
            <PathAction path={copyPath} onError={(m) => say(m)} pathShown />
            {!evalOnly && <DownloadButton job={job} />}
          </div></div>
          {pipeline && !evalOnly && <RunIt path={copyPath} runtime={runtime} />}
        </section>
      )}
      {plan && plan.stages.length > 0 && <section className="panel"><div className="panel-head"><h2>Steps</h2></div><StageList plan={plan} /></section>}
      {error && <p className="muted note">{error}</p>}
    </div>
  );
}

export function ShrinkSetup({ job }: { job: JobSummary }) {
  const { go, everySetting, jobs } = useApp();
  const { docs } = useJobDocuments(job);
  const reading = readRun(job);
  const first = pipelineRoot(job, jobs);
  const req = ((first ?? job).request || {}) as Record<string, unknown>;
  const plan = docs?.pipeline ?? null;
  const pipeline = first !== null;
  const named = (v: unknown, fallback: string): [string, string] => {
    if (typeof v !== "string" || !v) return [fallback, fallback];
    if (v === SAMPLE_ID || SAMPLE_FILE.test(v)) return ["The built-in sample questions", v];
    const maker = jobs.find((j) => j.id !== job.id && v.includes(`/${j.id}/`));
    return maker ? [`${maker.project ? `${maker.project} · ` : ""}${runName(maker)}`, v] : [v.startsWith("/") || v.includes("\\") ? lastPart(v) : v, v];
  };
  const rows: [string, [string, string]][] = pipeline
    ? [["Model", named(req.model ?? plan?.model, "The recipe's own")], ["Recipe", named(typeof req.recipe === "string" ? req.recipe : null, "Steps chosen here")], ["Checked on", named(req.eval_data ?? plan?.eval_data, "Its held-back examples")], ["Tuned on", named(req.data ?? plan?.calibration_data, "No examples")]]
    : [["Smaller copy", named(req.artifact, "")], ["Full model", named(req.against, "")], ["Checked on", named(req.data, "Its held-back examples")]];
  return (
    <div className="view">
      <header className="view-head">
        <div><h1>{job.project ? `${job.project} — ` : ""}{runName(job)}</h1><p className="subline">How it was set up.</p></div>
        {reading.phase === "ended" && <button type="button" className="btn" onClick={() => go(againPlace(job, plan, jobs))}>{pipeline && !isEvalOnlyShrink(job, plan) ? "Shrink Again…" : "Check Again…"}</button>}
      </header>
      <div className="group">{rows.map(([label, [value, whole]]) => <div key={label} className="g-row"><span className="g-label">{label}</span><span className="g-val truncate" title={whole}>{value}</span></div>)}</div>
      {plan && plan.stages.length > 0 && <section className="panel"><div className="panel-head"><h2>Steps</h2></div><StageList plan={plan} /></section>}
      {everySetting && docs?.recipe && <section className="panel"><div className="panel-head"><h2>Recipe File</h2></div><pre className="code">{docs.recipe}</pre></section>}
    </div>
  );
}

const issueText = (issue: CompatFinding) => stripPaths(issueWords(issue));

export function CheckResult({
  result, refusal, error, checking, actions, quiet = false, waiting,
}: {
  result: ValidateResponse | null; refusal: RefusalRecord | null; error: unknown; checking: boolean;
  actions: (issue: CompatFinding) => { label: string; run: () => void } | null; quiet?: boolean; waiting?: string;
}) {
  const { everySetting } = useApp();
  if (refusal) {
    const issues = ((refusal.facts?.issues as CompatFinding[] | undefined) ?? []).filter((i) => i.state === "incompatible");
    const unique = issues.map(actions).filter((a): a is { label: string; run: () => void } => a !== null).filter((a, i, arr) => arr.findIndex((b) => b.label === a.label) === i);
    return (
      <Refusal record={issues.length > 0 ? { ...refusal, plain: "", message: "" } : refusal} where={{ failed: "These steps can't run" }}>
        {issues.length > 0 && (
          <ul className="refusal-list">
            {issues.map((i) => (
              <li key={`${i.block}-${i.code}`}>
                {issueText(i)}
                {everySetting && <span className="muted mono issue-raw"> {i.code}: {stripPaths(stripMarks(i.message))} {stripPaths(stripMarks(i.remedy ?? ""))}</span>}
              </li>
            ))}
          </ul>
        )}
        {unique.length > 0 && <div className="refusal-actions">{unique.map((a) => <button key={a.label} type="button" className="btn btn-sm" onClick={a.run}>{a.label}</button>)}</div>}
      </Refusal>
    );
  }
  if (error) return <Failure error={error} where={{ failed: "Can't check these steps" }} />;
  if (!result) return checking && !quiet ? <p className="muted note">Checking that the steps fit together…</p> : null;
  const notes = (result.issues ?? []).filter((i) => i.state === "degraded");
  if (quiet && notes.length === 0) return null;
  return (
    <div className="check-ok" role="status">
      {!quiet && (checking ? <p className="tone-good">Checking…</p> : waiting ? <p className="muted">These steps fit together. {waiting}</p> : <p className="tone-good">These steps fit together and can run on this computer.</p>)}
      {notes.length > 0 && <ul className="plain-list">{notes.map((i) => <li key={`${i.block}-${i.code}`} className="tone-warn">{issueText(i)}</li>)}</ul>}
    </div>
  );
}

export function usePipelineCheck(body: Record<string, unknown> | null): {
  check: { result: ValidateResponse | null; refusal: RefusalRecord | null; error: unknown };
  checking: boolean;
} {
  const { client, usable } = useApp();
  const [check, setCheck] = useState<{ result: ValidateResponse | null; refusal: RefusalRecord | null; error: unknown }>({ result: null, refusal: null, error: null });
  const [checking, setChecking] = useState(false);
  const key = body ? JSON.stringify(body) : "";
  useEffect(() => {
    if (!key) { setCheck({ result: null, refusal: null, error: null }); setChecking(false); return; }
    const payload = JSON.parse(key) as Record<string, unknown>;
    let live = true;
    setChecking(true);
    const t = setTimeout(() => {
      client.validatePipeline(payload).then(
        (r) => {
          if (!live) return;
          setChecking(false);
          if (r.ok) setCheck({ result: r, refusal: null, error: null });
          else setCheck({ result: null, refusal: r.refused ?? { code: "refused", message: r.errors[0] ?? "" }, error: null });
        },
        (err) => {
          if (!live) return;
          setChecking(false);
          if (err instanceof ApiError && err.refusal) setCheck({ result: null, refusal: err.refusal, error: null });
          else setCheck({ result: null, refusal: null, error: err });
        },
      );
    }, 400);
    return () => { live = false; clearTimeout(t); };
  }, [client, key, usable]);
  return { check, checking };
}
