// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// A smaller copy of a model and how close it stays to the full one: the comparison's verdict
// (`quantized.json`, read only once its digest is checked by the server), a pipeline's steps as
// they run, and the result page of a pipeline or a comparison. Every figure is the record's own;
// nothing is scored or ranked in the page.

import { useEffect, useState } from "react";
import { ApiError } from "../api";
import { CopyButton } from "../chat/Markdown";
import { closeFacts, entryLabel, issueWords, judgesCopy, percent, pipelineRoot, SAMPLE as SAMPLE_ID, SAMPLE_FILE, stageDetail, stageTitle, stepsOf, stripMarks, TARGETS, type Target } from "../compress";
import { useApp, usePrimary } from "../context";
import { readRun, runName } from "../run";
import { showValue } from "../settings";
import { errorText, formatBytes, formatNumber, formatWhen, lastPart, modelShort, stripPaths, took } from "../strings";
import type { CompatIssue, JobDocuments, JobSummary, PipelinePlan, Place, QuantizedDocument, QuantizedEntry, RefusalRecord, ValidateResponse } from "../types";
import { IconAlert, IconCheck, IconChevronRight, IconCompare, IconX } from "./Icons";
import { agentVerdictSummary, longContextSummary } from "./ExportQuality";
import { PathAction } from "./PathAction";
import { Failure, Refusal, useTryAgain } from "./Refusal";

/** A model as a person knows it: one of this app's runs (its own model, or a file one of its
 * exports or smaller copies made) by its project and run; a Hugging Face name or folder by its
 * last part. */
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

/** Where Shrink Again (or Check Again) starts: Shrink a Model from this job; for a pipeline
 * with a step its steps cannot show (training, refusal removal, a draft head), Run a Recipe File
 * with its recipe, as Train Again runs one. */
export function againPlace(job: JobSummary, plan: PipelinePlan | null, jobs: readonly JobSummary[]): Place {
  const root = pipelineRoot(job, jobs);
  const fromCatalog = typeof (root?.request || {}).recipe === "string";
  if (root && plan && !fromCatalog && stepsOf(plan.stages) === null) return { to: "setup", project: job.project ?? null, kind: "recipe", from: root.id };
  return { to: "setup", project: job.project ?? null, kind: "compress", from: job.id };
}

function capitalized(text: string): string {
  return text ? text[0].toUpperCase() + text.slice(1) : text;
}

/** A job's records, read again whenever it changes state. */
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
    return () => {
      live = false;
    };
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

/** The figures of one compared file, as tiles. */
function Figures({ entry, size }: { entry: QuantizedEntry; size: number | null }) {
  const div = entry.divergence_at_32;
  const n = div?.n_prompts ?? 0;
  const tiles: { label: string; value: string; note?: string; tone?: string }[] = [];
  if (typeof entry.top_token_agreement === "number") tiles.push({ label: "Same next token", value: percent(entry.top_token_agreement), note: "of the time, on the examples it was checked on" });
  if (n > 0) {
    const same = n - (div?.divergent_prompts ?? 0);
    tiles.push({ label: `Same first ${div?.rollout_tokens ?? 32} tokens of reply`, value: `${same} of ${n}`, note: "questions" });
  }
  if (typeof entry.kld_mean === "number") {
    const spread = typeof entry.kld_stderr === "number" ? ` ± ${formatNumber(entry.kld_stderr)}` : "";
    tiles.push({ label: "Divergence", value: `${formatNumber(entry.kld_mean)}${spread}`, note: "0 means it predicts exactly as the full model" });
  }
  if (entry.sanity && typeof entry.sanity.passed === "boolean")
    tiles.push({ label: "Reply check", value: entry.sanity.passed ? "Passed" : "Failed", tone: entry.sanity.passed ? undefined : "tone-warn" });
  if (size !== null) tiles.push({ label: "Size", value: formatBytes(size) });
  if (typeof entry.generated_tokens_per_second === "number") {
    const on = entry.measured_on?.backends;
    tiles.push({
      label: "Speed",
      value: `${Math.round(entry.generated_tokens_per_second).toLocaleString()}`,
      note: `tokens a second as it writes${on ? ` on ${on}` : ""}`,
    });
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

/** The record's integrity problems in plain words. */
function problemWords(p: string): string {
  const m = /^(.+?): (recorded sha256:\S+, found sha256:\S+|missing|unreadable.*|holds no object)$/.exec(p);
  if (!m) return stripPaths(p);
  const file = m[1].split(/[\\/]/).pop() || m[1];
  if (m[2] === "missing") return `${file} is missing.`;
  if (m[2].startsWith("unreadable") || m[2] === "holds no object") return `${file} cannot be read.`;
  return `${file} has changed since the comparison was written.`;
}

interface VerdictProps {
  doc: QuantizedDocument;
  /** The smaller copy's size, where the job knows it. */
  size?: number | null;
  /** What it was compared with, in words (`modelWords`). */
  original?: string | null;
}

/** How close a smaller copy stays to its full model, read like the app's other verdicts: one
 * headline, what was measured in sentences, the figures, and the raw numbers folded below. */
export function CloseVerdict({ doc, size = null, original = null }: VerdictProps) {
  const { everySetting } = useApp();
  const files = doc.files ?? [];
  const full = original ?? "the full model";
  if (doc.integrity_problems.length > 0) {
    return (
      <section className="verdict" aria-label="How close it stays">
        <div className="verdict-row">
          <Mark tone="bad" />
          <h2 className="verdict-headline">The comparison does not verify</h2>
        </div>
        <div className="verdict-prose">
          <p>This comparison cannot be checked against the file it was written to, so none of its figures are shown.</p>
          <ul className="plain-list">
            {[...new Set(doc.integrity_problems.map(problemWords))].map((p) => (
              <li key={p}>{p}</li>
            ))}
          </ul>
        </div>
      </section>
    );
  }
  if (files.length === 0) {
    return (
      <section className="verdict" aria-label="How close it stays">
        <div className="verdict-row">
          <Mark tone="neutral" />
          <h2 className="verdict-headline">Nothing was compared</h2>
        </div>
      </section>
    );
  }
  const lead = files[0];
  const facts = closeFacts(lead);
  const failed = files.some((f) => f.sanity?.passed === false);
  const rows = typeof doc.rows === "number" ? doc.rows : lead.rows;
  const longCtxLine = longContextSummary(lead.long_context_recall ?? doc.long_context_recall, everySetting);
  const agentLine = agentVerdictSummary(lead.agent_verdict ?? doc.agent_verdict, everySetting);
  const honestyNotes = [
    ...new Set(
      (files.length === 1 ? [lead] : files)
        .flatMap((f) => [f.speed_note, ...(f.notes ?? [])])
        .filter((n): n is string => typeof n === "string" && n.trim().length > 0)
        .map((n) => stripPaths(n.trim())),
    ),
  ];
  return (
    <section className="verdict" aria-label="How close it stays">
      <div className="verdict-row">
        <Mark tone={failed ? "warn" : "neutral"} />
        <h2 className="verdict-headline">
          {failed ? "Its replies failed the check" : files.length > 1 ? "How close each smaller file stays" : facts.headline ?? "Compared with the full model"}
        </h2>
      </div>
      {files.length === 1 ? (
        <div className="verdict-prose">
          <p>
            Compared with {full}
            {typeof rows === "number" ? ` on ${rows} examples` : ""}
            {failed && facts.headline ? `: it ${facts.headline[0].toLowerCase()}${facts.headline.slice(1)}.` : "."}
            {facts.replies ? ` ${facts.replies}` : ""}
          </p>
          {facts.check && <p className={facts.check.passed ? undefined : "tone-warn"}>{facts.check.words}</p>}
          {longCtxLine && <p>{longCtxLine}</p>}
          {agentLine && <p className={agentLine.warn ? "tone-warn" : undefined}>{agentLine.text}</p>}
          {failed && <p>A copy whose replies fail the check is not ready to use; try a larger size.</p>}
          {honestyNotes.map((note) => (
            <p key={note} className="muted">
              {note}
            </p>
          ))}
        </div>
      ) : (
        <div className="verdict-prose">
          <p>
            Compared with {full}
            {typeof rows === "number" ? ` on ${rows} examples` : ""}, each file on its own.
          </p>
          {honestyNotes.map((note) => (
            <p key={note} className="muted">
              {note}
            </p>
          ))}
        </div>
      )}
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
                      {typeof f.kld_mean === "number"
                        ? `${formatNumber(f.kld_mean)}${typeof f.kld_stderr === "number" ? ` ± ${formatNumber(f.kld_stderr)}` : ""}`
                        : ""}
                    </td>
                    <td className={f.sanity?.passed === false ? "tone-warn" : undefined}>{f.sanity ? (f.sanity.passed ? "Passed" : "Failed") : ""}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      <details className="fold close-numbers">
        <summary>
          <IconChevronRight size={13} className="fold-caret" />
          The numbers behind it
        </summary>
        <dl className="facts">
          <div className="facts-row">
            <dt>Same next token</dt>
            <dd>How often the smaller copy's most likely next token is the full model's, token by token over the examples' text.</dd>
          </div>
          <div className="facts-row">
            <dt>Divergence</dt>
            <dd>The average KL divergence of its predictions from the full model's: 0 when they predict the same, higher the further apart.</dd>
          </div>
          <div className="facts-row">
            <dt>Same first tokens</dt>
            <dd>Each model answers the same questions greedily; this counts the replies whose first tokens match exactly. Small differences add up over a reply, so this falls faster than the others.</dd>
          </div>
          {typeof doc.eval_context === "number" && (
            <div className="facts-row">
              <dt>Window</dt>
              <dd>
                {doc.eval_context.toLocaleString()} tokens at a time
                {typeof doc.requested_context === "number"
                  ? ` (asked for ${doc.requested_context.toLocaleString()}; ${doc.requested_context > doc.eval_context ? (doc.eval_context >= 2048 ? "the comparison reads at most 2,048 at a time" : "its examples fill no more") : "the comparison reads at least 128"})`
                  : ""}
                {doc.kv_quant != null ? `, conversation memory in ${showValue(doc.kv_quant)}` : ""}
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
            const measured = f.measured_on;
            const measuredText = measured
              ? [measured.backends, measured.device].filter((part): part is string => typeof part === "string" && part.length > 0).join(" · ")
              : "";
            return (
              <div key={`${f.file ?? entryLabel(f)}-meta`} style={{ display: "contents" }}>
                {measuredText && (
                  <div className="facts-row">
                    <dt>{prefix ? `${prefix}measured on` : "Measured on"}</dt>
                    <dd>
                      {measuredText}
                      {typeof measured?.threads === "number" ? ` (${measured.threads} threads)` : ""}
                    </dd>
                  </div>
                )}
                {f.kld_engine && (
                  <div className="facts-row">
                    <dt>{prefix ? `${prefix}KLD engine` : "KLD engine"}</dt>
                    <dd className="mono">{f.kld_engine}</dd>
                  </div>
                )}
                {f.rollout_engine && (
                  <div className="facts-row">
                    <dt>{prefix ? `${prefix}rollout engine` : "Rollout engine"}</dt>
                    <dd className="mono">{f.rollout_engine}</dd>
                  </div>
                )}
                {typeof f.kld_stderr === "number" && (
                  <div className="facts-row">
                    <dt className="mono">{prefix}kld_stderr</dt>
                    <dd className="mono">{formatNumber(f.kld_stderr)}</dd>
                  </div>
                )}
                {typeof f.kld_max === "number" && (
                  <div className="facts-row">
                    <dt className="mono">{prefix}kld_max</dt>
                    <dd className="mono">{formatNumber(f.kld_max)}</dd>
                  </div>
                )}
                {(["kld_mean", "delta_ppl", "top_token_agreement", "top_token_agreement_stderr", "tokens_scored", "prompt_tokens_per_second", "generated_tokens_per_second"] as const)
                  .filter((k) => everySetting && typeof f[k] === "number")
                  .map((k) => (
                    <div key={`${f.file}-${k}`} className="facts-row">
                      <dt className="mono">
                        {prefix}
                        {k}
                      </dt>
                      <dd className="mono">{formatNumber(f[k] as number)}</dd>
                    </div>
                  ))}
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

/** A pipeline's steps in order, each with how far it got. */
export function StageList({ plan }: { plan: PipelinePlan }) {
  return (
    <ol className="stage-list" aria-label="Steps">
      {plan.stages.map((s) => {
        const st = STATE_MARK[s.state] ?? STATE_MARK.waiting;
        const detail = stageDetail(s);
        return (
          <li key={s.stage_id} className={`stage ${st.cls}`}>
            <span className="stage-mark" aria-hidden="true">
              {s.state === "running" ? <span className="stage-spin" /> : st.mark}
            </span>
            <span className="stage-main">
              <span className="stage-title">
                {s.index}. {stageTitle(s)}
              </span>
              {detail && <span className="stage-detail">{detail}</span>}
            </span>
            <span className={`stage-state ${st.cls}`}>{st.word}</span>
          </li>
        );
      })}
    </ol>
  );
}

/** How to run a smaller copy where it was made for, with the line to copy. */
export function RunIt({ path, runtime }: { path: string; runtime: string | null | undefined }) {
  const gguf = path.toLowerCase().endsWith(".gguf") || runtime === "gguf";
  const line = gguf
    ? null
    : runtime === "mlx"
      ? `mlx_lm.chat --model ${JSON.stringify(path)}`
      : runtime === "vllm" || runtime === "compressed-tensors"
        ? `vllm serve ${JSON.stringify(path)}`
        : null;
  const words = gguf
    ? "Open the file in LM Studio, or add it to Ollama with the Modelfile beside it (ollama create NAME -f Modelfile)."
    : runtime === "mlx"
      ? "Open the folder in LM Studio on a Mac, or chat with it in mlx-lm:"
      : runtime === "vllm" || runtime === "compressed-tensors"
        ? "Serve the folder with vLLM on a computer with an NVIDIA graphics card:"
        : null;
  if (!words) return null;
  return (
    <div className="run-it">
      <p className="muted">{words}</p>
      {line && (
        <span className="export-run">
          <code>{line}</code>
          <CopyButton text={line} className="link" />
        </span>
      )}
    </div>
  );
}

/** The result of a pipeline (a smaller copy made in steps) or of a comparison of a smaller copy
 * with its full model: the comparison's verdict, the smaller copy and how to run it, the steps. */
export function ShrinkResult({ job, onResume }: { job: JobSummary; onResume: () => void }) {
  const { go, say, jobs } = useApp();
  const reading = readRun(job);
  const { docs, error } = useJobDocuments(job);
  const again = useTryAgain(job);
  const plan = docs?.pipeline ?? null;
  const close = docs?.quantized ?? null;
  // A Resume reads as the pipeline it carried on: that one's request says what it was given.
  const first = pipelineRoot(job, jobs);
  const req = ((first ?? job).request || {}) as Record<string, unknown>;
  const pipeline = first !== null || plan !== null;
  const model = typeof req.model === "string" ? req.model : plan?.model ?? null;
  const originalPath = judgesCopy(job) ? (typeof req.against === "string" ? req.against : null) : model;
  const original = originalPath ? modelWords(originalPath, jobs, job.id) : null;
  const copyPath = job.artifact?.path ?? (judgesCopy(job) && typeof req.artifact === "string" ? req.artifact : null);
  const runtime = close?.runtime ?? plan?.final_artifact_kind ?? null;
  const failedStage = plan?.stages.find((s) => s.state === "failed" || s.state === "stopped") ?? null;
  // What a pipeline that ended early made before it stopped: its last finished shrink step's copy.
  const madeSoFar =
    reading.ended !== "completed" && reading.phase === "ended"
      ? [...(plan?.stages ?? [])].reverse().find((s) => s.kind === "export" && (s.state === "done" || s.state === "resumed") && s.output_artifact) ?? null
      : null;
  const hasCheck = Boolean(plan?.stages.some((s) => s.kind === "eval"));

  usePrimary(
    reading.phase !== "ended" ? null : reading.canResume ? "Resume" : pipeline ? "Shrink Again" : judgesCopy(job) ? "Check Again" : null,
    () => (reading.canResume ? onResume() : go(againPlace(job, plan, jobs))),
  );

  // A check's copy is one this app made, where a job's artifact is it: its size is that job's.
  const copySize = job.artifact?.size_bytes ?? (copyPath ? jobs.find((j) => j.id !== job.id && j.artifact?.path === copyPath)?.artifact?.size_bytes ?? null : null);
  const sub = [
    model ? modelWords(model, jobs, job.id) : original,
    job.finished_at ? `ended ${formatWhen(job.finished_at)}` : null,
    took(job.started_at, job.finished_at) ? `took ${took(job.started_at, job.finished_at)}` : null,
  ]
    .filter(Boolean)
    .join(" · ");

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>
            {job.project ? `${job.project} — ` : ""}
            {runName(job)}
          </h1>
          <p className="subline">{sub}</p>
        </div>
      </header>

      {reading.phase !== "ended" && (
        <section className="verdict" aria-label="Result">
          <div className="verdict-row">
            <Mark tone="neutral" />
            <h2 className="verdict-headline">The result comes when every step ends</h2>
          </div>
          <p className="verdict-prose">
            <button type="button" className="link" onClick={() => go({ to: "run", jobId: job.id, stage: "training" })}>
              Watch it run
            </button>
          </p>
        </section>
      )}

      {reading.phase === "ended" && (reading.ended === "refused" || reading.ended === "failed" || reading.ended === "cancelled" || reading.ended === "lost") && (
        <section className="verdict" aria-label="Result">
          <div className="verdict-row">
            <Mark tone={reading.tone === "bad" ? "bad" : "neutral"} />
            <h2 className="verdict-headline">
              {failedStage ? `${reading.headline} at step ${failedStage.index}, ${stageTitle(failedStage).toLowerCase()}` : reading.headline}
            </h2>
          </div>
          {reading.canResume && <p className="verdict-prose">The steps it finished are kept, so Resume carries on from the step that did not.</p>}
          {reading.reason && <p className="verdict-prose">{reading.reason}</p>}
          {docs?.refusal && (reading.ended === "refused" || reading.ended === "failed") && (
            <Refusal record={docs.refusal} where={reading.ended === "refused" ? "start" : "stopped"} retry={again} />
          )}
        </section>
      )}

      {madeSoFar?.output_artifact && (
        <section className="panel">
          <div className="panel-head">
            <h2>Made Before It Stopped</h2>
          </div>
          <div className="list">
            <div className="list-row">
              <span className="list-main">
                <span className="cell-strong">
                  {stageTitle(madeSoFar)}
                  {plan?.stages.some((s) => s.kind === "eval" && s.index > madeSoFar.index && (s.state === "done" || s.state === "resumed")) ? "" : ", not yet compared with the full model"}
                </span>
                <code className="path-text truncate" title={madeSoFar.output_artifact}>
                  <bdi>{madeSoFar.output_artifact}</bdi>
                </code>
              </span>
              <PathAction path={madeSoFar.output_artifact} onError={(m) => say(m)} pathShown />
            </div>
          </div>
        </section>
      )}

      {reading.ended === "completed" && close && <CloseVerdict doc={close} size={copySize} original={original} />}
      {reading.ended === "completed" && !close && docs && pipeline && (
        <section className="verdict" aria-label="Result">
          <div className="verdict-row">
            <Mark tone="neutral" />
            <h2 className="verdict-headline">Every step finished</h2>
          </div>
          <p className="verdict-prose">
            {hasCheck
              ? "Its comparison with the full model was not found, so how close it stays is not known."
              : "It was not compared with the full model, so how close it stays is not known. Add the step Check how close it stays when you shrink it again."}
          </p>
        </section>
      )}

      {reading.ended === "completed" && copyPath && (
        <section className="panel">
          <div className="panel-head">
            <h2>{judgesCopy(job) ? "The Smaller Copy Compared" : "The Smaller Copy"}</h2>
            {copySize != null && <span className="muted">{formatBytes(copySize)}</span>}
          </div>
          <div className="list">
            <div className="list-row">
              <span className="list-main">
                <span className="cell-strong">{runtime && runtime in TARGETS ? `${capitalized(TARGETS[runtime as Target].runs)} for ${TARGETS[runtime as Target].forWords}` : lastPart(copyPath)}</span>
                <code className="path-text truncate" title={copyPath}>
                  <bdi>{copyPath}</bdi>
                </code>
              </span>
              <PathAction path={copyPath} onError={(m) => say(m)} pathShown />
            </div>
          </div>
          {pipeline && <RunIt path={copyPath} runtime={runtime} />}
        </section>
      )}

      {plan && plan.stages.length > 0 && (
        <section className="panel">
          <div className="panel-head">
            <h2>Steps</h2>
          </div>
          <StageList plan={plan} />
        </section>
      )}

      {error && <p className="muted note">{error}</p>}
    </div>
  );
}

/** How a pipeline or a comparison was set up: its model, its examples, its steps or recipe. */
export function ShrinkSetup({ job }: { job: JobSummary }) {
  const { go, everySetting, jobs } = useApp();
  const { docs } = useJobDocuments(job);
  const reading = readRun(job);
  const first = pipelineRoot(job, jobs);
  const req = ((first ?? job).request || {}) as Record<string, unknown>;
  const plan = docs?.pipeline ?? null;
  const pipeline = first !== null;
  // Each row: what it reads, and the whole value behind it (a path) for hovering.
  const named = (v: unknown, fallback: string): [string, string] => {
    if (typeof v !== "string" || !v) return [fallback, fallback];
    if (v === SAMPLE_ID || SAMPLE_FILE.test(v)) return ["The built-in sample questions", v];
    // A copy one of this app's runs made reads as that run.
    const maker = jobs.find((j) => j.id !== job.id && v.includes(`/${j.id}/`));
    if (maker) return [`${maker.project ? `${maker.project} · ` : ""}${runName(maker)}`, v];
    return [v.startsWith("/") || v.includes("\\") ? lastPart(v) : v, v];
  };
  const rows: [string, [string, string]][] = pipeline
    ? [
        ["Model", named(req.model ?? plan?.model, "The recipe's own")],
        ["Recipe", named(typeof req.recipe === "string" ? req.recipe : null, "Steps chosen here")],
        ["Checked on", named(req.eval_data ?? plan?.eval_data, "Its held-back examples")],
        ["Tuned on", named(req.data ?? plan?.calibration_data, "No examples")],
      ]
    : [
        ["Smaller copy", named(req.artifact, "")],
        ["Full model", named(req.against, "")],
        ["Checked on", named(req.data, "Its held-back examples")],
      ];
  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>
            {job.project ? `${job.project} — ` : ""}
            {runName(job)}
          </h1>
          <p className="subline">
            How it was set up.{reading.phase === "ended" && (pipeline ? " Shrink Again starts a new one from it." : " Check Again starts a new one from it.")}
          </p>
        </div>
        {reading.phase === "ended" && (
          <button type="button" className="btn" onClick={() => go(againPlace(job, plan, jobs))}>
            {pipeline ? "Shrink Again…" : "Check Again…"}
          </button>
        )}
      </header>
      <div className="group">
        {rows.map(([label, [value, whole]]) => (
          <div key={label} className="g-row">
            <span className="g-label">{label}</span>
            <span className="g-val truncate" title={whole}>
              {value}
            </span>
          </div>
        ))}
      </div>
      {plan && plan.stages.length > 0 && (
        <section className="panel">
          <div className="panel-head">
            <h2>Steps</h2>
          </div>
          <StageList plan={plan} />
        </section>
      )}
      {everySetting && docs?.recipe && (
        <section className="panel">
          <div className="panel-head">
            <h2>Recipe File</h2>
          </div>
          <pre className="code">{docs.recipe}</pre>
        </section>
      )}
    </div>
  );
}

/** A compatibility finding in plain words. */
function issueText(issue: CompatIssue): string {
  return stripPaths(issueWords(issue));
}

/** The server's findings for the steps: each step's notes, and what refuses the combination. */
export function CheckResult({
  result,
  refusal,
  error,
  checking,
  actions,
  quiet = false,
  waiting,
}: {
  result: ValidateResponse | null;
  refusal: RefusalRecord | null;
  error: unknown;
  checking: boolean;
  actions: (issue: CompatIssue) => { label: string; run: () => void } | null;
  /** Say nothing while checking or where the steps fit with no caveat (the steps are not shown). */
  quiet?: boolean;
  /** What the steps wait for on this computer though they fit (an add-on a step runs in), said in
   * place of "can run on this computer". */
  waiting?: string;
}) {
  const { everySetting } = useApp();
  if (refusal) {
    const issues = ((refusal.facts?.issues as CompatIssue[] | undefined) ?? []).filter((i) => i.state === "incompatible");
    const fixes = issues.map(actions).filter((a): a is { label: string; run: () => void } => a !== null);
    const unique = fixes.filter((a, i) => fixes.findIndex((b) => b.label === a.label) === i);
    return (
      <Refusal
        // Each finding is listed below in plain words; the record's sentence says the same, so it
        // is said only where there are none.
        record={issues.length > 0 ? { ...refusal, plain: "", message: "" } : refusal}
        where={{ failed: "These steps can't run" }}
      >
        {issues.length > 0 && (
          <ul className="refusal-list">
            {issues.map((i) => (
              <li key={`${i.block}-${i.code}`}>
                {issueText(i)}
                {everySetting && (
                  <span className="muted mono issue-raw">
                    {" "}
                    {i.code}: {stripPaths(stripMarks(i.message))} {stripPaths(stripMarks(i.remedy))}
                  </span>
                )}
              </li>
            ))}
          </ul>
        )}
        {unique.length > 0 && (
          <div className="refusal-actions">
            {unique.map((a) => (
              <button key={a.label} type="button" className="btn btn-sm" onClick={a.run}>
                {a.label}
              </button>
            ))}
          </div>
        )}
      </Refusal>
    );
  }
  if (error) return <Failure error={error} where={{ failed: "Can't check these steps" }} />;
  if (!result) return checking && !quiet ? <p className="muted note">Checking that the steps fit together…</p> : null;
  // An `ordered` finding says the steps are in the order they must be: nothing to warn about.
  const notes = (result.issues ?? []).filter((i) => i.state === "degraded");
  if (quiet && notes.length === 0) return null;
  return (
    <div className="check-ok" role="status">
      {!quiet &&
        (checking ? (
          <p className="tone-good">Checking…</p>
        ) : waiting ? (
          <p className="muted">These steps fit together. {waiting}</p>
        ) : (
          <p className="tone-good">These steps fit together and can run on this computer.</p>
        ))}
      {notes.length > 0 && (
        <ul className="plain-list">
          {notes.map((i) => (
            <li key={`${i.block}-${i.code}`} className="tone-warn">
              {issueText(i)}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** The server's check of a pipeline (`POST /v0/validate`), asked again a moment after `body`
 * changes and once an add-on becomes usable; `null` asks nothing. */
export function usePipelineCheck(body: Record<string, unknown> | null): {
  check: { result: ValidateResponse | null; refusal: RefusalRecord | null; error: unknown };
  checking: boolean;
} {
  const { client, usable } = useApp();
  const [check, setCheck] = useState<{ result: ValidateResponse | null; refusal: RefusalRecord | null; error: unknown }>({ result: null, refusal: null, error: null });
  const [checking, setChecking] = useState(false);
  const key = body ? JSON.stringify(body) : "";
  useEffect(() => {
    if (!body) {
      setCheck({ result: null, refusal: null, error: null });
      setChecking(false);
      return;
    }
    let live = true;
    setChecking(true);
    const t = setTimeout(() => {
      client.validatePipeline(body).then(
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
    return () => {
      live = false;
      clearTimeout(t);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [client, key, usable]);
  return { check, checking };
}
