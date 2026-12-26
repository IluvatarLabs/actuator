// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useMemo, useRef, useState } from "react";
import { CopyButton } from "../chat/Markdown";
import { Chart, formatMetric, measurementName, measurements, type ChartSeries } from "../components/Chart";
import { commandLine } from "../components/Inspector";
import { DownloadButton } from "../components/Download";
import { PathAction } from "../components/PathAction";
import { convertAt, ConvertProgress, convertSubline } from "../components/ConvertProgress";
import { Refusal, refusalCause, useTryAgain } from "../components/Refusal";
import { CloseVerdict, StageList, useJobDocuments } from "../components/ExportWidgets";
import { canTrainAgain, judgesCopy, pipelineRoot } from "../exportHelpers";
import { convertNote, processorNote } from "../components/Sidebar";
import { SurgeryParetoChart } from "../components/SurgeryParetoChart";
import { useApp, usePrimary } from "../context";
import { emptyDraft, reportFile } from "../draft";
import { gettingModel, isRun, KIND_WORDS, PHASE_WORDS, phaseWords, pipelineSteps, readRun, resumeWords, runName } from "../run";
import { showValue } from "../settings";
import { errorText, formatDuration, formatNumber, plural, stripPaths, timeLeft, took, words } from "../strings";
import { IconCheck, IconX } from "../components/Icons";
import type { JobSummary, PhaseRow, PipelineStepSummary, RefusalRecord, SearchTry, SurgeryTrialEvent } from "../types";

/** Colors for overlaid series: the accent, then hues that stay apart in light and dark. */
export const SERIES_COLORS = ["var(--accent)", "var(--series-2)", "var(--series-3)", "var(--series-4)", "var(--series-5)"];

interface TrainingViewProps {
  job: JobSummary;
  onStopKeep: () => void;
  /** A conversion's Stop: it finishes its step, saves its place and ends, to be resumed. */
  onPause: () => void;
  onCancel: () => void;
  onResume: () => void;
}

/** The line a run that trains an agent program prints for the address its model calls go to
 * (`Agent address: http://127.0.0.1:PORT/v1`, a line naming the agent or its proxy with a
 * loopback address): the address, any query left off. */
const AGENT_LINE = /(?:agent|proxy).*?(https?:\/\/(?:127\.0\.0\.1|localhost|\[::1\]):\d{1,5}(?:\/[^\s?#"']*)?)/i;

function agentAddress(lines: string[]): string | null {
  for (const line of lines) {
    const m = AGENT_LINE.exec(line);
    if (m) return m[1].replace(/[.,;:)]+$/, "");
  }
  return null;
}

/** One job's live stream: its log, its logged measurements and phases (`/v0/jobs/{id}/stream`).
 * A conversion resumed in place is the same job run again: its stream starts again with it.
 * `settled` is true once the stream has delivered all it holds for a job that has ended. */
function useJobStream(job: JobSummary) {
  // Counted each time the job goes from ended back to waiting or running (a conversion resumed).
  const runs = useRef({ status: job.status, attempt: 0 });
  if (runs.current.status === "finished" && job.status !== "finished") runs.current.attempt += 1;
  runs.current.status = job.status;
  const attempt = runs.current.attempt;
  const { client, upsertJob } = useApp();
  const [log, setLog] = useState<string[]>([]);
  const [rows, setRows] = useState<Record<string, unknown>[]>([]);
  const [phases, setPhases] = useState<PhaseRow[]>([]);
  const [tries, setTries] = useState<Record<string, unknown>[]>([]);
  const [surgeryTrials, setSurgeryTrials] = useState<SurgeryTrialEvent[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [settled, setSettled] = useState(false);
  // Kept once seen, as the log keeps only its last lines.
  const [agentUrl, setAgentUrl] = useState<string | null>(null);

  useEffect(() => {
    const ctrl = new AbortController();
    let live = true;
    const follow = async () => {
      while (live) {
        // The stream replays the run from its start, so each attempt starts from nothing.
        setLog([]);
        setRows([]);
        setPhases([]);
        setTries([]);
        setSurgeryTrials([]);
        setSettled(false);
        setAgentUrl(null);
        let ended = false;
        try {
          await client.consumeSse(`/v0/jobs/${encodeURIComponent(job.id)}/stream`, {
            signal: ctrl.signal,
            onEvent: (ev) => {
              const data = (ev.data || {}) as Record<string, unknown>;
              if (ev.event === "status" || ev.event === "done") {
                if (data.job) upsertJob(data.job as JobSummary);
                if (ev.event === "done") {
                  ended = true;
                  setSettled(true);
                }
              } else if (ev.event === "log" && Array.isArray(data.lines)) {
                const lines = data.lines as string[];
                setAgentUrl((prev) => prev ?? agentAddress(lines));
                setLog((prev) => (prev.length + lines.length > 4000 ? [...prev, ...lines].slice(-4000) : [...prev, ...lines]));
              } else if (ev.event === "metric" && data.row && typeof data.row === "object") {
                setRows((prev) => [...prev, data.row as Record<string, unknown>]);
              } else if (ev.event === "phase" && data.row && typeof data.row === "object") {
                setPhases((prev) => [...prev, data.row as PhaseRow]);
              } else if (ev.event === "completion" && data.row && typeof data.row === "object") {
                // A learning-by-trying run's latest answers and their scores: the newest few are kept.
                setTries((prev) => [...prev.slice(-(TRIES_KEPT - 1)), data.row as Record<string, unknown>]);
              } else if (
                ev.event === "surgery.trial" &&
                typeof data.trial === "number" &&
                typeof data.behavior_rate === "number" &&
                typeof data.harmless_kl === "number"
              ) {
                const item: SurgeryTrialEvent = {
                  event: "surgery.trial",
                  trial: data.trial,
                  total_trials: typeof data.total_trials === "number" ? data.total_trials : null,
                  behavior_rate: data.behavior_rate,
                  harmless_kl: data.harmless_kl,
                  canary_penalty: typeof data.canary_penalty === "number" ? data.canary_penalty : null,
                  unscored_fraction: typeof data.unscored_fraction === "number" ? data.unscored_fraction : null,
                  pareto_front: Array.isArray(data.pareto_front)
                    ? (data.pareto_front as SurgeryTrialEvent["pareto_front"])
                    : [],
                  params: data.params && typeof data.params === "object" ? (data.params as Record<string, unknown>) : null,
                };
                setSurgeryTrials((prev) => {
                  const idx = prev.findIndex((p) => p.trial === item.trial);
                  if (idx === -1) return [...prev, item];
                  const next = [...prev];
                  next[idx] = item;
                  return next;
                });
              } else if (ev.event === "deleted") {
                ended = true;
                setSettled(true);
              }
            },
          });
          setError(null);
          if (ended || !live) break;
        } catch (err) {
          if (!live || ctrl.signal.aborted) break;
          setError(errorText(err));
        }
        await new Promise((r) => setTimeout(r, 3000));
      }
    };
    void follow();
    return () => {
      live = false;
      ctrl.abort();
    };
  }, [client, job.id, upsertJob, attempt]);

  return { log, rows, phases, tries, surgeryTrials, error, settled, agentUrl };
}

/** The sampled answers kept from the stream (`completion` events): enough for the latest step's. */
const TRIES_KEPT = 64;

/** The kinds of job that train a model (a recipe file, Resume, and a search train too). */
const TRAINS = new Set(["train", "recipe", "resume", "search"]);
/** How many of the latest step's answers are shown. */
const TRIES_SHOWN = 4;

/** A prompt or an answer as text: a string as it is, a conversation as its turns' words. */
function plainText(value: unknown): string {
  if (typeof value === "string") return value;
  if (Array.isArray(value)) {
    return value
      .map((turn) => (turn && typeof turn === "object" && typeof (turn as { content?: unknown }).content === "string" ? (turn as { content: string }).content : typeof turn === "string" ? turn : ""))
      .filter(Boolean)
      .join("\n");
  }
  return value == null ? "" : String(value);
}

/** A role a chat template writes on a line of its own: what is left of it once the template's
 * special tokens are taken out, as the trainer logs each prompt (TRL decodes it with
 * `skip_special_tokens`): "user", "assistant", "system", and the like. */
const ROLE_LINE = /^(?:system|developer|user|human|assistant|model|tool|ipython)$/i;
const ASKER_LINE = /^(?:user|human)$/i;

/** What a sampled prompt asks: the last turn the person wrote, without the template's role words
 * (a conversation's last user turn; in rendered text, the lines after the last line that names the
 * user, up to the next role line, and without the trailing role a template glues to the end where
 * it starts the answer); the text as it is where it names no turns. */
function question(value: unknown): string {
  if (Array.isArray(value)) {
    const turns = value.filter((t): t is { role?: unknown; content?: unknown } => Boolean(t) && typeof t === "object");
    const asked = [...turns].reverse().find((t) => t.role === "user" && typeof t.content === "string");
    return asked ? String(asked.content).trim() : plainText(value).trim();
  }
  const lines = plainText(value).split("\n");
  let start = -1;
  for (let i = lines.length - 1; i >= 0 && start === -1; i -= 1) if (ASKER_LINE.test(lines[i].trim())) start = i;
  if (start === -1) return lines.join("\n").trim();
  let end = lines.findIndex((line, i) => i > start && ROLE_LINE.test(line.trim()));
  const ranOn = end === -1;
  if (ranOn) end = lines.length;
  const text = lines.slice(start + 1, end).join("\n").trim();
  return ranOn ? text.replace(/assistant\s*$/i, "").trim() : text;
}

/** Up to `most` characters, cut at a word, from the start. */
function shortened(text: string, most: number): string {
  if (text.length <= most) return text;
  const cut = text.slice(0, most);
  const space = cut.lastIndexOf(" ");
  return `${(space > most / 2 ? cut.slice(0, space) : cut).trimEnd()}…`;
}

/** The latest step's sampled answers with what each scored, as the run trains. */
function LatestTries({ tries }: { tries: Record<string, unknown>[] }) {
  const latest = tries.reduce((top, t) => (typeof t.step === "number" && t.step > top ? t.step : top), -1);
  const shown = tries.filter((t) => t.step === latest).slice(-TRIES_SHOWN);
  if (shown.length === 0) return null;
  return (
    <section className="panel" aria-label="Latest answers it tried">
      <div className="panel-head">
        <h2>Latest Answers It Tried</h2>
        <span className="muted">step {latest} · scored as it learns</span>
      </div>
      <div className="tries">
        {shown.map((t, i) => {
          const rewards = t.rewards && typeof t.rewards === "object" ? Object.entries(t.rewards as Record<string, unknown>) : [];
          const answer = plainText(t.completion);
          return (
            <div key={i} className="try">
              <div className="try-prompt muted">{shortened(question(t.prompt), 600)}</div>
              <div className="try-answer">{answer.trim() ? answer.slice(0, 400) : <em className="muted">Blank: it wrote nothing</em>}</div>
              <div className="try-scores">
                {rewards.length === 0 && <span className="muted">No score recorded</span>}
                {rewards.map(([name, value]) => (
                  <span key={name} className="badge badge-neutral">
                    {rewards.length > 1 ? `${name.replace(/_/g, " ")}: ` : "Score "}
                    {typeof value === "number" ? formatNumber(value) : "none"}
                  </span>
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}

/** Why a job could not start or stopped: its refusal record. A job that is not a run (an export, a
 * push, work on examples) shows it whole here; a run names its cause here, and shows it whole on
 * its Verdict page. */
function useJobRefusal(job: JobSummary): RefusalRecord | null {
  const { client } = useApp();
  const [record, setRecord] = useState<RefusalRecord | null>(null);
  const bad = job.ended === "refused" || job.ended === "failed";
  useEffect(() => {
    setRecord(null);
    if (!bad) return;
    let live = true;
    client.jobDocuments(job.id).then(
      (d) => live && setRecord(d.refusal),
      () => {},
    );
    return () => {
      live = false;
    };
  }, [client, job.id, bad]);
  return record;
}

/** Phase names a multi-step `steps:` pipeline emits via `recipes.pipeline.runtime` (`blocks.json`
 * runnable kinds, excluding `"export"` which single-stage runs also emit in `PHASES`). */
const STEP_PHASES = new Set([
  "acl_filter",
  "company_brain",
  "task_synth",
  "verifier_hygiene",
  "qualify",
  "sft",
  "dpo",
  "kto",
  "orpo",
  "simpo",
  "grpo",
  "reward",
  "distill",
  "qat",
  "circuit_breaker",
  "harness_adapter",
  "harness_refine",
  "coopt",
  "trace_sft",
  "trace_repair",
  "skillopt_sleep",
  "sdft",
  "sdpo",
  "mopd",
  "decision",
  "router",
  "cartridge",
  "reward_head",
  "kernel_opt",
  "abliterate",
  "lora_soup",
  "super_adapter",
  "soft_prompt_compose",
  "merge_base",
  "mergekit",
  "convert",
  "rotate",
  "prune_moe",
  "quantize",
  "recover_eora",
  "eval_heldout",
  "eval_harness",
  "eval_safety",
  "eval_epistemic",
  "eval_quantized",
  "bundle",
]);

function stepShare(value: unknown): string | null {
  if (typeof value !== "number") return null;
  const p = Math.round(value * 1000) / 10;
  return `${Number.isInteger(p) ? p.toFixed(0) : p.toFixed(1)}%`;
}

/** What a finished step found, in a few words, from its recorded metrics. */
function stepFinding(kind: string, m: Record<string, unknown> | undefined): string | null {
  if (!m) return null;
  const n = (k: string) => (typeof m[k] === "number" ? (m[k] as number) : null);
  if (kind === "verifier_hygiene" && n("passed_count") !== null) {
    const set = n("quarantined_count") ?? 0;
    const unchecked = n("unchecked_count") ?? 0;
    return [
      `${plural(n("passed_count")!, "task")} kept`,
      set > 0 ? `${set} set aside because ${set === 1 ? "its check was" : "their checks were"} unreliable` : null,
      unchecked > 0 ? `${unchecked} could not be checked on this computer and ${unchecked === 1 ? "was" : "were"} left out` : null,
    ]
      .filter(Boolean)
      .join("; ");
  }
  if (kind === "coopt" && (typeof m.harness_changed === "boolean" || typeof m.model_changed === "boolean")) {
    return [
      m.harness_changed === true ? "a harness change kept" : m.harness_changed === false ? "no harness change kept" : null,
      m.model_changed === true ? "the model trained" : m.model_changed === false ? "no trained model kept" : null,
    ]
      .filter(Boolean)
      .join("; ");
  }
  if (kind === "qualify" && n("n_test") !== null) {
    const mde = n("mde_95");
    return [
      `${n("n_train") ?? 0} to practice on, ${n("n_dev") ?? 0} to tune on, ${n("n_test")} held back`,
      m.sufficient_power === false && mde !== null ? `with so few held back, only a change of about ${Math.round(mde * 100)} points or more can show` : null,
    ]
      .filter(Boolean)
      .join("; ");
  }
  if (kind === "harness_refine" && n("dev_score_before") !== null && n("dev_score_after") !== null) {
    const kept = m.promoted === false ? "no change kept" : Array.isArray(m.changed_files) && m.changed_files.length > 0 ? `changed ${m.changed_files.join(", ")}` : null;
    return [`tuning tasks ${stepShare(n("dev_score_before"))} → ${stepShare(n("dev_score_after"))}`, kept].filter(Boolean).join("; ");
  }
  if (kind === "eval_harness" && n("candidate_avg_at_k") !== null && n("base_avg_at_k") !== null)
    return `${stepShare(n("candidate_avg_at_k"))} of tries passed, against ${stepShare(n("base_avg_at_k"))} before`;
  return null;
}

/** An agent-harness run's steps, in order, as one checklist: what each is, whether it is done,
 * running, failed or not run, how long it took, and what it found. The live phases say which
 * step runs now; the finished steps' records add their time and findings. */
function StepList({ phases, steps, running }: { phases: { name: string; done: boolean }[]; steps: PipelineStepSummary[]; running: boolean }) {
  // The steps' own records in their order (the pipeline writes every step up front, the ones not
  // reached as pending), each with its live phase where it has begun; with no records yet, the
  // step phases begun so far.
  const usedPhases = new Set<number>();
  const phaseFor = (kind: string) => {
    const i = phases.findIndex((ph, j) => !usedPhases.has(j) && ph.name === kind);
    if (i === -1) return null;
    usedPhases.add(i);
    return phases[i];
  };
  const rows: { kind: string; step: PipelineStepSummary | null; phase: { name: string; done: boolean } | null }[] =
    steps.length > 0
      ? steps.map((st) => ({ kind: st.kind, step: st, phase: phaseFor(st.kind) }))
      : phases.filter((ph) => STEP_PHASES.has(ph.name)).map((ph) => ({ kind: ph.name, step: null, phase: ph }));
  return (
    <ol className="run-steps run-steps-live" aria-label="Steps">
      {rows.map((r, i) => {
        const st = r.step;
        const failed = st?.status === "failed" || st?.status === "error";
        const done = !failed && (Boolean(r.phase?.done) || st?.status === "ok" || st?.status === "complete");
        const notRun = st?.status === "stopped" || st?.status === "skipped";
        // Running: its record says so, or its phase began and has not ended while the job runs.
        const now = !done && !failed && !notRun && running && (st?.status === "running" || (r.phase !== null && !r.phase.done));
        const waiting = !done && !failed && !notRun && !now && running;
        const finding = done && st ? stepFinding(r.kind, st.metrics) : null;
        return (
          <li key={`${r.kind}-${i}`} className={done ? "is-done" : failed ? "is-bad" : now ? "is-now" : "is-skipped"}>
            <span className="run-step-mark" aria-hidden="true">
              {done ? <IconCheck size={13} /> : failed ? <IconX size={13} /> : now ? "●" : "–"}
            </span>
            <span className="run-step-text">
              <span>{PHASE_WORDS[r.kind] ?? words(r.kind)}</span>
              {finding && <span className="muted">{finding}</span>}
            </span>
            <span className="muted">
              {failed
                ? "Failed"
                : done
                  ? typeof st?.elapsed_s === "number" && st.elapsed_s > 0
                    ? formatDuration(st.elapsed_s)
                    : "Done"
                  : now
                    ? "Running"
                    : waiting
                      ? "Waiting"
                      : "Not run"}
            </span>
          </li>
        );
      })}
    </ol>
  );
}

export function TrainingView({ job, onStopKeep, onPause, onCancel, onResume }: TrainingViewProps) {
  const { go, everySetting, trainAgain, startDraft, doctor, jobs } = useApp();
  const refusal = useJobRefusal(job);
  const again = useTryAgain(job);
  const { log, rows, phases, tries, surgeryTrials, error, settled, agentUrl } = useJobStream(job);
  const [showConsole, setShowConsole] = useState(true);
  const [consoleTab, setConsoleTab] = useState<"log" | "metrics">("log");
  const logRef = useRef<HTMLPreElement | null>(null);
  const reading = readRun(job);
  const series = useMemo(() => measurements(rows), [rows]);
  const convert = job.kind === "convert";
  // A pipeline, or the Resume carrying one on: its steps in place of a training run's charts.
  const pipeline = pipelineRoot(job, jobs) !== null;
  // A job that trains nothing and logged no measurement (a check, an export) has only its console.
  const consoleOnly = !TRAINS.has(job.kind) && !convert && !pipeline && series.size === 0 && tries.length === 0 && surgeryTrials.length === 0;
  const last = rows[rows.length - 1] as Record<string, unknown> | undefined;

  useEffect(() => {
    const el = logRef.current;
    if (el && el.scrollHeight - el.scrollTop - el.clientHeight < 80) el.scrollTop = el.scrollHeight;
  }, [log, consoleTab, showConsole]);

  const phaseList = useMemo(() => {
    const order: string[] = [];
    const state = new Map<string, string>();
    for (const r of phases) {
      if (!state.has(r.phase)) order.push(r.phase);
      state.set(r.phase, r.state);
    }
    return order.map((name) => ({ name, done: state.get(name) === "done" }));
  }, [phases]);
  // An agent-harness run is a list of steps: shown as one checklist, in place of the phases.
  const steps = pipelineSteps(job);
  const stepRun = steps.length > 0 || phaseList.some((ph) => STEP_PHASES.has(ph.name));

  // The bar: the summary's progress while it runs; full only for a completed run; else the last logged step.
  const lastStep = typeof last?.step === "number" ? last.step : null;
  const lastTotal =
    typeof last?.max_steps === "number"
      ? last.max_steps
      : typeof last?.total_steps === "number"
        ? last.total_steps
        : null;
  const loggedFraction = lastStep !== null && lastTotal ? Math.min(1, lastStep / lastTotal) : null;
  const p = reading.progress;
  const step = p?.step ?? lastStep;
  const hasLoss = series.has("loss") || series.has("eval_loss");
  const hasRewardMean = series.has("reward_mean") || series.has("eval_reward");
  const isRewardOnlyRun = !hasLoss && hasRewardMean;
  // Before its first step, a run getting its model shows the download: its words, and the bar at its fraction.
  const getting = reading.phase === "running" && step === null ? gettingModel(p) : null;
  const lastSurgery = surgeryTrials[surgeryTrials.length - 1] ?? null;
  const surgeryFraction =
    lastSurgery && typeof lastSurgery.total_trials === "number" && lastSurgery.total_trials > 0
      ? Math.min(1, lastSurgery.trial / lastSurgery.total_trials)
      : null;
  // Cancelling: no figure, since nothing is progressing any more.
  const fraction = reading.cancelling || (pipeline && reading.phase === "running")
    ? null
    : convert
      ? reading.phase === "running"
        ? p?.fraction ?? null
        : reading.ended === "completed"
          ? 1
          : convertAt(job)?.fraction ?? null
      : reading.phase === "running"
        ? p?.fraction ?? loggedFraction ?? surgeryFraction ?? getting?.fraction ?? null
      : reading.ended === "completed"
        ? 1
        : reading.phase === "ended"
          ? loggedFraction ?? surgeryFraction
          : null;
  const total = p?.total_steps ?? lastTotal;
  const activePhase = [...phaseList].reverse().find((ph) => !ph.done)?.name ?? p?.phase ?? null;
  const trainDone =
    phaseList.some((ph) => ph.name === "train" && ph.done) ||
    (activePhase !== null && ["measure_trained", "save", "export"].includes(activePhase)) ||
    (step !== null && total !== null && total > 0 && step >= total);
  const eta = trainDone ? null : p?.eta_seconds ?? (typeof last?.eta_s === "number" && last.eta_s > 0 ? last.eta_s : null);
  const afterTrain = trainDone && activePhase && activePhase !== "train" ? (phaseWords(activePhase) ?? words(activePhase)) : null;
  const beforeStepPhase = activePhase ? (phaseWords(activePhase) ?? words(activePhase)) : null;

  const subline = convert && convertSubline(job, reading)
    ? convertSubline(job, reading)
    : reading.cancelling
    ? reading.headline
    : reading.phase === "queued"
      ? "Waiting to start"
      : reading.phase === "running"
        ? [
            step !== null
              ? `${p?.phase === "search" ? "Trial" : "Step"} ${step}${total ? ` of ${total}` : ""}`
              : lastSurgery
                ? `Trial ${lastSurgery.trial}${lastSurgery.total_trials ? ` of ${lastSurgery.total_trials}` : ""}`
                : getting
                  ? getting.words
                  : beforeStepPhase || (judgesCopy(job) ? "Checking how close it stays" : "Starting"),
            fraction !== null && !afterTrain ? `${Math.floor(fraction * 100)}%` : null,
            afterTrain || timeLeft(eta),
            reading.stopping,
          ]
            .filter(Boolean)
            .join(" · ")
        : [reading.headline, took(job.started_at, job.finished_at) ? `took ${took(job.started_at, job.finished_at)}` : null].filter(Boolean).join(" · ");

  // The page's primary action.
  const generated = job.kind === "generate" && reading.ended === "completed";
  const filtered = job.kind === "data-filter" && reading.ended === "completed";
  const trainOn = () => {
    const d = emptyDraft(job.project || "");
    const path = reportFile(job, generated ? "generated.jsonl" : "kept.jsonl");
    d.source = { type: "file", path, name: generated ? "generated.jsonl" : "kept.jsonl", size: null };
    startDraft(d);
  };
  // A training run that has not trained its first step (waiting, getting its model, scoring the
  // original) has nothing to keep: its main button is Cancel until Stop and Keep applies.
  const cancelFirst =
    reading.phase !== "ended" &&
    !reading.cancelling &&
    !job.stop_requested &&
    !reading.canStop &&
    ((["train", "recipe", "resume"].includes(job.kind) && !pipeline && !(typeof step === "number" && step >= 1)) || (convert && !reading.canPause));
  const cancelLabel = reading.phase === "queued" || !TRAINS.has(job.kind) || pipeline ? "Cancel…" : "Cancel Training…";
  const primary: [string | null, () => void] = reading.canStop
    ? ["Stop and Keep", onStopKeep]
    : reading.canPause
      ? ["Pause", onPause]
      : convert && reading.canResume
        ? ["Resume", onResume]
        : cancelFirst
      ? [cancelLabel, onCancel]
      : generated || filtered
        ? ["Train on These Examples", trainOn]
        : reading.phase === "ended" && isRun(job)
          ? ["See the Verdict", () => go({ to: "run", jobId: job.id, stage: "results" })]
          : [null, () => {}];
  usePrimary(primary[0], primary[1]);

  const zeroVarianceSteps = useMemo(() => {
    const cumulative = series.get("zero_variance_steps");
    if (cumulative && cumulative.length > 0) return cumulative[cumulative.length - 1].value;
    if (typeof p?.zero_variance_steps === "number") return p.zero_variance_steps;
    let sawFallback = false;
    let count = 0;
    let maxInt = 0;
    for (const row of rows) {
      const raw = row.zero_var_skipped;
      if (typeof raw === "boolean") {
        sawFallback = true;
        if (raw) count += 1;
      } else if (typeof raw === "number" && Number.isFinite(raw)) {
        sawFallback = true;
        if (raw > 1) maxInt = Math.max(maxInt, raw);
        else if (raw > 0) count += 1;
      }
    }
    if (sawFallback) return maxInt > 1 ? maxInt : count;
    return typeof p?.zero_var_skipped === "number" ? p.zero_var_skipped : null;
  }, [series, rows, p?.zero_variance_steps, p?.zero_var_skipped]);

  const latestMetric = (key: string, fallback?: number | null): number | null => {
    const pts = series.get(key);
    if (pts && pts.length > 0) return pts[pts.length - 1].value;
    return typeof fallback === "number" ? fallback : null;
  };

  const kpis: { key: string; label: string; unit: string; value: number }[] = [];
  if (isRewardOnlyRun) {
    const rewardMean = latestMetric("reward_mean", p?.reward_mean);
    const evalReward = latestMetric("eval_reward", p?.eval_reward);
    const totalRollouts = latestMetric("total_rollouts", p?.total_rollouts);
    if (rewardMean !== null) kpis.push({ key: "reward_mean", label: "Mean reward", unit: "", value: rewardMean });
    if (evalReward !== null) kpis.push({ key: "eval_reward", label: "Eval reward", unit: "", value: evalReward });
    if (step !== null) kpis.push({ key: "steps", label: "Steps", unit: total ? `of ${total}` : "", value: step });
    if (zeroVarianceSteps !== null) kpis.push({ key: "zero_variance_steps", label: "Zero-variance skipped", unit: "", value: zeroVarianceSteps });
    if (totalRollouts !== null) kpis.push({ key: "total_rollouts", label: "Total rollouts", unit: "", value: totalRollouts });
    const speed = latestMetric("tokens_per_second");
    const mem = latestMetric("memory_gib");
    if (speed !== null) kpis.push({ key: "tokens_per_second", label: "Speed", unit: "tokens a second", value: speed });
    if (mem !== null) kpis.push({ key: "memory_gib", label: "Memory", unit: "GiB", value: mem });
  } else {
    for (const [key, label, unit] of [
      ["loss", "Training loss", ""],
      ["eval_loss", "Dev loss", ""],
      ["reward_mean", "Mean reward", ""],
      ["tokens_per_second", "Speed", "tokens a second"],
      ["memory_gib", "Memory", "GiB"],
      ["learning_rate", "Learning rate", ""],
    ]) {
      const pts = series.get(key);
      if (pts && pts.length) kpis.push({ key, label, unit, value: pts[pts.length - 1].value });
    }
  }

  const lossSeries: ChartSeries[] = [];
  if (series.get("loss")) lossSeries.push({ id: "loss", label: "Training", color: "var(--accent)", points: series.get("loss")! });
  if (series.get("eval_loss")) lossSeries.push({ id: "eval", label: "Dev", color: "var(--series-2)", dashed: true, points: series.get("eval_loss")! });
  const rewardSeries: ChartSeries[] = [];
  if (lossSeries.length === 0) {
    if (series.get("reward_mean")) {
      rewardSeries.push({ id: "reward_mean", label: "Mean reward", color: "var(--accent)", points: series.get("reward_mean")! });
    }
    if (series.get("eval_reward")) {
      rewardSeries.push({ id: "eval_reward", label: "Eval reward", color: "var(--series-2)", dashed: true, points: series.get("eval_reward")! });
    }
  }
  const heroKeys = new Set(lossSeries.length > 0 ? ["loss", "eval_loss"] : ["reward_mean", "eval_reward"]);
  const redundantKeys = new Set<string>();
  if (series.has("reward_mean")) redundantKeys.add("reward");
  if (series.has("zero_variance_steps")) redundantKeys.add("zero_var_skipped");
  const visibleSeries = Array.from(series.entries()).filter(([k]) => !redundantKeys.has(k));
  const others = visibleSeries.map(([k]) => k).filter((k) => !heroKeys.has(k));
  const name = job.project ? `${job.project} — ${runName(job)}` : KIND_WORDS[job.kind] || job.kind;

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>{name}</h1>
          <p className="subline">{subline}</p>
        </div>
        <div className="head-actions">
          {reading.phase !== "ended" && !reading.cancelling && !cancelFirst && (
            <button type="button" className="btn" onClick={onCancel}>
              {cancelLabel}
            </button>
          )}
          {reading.canResume && !convert && (
            <button type="button" className="btn" onClick={onResume}>
              Resume
            </button>
          )}
          {reading.phase === "ended" && canTrainAgain(job, jobs) && (
            <button type="button" className="btn" onClick={() => trainAgain(job)}>
              Train Again
            </button>
          )}
          <DownloadButton job={job} className="btn" />
          {(rows.length > 0 || log.length > 0 || surgeryTrials.length > 0) && !pipeline && !consoleOnly && (
            <div className="seg" role="radiogroup" aria-label="Layout">
              <button type="button" role="radio" aria-checked={showConsole} className={showConsole ? "is-active" : ""} onClick={() => setShowConsole(true)}>
                Show Console
              </button>
              <button type="button" role="radio" aria-checked={!showConsole} className={!showConsole ? "is-active" : ""} onClick={() => setShowConsole(false)}>
                Focus Charts
              </button>
            </div>
          )}
        </div>
      </header>

      {fraction !== null ? (
        <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(fraction * 100)}>
          <span className={`progress-fill ${reading.ended === "completed" ? "is-complete" : ""} ${reading.tone === "bad" ? "is-bad" : ""}`} style={{ width: `${fraction * 100}%` }} />
        </div>
      ) : reading.phase === "running" ? (
        <div className="progress is-busy" role="progressbar" aria-label={reading.cancelling ? "Cancelling" : "Running"}>
          <span className="progress-fill" />
        </div>
      ) : null}

      {job.kind === "export" && reading.ended === "completed" && <ExportClose job={job} />}

      {!convert && phaseList.length > 0 && !pipeline && !stepRun && (
        <div className="phases" aria-label="Phases">
          {phaseList.map((ph) => (
            <span key={ph.name} className={ph.done ? "is-done" : reading.phase === "running" ? "is-now" : "is-stopped"}>
              {ph.done ? "✓" : reading.phase === "running" ? "●" : "○"} {PHASE_WORDS[ph.name] ?? showValue(ph.name)}
            </span>
          ))}
        </div>
      )}

      {/* While a run that trains is running here on the processor: why it is slow. */}
      {reading.phase === "running" && !reading.cancelling && TRAINS.has(job.kind) && !pipeline && processorNote(doctor, true) && (
        <div className="banner banner-note" role="note">
          {processorNote(doctor, true)}
        </div>
      )}
      {/* A conversion without an NVIDIA card here runs without its fast kernels. */}
      {convert && reading.phase === "running" && !reading.cancelling && convertNote(doctor, true) && (
        <div className="banner banner-note" role="note">
          {convertNote(doctor, true)}
        </div>
      )}

      {/* A run that trains an agent program: where its model calls go, while it runs. The run
          starts the agent on each task itself, so this is a fact to see, not a step to take. */}
      {reading.phase === "running" && !reading.cancelling && agentUrl && (
        <div className="banner banner-note banner-row" role="note">
          <span>
            Your agent talks to: <code>{agentUrl}</code>. The run starts your agent on each task itself and learns from the calls it makes here.
          </span>
          <span className="spacer" />
          <CopyButton text={agentUrl} label="Copy" className="btn btn-sm" />
        </div>
      )}

      {refusal && !isRun(job) ? (
        <Refusal record={refusal} where={reading.ended === "refused" ? "start" : "stopped"} retry={again} />
      ) : reading.phase === "ended" && reading.tone === "bad" && (
        <div className="banner banner-bad banner-row">
          <span>
            {/* A run that failed says why in a word (out of memory) and, where it can, from where Resume carries on. */}
            {[`${reading.headline}${refusal && refusalCause(refusal) ? `: ${refusalCause(refusal)}` : ""}.`, reading.reason, resumeWords(job, refusal)]
              .filter(Boolean)
              .join(" ")}
          </span>
          {isRun(job) && (
            <button type="button" className="link" onClick={() => go({ to: "run", jobId: job.id, stage: "results" })}>
              See Why
            </button>
          )}
        </div>
      )}
      {error && reading.phase !== "ended" && <div className="banner banner-warn">The live view lost touch with Actuator: {error}. It reconnects on its own.</div>}

      {!convert && kpis.length > 0 && (
        <div className="kpis">
          {kpis.map((k) => (
            <div key={k.key} className="kpi">
              <div className="kpi-label">{k.label}</div>
              <div className="kpi-value">
                {formatMetric(k.key, k.value)}
                {k.unit && (
                  <>
                    {" "}
                    <span className="kpi-unit">{k.unit}</span>
                  </>
                )}
              </div>
            </div>
          ))}
        </div>
      )}

      <div className={`train-layout ${consoleOnly ? "is-one" : showConsole ? "" : "is-one"}`}>
        {!consoleOnly && (
        <div className="train-charts">
          {convert && <ConvertProgress job={job} reading={reading} rows={rows} settled={settled} />}
          {pipeline && <PipelineSteps job={job} />}
          {!pipeline && stepRun && (
            <div className="chart-card">
              <StepList phases={phaseList} steps={steps} running={reading.phase === "running"} />
            </div>
          )}
          {!convert && lossSeries.length > 0 && (
            <div className="chart-card">
              <Chart title={lossSeries.length > 1 ? "Training and dev loss" : "Training loss"} series={lossSeries} height={210} smoothable />
            </div>
          )}
          {!convert && lossSeries.length === 0 && rewardSeries.length > 0 && (
            <div className="chart-card">
              <Chart title={rewardSeries.length > 1 ? "Mean and eval reward" : "Mean reward"} series={rewardSeries} height={210} smoothable />
            </div>
          )}
          {!convert && others.length > 0 && (
            <div className="chart-grid">
              {others.map((k, i) => (
                <div key={k} className="chart-card">
                  <Chart title={measurementName(k)} series={[{ id: k, label: measurementName(k), color: SERIES_COLORS[(i % 4) + 1], points: series.get(k)! }]} height={130} />
                </div>
              ))}
            </div>
          )}
          {surgeryTrials.length > 0 && <SurgeryParetoChart trials={surgeryTrials} />}
          {!convert && series.size === 0 && surgeryTrials.length === 0 && !pipeline && !stepRun && (
            <div className="empty-card">
              {reading.phase === "running" || reading.phase === "queued"
                ? "Charts appear when the run logs its first step."
                : "This job logged no measurements."}
            </div>
          )}
          {tries.length > 0 && <LatestTries tries={tries} />}
          {job.kind === "search" && <SearchTries job={job} />}
        </div>
        )}

        {(showConsole || consoleOnly) && (
          <aside className="console" aria-label="Console">
            <div className="console-head">
              <div className="seg" role="tablist">
                <button type="button" role="tab" aria-selected={consoleTab === "log"} className={consoleTab === "log" ? "is-active" : ""} onClick={() => setConsoleTab("log")}>
                  Run Console
                </button>
                <button type="button" role="tab" aria-selected={consoleTab === "metrics"} className={consoleTab === "metrics" ? "is-active" : ""} onClick={() => setConsoleTab("metrics")}>
                  All Metrics
                </button>
              </div>
              {consoleTab === "log" && log.length > 0 && (
                <button type="button" className="link" onClick={() => navigator.clipboard.writeText(log.join("\n"))}>
                  Copy
                </button>
              )}
            </div>
            {consoleTab === "log" ? (
              log.length ? (
                <pre ref={logRef} className="console-log">
                  {log.join("\n")}
                </pre>
              ) : (
                <p className="console-empty">{reading.phase === "ended" ? "Nothing was printed." : "Nothing printed yet."}</p>
              )
            ) : visibleSeries.length ? (
              <div className="console-metrics">
                <table className="table table-compact">
                  <thead>
                    <tr>
                      <th>Measurement</th>
                      <th className="num">Latest</th>
                      <th className="num">Lowest</th>
                      <th className="num">Highest</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleSeries.map(([k, pts]) => {
                      const vals = pts.map((x) => x.value);
                      return (
                        <tr key={k}>
                          <td>{measurementName(k)}</td>
                          <td className="num mono">{formatMetric(k, vals[vals.length - 1])}</td>
                          <td className="num mono">{formatMetric(k, Math.min(...vals))}</td>
                          <td className="num mono">{formatMetric(k, Math.max(...vals))}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="console-empty">{reading.phase === "ended" ? "No measurements were logged." : "No measurements logged yet."}</p>
            )}
          </aside>
        )}
      </div>
      {everySetting && job.command?.length > 0 && <pre className="code code-under">{commandLine(job.command)}</pre>}
    </div>
  );
}

/** A pipeline's steps as they run: each in order, with how far it got. */
function PipelineSteps({ job }: { job: JobSummary }) {
  const { docs } = useJobDocuments(job);
  const plan = docs?.pipeline ?? null;
  if (!plan || plan.stages.length === 0) return null;
  return (
    <section className="panel" aria-label="Steps">
      <StageList plan={plan} />
    </section>
  );
}

/** A finished export's comparison with the full model, where it was compared (a GGUF export of a
 * run is, by default); else the way to compare it. */
function ExportClose({ job }: { job: JobSummary }) {
  const { go } = useApp();
  const { docs } = useJobDocuments(job);
  if (!docs) return null;
  if (docs.quantized) return <CloseVerdict doc={docs.quantized} size={job.artifact?.size_bytes ?? null} />;
  const req = (job.request || {}) as Record<string, unknown>;
  // A whole 16-bit model or an adapter is not a smaller copy: nothing to compare.
  const fullSize =
    req.merged === true ||
    req.adapter === true ||
    (typeof req.quant === "string" && ["f16", "bf16", "f32"].includes(String(req.quant).toLowerCase())) ||
    (req.mlx === true && req.q_bits == null && req.quant_predicate == null && req.q_mode == null && req.mlx_method == null);
  if (fullSize) return null;
  return (
    <section className="verdict" aria-label="How close it stays">
      <p className="verdict-prose verdict-prose-flush">
        This copy was not compared with the full model.{" "}
        <button type="button" className="link" onClick={() => go({ to: "setup", project: job.project ?? null, kind: "compress", from: job.id })}>
          Check how close it stays
        </button>
      </p>
    </section>
  );
}

/** A search's tries as rows: each one's settings, score, state and report. */
function SearchTries({ job }: { job: JobSummary }) {
  const { client, say } = useApp();
  const [tries, setTries] = useState<SearchTry[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const running = job.status !== "finished";
  useEffect(() => {
    let live = true;
    client.jobDocuments(job.id).then(
      (d) => live && (setTries(d.tries ?? null), setError(null)),
      (err) => live && setError(errorText(err)),
    );
    return () => {
      live = false;
    };
  }, [client, job.id, running]);

  return (
    <section className="panel">
      <div className="panel-head">
        <h2>Tries</h2>
        <span className="muted">{tries ? plural(tries.length, "try", "tries") : running ? "The tries are listed when the search ends" : ""}</span>
      </div>
      {error && <p className="muted">{error}</p>}
      {tries && tries.length > 0 && (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                <th>Try</th>
                <th>State</th>
                <th className="num">Score</th>
                <th>Settings</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {tries.map((t) => (
                <tr key={t.number}>
                  <td>{t.number}</td>
                  <td>
                    {words(t.status)}
                    {t.duplicate_of != null ? ` (same as try ${t.duplicate_of})` : ""}
                    {t.reason && <div className="muted">{stripPaths(t.reason)}</div>}
                  </td>
                  <td className="num mono">{typeof t.score === "number" ? formatNumber(t.score) : ""}</td>
                  <td className="mono cell-text">
                    {Object.entries(t.settings || {})
                      .map(([k, v]) => `${k}=${showValue(v)}`)
                      .join("  ")}
                  </td>
                  <td>{t.report && <PathAction path={t.report} onError={(m) => say(m)} />}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}

