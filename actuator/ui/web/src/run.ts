// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// The one reading of a job's state. Every screen asks `readRun` what a run is; none
// works it out for itself. It reads only the job summary: `status`, `ended`,
// `outcome`, `counts`, `progress`, `stopped_at` (where a failed or stopped run stopped), `model`,
// `exit_code` and `started_at`. A field the server has not sent is not known.

import { pipelineRoot } from "./exportHelpers";
import { formatBytes, lastPart } from "./strings";
import type { ArtifactKind, ConvertKernels, ConvertWhere, Counts, Ended, JobSummary, Progress, RefusalRecord } from "./types";

export type Tone = "good" | "warn" | "bad" | "neutral" | "live";

export interface RunReading {
  /** Where the run is in its life. */
  phase: "queued" | "running" | "ended";
  /** How it ended, or null while it runs or when the server has not said. */
  ended: Ended | null;
  outcome: string | null;
  /** One or two words for lists: the sidebar, the runs table, Compare. */
  word: string;
  /** The verdict or state as a sentence head for the run's own pages. */
  headline: string;
  tone: Tone;
  counts: Counts | null;
  progress: Progress | null;
  /** The record failed verification: nothing from it is shown as a result. */
  unverified: boolean;
  /** A model was kept (the server's `model`): it can be chatted with. */
  hasModel: boolean;
  /** Its model may be exported: kept, and not a conversion its checks held back. */
  canExport: boolean;
  /** A verified harness patch or co-optimized bundle was kept and can be inspected in Export. */
  hasHarnessArtifact: boolean;
  /** Deliverable kind kept by this run (`model`, `harness_patch`, or `bundle`). */
  artifactKind: ArtifactKind | null;
  /** Stop and Keep applies: a training run that is running, has trained its first step (before
   * then there is nothing to keep, and the server refuses it) and has not been asked to stop. */
  canStop: boolean;
  /** Pause applies: a conversion that is running, has logged its progress (before then it has no
   * place to save, and the server refuses it) and has not been asked to pause. */
  canPause: boolean;
  /** A checkpoint to resume from exists (asked of the server as `resumable`). */
  canResume: boolean;
  /** "stopped at step 14 of 34" for a run stopped and kept before its last step; else null. */
  stop: string | null;
  /** The server accepted a cancel (`cancel_requested`) and the job has not ended yet. */
  cancelling: boolean;
  /** A stop the server accepted while the run goes on: "stopping and keeping what it learned", or,
   * where every step was already trained, that it finishes as usual; null otherwise. */
  stopping: string | null;
  /** Why it ended, where the summary tells more than its headline (the system ended it); else null. */
  reason: string | null;
}

/** Every outcome the server returns (`heldout_outcome` and `unverified`), in plain words. */
const OUTCOMES: Record<string, { headline: string; word: string; tone: Tone }> = {
  better: { headline: "Better at your examples", word: "Better", tone: "good" },
  same: { headline: "About the same as the original", word: "Same", tone: "neutral" },
  worse: { headline: "Worse than the original", word: "Worse", tone: "bad" },
  // Which answers failed (blank, repeating, unreadable, not stopping) is in the record, read on the run's own page.
  generation_warning: { headline: "Its test answers failed a check", word: "Bad answers", tone: "warn" },
  too_few: { headline: "Too few examples to tell", word: "Too few to tell", tone: "neutral" },
  no_change: { headline: "No change on your examples", word: "No change", tone: "neutral" },
  nothing_compared: { headline: "Nothing was compared", word: "Not compared", tone: "neutral" },
  unverified: { headline: "Record does not verify", word: "Does not verify", tone: "bad" },
  // A search's result (its record's status).
  qualified: { headline: "Found settings that beat your recipe", word: "Found better", tone: "good" },
  not_qualified: { headline: "Found nothing better than your recipe", word: "Nothing better", tone: "neutral" },
  indeterminate: { headline: "Could not tell which settings are better", word: "Can't tell", tone: "neutral" },
  failed: { headline: "The search could not finish its comparison", word: "Search failed", tone: "bad" },
  // A conversion's result: its checks (`gates.json`).
  passed: { headline: "Passed every check", word: "Passed", tone: "good" },
  blocked: { headline: "Held back by its checks", word: "Held back", tone: "bad" },
  // A pipeline's (a smaller copy made in steps): every step it was given finished.
  completed: { headline: "Every step finished", word: "Finished", tone: "neutral" },
};

/** A conversion's stages (`actuator convert`'s `stage1`, `stage2`, `chat`), in plain words. */
export const CONVERT_STAGE_WORDS: Record<string, string> = {
  stage1: "Teaching the new layers",
  stage2: "Learning from the original",
  chat: "Tuning its chat replies",
};

/** What a conversion does once it has trained (`progress.convert.checking`), in plain words. */
export const CONVERT_CHECK_WORDS: Record<string, string> = {
  saving: "Saving the model",
  chat: "Checking it still chats",
  long_context: "Checking it remembers long texts",
  verdict: "Comparing it with the original",
  finishing: "Finishing",
};

/** The checks that can hold a converted model back (the server's `blocked_by`), as a sentence names them. */
export const CONVERT_GATE_WORDS: Record<string, string> = {
  chat: "the chat check",
  long_context: "the long-text check",
  verdict: "the comparison with the original",
};

/** The conversion's settings that turn a check off (its command line's switches), in the order
 * its result lists the checks. */
export const CONVERT_CHECK_FLAGS = ["skip_chat_check", "skip_niah", "skip_judge"] as const;

/** A conversion's optional fast kernels, in plain words, and the package each comes in. */
const KERNEL_WORDS = {
  convolution: { name: "the faster convolution kernel", package: "causal-conv1d" },
  attention: { name: "the faster attention kernels", package: "flash-linear-attention" },
} as const;

type KernelName = keyof typeof KERNEL_WORDS;

/** What running without the faster convolution kernel costs, as the conversion's own report says
 * of it (measured on one graphics card): the share of a training step and of reading a text. */
const CONVOLUTION_COST = "about 14% of a training step and 11–17% of reading a text go into a slower stand-in for it";

/** The kernels named, as a sentence lists them. */
function kernelNames(names: KernelName[]): string {
  if (names.length === 2) return `${KERNEL_WORDS.convolution.name} and ${KERNEL_WORDS.attention.name}`;
  return names.length === 1 ? KERNEL_WORDS[names[0]].name : "";
}

/** The packages the kernels come in. */
function kernelPackages(names: KernelName[]): string {
  return names.map((name) => KERNEL_WORDS[name].package).join(" and ");
}

/** Why a conversion is slower than the model's own speed while it runs here: a fast kernel that
 * is not installed in this Python (`progress.convert.kernels`), said with what the convolution's
 * costs. Null where both are installed, or where that is not known. */
export function convertKernelsMissingWords(kernels: ConvertWhere["kernels"]): string | null {
  const names = (["convolution", "attention"] as const).filter((name) => kernels?.[name] === false);
  if (names.length === 0) return null;
  return [
    `It runs without ${kernelNames(names)}, which ${names.length === 1 ? "is" : "are"} not installed here`,
    names.includes("convolution") ? `: ${CONVOLUTION_COST}, so its speed here is lower than the model's own` : "",
    `. Installing the optional ${kernelPackages(names)} package${names.length === 2 ? "s" : ""} for Actuator's Python can make it faster.`,
  ].join("");
}

/** What a finished conversion's speeds were measured with (`documents.convert.kernels`): when a
 * fast kernel did not run, said with what the convolution's costs, so its slower reading is not
 * taken for the model's own speed. Null where both ran, or where nothing says. */
export function convertKernelsWords(kernels: ConvertKernels | null | undefined): string | null {
  if (!kernels) return null;
  const names = (["convolution", "attention"] as const).filter((name) => kernels[name] === "torch");
  if (names.length === 0) return null;
  if (kernels.device !== "cuda") {
    return `Its speeds were measured without ${kernelNames(names)}: this computer has no NVIDIA graphics card to run them on, so it ran on slower stand-in rules.`;
  }
  const convolution = names.includes("convolution");
  return [
    convolution
      ? kernels.error
        ? `Its speeds were measured without the faster convolution kernel, which is installed here but did not load (${kernels.error}).`
        : "Its speeds were measured without the faster convolution kernel, which is not installed here."
      : null,
    names.includes("attention") ? "It also ran without the faster attention kernels (flash-linear-attention is not installed here), on slower stand-in rules." : null,
    convolution ? `${CONVOLUTION_COST[0].toUpperCase()}${CONVOLUTION_COST.slice(1)}, so its speeds read lower than the model's own.` : null,
  ]
    .filter(Boolean)
    .join(" ");
}

/** Where a conversion is or stopped, as the end of a sentence: "in stage 2 of 2, 41% of the way",
 * "while checking it still chats"; null where nothing was logged. */
export function convertWhereWords(at: ConvertWhere | null | undefined): string | null {
  if (!at) return null;
  if (at.checking) return `while ${CONVERT_CHECK_WORDS[at.checking]?.replace(/^./, (c) => c.toLowerCase()) ?? "checking it"}`;
  if (at.stage_index == null) return null;
  const of = at.stages != null ? ` of ${at.stages}` : "";
  return `in stage ${at.stage_index}${of}${at.fraction != null ? `, ${Math.floor(at.fraction * 100)}% of the way` : ""}`;
}

/** An agent-harness run's verdict (its record's `harness_verdict`, which the server reads as
 * `better`, `same`, `worse` or `indeterminate`), said of the agent on its held-back tasks. */
const HARNESS_OUTCOMES: Record<string, { headline: string; word: string; tone: Tone }> = {
  better: { headline: "The agent got better at your tasks", word: "Better", tone: "good" },
  same: { headline: "The same as before on your tasks", word: "Same", tone: "neutral" },
  worse: { headline: "The agent got worse at your tasks", word: "Worse", tone: "bad" },
  indeterminate: { headline: "Can't tell yet whether it helped", word: "Can't tell", tone: "neutral" },
};
/** The phases a run goes through (the server's `phases.jsonl` names), in plain words. */
export const PHASE_WORDS: Record<string, string> = {
  download: "Getting the model",
  measure_original: "Scoring the original",
  train: "Training",
  measure_trained: "Scoring your model",
  save: "Saving",
  export: "Exporting",
  // A refusal removal's tries (the server derives it from the tries the run logged).
  search: "Trying settings",
  verifier_hygiene: "Checking each task's checker",
  qualify: "Choosing practice and held-back tasks",
  company_brain: "Splitting company documents",
  acl_filter: "Filtering by access scope",
  task_synth: "Synthesizing tasks from traces",
  trace_repair: "Repairing failed traces",
  trace_sft: "Training on repaired traces",
  skillopt_sleep: "Consolidating offline skills",
  sdft: "On-policy self-distillation",
  sdpo: "Self-distillation preference tuning",
  mopd: "Multi-teacher distillation",
  reward: "Training reward model",
  qat: "Quantization-aware training",
  circuit_breaker: "Training circuit breaker",
  decision: "Training decision specialist",
  router: "Training model router",
  cartridge: "Training soft-prompt cartridge",
  reward_head: "Training reward head",
  kernel_opt: "Optimizing kernels",
  abliterate: "Removing refusals",
  harness_refine: "Improving the harness",
  harness_adapter: "Training the model in the harness",
  coopt: "Improving the harness and the model in turns, then the model alone to compare",
  lora_soup: "Combining adapters",
  super_adapter: "Combining adapters for each harness",
  soft_prompt_compose: "Composing soft-prompt cartridges",
  merge_base: "Merging adapter into model",
  mergekit: "Merging models",
  convert: "Converting to hybrid long-context",
  rotate: "Rotating weights",
  prune_moe: "Pruning experts",
  calibrate_sparse_attention: "Calibrating sparse attention heads",
  quantize: "Quantizing model",
  recover_eora: "Recovering quality (EoRA)",
  eval_heldout: "Scoring on held-back examples",
  eval_harness: "Scoring on held-back tasks",
  eval_safety: "Running safety check",
  eval_epistemic: "Running epistemic check",
  eval_quantized: "Checking quantized quality",
  bundle: "Saving the result",
  sft: "Supervised training",
  dpo: "Preference training",
  grpo: "Task reinforcement training",
  kto: "Feedback training",
  orpo: "Preference training",
  simpo: "Simple preference training",
  distill: "Distilling from teacher",
};

/** A pipeline's stage (`01-export`, its `phases.jsonl` name) as the step it is. */
const STAGE_WORDS: Record<string, string> = {
  export: "shrinking",
  eval: "checking how close it stays",
  rotate: "rotating the weights",
  prune: "removing experts",
  recover: "recovering quality (EoRA)",
  train: "training",
  merge: "merging",
  surgery: "removing refusals",
};

/** A phase in words: a run's (`PHASE_WORDS`), or a pipeline's step, "Step 1: shrinking". */
export function phaseWords(phase: string): string | null {
  if (PHASE_WORDS[phase]) return PHASE_WORDS[phase];
  const m = /^(\d+)-([a-z_]+)$/.exec(phase);
  if (m) return `Step ${Number(m[1])}: ${STAGE_WORDS[m[2]] ?? m[2].replace(/_/g, " ")}`;
  return null;
}

/** The model's download while a running run has logged no step (the summary's `progress.download`):
 * "Getting the model · 1.2 GiB of 9.6 GiB" with its fraction, and `short`, for the sidebar,
 * "Getting the model · 12%"; the words alone and no fraction where the total is 0 (nothing to
 * fetch, or the size not known yet); null where the run is not getting its model. */
export function gettingModel(progress: Progress | null): { words: string; short: string; fraction: number | null } | null {
  const download = progress?.download;
  if (!download || typeof progress?.step === "number") return null;
  if (!(download.bytes_total > 0)) return { words: PHASE_WORDS.download, short: PHASE_WORDS.download, fraction: null };
  const fraction = Math.min(1, Math.max(0, download.bytes_done / download.bytes_total));
  return {
    words: `${PHASE_WORDS.download} · ${formatBytes(download.bytes_done)} of ${formatBytes(download.bytes_total)}`,
    short: `${PHASE_WORDS.download} · ${Math.floor(fraction * 100)}%`,
    fraction,
  };
}

const ENDINGS: Record<Ended, { headline: string; word: string; tone: Tone }> = {
  completed: { headline: "Finished", word: "Finished", tone: "neutral" },
  stopped: { headline: "Stopped and kept", word: "Stopped and kept", tone: "neutral" },
  paused: { headline: "Paused", word: "Paused", tone: "neutral" },
  cancelled: { headline: "Cancelled", word: "Cancelled", tone: "neutral" },
  refused: { headline: "Refused before it started", word: "Refused", tone: "bad" },
  failed: { headline: "Failed", word: "Failed", tone: "bad" },
  // Its process ended unrecorded once the Actuator that started it had closed (`JobStore._watch`).
  lost: { headline: "Ended when Actuator closed", word: "Interrupted", tone: "bad" },
};

/** A job Actuator closed on before it began (`lost` with no start). */
const LOST_QUEUED = { headline: "Actuator closed before it started", word: "Not started", tone: "bad" as Tone };

/** The exit code of a process the system ended with SIGKILL (the runner ends as its command did,
 * `server/runner.py`); a cancel the server sent is `cancelled`, never this. */
const KILLED = -9;

/** Kinds that can be stopped and kept (the server's KEEPS). */
const KEEP_KINDS = new Set(["train", "recipe", "resume"]);

function plainWords(raw: string): string {
  const text = raw.replace(/[_-]+/g, " ").trim();
  return text ? text[0].toUpperCase() + text.slice(1) : raw;
}

const REGRESSED_LABELS: Record<string, string> = {
  canary: "general skills",
  science: "scientific skills",
  safety: "safety",
  epistemic: "honesty",
  redteam: "red-team checks",
  behavioral: "behavior checks",
  training: "held-back examples",
  harness: "agent tasks",
  other: "other checks",
};

function regressedLabels(raw: string): string {
  const parts = raw
    .split("+")
    .filter(Boolean)
    .map((tag) => REGRESSED_LABELS[tag] ?? plainWords(tag).toLowerCase());
  return parts.length > 0 ? listed(parts) : "other checks";
}

export function outcomeWords(outcome: string, harness = false): { headline: string; word: string; tone: Tone } {
  if (outcome.startsWith("better_worse_")) {
    const what = regressedLabels(outcome.slice("better_worse_".length));
    const lead = harness ? "Better at your tasks" : "Better at your examples";
    return { headline: `${lead}, worse at ${what}`, word: "Regressed", tone: "bad" };
  }
  if (outcome.startsWith("worse_")) {
    const what = regressedLabels(outcome.slice("worse_".length));
    return { headline: `Worse at ${what}`, word: "Worse", tone: "bad" };
  }
  return (harness ? HARNESS_OUTCOMES[outcome] : undefined) ?? OUTCOMES[outcome] ?? { headline: plainWords(outcome), word: plainWords(outcome), tone: "neutral" };
}

/** A run that is a pipeline of steps (an agent-harness run): its steps as the server lists them. */
export function pipelineSteps(job: JobSummary): NonNullable<JobSummary["pipeline_steps"]> {
  return Array.isArray(job.pipeline_steps) ? job.pipeline_steps : [];
}

export function readRun(job: JobSummary): RunReading {
  const outcome = typeof job.outcome === "string" && job.outcome ? job.outcome : null;
  const unverified = outcome === "unverified";
  const counts = !unverified && job.counts ? job.counts : null;
  const base = {
    outcome,
    counts,
    unverified,
    canResume: job.resumable === true && job.status === "finished",
    canPause: false,
    canExport: false,
    hasHarnessArtifact: false,
    artifactKind: null as ArtifactKind | null,
    stop: null,
    cancelling: false,
    stopping: null,
    reason: null,
  };

  // A cancel the server accepted speaks for the job until it ends: no progress, nothing to stop or cancel.
  if (job.status !== "finished" && job.cancel_requested) {
    return { ...base, phase: job.status, ended: null, word: "Cancelling…", headline: "Cancelling…", tone: "live", progress: null, hasModel: false, canStop: false, canResume: false, cancelling: true };
  }
  if (job.status === "queued") {
    return { ...base, phase: "queued", ended: null, word: "Waiting", headline: "Waiting to start", tone: "live", progress: null, hasModel: false, canStop: false, canResume: false };
  }
  if (job.status === "running" && job.kind === "convert") {
    const at = job.progress?.convert;
    const fraction = job.progress?.fraction;
    // While it trains it finishes its step and saves its place; in a check there is nothing to save.
    const stopping = job.stop_requested
      ? at?.checking
        ? "pausing: what is done so far is kept"
        : "pausing: finishing its step and saving its place"
      : null;
    return {
      ...base,
      phase: "running",
      ended: null,
      word: at?.checking && at.checking !== "saving" ? "Checking" : typeof fraction === "number" ? `${Math.floor(fraction * 100)}%` : "Running",
      headline: stopping ? `${stopping[0].toUpperCase()}${stopping.slice(1)}` : "Converting",
      tone: "live",
      progress: job.progress ?? null,
      hasModel: false,
      canStop: false,
      // Before its first logged row it has no place to save.
      canPause: !job.stop_requested && (at?.stage_index != null || at?.checking != null),
      canResume: false,
      stopping,
    };
  }
  if (job.status === "running") {
    const { fraction, step, total_steps: total } = job.progress ?? {};
    const steps = pipelineSteps(job);
    const hasCompletedStep = steps.some((s) => s.status === "ok" || Boolean(s.receipt_path));
    // A pipeline (an agent-harness run) stops when the step it is on ends: the steps done are kept,
    // and the ones after it do not run.
    const stopping = !job.stop_requested
      ? null
      : steps.length > 0
        ? "stopping when this step ends, keeping the steps done"
        : typeof step === "number" && typeof total === "number" && step >= total
          ? "finishing as usual: it had already trained every step"
          : "stopping and keeping what it learned";
    // A pipeline says the step it is on; a run that trains one model, that it is training.
    const current = steps.find((s) => s.status === "running");
    const doing = current ? PHASE_WORDS[current.kind] ?? plainWords(current.kind) : steps.length > 0 ? "Running" : "Training";
    return {
      ...base,
      phase: "running",
      ended: null,
      word: typeof fraction === "number" ? `${Math.floor(fraction * 100)}%` : "Running",
      headline: stopping ? `${stopping[0].toUpperCase()}${stopping.slice(1)}` : doing,
      tone: "live",
      progress: job.progress ?? null,
      hasModel: false,
      // Before its first step (or first completed pipeline step) there is nothing to keep.
      canStop: (KEEP_KINDS.has(job.kind) || (job.kind === "pipeline" && steps.length > 0)) && !job.stop_requested && !job.trains_to_end && ((typeof step === "number" && step >= 1) || hasCompletedStep),
      canResume: false,
      stopping,
    };
  }

  const ended = job.ended ?? null;
  const kept = ended === "completed" || ended === "stopped";
  const hasModel = kept && job.model === true && !unverified;
  if (job.kind === "convert") return convertEnded(job, base, ended, hasModel);
  const isHarnessKind = job.artifact_kind === "harness_patch" || job.artifact_kind === "bundle";
  const artifactKind: ArtifactKind | null = kept
    ? isHarnessKind
      ? (job.artifact_kind as ArtifactKind)
      : !unverified
        ? (job.artifact_kind ?? (hasModel ? "model" : null))
        : null
    : null;
  const hasHarnessArtifact = kept && isHarnessKind;
  const steps = pipelineSteps(job);
  const stop = ended === "stopped" ? (steps.length > 0 ? stoppedAfterSteps(steps) : stoppedEarly(job.stopped_at)) : null;
  // A verdict speaks for a run that kept a model; an ending that kept nothing speaks for itself;
  // a run that began and then failed says where it stopped.
  const words = outcome && (kept || unverified)
    ? outcomeWords(outcome, Boolean(job.harness_verdict))
    : ended === "failed" && job.stopped_at
      ? { ...ENDINGS.failed, headline: failedWhere(job.stopped_at) }
      : ended === "stopped" && !stop
        ? ENDINGS.completed // stopped after its last step: it trained to the end
        : ended === "lost" && !job.started_at
          ? LOST_QUEUED
          : ended
            ? ENDINGS[ended]
            : { headline: "Ended", word: "Ended", tone: "neutral" as Tone };
  return {
    ...base,
    phase: "ended",
    ended,
    // A run stopped early says so wherever it is named: beside its verdict, or as its word where it has none.
    word: stop && !(outcome && kept) ? `${stop[0].toUpperCase()}${stop.slice(1)}` : words.word,
    headline: stop ? (outcome && kept ? `${words.headline} (${stop})` : `${stop[0].toUpperCase()}${stop.slice(1)} and kept`) : words.headline,
    tone: words.tone,
    progress: null,
    hasModel,
    canExport: hasModel,
    hasHarnessArtifact,
    artifactKind,
    canStop: false,
    stop,
    reason: ended === "failed" && job.exit_code === KILLED ? "The system ended it, most often because the computer ran out of memory." : null,
  };
}

/** A finished conversion's reading: its checks' result once they have all reported; else how it
 * ended and where (paused in stage 2 of 2; failed while checking it still chats). */
function convertEnded(job: JobSummary, base: Omit<RunReading, "phase" | "ended" | "word" | "headline" | "tone" | "progress" | "hasModel" | "canStop">, ended: Ended | null, hasModel: boolean): RunReading {
  const outcome = base.outcome;
  const where = convertWhereWords(job.stopped_at?.convert);
  let words: { headline: string; word: string; tone: Tone };
  if (ended === "completed" && outcome) {
    words = outcomeWords(outcome);
    const held = (job.blocked_by || []).map((b) => CONVERT_GATE_WORDS[b] ?? b);
    if (outcome === "blocked" && held.length) words = { ...words, headline: `Held back by ${listed(held)}` };
    // A check turned off in its settings did not pass: it was not run.
    const req = (job.request || {}) as Record<string, unknown>;
    const off = CONVERT_CHECK_FLAGS.filter((flag) => req[flag] === true).length;
    if (outcome === "passed" && off) {
      words =
        off === CONVERT_CHECK_FLAGS.length
          ? { headline: "No check was run", word: "Unchecked", tone: "neutral" }
          : { ...words, headline: "Passed the checks that ran" };
    }
  } else if (ended === "lost" && !job.started_at) {
    words = LOST_QUEUED;
  } else {
    const ending = ended ? ENDINGS[ended] : { headline: "Ended", word: "Ended", tone: "neutral" as Tone };
    words = where && ended !== "refused" && ended !== "completed" ? { ...ending, headline: `${ending.headline} ${where}` } : ending;
  }
  return {
    ...base,
    phase: "ended",
    ended,
    word: words.word,
    headline: words.headline,
    tone: words.tone,
    progress: null,
    hasModel,
    canExport: hasModel && outcome === "passed",
    canStop: false,
    reason: ended === "failed" && job.exit_code === KILLED ? "The system ended it, most often because the computer ran out of memory." : null,
  };
}

/** The estimate's figures an out-of-memory refusal carries when it was refused by the memory
 * estimate rather than running out (`actuator/errors.py` `plain`, which words the two apart). */
const ESTIMATED = ["need_gib", "gpu_gib", "memory_gib", "host_gib", "gpu_free_gib"];

/** Whether a run's refusal is that training ran out of memory as it ran (not the estimate's). */
function ranOutOfMemory(refusal: RefusalRecord | null | undefined): refusal is RefusalRecord {
  if (refusal?.code !== "out_of_memory") return false;
  const facts = refusal.facts ?? {};
  return facts.during !== "chat" && !ESTIMATED.some((key) => key in facts);
}

/** That an ended run can carry on, and from where: "Its progress up to step 50 was kept, so
 * Resume carries on from there." (the server's `resume_step`, the checkpoint Resume reads); null
 * where there is nothing to resume. After running out of memory (`refusal`, its record), Resume
 * takes no other settings and repeats the same steps, so it helps once memory something else held
 * is free; the words say so, and what to do if it runs out again: Train Again with Low Memory or
 * a smaller model (on a Mac a smaller model, as its refusal says). `besideRefusal`: the refusal's
 * own box is shown below the words (the Verdict page), and it gives those choices itself. */
export function resumeWords(job: JobSummary, refusal?: RefusalRecord | null, besideRefusal = false): string | null {
  if (!(job.resumable === true && job.status === "finished")) return null;
  const step = typeof job.resume_step === "number" ? job.resume_step : null;
  const kept = step !== null ? `Its progress up to step ${step} was kept` : "The progress it saved is in its folder";
  const from = step !== null ? "from there" : "from it";
  if (!ranOutOfMemory(refusal)) return step !== null ? `${kept}, so Resume carries on ${from}.` : `${kept}, so Resume can carry on ${from}.`;
  if (besideRefusal) return `${kept}: once more memory is free, Resume carries on ${from}.`;
  const instead = refusal.facts?.device === "mps" ? "a smaller model" : "Low Memory or a smaller model";
  return `${kept}. Once more memory is free, Resume carries on ${from}; if it runs out of memory again, Train Again with ${instead}.`;
}

/** "stopped at step 14 of 34" for Stop and Keep before the last step; null where the run had
 * trained every step when the stop came. Where the server does not say the step (an older one),
 * "stopped before its last step". */
function stoppedEarly(at: JobSummary["stopped_at"] | undefined): string | null {
  if (!at || typeof at.step !== "number") return "stopped before its last step";
  if (typeof at.total_steps !== "number") return `stopped at step ${at.step}`;
  return at.step < at.total_steps ? `stopped at step ${at.step} of ${at.total_steps}` : null;
}

/** "stopped after 3 of 5 steps" for a pipeline stopped at a step's end; null where every step ran. */
function stoppedAfterSteps(steps: NonNullable<JobSummary["pipeline_steps"]>): string | null {
  const done = steps.filter((s) => s.status === "ok").length;
  return done < steps.length ? `stopped after ${done} of ${steps.length} steps` : null;
}

/** "Failed at step 30 of 100", or the phase it was in where it logged no step. */
function failedWhere(at: NonNullable<JobSummary["stopped_at"]>): string {
  if (typeof at.step === "number") return `Failed at step ${at.step}${typeof at.total_steps === "number" ? ` of ${at.total_steps}` : ""}`;
  const phase = at.phase ? phaseWords(at.phase) ?? undefined : undefined;
  return phase ? `Failed while ${phase[0].toLowerCase()}${phase.slice(1)}` : ENDINGS.failed.headline;
}

/** Kinds that are attempts at a model, listed as a project's runs (the rest are jobs on a run). */
const NOT_RUNS = new Set(["export", "push", "diff", "generate", "data-validate", "data-split", "data-filter"]);

export function isRun(job: JobSummary): boolean {
  return !NOT_RUNS.has(job.kind);
}

export const KIND_WORDS: Record<string, string> = {
  train: "Training",
  recipe: "Recipe file",
  resume: "Resumed",
  search: "Search",
  eval: "Judged on another test",
  merge: "Merge",
  abliterate: "Refusals removed",
  convert: "Conversion",
  steer: "Concept steering",
  diff: "Model diff",
  pipeline: "Smaller copy",
  "compress-rotate": "Weights rotated",
  "compress-prune": "Experts removed",
  "compress-recover": "Quality recovered (EoRA)",
  export: "Export",
  push: "Push",
  generate: "Writing examples",
  "data-validate": "Check examples",
  "data-split": "Split examples",
  "data-filter": "Filter examples",
};

/** A project's runs, oldest first. A judging left over from a removed run is not one of them
 * (`isLeftover`). */
export function projectRuns(jobs: JobSummary[], project: string): JobSummary[] {
  return jobs
    .filter((j) => j.project === project && isRun(j) && !isLeftover(j, jobs))
    .sort((a, b) => a.created_at.localeCompare(b.created_at));
}

/** Kinds made from a run, which go when it is removed (the server's `BY_JOB`): its exports, its
 * pushes to Hugging Face, its model diffs, and its judgings on another test. */
const MADE_KINDS = new Set(["export", "push", "eval", "diff"]);

/** `path` is `folder` or inside it, at a path-separator boundary (`/a/report2` is not inside
 * `/a/report`), in either path style. */
function inside(path: string, folder: string): boolean {
  const base = folder.replace(/[\\/]+$/, "");
  return path === base || path.startsWith(`${base}/`) || path.startsWith(`${base}\\`);
}

/** The listed job an export, push or judging was made from, by the server's rule (`DELETE
 * /v0/jobs/{id}`): the one its `request.job` names; else, as for an export the Export page
 * starts (which names the model by its path), the one whose `report` folder holds the model it
 * took (`source`), the innermost where folders nest. null for any other kind, or where it was
 * made from nothing listed. */
export function madeFromJob(job: JobSummary, jobs: JobSummary[]): JobSummary | null {
  if (!MADE_KINDS.has(job.kind)) return null;
  const named = (job.request || {}).job;
  const byId = typeof named === "string" ? jobs.find((j) => j.id === named && j.id !== job.id) : undefined;
  if (byId) return byId;
  let from: JobSummary | null = null;
  for (const j of jobs) {
    if (j.id !== job.id && job.source && inside(job.source, j.report) && (!from || j.report.length > from.report.length)) from = j;
  }
  return from;
}

/** Whether `job` belongs to `run`: made from it, or from a job that belongs to it. Removing the
 * run removes every one of them. */
export function belongsTo(job: JobSummary, run: JobSummary, jobs: JobSummary[]): boolean {
  const seen = new Set<string>();
  for (let from = madeFromJob(job, jobs); from && !seen.has(from.id); from = madeFromJob(from, jobs)) {
    if (from.id === run.id) return true;
    seen.add(from.id);
  }
  return false;
}

/** An export, push or judging made from nothing listed: its run was removed without it. No run's
 * page shows it, so its project lists it apart. */
export function isLeftover(job: JobSummary, jobs: JobSummary[]): boolean {
  return MADE_KINDS.has(job.kind) && madeFromJob(job, jobs) === null;
}

/** Whether `job`, a job made from it, or another active job reading from its folder is still
 * queued or running (matches `DELETE /v0/jobs/{id}`'s conflict rule). */
export function busyForRemoval(job: JobSummary, jobs: JobSummary[]): boolean {
  const going = [job, ...jobs.filter((j) => belongsTo(j, job, jobs))];
  if (going.some((j) => j.status !== "finished")) return true;
  const goingIds = new Set(going.map((j) => j.id));
  const goingFolders = going.map((j) => j.report).filter(Boolean);
  for (const other of jobs) {
    if (other.status === "finished" || goingIds.has(other.id)) continue;
    const req = other.request || {};
    if (typeof req.job === "string" && goingIds.has(req.job)) return true;
    if (other.source && goingFolders.some((f) => inside(other.source, f))) return true;
    for (const key of ["model", "source_path", "resume_from", "from"]) {
      const val = req[key];
      if (typeof val === "string" && goingFolders.some((f) => inside(val, f))) return true;
    }
  }
  return false;
}

/** "a, b and c"; "a, b, and c" where a part holds a comma of its own, so the parts stay apart. */
function listed(parts: string[]): string {
  if (parts.length < 2) return parts[0] ?? "";
  const and = parts.some((p) => p.includes(",")) ? ", and " : " and ";
  return `${parts.slice(0, -1).join(", ")}${and}${parts[parts.length - 1]}`;
}

/** "its 3 exports (709.2 MiB for the 2 that finished)": every export counted, and the size of
 * those that wrote files (only a completed export has `artifact.size_bytes`). */
function exportsWords(exports: JobSummary[]): string | null {
  const n = exports.length;
  if (n === 0) return null;
  const sized = exports.flatMap((j) => (typeof j.artifact?.size_bytes === "number" ? [j.artifact.size_bytes] : []));
  const what = n === 1 ? "its export" : `its ${n} exports`;
  if (sized.length === 0) return what;
  const total = formatBytes(sized.reduce((a, b) => a + b, 0));
  return sized.length === n ? `${what} (${total})` : `${what} (${total} for the ${sized.length === 1 ? "one" : sized.length} that finished)`;
}

/** A completed export that also added its model to Ollama, which keeps its own copy. */
function toOllama(job: JobSummary): boolean {
  return job.kind === "export" && Boolean(job.artifact) && typeof (job.request || {}).ollama === "string";
}

const EXPORT_FOLDERS = new Set(["export-native", "export-adapter"]);

/** The test or benchmark name of a judging (`eval`) job from its request, or null. */
function evalTestName(job: JobSummary): string | null {
  const req = (job.request || {}) as Record<string, unknown>;
  const data = req.data;
  if (typeof data === "string" && data.trim()) {
    const trimmed = data.trim();
    if (trimmed.startsWith("example:")) return "Sample";
    const leaf = lastPart(trimmed.split("@")[0]);
    const stem = leaf.replace(/\.[^.]+$/, "");
    if (stem && stem !== "source") return stem;
  }
  for (const key of ["pack", "eval"] as const) {
    const raw = req[key];
    const items = Array.isArray(raw) ? raw : typeof raw === "string" ? [raw] : [];
    const names = items
      .filter((v): v is string => typeof v === "string" && v.trim().length > 0)
      .map((v) => v.trim());
    if (names.length > 0) return names.join(", ");
  }
  return null;
}

/** What removing `job` deletes, said before "This cannot be undone.": the job itself (a run's
 * folder, or one export, push or judging) and every job that belongs to it (`belongsTo`), all
 * of which the server removes with it. The server deletes only each job's folder in the folder
 * the projects are kept in (`runsFolder`, the server's root; `JobStore.remove`): what a job wrote
 * to a folder outside it (its `out`, where its report then is) stays, and is said to. Where the
 * projects folder is not known, nothing is said to stay. */
export function removalWords(job: JobSummary, jobs: JobSummary[], runsFolder: string | null): string {
  const outside = (j: JobSummary) => runsFolder !== null && Boolean(j.report) && !inside(j.report, runsFolder);
  const made = jobs.filter((j) => belongsTo(j, job, jobs));
  const pushed = made.filter((j) => j.kind === "push");
  const judged = made.filter((j) => j.kind === "eval");
  const diffs = made.filter((j) => j.kind === "diff");
  const size = job.artifact?.size_bytes != null ? ` (${formatBytes(job.artifact.size_bytes)})` : "";
  // An export's `artifact` is its one GGUF file, else the folder it wrote.
  const itself = outside(job)
    ? "Its record on this computer is deleted"
    : job.kind === "export"
      ? !job.artifact
        ? "Its record on this computer, with any files it wrote, is deleted"
        : job.artifact.path.toLowerCase().endsWith(".gguf")
          ? `Its file on this computer${size} is deleted`
          : `Its files on this computer${size} are deleted`
      : job.kind === "push"
        ? "Its record on this computer is deleted"
        : job.kind === "eval"
          ? "Its record on this computer, with its scores, is deleted"
          : job.kind === "diff"
            ? "Its record on this computer, with its model diff, is deleted"
            : pipelineRoot(job, jobs)
              ? // A resumed pipeline's copy is where its first run wrote it, so it stays with that run.
                job.artifact && job.report && !inside(job.artifact.path, job.report)
                ? "Its record on this computer is deleted; the smaller copy stays with the run it resumed"
                : `Its folder on this computer, with ${job.artifact ? `the smaller copy it made${size}` : "what it made"} and its record, is deleted`
            : "Its folder on this computer, with its model and its record, is deleted";
  // What it, or an export made from it, saved outside the projects folder: the server leaves it there.
  const away = made.filter((j) => j.kind === "export" && outside(j)).length;
  const stays = [
    !outside(job) || job.kind === "push"
      ? null
      : job.kind === "export"
        ? // Its one GGUF file is named as saved; a folder of files is named by where it is, since
          // its own name is the job's id.
          !job.artifact
          ? "What it saved is outside the folder your projects are kept in, so it stays."
          : job.artifact.path.toLowerCase().endsWith(".gguf")
            ? `The file it saved, ${lastPart(job.artifact.path)}, is outside the folder your projects are kept in, so it stays.`
            : `The files it saved are outside the folder your projects are kept in, so they stay, in ${job.artifact.path}.`
        : job.kind === "eval"
          ? "Its scores are outside the folder your projects are kept in, so they stay."
          : job.kind === "diff"
            ? "Its model diff is outside the folder your projects are kept in, so it stays."
            : "Its folder, with its model, is outside the folder your projects are kept in, so it stays.",
    away ? `${away === 1 ? "One of its exports was" : `${away} of its exports were`} saved outside the folder your projects are kept in, so what ${away === 1 ? "it" : "they"} saved stays.` : null,
  ];
  // A judging has its own row in its project's table: it is named by that row, so the person sees
  // that the row goes too (never by an internal export folder name like `export-native`).
  const rows = judged.map((j) => {
    const label =
      j.project && j.project !== job.project
        ? EXPORT_FOLDERS.has(j.project)
          ? evalTestName(j)
          : j.project
        : null;
    return `${label ? `${label} · ` : ""}${runName(j)}`;
  });
  const also = [
    rows.length ? `${listed(rows)}, ${rows.length === 1 ? "its judging on another test" : "its judgings on other tests"}` : null,
    diffs.length ? (diffs.length === 1 ? "its model diff" : `its ${diffs.length} model diffs`) : null,
    exportsWords(made.filter((j) => j.kind === "export" && !outside(j))),
    pushed.length ? (pushed.length === 1 ? "the record of its push to Hugging Face" : `the records of its ${pushed.length} pushes to Hugging Face`) : null,
  ].filter((p): p is string => p !== null);
  return [
    `${itself}${also.length ? `, along with ${listed(also)}` : ""}.`,
    ...stays,
    job.kind === "push" || pushed.length ? "What was pushed stays on Hugging Face." : null,
    [job, ...made].some(toOllama) ? "What was added to Ollama stays there." : null,
  ]
    .filter(Boolean)
    .join(" ");
}

/** A training run's number in its project, as the server fixed it when the run was made (never
 * its place in a list, which changes when an earlier run is removed); null for any other job. */
export function runNumber(job: JobSummary): number | null {
  return typeof job.run_number === "number" ? job.run_number : null;
}

export function runName(job: JobSummary): string {
  const n = runNumber(job);
  return n !== null ? `Run ${n}` : KIND_WORDS[job.kind] || job.kind;
}

/** "31/40" for lists: better of all scored. */
function countsShort(counts: Counts): string {
  return `${counts.better}/${counts.n}`;
}

export function countsSentence(counts: Counts, outcome?: string | null): string {
  const w = (o: "better" | "same" | "worse") => fitWord(o, outcome).toLowerCase();
  return `${counts.better} ${w("better")} · ${counts.same} ${w("same")} · ${counts.worse} ${w("worse")}`;
}

/** A held-back example's outcome in words. Where the run's test answers failed their check, the
 * counts measure only how closely it predicts the expected answers, so they are never called
 * better: closer, the same or further. */
export function fitWord(o: "better" | "same" | "worse", outcome?: string | null): string {
  if (outcome === "generation_warning") return o === "better" ? "Closer" : o === "worse" ? "Further" : "Same";
  return outcomeWords(o).word;
}

/** A run's short text in a list (the sidebar): its counts ("31/40") only when the verdict is
 * better, else its verdict word ("Worse", "Same", "Bad answers"); a run stopped early says so
 * first, where `stopped` asks (a run's own row; a project's row has its name to fit beside it). */
export function listText(reading: RunReading, stopped = true): string {
  if (!stopped && reading.stop && !reading.outcome) return "Stopped";
  const text = reading.counts && reading.outcome === "better" ? countsShort(reading.counts) : reading.word;
  // Without a verdict its word already says where it was stopped.
  return stopped && reading.stop && reading.outcome ? `Stopped · ${text}` : text;
}
