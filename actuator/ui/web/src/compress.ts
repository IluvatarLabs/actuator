// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// Making a smaller copy of a model: the steps a person can put together (the command line's
// pipeline stages, `actuator run` with a `stages:` recipe), their plain words, and the recipe
// file they make. Each step's settings are the command line's own options by name (`actuator
// export`, `actuator compress rotate|prune`, `actuator eval`), listed by the server. Whether a
// combination works is the server's check (`POST /v0/validate`), except what a step means here:
// the check compares a smaller copy, so it follows a shrink.

import { formatBytes, formatGib } from "./strings";
import type { AddonInfo, DoctorReport, JobSummary, PipelineStage, QuantizedEntry } from "./types";

/** The built-in sample questions, as the page names them, and the file the server reads for them
 * (`resolve_examples` stores that path in a job's request). */
export const SAMPLE = "example:tiny-sft";
export const SAMPLE_FILE = /[\\/]actuator[\\/]examples[\\/]tiny-sft\.jsonl$/;

/** Where the smaller copy runs: the export's runtime. */
export type Target = "gguf" | "mlx" | "vllm";

/** A step a person can add, in the order a pipeline runs them by default. `merge` comes first
 * where the model is a run that kept a LoRA adapter: every later step works on full weights. */
export type StepKind = "merge" | "rotate" | "prune" | "shrink" | "recover" | "draft_head" | "check";

export interface Step {
  id: string;
  kind: StepKind;
  /** The shrink step's runtime. */
  target?: Target;
  /** Settings by their stage key, which is the command line's option name. */
  values: Record<string, unknown>;
}

export const TARGETS: Record<Target, { title: string; forWords: string; runs: string; about: string }> = {
  gguf: {
    title: "Ollama or LM Studio",
    forWords: "Ollama or LM Studio",
    runs: "a GGUF file",
    about: "One file that Ollama, LM Studio and llama.cpp run, on any computer.",
  },
  mlx: {
    title: "A Mac",
    forWords: "a Mac",
    runs: "an MLX model",
    about: "A folder that runs fastest on an Apple silicon Mac, in LM Studio or mlx-lm.",
  },
  vllm: {
    title: "A vLLM server",
    forWords: "a vLLM server",
    runs: "a vLLM checkpoint",
    about: "A checkpoint a vLLM server serves on NVIDIA graphics cards.",
  },
};

export const STEP_WORDS: Record<StepKind, { title: string; about: string }> = {
  merge: {
    title: "Merge the adapter into the model",
    about: "Your run kept what it learned as an adapter beside the original model; this folds it into a full copy first, as every way out does.",
  },
  rotate: {
    title: "Rotate the weights",
    about: "Spreads out the few extreme values that make 4-bit copies lose quality (SpinQuant). Runs before the shrink.",
  },
  prune: {
    title: "Remove rarely used experts",
    about: "For mixture-of-experts models: drops the experts your examples use least (REAP), so the model is smaller before it is shrunk.",
  },
  shrink: { title: "Shrink", about: "" },
  recover: {
    title: "Recover Quality (EoRA)",
    about: "Fits a lightweight low-rank adapter to recover accuracy lost during vLLM quantization, with no gradient training.",
  },
  draft_head: {
    title: "Speed Up Generation (Draft Head)",
    about: "Trains a speculative decoding draft head (EAGLE-3 or MTP) against the final weights for faster generation on Linux CUDA.",
  },
  check: {
    title: "Check how close it stays",
    about: "Compares the smaller copy with the full model on the examples it is checked on: the next token each picks, the first tokens of each reply, and whether replies come out blank, repeating or unreadable.",
  },
};

/** The stage keys each step takes (`recipes/sequence.py`'s stage models), so only a setting the
 * stage reads is sent. Its name is the command line's option name, except where noted. */
const STAGE_KEYS: Record<string, string[]> = {
  merge: [],
  rotate: ["rotations", "block_size"],
  prune: ["method", "keep_ratio"],
  gguf: ["quant", "target_vram", "max_kld", "context", "kv_quant", "cpu_moe", "imatrix", "calibration_mode", "calibration_mix", "no_nextn", "mtp"],
  mlx: ["mlx_method", "q_bits", "q_mode", "q_group_size", "quant_predicate", "target_bpw", "dwq_cache_targets"],
  vllm: ["scheme", "algorithm", "pre_transform", "kv_quant", "calibration_mode"],
  recover: ["method", "rank", "max_samples", "tikhonov", "max_seq_len"],
  draft_head: ["method", "epochs", "steps", "gguf_out", "draft_arch"],
  check: ["kv_quant", "context", "cpu_moe", "strict_gate"],
};

/** The option a stage key is listed under, where its name differs (`--vllm SCHEME`). */
export const OPTION_OF: Record<string, string> = { scheme: "vllm" };

/** The server's option list a step's settings come from (`GET /v0/jobs/options?kind=`). */
export function optionKind(step: Step): string | null {
  if (step.kind === "merge") return null;
  if (step.kind === "rotate") return "compress-rotate";
  if (step.kind === "prune") return "compress-prune";
  if (step.kind === "recover") return "compress-recover";
  if (step.kind === "draft_head") return "compress-draft-head";
  if (step.kind === "check") return "eval";
  return "export";
}

/** The stage keys a step's settings are written under. */
export function stageKeys(step: Step): string[] {
  if (step.kind === "shrink") return STAGE_KEYS[step.target ?? "gguf"];
  return STAGE_KEYS[step.kind] ?? [];
}

/** Settings a step's own controls already show, so its other settings list leaves them out. */
export const SIMPLE_KEYS: Record<string, string[]> = {
  merge: [],
  gguf: ["target_vram", "context"],
  mlx: [],
  vllm: ["scheme"],
  rotate: [],
  prune: ["keep_ratio"],
  recover: ["method", "rank"],
  draft_head: ["method"],
  check: [],
};

let nextId = 1;
export function stepId(): string {
  nextId += 1;
  return `step-${nextId}`;
}

/** The memory the smaller copy should fit in on this computer, in whole gigabytes: the smallest
 * graphics card's, else the Mac's unified memory, else the computer's; null while unknown. */
export function machineMemoryGb(doctor: DoctorReport | null): number | null {
  if (!doctor) return null;
  const cards = (doctor.gpus || []).map((g) => g.memory_gib).filter((m): m is number => typeof m === "number" && m > 0);
  const gib = cards.length > 0 ? Math.min(...cards) : (doctor.memory_gib?.[0] ?? doctor.host_memory_gib ?? null);
  return typeof gib === "number" && gib > 0 ? Math.max(1, Math.floor(gib)) : null;
}

export function onAppleSilicon(doctor: DoctorReport | null): boolean {
  return doctor?.device === "mps";
}

export function hasNvidia(doctor: DoctorReport | null): boolean {
  if (!doctor || onAppleSilicon(doctor)) return false;
  return doctor.device === "cuda" || (doctor.gpus || []).length > 0;
}

/** Why a runtime cannot be made on this computer, in one sentence; null where it can. MLX is made
 * only on an Apple silicon Mac (mlx-lm); vLLM's checkpoints are made by llm-compressor, which
 * runs on NVIDIA graphics cards in its own add-on. */
export function targetBlocked(target: Target, doctor: DoctorReport | null): string | null {
  if (!doctor) return null;
  if (target === "mlx" && !onAppleSilicon(doctor)) return "Made only on an Apple silicon Mac.";
  if (target === "vllm" && !hasNvidia(doctor)) return "Made only on a computer with an NVIDIA graphics card.";
  return null;
}

/** The add-on a step runs in, where it needs one: llm-compressor's own environment for a vLLM
 * shrink, a rotation, an expert pruning, or EoRA recovery; SpecForge's isolated Linux CUDA
 * environment for a speculative draft head; vLLM itself for the check of a copy made for vLLM
 * (the last shrink before it, as `stageOf` names the check's runtime). */
export function stepAddon(step: Step, steps: Step[] = []): string | null {
  if (step.kind === "rotate" || step.kind === "prune" || step.kind === "recover") return "vllm-export";
  if (step.kind === "draft_head") return "speculative";
  if (step.kind === "shrink" && step.target === "vllm") return "vllm-export";
  if (step.kind === "check") {
    const at = steps.findIndex((s) => s.id === step.id);
    const shrink = [...steps.slice(0, at < 0 ? 0 : at)].reverse().find((s) => s.kind === "shrink");
    if ((shrink?.target ?? null) === "vllm") return "vllm";
  }
  return null;
}

/** The first add-on a catalog recipe's raw stages need that is not installed yet (handles recipes
 * that include stages like `train` outside the step editor). */
export function recipeMissingAddon(
  stages: { kind: string; config: Record<string, unknown> }[],
  addons: AddonInfo[],
  doctor?: DoctorReport | null,
): AddonInfo | null {
  let firstInstallable: AddonInfo | null = null;
  let lastRuntime: string | null = null;
  for (const stage of stages) {
    const k = stage.kind;
    const cfg = stage.config || {};
    let name: string | null = null;
    if (k === "rotate" || k === "prune") {
      name = "vllm-export";
      lastRuntime = null;
    } else if (k === "recover") {
      name = "vllm-export";
    } else if (k === "draft_head") {
      name = "speculative";
    } else if (k === "export") {
      lastRuntime = typeof cfg.runtime === "string" ? cfg.runtime : "gguf";
      if (lastRuntime === "vllm") name = "vllm-export";
    } else if (k === "eval") {
      const rt = typeof cfg.runtime === "string" && cfg.runtime !== "auto" ? cfg.runtime : lastRuntime;
      if (rt === "vllm") name = "vllm";
    } else {
      lastRuntime = null;
    }
    const addon = name ? addons.find((a) => a.name === name) ?? null : null;
    if (!addon || addon.installed) continue;
    if (addon.available === false) return addon;
    if (k === "export" && doctor && (lastRuntime === "gguf" || lastRuntime === "mlx" || lastRuntime === "vllm") && targetBlocked(lastRuntime, doctor)) {
      continue;
    }
    if (!firstInstallable) firstInstallable = addon;
  }
  return firstInstallable;
}

/** The first add-on these steps need that is not installed yet: an unavailable add-on takes
 * precedence over an installable one, and steps already blocked on this computer's hardware
 * do not offer an install button. */
export function missingAddon(steps: Step[], addons: AddonInfo[], doctor?: DoctorReport | null): AddonInfo | null {
  let firstInstallable: AddonInfo | null = null;
  for (const step of steps) {
    const name = stepAddon(step, steps);
    const addon = name ? addons.find((a) => a.name === name) ?? null : null;
    if (!addon || addon.installed) continue;
    if (addon.available === false) return addon;
    if (step.kind === "shrink" && doctor && targetBlocked(step.target ?? "gguf", doctor)) continue;
    if (!firstInstallable) firstInstallable = addon;
  }
  return firstInstallable;
}

export function addonReady(addons: AddonInfo[], name: string): boolean {
  return addons.some((a) => a.name === name && a.installed);
}

/** The runtime that suits this computer: an MLX model on an Apple silicon Mac, else a GGUF file. */
export function defaultTarget(doctor: DoctorReport | null): Target {
  return onAppleSilicon(doctor) ? "mlx" : "gguf";
}

/** MLX's sizes: a mix of 4 and 6 bits (more bits where they matter), plain 4-bit, plain 8-bit. */
export const MLX_SIZES: { id: string; label: string; values: Record<string, unknown> }[] = [
  { id: "mixed_4_6", label: "Mixed 4 and 6 bits", values: { q_mode: "affine", quant_predicate: "mixed_4_6", q_bits: undefined } },
  { id: "4", label: "4 bits", values: { q_bits: 4, quant_predicate: undefined, q_mode: undefined } },
  { id: "8", label: "8 bits", values: { q_bits: 8, quant_predicate: undefined, q_mode: undefined } },
];

export function mlxSize(values: Record<string, unknown>): string {
  const set = (v: unknown) => v !== undefined && v !== null && v !== "";
  // A mix of 4 and 6 bits is its predicate, whatever base bits are named beside it.
  if (values.quant_predicate === "mixed_4_6" && (!set(values.q_mode) || values.q_mode === "affine")) return "mixed_4_6";
  if (set(values.quant_predicate) || (set(values.q_mode) && values.q_mode !== "affine")) return "custom";
  // Without bits named, mlx-lm makes 4-bit weights.
  if (!set(values.q_bits) || values.q_bits === 4) return "4";
  return values.q_bits === 8 ? "8" : "custom";
}

/** The conversation-memory (KV cache) type in words: "8 bits (q8_0)". */
function kvWords(raw: unknown): string {
  const v = String(raw).toLowerCase();
  const bits = v === "f16" ? "16" : v === "q8_0" || v === "fp8" || v === "8" ? "8" : v === "q4_0" || v === "4" ? "4" : null;
  return bits ? `${bits} bits (${String(raw)})` : String(raw);
}

/** vLLM schemes as `actuator export --vllm` names them, in words. */
export const VLLM_SCHEMES: { id: string; label: string }[] = [
  { id: "W4A16", label: "4-bit weights (W4A16)" },
  { id: "FP8_DYNAMIC", label: "8-bit floating point (FP8)" },
  { id: "FP8_BLOCK", label: "8-bit floating point, in blocks (FP8 block)" },
  { id: "W8A8", label: "8-bit weights and activations (W8A8)" },
  { id: "NVFP4", label: "4-bit floating point, Blackwell cards (NVFP4)" },
];

/** A new shrink step for `target`, with what suits this computer. */
export function shrinkStep(target: Target, doctor: DoctorReport | null, tuned: boolean): Step {
  if (target === "gguf") {
    const gb = machineMemoryGb(doctor);
    return {
      id: stepId(),
      kind: "shrink",
      target,
      values: {
        target_vram: `${gb ?? 8}GB`,
        context: 4096,
        // An importance matrix keeps the weights that matter most; it is worked out from examples.
        ...(tuned ? { imatrix: true, calibration_mode: "assistant-dense" } : {}),
      },
    };
  }
  if (target === "mlx") return { id: stepId(), kind: "shrink", target, values: { ...MLX_SIZES[0].values } };
  return { id: stepId(), kind: "shrink", target, values: { scheme: "W4A16" } };
}

export function newStep(kind: StepKind, doctor: DoctorReport | null, tuned: boolean, target?: Target): Step {
  if (kind === "shrink") return shrinkStep(target ?? defaultTarget(doctor), doctor, tuned);
  if (kind === "prune") return { id: stepId(), kind, values: { keep_ratio: 0.75 } };
  if (kind === "recover") return { id: stepId(), kind, values: { method: "eora", rank: 64 } };
  if (kind === "draft_head") return { id: stepId(), kind, values: { method: "eagle3" } };
  return { id: stepId(), kind, values: {} };
}

/** The steps a person starts from: shrink for this computer, then check how close it stays;
 * first, for a run that kept a LoRA adapter, merge it into the model (`adapter`). */
export function starterSteps(doctor: DoctorReport | null, tuned: boolean, adapter = false): Step[] {
  return [...(adapter ? [newStep("merge", doctor, tuned)] : []), newStep("shrink", doctor, tuned), newStep("check", doctor, tuned)];
}

/** `steps` with a merge step first where the model is a LoRA adapter (and none where it is not),
 * since the merge is not a choice: every later step needs full weights. */
export function withMerge(steps: Step[], adapter: boolean, doctor: DoctorReport | null): Step[] {
  const rest = steps.filter((s) => s.kind !== "merge");
  return adapter ? [newStep("merge", doctor, false), ...rest] : rest;
}

/** A recipe's stages (the catalog's, or a pipeline's as it ran) as steps; null where one is a
 * kind these steps cannot show (training, refusal removal, a draft head), so the recipe file
 * is the way to change it. */
export function stepsOf(stages: { kind: string; config: Record<string, unknown> }[]): Step[] | null {
  const out: Step[] = [];
  for (const s of stages) {
    // Whether the shrink compares by itself is the steps' to say (`stageOf`), not a setting carried over.
    const { runtime, eval: evalSpec, no_judge: _j, ...rest } = s.config;
    void _j;
    if (s.kind === "export" && (runtime === "gguf" || runtime === "mlx" || runtime === "vllm" || runtime === undefined))
      out.push({ id: stepId(), kind: "shrink", target: (runtime as Target | undefined) ?? "gguf", values: rest });
    else if (s.kind === "eval") {
      const allowed = new Set(STAGE_KEYS.check);
      const values: Record<string, unknown> = Object.fromEntries(Object.entries(rest).filter(([k]) => allowed.has(k)));
      if (typeof evalSpec === "string" && evalSpec.trim()) values.eval = evalSpec.trim();
      else if (Array.isArray(evalSpec) && evalSpec.length > 0) {
        const joined = evalSpec.map((item) => String(item).trim()).filter(Boolean).join(",");
        if (joined) values.eval = joined;
      }
      out.push({ id: stepId(), kind: "check", values });
    } else if (s.kind === "recover") {
      const { calibration_samples, ...other } = rest;
      const values =
        calibration_samples !== undefined && other.max_samples === undefined
          ? { ...other, max_samples: calibration_samples }
          : other;
      out.push({ id: stepId(), kind: "recover", values });
    } else if (s.kind === "rotate" || s.kind === "prune" || s.kind === "draft_head") out.push({ id: stepId(), kind: s.kind, values: rest });
    else if (s.kind === "merge" && (rest.mode === undefined || rest.mode === "adapter")) out.push({ id: stepId(), kind: "merge", values: {} });
    else return null;
  }
  return out;
}

/** A step's title, as the list of steps and a run's stages say it. */
export function stepTitle(step: Step): string {
  if (step.kind === "shrink") return `Shrink for ${TARGETS[step.target ?? "gguf"].forWords}`;
  return STEP_WORDS[step.kind].title;
}

/** A value as a recipe holds it: a list setting given as text ("r1,r2") is a list. */
function stageValue(key: string, value: unknown): unknown {
  if (key === "rotations" && typeof value === "string") return value.split(",").map((s) => s.trim()).filter(Boolean);
  return value;
}

/** A step as a pipeline stage (`recipes/sequence.py`). The check reads the KV-cache type the
 * shrink was sized for, so it measures the copy as it will run, unless the person set the
 * check's own; its comparison window stays its own (`actuator eval --context`, 512 by default):
 * the shrink's context is the room for a conversation, and a wider window needs more examples.
 * A GGUF shrink followed by a check leaves the comparing to the check (`no_judge`), so it is
 * done once. */
export function stageOf(step: Step, steps: Step[]): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  const at = steps.indexOf(step);
  if (step.kind === "shrink") {
    out.kind = "export";
    out.runtime = step.target ?? "gguf";
    const next = steps.slice(at + 1).find((s) => s.kind === "shrink" || s.kind === "check");
    if ((step.target ?? "gguf") === "gguf" && next?.kind === "check" && step.values.no_judge === undefined) out.no_judge = true;
  } else if (step.kind === "check") {
    out.kind = "eval";
    const evalSpec = step.values.eval;
    out.eval =
      typeof evalSpec === "string" && evalSpec.trim()
        ? evalSpec.trim()
        : Array.isArray(evalSpec) && evalSpec.length > 0
          ? evalSpec.map((item) => String(item).trim()).filter(Boolean).join(",") || "quantized"
          : "quantized";
    const shrink = [...steps.slice(0, at)].reverse().find((s) => s.kind === "shrink");
    if (shrink) {
      out.runtime = shrink.target ?? "gguf";
      const v = shrink.values.kv_quant;
      if (v !== undefined && v !== null && v !== "" && step.values.kv_quant === undefined) out.kv_quant = v;
    }
  } else out.kind = step.kind;
  for (const key of stageKeys(step)) {
    const v =
      step.kind === "recover" && key === "max_samples" && step.values.max_samples === undefined
        ? step.values.calibration_samples
        : step.values[key];
    if (v !== undefined && v !== null && v !== "") {
      const outKey = step.kind === "recover" && key === "max_samples" ? "calibration_samples" : key;
      out[outKey] = stageValue(key, v);
    }
  }
  return out;
}

// ---------------------------------------------------------------- the recipe file

const PLAIN = /^[A-Za-z_][A-Za-z0-9_./-]*$/;
const RESERVED = /^(true|false|yes|no|on|off|null|~|y|n)$/i;

function scalar(value: unknown): string {
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  if (value === null || value === undefined) return "null";
  const s = String(value);
  return PLAIN.test(s) && !RESERVED.test(s) ? s : JSON.stringify(s);
}

/** The steps as the recipe file `actuator run` reads (a pipeline: `stages:`). */
export function pipelineYaml(name: string, model: string, steps: Step[]): string {
  const lines = [`name: ${scalar(name || "my-smaller-copy")}`, `model: ${scalar(model || "owner/name")}`, "stages:"];
  for (const step of steps) {
    const stage = stageOf(step, steps);
    let first = true;
    for (const [key, value] of Object.entries(stage)) {
      const lead = first ? "  - " : "    ";
      first = false;
      if (Array.isArray(value)) {
        lines.push(`${lead}${key}:`);
        for (const item of value) lines.push(`      - ${scalar(item)}`);
      } else lines.push(`${lead}${key}: ${scalar(value)}`);
    }
  }
  return `${lines.join("\n")}\n`;
}

/** A recipe name from a model's name: "Qwen/Qwen3-0.6B" makes "qwen3-0-6b-smaller". */
export function recipeName(model: string): string {
  const leaf = model.trim().split(/[\\/]/).filter(Boolean).pop() ?? "";
  const slug = leaf.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 48);
  return slug ? `${slug}-smaller` : "my-smaller-copy";
}

/** Whether a step reads examples to tune the shrink (an importance matrix, a calibrated method),
 * so the examples it learns from are asked for. */
export function stepTunes(step: Step): boolean {
  if (step.kind === "prune" || step.kind === "recover" || step.kind === "draft_head") return true;
  if (step.kind !== "shrink") return false;
  if (step.target === "gguf") return step.values.imatrix === true;
  if (step.target === "mlx") return ["dwq", "gptq", "awq", "dynamic-quant"].includes(String(step.values.mlx_method ?? "convert"));
  return String(step.values.algorithm ?? "rtn") !== "rtn" || String(step.values.pre_transform ?? "none") !== "none";
}

// ---------------------------------------------------------------- a stage in a run's words

/** A pipeline stage of a run in plain words, from its kind and its settings. */
export function stageTitle(stage: Pick<PipelineStage, "kind" | "config">): string {
  const c = stage.config || {};
  if (stage.kind === "export") {
    const runtime = String(c.runtime ?? "");
    const target = runtime in TARGETS ? TARGETS[runtime as Target].forWords : runtime.toUpperCase();
    return `Shrink for ${target}`;
  }
  if (stage.kind === "eval") return STEP_WORDS.check.title;
  if (stage.kind === "rotate") return STEP_WORDS.rotate.title;
  if (stage.kind === "prune") return STEP_WORDS.prune.title;
  if (stage.kind === "recover") return STEP_WORDS.recover.title;
  if (stage.kind === "draft_head") return STEP_WORDS.draft_head.title;
  if (stage.kind === "train") return "Train";
  if (stage.kind === "merge") return STEP_WORDS.merge.title;
  if (stage.kind === "convert") return "Convert to hybrid long-context";
  if (stage.kind === "surgery") return "Remove refusals";
  return stage.kind.replace(/[_-]+/g, " ").replace(/^./, (x) => x.toUpperCase());
}

/** What a stage's settings ask for, in a few words: "fit in 24 GB, 4,096-token context". */
export function stageDetail(stage: Pick<PipelineStage, "kind" | "config">): string {
  const c = stage.config || {};
  const parts: string[] = [];
  if (stage.kind === "export") {
    if (typeof c.target_vram === "string") parts.push(`fit in ${c.target_vram.replace(/([0-9])([A-Za-z])/, "$1 $2")}`);
    if (typeof c.max_kld === "number") parts.push(`smallest within divergence ${c.max_kld}`);
    const profile = c.quant;
    if (profile) parts.push(Array.isArray(profile) ? profile.join(", ") : String(profile));
    if (c.runtime === "mlx") {
      if (typeof c.quant_predicate === "string") parts.push(c.quant_predicate === "mixed_4_6" ? "mixed 4 and 6 bits" : c.quant_predicate.replace(/_/g, " "));
      else if (typeof c.q_bits === "number") parts.push(`${c.q_bits} bits`);
      if (c.mlx_method && c.mlx_method !== "convert") parts.push(String(c.mlx_method).toUpperCase() === "DWQ" ? "distilled (DWQ)" : String(c.mlx_method));
    }
    if (c.runtime === "vllm" && typeof c.scheme === "string") parts.push(c.scheme);
    if (c.runtime === "vllm" && typeof c.algorithm === "string" && c.algorithm !== "rtn") parts.push(c.algorithm === "autoround" ? "AutoRound" : c.algorithm.toUpperCase());
    if (typeof c.context === "number") parts.push(`${c.context.toLocaleString()}-token context`);
    if (c.kv_quant) parts.push(`conversation memory at ${kvWords(c.kv_quant)}`);
    if (c.imatrix === true) parts.push("tuned on examples");
  } else if (stage.kind === "prune" && typeof c.keep_ratio === "number") {
    parts.push(`keep ${Math.round(c.keep_ratio * 100)}% of experts`);
  } else if (stage.kind === "rotate" && Array.isArray(c.rotations)) {
    parts.push(c.rotations.join(" and ").toUpperCase());
  } else if (stage.kind === "recover") {
    if (typeof c.rank === "number") parts.push(`rank ${c.rank}`);
  } else if (stage.kind === "draft_head") {
    if (c.method === "eagle3") parts.push("EAGLE-3");
    else if (c.method === "mtp") parts.push("MTP");
    else if (typeof c.method === "string") parts.push(c.method.toUpperCase());
  } else if (stage.kind === "convert") {
    if (typeof c.preset === "string") parts.push(`${c.preset} preset`);
    if (typeof c.full_attn_ratio === "number") parts.push(`${Math.round(c.full_attn_ratio * 100)}% full attention`);
    else if (Array.isArray(c.full_attn_layers) && c.full_attn_layers.length > 0)
      parts.push(`${c.full_attn_layers.length} full-attention layers`);
  } else if (stage.kind === "train") {
    if (typeof c.qat_scheme === "string") parts.push(`${c.qat_scheme.toUpperCase()} QAT`);
    if (typeof c.qat_warmup_steps === "number" && c.qat_warmup_steps > 0) parts.push(`${c.qat_warmup_steps}-step warmup`);
  } else if (stage.kind === "eval") {
    if (typeof c.eval === "string" && c.eval.includes("long-context")) parts.push("long-context recall");
    if (typeof c.context === "number") parts.push(`${c.context.toLocaleString()}-token context`);
    if (c.kv_quant) parts.push(`conversation memory at ${kvWords(c.kv_quant)}`);
  }
  return parts.join(" · ");
}

// ---------------------------------------------------------------- how close it stays

/** "71%". */
export function percent(fraction: number): string {
  const p = fraction * 100;
  return `${p >= 99.95 || p <= 0.05 ? p.toFixed(0) : p >= 10 ? p.toFixed(0) : p.toFixed(1)}%`;
}

/** The facts of one compared file, in plain words: each a sentence a person reads as it is.
 * Nothing here judges: it says what was measured. */
export interface CloseFacts {
  /** The headline: how often it picks the same next word as the full model. */
  headline: string | null;
  /** Its first words of reply against the full model's. */
  replies: string | null;
  /** The reply check: blank, looping, unreadable or never-ending replies. */
  check: { passed: boolean; words: string } | null;
  speed: string | null;
}

export function closeFacts(entry: QuantizedEntry): CloseFacts {
  const top = typeof entry.top_token_agreement === "number" ? entry.top_token_agreement : null;
  const div = entry.divergence_at_32 ?? null;
  const n = div && typeof div.n_prompts === "number" ? div.n_prompts : 0;
  const tokens = div && typeof div.rollout_tokens === "number" ? div.rollout_tokens : 32;
  let replies: string | null = null;
  if (div && n > 0) {
    const same = n - (typeof div.divergent_prompts === "number" ? div.divergent_prompts : 0);
    const parted = typeof div.mean_first_divergent_token === "number" ? Math.round(div.mean_first_divergent_token) : null;
    const words = `${tokens} tokens (about ${Math.round(tokens * 0.75)} words)`;
    const after = parted !== null ? `they parted after about ${parted} ${parted === 1 ? "token" : "tokens"}, on average` : null;
    replies =
      same === n
        ? `Asked ${n} questions, it began every reply with the same ${words} as the full model.`
        : same === 0
          ? `Asked ${n} questions, it began none of its replies with the same ${words} as the full model${after ? `: ${after}` : ""}.`
          : `Asked ${n} questions, it began ${same} of its replies with the same ${words} as the full model${after ? `; elsewhere ${after}` : ""}.`;
  }
  const sanity = entry.sanity ?? null;
  let check: CloseFacts["check"] = null;
  if (sanity && typeof sanity.passed === "boolean") {
    const issues = sanity.quant_issues ?? {};
    const named = (["empty", "loop", "garbage"] as const)
      .filter((k) => typeof issues[k] === "number" && issues[k]! > 0)
      .map((k) => {
        const c = issues[k]!;
        return `${c} ${k === "empty" ? "blank" : k === "loop" ? (c === 1 ? "repeated itself" : "repeated themselves") : "unreadable"}`;
      });
    check = sanity.passed
      ? {
          passed: true,
          words: named.length
            ? `Its replies passed the check: ${named.join(", ")}, which is not clearly more often than the full model's.`
            : "Its replies passed the check: none blank, repeating itself or unreadable.",
        }
      : {
          passed: false,
          words: `Its replies failed the check: ${(sanity.warnings ?? []).join("; ") || named.join(", ") || "they came out worse than the full model's"}.`,
        };
  }
  const gen = typeof entry.generated_tokens_per_second === "number" ? entry.generated_tokens_per_second : null;
  return {
    headline: top !== null ? `Picks the same next token as the full model ${percent(top)} of the time` : null,
    replies,
    check,
    speed: gen !== null ? `${Math.round(gen).toLocaleString()} tokens a second as it writes, where it was checked` : null,
  };
}

/** The file a compared entry names, in words: its type ("Q4_K_M", "affine4") where it has one. */
export function entryLabel(entry: QuantizedEntry): string {
  const type = typeof entry.type === "string" && entry.type ? entry.type : null;
  return type ? type.toUpperCase() : entry.file ?? "Smaller copy";
}

/** "2.1 GB" or "24 GB" from a typed memory budget ("24GB", "12GiB"). */
export function budgetWords(raw: unknown): string {
  if (typeof raw !== "string") return "";
  const m = /^\s*([0-9.]+)\s*([A-Za-z]*)\s*$/.exec(raw);
  return m ? `${m[1]} ${m[2] || "GB"}` : raw;
}

/** The size line for a shrunk artifact. */
export function sizeWords(bytes: number | null | undefined): string | null {
  return typeof bytes === "number" ? formatBytes(bytes) : null;
}

export { formatGib };

/** Whether a job is a comparison of a smaller copy with its full model. */
export function judgesCopy(job: JobSummary): boolean {
  if (job.kind !== "eval") return false;
  const asked = (job.request || {}).eval;
  const list = Array.isArray(asked) ? asked : typeof asked === "string" ? asked.split(",") : [];
  return list.some((v) => ["quantized", "long-context", "agent-env"].includes(String(v).trim().toLowerCase()));
}

/** The pipeline a job is or carries on: itself, or for a Resume the pipeline it resumed (followed
 * back through resumes of resumes); `null` for any other job. A resumed pipeline keeps the steps
 * its first run finished where that run wrote them, so it reads as that pipeline. */
export function pipelineRoot(job: JobSummary, jobs: readonly JobSummary[]): JobSummary | null {
  let at: JobSummary | undefined = job;
  for (let hops = 0; at && hops < 50; hops++) {
    if (at.kind === "pipeline") return at;
    if (at.kind !== "resume") return null;
    const from: unknown = (at.request || {}).job;
    at = typeof from === "string" ? jobs.find((j) => j.id === from) : undefined;
  }
  return null;
}

/** Jobs whose result is a smaller copy and how close it stays: a pipeline (or its Resume), or a
 * comparison. */
export function isShrinkJob(job: JobSummary, jobs: readonly JobSummary[]): boolean {
  return pipelineRoot(job, jobs) !== null || judgesCopy(job);
}

// ---------------------------------------------------------------- the server's findings

/** A step the server's check names (`recipes/compat.py`'s block names), in words. */
const BLOCK_WORDS: Record<string, string> = {
  "export-gguf": "The shrink for Ollama or LM Studio",
  "export-mlx": "The shrink for a Mac",
  "export-vllm": "The shrink for a vLLM server",
  "export-torchao": "The torchao shrink",
  rotate: "Rotating the weights",
  prune: "Removing experts",
  "recover-eora": "Recovering quality (EoRA)",
  "draft-head": "Training the draft head",
  "eval-quantized": "The check",
  train: "Training",
  merge: "Merging",
  convert: "Converting to hybrid",
  pipeline: "These steps",
};

const KIND_WORDS: Record<string, string> = {
  gguf: "a GGUF file",
  mlx: "an MLX model",
  "compressed-tensors": "a vLLM checkpoint",
  torchao: "a torchao checkpoint",
  "draft-head": "a draft head",
  "hf-16bit": "the full-size model",
  "peft-adapter": "an adapter",
};

/** A finding of the server's check in plain words, read from its code and facts (clients read the
 * code, never the text); the core's own sentence, without its markup, for a code not known here. */
export function issueWords(issue: { code: string; block: string; message: string; facts?: Record<string, unknown> }): string {
  const who = BLOCK_WORDS[issue.block] ?? "A step";
  const f = issue.facts ?? {};
  switch (issue.code) {
    case "artifact_kind_mismatch": {
      const got = typeof f.received === "string" ? KIND_WORDS[f.received] ?? f.received : "what the step before it made";
      return `${who} works on the full-size model, but here it would get ${got}: put it before the shrink.`;
    }
    case "calibration_data_missing":
      return `${who} tunes itself on examples, and none were given: choose a file of examples like the ones it will see.`;
    case "eval_data_missing":
      return "The check needs examples neither model has seen: choose a file to check it on.";
    case "calibration_eval_overlap":
      return "The examples it is checked on are the ones it is tuned on, so the check would not be fair: choose different ones.";
    case "check_before_shrink":
      return "The check compares the smaller copy with the full model, so it comes after the shrink or draft head.";
    case "mutation_after_draft_head":
      return "Training the draft head runs after all weight changes: move it after the shrink (only the check may follow).";
    case "mutation_after_eora":
    case "mutation_after_recover":
      return "Quality recovery (EoRA) is bound to the final quantized weights: move it after the shrink (only a draft head or check may follow).";
    case "unmerged_adapter":
      return "This run kept what it learned as an adapter beside the original model, so it is merged into the model before anything else.";
    case "prune_requires_moe":
      return "This model has no experts to remove: removing experts is only for mixture-of-experts models.";
    case "kv_quant_eval_mismatch":
      return "The check keeps the conversation in a different memory format from the one the shrink was sized for, so it measures the copy differently from how it will run.";
    case "kv_quant_unsupported_runtime":
      return `${who}: that conversation-memory format does not work where this copy runs.`;
    case "sm_unsupported":
      return `${who} needs a newer NVIDIA graphics card than this computer has.`;
    case "offline_missing":
      return "This model is not downloaded, and Offline is on in Settings.";
    case "gguf_drops_output":
      return "A GGUF file of this model would leave out part of it, so it cannot be shrunk for Ollama or LM Studio.";
    case "images_unsupported":
      return `${who} keeps text only, and this model also reads images.`;
    case "engine_unavailable":
      return issue.block === "export-mlx" ? "MLX copies are made only on an Apple silicon Mac." : `${who} cannot run on this computer.`;
    default:
      return stripMarks(issue.message);
  }
}

/** The core's sentence without its code quotes. */
export function stripMarks(text: string): string {
  return text.replace(/`/g, "").trim();
}
