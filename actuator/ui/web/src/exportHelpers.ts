// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { formatGib } from "./strings";
import type { AddonInfo, DoctorReport, JobSummary, PipelineDocument, PipelinePlan, PipelineStage, QuantizedEntry } from "./types";

export { formatGib };
export const SAMPLE = "example:tiny-sft";
export const SAMPLE_FILE = /[\\/]actuator[\\/]examples[\\/]tiny-sft\.jsonl$/;

export type Target = "gguf" | "mlx" | "vllm";
export type StepKind = "merge" | "rotate" | "prune" | "shrink" | "recover" | "check";

export interface Step {
  id: string;
  kind: StepKind;
  target?: Target;
  values: Record<string, unknown>;
}

export const TARGETS: Record<Target, { title: string; forWords: string; runs: string; about: string }> = {
  gguf: { title: "Ollama or LM Studio", forWords: "Ollama or LM Studio", runs: "a GGUF file", about: "One file that Ollama, LM Studio and llama.cpp run, on any computer." },
  mlx: { title: "A Mac", forWords: "a Mac", runs: "an MLX model", about: "A folder that runs fastest on an Apple silicon Mac, in LM Studio or mlx-lm." },
  vllm: { title: "A vLLM server", forWords: "a vLLM server", runs: "a vLLM checkpoint", about: "A checkpoint a vLLM server serves on NVIDIA graphics cards." },
};

const STEP_TITLES: Record<StepKind, string> = {
  merge: "Merge the adapter into the model", rotate: "Rotate the weights", prune: "Remove rarely used experts",
  shrink: "Shrink", recover: "Recover Quality (EoRA)", check: "Check how close it stays",
};

const STAGE_KEYS: Record<string, string[]> = {
  merge: [],
  rotate: ["rotations", "block_size"],
  prune: ["method", "keep_ratio"],
  gguf: ["quant", "target_vram", "max_kld", "context", "kv_quant", "cpu_moe", "imatrix", "calibration_mode", "calibration_mix", "no_nextn", "mtp", "trim_vocab"],
  mlx: ["mlx_method", "q_bits", "q_mode", "q_group_size", "quant_predicate", "target_bpw", "dwq_cache_targets"],
  vllm: ["scheme", "algorithm", "pre_transform", "kv_quant", "calibration_mode"],
  recover: ["method", "rank", "max_samples", "tikhonov", "max_seq_len"],
  check: ["kv_quant", "context", "cpu_moe", "strict_gate"],
};

export const OPTION_OF: Record<string, string> = { scheme: "vllm" };
export const SIMPLE_KEYS: Record<string, string[]> = {
  merge: [], gguf: ["target_vram", "context"], mlx: [], vllm: ["scheme"], rotate: [], prune: ["keep_ratio"], recover: ["method", "rank"], check: [],
};

export const VLLM_SCHEMES: { id: string; label: string }[] = [
  { id: "W4A16", label: "4-bit weights (W4A16)" },
  { id: "FP8_DYNAMIC", label: "8-bit floating point (FP8)" },
  { id: "FP8_BLOCK", label: "8-bit floating point, in blocks (FP8 block)" },
  { id: "W8A8", label: "8-bit weights and activations (W8A8)" },
  { id: "NVFP4", label: "4-bit floating point, Blackwell cards (NVFP4)" },
];

export const MLX_SIZES: { id: string; label: string; values: Record<string, unknown> }[] = [
  { id: "mixed_4_6", label: "Mixed 4 and 6 bits", values: { q_mode: "affine", quant_predicate: "mixed_4_6", q_bits: undefined } },
  { id: "4", label: "4 bits", values: { q_bits: 4, quant_predicate: undefined, q_mode: undefined } },
  { id: "8", label: "8 bits", values: { q_bits: 8, quant_predicate: undefined, q_mode: undefined } },
];

export function mlxSize(values: Record<string, unknown>): string {
  const set = (v: unknown) => v !== undefined && v !== null && v !== "";
  if (values.quant_predicate === "mixed_4_6" && (!set(values.q_mode) || values.q_mode === "affine")) return "mixed_4_6";
  if (set(values.quant_predicate) || (set(values.q_mode) && values.q_mode !== "affine")) return "custom";
  if (!set(values.q_bits) || values.q_bits === 4) return "4";
  return values.q_bits === 8 ? "8" : "custom";
}

export function stageKeys(step: Step): string[] {
  return step.kind === "shrink" ? STAGE_KEYS[step.target ?? "gguf"] : STAGE_KEYS[step.kind] ?? [];
}

let nextId = 1;
const stepId = () => `step-${++nextId}`;

export function machineMemoryGb(doctor: DoctorReport | null): number | null {
  if (!doctor) return null;
  const cards = (doctor.gpus || []).map((g) => g.memory_gib).filter((m): m is number => typeof m === "number" && m > 0);
  const gib = cards.length > 0 ? Math.min(...cards) : (doctor.memory_gib?.[0] ?? doctor.host_memory_gib ?? null);
  return typeof gib === "number" && gib > 0 ? Math.max(1, Math.floor(gib)) : null;
}

export const onAppleSilicon = (doctor: DoctorReport | null): boolean => doctor?.device === "mps";
export const hasNvidia = (doctor: DoctorReport | null): boolean =>
  Boolean(doctor && !onAppleSilicon(doctor) && (doctor.device === "cuda" || (doctor.gpus || []).length > 0));

export function targetBlocked(target: Target, doctor: DoctorReport | null): string | null {
  if (!doctor) return null;
  if (target === "mlx" && !onAppleSilicon(doctor)) return "Made only on an Apple silicon Mac.";
  if (target === "vllm" && !hasNvidia(doctor)) return "Made only on a computer with an NVIDIA graphics card.";
  return null;
}

export const defaultTarget = (doctor: DoctorReport | null): Target => (onAppleSilicon(doctor) ? "mlx" : "gguf");
export const addonReady = (addons: AddonInfo[], name: string): boolean => addons.some((a) => a.name === name && a.installed);

export function stepAddon(step: Step, steps: Step[] = []): string | null {
  if (step.kind === "rotate" || step.kind === "prune" || step.kind === "recover") return "vllm-export";
  if (step.kind === "shrink" && step.target === "vllm") return "vllm-export";
  if (step.kind === "check") {
    const at = steps.findIndex((s) => s.id === step.id);
    const shrink = [...steps.slice(0, at < 0 ? 0 : at)].reverse().find((s) => s.kind === "shrink");
    if (shrink?.target === "vllm") return "vllm";
  }
  return null;
}

export function recipeMissingAddon(stages: { kind: string; config: Record<string, unknown> }[], addons: AddonInfo[], doctor?: DoctorReport | null): AddonInfo | null {
  let firstInstallable: AddonInfo | null = null;
  let lastRuntime: string | null = null;
  for (const stage of stages) {
    const k = stage.kind;
    const cfg = stage.config || {};
    let name: string | null = null;
    if (k === "rotate" || k === "prune" || k === "prune_moe" || k === "recover" || k === "recover_eora") {
      name = "vllm-export";
      if (k !== "recover" && k !== "recover_eora") lastRuntime = null;
    } else if (k === "export" || k === "quantize") {
      lastRuntime = typeof cfg.format === "string" ? cfg.format : typeof cfg.runtime === "string" ? cfg.runtime : "gguf";
      if (lastRuntime === "vllm") name = "vllm-export";
    } else if (k === "eval" || k === "eval_quantized") {
      const rt = typeof cfg.runtime === "string" && cfg.runtime !== "auto" ? cfg.runtime : lastRuntime;
      if (rt === "vllm") name = "vllm";
    } else lastRuntime = null;
    const addon = name ? addons.find((a) => a.name === name) ?? null : null;
    if (!addon || addon.installed) continue;
    if (addon.available === false) return addon;
    if ((k === "export" || k === "quantize") && doctor && (lastRuntime === "gguf" || lastRuntime === "mlx" || lastRuntime === "vllm") && targetBlocked(lastRuntime, doctor)) continue;
    if (!firstInstallable) firstInstallable = addon;
  }
  return firstInstallable;
}

export function shrinkStep(target: Target, doctor: DoctorReport | null, tuned: boolean): Step {
  if (target === "gguf") {
    const gb = machineMemoryGb(doctor);
    return { id: stepId(), kind: "shrink", target, values: { target_vram: `${gb ?? 8}GB`, context: 4096, ...(tuned ? { imatrix: true, calibration_mode: "assistant-dense" } : {}) } };
  }
  if (target === "mlx") return { id: stepId(), kind: "shrink", target, values: { ...MLX_SIZES[0].values } };
  return { id: stepId(), kind: "shrink", target, values: { scheme: "W4A16" } };
}

export function newStep(kind: StepKind, doctor: DoctorReport | null, tuned: boolean, target?: Target): Step {
  if (kind === "shrink") return shrinkStep(target ?? defaultTarget(doctor), doctor, tuned);
  if (kind === "prune") return { id: stepId(), kind, values: { keep_ratio: 0.75 } };
  if (kind === "recover") return { id: stepId(), kind, values: { method: "eora", rank: 64 } };
  return { id: stepId(), kind, values: {} };
}

export function starterSteps(doctor: DoctorReport | null, tuned: boolean, adapter = false): Step[] {
  return [...(adapter ? [newStep("merge", doctor, tuned)] : []), newStep("shrink", doctor, tuned), newStep("check", doctor, tuned)];
}

export function withMerge(steps: Step[], adapter: boolean, doctor: DoctorReport | null): Step[] {
  const rest = steps.filter((s) => s.kind !== "merge");
  return adapter ? [newStep("merge", doctor, false), ...rest] : rest;
}

export function stepsOf(stages: { kind: string; config: Record<string, unknown> }[]): Step[] | null {
  const out: Step[] = [];
  for (const s of stages) {
    const { runtime, format, eval: evalSpec, no_judge: _j, ...rest } = s.config;
    void _j;
    const rt = format ?? runtime;
    if ((s.kind === "export" || s.kind === "quantize") && (rt === "gguf" || rt === "mlx" || rt === "vllm" || rt === undefined))
      out.push({ id: stepId(), kind: "shrink", target: (rt as Target | undefined) ?? "gguf", values: rest });
    else if (s.kind === "eval" || s.kind === "eval_quantized") {
      const allowed = new Set(STAGE_KEYS.check);
      const values: Record<string, unknown> = Object.fromEntries(Object.entries(rest).filter(([k]) => allowed.has(k)));
      if (typeof evalSpec === "string" && evalSpec.trim()) values.eval = evalSpec.trim();
      else if (Array.isArray(evalSpec) && evalSpec.length > 0) {
        const joined = evalSpec.map((item) => String(item).trim()).filter(Boolean).join(",");
        if (joined) values.eval = joined;
      }
      out.push({ id: stepId(), kind: "check", values });
    } else if (s.kind === "recover" || s.kind === "recover_eora") {
      const { calibration_samples, ...other } = rest;
      out.push({ id: stepId(), kind: "recover", values: calibration_samples !== undefined && other.max_samples === undefined ? { ...other, max_samples: calibration_samples } : other });
    } else if (s.kind === "rotate" || s.kind === "prune" || s.kind === "prune_moe") {
      out.push({ id: stepId(), kind: s.kind === "rotate" ? "rotate" : "prune", values: rest });
    } else if ((s.kind === "merge" || s.kind === "merge_base") && (rest.mode === undefined || rest.mode === "adapter") && (rest.method === undefined || rest.method === "adapter")) {
      out.push({ id: stepId(), kind: "merge", values: {} });
    } else return null;
  }
  return out;
}

function kvWords(raw: unknown): string {
  const v = String(raw).toLowerCase();
  const bits = v === "f16" ? "16" : v === "q8_0" || v === "fp8" || v === "8" ? "8" : v === "q4_0" || v === "4" ? "4" : null;
  return bits ? `${bits} bits (${String(raw)})` : String(raw);
}

export function stageTitle(stage: Pick<PipelineStage, "kind" | "config">): string {
  const c = stage.config || {};
  if (stage.kind === "export" || stage.kind === "quantize") {
    const rt = String(c.runtime ?? c.format ?? "");
    return `Shrink for ${rt in TARGETS ? TARGETS[rt as Target].forWords : rt.toUpperCase() || "deployment"}`;
  }
  if (stage.kind === "eval" || stage.kind === "eval_quantized") return STEP_TITLES.check;
  if (stage.kind === "rotate") return STEP_TITLES.rotate;
  if (stage.kind === "prune" || stage.kind === "prune_moe") return STEP_TITLES.prune;
  if (stage.kind === "recover" || stage.kind === "recover_eora") return STEP_TITLES.recover;
  if (stage.kind === "train") return "Train";
  if (stage.kind === "merge" || stage.kind === "merge_base") return STEP_TITLES.merge;
  if (stage.kind === "convert") return "Convert to hybrid long-context";
  if (stage.kind === "surgery" || stage.kind === "abliterate") return "Remove refusals";
  return stage.kind.replace(/[_-]+/g, " ").replace(/^./, (x) => x.toUpperCase());
}

export function stageDetail(stage: Pick<PipelineStage, "kind" | "config">): string {
  const c = stage.config || {};
  const parts: string[] = [];
  if (stage.kind === "export" || stage.kind === "quantize") {
    const rt = c.runtime ?? c.format;
    if (typeof c.target_vram === "string") parts.push(`fit in ${c.target_vram.replace(/([0-9])([A-Za-z])/, "$1 $2")}`);
    if (typeof c.max_kld === "number") parts.push(`smallest within divergence ${c.max_kld}`);
    const quantSpec = c.quant;
    if (quantSpec) parts.push(Array.isArray(quantSpec) ? quantSpec.join(", ") : String(quantSpec));
    if (rt === "mlx") {
      if (typeof c.quant_predicate === "string") parts.push(c.quant_predicate === "mixed_4_6" ? "mixed 4 and 6 bits" : c.quant_predicate.replace(/_/g, " "));
      else if (typeof c.q_bits === "number") parts.push(`${c.q_bits} bits`);
      if (c.mlx_method && c.mlx_method !== "convert") parts.push(String(c.mlx_method).toUpperCase() === "DWQ" ? "distilled (DWQ)" : String(c.mlx_method));
    }
    if (rt === "vllm" && typeof c.scheme === "string") parts.push(c.scheme);
    if (rt === "vllm" && typeof c.algorithm === "string" && c.algorithm !== "rtn") parts.push(c.algorithm === "autoround" ? "AutoRound" : c.algorithm.toUpperCase());
    if (typeof c.context === "number") parts.push(`${c.context.toLocaleString()}-token context`);
    if (c.kv_quant) parts.push(`conversation memory at ${kvWords(c.kv_quant)}`);
    if (c.imatrix === true) parts.push("tuned on examples");
  } else if ((stage.kind === "prune" || stage.kind === "prune_moe") && typeof c.keep_ratio === "number") parts.push(`keep ${Math.round(c.keep_ratio * 100)}% of experts`);
  else if (stage.kind === "rotate" && Array.isArray(c.rotations)) parts.push(c.rotations.join(" and ").toUpperCase());
  else if ((stage.kind === "recover" || stage.kind === "recover_eora") && typeof c.rank === "number") parts.push(`rank ${c.rank}`);
  else if (stage.kind === "convert") {
    if (typeof c.preset === "string") parts.push(`${c.preset} preset`);
    if (typeof c.full_attn_ratio === "number") parts.push(`${Math.round(c.full_attn_ratio * 100)}% full attention`);
    else if (Array.isArray(c.full_attn_layers) && c.full_attn_layers.length > 0) parts.push(`${c.full_attn_layers.length} full-attention layers`);
  } else if (stage.kind === "train") {
    if (typeof c.qat_scheme === "string") parts.push(`${c.qat_scheme.toUpperCase()} QAT`);
    if (typeof c.qat_warmup_steps === "number" && c.qat_warmup_steps > 0) parts.push(`${c.qat_warmup_steps}-step warmup`);
  } else if (stage.kind === "eval" || stage.kind === "eval_quantized") {
    if ((typeof c.eval === "string" && c.eval.includes("long-context")) || c.long_context === true) parts.push("long-context recall");
    if (typeof c.context === "number") parts.push(`${c.context.toLocaleString()}-token context`);
    if (c.kv_quant) parts.push(`conversation memory at ${kvWords(c.kv_quant)}`);
  }
  return parts.join(" · ");
}

const PLAIN = /^[A-Za-z_][A-Za-z0-9_./-]*$/;
const RESERVED = /^(true|false|yes|no|on|off|null|~|y|n|\.?nan|[+-]?\.?inf)$/i;
const yamlScalar = (v: unknown): string => {
  if (v === null || v === undefined) return "null";
  if (typeof v === "boolean" || typeof v === "number") return Number.isFinite(Number(v)) ? String(v) : "null";
  const s = String(v);
  return PLAIN.test(s) && !RESERVED.test(s) ? s : JSON.stringify(s);
};

function emitYaml(lines: string[], prefix: string, val: unknown, indent: number): void {
  const pad = " ".repeat(indent);
  if (val === null || val === undefined || typeof val !== "object") { lines.push(`${prefix} ${yamlScalar(val)}`); return; }
  if (Array.isArray(val)) {
    const items = val.filter((x) => x !== undefined);
    if (!items.length) { lines.push(`${prefix} []`); return; }
    lines.push(prefix);
    for (const item of items) {
      if (item && typeof item === "object" && !Array.isArray(item)) {
        const entries = Object.entries(item as Record<string, unknown>).filter(([, x]) => x !== undefined);
        if (!entries.length) lines.push(`${pad}  - {}`);
        else entries.forEach(([k, v], i) => emitYaml(lines, `${pad}  ${i === 0 ? "- " : "  "}${k}:`, v, indent + 4));
      } else emitYaml(lines, `${pad}  -`, item, indent + 4);
    }
    return;
  }
  const entries = Object.entries(val as Record<string, unknown>).filter(([, x]) => x !== undefined);
  if (!entries.length) { lines.push(`${prefix} {}`); return; }
  lines.push(prefix);
  for (const [k, v] of entries) emitYaml(lines, `${pad}  ${k}:`, v, indent + 2);
}

/** Deterministic minimal YAML dumper for `steps:` fallback drafts (live edits always use Core `/v0/pipeline/plan`). */
export function dumpStepsYaml(doc: PipelineDocument | Record<string, unknown>): string {
  const lines: string[] = [];
  for (const [k, v] of Object.entries(doc)) {
    if (v === undefined || v === null || v === "") continue;
    emitYaml(lines, `${k}:`, v, 0);
  }
  return `${lines.join("\n")}\n`;
}

/** Canonical `steps:` YAML for ExportView's inline shrink launcher and PipelineBuilder shrink starter. */
export function shrinkStepsYaml(name: string, model: string, steps: Step[], exportAnyway = false): string {
  const runId = name || "my-smaller-copy";
  const modelRef = model || "Qwen/Qwen3-4B";
  const built: Record<string, unknown>[] = [];
  const counts: Record<string, number> = {};
  const nextStepId = (base: string) => { counts[base] = (counts[base] ?? 0) + 1; return counts[base] === 1 ? base : `${base}_${counts[base]}`; };
  let lastShrinkTarget: Target | null = null;
  steps.forEach((step, at) => {
    const cfg: Record<string, unknown> = {};
    for (const key of stageKeys(step)) {
      const v = step.kind === "recover" && key === "max_samples" && step.values.max_samples === undefined ? step.values.calibration_samples : step.values[key];
      if (v === undefined || v === null || v === "") continue;
      const outKey = step.kind === "recover" && key === "max_samples" ? "calibration_samples" : key;
      cfg[outKey] = key === "rotations" && typeof v === "string" ? v.split(",").map((s) => s.trim()).filter(Boolean) : v;
    }
    if (step.kind === "merge") {
      built.push({ id: nextStepId("merge_base"), kind: "merge_base", config: { method: "adapter", ...(model ? { model } : {}) } });
    } else if (step.kind === "rotate") {
      built.push({ id: nextStepId("rotate"), kind: "rotate", ...(Object.keys(cfg).length ? { config: cfg } : {}) });
    } else if (step.kind === "prune") {
      built.push({ id: nextStepId("prune_moe"), kind: "prune_moe", config: { method: "reap", ...cfg } });
    } else if (step.kind === "shrink") {
      const fmt = step.target ?? "gguf";
      lastShrinkTarget = fmt;
      const next = steps.slice(at + 1).find((s) => s.kind === "shrink" || s.kind === "check");
      const qCfg: Record<string, unknown> = { format: fmt, ...cfg };
      if (fmt === "gguf" && next?.kind === "check" && qCfg.no_judge === undefined) qCfg.no_judge = true;
      if (exportAnyway) qCfg.export_anyway = true;
      built.push({ id: nextStepId("quantize"), kind: "quantize", config: qCfg });
    } else if (step.kind === "recover") {
      built.push({ id: nextStepId("recover_eora"), kind: "recover_eora", config: cfg });
    } else if (step.kind === "check") {
      const eCfg: Record<string, unknown> = { runtime: lastShrinkTarget ?? "auto", ...cfg };
      const prevShrink = [...steps.slice(0, at)].reverse().find((s) => s.kind === "shrink");
      if (prevShrink?.values.kv_quant && eCfg.kv_quant === undefined) eCfg.kv_quant = prevShrink.values.kv_quant;
      built.push({ id: nextStepId("eval_quantized"), kind: "eval_quantized", config: eCfg });
    }
  });
  return dumpStepsYaml({ name: runId, run: { id: runId }, model: modelRef, steps: built });
}

export function recipeName(model: string): string {
  const leaf = model.trim().split(/[\\/]/).filter(Boolean).pop() ?? "";
  const slug = leaf.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 48);
  return slug ? `${slug}-smaller` : "my-smaller-copy";
}

export function percent(fraction: number): string {
  const p = fraction * 100;
  return `${p >= 99.95 || p <= 0.05 ? p.toFixed(0) : p >= 10 ? p.toFixed(0) : p.toFixed(1)}%`;
}

export interface CloseFacts {
  headline: string | null;
  replies: string | null;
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
    const wordsStr = `${tokens} tokens (about ${Math.round(tokens * 0.75)} words)`;
    const after = parted !== null ? `they parted after about ${parted} ${parted === 1 ? "token" : "tokens"}, on average` : null;
    replies =
      same === n ? `Asked ${n} questions, it began every reply with the same ${wordsStr} as the full model.`
      : same === 0 ? `Asked ${n} questions, it began none of its replies with the same ${wordsStr} as the full model${after ? `: ${after}` : ""}.`
      : `Asked ${n} questions, it began ${same} of its replies with the same ${wordsStr} as the full model${after ? `; elsewhere ${after}` : ""}.`;
  }
  const sanity = entry.sanity ?? null;
  let check: CloseFacts["check"] = null;
  if (sanity && typeof sanity.passed === "boolean") {
    const issues = sanity.quant_issues ?? {};
    const named = (["empty", "loop", "garbage"] as const)
      .filter((k) => typeof issues[k] === "number" && issues[k]! > 0)
      .map((k) => `${issues[k]!} ${k === "empty" ? "blank" : k === "loop" ? (issues[k] === 1 ? "repeated itself" : "repeated themselves") : "unreadable"}`);
    check = sanity.passed
      ? { passed: true, words: named.length ? `Its replies passed the check: ${named.join(", ")}, which is not clearly more often than the full model's.` : "Its replies passed the check: none blank, repeating itself or unreadable." }
      : { passed: false, words: `Its replies failed the check: ${(sanity.warnings ?? []).join("; ") || named.join(", ") || "they came out worse than the full model's"}.` };
  }
  const gen = typeof entry.generated_tokens_per_second === "number" ? entry.generated_tokens_per_second : null;
  return {
    headline: top !== null ? `Picks the same next token as the full model ${percent(top)} of the time` : null,
    replies,
    check,
    speed: gen !== null ? `${Math.round(gen).toLocaleString()} tokens a second as it writes, where it was checked` : null,
  };
}

export const entryLabel = (entry: QuantizedEntry): string =>
  typeof entry.type === "string" && entry.type ? entry.type.toUpperCase() : entry.file ?? "Smaller copy";

export function judgesCopy(job: JobSummary): boolean {
  if (job.kind !== "eval") return false;
  const asked = (job.request || {}).eval;
  const list = Array.isArray(asked) ? asked : typeof asked === "string" ? asked.split(",") : [];
  return list.some((v) => ["quantized", "long-context", "agent-env"].includes(String(v).trim().toLowerCase()));
}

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

const SHRINK_MUTATION_STEPS = new Set(["quantize", "export", "rotate", "prune", "prune_moe", "recover", "recover_eora"]);
const SHRINK_STEPS = new Set(["quantize", "rotate", "prune_moe", "recover_eora", "eval_quantized"]);
export const isShrinkJob = (job: JobSummary, jobs: readonly JobSummary[]): boolean => {
  if (judgesCopy(job)) return true;
  if (pipelineRoot(job, jobs) === null) return false;
  if (job.harness_verdict || job.safety_audit || job.epistemic || job.redteam || job.artifact_kind === "bundle" || job.artifact_kind === "harness_patch") return false;
  return !job.pipeline_steps?.length || job.pipeline_steps.some((s) => SHRINK_STEPS.has(s.kind));
};
export const isEvalOnlyShrink = (job: JobSummary, plan?: PipelinePlan | null): boolean => {
  if (judgesCopy(job)) return true;
  const kinds = plan?.stages?.length ? plan.stages.map((s) => s.kind) : (job.pipeline_steps ?? []).map((s) => s.kind);
  if (kinds.length > 0 && !kinds.some((k) => SHRINK_MUTATION_STEPS.has(k))) return true;
  const artKind = (plan?.final_artifact_kind ?? job.artifact_kind ?? "").toLowerCase();
  const artPath = (job.artifact?.path ?? plan?.final_artifact ?? "").toLowerCase();
  return artKind === "verdict" || artPath.endsWith(".json");
};
export const canTrainAgain = (job: JobSummary, jobs: readonly JobSummary[]): boolean =>
  job.kind === "train" || job.kind === "recipe" || (job.kind === "pipeline" && !isShrinkJob(job, jobs));
export const stripMarks = (text: string): string => text.replace(/`/g, "").trim();

const BLOCK_WORDS: Record<string, string> = {
  "export-gguf": "The shrink for Ollama or LM Studio", "export-mlx": "The shrink for a Mac",
  "export-vllm": "The shrink for a vLLM server", "export-torchao": "The torchao shrink",
  quantize: "Shrinking the model", rotate: "Rotating the weights", prune: "Removing experts",
  prune_moe: "Removing experts", "recover-eora": "Recovering quality (EoRA)", recover_eora: "Recovering quality (EoRA)",
  "eval-quantized": "The check", eval_quantized: "The check", train: "Training",
  merge: "Merging", merge_base: "Merging", convert: "Converting to hybrid", pipeline: "These steps",
};
const KIND_WORDS: Record<string, string> = {
  gguf: "a GGUF file", mlx: "an MLX model", "compressed-tensors": "a vLLM checkpoint",
  torchao: "a torchao checkpoint", "hf-16bit": "the full-size model", "peft-adapter": "an adapter",
};

export function issueWords(issue: { code: string; block: string; message: string; facts?: Record<string, unknown> }): string {
  const who = BLOCK_WORDS[issue.block] ?? "A step";
  const f = issue.facts ?? {};
  switch (issue.code) {
    case "artifact_kind_mismatch": return `${who} works on the full-size model, but here it would get ${typeof f.received === "string" ? KIND_WORDS[f.received] ?? f.received : "what the step before it made"}: put it before the shrink.`;
    case "calibration_data_missing": return `${who} tunes itself on examples, and none were given: choose a file of examples like the ones it will see.`;
    case "eval_data_missing": return "The check needs examples neither model has seen: choose a file to check it on.";
    case "calibration_eval_overlap": return "The examples it is checked on are the ones it is tuned on, so the check would not be fair: choose different ones.";
    case "check_before_shrink": return "The check compares the smaller copy with the full model, so it comes after the shrink.";
    case "mutation_after_eora": case "mutation_after_recover": return "Quality recovery (EoRA) is bound to the final quantized weights: move it after the shrink (only the check may follow).";
    case "unmerged_adapter": return "This run kept what it learned as an adapter beside the original model, so it is merged into the model before anything else.";
    case "prune_requires_moe": return "This model has no experts to remove: removing experts is only for mixture-of-experts models.";
    case "kv_quant_eval_mismatch": return "The check keeps the conversation in a different memory format from the one the shrink was sized for, so it measures the copy differently from how it will run.";
    case "kv_quant_unsupported_runtime": return `${who}: that conversation-memory format does not work where this copy runs.`;
    case "sm_unsupported": return `${who} needs a newer NVIDIA graphics card than this computer has.`;
    case "offline_missing": return "This model is not downloaded, and Offline is on in Settings.";
    case "gguf_drops_output": return "A GGUF file of this model would leave out part of it, so it cannot be shrunk for Ollama or LM Studio.";
    case "images_unsupported": return `${who} keeps text only, and this model also reads images.`;
    case "engine_unavailable": return issue.block === "export-mlx" ? "MLX copies are made only on an Apple silicon Mac." : `${who} cannot run on this computer.`;
    default: return stripMarks(issue.message);
  }
}
