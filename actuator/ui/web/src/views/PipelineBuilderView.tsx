// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// Build a Pipeline: modular visual block editor and YAML editor for multi-step `steps:` pipelines
// (with full single-stage YAML and Train Again support). Every block in the palette comes from the
// server (`GET /v0/pipeline/blocks`), every compatibility and order check comes from
// `POST /v0/validate` with AbortController debouncing, and runs submit strictly as `kind: "recipe"`.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { CopyButton } from "../chat/Markdown";
import { ApiError } from "../api";
import { useApp, usePrimary } from "../context";
import { canInvoke, chooseFolder, MOD } from "../desktop";
import {
  agentTasksRefusal,
  HARNESS_CHOICES,
  hardwareRefused,
  platformRefused,
  ReadinessList,
} from "../components/HarnessSetup";
import {
  IconArrowDown,
  IconArrowUp,
  IconChevronDown,
  IconChevronRight,
  IconCheck,
  IconFile,
  IconPlus,
  IconX,
} from "../components/Icons";
import { KindOptionRows, useKindOptions } from "../components/KindOptions";
import { Failure, RecipeCheck } from "../components/Refusal";
import { processorNote } from "../components/Sidebar";
import {
  applySuggestedOrder,
  clonePipelineDocument,
  orderDiffers,
  serializePipelineDocument,
  uniqueStepId,
  yamlLooksMultiStep,
} from "../pipelineYaml";
import { listedValues, optionHelp } from "../settings";
import { errorText, lastPart, modelShort, stripPaths, words } from "../strings";
import type {
  CatalogRecipe,
  CompatFinding,
  CompatLevel,
  PipelineBlockMeta,
  PipelineDocument,
  PipelineStageGroup,
  PipelineStepDraft,
  ValidateResponse,
} from "../types";

export interface PipelineBuilderViewProps {
  project: string | null;
  /** A finished `recipe` job to run again (Train Again), or a catalog recipe ID. */
  from: string | null;
  /** A catalog recipe file path opened from Agent Tasks or the Template Gallery. */
  recipe?: string | null;
  /** Synthesized `steps:` YAML handed over from Setup's Agent Tasks ("Customize blocks ->"). */
  initialYaml?: string | null;
}

const DEFAULT_STAGES: PipelineStageGroup[] = [
  { index: 0, label: "Prep & Data" },
  { index: 1, label: "Train & Refine" },
  { index: 2, label: "Surgery" },
  { index: 3, label: "Compose" },
  { index: 7, label: "Verify & Deliver" },
];

/** Minimal inline field definitions per block kind so the most common levers appear right on each
 * Lego card without cluttering it. Additional allowed keys live inside the card's More Settings. */
interface InlineFieldSpec {
  key: string;
  label: string;
  kind: "text" | "path" | "select" | "number" | "switch";
  placeholder?: string;
  options?: { value: string; label: string }[];
  step?: number;
  min?: number;
  max?: number;
}

const HARNESS_OPTIONS = HARNESS_CHOICES.map((h) => ({ value: h.id, label: h.label }));

const PRIMARY_FIELDS: Record<string, InlineFieldSpec[]> = {
  verifier_hygiene: [
    { key: "dataset", label: "Tasks", kind: "path", placeholder: "harbor:owner/name or folder" },
    {
      key: "sandbox",
      label: "Sandbox",
      kind: "select",
      options: [
        { value: "docker", label: "Docker" },
        { value: "none", label: "None" },
      ],
    },
    { key: "timeout_sec", label: "Timeout (s)", kind: "number", min: 10, step: 10 },
  ],
  qualify: [
    { key: "dataset", label: "Tasks", kind: "path", placeholder: "harbor:owner/name, $task_synth, or folder" },
    { key: "harness", label: "Harness", kind: "select", options: HARNESS_OPTIONS },
    { key: "k_attempts", label: "Tries per task", kind: "number", min: 1, max: 16, step: 1 },
  ],
  company_brain: [
    {
      key: "mode",
      label: "Mode",
      kind: "select",
      options: [
        { value: "brightendata", label: "Safe Split (brightendata)" },
        { value: "vtr", label: "Route-to-Remember (vtr)" },
      ],
    },
    { key: "target_acl_scope", label: "ACL scope", kind: "text", placeholder: "org:public" },
    { key: "source", label: "Source documents", kind: "path", placeholder: "./examples/company_brain/sample-docs.jsonl" },
    { key: "scrub_secrets", label: "Scrub secrets", kind: "switch" },
  ],
  acl_filter: [
    { key: "dataset", label: "Dataset", kind: "path", placeholder: "path or dataset" },
    { key: "target_acl_scope", label: "Target ACL", kind: "text", placeholder: "org" },
    {
      key: "mode",
      label: "Mode",
      kind: "select",
      options: [
        { value: "brightendata", label: "Safe Split (brightendata)" },
        { value: "vtr", label: "Route-to-Remember (vtr)" },
      ],
    },
    { key: "weight_eligible", label: "Weight-eligible only", kind: "switch" },
  ],
  task_synth: [
    { key: "traces", label: "Traces path", kind: "path", placeholder: "./examples/traces" },
    {
      key: "verify_mode",
      label: "Verify mode",
      kind: "select",
      options: [
        { value: "static", label: "Static + AST checks (safe)" },
        { value: "docker", label: "Docker containers (Linux)" },
        { value: "local_python", label: "Local Python (trusted only)" },
      ],
    },
    { key: "min_mutant_kill_rate", label: "Min mutant kill rate", kind: "number", min: 0, max: 1, step: 0.1 },
  ],
  harness_refine: [
    {
      key: "engine",
      label: "Optimizer",
      kind: "select",
      options: [
        { value: "gepa", label: "GEPA (instructions)" },
        { value: "skillopt", label: "SkillOpt (reusable skills)" },
      ],
    },
    { key: "harness", label: "Harness", kind: "select", options: HARNESS_OPTIONS },
    { key: "reflection_model", label: "Reflection model", kind: "text", placeholder: "ollama/qwen3:8b or claude-sonnet-5-5" },
    { key: "max_iterations", label: "Iterations", kind: "number", min: 1, max: 50, step: 1 },
    { key: "guard", label: "Safety guard", kind: "switch" },
  ],
  harness_adapter: [
    { key: "environment", label: "Tasks / environment", kind: "path", placeholder: "harbor:owner/name or env:tool-call" },
    { key: "harness", label: "Harness", kind: "select", options: HARNESS_OPTIONS },
    {
      key: "engine",
      label: "Engine",
      kind: "select",
      options: [
        { value: "actuator", label: "Actuator (CUDA)" },
        { value: "mlx", label: "MLX (Apple Silicon)" },
        { value: "trl", label: "TRL" },
      ],
    },
    {
      key: "execution_mode",
      label: "Rollout mode",
      kind: "select",
      options: [
        { value: "", label: "Default" },
        { value: "sleep_wake_1gpu", label: "1-GPU sleep/wake" },
        { value: "shared_vllm_async", label: "2-GPU shared vLLM async" },
      ],
    },
    { key: "efficiency_weight", label: "Efficiency weight", kind: "number", min: 0, max: 1, step: 0.05 },
    { key: "guard", label: "Safety guard", kind: "switch" },
  ],
  coopt: [
    { key: "environment", label: "Tasks / environment", kind: "path", placeholder: "harbor:owner/name" },
    {
      key: "harness_engine",
      label: "Harness optimizer",
      kind: "select",
      options: [
        { value: "gepa", label: "GEPA (instructions)" },
        { value: "skillopt", label: "SkillOpt (skills)" },
      ],
    },
    { key: "harness", label: "Harness", kind: "select", options: HARNESS_OPTIONS },
    { key: "cycles", label: "Cycles", kind: "number", min: 1, max: 10, step: 1 },
    { key: "reflection_model", label: "Reflection model", kind: "text", placeholder: "ollama/qwen3:8b or claude-sonnet-5-5" },
    { key: "run_matched_budget_arm", label: "Matched-budget weights arm", kind: "switch" },
    { key: "guard", label: "Safety guard", kind: "switch" },
  ],
  trace_repair: [
    { key: "traces", label: "Traces source", kind: "path", placeholder: "~/.actuator/proxy/captures.sqlite" },
    {
      key: "verification_mode",
      label: "Verification",
      kind: "select",
      options: [
        { value: "unverified_offline", label: "Offline (unverified)" },
        { value: "verified", label: "Verified continuation" },
      ],
    },
    { key: "reflection_model", label: "Reflection model", kind: "text", placeholder: "ollama/qwen3:8b or claude-sonnet-5-5" },
    { key: "max_repaired", label: "Max repaired", kind: "number", min: 1, step: 50 },
  ],
  trace_sft: [
    { key: "traces", label: "Traces input", kind: "path", placeholder: "Wired from trace_repair or path" },
    { key: "require_weight_eligible", label: "Weight-eligible only", kind: "switch" },
  ],
  skillopt_sleep: [
    { key: "traces", label: "Traces source", kind: "path", placeholder: "~/.actuator/proxy/captures.sqlite" },
    { key: "reflection_model", label: "Reflection model", kind: "text", placeholder: "ollama/qwen3:8b or claude-sonnet-5-5" },
    { key: "target_acl_scope", label: "Target ACL", kind: "text", placeholder: "org" },
    { key: "proposal_only", label: "Proposal only (offline safe)", kind: "switch" },
  ],
  sdft: [
    { key: "dataset", label: "Dataset", kind: "path", placeholder: "$company_brain or path" },
    {
      key: "teacher_model_kind",
      label: "Teacher",
      kind: "select",
      options: [
        { value: "base", label: "Frozen base (0 extra VRAM)" },
        { value: "ema", label: "EMA teacher" },
        { value: "live", label: "Live weights" },
      ],
    },
    { key: "skald_enabled", label: "SKALD skill cards", kind: "switch" },
    { key: "skald_skill_cards_dir", label: "Skill cards", kind: "text", placeholder: "$company_brain_skills" },
  ],
  sdpo: [
    { key: "dataset", label: "Dataset / tasks", kind: "path", placeholder: "$task_synth or path" },
    {
      key: "teacher_model_kind",
      label: "Teacher",
      kind: "select",
      options: [
        { value: "base", label: "Frozen base (0 extra VRAM)" },
        { value: "ema", label: "EMA teacher" },
        { value: "live", label: "Live weights" },
      ],
    },
  ],
  mopd: [
    { key: "dataset", label: "Dataset", kind: "path", placeholder: "Dataset or $company_brain" },
    { key: "teacher_model", label: "Teacher model", kind: "text", placeholder: "owner/teacher-model" },
  ],
  distill: [
    { key: "dataset", label: "Dataset", kind: "path", placeholder: "Dataset or path" },
    { key: "teacher_model", label: "Teacher model", kind: "text", placeholder: "owner/teacher-model" },
  ],
  sft: [
    { key: "dataset", label: "Dataset", kind: "path", placeholder: "$company_brain, owner/name, or path" },
    {
      key: "engine",
      label: "Engine",
      kind: "select",
      options: [
        { value: "", label: "Default" },
        { value: "actuator", label: "Actuator" },
        { value: "mlx", label: "MLX (Apple Silicon)" },
        { value: "trl", label: "TRL" },
        { value: "unsloth", label: "Unsloth" },
      ],
    },
  ],
  dpo: [{ key: "dataset", label: "Preference dataset", kind: "path", placeholder: "owner/name or path" }],
  kto: [{ key: "dataset", label: "Feedback dataset", kind: "path", placeholder: "owner/name or path" }],
  orpo: [{ key: "dataset", label: "Preference dataset", kind: "path", placeholder: "owner/name or path" }],
  grpo: [
    { key: "dataset", label: "Tasks / prompts", kind: "path", placeholder: "env:math-verify or path" },
    { key: "reward", label: "Reward", kind: "text", placeholder: "verifier or reward name" },
  ],
  reward: [{ key: "dataset", label: "Preference dataset", kind: "path", placeholder: "owner/name or path" }],
  abliterate: [
    {
      key: "mode",
      label: "Mode",
      kind: "select",
      options: [
        { value: "overrefusal", label: "Over-refusal calibration" },
        { value: "refusal", label: "Full refusal removal" },
      ],
    },
  ],
  lora_soup: [
    {
      key: "method",
      label: "Combine method",
      kind: "select",
      options: [
        { value: "cat", label: "Concatenate (CAT)" },
        { value: "svd", label: "SVD" },
      ],
    },
    { key: "tune_weights_on_dev", label: "Tune weights on dev split", kind: "switch" },
  ],
  super_adapter: [
    {
      key: "method",
      label: "Combine method",
      kind: "select",
      options: [
        { value: "cat", label: "Concatenate (CAT)" },
        { value: "svd", label: "SVD" },
      ],
    },
    { key: "weight", label: "Weight", kind: "number", min: 0, max: 1, step: 0.05 },
    { key: "max_lora_rank", label: "Max LoRA rank", kind: "number", min: 4, max: 256, step: 4 },
    { key: "tune_weights_on_dev", label: "Tune weights on dev split", kind: "switch" },
  ],
  eval_harness: [
    { key: "harness", label: "Harness", kind: "select", options: HARNESS_OPTIONS },
    { key: "k_attempts", label: "Tries per task", kind: "number", min: 1, max: 16, step: 1 },
    {
      key: "effort_frontier",
      label: "Effort frontier",
      kind: "select",
      options: [
        { value: "off", label: "Off" },
        { value: "on", label: "On" },
      ],
    },
    { key: "report_attribution", label: "Report attribution", kind: "switch" },
  ],
  export: [
    {
      key: "format",
      label: "Export format",
      kind: "select",
      options: [
        { value: "adapter", label: "LoRA Adapter" },
        { value: "merged", label: "Merged 16-bit model" },
        { value: "gguf", label: "GGUF (Ollama / llama.cpp)" },
        { value: "mlx", label: "MLX (Apple Silicon)" },
        { value: "vllm", label: "vLLM checkpoint" },
        { value: "torchao", label: "torchao" },
      ],
    },
    { key: "quant", label: "Quantization", kind: "text", placeholder: "e.g. q4_k_m" },
  ],
  bundle: [
    {
      key: "format",
      label: "Bundle format",
      kind: "select",
      options: [
        { value: "bundle", label: "Coupled Bundle (model + harness + verdict)" },
        { value: "harness_patch", label: "Harness Patch only" },
      ],
    },
    { key: "include_verifiers_manifest", label: "Include verifiers manifest", kind: "switch" },
  ],
};

function hardwareChip(recipe: CatalogRecipe): string {
  const hw = recipe.hardware || "";
  if (/2\s*[×x]/i.test(hw)) return /docker/i.test(hw) ? "2× CUDA GPUs + Docker" : "2× CUDA GPUs";
  if (/apple|mac|mlx/i.test(hw) && !/cuda|nvidia/i.test(hw)) return "Apple Mac";
  if (/zero gpu|any cpu/i.test(hw) && !/docker/i.test(hw)) return "CPU";
  if (/no docker/i.test(hw)) return "CPU / GPU";
  if (/docker/i.test(hw) && /(gpu|cuda|24\s*gb|48\s*gb)/i.test(hw)) return "Linux + GPU + Docker";
  if (/docker/i.test(hw)) return "Linux + Docker";
  if (/(gpu|cuda|24\s*gb|16-24)/i.test(hw)) return "1× GPU";
  if (typeof recipe.min_vram_gb === "number") return `${recipe.min_vram_gb} GB GPU`;
  return "Any CPU";
}

function findingLevel(f: CompatFinding): CompatLevel {
  return (f.level ?? f.state ?? "compatible") as CompatLevel;
}

function findingText(f: CompatFinding): string {
  return stripPaths((f.plain || f.message || f.code).trim());
}

const MANAGED_ENV_RE = /^(?:env|vf|harbor|openenv):/i;
const RECIPE_TRANSFORM_MIRROR_KEYS = new Set([
  "dataset",
  "environment",
  "reward",
  "teacher_model",
  "teacher_model_kind",
  "skald_enabled",
  "skald_skill_cards_dir",
]);

function defaultStepRecipe(meta: PipelineBlockMeta): Record<string, unknown> | undefined {
  if (!meta.requires_recipe && meta.kind !== "coopt") return undefined;
  const transformKind =
    meta.kind === "sdft"
      ? "self_distill"
      : meta.kind === "harness_adapter" || meta.kind === "coopt"
        ? "grpo"
        : meta.kind;
  if (meta.kind === "abliterate") {
    return { transform: { kind: "abliterate" } };
  }
  return {
    transform: { kind: transformKind },
    budget: { steps: 100 },
  };
}

/** Auto-wire unambiguous upstream inputs when a user snaps a new Lego block onto the canvas. */
function autoWireNewStep(step: PipelineStepDraft, existing: PipelineStepDraft[]): PipelineStepDraft {
  const next: PipelineStepDraft = {
    ...step,
    inputs: { ...(step.inputs || {}) },
    config: { ...(step.config || {}) },
    ...(step.recipe ? { recipe: JSON.parse(JSON.stringify(step.recipe)) as Record<string, unknown> } : {}),
  };
  const lastOf = (...kinds: string[]) => [...existing].reverse().find((s) => s.enabled !== false && kinds.includes(s.kind));

  if (next.kind === "qualify") {
    const hyg = lastOf("verifier_hygiene");
    if (hyg) next.inputs!.quarantine = { from_step: hyg.id, artifact: "quarantine_report" };
    const synth = lastOf("task_synth");
    if (synth && !next.config!.dataset) next.config!.dataset = "$task_synth";
  } else if (next.kind === "harness_refine" || next.kind === "harness_adapter" || next.kind === "coopt") {
    const qual = lastOf("qualify");
    if (qual) {
      next.inputs!.split = { from_step: qual.id, artifact: "qualified_split" };
      const qualDs = typeof qual.config?.dataset === "string" ? qual.config.dataset.trim() : "";
      if (qualDs && (next.kind === "harness_adapter" || next.kind === "coopt")) {
        const tr =
          next.recipe && typeof next.recipe.transform === "object" && next.recipe.transform !== null
            ? (next.recipe.transform as Record<string, unknown>)
            : null;
        if (tr && !tr.environment && !tr.dataset) {
          if (MANAGED_ENV_RE.test(qualDs) || qualDs === "$task_synth") tr.environment = qualDs;
          else tr.dataset = qualDs;
        }
      }
    }
  } else if (next.kind === "trace_sft") {
    const rep = lastOf("trace_repair");
    if (rep) next.inputs!.traces = { from_step: rep.id, artifact: "traces" };
  } else if (next.kind === "sft") {
    const brain = lastOf("company_brain");
    const acl = lastOf("acl_filter");
    if (brain && !next.config!.dataset) next.config!.dataset = "$company_brain";
    else if (acl && !next.config!.dataset) next.config!.dataset = "$acl_filter";
  } else if (next.kind === "sdft") {
    const brain = lastOf("company_brain");
    if (brain) {
      next.inputs!.dataset = { from_step: brain.id, artifact: "company_brain_dataset" };
      if (!next.config!.dataset) next.config!.dataset = "$company_brain";
      if (next.config!.skald_enabled === undefined) next.config!.skald_enabled = true;
      if (!next.config!.skald_skill_cards_dir) next.config!.skald_skill_cards_dir = "$company_brain_skills";
    }
  } else if (next.kind === "eval_harness") {
    const qual = lastOf("qualify");
    if (qual) next.inputs!.split = { from_step: qual.id, artifact: "qualified_split" };
    const modelStep = lastOf("coopt", "super_adapter", "lora_soup", "harness_adapter");
    if (modelStep) next.inputs!.adapter = { from_step: modelStep.id, artifact: "adapter" };
    const patchStep = lastOf("coopt", "harness_refine", "skillopt_sleep");
    if (patchStep) next.inputs!.harness_patch = { from_step: patchStep.id, artifact: "harness_patch" };
  } else if (next.kind === "bundle") {
    const modelStep = lastOf("coopt", "super_adapter", "lora_soup", "harness_adapter", "sdft", "sft", "trace_sft");
    if (modelStep) next.inputs!.adapter = { from_step: modelStep.id, artifact: "adapter" };
    const patchStep = lastOf("coopt", "harness_refine", "skillopt_sleep");
    if (patchStep) next.inputs!.harness_patch = { from_step: patchStep.id, artifact: "harness_patch" };
    const evalStep = lastOf("eval_harness");
    if (evalStep) next.inputs!.verdict = { from_step: evalStep.id, artifact: "verdict" };
  }

  if (Object.keys(next.inputs!).length === 0) delete next.inputs;
  return next;
}

/** Concise data-flow connector label between card `prev` and card `next`. */
function connectorLabel(prev: PipelineStepDraft, next: PipelineStepDraft): string | null {
  const parts: string[] = [];
  if (next.inputs && typeof next.inputs === "object") {
    for (const val of Object.values(next.inputs)) {
      if (val && typeof val === "object") {
        const ref = val as { from_step?: unknown; artifact?: unknown };
        if (ref.from_step === prev.id) {
          parts.push(typeof ref.artifact === "string" && ref.artifact ? ref.artifact.replace(/_/g, " ") : prev.id);
        }
      }
    }
  }
  const cfg = next.config || {};
  if (prev.kind === "company_brain") {
    if (cfg.dataset === "$company_brain" && !parts.includes("$company_brain")) parts.push("$company_brain");
    if (cfg.skald_skill_cards_dir === "$company_brain_skills") parts.push("skill cards");
  }
  if (prev.kind === "task_synth" && (cfg.dataset === "$task_synth" || cfg.environment === "$task_synth")) {
    parts.push("$task_synth");
  }
  if (prev.kind === "acl_filter" && cfg.dataset === "$acl_filter") {
    parts.push("$acl_filter");
  }
  if (parts.length > 0) return parts.join(" + ");
  return null;
}

function emptyDoc(defaultModel?: string | null): PipelineDocument {
  return {
    model: defaultModel || undefined,
    acl_scope: "org",
    steps: [],
  };
}

/** Local path helper for config fields that accept a file/folder or start with `./examples/...`. */
function PathFieldControl({
  id,
  value,
  placeholder,
  onChange,
}: {
  id: string;
  value: string;
  placeholder?: string;
  onChange: (next: string | undefined) => void;
}) {
  const { client } = useApp();
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadErr, setUploadErr] = useState<string | null>(null);
  const isRelativeExample = /^\.\/examples[\\/]/.test(value.trim());

  const pickDesktopFolder = () => {
    void chooseFolder("Choose local folder").then(
      (folder) => folder && onChange(folder),
      () => undefined,
    );
  };

  return (
    <div className="pb-path-wrap">
      <div className="pb-path-row">
        <input
          id={id}
          className="input mono input-sm"
          spellCheck={false}
          placeholder={placeholder}
          value={value}
          onChange={(e) => onChange(e.target.value ? e.target.value : undefined)}
        />
        <button
          type="button"
          className="btn btn-sm"
          disabled={uploading}
          title="Upload a local file to Actuator"
          onClick={() => fileRef.current?.click()}
        >
          {uploading ? "Sending…" : "Upload…"}
        </button>
        {canInvoke() && (
          <button type="button" className="btn btn-sm" title="Choose a local folder" onClick={pickDesktopFolder}>
            Folder…
          </button>
        )}
        <input
          ref={fileRef}
          type="file"
          hidden
          accept=".jsonl,.json,.csv,.parquet,.txt"
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = "";
            if (!file) return;
            setUploadErr(null);
            setUploading(true);
            client.uploadFile(file).then(
              (rec) => {
                setUploading(false);
                onChange(rec.path);
              },
              (err) => {
                setUploading(false);
                setUploadErr(errorText(err));
              },
            );
          }}
        />
      </div>
      {isRelativeExample && (
        <span className="step-hint">
          Bundled sample path (relative to working directory) — click Upload… or enter an absolute path to use your own files.
        </span>
      )}
      {uploadErr && <span className="step-hint tone-bad">{uploadErr}</span>}
    </div>
  );
}

interface BlockCardProps {
  step: PipelineStepDraft;
  index: number;
  count: number;
  allSteps: PipelineStepDraft[];
  meta: PipelineBlockMeta | undefined;
  stageIndex: number;
  stageLabel: string;
  findings: CompatFinding[];
  validated: boolean;
  validating: boolean;
  collapsed: boolean;
  canFixOrder: boolean;
  onToggleCollapse: () => void;
  onChange: (next: PipelineStepDraft) => void;
  onRenameId: (oldId: string, newId: string) => void;
  onMove: (delta: -1 | 1) => void;
  onRemove: () => void;
  onFixOrder: () => void;
}

function BlockCard({
  step,
  index,
  count,
  allSteps,
  meta,
  stageIndex,
  stageLabel,
  findings,
  validated,
  validating,
  collapsed,
  canFixOrder,
  onToggleCollapse,
  onChange,
  onRenameId,
  onMove,
  onRemove,
  onFixOrder,
}: BlockCardProps) {
  const disabled = step.enabled === false;
  const [idDraft, setIdDraft] = useState(step.id);
  const [addKey, setAddKey] = useState("");
  const [extraNumDrafts, setExtraNumDrafts] = useState<Record<string, string>>({});
  useEffect(() => setIdDraft(step.id), [step.id]);

  // Determine per-card status badge strictly from findings mapped via `finding.stage_ids`.
  const actionableFindings = findings.filter((f) => findingLevel(f) !== "compatible");
  const hasBad = actionableFindings.some((f) => findingLevel(f) === "incompatible");
  const hasOrder = !hasBad && actionableFindings.some((f) => findingLevel(f) === "ordered");
  const hasWarn = !hasBad && !hasOrder && actionableFindings.some((f) => findingLevel(f) === "degraded");

  const badge = disabled
    ? { cls: "badge badge-neutral", text: "Skipped" }
    : hasBad
      ? { cls: "badge badge-bad", text: "✕ Blocked" }
      : hasOrder
        ? { cls: "badge badge-ordered", text: "▲ Order" }
        : hasWarn
          ? { cls: "badge badge-warn", text: "● Note" }
          : validated
            ? { cls: "badge badge-good", text: "● Ready" }
            : validating
              ? { cls: "badge badge-neutral", text: "Checking…" }
              : null;

  const label = meta?.label ?? words(step.kind);
  const cfg = step.config ?? {};
  const recipeObj =
    step.recipe && typeof step.recipe === "object" ? (step.recipe as Record<string, unknown>) : null;
  const recipeTransform =
    recipeObj && typeof recipeObj.transform === "object" && recipeObj.transform !== null
      ? (recipeObj.transform as Record<string, unknown>)
      : null;
  const recipeBudget =
    recipeObj && typeof recipeObj.budget === "object" && recipeObj.budget !== null
      ? (recipeObj.budget as Record<string, unknown>)
      : null;
  const inlineSpecs = PRIMARY_FIELDS[step.kind] ?? [];
  const inlineKeys = new Set(inlineSpecs.map((f) => f.key));
  if (step.kind === "harness_adapter" || step.kind === "coopt") inlineKeys.add("dataset");

  const readInlineValue = (key: string): unknown => {
    if (key === "environment" && (step.kind === "harness_adapter" || step.kind === "coopt")) {
      if (cfg.environment !== undefined) return cfg.environment;
      if (cfg.dataset !== undefined) return cfg.dataset;
      if (recipeTransform?.environment !== undefined) return recipeTransform.environment;
      if (recipeTransform?.dataset !== undefined) return recipeTransform.dataset;
      return undefined;
    }
    if (key === "dataset" && (step.kind === "grpo" || step.kind === "sdpo")) {
      if (cfg.dataset !== undefined) return cfg.dataset;
      if (cfg.environment !== undefined) return cfg.environment;
      if (recipeTransform?.dataset !== undefined) return recipeTransform.dataset;
      if (recipeTransform?.environment !== undefined) return recipeTransform.environment;
      return undefined;
    }
    if (cfg[key] !== undefined) return cfg[key];
    if (recipeTransform && RECIPE_TRANSFORM_MIRROR_KEYS.has(key)) {
      if (recipeTransform[key] !== undefined) return recipeTransform[key];
    }
    return undefined;
  };

  const setConfigKey = (key: string, value: unknown) => {
    const nextCfg = { ...cfg };
    if (key === "environment" && (step.kind === "harness_adapter" || step.kind === "coopt")) {
      if (value === undefined || value === "") {
        delete nextCfg.environment;
        delete nextCfg.dataset;
      } else if (typeof value === "string" && MANAGED_ENV_RE.test(value.trim())) {
        delete nextCfg.dataset;
        nextCfg.environment = value;
      } else {
        delete nextCfg.environment;
        nextCfg.dataset = value;
      }
    } else if (key === "dataset" && (step.kind === "grpo" || step.kind === "sdpo")) {
      if (value === undefined || value === "") {
        delete nextCfg.dataset;
        delete nextCfg.environment;
      } else {
        delete nextCfg.environment;
        nextCfg.dataset = value;
      }
    } else if (value === undefined || value === "") {
      delete nextCfg[key];
    } else {
      nextCfg[key] = value;
    }

    let nextRecipe = step.recipe;
    if (recipeObj && recipeTransform && RECIPE_TRANSFORM_MIRROR_KEYS.has(key)) {
      const shouldSync =
        key in recipeTransform ||
        key === "dataset" ||
        key === "environment" ||
        key === "reward";
      if (shouldSync) {
        const nextTransform = { ...recipeTransform };
        if (value === undefined || value === "") {
          delete nextTransform[key];
          if (key === "dataset" && (step.kind === "grpo" || step.kind === "sdpo")) delete nextTransform.environment;
          if (key === "environment" && (step.kind === "harness_adapter" || step.kind === "coopt")) delete nextTransform.dataset;
        } else if (
          (key === "dataset" || key === "environment") &&
          (step.kind === "grpo" || step.kind === "sdpo" || step.kind === "harness_adapter" || step.kind === "coopt") &&
          typeof value === "string"
        ) {
          if (MANAGED_ENV_RE.test(value.trim())) {
            delete nextTransform.dataset;
            nextTransform.environment = value;
          } else {
            delete nextTransform.environment;
            nextTransform.dataset = value;
          }
        } else {
          nextTransform[key] = value;
        }
        nextRecipe = { ...recipeObj, transform: nextTransform };
      }
    }
    onChange({ ...step, config: nextCfg, recipe: nextRecipe });
  };

  const setRecipeBudgetSteps = (stepsVal: number | undefined) => {
    if (!recipeObj) return;
    const nextBudget = { ...(recipeBudget ?? {}) };
    if (stepsVal === undefined) delete nextBudget.steps;
    else nextBudget.steps = stepsVal;
    const nextRecipe = { ...recipeObj };
    if (Object.keys(nextBudget).length > 0) nextRecipe.budget = nextBudget;
    else delete nextRecipe.budget;
    onChange({ ...step, recipe: nextRecipe });
  };

  const addConfigKey = (key: string) => {
    if (!key || key in cfg) return;
    onChange({ ...step, config: { ...cfg, [key]: "" } });
  };

  const setExtraConfigKey = (key: string, value: unknown) => {
    onChange({ ...step, config: { ...cfg, [key]: value } });
  };

  const removeConfigKey = (key: string) => {
    const nextCfg = { ...cfg };
    delete nextCfg[key];
    setExtraNumDrafts((prev) => {
      if (!(key in prev)) return prev;
      const copy = { ...prev };
      delete copy[key];
      return copy;
    });
    onChange({ ...step, config: nextCfg });
  };

  const extraConfigEntries = Object.entries(cfg).filter(([k]) => !inlineKeys.has(k));
  const addableKeys = (meta?.allowed_config_keys ?? []).filter((k) => !inlineKeys.has(k) && !(k in cfg));

  const upstreamSteps = allSteps.filter((s) => s.id !== step.id);
  const inputEntries = Object.entries(step.inputs ?? {});

  const updateInput = (
    oldKey: string,
    nextKey: string,
    fromStep: string,
    artifact: string,
  ) => {
    const nextInputs = { ...(step.inputs ?? {}) };
    if (oldKey !== nextKey) delete nextInputs[oldKey];
    if (nextKey.trim()) {
      nextInputs[nextKey.trim()] = { from_step: fromStep, artifact: artifact || nextKey.trim() };
    }
    onChange({ ...step, inputs: Object.keys(nextInputs).length > 0 ? nextInputs : undefined });
  };

  const removeInput = (key: string) => {
    const nextInputs = { ...(step.inputs ?? {}) };
    delete nextInputs[key];
    onChange({ ...step, inputs: Object.keys(nextInputs).length > 0 ? nextInputs : undefined });
  };

  const addInput = () => {
    const defaultFrom = upstreamSteps[Math.max(0, index - 1)]?.id ?? upstreamSteps[0]?.id ?? "";
    const baseName = "input";
    const taken = new Set(Object.keys(step.inputs ?? {}));
    let name = baseName;
    for (let n = 2; taken.has(name); n += 1) name = `${baseName}_${n}`;
    updateInput(name, name, defaultFrom, "adapter");
  };

  const commitId = () => {
    const trimmed = idDraft.trim();
    if (!trimmed || trimmed === step.id) {
      setIdDraft(step.id);
      return;
    }
    onRenameId(step.id, trimmed);
  };

  const cardTone = disabled ? "is-disabled" : hasBad ? "is-bad" : hasOrder ? "is-ordered" : hasWarn ? "is-warn" : "";

  return (
    <li id={`pb-step-${step.id}`} className={`step-card pb-card ${cardTone} ${collapsed ? "is-collapsed" : ""}`}>
      <div className="step-head">
        <span className="step-num">{index + 1}</span>
        <button
          type="button"
          className="pb-card-head-btn"
          aria-expanded={!collapsed}
          onClick={onToggleCollapse}
        >
          <span className="pb-card-stage">
            Stage {stageIndex} · {stageLabel}
          </span>
          <span className="pb-card-name-row">
            <strong>{label}</strong>
            <code className="pb-step-id">{step.id}</code>
            {badge && <span className={badge.cls}>{badge.text}</span>}
          </span>
        </button>
        <div className="step-tools">
          <input
            type="checkbox"
            role="switch"
            className="switch pb-enable-switch"
            aria-label={disabled ? `Enable ${label}` : `Disable ${label}`}
            title={disabled ? "Step disabled (click to enable)" : "Step enabled (click to disable)"}
            checked={!disabled}
            onChange={(e) => onChange({ ...step, enabled: e.target.checked })}
          />
          <button
            type="button"
            className="icon-btn"
            aria-label={`Move ${step.id} up`}
            title="Move Up"
            disabled={index === 0}
            onClick={() => onMove(-1)}
          >
            <IconArrowUp size={14} />
          </button>
          <button
            type="button"
            className="icon-btn"
            aria-label={`Move ${step.id} down`}
            title="Move Down"
            disabled={index === count - 1}
            onClick={() => onMove(1)}
          >
            <IconArrowDown size={14} />
          </button>
          <button
            type="button"
            className="icon-btn"
            aria-label={`Remove ${step.id}`}
            title="Remove block"
            onClick={onRemove}
          >
            <IconX size={13} />
          </button>
        </div>
      </div>

      {/* Findings attached specifically to this card's step ID stay visible even when collapsed if blocking or ordered. */}
      {actionableFindings.length > 0 && (!collapsed || hasBad || hasOrder) && (
        <div className="pb-card-findings">
          {actionableFindings.map((f, i) => {
            const lvl = findingLevel(f);
            const cls =
              lvl === "incompatible"
                ? "pb-finding is-bad"
                : lvl === "ordered"
                  ? "pb-finding is-ordered"
                  : "pb-finding is-warn";
            return (
              <div key={`${f.code}-${i}`} className={cls}>
                <span>{findingText(f)}</span>
                {f.remedy && <span className="muted"> {stripPaths(f.remedy)}</span>}
                {lvl === "ordered" && canFixOrder && (
                  <div className="pb-finding-actions">
                    <button type="button" className="btn btn-sm" onClick={onFixOrder}>
                      Fix Order Automatically
                    </button>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {!collapsed && (
        <>
          {meta?.description && <p className="step-note muted pb-desc">{meta.description}</p>}

          {inlineSpecs.length > 0 && (
            <div className="step-fields">
              {inlineSpecs.map((spec) => {
                const fieldId = `pb-${step.id}-${spec.key}`;
                const val = readInlineValue(spec.key);
                if (spec.kind === "switch") {
                  return (
                    <label key={spec.key} className="step-field step-switch" htmlFor={fieldId}>
                      <input
                        id={fieldId}
                        type="checkbox"
                        role="switch"
                        className="switch"
                        checked={val === true}
                        onChange={(e) => setConfigKey(spec.key, e.target.checked)}
                      />
                      <span>{spec.label}</span>
                    </label>
                  );
                }
                if (spec.kind === "select") {
                  const strVal = val === undefined || val === null ? "" : String(val);
                  const known = (spec.options ?? []).some((o) => o.value === strVal);
                  return (
                    <label key={spec.key} className="step-field" htmlFor={fieldId}>
                      <span className="step-field-label">{spec.label}</span>
                      <select
                        id={fieldId}
                        className="select"
                        value={strVal}
                        onChange={(e) => setConfigKey(spec.key, e.target.value || undefined)}
                      >
                        {(spec.options ?? []).map((o) => (
                          <option key={o.value} value={o.value}>
                            {o.label}
                          </option>
                        ))}
                        {strVal && !known && <option value={strVal}>{strVal}</option>}
                      </select>
                    </label>
                  );
                }
                if (spec.kind === "number") {
                  return (
                    <label key={spec.key} className="step-field" htmlFor={fieldId}>
                      <span className="step-field-label">{spec.label}</span>
                      <input
                        id={fieldId}
                        type="number"
                        className="input input-sm is-number pb-num-input"
                        min={spec.min}
                        max={spec.max}
                        step={spec.step}
                        value={typeof val === "number" ? String(val) : ""}
                        onChange={(e) => {
                          const raw = e.target.value.trim();
                          if (!raw) setConfigKey(spec.key, undefined);
                          else {
                            const parsed = Number(raw);
                            if (Number.isFinite(parsed)) setConfigKey(spec.key, parsed);
                          }
                        }}
                      />
                    </label>
                  );
                }
                if (spec.kind === "path") {
                  return (
                    <div key={spec.key} className="step-field pb-field-wide">
                      <label className="step-field-label" htmlFor={fieldId}>
                        {spec.label}
                      </label>
                      <PathFieldControl
                        id={fieldId}
                        value={typeof val === "string" ? val : ""}
                        placeholder={spec.placeholder}
                        onChange={(nextVal) => setConfigKey(spec.key, nextVal)}
                      />
                    </div>
                  );
                }
                return (
                  <label key={spec.key} className="step-field" htmlFor={fieldId}>
                    <span className="step-field-label">{spec.label}</span>
                    <input
                      id={fieldId}
                      className="input input-sm mono"
                      spellCheck={false}
                      placeholder={spec.placeholder}
                      value={typeof val === "string" ? val : val == null ? "" : String(val)}
                      onChange={(e) => setConfigKey(spec.key, e.target.value || undefined)}
                    />
                  </label>
                );
              })}
            </div>
          )}

          <details className="fold step-more">
            <summary>
              <IconChevronRight size={13} className="fold-caret" />
              More settings, inputs &amp; ACL
              {inputEntries.length > 0 && <span className="muted"> · {inputEntries.length} wired</span>}
              {step.recipe && <span className="muted"> · embedded recipe</span>}
            </summary>

            <div className="pb-more-body">
              <div className="step-settings">
                <div className="step-setting">
                  <label className="step-setting-label" htmlFor={`pb-id-${step.id}`}>
                    Step ID
                  </label>
                  <input
                    id={`pb-id-${step.id}`}
                    className="input input-sm mono"
                    spellCheck={false}
                    value={idDraft}
                    onChange={(e) => setIdDraft(e.target.value)}
                    onBlur={commitId}
                    onKeyDown={(e) => e.key === "Enter" && commitId()}
                  />
                </div>
                <div className="step-setting">
                  <label className="step-setting-label" htmlFor={`pb-acl-${step.id}`}>
                    ACL scope override
                  </label>
                  <input
                    id={`pb-acl-${step.id}`}
                    className="input input-sm mono"
                    spellCheck={false}
                    placeholder="Inherit pipeline ACL"
                    value={step.acl_scope ?? ""}
                    onChange={(e) => onChange({ ...step, acl_scope: e.target.value.trim() || undefined })}
                  />
                </div>
                <label className="step-setting pb-more-switch" htmlFor={`pb-deg-${step.id}`}>
                  <span className="step-setting-label">Allow degraded mode</span>
                  <input
                    id={`pb-deg-${step.id}`}
                    type="checkbox"
                    role="switch"
                    className="switch"
                    checked={step.allow_degraded === true}
                    onChange={(e) => onChange({ ...step, allow_degraded: e.target.checked || undefined })}
                  />
                </label>
                {recipeObj && step.kind !== "abliterate" && (
                  <div className="step-setting">
                    <label className="step-setting-label" htmlFor={`pb-steps-${step.id}`}>
                      Training steps
                    </label>
                    <input
                      id={`pb-steps-${step.id}`}
                      type="number"
                      min={1}
                      step={10}
                      className="input input-sm is-number pb-num-input"
                      placeholder="100"
                      value={typeof recipeBudget?.steps === "number" ? String(recipeBudget.steps) : ""}
                      onChange={(e) => {
                        const raw = e.target.value.trim();
                        if (!raw) setRecipeBudgetSteps(undefined);
                        else {
                          const parsed = Number(raw);
                          if (Number.isFinite(parsed) && parsed >= 1) setRecipeBudgetSteps(Math.round(parsed));
                        }
                      }}
                    />
                  </div>
                )}
              </div>

              {/* Wired upstream step inputs (`from_step`) */}
              <div className="pb-subsec">
                <div className="pb-subsec-head">
                  <span className="step-setting-label">Inputs from upstream steps</span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={upstreamSteps.length === 0}
                    onClick={addInput}
                  >
                    + Wire Input
                  </button>
                </div>
                {inputEntries.length === 0 ? (
                  <span className="step-hint">No explicit upstream step inputs wired.</span>
                ) : (
                  <div className="pb-inputs-list">
                    {inputEntries.map(([inKey, rawVal], rowIdx) => {
                      const obj = rawVal && typeof rawVal === "object" ? (rawVal as Record<string, unknown>) : null;
                      const fromStep = typeof obj?.from_step === "string" ? obj.from_step : "";
                      const artifact = typeof obj?.artifact === "string" ? obj.artifact : "";
                      return (
                        <div key={`in-${rowIdx}`} className="pb-input-row">
                          <input
                            className="input input-sm mono"
                            aria-label="Input name"
                            value={inKey}
                            onChange={(e) => updateInput(inKey, e.target.value, fromStep, artifact)}
                          />
                          <select
                            className="select"
                            aria-label={`Source step for ${inKey}`}
                            value={fromStep}
                            onChange={(e) => updateInput(inKey, inKey, e.target.value, artifact)}
                          >
                            <option value="">Choose step…</option>
                            {upstreamSteps.map((u) => (
                              <option key={u.id} value={u.id}>
                                {u.id} ({u.kind})
                              </option>
                            ))}
                            {fromStep && !upstreamSteps.some((u) => u.id === fromStep) && (
                              <option value={fromStep}>{fromStep}</option>
                            )}
                          </select>
                          <input
                            className="input input-sm mono"
                            aria-label={`Artifact for ${inKey}`}
                            placeholder="artifact name"
                            value={artifact}
                            onChange={(e) => updateInput(inKey, inKey, fromStep, e.target.value)}
                          />
                          <button
                            type="button"
                            className="icon-btn"
                            aria-label={`Remove input ${inKey}`}
                            onClick={() => removeInput(inKey)}
                          >
                            <IconX size={13} />
                          </button>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* Extra config keys already present or added from allowed_config_keys */}
              {(extraConfigEntries.length > 0 || addableKeys.length > 0) && (
                <div className="pb-subsec">
                  <div className="pb-subsec-head">
                    <span className="step-setting-label">Additional block config</span>
                    {addableKeys.length > 0 && (
                      <div className="pb-add-key">
                        <select
                          className="select"
                          aria-label="Add config key"
                          value={addKey}
                          onChange={(e) => {
                            const k = e.target.value;
                            if (!k) return;
                            addConfigKey(k);
                            setAddKey("");
                          }}
                        >
                          <option value="">+ Add config key…</option>
                          {addableKeys.map((k) => (
                            <option key={k} value={k}>
                              {k}
                            </option>
                          ))}
                        </select>
                      </div>
                    )}
                  </div>
                  {extraConfigEntries.length > 0 && (
                    <div className="step-settings">
                      {extraConfigEntries.map(([k, v]) => {
                        const eid = `pb-extra-${step.id}-${k}`;
                        if (typeof v === "boolean") {
                          return (
                            <div key={k} className="step-setting">
                              <div className="pb-extra-head">
                                <label className="step-setting-label mono" htmlFor={eid}>
                                  {k}
                                </label>
                                <button type="button" className="icon-btn" title={`Remove ${k}`} onClick={() => removeConfigKey(k)}>
                                  <IconX size={12} />
                                </button>
                              </div>
                              <input
                                id={eid}
                                type="checkbox"
                                role="switch"
                                className="switch"
                                checked={v}
                                onChange={(e) => setExtraConfigKey(k, e.target.checked)}
                              />
                            </div>
                          );
                        }
                        if (typeof v === "number" || k in extraNumDrafts) {
                          const draftVal = k in extraNumDrafts ? extraNumDrafts[k] : String(v);
                          return (
                            <div key={k} className="step-setting">
                              <div className="pb-extra-head">
                                <label className="step-setting-label mono" htmlFor={eid}>
                                  {k}
                                </label>
                                <button type="button" className="icon-btn" title={`Remove ${k}`} onClick={() => removeConfigKey(k)}>
                                  <IconX size={12} />
                                </button>
                              </div>
                              <input
                                id={eid}
                                type="number"
                                className="input input-sm is-number"
                                value={draftVal}
                                onChange={(e) => {
                                  const raw = e.target.value;
                                  setExtraNumDrafts((prev) => ({ ...prev, [k]: raw }));
                                  const trimmed = raw.trim();
                                  if (!trimmed) {
                                    setExtraConfigKey(k, "");
                                  } else {
                                    const n = Number(trimmed);
                                    if (Number.isFinite(n)) setExtraConfigKey(k, n);
                                  }
                                }}
                              />
                            </div>
                          );
                        }
                        if (Array.isArray(v) && v.every((item) => typeof item === "string" || typeof item === "number")) {
                          return (
                            <div key={k} className="step-setting">
                              <div className="pb-extra-head">
                                <label className="step-setting-label mono" htmlFor={eid}>
                                  {k}
                                </label>
                                <button type="button" className="icon-btn" title={`Remove ${k}`} onClick={() => removeConfigKey(k)}>
                                  <IconX size={12} />
                                </button>
                              </div>
                              <input
                                id={eid}
                                className="input input-sm mono"
                                spellCheck={false}
                                placeholder="comma-separated"
                                value={v.join(", ")}
                                onChange={(e) => {
                                  const parts = e.target.value
                                    .split(",")
                                    .map((p) => p.trim())
                                    .filter(Boolean);
                                  setExtraConfigKey(k, parts);
                                }}
                              />
                            </div>
                          );
                        }
                        if (v !== null && typeof v === "object") {
                          return (
                            <div key={k} className="step-setting">
                              <span className="step-setting-label mono">{k}</span>
                              <span className="step-hint">Structured object preserved in YAML tab.</span>
                            </div>
                          );
                        }
                        return (
                          <div key={k} className="step-setting">
                            <div className="pb-extra-head">
                              <label className="step-setting-label mono" htmlFor={eid}>
                                {k}
                              </label>
                              <button type="button" className="icon-btn" title={`Remove ${k}`} onClick={() => removeConfigKey(k)}>
                                <IconX size={12} />
                              </button>
                            </div>
                            <input
                              id={eid}
                              className="input input-sm mono"
                              spellCheck={false}
                              value={v == null ? "" : String(v)}
                              onChange={(e) => setExtraConfigKey(k, e.target.value)}
                            />
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}

              {step.recipe && (
                <div className="pb-recipe-preserved">
                  <IconFile size={13} />
                  <span>
                    Embedded training recipe preserved ({Object.keys(step.recipe).join(", ")}). Switch to the{" "}
                    <strong>YAML</strong> tab to inspect or edit full trainer parameters.
                  </span>
                </div>
              )}
            </div>
          </details>
        </>
      )}
    </li>
  );
}

export function PipelineBuilderView({
  project: initialProject,
  from,
  recipe: initialRecipePath = null,
  initialYaml = null,
}: PipelineBuilderViewProps) {
  const { client, jobs, catalog, recipes, usable, go, upsertJob, doctor, settings: appSettings } = useApp();
  const allowAbliteration = appSettings?.allow_abliteration?.value === true;

  const againJob = from ? jobs.find((j) => j.id === from) ?? null : null;
  const againId = againJob?.id ?? null;
  const againSource = againJob?.source ?? null;
  const againReflModel =
    typeof againJob?.request?.reflection_model === "string" ? againJob.request.reflection_model.trim() : "";
  const againReflBase =
    typeof againJob?.request?.reflection_api_base === "string" ? againJob.request.reflection_api_base.trim() : "";
  const hasAgainJob = Boolean(againId);
  const initialCatalog = useMemo(() => {
    const list = recipes?.catalog ?? [];
    if (initialRecipePath) return list.find((c) => c.path === initialRecipePath) ?? null;
    if (from && !hasAgainJob) return list.find((c) => c.id === from) ?? null;
    return null;
  }, [recipes, initialRecipePath, from, hasAgainJob]);

  // Authoritative executable block palette from `GET /v0/pipeline/blocks`.
  const [blocks, setBlocks] = useState<PipelineBlockMeta[]>([]);
  const [stages, setStages] = useState<PipelineStageGroup[]>(DEFAULT_STAGES);
  const [blocksError, setBlocksError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    client.fetchPipelineBlocks().then(
      (res) => {
        if (!live) return;
        setBlocks(Array.isArray(res.blocks) ? res.blocks : []);
        setStages(Array.isArray(res.stages) && res.stages.length > 0 ? res.stages : DEFAULT_STAGES);
        setBlocksError(null);
      },
      (err) => {
        if (!live) return;
        setBlocksError(errorText(err));
      },
    );
    return () => {
      live = false;
    };
  }, [client]);

  const blockByKind = useMemo(() => new Map(blocks.map((b) => [b.kind, b])), [blocks]);

  // Editor state: Visual Blocks <-> YAML.
  const [project, setProject] = useState(initialProject ?? againJob?.project ?? "");
  const projectAutoFilledRef = useRef(false);
  const [tab, setTab] = useState<"visual" | "yaml">("visual");
  const [singleStage, setSingleStage] = useState(false);
  const [doc, setDoc] = useState<PipelineDocument>(() => {
    if (initialCatalog?.steps?.steps?.length) return clonePipelineDocument(initialCatalog.steps);
    return emptyDoc(catalog?.default?.id);
  });
  const [rawYaml, setRawYaml] = useState<string>(initialYaml ?? "");
  const [sourceYaml, setSourceYaml] = useState<string>("");
  const [yamlEdited, setYamlEdited] = useState(Boolean(initialYaml));
  const [visualDirty, setVisualDirty] = useState(false);
  const [recipePath, setRecipePath] = useState<string | null>(
    initialYaml ? null : againJob?.source || initialRecipePath || initialCatalog?.path || null,
  );
  const [chosenRecipeTitle, setChosenRecipeTitle] = useState<string | null>(
    initialCatalog ? initialCatalog.title || initialCatalog.id : null,
  );
  const [showRecipes, setShowRecipes] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [expandedStepId, setExpandedStepId] = useState<string | null>(null);
  const [collapsedIds, setCollapsedIds] = useState<Set<string>>(() => new Set());
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [openedFileName, setOpenedFileName] = useState<string | null>(null);

  // Reflection model overrides for catalog harness recipes & Train Again parity.
  const [reflectionValues, setReflectionValues] = useState<Record<string, unknown>>(() => {
    const req = againJob?.request ?? null;
    const kept: Record<string, unknown> = {};
    for (const key of ["reflection_model", "reflection_api_base"]) {
      if (typeof req?.[key] === "string" && (req[key] as string).trim()) kept[key] = req[key];
    }
    return kept;
  });

  // Live validation state (`POST /v0/validate` with AbortController).
  const [validation, setValidation] = useState<ValidateResponse | null>(null);
  const [validating, setValidating] = useState(false);
  const [validationError, setValidationError] = useState<unknown>(null);
  const [recheck, setRecheck] = useState(0);
  const [switchingVisual, setSwitchingVisual] = useState(false);
  const [switchError, setSwitchError] = useState<string | null>(null);

  // Submission state.
  const [busy, setBusy] = useState(false);
  const [submitError, setSubmitError] = useState<unknown>(null);
  useEffect(() => setSubmitError(null), [usable]);

  const extractSourceYamlFromError = (err: unknown): string => {
    if (err instanceof ApiError && err.refusal?.facts && typeof err.refusal.facts.source_yaml === "string") {
      return err.refusal.facts.source_yaml;
    }
    return "";
  };

  // Hydrate catalog recipe when `recipes` arrives asynchronously (React StrictMode safe:
  // mark hydrated only after synchronous hydration or after the async probe settles).
  const hydratedInitialRef = useRef(Boolean(initialCatalog?.steps?.steps?.length));
  useEffect(() => {
    if (hydratedInitialRef.current || initialYaml || hasAgainJob) return;
    if (!initialCatalog) return;
    setChosenRecipeTitle(initialCatalog.title || initialCatalog.id);
    if (initialCatalog.path) setRecipePath((prev) => prev || initialCatalog.path || null);
    if (initialCatalog.steps?.steps?.length) {
      hydratedInitialRef.current = true;
      setDoc(clonePipelineDocument(initialCatalog.steps));
      setSingleStage(false);
      setTab("visual");
      setVisualDirty(false);
      setYamlEdited(false);
      return;
    }
    if (!initialCatalog.path) {
      hydratedInitialRef.current = true;
      return;
    }
    const ctrl = new AbortController();
    client.validateRecipePath(initialCatalog.path, ctrl.signal).then(
      (res) => {
        if (ctrl.signal.aborted) return;
        hydratedInitialRef.current = true;
        setValidation(res);
        setValidationError(null);
        setSourceYaml(typeof res.source_yaml === "string" ? res.source_yaml : "");
        if (res.pipeline?.steps?.length) {
          setDoc(clonePipelineDocument(res.pipeline));
          setSingleStage(false);
          setTab("visual");
        } else {
          setDoc(emptyDoc(catalog?.default?.id));
          setSingleStage(true);
          setTab("yaml");
        }
      },
      (err) => {
        if (ctrl.signal.aborted || (err as Error)?.name === "AbortError") return;
        hydratedInitialRef.current = true;
        setDoc(emptyDoc(catalog?.default?.id));
        setSingleStage(true);
        setTab("yaml");
        const fallbackYaml = extractSourceYamlFromError(err);
        if (fallbackYaml) setSourceYaml(fallbackYaml);
        if (err instanceof ApiError && err.refusal) {
          setValidation({ ok: false, errors: [err.message], warnings: [], refused: err.refusal });
          setValidationError(null);
        } else {
          setValidationError(err);
        }
      },
    );
    return () => ctrl.abort();
  }, [client, initialCatalog, initialYaml, hasAgainJob, catalog?.default?.id]);

  // Hydrate `Train Again` from a finished `recipe` job once per `againId` (keyed by primitives so
  // SSE reconnects or project renames that replace the `jobs` array never reset user edits).
  const hydratedAgainIdRef = useRef<string | null>(null);
  useEffect(() => {
    if (!againId || initialYaml || hydratedAgainIdRef.current === againId) return;
    const ctrl = new AbortController();
    const hydrateFromDocuments = () => {
      client.jobDocuments(againId).then(
        (docs) => {
          if (ctrl.signal.aborted) return;
          hydratedAgainIdRef.current = againId;
          if (!docs.recipe) return;
          const text = docs.recipe;
          setRawYaml(text);
          setSourceYaml(text);
          setRecipePath(null);
          setYamlEdited(false);
          setVisualDirty(false);
          if (yamlLooksMultiStep(text)) {
            client.validateRecipe(text, ctrl.signal).then(
              (res) => {
                if (ctrl.signal.aborted) return;
                setValidation(res);
                if (res.pipeline?.steps?.length) {
                  setDoc(clonePipelineDocument(res.pipeline));
                  setSingleStage(false);
                  setTab("visual");
                } else {
                  setDoc(emptyDoc(catalog?.default?.id));
                  setSingleStage(true);
                  setTab("yaml");
                }
              },
              () => {},
            );
          } else {
            setDoc(emptyDoc(catalog?.default?.id));
            setSingleStage(true);
            setTab("yaml");
          }
        },
        () => {
          if (!ctrl.signal.aborted) hydratedAgainIdRef.current = againId;
        },
      );
    };

    if (againSource) {
      const initRefl: { reflection_model?: string; reflection_api_base?: string } = {};
      if (againReflModel) initRefl.reflection_model = againReflModel;
      if (againReflBase) initRefl.reflection_api_base = againReflBase;
      setRecipePath(againSource);
      setYamlEdited(false);
      setVisualDirty(false);
      client.validateRecipeFile(againSource, initRefl, ctrl.signal).then(
        (res) => {
          if (ctrl.signal.aborted) return;
          hydratedAgainIdRef.current = againId;
          setValidation(res);
          setValidationError(null);
          const validatedYaml = typeof res.source_yaml === "string" ? res.source_yaml : "";
          setSourceYaml(validatedYaml);
          if (!validatedYaml) {
            // Non-catalog job sources (`<job>/source.yaml`) stay withheld from `POST /v0/validate`;
            // load the job's own saved recipe via the job-scoped `/v0/jobs/{id}/documents` channel.
            client.jobDocuments(againId).then(
              (docs) => {
                if (!ctrl.signal.aborted && typeof docs.recipe === "string" && docs.recipe) {
                  setSourceYaml(docs.recipe);
                }
              },
              () => {},
            );
          }
          if (res.pipeline?.steps?.length) {
            setDoc(clonePipelineDocument(res.pipeline));
            setSingleStage(false);
            setTab("visual");
          } else {
            setDoc(emptyDoc(catalog?.default?.id));
            setSingleStage(true);
            setTab("yaml");
          }
        },
        (err) => {
          if (ctrl.signal.aborted || (err as Error)?.name === "AbortError") return;
          if (err instanceof ApiError && err.refusal) {
            const fallbackYaml = extractSourceYamlFromError(err);
            if (fallbackYaml) setSourceYaml(fallbackYaml);
            if (err.refusal.code !== "refused" || fallbackYaml) {
              hydratedAgainIdRef.current = againId;
              setDoc(emptyDoc(catalog?.default?.id));
              setSingleStage(true);
              setTab("yaml");
              setValidation({ ok: false, errors: [err.message], warnings: [], refused: err.refusal });
              setValidationError(null);
              if (!fallbackYaml) {
                client.jobDocuments(againId).then(
                  (docs) => {
                    if (!ctrl.signal.aborted && typeof docs.recipe === "string" && docs.recipe) {
                      setSourceYaml(docs.recipe);
                    }
                  },
                  () => {},
                );
              }
              return;
            }
          }
          hydrateFromDocuments();
        },
      );
    } else {
      hydrateFromDocuments();
    }
    return () => ctrl.abort();
  }, [client, againId, againSource, againReflModel, againReflBase, initialYaml, catalog?.default?.id]);

  // Hydrate `initialYaml` handed over from Setup -> Agent Tasks ("Customize blocks ->").
  useEffect(() => {
    if (!initialYaml) return;
    const ctrl = new AbortController();
    setRawYaml(initialYaml);
    setYamlEdited(true);
    setVisualDirty(false);
    setValidating(true);
    client.validateRecipe(initialYaml, ctrl.signal).then(
      (res) => {
        setValidating(false);
        setValidation(res);
        setValidationError(null);
        if (res.pipeline?.steps?.length) {
          setDoc(clonePipelineDocument(res.pipeline));
          setSingleStage(false);
          setTab("visual");
        } else {
          setSingleStage(true);
          setTab("yaml");
        }
      },
      (err) => {
        if ((err as Error)?.name === "AbortError") return;
        setValidating(false);
        setValidationError(err);
      },
    );
    return () => ctrl.abort();
  }, [client, initialYaml]);

  // Compute the YAML string that represents the current editor state.
  const serializedYaml = useMemo(() => {
    if (doc.steps.length === 0) return "";
    return serializePipelineDocument(doc);
  }, [doc]);

  const effectiveYaml = useMemo(() => {
    if (tab === "yaml") {
      if (rawYaml.trim()) return rawYaml;
      return serializedYaml;
    }
    // Preserve untouched raw YAML until the user mutates a block in Visual mode.
    if (!visualDirty && rawYaml.trim()) return rawYaml;
    return serializedYaml;
  }, [tab, rawYaml, visualDirty, serializedYaml]);

  const usesSourcePath = Boolean(recipePath && !visualDirty && !yamlEdited && !rawYaml.trim());

  const chosenCatalog = useMemo(
    () => (recipePath ? (recipes?.catalog ?? []).find((c) => c.path === recipePath) ?? null : null),
    [recipes, recipePath],
  );
  const reranWithReflection = Boolean(
    recipePath && recipePath === againSource && (Boolean(againReflModel) || Boolean(againReflBase)),
  );
  const showsReflectionOverrides = Boolean(
    usesSourcePath && (chosenCatalog?.preset?.harness_opt || reranWithReflection),
  );
  const { options: recipeOptions } = useKindOptions(showsReflectionOverrides ? "recipe" : null);
  const reflectionOptions = useMemo(
    () => (recipeOptions ?? []).filter((o) => o.name === "reflection_model" || o.name === "reflection_api_base"),
    [recipeOptions],
  );
  const reflectionBaseOpt = reflectionOptions.find((o) => o.name === "reflection_api_base") ?? null;
  const reflectionModel =
    showsReflectionOverrides && typeof reflectionValues.reflection_model === "string"
      ? reflectionValues.reflection_model.trim()
      : "";
  const reflectionBase =
    showsReflectionOverrides && typeof reflectionValues.reflection_api_base === "string"
      ? reflectionValues.reflection_api_base.trim()
      : "";

  // Debounced live validation with AbortController (`300ms`).
  useEffect(() => {
    if (!usesSourcePath && !effectiveYaml.trim()) {
      setValidation(null);
      setValidationError(null);
      setValidating(false);
      return;
    }
    const ctrl = new AbortController();
    setValidating(true);
    const timer = window.setTimeout(() => {
      const req = usesSourcePath && recipePath
        ? client.validateRecipeFile(
            recipePath,
            {
              ...(reflectionModel ? { reflection_model: reflectionModel } : {}),
              ...(reflectionBase ? { reflection_api_base: reflectionBase } : {}),
            },
            ctrl.signal,
          )
        : client.validateRecipe(effectiveYaml, ctrl.signal);
      req.then(
        (res) => {
          setValidating(false);
          setValidation(res);
          setValidationError(null);
          if (typeof res.source_yaml === "string") setSourceYaml(res.source_yaml);
          // Detect single-stage or linear stages: YAML cleanly when editing raw YAML.
          if (tab === "yaml" && !res.pipeline && !yamlLooksMultiStep(effectiveYaml) && res.ok) {
            setSingleStage(true);
          } else if (res.pipeline?.steps?.length) {
            setSingleStage(false);
          }
        },
        (err) => {
          if ((err as Error)?.name === "AbortError") return;
          setValidating(false);
          const fallbackYaml = extractSourceYamlFromError(err);
          if (fallbackYaml) setSourceYaml(fallbackYaml);
          if (err instanceof ApiError && err.refusal) {
            setValidation({ ok: false, errors: [err.message], warnings: [], refused: err.refusal });
            setValidationError(null);
          } else {
            setValidationError(err);
          }
        },
      );
    }, 300);
    return () => {
      window.clearTimeout(timer);
      ctrl.abort();
    };
  }, [client, usesSourcePath, recipePath, effectiveYaml, usable, recheck, reflectionModel, reflectionBase, tab]);

  // Split catalog recipes into multi-step (`steps:`), linear stage (`stages:`), and single-stage entries.
  const { multiStepRecipes, linearStageRecipes, singleStageRecipes } = useMemo(() => {
    const all = recipes?.catalog ?? [];
    const ordered = [...all.filter((c) => c.available !== false), ...all.filter((c) => c.available === false)];
    const multi: CatalogRecipe[] = [];
    const linear: CatalogRecipe[] = [];
    const single: CatalogRecipe[] = [];
    for (const c of ordered) {
      if (c.steps?.steps?.length || c.category === "harness") multi.push(c);
      else if (Array.isArray(c.stages) && c.stages.length > 0) linear.push(c);
      else single.push(c);
    }
    return { multiStepRecipes: multi, linearStageRecipes: linear, singleStageRecipes: single };
  }, [recipes]);

  // Select a preconfigured recipe from the picker.
  const pickRecipe = useCallback(
    (entry: CatalogRecipe) => {
      setSubmitError(null);
      setSwitchError(null);
      setValidationError(null);
      setOpenedFileName(null);
      setChosenRecipeTitle(entry.title || entry.id);
      setShowRecipes(false);
      setSourceYaml("");
      if ((!project.trim() || projectAutoFilledRef.current) && entry.title) {
        setProject(entry.title.slice(0, 80));
        projectAutoFilledRef.current = true;
      }

      if (entry.steps?.steps?.length) {
        setDoc(clonePipelineDocument(entry.steps));
        setRawYaml("");
        setRecipePath(entry.path ?? null);
        setVisualDirty(false);
        setYamlEdited(false);
        setSingleStage(false);
        setTab("visual");
        setExpandedStepId(null);
        setCollapsedIds(new Set());
        return;
      }

      if (entry.path) {
        setDoc(emptyDoc(catalog?.default?.id));
        setRecipePath(entry.path);
        setRawYaml("");
        setVisualDirty(false);
        setYamlEdited(false);
        // Hydrate via `/v0/validate`: multi-step opens in Visual Blocks; single-stage / stages: stays in YAML.
        client.validateRecipePath(entry.path).then(
          (res) => {
            setValidation(res);
            setValidationError(null);
            setSourceYaml(typeof res.source_yaml === "string" ? res.source_yaml : "");
            if (res.pipeline?.steps?.length) {
              setDoc(clonePipelineDocument(res.pipeline));
              setSingleStage(false);
              setTab("visual");
            } else {
              setDoc(emptyDoc(catalog?.default?.id));
              setSingleStage(true);
              setTab("yaml");
            }
          },
          (err) => {
            setDoc(emptyDoc(catalog?.default?.id));
            setSingleStage(true);
            setTab("yaml");
            const fallbackYaml = extractSourceYamlFromError(err);
            if (fallbackYaml) setSourceYaml(fallbackYaml);
            if (err instanceof ApiError && err.refusal) {
              setValidation({ ok: false, errors: [err.message], warnings: [], refused: err.refusal });
              setValidationError(null);
            } else {
              setValidationError(err);
            }
          },
        );
      }
    },
    [client, project, catalog?.default?.id],
  );

  // Switch between Visual Blocks and YAML tabs safely (preserving `step.recipe` & `step.inputs`).
  const switchTab = async (next: "visual" | "yaml") => {
    setSwitchError(null);
    if (next === tab) return;
    if (next === "yaml") {
      if (visualDirty || (!usesSourcePath && !rawYaml.trim())) {
        setRawYaml(serializedYaml);
      }
      setTab("yaml");
      return;
    }
    // Switching YAML -> Visual
    if (singleStage) return;
    if (!rawYaml.trim()) {
      setTab("visual");
      return;
    }
    if (!yamlEdited && doc.steps.length > 0) {
      setTab("visual");
      return;
    }
    if (validation?.pipeline?.steps && !validating) {
      setDoc(clonePipelineDocument(validation.pipeline));
      setVisualDirty(false);
      setSingleStage(false);
      setTab("visual");
      return;
    }
    setSwitchingVisual(true);
    try {
      const res = await client.validateRecipe(rawYaml);
      setValidation(res);
      setValidationError(null);
      if (res.pipeline?.steps) {
        setDoc(clonePipelineDocument(res.pipeline));
        setVisualDirty(false);
        setSingleStage(false);
        setTab("visual");
      } else if (!yamlLooksMultiStep(rawYaml) && res.ok) {
        setSingleStage(true);
        setSwitchError("Single-stage recipe — edit in YAML or open in Setup.");
      } else {
        setSwitchError(res.errors[0] || "Fix YAML syntax errors before switching to Visual Blocks.");
      }
    } catch (err) {
      setSwitchError(errorText(err));
    } finally {
      setSwitchingVisual(false);
    }
  };

  // Block mutations (all mark `visualDirty = true`).
  const mutateDoc = (updater: (prev: PipelineDocument) => PipelineDocument) => {
    setDoc((prev) => updater(prev));
    setVisualDirty(true);
    setSingleStage(false);
    setSubmitError(null);
  };

  const addBlock = (meta: PipelineBlockMeta) => {
    if (meta.requires_expert_abliteration && !allowAbliteration) return;
    const newId = uniqueStepId(meta.kind, doc.steps.map((s) => s.id));
    const seededRecipe = defaultStepRecipe(meta);
    const draftStep: PipelineStepDraft = {
      id: newId,
      kind: meta.kind,
      enabled: true,
      config: JSON.parse(JSON.stringify(meta.default_config || {})) as Record<string, unknown>,
      ...(seededRecipe ? { recipe: seededRecipe } : {}),
    };
    const wired = autoWireNewStep(draftStep, doc.steps);
    mutateDoc((prev) => ({
      ...prev,
      model: prev.model || catalog?.default?.id || undefined,
      steps: [...prev.steps, wired],
    }));
    setExpandedStepId(wired.id);
    setPaletteOpen(false);
  };

  const updateStep = (index: number, nextStep: PipelineStepDraft) => {
    mutateDoc((prev) => ({
      ...prev,
      steps: prev.steps.map((s, i) => (i === index ? nextStep : s)),
    }));
  };

  const renameStepId = (oldId: string, requested: string) => {
    const others = doc.steps.filter((s) => s.id !== oldId).map((s) => s.id);
    const nextId = uniqueStepId(requested, others);
    mutateDoc((prev) => ({
      ...prev,
      deliver: prev.deliver === oldId ? nextId : prev.deliver,
      steps: prev.steps.map((s) => {
        const updatedId = s.id === oldId ? nextId : s.id;
        if (!s.inputs) return { ...s, id: updatedId };
        const nextInputs: Record<string, unknown> = {};
        for (const [k, v] of Object.entries(s.inputs)) {
          if (v && typeof v === "object" && (v as Record<string, unknown>).from_step === oldId) {
            nextInputs[k] = { ...(v as Record<string, unknown>), from_step: nextId };
          } else {
            nextInputs[k] = v;
          }
        }
        return { ...s, id: updatedId, inputs: nextInputs };
      }),
    }));
  };

  const moveStep = (index: number, delta: -1 | 1) => {
    const target = index + delta;
    if (target < 0 || target >= doc.steps.length) return;
    mutateDoc((prev) => {
      const next = [...prev.steps];
      const [item] = next.splice(index, 1);
      next.splice(target, 0, item);
      return { ...prev, steps: next };
    });
  };

  const removeStep = (index: number) => {
    const removedId = doc.steps[index]?.id;
    mutateDoc((prev) => ({
      ...prev,
      deliver: prev.deliver === removedId ? undefined : prev.deliver,
      steps: prev.steps.filter((_, i) => i !== index),
    }));
  };

  const suggestedOrder = validation?.suggested_order ?? null;
  const canFixOrder = tab === "visual" && orderDiffers(doc.steps, suggestedOrder);
  const fixOrder = () => {
    if (!suggestedOrder) return;
    mutateDoc((prev) => ({
      ...prev,
      steps: applySuggestedOrder(prev.steps, suggestedOrder),
    }));
  };

  // Partition compatibility findings strictly by `finding.stage_ids`.
  const allFindings = validation?.compatibility?.findings ?? [];
  const findingsByStepId = useMemo(() => {
    const map = new Map<string, CompatFinding[]>();
    for (const f of allFindings) {
      if (Array.isArray(f.stage_ids) && f.stage_ids.length > 0) {
        for (const sid of f.stage_ids) {
          const list = map.get(sid) ?? [];
          list.push(f);
          map.set(sid, list);
        }
      }
    }
    return map;
  }, [allFindings]);

  const pipelineLevelFindings = useMemo(
    () => allFindings.filter((f) => !Array.isArray(f.stage_ids) || f.stage_ids.length === 0),
    [allFindings],
  );

  // Stage-grouped palette blocks.
  const stageGroups = useMemo(() => {
    const byStage = new Map<number, { index: number; label: string; items: PipelineBlockMeta[] }>();
    for (const s of stages) byStage.set(s.index, { index: s.index, label: s.label, items: [] });
    for (const b of blocks) {
      const existing = byStage.get(b.stage_index) ?? { index: b.stage_index, label: b.stage_label, items: [] };
      existing.items.push(b);
      byStage.set(b.stage_index, existing);
    }
    return Array.from(byStage.values())
      .filter((g) => g.items.length > 0)
      .sort((a, b) => a.index - b.index);
  }, [blocks, stages]);

  // Overall status and Start Pipeline gating.
  const readiness = validation?.readiness ?? null;
  const isPlatformBlocked = platformRefused(readiness);
  const yamlForChecks = effectiveYaml || sourceYaml;
  const isLinearStagesRecipe = Boolean(
    singleStage &&
      ((Array.isArray(chosenCatalog?.stages) && chosenCatalog.stages.length > 0) ||
        /^stages\s*:/m.test(yamlForChecks)),
  );
  const hasAbliterateStep =
    (!singleStage && tab === "visual" && doc.steps.some((s) => s.enabled !== false && s.kind === "abliterate")) ||
    (tab === "yaml" && /(?:^|\n)\s*-?\s*(?:kind|method):\s*["']?abliterate["']?\b/.test(yamlForChecks));
  const abliterationBlocked = hasAbliterateStep && !allowAbliteration;
  const hasContent = usesSourcePath || Boolean(effectiveYaml.trim());
  const editableSourceText = sourceYaml || (!singleStage ? serializedYaml : "");
  const displayYaml = effectiveYaml.trim() ? effectiveYaml : sourceYaml;

  const incompatFindings = allFindings.filter((f) => findingLevel(f) === "incompatible");
  const orderedFindings = allFindings.filter((f) => findingLevel(f) === "ordered");
  const degradedFindings = allFindings.filter((f) => findingLevel(f) === "degraded");

  const startPipeline = async () => {
    if (!hasContent) return;
    setBusy(true);
    setSubmitError(null);
    try {
      const body: Record<string, unknown> = { kind: "recipe" };
      if (project.trim()) body.project = project.trim();
      if (usesSourcePath && recipePath) {
        body.source_path = recipePath;
        if (showsReflectionOverrides) {
          Object.assign(body, listedValues(reflectionValues, reflectionOptions));
        }
      } else {
        body.source_text = effectiveYaml;
      }
      const created = await client.createJob(body);
      upsertJob(created);
      go({ to: "run", jobId: created.id, stage: "training" });
    } catch (err) {
      setSubmitError(err);
    } finally {
      setBusy(false);
    }
  };

  const blockedReason = !hasContent
    ? "Pick a recipe or add at least one block"
    : abliterationBlocked
      ? "Enable Allow Refusal Removal in Settings -> For Experts"
      : validating
        ? "Checking compatibility…"
        : validationError
          ? "Could not validate this pipeline"
          : isPlatformBlocked
            ? "Agent tasks need a Linux computer with Docker"
            : validation && !validation.ok
              ? canFixOrder && incompatFindings.length === 0
                ? "Fix step order first"
                : hardwareRefused(validation.compatibility)
                  ? "This computer can't run this pipeline"
                  : "Fix the compatibility errors first"
              : readiness && readiness.length > 0
                ? `This computer needs ${readiness.length === 1 ? "one more thing" : `${readiness.length} more things`} first`
                : busy
                  ? "Starting…"
                  : null;

  usePrimary("Start Pipeline", () => void startPipeline(), blockedReason);

  const longPipeline = doc.steps.length > 5;
  const isCardCollapsed = (stepId: string) =>
    longPipeline ? expandedStepId !== stepId : collapsedIds.has(stepId);
  const toggleCardCollapse = (stepId: string) => {
    if (longPipeline) {
      setExpandedStepId((prev) => (prev === stepId ? null : stepId));
    } else {
      setCollapsedIds((prev) => {
        const next = new Set(prev);
        if (next.has(stepId)) next.delete(stepId);
        else next.add(stepId);
        return next;
      });
    }
  };

  const focusStepCard = (stepId: string) => {
    if (longPipeline) setExpandedStepId(stepId);
    else
      setCollapsedIds((prev) => {
        const next = new Set(prev);
        next.delete(stepId);
        return next;
      });
    document.getElementById(`pb-step-${stepId}`)?.scrollIntoView({ behavior: "smooth", block: "center" });
  };

  // Status pill for right-hand panel.
  const statusPill = !hasContent
    ? { cls: "pill-status", text: "Empty" }
    : validating
      ? { cls: "pill-status", text: "Checking…" }
      : isPlatformBlocked && incompatFindings.length === 0 && orderedFindings.length === 0
        ? { cls: "pill-status is-bad", text: "Not on this computer" }
        : incompatFindings.length > 0 && orderedFindings.length > 0
          ? { cls: "pill-status is-bad", text: `${incompatFindings.length} incompatible · ${orderedFindings.length} order` }
          : incompatFindings.length > 0
            ? { cls: "pill-status is-bad", text: `${incompatFindings.length} incompatible` }
            : orderedFindings.length > 0
              ? { cls: "pill-status is-ordered", text: `${orderedFindings.length} order` }
              : validation && !validation.ok
                ? {
                    cls: "pill-status is-bad",
                    text: `${validation.errors.length || 1} ${(validation.errors.length || 1) === 1 ? "error" : "errors"}`,
                  }
                : readiness && readiness.length > 0
                  ? { cls: "pill-status is-warn", text: "Needs setup" }
                  : degradedFindings.length > 0
                    ? { cls: "pill-status is-warn", text: "Runs with notes" }
                    : validation?.ok
                      ? {
                          cls: "pill-status is-good",
                          text:
                            doc.steps.length === 1
                              ? "Block compatible"
                              : doc.steps.length > 1
                                ? `All ${doc.steps.length} blocks compatible`
                                : "Valid recipe",
                        }
                      : { cls: "pill-status", text: "Ready" };

  const cliCommand = usesSourcePath && recipePath
    ? `actuator run ${recipePath}`
    : "actuator run pipeline.yaml";

  const showEmptyRecipes = tab === "visual" && doc.steps.length === 0 && !usesSourcePath;

  return (
    <div className="view pb-view">
      <header className="view-head">
        <div>
          <h1>Build a Pipeline</h1>
          <p className="subline">
            Snap modular blocks together or start from a preconfigured recipe, with live compatibility and order checks.
          </p>
        </div>
        <div className="head-actions">
          <div className="seg" role="tablist" aria-label="Pipeline editor mode">
            <button
              type="button"
              role="tab"
              aria-selected={tab === "visual"}
              className={tab === "visual" ? "is-active" : ""}
              disabled={singleStage || switchingVisual}
              title={singleStage ? "Single-stage recipe — edit in YAML or open in Setup" : undefined}
              onClick={() => void switchTab("visual")}
            >
              {switchingVisual ? "Loading…" : "Visual Blocks"}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "yaml"}
              className={tab === "yaml" ? "is-active" : ""}
              onClick={() => void switchTab("yaml")}
            >
              YAML
            </button>
          </div>
          <button
            type="button"
            className={`btn ${showRecipes ? "btn-primary" : ""}`}
            aria-expanded={showRecipes}
            onClick={() => setShowRecipes((v) => !v)}
          >
            Use Recipe
          </button>
        </div>
      </header>

      {singleStage && (
        <div className="banner banner-note banner-row" role="note">
          <span>
            {isLinearStagesRecipe
              ? "Linear stage recipe (stages:) — edit in YAML or open in Shrink a Model."
              : "Single-stage recipe — edit in YAML or open in Setup."}
          </span>
          <span className="spacer" />
          <button
            type="button"
            className="btn btn-sm"
            onClick={() =>
              go({
                to: "setup",
                project: project.trim() || null,
                kind: isLinearStagesRecipe ? "compress" : "train",
              })
            }
          >
            {isLinearStagesRecipe ? "Open in Shrink a Model" : "Open in Setup"}
          </button>
        </div>
      )}

      {switchError && (
        <div className="banner banner-warn" role="alert">
          {switchError}
        </div>
      )}

      {abliterationBlocked && (
        <div className="banner banner-warn banner-row" role="alert">
          <span>
            This pipeline includes an <strong>abliterate</strong> step, which is locked by default. Enable{" "}
            <strong>Allow Refusal Removal (Abliteration)</strong> in <strong>Settings → For Experts</strong> or remove the step.
          </span>
          <span className="spacer" />
          <button type="button" className="btn btn-sm btn-primary" onClick={() => go({ to: "library", page: "settings" })}>
            Open Settings
          </button>
        </div>
      )}

      {processorNote(doctor) && (
        <div className="banner banner-warn" role="note">
          {processorNote(doctor)}
        </div>
      )}

      <div className="pb-layout">
        {/* ---------------------------------------------------------- Left Column */}
        <div className="pb-main">
          {/* Pipeline Defaults */}
          <div className="group">
            <div className="g-row">
              <label className="g-label" htmlFor="pb-project">
                Project
              </label>
              <input
                id="pb-project"
                className="input"
                maxLength={80}
                placeholder="Named after the pipeline"
                value={project}
                onChange={(e) => {
                  projectAutoFilledRef.current = false;
                  setProject(e.target.value);
                }}
              />
            </div>

            {tab === "visual" && (
              <>
                <div className="g-row">
                  <label className="g-label" htmlFor="pb-model">
                    Model
                  </label>
                  <input
                    id="pb-model"
                    className="input mono"
                    list="pb-model-list"
                    spellCheck={false}
                    placeholder={catalog?.default?.id || "Qwen/Qwen3-4B"}
                    value={doc.model ?? ""}
                    onChange={(e) => mutateDoc((prev) => ({ ...prev, model: e.target.value.trim() || undefined }))}
                  />
                  <datalist id="pb-model-list">
                    {(catalog?.models ?? []).map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.name || modelShort(m.id)}
                      </option>
                    ))}
                  </datalist>
                </div>
                <div className="g-row">
                  <label className="g-label" htmlFor="pb-acl">
                    ACL scope
                  </label>
                  <input
                    id="pb-acl"
                    className="input mono"
                    list="pb-acl-list"
                    spellCheck={false}
                    placeholder="org"
                    value={doc.acl_scope ?? ""}
                    onChange={(e) => mutateDoc((prev) => ({ ...prev, acl_scope: e.target.value.trim() || undefined }))}
                  />
                  <datalist id="pb-acl-list">
                    <option value="org" />
                    <option value="org:public" />
                    <option value="public" />
                  </datalist>
                </div>
                {doc.steps.length > 0 && (
                  <div className="g-row">
                    <label className="g-label" htmlFor="pb-deliver">
                      Deliver artifact from
                    </label>
                    <select
                      id="pb-deliver"
                      className="select"
                      value={doc.deliver ?? ""}
                      onChange={(e) => mutateDoc((prev) => ({ ...prev, deliver: e.target.value || undefined }))}
                    >
                      <option value="">Final step (auto)</option>
                      {doc.steps.map((s) => (
                        <option key={s.id} value={s.id}>
                          {s.id} ({blockByKind.get(s.kind)?.label ?? words(s.kind)})
                        </option>
                      ))}
                    </select>
                  </div>
                )}
              </>
            )}

            {tab === "yaml" && chosenRecipeTitle && usesSourcePath && (
              <div className="g-row">
                <span className="g-label">Recipe</span>
                <span className="g-val truncate" title={chosenRecipeTitle}>
                  {chosenRecipeTitle}
                </span>
                <div className="g-actions">
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => {
                      setRecipePath(null);
                      setChosenRecipeTitle(null);
                    }}
                  >
                    Use Another…
                  </button>
                </div>
              </div>
            )}

            {showsReflectionOverrides && reflectionOptions.length > 0 && (
              <KindOptionRows
                kind="recipe"
                options={reflectionOptions}
                values={reflectionValues}
                onChange={(name, v) => setReflectionValues((prev) => ({ ...prev, [name]: v }))}
                plain={{
                  reflection_model: {
                    label: "Reflection model",
                    help: `The model that reads what went wrong and suggests changes to the harness.${chosenCatalog?.preset?.reflection_model ? ` Left empty, it uses ${chosenCatalog.preset.reflection_model}.` : ""}`,
                  },
                  reflection_api_base: {
                    label: "Reflection model's server",
                    help: reflectionBaseOpt ? optionHelp(reflectionBaseOpt) : "",
                  },
                }}
              />
            )}
          </div>

          {/* Preconfigured Multi-Step Recipes Picker (open on empty canvas or when toggled via Use Recipe) */}
          {(showRecipes || showEmptyRecipes) && (
            <section className="panel pb-recipes-panel" aria-label="Preconfigured multi-step recipes">
              <div className="panel-head">
                <div>
                  <h2>Preconfigured Multi-Step Recipes ({multiStepRecipes.length})</h2>
                  <p className="muted" style={{ margin: "2px 0 0" }}>
                    Load any recipe straight into editable Lego blocks.
                  </p>
                </div>
                {showRecipes && !showEmptyRecipes && (
                  <button type="button" className="link" onClick={() => setShowRecipes(false)}>
                    Hide
                  </button>
                )}
              </div>

              <div className="group">
                {multiStepRecipes.map((c) => {
                  const chip = hardwareChip(c);
                  const stepCount = c.steps?.steps?.length ?? null;
                  return (
                    <div key={c.id} className="harness-recipe">
                      <div className="harness-recipe-text">
                        <span className="harness-recipe-name">
                          {c.title || c.id}
                          {stepCount !== null && (
                            <span className="badge badge-neutral pb-inline-badge">
                              {stepCount === 1 ? "1 step" : `${stepCount} steps`}
                            </span>
                          )}
                        </span>
                        <span className={c.available === false ? "harness-recipe-note tone-warn" : "harness-recipe-note muted"}>
                          <span className="pb-hw-chip">{chip}</span>
                          {c.available === false && c.hardware_note ? ` · ${c.hardware_note}` : c.description ? ` · ${c.description}` : ""}
                        </span>
                      </div>
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={!c.path && !c.steps}
                        onClick={() => pickRecipe(c)}
                      >
                        Use
                      </button>
                    </div>
                  );
                })}
              </div>

              {linearStageRecipes.length > 0 && (
                <details className="fold">
                  <summary>
                    <IconChevronRight size={13} className="fold-caret" />
                    Linear Stage Recipes (stages:) ({linearStageRecipes.length}, YAML mode)
                  </summary>
                  <div className="group pb-single-list">
                    {linearStageRecipes.map((c) => (
                      <div key={c.id} className="harness-recipe">
                        <div className="harness-recipe-text">
                          <span className="harness-recipe-name">
                            {c.title || c.id}
                            {Array.isArray(c.stages) && c.stages.length > 0 && (
                              <span className="badge badge-neutral pb-inline-badge">{c.stages.length} stages</span>
                            )}
                          </span>
                          <span className={c.available === false ? "harness-recipe-note tone-warn" : "harness-recipe-note muted"}>
                            {[
                              c.model ? modelShort(c.model) : null,
                              c.available === false && c.hardware_note ? c.hardware_note : c.description || null,
                            ]
                              .filter(Boolean)
                              .join(" · ")}
                          </span>
                        </div>
                        <button type="button" className="btn btn-sm" disabled={!c.path} onClick={() => pickRecipe(c)}>
                          Open YAML
                        </button>
                      </div>
                    ))}
                  </div>
                </details>
              )}

              {singleStageRecipes.length > 0 && (
                <details className="fold">
                  <summary>
                    <IconChevronRight size={13} className="fold-caret" />
                    Single-stage catalog recipes ({singleStageRecipes.length}, YAML mode)
                  </summary>
                  <div className="group pb-single-list">
                    {singleStageRecipes.map((c) => (
                      <div key={c.id} className="harness-recipe">
                        <div className="harness-recipe-text">
                          <span className="harness-recipe-name">{c.title || c.id}</span>
                          <span className="harness-recipe-note muted">
                            {[c.model ? modelShort(c.model) : null, c.method, c.min_vram_gb != null ? `${c.min_vram_gb} GiB` : null]
                              .filter(Boolean)
                              .join(" · ")}
                          </span>
                        </div>
                        <button type="button" className="btn btn-sm" disabled={!c.path} onClick={() => pickRecipe(c)}>
                          Open YAML
                        </button>
                      </div>
                    ))}
                  </div>
                </details>
              )}
            </section>
          )}

          {/* Visual Lego Blocks Canvas */}
          {tab === "visual" && (
            <section className="panel" aria-label="Pipeline blocks">
              {doc.steps.length > 0 && (
                <>
                  <div className="panel-head">
                    <h2>
                      Blocks ({doc.steps.length})
                      {longPipeline && <span className="muted pb-collapse-hint"> · click a block to expand</span>}
                    </h2>
                    <div className="g-actions">
                      {canFixOrder && (
                        <button type="button" className="btn btn-sm btn-primary" onClick={fixOrder}>
                          Fix Order Automatically
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => {
                          setDoc(emptyDoc(catalog?.default?.id));
                          setRawYaml("");
                          setSourceYaml("");
                          setRecipePath(null);
                          setChosenRecipeTitle(null);
                          setVisualDirty(true);
                          setYamlEdited(false);
                        }}
                      >
                        Clear All
                      </button>
                    </div>
                  </div>

                  <ol className="step-list pb-step-list">
                    {doc.steps.map((step, idx) => {
                      const meta = blockByKind.get(step.kind);
                      const stageIdx = validation?.stage_indices?.[step.id] ?? meta?.stage_index ?? 1;
                      const stageLabel =
                        meta?.stage_label ??
                        stages.find((s) => s.index === stageIdx)?.label ??
                        `Stage ${stageIdx}`;
                      const stepFindings = findingsByStepId.get(step.id) ?? [];
                      const prev = idx > 0 ? doc.steps[idx - 1] : null;
                      const link = prev ? connectorLabel(prev, step) : null;

                      return (
                        <div key={step.id} className="pb-step-slot">
                          {idx > 0 && (
                            <div className="pb-connector" aria-hidden="true">
                              <span className="pb-connector-arrow">↓</span>
                              {link && <span className="pb-connector-pill mono">{link}</span>}
                            </div>
                          )}
                          <BlockCard
                            step={step}
                            index={idx}
                            count={doc.steps.length}
                            allSteps={doc.steps}
                            meta={meta}
                            stageIndex={stageIdx}
                            stageLabel={stageLabel}
                            findings={stepFindings}
                            validated={validation?.ok === true}
                            validating={validating}
                            collapsed={isCardCollapsed(step.id)}
                            canFixOrder={canFixOrder}
                            onToggleCollapse={() => toggleCardCollapse(step.id)}
                            onChange={(nextStep) => updateStep(idx, nextStep)}
                            onRenameId={renameStepId}
                            onMove={(delta) => moveStep(idx, delta)}
                            onRemove={() => removeStep(idx)}
                            onFixOrder={fixOrder}
                          />
                        </div>
                      );
                    })}
                  </ol>
                </>
              )}

              {/* Authoritative Stage-Grouped + Add Block Palette */}
              <div className="pb-palette-wrap">
                <div className="step-add">
                  <button
                    type="button"
                    className="btn"
                    aria-expanded={paletteOpen}
                    onClick={() => setPaletteOpen((v) => !v)}
                  >
                    <IconPlus size={14} />
                    <span>Add Block</span>
                    <IconChevronDown size={12} />
                  </button>
                  <span className="muted">
                    {stages.map((s) => `${s.index} ${s.label}`).join(" · ")}
                  </span>
                </div>

                {blocksError && <div className="banner banner-warn">Could not load pipeline block catalog: {blocksError}</div>}

                {paletteOpen && (
                  <div className="pb-palette" role="region" aria-label="Available pipeline blocks">
                    {stageGroups.length === 0 ? (
                      <p className="muted">Loading available blocks…</p>
                    ) : (
                      stageGroups.map((group) => (
                        <div key={group.index} className="pb-palette-group">
                          <div className="pb-palette-head">
                            Stage {group.index} · {group.label}
                          </div>
                          <div className="pb-palette-grid">
                            {group.items.map((block) => {
                              const locked = block.requires_expert_abliteration && !allowAbliteration;
                              return (
                                <button
                                  key={block.kind}
                                  type="button"
                                  className={`pb-palette-item ${locked ? "is-locked" : ""}`}
                                  disabled={locked}
                                  title={
                                    locked
                                      ? "Locked — enable Allow Refusal Removal in Settings -> For Experts"
                                      : block.description
                                  }
                                  onClick={() => addBlock(block)}
                                >
                                  <span className="pb-palette-item-top">
                                    <strong>{block.label}</strong>
                                    <code className="mono muted">{block.kind}</code>
                                  </span>
                                  <span className="pb-palette-item-desc muted">
                                    {locked ? "Locked — enable in Settings → For Experts" : block.description}
                                  </span>
                                  <span className="pb-palette-chips">
                                    {block.requires_linux_docker && <span className="pb-hw-chip">Linux + Docker</span>}
                                    {block.requires_cuda_gpus > 0 && (
                                      <span className="pb-hw-chip">
                                        {block.requires_cuda_gpus}× CUDA GPU{block.requires_cuda_gpus > 1 ? "s" : ""}
                                      </span>
                                    )}
                                  </span>
                                </button>
                              );
                            })}
                          </div>
                        </div>
                      ))
                    )}
                  </div>
                )}
              </div>
            </section>
          )}

          {/* Raw YAML Editor Tab */}
          {tab === "yaml" && (
            <section className="panel" aria-label="Pipeline YAML">
              <div className="row-actions">
                <span className="field-label">{singleStage ? "Recipe YAML" : "Pipeline YAML"}</span>
                <span className="spacer" />
                {openedFileName && <span className="muted">{openedFileName}</span>}
                {usesSourcePath && recipePath && <span className="muted mono">{lastPart(recipePath)}</span>}
                <button type="button" className="btn btn-sm" onClick={() => fileInputRef.current?.click()}>
                  Open File…
                </button>
                {displayYaml.trim() && <CopyButton text={displayYaml} label="Copy YAML" className="btn btn-sm" />}
              </div>
              {usesSourcePath && recipePath ? (
                <div className="card pb-file-card">
                  <div className="card-head">
                    <span>{chosenRecipeTitle || lastPart(recipePath)}</span>
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={!editableSourceText}
                      title={!editableSourceText ? (validating ? "Loading recipe text…" : "Recipe text unavailable") : undefined}
                      onClick={() => {
                        if (!editableSourceText) return;
                        setRecipePath(null);
                        setChosenRecipeTitle(null);
                        setRawYaml(editableSourceText);
                        setYamlEdited(true);
                      }}
                    >
                      Edit YAML Text Instead
                    </button>
                  </div>
                  <span className="muted">
                    This recipe will run directly from its file on the server (<code className="mono">{lastPart(recipePath)}</code>).
                  </span>
                </div>
              ) : (
                <textarea
                  className="input code-edit pb-yaml-edit"
                  rows={18}
                  spellCheck={false}
                  aria-label="Pipeline YAML"
                  placeholder="Open a .yaml file, paste a recipe, or switch to Visual Blocks to build one"
                  value={rawYaml}
                  onChange={(e) => {
                    const nextText = e.target.value;
                    setRawYaml(nextText);
                    setYamlEdited(true);
                    setRecipePath(null);
                    setSubmitError(null);
                    if (!nextText.trim() || yamlLooksMultiStep(nextText)) setSingleStage(false);
                  }}
                />
              )}
              <input
                ref={fileInputRef}
                type="file"
                hidden
                accept=".yaml,.yml"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  e.target.value = "";
                  if (!file) return;
                  void file.text().then((text) => {
                    setOpenedFileName(file.name);
                    setRawYaml(text);
                    setYamlEdited(true);
                    setRecipePath(null);
                    setChosenRecipeTitle(null);
                    setSingleStage(!yamlLooksMultiStep(text));
                  });
                }}
              />
            </section>
          )}
        </div>

        {/* ---------------------------------------------------------- Right Column: Compatibility & Readiness */}
        <aside className="run-preview pb-aside" aria-label="Compatibility and readiness">
          <div className="rp-head">
            <span className="rp-title">Compatibility &amp; Readiness</span>
            <span className={statusPill.cls}>{statusPill.text}</span>
          </div>

          {!hasContent ? (
            <p className="muted pb-empty-check">
              Pick a preconfigured recipe or add a block to validate compatibility, order, and hardware readiness live.
            </p>
          ) : (
            <>
              {validation && (
                <div className="pb-summary-counts muted">
                  {incompatFindings.length + (incompatFindings.length === 0 ? validation.errors.length : 0)}{" "}
                  {incompatFindings.length + (incompatFindings.length === 0 ? validation.errors.length : 0) === 1
                    ? "error"
                    : "errors"}{" "}
                  · {orderedFindings.length} order · {degradedFindings.length + validation.warnings.length}{" "}
                  {degradedFindings.length + validation.warnings.length === 1 ? "note" : "notes"}
                </div>
              )}

              {canFixOrder && (
                <button type="button" className="btn btn-sm btn-primary pb-fix-order-btn" onClick={fixOrder}>
                  Fix Order Automatically
                </button>
              )}

              {/* Pipeline-level findings (`stage_ids.length === 0`) + concise roll-up of step findings */}
              {(pipelineLevelFindings.length > 0 || incompatFindings.length > 0 || orderedFindings.length > 0 || degradedFindings.length > 0) && (
                <ul className="pb-aside-findings">
                  {[...incompatFindings, ...orderedFindings, ...degradedFindings]
                    .filter((f, i, arr) => arr.findIndex((g) => g.code === f.code && findingText(g) === findingText(f)) === i)
                    .map((f, i) => {
                      const lvl = findingLevel(f);
                      const targetStep = Array.isArray(f.stage_ids) && f.stage_ids.length > 0 ? f.stage_ids[0] : null;
                      return (
                        <li key={`${f.code}-${i}`} className={`pb-aside-finding is-${lvl}`}>
                          <span className={`badge ${lvl === "incompatible" ? "badge-bad" : lvl === "ordered" ? "badge-ordered" : "badge-warn"}`}>
                            {lvl === "incompatible" ? "Blocked" : lvl === "ordered" ? "Order" : "Note"}
                          </span>
                          <div className="pb-aside-finding-body">
                            <span>{findingText(f)}</span>
                            {f.remedy && <span className="muted"> {stripPaths(f.remedy)}</span>}
                            {targetStep && tab === "visual" && (
                              <button type="button" className="link pb-jump-link" onClick={() => focusStepCard(targetStep)}>
                                Show {targetStep}
                              </button>
                            )}
                          </div>
                        </li>
                      );
                    })}
                </ul>
              )}

              {/* Fallback syntax/schema errors when no structured compatibility findings exist */}
              {validation && !validation.ok && allFindings.length === 0 && !isPlatformBlocked && (
                <RecipeCheck result={validation} />
              )}

              {validationError !== null && <Failure error={validationError} where={{ failed: "Could not check pipeline" }} />}

              {/* Live Readiness (always shown when returned, including on macOS or when not ok) */}
              {readiness && readiness.length > 0 ? (
                <ReadinessList
                  items={readiness}
                  onRecheck={() => setRecheck((n) => n + 1)}
                  onField={(field) => {
                    const el = document.getElementById(`kind-opt-${field}`);
                    if (el) el.focus();
                    else {
                      const firstReflect = doc.steps.find((s) => s.kind === "harness_refine" || s.kind === "coopt" || s.kind === "trace_repair" || s.kind === "skillopt_sleep");
                      if (firstReflect) focusStepCard(firstReflect.id);
                    }
                  }}
                />
              ) : validation?.ok && !agentTasksRefusal(doctor) ? (
                <div className="pb-ready-ok">
                  <IconCheck size={14} />
                  <span>Ready to run on this computer</span>
                </div>
              ) : validation?.ok ? (
                <div className="pb-ready-ok">
                  <IconCheck size={14} />
                  <span>Compatible with this computer</span>
                </div>
              ) : null}
            </>
          )}

          {submitError !== null && <Failure error={submitError} where="start" />}

          <button
            type="button"
            className="rp-start"
            disabled={Boolean(blockedReason)}
            onClick={() => void startPipeline()}
          >
            {busy ? "Starting…" : "Start Pipeline"}
            {!blockedReason && <kbd>{MOD}↵</kbd>}
          </button>
          {blockedReason && <p className="rp-why">{blockedReason}</p>}

          {/* Collapsible Generated YAML & CLI Preview */}
          {hasContent && (
            <details className="fold pb-preview-fold">
              <summary>
                <IconChevronRight size={13} className="fold-caret" />
                Generated YAML &amp; CLI
              </summary>
              <div className="stack-sm">
                <div className="pb-cli-row">
                  <code className="mono pb-cli-code">{cliCommand}</code>
                  <CopyButton text={cliCommand} label="Copy" className="btn btn-sm" />
                </div>
                {displayYaml.trim() && (
                  <>
                    <div className="row-actions">
                      <span className="muted">YAML preview</span>
                      <span className="spacer" />
                      <CopyButton text={displayYaml} label="Copy YAML" className="btn btn-sm" />
                    </div>
                    <pre className="code pb-yaml-preview">{displayYaml}</pre>
                  </>
                )}
              </div>
            </details>
          )}
        </aside>
      </div>
    </div>
  );
}
