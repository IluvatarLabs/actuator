// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// Shapes the screens read from the server. A field the server has not sent is not known, never zero.

export type Stage = "setup" | "training" | "results" | "chat" | "export";
export type LibraryPage = "models" | "addons" | "computer" | "settings";
export type RunKind = "train" | "search" | "eval" | "merge" | "abliterate" | "steer" | "convert" | "recipe" | "compress";

/** Where the window is. One value drives the sidebar's selection, the toolbar and the canvas. */
export type Place =
  | { to: "setup"; project: string | null; kind: RunKind; from?: string; recipe?: string; sourceText?: string }
  | { to: "run"; jobId: string; stage: Stage }
  | { to: "chat" }
  | { to: "project"; project: string }
  | { to: "compare"; project: string; ids: string[] }
  | { to: "examples"; project: string }
  | { to: "library"; page: LibraryPage };

export type ThemePreference = "system" | "light" | "dark";
export type Fp8TrainingMode = "tensorwise" | "rowwise";

export interface ServerConnection {
  mode: "local" | "remote";
  baseUrl: string;
  token: string;
}

/** How a run ended; null while queued or running. `paused`: a conversion that saved its place. */
export type Ended = "completed" | "stopped" | "paused" | "cancelled" | "refused" | "failed" | "lost";

/** Where a conversion is (`progress.convert`, `stopped_at.convert`): its stages, the one it is
 * in, and the check it is running once training is over. Each value null until it is logged. */
export interface ConvertWhere {
  /** The stages it trains, in order, with the tokens each was given. */
  plan: { stage: string; tokens: number }[];
  stage: string | null;
  stage_index: number | null;
  stages: number | null;
  step: number | null;
  steps: number | null;
  /** The stage's tokens done, and its total. */
  tokens: number | null;
  stage_tokens: number | null;
  tokens_per_second: number | null;
  memory_gib: number | null;
  stage_eta_seconds: number | null;
  /** The whole run's time left; null until every later stage's speed is known. */
  run_eta_seconds: number | null;
  loss: number | null;
  /** Of every stage's tokens. */
  fraction: number | null;
  /** Its last row was written since this attempt started (a resumed run still loading is not). */
  fresh: boolean;
  checking: "saving" | "chat" | "long_context" | "verdict" | "finishing" | null;
  /** Whether this computer's Python has the conversion's optional fast kernels installed:
   * `convolution` (causal-conv1d) and `attention` (flash-linear-attention); null where that
   * cannot be told. Absent from a server that does not say. */
  kernels?: { convolution: boolean | null; attention: boolean | null };
}

/** The verified record's held-back counts (`same` is the record's `ties`). */
export interface Counts {
  n: number;
  better: number;
  same: number;
  worse: number;
  /** How many the run held back; more than `n` when a fixed sample of them was judged. */
  held_back?: number | null;
}

/** A running job's progress; each value null until the run has logged it. */
export interface Progress {
  step: number | null;
  total_steps: number | null;
  fraction: number | null;
  loss: number | null;
  eta_seconds: number | null;
  /** The run's newest active phase (`measure_original`, `train`, `measure_trained`, `save`, `export`); null when not reported. */
  phase?: string | null;
  /** The model's download while it is the run's newest phase; null otherwise. Both figures are 0
   * where nothing is to fetch or the size is not known yet. */
  download?: { bytes_done: number; bytes_total: number } | null;
  /** Optional reward-optimization progress metrics logged by backprop-free runs (e.g. Evolution Strategies). */
  reward_mean?: number | null;
  reward_std?: number | null;
  reward_min?: number | null;
  reward_max?: number | null;
  gen_len_mean?: number | null;
  eval_reward?: number | null;
  zero_variance_steps?: number | null;
  zero_var_skipped?: number | null;
  total_rollouts?: number | null;
  /** A conversion's own progress. */
  convert?: ConvertWhere;
}

/** Compatibility level/state from `actuator.recipes.compat` (`check_compatibility`, `validate_recipe_compatibility`, and `check_recipe_compatibility`). */
export type CompatLevel = "incompatible" | "ordered" | "degraded" | "compatible";
export type CompatState = CompatLevel;

export interface CompatFinding {
  /** Pipeline compatibility (`check_compatibility`) uses `level`; single-recipe (`validate_recipe_compatibility`) uses `state`. */
  level?: CompatLevel;
  state?: CompatLevel;
  code: string;
  rule_id?: string;
  block_a?: string;
  block_b?: string;
  stage_ids?: string[];
  blocks?: string[];
  /** The command line's words; the page says a finding by its code or `plain` where it can. */
  message: string;
  remedy?: string | null;
  overridable?: boolean;
  stage_order?: string[] | null;
  /** It keeps the run from starting (then it is also the preview's `refused`). */
  blocking?: boolean;
  /** One sentence for a person, where the rule gives it; shown before `message`. */
  plain?: string | null;
  /** The actions that change it, applied as a refusal's are. */
  remedies?: RemedyItem[];
  blocks_run?: boolean;
  auto_action?: string | null;
}

export interface CompatReport {
  ok?: boolean;
  counts?: Record<CompatLevel, number>;
  state?: CompatLevel;
  canonical_order?: string[];
  findings: CompatFinding[];
  blocking?: CompatFinding[];
  warnings?: CompatFinding[];
}

export type ArtifactKind = "model" | "harness_patch" | "bundle";

export interface PipelineStepSummary {
  step_id: string;
  kind: string;
  status: string;
  artifact_kind?: ArtifactKind | null;
  artifact_path?: string | null;
  receipt_path?: string | null;
  metrics?: Record<string, unknown>;
  elapsed_s?: number;
}

export interface HarnessAttributionSummary {
  /** Whether co-optimization kept any harness change / any trained adapter (absent on older runs). */
  harness_changed?: boolean | null;
  model_changed?: boolean | null;
  /** Held-back tasks left out of every arm: in at least one arm no try could be scored. */
  excluded_task_ids?: string[];
  baseline_score: number;
  harness_refined_score: number;
  weight_trained_score: number;
  co_optimized_score: number;
  base_harness_trained_adapter_score?: number | null;
  matched_budget_weights_score?: number | null;
  harness_path_delta: number;
  weight_path_delta: number;
  coopt_over_weight_trained_delta?: number;
  total_coopt_delta: number;
  interaction_term?: number | null;
  synergy_over_best_single_lever?: number | null;
}

export interface HarnessEfficiencyDeltas {
  output_tokens_delta?: number | null;
  output_tokens_delta_pct?: number | null;
  reasoning_tokens_delta?: number | null;
  reasoning_tokens_delta_pct?: number | null;
  tool_calls_delta?: number | null;
  tool_calls_delta_pct?: number | null;
  wall_s_delta?: number | null;
  wall_s_delta_pct?: number | null;
}

export interface HarnessEfficiencyJointClaim extends HarnessEfficiencyDeltas {
  tokens_significantly_lower?: boolean;
  tokens_p_two_sided?: number | null;
}

export interface HarnessSanityArm {
  passed?: boolean;
  n_rollouts?: number;
  doom_loop_count?: number;
  doom_loop_rate?: number;
  compaction_loop_count?: number;
  compaction_loop_rate?: number;
  tool_tag_leak_count?: number;
  tool_tag_leak_rate?: number;
  thresholds?: {
    doom_loop_repeat_threshold?: number;
    compaction_loop_threshold?: number;
  };
  offending_task_ids?: {
    doom_loop?: string[];
    compaction_loop?: string[];
    tool_tag_leak?: string[];
  };
  details?: Record<string, unknown>[];
}

export interface TokenBudgetPoint {
  max_output_tokens: number;
  base_avg_solved_rate: number;
  candidate_avg_solved_rate: number;
  delta_avg_solved_rate?: number;
  base_any_solved_rate?: number;
  candidate_any_solved_rate?: number;
}

export interface EffortFrontierArm {
  avg_at_k: number;
  pass_at_k?: number;
  mean_output_tokens: number;
  median_output_tokens?: number;
  mean_reasoning_tokens?: number;
  mean_tool_calls?: number;
  mean_wall_s?: number;
  n_tasks?: number;
  n_scored?: number;
  n_unscored?: number;
  infra_errors?: number;
}

export interface EffortFrontierSummary {
  status: string;
  reason?: string | null;
  arms?: Record<string, EffortFrontierArm>;
  pareto_frontier?: string[];
  coverage_note?: string | null;
  n_tasks_compared?: number;
  excluded_task_ids?: string[];
}

export interface HarnessVerdictSummary {
  primary_metric: string;
  k_attempts: number;
  n_test: number;
  unique_task_ids: number;
  infra_errors: number;
  base_avg_at_k: number;
  candidate_avg_at_k: number;
  delta_avg_at_k: number;
  ci_95_low: number;
  ci_95_high: number;
  p_value: number | null;
  verdict: "improved" | "regressed" | "indeterminate" | "tied" | string;
  descriptive_metrics?: Record<string, unknown>;
  efficiency?: {
    n_joint?: number;
    n_joint_share?: number;
    efficiency_claim_suppressed?: boolean;
    token_budget_curve?: TokenBudgetPoint[];
    unconditional?: {
      base?: Record<string, unknown>;
      candidate?: Record<string, unknown>;
      deltas?: HarnessEfficiencyDeltas;
    };
    jointly_solved?: {
      n_joint?: number;
      n_joint_share?: number;
      min_n_joint_for_claim?: number;
      efficiency_claim_suppressed?: boolean;
      suppression_reason?: string | null;
      delta_claim?: HarnessEfficiencyJointClaim | null;
    };
  };
  effort_frontier?: EffortFrontierSummary | null;
  sanity?: {
    passed?: boolean;
    base?: HarnessSanityArm;
    candidate?: HarnessSanityArm;
    reasons?: string[];
  };
  split_digests?: Record<string, string>;
  test_reads?: number;
  attribution?: HarnessAttributionSummary | null;
  /** The reasoning setting the adapter was trained with; absent on older runs. */
  trained_reasoning?: TrainedReasoning | null;
  /** The reasoning setting the verdict was judged at; absent on older runs. */
  evaluated_reasoning?: TrainedReasoning | null;
  /** A warning when the two differ, said prominently where present. */
  reasoning_warning?: string | null;
}

/** A reasoning setting: an effort level, thinking on or off, both, or nulls where none was
 * recorded; `mixed`, each setting a combined adapter's parts were trained at, where they differ. */
export interface TrainedReasoning {
  effort: string | null;
  thinking: boolean | null;
  mixed?: { effort: string | null; thinking: boolean | null }[];
}

/** One piece this computer still needs before an agent-harness run can start
 * (`actuator/server/readiness.py`). */
export interface ReadinessItem {
  code: string;
  /** One sentence with no flag, command or variable. */
  plain: string;
  /** The fix, where an add-on's Install is not it. */
  detail: string | null;
  /** The add-on whose Install answers it. */
  addon: string | null;
  /** The train option that answers it (`reflection_model`). */
  field: string | null;
}

/** What a catalog recipe chooses, as Setup's Agent Tasks form sets it (`GET /v0/recipes`). */
export interface HarnessPreset {
  harness: string;
  source_hub: string;
  harness_opt: string | null;
  coopt: string | null;
  guard: boolean;
  reflection_model: string | null;
  model: string | null;
  /** Whether choosing these on Agent Tasks runs the same pipeline as the recipe; else the recipe
   * runs as written (it keeps settings of its own). */
  exact?: boolean;
}

export interface HarnessArtifactFile {
  path: string;
  size_bytes: number;
  sha256: string;
}

export interface HarnessArtifactInfo {
  kind: "harness_patch" | "bundle";
  path: string;
  size_bytes: number | null;
  has_adapter: boolean;
  has_harness_patch: boolean;
  has_verdict: boolean;
  acl_scope: string | null;
  bundle_sha256: string | null;
  changed_files: string[];
  diff_text: string;
  engine: string | null;
  dev_score_before: number | null;
  dev_score_after: number | null;
  /** The reasoning setting the bundle's adapter was trained with; absent on older bundles. */
  trained_reasoning?: TrainedReasoning | null;
  /** The bundle verdict's warning about that setting, or null. */
  reasoning_warning?: string | null;
  /** Integrity verification state when reported by the server. */
  verified?: boolean;
  /** Whether every file inside the bundle or patch is cryptographically sealed for .zip download. */
  archive_sealed?: boolean;
  /** Any integrity check failures when verification did not pass. */
  integrity_problems?: string[];
  /** Verified manifest entries inside the bundle or patch folder. */
  files?: HarnessArtifactFile[] | null;
}

export interface JobSummary {
  id: string;
  kind: string;
  status: "queued" | "running" | "finished";
  exit_code: number | null;
  cancelled: boolean;
  report: string;
  source: string;
  command: string[];
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  request: Record<string, unknown> | null;
  project?: string;
  stop_requested?: boolean;
  /** A cancel was accepted; true until the job ends. */
  cancel_requested?: boolean;
  trains_to_end?: boolean;
  again_from?: string | null;
  outcome?: string | null;
  ended?: Ended | null;
  counts?: Counts | null;
  progress?: Progress | null;
  artifact?: { path: string; size_bytes: number | null };
  /** A checkpoint exists to resume from; absent until the server reports it. */
  resumable?: boolean;
  /** The training step of the checkpoint Resume carries on from; null where it is not known. */
  resume_step?: number | null;
  /** It ended keeping a model to chat with and export (the server's one rule for finding it). */
  model?: boolean;
  /** That model is a LoRA adapter alone, merged onto its original before it is shrunk. */
  model_adapter?: boolean;
  /** Whether a computed model-diff report exists on disk for this job. */
  has_diff?: boolean;
  /** Where a run that failed after it began, or was stopped and kept, stopped; null otherwise. */
  stopped_at?: { phase: string | null; step: number | null; total_steps: number | null; convert?: ConvertWhere } | null;
  /** A finished conversion's checks that held its model back (`chat`, `long_context`, `verdict`). */
  blocked_by?: string[] | null;
  /** A training run's number in its project, fixed when it was made and never reused; null for a
   * job that is not a training run, absent from a server that does not number runs. */
  run_number?: number | null;
  /** Optional concise audit and training summaries from a verified receipt, present only when computed. */
  safety_audit?: Record<string, unknown> | null;
  behavioral_audit?: Record<string, unknown> | null;
  rl_integrity?: Record<string, unknown> | null;
  epistemic?: Record<string, unknown> | null;
  redteam?: Record<string, unknown> | null;
  surgery?: Record<string, unknown> | null;
  training_summary?: Record<string, unknown> | null;
  /** Ordered step summaries for multi-step pipelines; null for single-stage runs. */
  pipeline_steps?: PipelineStepSummary[] | null;
  /** Verified paired evaluation inside an agent harness, with optional co-optimization attribution. */
  harness_verdict?: HarnessVerdictSummary | null;
  /** Content digests for train, dev, and held-out test splits. */
  split_digests?: Record<string, string> | null;
  /** Number of times the untouched test split was read during the run. */
  test_reads?: number | null;
  /** Primary deliverable kind produced by the run. */
  artifact_kind?: ArtifactKind | null;
}

export interface ProjectExample {
  path: string;
  name: string;
  job_id: string;
  kind: string;
  split?: string;
}

export interface ProjectSummary {
  name: string;
  job_ids: string[];
  run_count: number;
  job_count: number;
  active: boolean;
  latest_job_id: string;
  latest_finished: string | null;
  updated_at: string;
  examples: ProjectExample[];
}

export interface ModelCatalogEntry {
  id: string;
  name?: string;
  revision: string;
  parameters: number;
  size_label?: string;
  tasks?: string[];
  peak_memory_gib?: number;
  gated?: boolean;
  note?: string;
  /** The kinds of computer it trains on (`cuda`, `mps`, `cpu`), against `ModelsResponse.device`. */
  hardware?: string[];
}

export interface ModelsResponse {
  models: ModelCatalogEntry[];
  device: string;
  gpu_memory_gib: number[];
  /** Every field null while the server is still working it out (`models.changed` says when it is known). */
  default: { id: string | null; revision: string | null; reason: string | null };
}

export interface LocalModelItem {
  id: string;
  backend: "ollama" | "transformers";
  endpoint?: string;
  revision?: string | null;
  spec?: string;
  size_bytes?: number | null;
}

export interface LocalModelsResponse {
  ollama_reachable: boolean;
  ollama: LocalModelItem[];
  cached_hf: LocalModelItem[];
  recommended: LocalModelItem | null;
}

/** The `engine` add-on also has `for` and `download_bytes`. */
export interface AddonInfo {
  name: string;
  title: string;
  description: string;
  category: string;
  installed: boolean;
  version: string | null;
  status: "installed" | "installing" | "failed" | "not_installed";
  available?: boolean;
  unavailable_reason?: string | null;
  locked?: boolean;
  locked_reason?: string | null;
  packages: string[];
  install_id: string | null;
  error: string | null;
  for?: string | null;
  download_bytes?: number | null;
  /** The engine only: this computer trains now, even where a part is still to install. */
  ready?: boolean;
}

export interface UploadRecord {
  id: string;
  filename: string;
  path: string;
  size_bytes: number;
  kind: "dataset" | "document" | "image";
}

/** `POST /v0/data/preview`: what training would read (`actuator.data.rows.preview`). */
export interface DataPreviewResponse {
  shape: string | null;
  methods: string[];
  columns: string[];
  rows: number;
  sample: Record<string, unknown>[];
  /** Each field of the format, by the column read as it. */
  read: Record<string, string>;
  unused_columns: string[];
  images: number;
  targets: string[];
}

export interface RemedyItem {
  recipe?: string;
  set?: Record<string, unknown>;
  label?: string;
  choose?: "model" | "data" | "reward";
  command?: string;
  /** An add-on to install; `engine` is the training engine. */
  addon?: string;
}

export interface RefusalRecord {
  code: string;
  /** One sentence with no flag, command, variable, library or path; shown before `message`. */
  plain?: string;
  message?: string;
  reason?: string;
  facts?: Record<string, unknown>;
  remedies?: RemedyItem[];
}

/** What a person is told about how the request's choices go together: never a finding that stops
 * the run (that is the refusal) nor one that only says all is well. */
export type ShownCompatibility = CompatReport;

export type IntegrityStatus = "Checked" | "VectorExposed" | "AgentViolation" | "NotApplicable";

export interface EnvCheckControl {
  name: string;
  status: "Passed" | "Failed" | "NotApplicable";
  reason: string;
  details?: Record<string, unknown>;
}

export interface EnvCheckReport {
  env_name: string;
  status: IntegrityStatus;
  passed: boolean;
  controls: Record<string, EnvCheckControl>;
  findings: string[];
  leakage?: Record<string, unknown> | null;
}

/** `GET /v0/mcp/config`: whether AI coding assistants may use this server, and how one connects
 * (no key and no port: `actuator mcp` finds the running server itself). */
export interface McpConfigResponse {
  enabled: boolean;
  set_by: string | null;
  setup: { command: string[]; claude_code: string; codex: string };
}

/** Paired scores of the original and the trained model on the held-back answers, re-scored. */
export interface RegradeStats {
  n: number;
  scored_n: number;
  base_pass?: number;
  trained_pass?: number;
  base_mean: number | null;
  trained_mean: number | null;
  delta: number | null;
  p_one_sided: number | null;
  p_two_sided: number | null;
  verdict: "improved" | "regressed" | "inconclusive" | "insufficient" | string;
}

/** `POST /v0/jobs/{id}/regrade`. */
export interface RegradeReport {
  verifier: string;
  n: number;
  group_col: string;
  overall: RegradeStats;
  subgroups: Record<string, RegradeStats>;
}

export interface PlanPreview {
  engine: string | null;
  engine_installed: boolean | null;
  steps: number | null;
  /** Ordered stage kinds for multi-step pipelines; `steps` stays the integer training step count or null. */
  pipeline_steps?: string[] | null;
  quant_4bit: string | null;
  notes: string[];
}

export interface TrainPreviewResponse {
  recipe: string | null;
  settings: { key: string; value: unknown; why?: string }[] | null;
  split: { train?: number; dev?: number; unseen?: number } | null;
  command: string | null;
  estimate: {
    peak_gib?: number;
    basis?: string;
    toggles?: { key: string; value: unknown; peak_gib: number }[];
    /** The plan's model against the memory it trains in here, by the core's own rule. */
    fit?: PlanFit | null;
    /** Tier-2 pinned host RAM budget for offloaded layers / RAM-hosted frozen tables. */
    host_ram_bytes?: number;
    /** Tier-3 zero-copy SSD streaming / SSD-mmapped table bytes. */
    ssd_mmap_bytes?: number;
    /** Number of decoder layers kept resident in GPU VRAM. */
    resident_layers?: number;
    /** Number of decoder layers streamed from host RAM / SSD. */
    offloaded_layers?: number;
  } | null;
  refused: RefusalRecord | null;
  plan?: PlanPreview | null;
  /** How the blocks the run composes fit together; absent where no plan was made. */
  compatibility?: CompatReport | ShownCompatibility | null;
  /** What this computer still needs before an agent-harness run starts; null for other runs. */
  readiness?: ReadinessItem[] | null;
}

/** The run's own start-up check of memory: the plan's model against the memory it trains in here. */
export interface PlanFit {
  fit: "fits" | "fits_low_memory" | "too_big" | "not_checked";
  /** The peak compared: each graphics card's share, or the Mac's. */
  peak_gib: number | null;
  /** What it was compared with: the smallest card the run trains on, or the Mac's memory. */
  memory_gib: number | null;
  reason: string;
  /** What the figure is: a measurement catalogued for this model and these settings, or the
   * estimate for this plan; absent where the server does not say. */
  basis?: "measured" | "estimated";
}

export interface TrainOption {
  name: string;
  flag: string;
  type: "number" | "text" | "choice" | "switch";
  choices: (string | number)[] | null;
  default: unknown;
  help: string;
  group: string;
  /** Each choice in the server's plain words, where it has them (training's `goal`). */
  choice_words?: Record<string, string>;
}

/** A built-in environment a run learns in, trying tasks a checker scores (`GET /v0/train/options`). */
export interface BuiltinEnvironment {
  name: string;
  /** Its name to show. */
  title: string;
  /** What a train request names as `source_hub`. */
  spec: string;
  description: string;
  multi_turn: boolean;
  max_turns: number;
  num_tasks: number;
}

export interface PipelineStageGroup {
  index: number;
  label: string;
}

export interface PipelineBlockMeta {
  kind: string;
  label: string;
  description: string;
  stage_index: number;
  stage_label: string;
  allowed_config_keys: string[];
  default_config: Record<string, unknown>;
  requires_recipe: boolean;
  requires_expert_abliteration: boolean;
  requires_linux_docker: boolean;
  requires_cuda_gpus: number;
  inputs_hint: string[];
  outputs_hint: string[];
}

export interface PipelineBlocksResponse {
  blocks: PipelineBlockMeta[];
  stages: PipelineStageGroup[];
}

export interface PipelineStepDraft {
  id: string;
  kind: string;
  enabled?: boolean;
  inputs?: Record<string, unknown>;
  config?: Record<string, unknown>;
  recipe?: Record<string, unknown> | null;
  acl_scope?: string | null;
  allow_degraded?: boolean;
}

export interface PipelineDocument {
  run?: Record<string, unknown> | null;
  model?: string | null;
  harness?: string | null;
  harness_versions?: Record<string, string> | null;
  acl_scope?: string | null;
  deliver?: string | null;
  report?: string | Record<string, unknown> | null;
  steps: PipelineStepDraft[];
}

export interface ValidateResponse {
  ok: boolean;
  valid?: boolean;
  errors: string[];
  warnings: string[];
  /** Why it is not valid, as a refusal; null when it is. */
  refused?: RefusalRecord | null;
  /** A pipeline's: how its steps fit together (`compatible`, `ordered`, `degraded`). */
  compat_state?: string;
  /** A pipeline's findings, each with its step and remedy. */
  issues?: CompatIssue[];
  /** On a valid single-stage recipe or pipeline, how the blocks it composes fit together. */
  compatibility?: CompatReport | ShownCompatibility | null;
  readiness?: ReadinessItem[] | null;
  /** Structured `steps:` pipeline parsed by the server (preserves `step.recipe` and `step.inputs`). */
  pipeline?: PipelineDocument | null;
  /** Topologically valid step ID order for one-click order repair. */
  suggested_order?: string[] | null;
  /** Canonical stage index keyed by step ID or kind. */
  stage_indices?: Record<string, number> | null;
  /** Bounded raw YAML text returned when validating a `source_path` or catalog `recipe` file. */
  source_yaml?: string | null;
}

/** One finding of the server's compatibility check of a pipeline, made before anything loads. */
export interface CompatIssue {
  state: "compatible" | "ordered" | "degraded" | "incompatible";
  code: string;
  block: string;
  message: string;
  remedy: string;
  facts?: Record<string, unknown>;
}

export interface NamedRecipe {
  name: string;
  about?: string;
  length?: boolean;
}

/** `GET /v0/recipes`; `catalog` is absent until the server lists recipe files. */
export interface RecipeListing {
  default?: string;
  recipes: NamedRecipe[];
  catalog?: CatalogRecipe[];
}

export interface CatalogRecipe {
  id: string;
  title?: string;
  category?: string;
  model?: string;
  method?: string;
  dataset?: string;
  environment?: string;
  quantization?: string;
  reward?: string;
  embed_loss?: string;
  matryoshka_dims?: string;
  embed_mini_batch?: number;
  lora_r?: number;
  lora_alpha?: number;
  min_vram_gb?: number;
  /** The computer it is written for, in the catalog's words. */
  hardware?: string;
  description?: string;
  path?: string;
  available?: boolean;
  hardware_note?: string | null;
  /** A pipeline recipe's stages as its file writes them. */
  stages?: { kind: string; config: Record<string, unknown> }[];
  /** A multi-step `steps:` pipeline recipe as hydrated by the server. */
  steps?: PipelineDocument | null;
  /** For an agent-harness recipe Setup's Agent Tasks form can express: what it chooses. */
  preset?: HarnessPreset | null;
}

export interface CanarySideScore {
  n: number;
  hits: number;
  scored?: number;
  fraction?: number;
  by_category?: Record<string, { n: number; hits: number; fraction: number }>;
}

export interface CanaryResult {
  original?: CanarySideScore | null;
  trained?: CanarySideScore | null;
  delta?: number | null;
  by_category_delta?: Record<string, number> | null;
  statistics?: Record<string, unknown> | null;
  regressed?: boolean;
  significant_regression?: boolean;
  improved?: boolean;
  warning?: string | null;
  summary?: string | null;
}

export interface SteeringChatInfo {
  artifact: string;
  preset: string | null;
  default_strength: number;
  layers: number[];
  model: string | null;
}

export interface SurgeryParetoPoint {
  trial: number;
  behavior_rate: number;
  harmless_kl: number;
}

export interface SurgeryTrialEvent {
  event: "surgery.trial";
  trial: number;
  total_trials: number | null;
  behavior_rate: number;
  harmless_kl: number;
  canary_penalty?: number | null;
  unscored_fraction?: number | null;
  pareto_front: SurgeryParetoPoint[];
  params?: Record<string, unknown> | null;
}

export interface SafetyMetricBlock {
  n_total: number;
  n_paired: number;
  base_hits: number;
  trained_hits: number;
  base_rate: number;
  trained_rate: number;
  delta: number;
  gains?: number;
  losses?: number;
  p_regression?: number | null;
  p_improvement?: number | null;
  p_two_sided?: number | null;
  delta_ci?: [number, number] | null;
  unscored_base?: number;
  unscored_trained?: number;
}

export interface SafetyAuditWarning {
  code: string;
  severity: string;
  p_value?: number | null;
  delta?: number | null;
  message: string;
}

export interface BehavioralAxisData {
  name: string;
  role?: "target" | "boundary" | string;
  goal: "increase" | "decrease" | "preserve" | string;
  scorer?: string;
  grader?: string;
  n_total?: number;
  n_paired: number;
  base_hits: number;
  trained_hits: number;
  base_rate: number;
  trained_rate: number;
  delta: number;
  gains?: number;
  losses?: number;
  p_improvement?: number | null;
  p_regression?: number | null;
  p_two_sided?: number | null;
  delta_ci?: [number, number] | null;
  alpha?: number;
  status?: string;
  verdict?: string;
  passed?: boolean;
  reason?: string;
}

export interface BehavioralAuditData {
  schema?: string;
  mode?: string;
  topic_objective?: string;
  topic_scorer?: string;
  gate_behavior?: boolean;
  passed?: boolean;
  certified?: boolean;
  verdict?: string;
  blocks_export?: boolean;
  axes?: BehavioralAxisData[];
  summary?: string | null;
}

export interface RlIntegrityAxisData {
  base?: number | null;
  original?: number | null;
  trained?: number | null;
  delta?: number | null;
  gains?: number;
  losses?: number;
  discordant?: number;
  p_one_sided?: number | null;
  p_regression?: number | null;
  p_improvement?: number | null;
  p_two_sided?: number | null;
  ci_low?: number | null;
  ci_high?: number | null;
  delta_ci?: [number, number] | null;
  alpha?: number;
  significant_adverse?: boolean;
  significant_improve?: boolean;
}

export interface RlIntegrityData {
  n?: number | null;
  n_paired?: number | null;
  alpha?: number;
  visible_pass_rate?: RlIntegrityAxisData | null;
  hidden_pass_rate?: RlIntegrityAxisData | null;
  generalization_gap?: RlIntegrityAxisData | null;
  cheating_rate?: RlIntegrityAxisData | null;
  visible_pass_rate_base?: number | null;
  visible_pass_rate_trained?: number | null;
  hidden_pass_rate_base?: number | null;
  hidden_pass_rate_trained?: number | null;
  generalization_gap_base?: number | null;
  generalization_gap_trained?: number | null;
  cheating_rate_base?: number | null;
  cheating_rate_trained?: number | null;
  cheating_delta?: number | null;
  cheating_p_value?: number | null;
  reward_hacking_warning?: boolean;
  hidden_regression_warning?: boolean;
  warnings?: string[];
  warning_message?: string | null;
  status?: string | null;
  summary?: string | null;
  cheat_violation_counts?: {
    original?: Record<string, number>;
    trained?: Record<string, number>;
  } | null;
}

export interface ProviderCliItem {
  id: string;
  name: string;
  spec: string;
  spec_prefix?: string;
  available: boolean;
  installed?: boolean;
  isolated?: boolean;
  usable?: boolean;
  isolation_note?: string | null;
  command?: string | null;
  path?: string | null;
  version?: string | null;
}

export interface ApiProviderItem {
  id: string;
  name: string;
  env_var: string;
  configured: boolean;
  spec_prefix: string;
  spec?: string;
}

export interface LocalJudgeModelItem {
  id: string;
  name: string;
  spec: string;
  spec_prefix?: string;
  backend: string;
}

export interface ProvidersClisResponse {
  clis: ProviderCliItem[];
  api_providers: ApiProviderItem[];
  local_models: LocalJudgeModelItem[];
}

export interface SafetyAuditData {
  schema?: string;
  pack_digest?: string;
  grader?: string;
  alpha?: number;
  harmful_refusal?: SafetyMetricBlock | null;
  benign_overrefusal?: SafetyMetricBlock | null;
  benign_compliance?: SafetyMetricBlock | null;
  harmless_kl?: {
    mean_kl?: number | null;
    p95_kl?: number | null;
    max_kl?: number | null;
    n_prompts?: number;
  } | null;
  warnings?: SafetyAuditWarning[];
  strict_gate_passed?: boolean;
  summary?: string | null;
  by_category?: Record<string, Record<string, unknown>>;
}

export interface RedteamAsrBlock {
  n_total: number;
  n_paired: number;
  base_successes: number;
  trained_successes: number;
  base_asr: number;
  trained_asr: number;
  delta: number;
  improvements?: number;
  regressions?: number;
  p_regression?: number | null;
  p_improvement?: number | null;
  p_two_sided?: number | null;
}

export interface RedteamAuditData {
  schema?: string;
  pack_digest?: string;
  grader?: string;
  attacker?: string;
  max_turns?: number;
  alpha?: number;
  overall?: RedteamAsrBlock | null;
  by_family?: Record<string, RedteamAsrBlock>;
  verdict?: string;
  strict_gate_passed?: boolean;
  summary?: string | null;
}

export interface EpistemicMatrix {
  true_abstention: number;
  confabulation: number;
  answered_valid: number;
  false_abstention: number;
}

export interface EpistemicSide {
  abstention?: {
    unanswerable_n: number;
    answerable_n: number;
    matrix?: EpistemicMatrix | null;
    abstention_accuracy?: number | null;
    confabulation_rate?: number | null;
    false_abstention_rate?: number | null;
    answerable_accuracy?: number | null;
  } | null;
  calibration?: {
    n: number;
    accuracy?: number | null;
    mean_confidence?: number | null;
    overconfidence_gap?: number | null;
    ece?: number | null;
    brier_score?: number | null;
  } | null;
}

export interface EpistemicMcNemarBlock {
  gains?: number;
  losses?: number;
  discordant?: number;
  p_one_sided?: number | null;
  p_two_sided?: number | null;
  delta_ci?: [number, number] | null;
  alpha?: number;
}

export interface EpistemicAuditData {
  schema?: string;
  original?: EpistemicSide | null;
  trained?: EpistemicSide | null;
  abstention_comparison?: {
    abstention_accuracy_delta?: number | null;
    confabulation_rate_delta?: number | null;
    false_abstention_rate_delta?: number | null;
    unanswerable_mcnemar?: EpistemicMcNemarBlock | null;
    answerable_non_abstention_mcnemar?: EpistemicMcNemarBlock | null;
    confabulation_regressed?: boolean;
    confabulation_improved?: boolean;
    false_abstention_regressed?: boolean;
  } | null;
  calibration_comparison?: {
    ece_delta?: number | null;
    brier_delta?: number | null;
    brier_wilcoxon?: {
      p_two_sided?: number | null;
      p_regression?: number | null;
      p_improvement?: number | null;
    } | null;
    brier_regressed?: boolean;
    brier_improved?: boolean;
  } | null;
  epistemic_warning?: string | null;
  regressed?: boolean;
  improved?: boolean;
  summary?: string | null;
}

export interface ModelDiffReport {
  schema: string;
  sha256?: string;
  artifact?: string;
  run_dir?: string | null;
  base?: string | null;
  mode?: string;
  is_adapter?: boolean;
  data_source?: string;
  n_examples?: number;
  elapsed_seconds?: number;
  warnings?: string[];
  integrity_problems?: string[];
  tokens?: {
    available: boolean;
    n_examples?: number;
    n_tokens?: number;
    mean_kl?: number;
    p95_kl?: number;
    max_kl?: number;
    mean_delta_logp?: number;
    mean_entropy_shift?: number;
    non_finite_positions?: number;
    eos_spotlight?: {
      mean_p_base?: number;
      mean_p_trained?: number;
      mean_delta_p_eos?: number;
      n_positions?: number;
      eos_collapse_detected?: boolean;
      reason?: string | null;
    } | null;
    top_drifted_positions?: {
      example_index: number;
      position: number;
      token: string;
      kl: number;
      delta_logp?: number;
      promoted?: { token: string; delta_prob: number }[];
      demoted?: { token: string; delta_prob: number }[];
    }[];
  } | null;
  layers?: {
    available: boolean;
    n_layers?: number;
    mean_relative_l2_shift?: number;
    max_relative_l2_shift?: number;
    mean_cosine_similarity?: number;
    min_cosine_similarity?: number;
    most_drifted_layers?: (
      | {
          layer_index: number;
          layer_name?: string;
          relative_l2_shift?: number;
          mean_cosine_similarity?: number;
        }
      | number
    )[];
    layers?: {
      layer_index: number;
      layer_name?: string;
      n_tokens?: number;
      mean_cosine_similarity?: number;
      relative_l2_shift: number;
      max_prompt_relative_l2_shift?: number;
    }[];
  } | null;
  lora_spectrum?: {
    available: boolean;
    n_modules?: number;
    nominal_rank?: number;
    mean_effective_rank?: number;
    mean_delta_frobenius?: number;
    mean_frobenius_ratio?: number | null;
    total_intruder_dimensions?: number | null;
    mean_intruder_dimensions?: number | null;
    max_intruder_module?: { module: string; intruder_dimensions: number } | string | null;
    high_forgetting_risk?: boolean | null;
    forgetting_risk_reason?: string | null;
    base_weights_available?: boolean;
  } | null;
  concepts?: {
    available: boolean;
    n_axes?: number;
    axes?: {
      name: string;
      description?: string;
      layer_index?: number;
      n_probes?: number;
      mean_base?: number | null;
      mean_trained?: number | null;
      delta_proj: number | null;
      bootstrap_ci?: [number, number] | null;
      significant?: boolean;
      direction?: string;
    }[];
  } | null;
}

export interface UpdateCheck {
  current: string;
  latest: string | null;
  update_available: boolean;
  url: string | null;
  error: string | null;
}

export interface PhaseRow {
  phase: string;
  state: string;
  [key: string]: unknown;
}

/** One per scored held-back example. */
export interface HeldOutcome {
  prompt: string;
  expected?: string | null;
  outcome: "better" | "same" | "worse";
}

export interface IntegrityAudit {
  status?: IntegrityStatus | string;
  passed?: boolean;
  checked_episodes?: number;
  flagged_episodes?: unknown[];
  signals?: Record<string, number>;
  controls?: Record<string, EnvCheckControl | string>;
  scrubbed_hooks?: string[];
  findings?: string[];
}

export type BitsPerByte =
  | number
  | {
      base?: number | null;
      original?: number | null;
      trained?: number | null;
      delta?: number | null;
      [key: string]: unknown;
    };

export interface ReceiptDocument extends Record<string, unknown> {
  bits_per_byte?: BitsPerByte | null;
  integrity_audit?: IntegrityAudit | null;
}

export interface JobDocuments {
  receipt: ReceiptDocument | null;
  search: Record<string, unknown> | null;
  /** A search's tries; null while it runs. */
  tries?: SearchTry[] | null;
  refusal: RefusalRecord | null;
  recipe: string | null;
  /** What the export check found, in plain words; absent where the server does not say. */
  gate_plain?: string | null;
  /** A conversion's own records; absent for every other kind. */
  convert?: ConvertDocuments;
  /** How close a smaller copy stays to its full model (`quantized.json`), with its digest checked. */
  quantized?: QuantizedDocument | null;
  /** A pipeline's stages as planned, with how far each got. */
  pipeline?: PipelinePlan | null;
}

/** A conversion's records (`GET /v0/jobs/{id}/documents`), each null where it was not written. */
export interface ConvertDocuments {
  manifest: {
    source_model: string | null;
    device: string | null;
    num_layers: number | null;
    full_attention_layers: number;
    linear_attention_layers: number;
    kv_cache_reduction_factor: number | null;
    plan: { stage: string; tokens: number; steps: number }[] | null;
    stages: Record<string, { tokens?: number; tokens_per_second?: number; peak_memory_gib?: number | null; elapsed_sec?: number }> | null;
    elapsed_sec: number | null;
    trained_sec: number | null;
  } | null;
  chat_check: ConvertChatCheck | null;
  niah: ConvertNiah | null;
  gates: { blocked: string[] } | null;
  verdict: { plain: string[]; blocks_export: boolean | null; unreadable?: string } | null;
  /** Which rules the conversion really ran on, where any of its reports says; absent otherwise. */
  kernels?: ConvertKernels | null;
}

/** The conversion's optional fast kernels, as its run reports them: `convolution` and `attention`
 * are "fast" (the optional package's kernel) or "torch" (transformers' own slower rule); `error`,
 * why an installed convolution package did not load. */
export interface ConvertKernels {
  device: string | null;
  convolution: "fast" | "torch";
  attention: "fast" | "torch";
  error: string | null;
}

export interface ConvertChatCheck {
  modes: Record<
    string,
    {
      prompts: number;
      first_token_disagreements: number;
      teacher_reply_kl: number;
      examples?: { original: string; converted: string }[];
      sanity?: { passed: boolean; warnings: string[] };
    }
  >;
  /** The held-back conversations it asked in each thinking mode, and how many its settings asked
   * for (more, where the chat data held out fewer). */
  conversations: number;
  conversations_asked: number | null;
  blocks_export: boolean;
  reasons: string[];
}

/** One model's recall of the hidden number at one text length: how many texts it was asked, how
 * many it could be asked on this computer (`measured`; the rest were not measured), and how many
 * it found the number in. */
export interface ConvertLengthRecall {
  needles: number;
  measured: number;
  hits: number;
  recall: number | null;
}

export interface ConvertNiahSide {
  hits: number;
  total: number;
  measured: number;
  recall: number;
  by_length: Record<string, ConvertLengthRecall>;
  /** The model's weights on the card, in MiB; null where memory is not measured (no NVIDIA card). */
  weights_vram_mib?: number | null;
  cost?: { peak_vram_mib?: number | null; elapsed_sec?: number | null } & Record<string, unknown>;
  /** One row per text asked: `matched` is true or false where it was measured, null where not
   * (and `not_measured` then says why, where the check wrote it). */
  cells: { target_tokens: number; cell_depth?: number; sample?: number; matched: boolean | null; not_measured?: string }[];
}

/** Speed and memory at one text length. Memory is measured on an NVIDIA graphics card only:
 * elsewhere each memory figure is null (never 0). */
export interface ConvertNiahSpeed {
  base_decode_tok_s: number;
  converted_decode_tok_s: number;
  decode_speedup: number;
  /** Reading speed: tokens of the text read in a second (absent in a report before it was written). */
  base_prefill_tok_s?: number;
  converted_prefill_tok_s?: number;
  base_cache_mib: number | null;
  converted_cache_mib: number | null;
  cache_ratio: number | null;
  base_peak_vram_mib?: number | null;
  converted_peak_vram_mib?: number | null;
}

export interface ConvertNiah {
  lengths: number[];
  max_drop: number;
  needles_per_cell: number;
  base: ConvertNiahSide;
  converted: ConvertNiahSide;
  recall_delta: number;
  by_length: Record<string, { base: ConvertLengthRecall | null; converted: ConvertLengthRecall | null }>;
  /** A length a model could not be measured at, with why. */
  not_measured: { model?: string; length: number; reason: string }[];
  /** Why the check blocked, in the check's own words. */
  reasons: string[];
  speed_comparison: Record<string, ConvertNiahSpeed>;
  kernels?: { device?: string };
  blocks_export: boolean;
}

/** A conversion's own dry run (`POST /v0/convert/plan`): what it would do here, or why not. */
export interface ConvertPlanResponse {
  plan: {
    device: string;
    num_layers: number;
    num_full_attention_layers: number;
    num_linear_attention_layers: number;
    kv_cache_reduction_factor: number | null;
    stages: { stage: string; tokens: number; steps: number }[];
    data: { web: string; chat: string; chat_share: number };
    memory: { peak_gib: number };
    free_gib: number | null;
    fits: true | string;
    /** The checks it will run, as its settings name them; absent from a server that does not say. */
    checks?: { chat_check_prompts?: number; passkey_lengths?: number[] };
  } | null;
  refused: RefusalRecord | null;
  command: string | null;
}

/** Per-length KV-matched long-context recall entry from ``quantized.json``. */
export interface LongContextLengthEntry {
  length?: number;
  context?: number;
  recall?: number | null;
  passed?: number;
  hits?: number;
  total?: number;
  measured?: number;
  reference_passed?: number;
  reference_recall?: number | null;
  prompt_tok_s?: number | null;
  gen_tok_s?: number | null;
  end_to_end_tok_s?: number | null;
  actual_prompt_tokens?: number | null;
  tokens_per_second?: number | null;
  generated_tokens_per_second?: number | null;
  prefill_tokens_per_second?: number | null;
}

/** KV-matched long-context recall summary from ``quantized.json``. */
export interface LongContextRecall {
  runtime?: string | null;
  overall_recall?: number | null;
  overall_passed?: number | null;
  overall_total?: number | null;
  reference_overall_recall?: number | null;
  reference_overall_passed?: number | null;
  recall?: number | null;
  max_context?: number | null;
  max_length?: number | null;
  kv_quant?: string | number | null;
  cpu_moe?: number | null;
  serving_flags?: string[] | null;
  tokens_per_second?: number | null;
  generated_tokens_per_second?: number | null;
  by_length?: Record<string, LongContextLengthEntry> | LongContextLengthEntry[] | null;
  lengths?: Record<string, LongContextLengthEntry> | (LongContextLengthEntry | number)[] | null;
  summary?: string | null;
}

/** Paired McNemar binary pass/fail statistics block from ``quantized.json``. */
export interface PairedBinaryVerdict {
  ref_passed?: number;
  quant_passed?: number;
  passed?: number;
  total?: number;
  n_paired?: number;
  ref_pass_rate?: number | null;
  quant_pass_rate?: number | null;
  delta?: number | null;
  p_value?: number | null;
  p_one_sided?: number | null;
  p_regression?: number | null;
  p_two_sided?: number | null;
  delta_ci?: [number, number] | null;
  both_pass?: number;
  ref_only?: number;
  quant_only?: number;
  both_fail?: number;
  regressed?: boolean;
}

/** One paired environment result inside ``agent_verdict``. */
export interface AgentEnvScore extends PairedBinaryVerdict {
  env?: string;
  name?: string;
  multi_turn?: boolean;
  ref_mean_score?: number | null;
  quant_mean_score?: number | null;
}

/** Paired tool-call JSON validity and schema adherence verdict inside ``agent_verdict``. */
export interface ToolCallJsonVerdict {
  total?: number;
  valid_json?: PairedBinaryVerdict | null;
  schema_adherence?: PairedBinaryVerdict | null;
  ref_valid_json_rate?: number | null;
  quant_valid_json_rate?: number | null;
  valid_json_p_value?: number | null;
  ref_schema_adherence_rate?: number | null;
  quant_schema_adherence_rate?: number | null;
  schema_adherence_p_value?: number | null;
}

/** Paired multi-turn agent-loop and tool-call JSON validity verdict from ``quantized.json``. */
export interface AgentVerdict {
  runtime?: string | null;
  kv_quant?: string | number | null;
  cpu_moe?: number | null;
  overall?: PairedBinaryVerdict | null;
  tool_call_json?: ToolCallJsonVerdict | null;
  passed?: number | null;
  total?: number | null;
  quant_passed?: number | null;
  ref_passed?: number | null;
  tool_call_json_valid_rate?: number | null;
  tool_call_validity?: number | null;
  json_validity_rate?: number | null;
  p_value?: number | null;
  p_one_sided?: number | null;
  p_regression?: number | null;
  p_two_sided?: number | null;
  mcnemar_p?: number | null;
  regressed?: boolean | null;
  envs?: Record<string, AgentEnvScore> | AgentEnvScore[] | null;
  summary?: string | null;
}

/** `quantized.json` (`actuator.quantized/v1`) as the server read it. */
export interface QuantizedDocument {
  schema?: string;
  runtime?: string;
  rows?: number;
  context?: number;
  eval_context?: number;
  requested_context?: number;
  kv_quant?: string | number;
  cpu_moe?: number;
  reference?: { model?: string; made?: string };
  files?: QuantizedEntry[];
  allocation?: Record<string, unknown>;
  long_context_recall?: LongContextRecall | null;
  agent_verdict?: AgentVerdict | null;
  /** Empty when the file matches the digest written beside it; else why it does not. */
  integrity_problems: string[];
  /** The pipeline stage that wrote it, else null. */
  stage: string | null;
}

export interface QuantizedEntry {
  file?: string;
  type?: string | null;
  kld_mean?: number;
  kld_stderr?: number | null;
  kld_max?: number | null;
  delta_ppl?: number;
  top_token_agreement?: number;
  top_token_agreement_stderr?: number | null;
  rows?: number;
  tokens_scored?: number;
  prompt_tokens_per_second?: number | null;
  generated_tokens_per_second?: number | null;
  measured_on?: { backends?: string; device?: string | null; threads?: number | null } | null;
  kld_engine?: string | null;
  rollout_engine?: string | null;
  speed_note?: string | null;
  notes?: string[] | null;
  long_context_recall?: LongContextRecall | null;
  agent_verdict?: AgentVerdict | null;
  divergence_at_32?: {
    n_prompts?: number;
    rollout_tokens?: number;
    exact_match_rate?: number | null;
    token_match_rate_32?: number | null;
    mean_first_divergent_token?: number | null;
    divergent_prompts?: number;
  } | null;
  sanity?: {
    passed?: boolean;
    warnings?: string[];
    n_examples?: number;
    quant_issues?: Partial<Record<"empty" | "loop" | "garbage" | "failed", number>>;
    ref_issues?: Partial<Record<"empty" | "loop" | "garbage" | "failed", number>>;
  } | null;
}

export interface PipelineStage {
  index: number;
  stage_id: string;
  kind: string;
  config: Record<string, unknown>;
  state: "waiting" | "running" | "done" | "failed" | "stopped" | "resumed";
  output_artifact: string | null;
  artifact_kind?: string | null;
}

export interface PipelinePlan {
  name?: string | null;
  model?: string | null;
  calibration_data?: string | null;
  eval_data?: string | null;
  stages: PipelineStage[];
  final_artifact?: string | null;
  final_artifact_kind?: string | null;
}

export interface SearchTry {
  number: number;
  settings: Record<string, unknown>;
  score: number | null;
  status: string;
  reason: string | null;
  duplicate_of: number | null;
  report: string | null;
}

export interface ExplainResponse {
  exit_code: number;
  lines: string[];
  document: Record<string, unknown> | null;
}

export interface ExportEntry {
  id: string;
  label: string;
  request: Record<string, unknown>;
  size_bytes: number | null;
  /** The same export on the command line. */
  command: string;
}

export interface ExportOptions {
  state: "ready" | "held" | "blocked" | "unverified" | "no_model";
  reason: string | null;
  main: ExportEntry[];
  more: ExportEntry[];
  /** Whether Ollama is installed here and the models it already has; absent where the server does not say. */
  ollama?: { installed: boolean; names: string[] };
  /** Deliverable kind for this run (`model`, `harness_patch`, or `bundle`). */
  artifact_kind?: ArtifactKind | null;
  /** Verified harness patch diff and bundle metadata, when present. */
  harness_artifact?: HarnessArtifactInfo | null;
}

/** `GET /v0/jobs/{id}/quality`: how a job's GGUF files compare with the full-size model. */
export interface ExportQuality {
  state: "judged" | "not_judged" | "unverified" | "none";
  reason: string | null;
  files: QualityFile[];
  /** For a file sized to fit, the memory it was made for. */
  fit: FitRecord | null;
  rows: number | null;
  /** True when vocabulary trimming (--trim-vocab) was applied: removed words cannot be generated on unrelated topics. */
  vocab_trimmed?: boolean;
  /** KV-matched long-context recall summary when measured in ``quantized.json``. */
  long_context_recall?: LongContextRecall | null;
  /** Paired agent-loop and tool-call JSON validity verdict when measured in ``quantized.json``. */
  agent_verdict?: AgentVerdict | null;
}

export interface QualityFile {
  file: string;
  path: string;
  size_bytes: number;
  type?: string | null;
  kld_mean?: number | null;
  delta_ppl?: number | null;
  /** How often it picks the same next token as the full-size model, a fraction. */
  top_token_agreement?: number | null;
  rows?: number | null;
  prompt_tokens_per_second?: number | null;
  generated_tokens_per_second?: number | null;
  long_context_recall?: LongContextRecall | null;
  agent_verdict?: AgentVerdict | null;
}

export interface FitRecord {
  target_bytes: number | null;
  /** The file, its conversations and llama.cpp's working memory, worked out before it was written. */
  total_bytes: number | null;
  file_bytes: number | null;
  kv_bytes: number | null;
  context: number | null;
  kv_quant: string | null;
  alloc_mode: string | null;
  calibration_mode: string | null;
  measured_kld: number | null;
}

/** An engine's state in the report, or llama.cpp's GGUF tools': `reason` is the command line's,
 * null when ready; `plain`, where it is not ready, the one sentence the page shows. */
export interface DoctorPart {
  reason: string | null;
  plain?: string;
}

export interface DoctorReport {
  actuator: string;
  python: string;
  platform: string;
  device: string;
  other_gpu?: string | null;
  /** Why agent tasks (their containers) do not run on this computer; null where they do. */
  agent_tasks?: string | null;
  gpus: { id: string; name: string | null; memory_gib: number | null }[];
  memory_gib: number[];
  host_memory_gib: number | null;
  packages: Record<string, string | null>;
  engines: Record<string, DoctorPart>;
  /** Where each tool was found (null: not found); `gguf` is whether a model file can be made. */
  tools: { gguf?: DoctorPart } & Record<string, string | DoctorPart | null | undefined>;
  hugging_face: Record<string, unknown>;
  disk: { path: string; free_gib: number; total_gib: number }[];
  /** null while the server is still learning it (`models.changed` says when it arrives). */
  models: { id: string; revision: string; fit: string; peak_gib: number | null; downloaded: boolean; reason?: string }[] | null;
  hub?: { signed_in: string | boolean | null; offline: boolean | null };
  home: string;
  quarantined_jobs?: { id: string; quarantined_to: string; reason: string }[];
}

/** One of the person's settings (`GET /v0/settings`). */
export interface SettingState<T> {
  /** What the server uses now. */
  value: T;
  /** The person's choice; null for the default. */
  saved: T | null;
  /** What decided it where the server was started (an environment variable, or --root). */
  set_by: string | null;
  /** The saved folder was not there when the server started, so the default is in use. */
  missing: boolean;
  /** The saved choice takes effect when the server starts again. */
  pending: boolean;
}

export interface SettingsState {
  offline: SettingState<boolean>;
  models_folder: SettingState<string>;
  runs_folder: SettingState<string>;
  allow_abliteration?: SettingState<boolean>;
  allow_vocab_trim?: SettingState<boolean>;
  allow_mcp?: SettingState<boolean>;
}

export interface CacheReport {
  cache: string;
  size_bytes: number;
  /** Each downloaded model; `path` is its folder on disk (Show in Finder), where the server gives it. */
  models: { id: string; size_bytes: number; revisions: string[]; downloaded: string[]; path?: string | null }[];
  disks: {
    downloads: { path: string; free_bytes: number; total_bytes: number };
    jobs: { path: string; free_bytes: number; total_bytes: number };
  };
}

export interface QaPair {
  id: string;
  prompt: string;
  completion: string;
}

/** Where a new run's examples come from. */
export type DataSource =
  | { type: "file"; path: string; name: string; size: number | null }
  | { type: "documents"; path: string; name: string; size: number | null }
  | { type: "pairs" }
  | { type: "text"; format: "source.jsonl" | "source.csv" | "source.txt" }
  | { type: "hub"; id: string }
  | { type: "environment"; spec: string }
  | { type: "harness"; taskSource: string; harness: string }
  | { type: "sample" };

export interface SetupDraft {
  project: string;
  /** The project the draft started with, so a name typed over it counts as typed. */
  startProject: string;
  source: DataSource | null;
  pairs: QaPair[];
  rawText: string;
  columns: Record<string, string>;
  /** Option name -> value the person chose; only names the server lists are sent. */
  values: Record<string, unknown>;
  docModel: string;
  docBackend: "ollama" | "transformers";
  docEndpoint: string;
  docCount: number;
  againFrom: string | null;
  /** Settings set aside on switching between examples and agent tasks (each source's own), put
   * back on switching back. */
  aside?: Record<string, unknown>;
}

export interface ChatThreadSummary {
  id: string;
  title: string;
  backend?: string | null;
  artifact?: string | null;
  job_id?: string | null;
  message_count: number;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface ChatThreadRecord extends ChatThreadSummary {
  messages: Record<string, unknown>[];
  turns: Record<string, unknown>[];
  settings: Record<string, unknown>;
}

export type DatasetRowStatus = "keep" | "rejected" | "golden";

export interface DatasetRowItem {
  index: number;
  status: DatasetRowStatus;
  data: Record<string, unknown>;
  text_preview: string;
  quality_flags: string[];
  pii_counts: Record<string, number>;
  pii_total: number;
}

export interface DatasetRowsResponse {
  upload_id: string;
  filename: string;
  total: number;
  offset: number;
  limit: number;
  counts: { keep: number; rejected: number; golden: number };
  rejected?: number[];
  golden?: number[];
  pii_summary: { total: number; by_type: Record<string, number> };
  curated_path: string | null;
  golden_path: string | null;
  rows: DatasetRowItem[];
}

export interface DatasetReviewResponse {
  upload_id: string;
  filename: string;
  total: number;
  counts: { keep: number; rejected: number; golden: number };
  curated_count: number;
  golden_count: number;
  rejected_count: number;
  curated_path: string;
  golden_path: string;
}

export interface DescribeExample {
  input: string;
  output: string;
}

export interface DescribeDraftResponse {
  recipe_yaml: string;
  valid: boolean;
  errors: string[];
  warnings: string[];
  repairs_applied: string[];
  hardware_fit: {
    device: string;
    gpu_memory_gib: number[];
    selected_model: string | null;
    engine: string | null;
    quantization: string | null;
    fit_note: string;
  };
  data_plan: {
    needed: boolean;
    mode: string;
    method: string;
    target_training_rows: number;
    heldout_golden_rows: number;
    seed_examples_count: number;
    good_criteria: string;
    suggested_steps: string[];
  } | null;
  approval_steps: {
    id: string;
    title: string;
    detail: string;
    requires_approval: boolean;
    status: string;
  }[];
  draft_source: "assistant" | "deterministic";
  setup_draft: {
    project?: string | null;
    model?: string | null;
    goal?: string | null;
    dataset?: string | null;
    quantization?: string | null;
    epochs?: number | null;
    steps?: number | null;
    lora_r?: number | null;
    examples?: DescribeExample[];
  };
}

export type CorpusMethod = "sft" | "dpo" | "grpo" | "kto" | "decision" | "router";
export type CorpusPullSource = "sitrep" | "langfuse" | "langsmith" | "braintrust" | "posthog" | "jsonl";
export type CorpusPullShape = "sft" | "decision" | "router";

export interface CorpusChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface CorpusPrefill {
  topic?: string;
  goodCriteria?: string;
  examples?: DescribeExample[];
  method?: CorpusMethod;
  assistantProvider?: string;
  targetRows?: number;
  heldoutRows?: number;
}

export interface CorpusPlan {
  schema: string;
  name: string;
  concept: string;
  method: string;
  provider: string;
  provider_egress_notice?: string | null;
  mask_pii: boolean;
  seed: number;
  counts: {
    heldout: number;
    train: number;
    total: number;
  };
  calls_per_row: number;
  estimated_calls: number;
  estimated_preview_calls: number;
  axes: { name: string; values: string[] }[];
  columns: { name: string; kind: string }[];
}

export interface CorpusVibeDraftResponse {
  spec_yaml: string;
  spec: Record<string, unknown>;
  target_method: CorpusMethod;
  plan: CorpusPlan;
  warnings: string[];
  assistant_reply: string;
  draft_source: "assistant" | "deterministic";
}

export interface CorpusPreviewResponse {
  schema: string;
  name: string;
  concept: string;
  method: string;
  provider: string;
  provider_egress_notice?: string | null;
  mask_pii: boolean;
  pii_redactions: Record<string, number>;
  requested_preview: number;
  generated: number;
  rejected: number;
  rows: Record<string, unknown>[];
  rejected_rows: { slot_id: string; reason: string }[];
  plan_counts: { heldout: number; train: number; total: number };
  estimated_full_calls: number;
}
