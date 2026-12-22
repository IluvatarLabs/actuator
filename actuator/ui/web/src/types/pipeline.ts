// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import type { RefusalRecord, RemedyItem } from "../types";

export type CompatLevel = "incompatible" | "ordered" | "degraded" | "compatible";
export type CompatState = CompatLevel;

export interface CompatFinding {
  level?: CompatLevel;
  state?: CompatLevel;
  code: string;
  rule_id?: string;
  block_a?: string;
  block_b?: string;
  stage_ids?: string[];
  blocks?: string[];
  message: string;
  remedy?: string | null;
  overridable?: boolean;
  stage_order?: string[] | null;
  blocking?: boolean;
  plain?: string | null;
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

export type ShownCompatibility = CompatReport;

export interface CompatIssue {
  state: CompatLevel;
  code: string;
  block: string;
  message: string;
  remedy: string;
  facts?: Record<string, unknown>;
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
  harness_changed?: boolean | null;
  model_changed?: boolean | null;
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
  thresholds?: { doom_loop_repeat_threshold?: number; compaction_loop_threshold?: number };
  offending_task_ids?: { doom_loop?: string[]; compaction_loop?: string[]; tool_tag_leak?: string[] };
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

export interface TrainedReasoning {
  effort: string | null;
  thinking: boolean | null;
  mixed?: { effort: string | null; thinking: boolean | null }[];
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
    unconditional?: { base?: Record<string, unknown>; candidate?: Record<string, unknown>; deltas?: HarnessEfficiencyDeltas };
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
  sanity?: { passed?: boolean; base?: HarnessSanityArm; candidate?: HarnessSanityArm; reasons?: string[] };
  split_digests?: Record<string, string>;
  test_reads?: number;
  attribution?: HarnessAttributionSummary | null;
  trained_reasoning?: TrainedReasoning | null;
  evaluated_reasoning?: TrainedReasoning | null;
  reasoning_warning?: string | null;
}

export interface ReadinessItem {
  code: string;
  plain: string;
  detail: string | null;
  addon: string | null;
  field: string | null;
}

export interface HarnessPreset {
  harness: string;
  source_hub: string;
  harness_opt: string | null;
  coopt: string | null;
  guard: boolean;
  reflection_model: string | null;
  model: string | null;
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
  trained_reasoning?: TrainedReasoning | null;
  reasoning_warning?: string | null;
  verified?: boolean;
  archive_sealed?: boolean;
  integrity_problems?: string[];
  files?: HarnessArtifactFile[] | null;
}

export interface PipelineFieldDescriptor {
  name: string;
  label: string;
  type: "string" | "number" | "integer" | "boolean" | "select" | "string_list" | "json";
  section: "config" | "recipe" | "inputs";
  path: string;
  default?: unknown;
  choices?: string[];
  placeholder?: string;
  description?: string;
  required?: boolean;
  advanced?: boolean;
}

export interface PipelineStageGroup {
  index: number;
  label: string;
  description?: string;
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
  fields?: PipelineFieldDescriptor[];
}

export interface PipelineBlocksResponse {
  blocks: PipelineBlockMeta[];
  stages: PipelineStageGroup[];
  comments_policy?: string;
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
  name?: string | null;
  run?: Record<string, unknown> | null;
  model?: string | null;
  budget?: { max_cost_usd?: number | null; [k: string]: unknown } | null;
  calibration_data?: string | null;
  eval_data?: string | null;
  harness?: string | null;
  harness_versions?: Record<string, string> | null;
  acl_scope?: string | null;
  deliver?: string | Record<string, unknown> | null;
  report?: string | Record<string, unknown> | null;
  steps: PipelineStepDraft[];
}

export interface ValidateResponse {
  ok: boolean;
  valid?: boolean;
  errors: string[];
  warnings: string[];
  refused?: RefusalRecord | null;
  compat_state?: string;
  issues?: CompatIssue[];
  compatibility?: CompatReport | ShownCompatibility | null;
  readiness?: ReadinessItem[] | null;
  pipeline?: PipelineDocument | null;
  suggested_order?: string[] | null;
  fixed_yaml?: string | null;
  stage_indices?: Record<string, number> | null;
  source_yaml?: string | null;
  comments_policy?: string | null;
}

export interface PipelinePlanResponse {
  yaml: string;
  pipeline: PipelineDocument;
  comments_policy: string;
  validation: ValidateResponse;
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

export interface NamedRecipe {
  name: string;
  about?: string;
  length?: boolean;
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
  hardware?: string;
  description?: string;
  path?: string;
  available?: boolean;
  hardware_note?: string | null;
  stages?: { kind: string; config: Record<string, unknown> }[];
  steps?: PipelineDocument | null;
  preset?: HarnessPreset | null;
}

export interface RecipeListing {
  default?: string;
  recipes: NamedRecipe[];
  catalog?: CatalogRecipe[];
}
