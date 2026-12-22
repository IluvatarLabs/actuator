// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import type { RefusalRecord } from "../types";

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
  cheat_violation_counts?: { original?: Record<string, number>; trained?: Record<string, number> } | null;
}

export interface SafetyAuditData {
  schema?: string;
  pack_digest?: string;
  grader?: string;
  alpha?: number;
  harmful_refusal?: SafetyMetricBlock | null;
  benign_overrefusal?: SafetyMetricBlock | null;
  benign_compliance?: SafetyMetricBlock | null;
  harmless_kl?: { mean_kl?: number | null; p95_kl?: number | null; max_kl?: number | null; n_prompts?: number } | null;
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

export interface EpistemicMatrix { true_abstention: number; confabulation: number; answered_valid: number; false_abstention: number; }

export interface EpistemicSide {
  abstention?: { unanswerable_n: number; answerable_n: number; matrix?: EpistemicMatrix | null; abstention_accuracy?: number | null; confabulation_rate?: number | null; false_abstention_rate?: number | null; answerable_accuracy?: number | null } | null;
  calibration?: { n: number; accuracy?: number | null; mean_confidence?: number | null; overconfidence_gap?: number | null; ece?: number | null; brier_score?: number | null } | null;
}

export interface EpistemicMcNemarBlock { gains?: number; losses?: number; discordant?: number; p_one_sided?: number | null; p_two_sided?: number | null; delta_ci?: [number, number] | null; alpha?: number; }

export interface EpistemicAuditData {
  schema?: string;
  original?: EpistemicSide | null;
  trained?: EpistemicSide | null;
  abstention_comparison?: { abstention_accuracy_delta?: number | null; confabulation_rate_delta?: number | null; false_abstention_rate_delta?: number | null; unanswerable_mcnemar?: EpistemicMcNemarBlock | null; answerable_non_abstention_mcnemar?: EpistemicMcNemarBlock | null; confabulation_regressed?: boolean; confabulation_improved?: boolean; false_abstention_regressed?: boolean } | null;
  calibration_comparison?: { ece_delta?: number | null; brier_delta?: number | null; brier_wilcoxon?: { p_two_sided?: number | null; p_regression?: number | null; p_improvement?: number | null } | null; brier_regressed?: boolean; brier_improved?: boolean } | null;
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
    available: boolean; n_examples?: number; n_tokens?: number; mean_kl?: number; p95_kl?: number; max_kl?: number;
    mean_delta_logp?: number; mean_entropy_shift?: number; non_finite_positions?: number;
    eos_spotlight?: { mean_p_base?: number; mean_p_trained?: number; mean_delta_p_eos?: number; n_positions?: number; eos_collapse_detected?: boolean; reason?: string | null } | null;
    top_drifted_positions?: { example_index: number; position: number; token: string; kl: number; delta_logp?: number; promoted?: { token: string; delta_prob: number }[]; demoted?: { token: string; delta_prob: number }[] }[];
  } | null;
  layers?: {
    available: boolean; n_layers?: number; mean_relative_l2_shift?: number; max_relative_l2_shift?: number; mean_cosine_similarity?: number; min_cosine_similarity?: number;
    most_drifted_layers?: ({ layer_index: number; layer_name?: string; relative_l2_shift?: number; mean_cosine_similarity?: number } | number)[];
    layers?: { layer_index: number; layer_name?: string; n_tokens?: number; mean_cosine_similarity?: number; relative_l2_shift: number; max_prompt_relative_l2_shift?: number }[];
  } | null;
  lora_spectrum?: {
    available: boolean; n_modules?: number; nominal_rank?: number; mean_effective_rank?: number; mean_delta_frobenius?: number; mean_frobenius_ratio?: number | null;
    total_intruder_dimensions?: number | null; mean_intruder_dimensions?: number | null; max_intruder_module?: { module: string; intruder_dimensions: number } | string | null;
    high_forgetting_risk?: boolean | null; forgetting_risk_reason?: string | null; base_weights_available?: boolean;
  } | null;
  concepts?: {
    available: boolean; n_axes?: number;
    axes?: { name: string; description?: string; layer_index?: number; n_probes?: number; mean_base?: number | null; mean_trained?: number | null; delta_proj: number | null; bootstrap_ci?: [number, number] | null; significant?: boolean; direction?: string }[];
  } | null;
}

export interface ConvertKernels { device: string | null; convolution: "fast" | "torch"; attention: "fast" | "torch"; error: string | null; }
export interface ConvertChatCheck { modes: Record<string, { prompts: number; first_token_disagreements: number; teacher_reply_kl: number; examples?: { original: string; converted: string }[]; sanity?: { passed: boolean; warnings: string[] } }>; conversations: number; conversations_asked: number | null; blocks_export: boolean; reasons: string[]; }
export interface ConvertLengthRecall { needles: number; measured: number; hits: number; recall: number | null; }
export interface ConvertNiahSide { hits: number; total: number; measured: number; recall: number; by_length: Record<string, ConvertLengthRecall>; weights_vram_mib?: number | null; cost?: { peak_vram_mib?: number | null; elapsed_sec?: number | null } & Record<string, unknown>; cells: { target_tokens: number; cell_depth?: number; sample?: number; matched: boolean | null; not_measured?: string }[]; }
export interface ConvertNiahSpeed { base_decode_tok_s: number; converted_decode_tok_s: number; decode_speedup: number; base_prefill_tok_s?: number; converted_prefill_tok_s?: number; base_cache_mib: number | null; converted_cache_mib: number | null; cache_ratio: number | null; base_peak_vram_mib?: number | null; converted_peak_vram_mib?: number | null; }
export interface ConvertNiah { lengths: number[]; max_drop: number; needles_per_cell: number; base: ConvertNiahSide; converted: ConvertNiahSide; recall_delta: number; by_length: Record<string, { base: ConvertLengthRecall | null; converted: ConvertLengthRecall | null }>; not_measured: { model?: string; length: number; reason: string }[]; reasons: string[]; speed_comparison: Record<string, ConvertNiahSpeed>; kernels?: { device?: string }; blocks_export: boolean; }
export interface ConvertDocuments {
  manifest: { source_model: string | null; device: string | null; num_layers: number | null; full_attention_layers: number; linear_attention_layers: number; kv_cache_reduction_factor: number | null; plan: { stage: string; tokens: number; steps: number }[] | null; stages: Record<string, { tokens?: number; tokens_per_second?: number; peak_memory_gib?: number | null; elapsed_sec?: number }> | null; elapsed_sec: number | null; trained_sec: number | null } | null;
  chat_check: ConvertChatCheck | null; niah: ConvertNiah | null; gates: { blocked: string[] } | null; verdict: { plain: string[]; blocks_export: boolean | null; unreadable?: string } | null; kernels?: ConvertKernels | null;
}
export interface ConvertPlanResponse {
  plan: { device: string; num_layers: number; num_full_attention_layers: number; num_linear_attention_layers: number; kv_cache_reduction_factor: number | null; stages: { stage: string; tokens: number; steps: number }[]; data: { web: string; chat: string; chat_share: number }; memory: { peak_gib: number }; free_gib: number | null; fits: true | string; checks?: { chat_check_prompts?: number; passkey_lengths?: number[] } } | null;
  refused: RefusalRecord | null; command: string | null;
}

export interface LongContextLengthEntry { length?: number; context?: number; recall?: number | null; passed?: number; hits?: number; total?: number; measured?: number; reference_passed?: number; reference_recall?: number | null; prompt_tok_s?: number | null; gen_tok_s?: number | null; end_to_end_tok_s?: number | null; actual_prompt_tokens?: number | null; tokens_per_second?: number | null; generated_tokens_per_second?: number | null; prefill_tokens_per_second?: number | null; }
export interface LongContextRecall { runtime?: string | null; overall_recall?: number | null; overall_passed?: number | null; overall_total?: number | null; reference_overall_recall?: number | null; reference_overall_passed?: number | null; recall?: number | null; max_context?: number | null; max_length?: number | null; kv_quant?: string | number | null; cpu_moe?: number | null; serving_flags?: string[] | null; tokens_per_second?: number | null; generated_tokens_per_second?: number | null; by_length?: Record<string, LongContextLengthEntry> | LongContextLengthEntry[] | null; lengths?: Record<string, LongContextLengthEntry> | (LongContextLengthEntry | number)[] | null; summary?: string | null; }
export interface PairedBinaryVerdict { ref_passed?: number; quant_passed?: number; passed?: number; total?: number; n_paired?: number; ref_pass_rate?: number | null; quant_pass_rate?: number | null; delta?: number | null; p_value?: number | null; p_one_sided?: number | null; p_regression?: number | null; p_two_sided?: number | null; delta_ci?: [number, number] | null; both_pass?: number; ref_only?: number; quant_only?: number; both_fail?: number; regressed?: boolean; }
export interface AgentEnvScore extends PairedBinaryVerdict { env?: string; name?: string; multi_turn?: boolean; ref_mean_score?: number | null; quant_mean_score?: number | null; }
export interface ToolCallJsonVerdict { total?: number; valid_json?: PairedBinaryVerdict | null; schema_adherence?: PairedBinaryVerdict | null; ref_valid_json_rate?: number | null; quant_valid_json_rate?: number | null; valid_json_p_value?: number | null; ref_schema_adherence_rate?: number | null; quant_schema_adherence_rate?: number | null; schema_adherence_p_value?: number | null; }
export interface AgentVerdict { runtime?: string | null; kv_quant?: string | number | null; cpu_moe?: number | null; overall?: PairedBinaryVerdict | null; tool_call_json?: ToolCallJsonVerdict | null; passed?: number | null; total?: number | null; quant_passed?: number | null; ref_passed?: number | null; tool_call_json_valid_rate?: number | null; tool_call_validity?: number | null; json_validity_rate?: number | null; p_value?: number | null; p_one_sided?: number | null; p_regression?: number | null; p_two_sided?: number | null; mcnemar_p?: number | null; regressed?: boolean | null; envs?: Record<string, AgentEnvScore> | AgentEnvScore[] | null; summary?: string | null; }

export interface QuantizedEntry {
  file?: string; type?: string | null; size_bytes?: number | null; kld_mean?: number; kld_stderr?: number | null; kld_max?: number | null; delta_ppl?: number;
  top_token_agreement?: number; top_token_agreement_stderr?: number | null; rows?: number; tokens_scored?: number;
  prompt_tokens_per_second?: number | null; generated_tokens_per_second?: number | null;
  measured_on?: { backends?: string; device?: string | null; threads?: number | null } | null;
  kld_engine?: string | null; rollout_engine?: string | null; speed_note?: string | null; notes?: string[] | null;
  long_context_recall?: LongContextRecall | null; agent_verdict?: AgentVerdict | null;
  divergence_at_32?: { n_prompts?: number; rollout_tokens?: number; exact_match_rate?: number | null; token_match_rate_32?: number | null; mean_first_divergent_token?: number | null; divergent_prompts?: number } | null;
  sanity?: { passed?: boolean; warnings?: string[]; n_examples?: number; quant_issues?: Partial<Record<"empty" | "loop" | "garbage" | "failed", number>>; ref_issues?: Partial<Record<"empty" | "loop" | "garbage" | "failed", number>> } | null;
}

export interface QuantizedDocument {
  schema?: string; runtime?: string; rows?: number; context?: number; eval_context?: number; requested_context?: number;
  kv_quant?: string | number; cpu_moe?: number; reference?: { model?: string; made?: string };
  files?: QuantizedEntry[]; allocation?: Record<string, unknown>;
  long_context_recall?: LongContextRecall | null; agent_verdict?: AgentVerdict | null;
  integrity_problems: string[]; stage: string | null;
}
