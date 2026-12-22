// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

export interface SteeringChatInfo {
  artifact: string;
  preset: string | null;
  default_strength: number;
  layers: number[];
  model: string | null;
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
  counts: { heldout: number; train: number; total: number };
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
