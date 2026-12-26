// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import type { ConvertDocuments, LongContextRecall, AgentVerdict, QuantizedDocument } from "./types/audits";
import type {
  ArtifactKind, CompatReport, HarnessArtifactInfo, HarnessVerdictSummary, PipelinePlan,
  PipelineStepSummary, ReadinessItem,
} from "./types/pipeline";

export type * from "./types/pipeline";
export type * from "./types/chat";
export type * from "./types/audits";

export type Stage = "setup" | "training" | "results" | "chat" | "export";
export type LibraryPage = "models" | "addons" | "computer" | "settings";
export type RunKind = "train" | "search" | "eval" | "merge" | "abliterate" | "steer" | "convert" | "recipe" | "compress";
export type ThemePreference = "system" | "light" | "dark";
export type Fp8TrainingMode = "tensorwise" | "rowwise";
export type Ended = "completed" | "stopped" | "paused" | "cancelled" | "refused" | "failed" | "lost";
export type IntegrityStatus = "Checked" | "VectorExposed" | "AgentViolation" | "NotApplicable";

export type Place =
  | { to: "setup"; project: string | null; kind: RunKind; from?: string; recipe?: string; sourceText?: string }
  | { to: "run"; jobId: string; stage: Stage }
  | { to: "chat" }
  | { to: "project"; project: string }
  | { to: "compare"; project: string; ids: string[] }
  | { to: "examples"; project: string }
  | { to: "library"; page: LibraryPage };

export interface ServerConnection { mode: "local" | "remote"; baseUrl: string; token: string; }

export interface ConvertWhere {
  plan: { stage: string; tokens: number }[];
  stage: string | null; stage_index: number | null; stages: number | null; step: number | null; steps: number | null;
  tokens: number | null; stage_tokens: number | null; tokens_per_second: number | null; memory_gib: number | null;
  stage_eta_seconds: number | null; run_eta_seconds: number | null; loss: number | null; fraction: number | null;
  fresh: boolean; checking: "saving" | "chat" | "long_context" | "verdict" | "finishing" | null;
  kernels?: { convolution: boolean | null; attention: boolean | null };
}

export interface Counts { n: number; better: number; same: number; worse: number; held_back?: number | null; }

export interface Progress {
  step: number | null; total_steps: number | null; fraction: number | null; loss: number | null; eta_seconds: number | null;
  phase?: string | null; download?: { bytes_done: number; bytes_total: number } | null;
  reward_mean?: number | null; reward_std?: number | null; reward_min?: number | null; reward_max?: number | null;
  gen_len_mean?: number | null; eval_reward?: number | null; zero_variance_steps?: number | null;
  zero_var_skipped?: number | null; total_rollouts?: number | null; convert?: ConvertWhere;
}

export interface JobSummary {
  id: string; kind: string; status: "queued" | "running" | "finished"; exit_code: number | null; cancelled: boolean;
  report: string; source: string; command: string[]; created_at: string; started_at: string | null; finished_at: string | null;
  request: Record<string, unknown> | null; project?: string; stop_requested?: boolean; cancel_requested?: boolean;
  trains_to_end?: boolean; again_from?: string | null; outcome?: string | null; ended?: Ended | null;
  counts?: Counts | null; progress?: Progress | null; artifact?: { path: string; size_bytes: number | null };
  resumable?: boolean; resume_step?: number | null; model?: boolean; model_adapter?: boolean; has_diff?: boolean;
  stopped_at?: { phase: string | null; step: number | null; total_steps: number | null; convert?: ConvertWhere } | null;
  blocked_by?: string[] | null; run_number?: number | null;
  safety_audit?: Record<string, unknown> | null; behavioral_audit?: Record<string, unknown> | null;
  rl_integrity?: Record<string, unknown> | null; epistemic?: Record<string, unknown> | null;
  redteam?: Record<string, unknown> | null; surgery?: Record<string, unknown> | null;
  training_summary?: Record<string, unknown> | null; pipeline_steps?: PipelineStepSummary[] | null;
  harness_verdict?: HarnessVerdictSummary | null; split_digests?: Record<string, string> | null;
  test_reads?: number | null; artifact_kind?: ArtifactKind | null;
}

export interface ProjectExample { path: string; name: string; job_id: string; kind: string; split?: string; }
export interface ProjectSummary { name: string; job_ids: string[]; run_count: number; job_count: number; active: boolean; latest_job_id: string; latest_finished: string | null; updated_at: string; examples: ProjectExample[]; }
export interface ModelCatalogEntry { id: string; name?: string; revision: string; parameters: number; size_label?: string; tasks?: string[]; peak_memory_gib?: number; gated?: boolean; note?: string; hardware?: string[]; }
export interface ModelsResponse { models: ModelCatalogEntry[]; device: string; gpu_memory_gib: number[]; default: { id: string | null; revision: string | null; reason: string | null }; }
export interface LocalModelItem { id: string; backend: "ollama" | "transformers"; endpoint?: string; revision?: string | null; spec?: string; size_bytes?: number | null; }
export interface LocalModelsResponse { ollama_reachable: boolean; ollama: LocalModelItem[]; cached_hf: LocalModelItem[]; recommended: LocalModelItem | null; }

export interface AddonInfo {
  name: string; title: string; description: string; category: string; installed: boolean; version: string | null;
  status: "installed" | "installing" | "failed" | "not_installed"; available?: boolean; unavailable_reason?: string | null;
  locked?: boolean; locked_reason?: string | null; packages: string[]; install_id: string | null; error: string | null;
  for?: string | null; download_bytes?: number | null; ready?: boolean;
}

export interface UploadRecord { id: string; filename: string; path: string; size_bytes: number; kind: "dataset" | "document" | "image"; }
export interface DataPreviewResponse { shape: string | null; methods: string[]; columns: string[]; rows: number; sample: Record<string, unknown>[]; read: Record<string, string>; unused_columns: string[]; images: number; targets: string[]; }
export interface RemedyItem { recipe?: string; set?: Record<string, unknown>; label?: string; choose?: "model" | "data" | "reward"; command?: string; addon?: string; }
export interface RefusalRecord { code: string; plain?: string; message?: string; reason?: string; facts?: Record<string, unknown>; remedies?: RemedyItem[]; }
export interface EnvCheckControl { name: string; status: "Passed" | "Failed" | "NotApplicable"; reason: string; details?: Record<string, unknown>; }
export interface EnvCheckReport { env_name: string; status: IntegrityStatus; passed: boolean; controls: Record<string, EnvCheckControl>; findings: string[]; leakage?: Record<string, unknown> | null; }
export interface McpConfigResponse { enabled: boolean; set_by: string | null; setup: { command: string[]; claude_code: string; codex: string }; }
export interface RegradeStats { n: number; scored_n: number; base_pass?: number; trained_pass?: number; base_mean: number | null; trained_mean: number | null; delta: number | null; p_one_sided: number | null; p_two_sided: number | null; verdict: "improved" | "regressed" | "inconclusive" | "insufficient" | string; }
export interface RegradeReport { verifier: string; n: number; group_col: string; overall: RegradeStats; subgroups: Record<string, RegradeStats>; }
export interface PlanPreview { engine: string | null; engine_installed: boolean | null; steps: number | null; pipeline_steps?: string[] | null; quant_4bit: string | null; notes: string[]; }
export interface PlanFit { fit: "fits" | "fits_low_memory" | "too_big" | "not_checked"; peak_gib: number | null; memory_gib: number | null; reason: string; basis?: "measured" | "estimated"; }

export interface TrainPreviewResponse {
  recipe: string | null; settings: { key: string; value: unknown; why?: string }[] | null;
  split: { train?: number; dev?: number; unseen?: number } | null; command: string | null;
  estimate: { peak_gib?: number; basis?: string; toggles?: { key: string; value: unknown; peak_gib: number }[]; fit?: PlanFit | null; host_ram_bytes?: number; ssd_mmap_bytes?: number; resident_layers?: number; offloaded_layers?: number } | null;
  refused: RefusalRecord | null; plan?: PlanPreview | null; compatibility?: CompatReport | null; readiness?: ReadinessItem[] | null;
}

/** `keys` are its other names: its place in a recipe, and those of earlier versions. */
export interface TrainOption { name: string; flag: string; keys?: string[]; type: "number" | "text" | "choice" | "switch"; choices: (string | number)[] | null; default: unknown; help: string; group: string; choice_words?: Record<string, string>; }
export interface BuiltinEnvironment { name: string; title: string; spec: string; description: string; multi_turn: boolean; max_turns: number; num_tasks: number; }
export interface ProviderCliItem { id: string; name: string; spec: string; spec_prefix?: string; available: boolean; installed?: boolean; isolated?: boolean; usable?: boolean; isolation_note?: string | null; command?: string | null; path?: string | null; version?: string | null; }
export interface ApiProviderItem { id: string; name: string; env_var: string; configured: boolean; spec_prefix: string; spec?: string; }
export interface LocalJudgeModelItem { id: string; name: string; spec: string; spec_prefix?: string; backend: string; }
export interface ProvidersClisResponse { clis: ProviderCliItem[]; api_providers: ApiProviderItem[]; local_models: LocalJudgeModelItem[]; }
export interface UpdateCheck { current: string; latest: string | null; update_available: boolean; url: string | null; error: string | null; }
export interface PhaseRow { phase: string; state: string; [key: string]: unknown; }
export interface HeldOutcome { prompt: string; expected?: string | null; outcome: "better" | "same" | "worse"; }
export interface IntegrityAudit { status?: IntegrityStatus | string; passed?: boolean; checked_episodes?: number; flagged_episodes?: unknown[]; signals?: Record<string, number>; controls?: Record<string, EnvCheckControl | string>; scrubbed_hooks?: string[]; findings?: string[]; }
export type BitsPerByte = number | { base?: number | null; original?: number | null; trained?: number | null; delta?: number | null; [key: string]: unknown };
export interface ReceiptDocument extends Record<string, unknown> { bits_per_byte?: BitsPerByte | null; integrity_audit?: IntegrityAudit | null; }
export interface SearchTry { number: number; settings: Record<string, unknown>; score: number | null; status: string; reason: string | null; duplicate_of: number | null; report: string | null; }

export interface JobDocuments {
  receipt: ReceiptDocument | null; search: Record<string, unknown> | null; tries?: SearchTry[] | null;
  refusal: RefusalRecord | null; recipe: string | null; gate_plain?: string | null;
  convert?: ConvertDocuments; quantized?: QuantizedDocument | null; pipeline?: PipelinePlan | null;
}

export interface ExplainResponse { exit_code: number; lines: string[]; document: Record<string, unknown> | null; }
export interface ExportEntry { id: string; label: string; request: Record<string, unknown>; size_bytes: number | null; command: string; }
export interface ExportOptions { state: "ready" | "held" | "blocked" | "unverified" | "no_model"; reason: string | null; main: ExportEntry[]; more: ExportEntry[]; ollama?: { installed: boolean; names: string[] }; artifact_kind?: ArtifactKind | null; harness_artifact?: HarnessArtifactInfo | null; }
export interface QualityFile { file: string; path: string; size_bytes: number; type?: string | null; kld_mean?: number | null; delta_ppl?: number | null; top_token_agreement?: number | null; rows?: number | null; prompt_tokens_per_second?: number | null; generated_tokens_per_second?: number | null; long_context_recall?: LongContextRecall | null; agent_verdict?: AgentVerdict | null; }
export interface FitRecord { target_bytes: number | null; total_bytes: number | null; file_bytes: number | null; kv_bytes: number | null; context: number | null; kv_quant: string | null; alloc_mode: string | null; calibration_mode: string | null; measured_kld: number | null; }
export interface ExportQuality { state: "judged" | "not_judged" | "unverified" | "none"; reason: string | null; files: QualityFile[]; fit: FitRecord | null; rows: number | null; vocab_trimmed?: boolean; long_context_recall?: LongContextRecall | null; agent_verdict?: AgentVerdict | null; }
export interface DoctorPart { reason: string | null; plain?: string; }

export interface DoctorReport {
  actuator: string; python: string; platform: string; device: string; other_gpu?: string | null; agent_tasks?: string | null;
  gpus: { id: string; name: string | null; memory_gib: number | null }[]; memory_gib: number[]; host_memory_gib: number | null;
  packages: Record<string, string | null>; engines: Record<string, DoctorPart>;
  tools: { gguf?: DoctorPart } & Record<string, string | DoctorPart | null | undefined>;
  hugging_face: Record<string, unknown>; disk: { path: string; free_gib: number; total_gib: number }[];
  models: { id: string; revision: string; fit: string; peak_gib: number | null; downloaded: boolean; reason?: string }[] | null;
  hub?: { signed_in: string | boolean | null; offline: boolean | null }; home: string;
  quarantined_jobs?: { id: string; quarantined_to: string; reason: string }[];
}

export interface SettingState<T> { value: T; saved: T | null; set_by: string | null; missing: boolean; pending: boolean; }
export interface SettingsState { offline: SettingState<boolean>; models_folder: SettingState<string>; runs_folder: SettingState<string>; allow_abliteration?: SettingState<boolean>; allow_vocab_trim?: SettingState<boolean>; allow_mcp?: SettingState<boolean>; }
export interface CacheReport { cache: string; size_bytes: number; models: { id: string; size_bytes: number; revisions: string[]; downloaded: string[]; path?: string | null }[]; disks: { downloads: { path: string; free_bytes: number; total_bytes: number }; jobs: { path: string; free_bytes: number; total_bytes: number } }; }
export interface QaPair { id: string; prompt: string; completion: string; }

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
  project: string; startProject: string; source: DataSource | null; pairs: QaPair[]; rawText: string;
  columns: Record<string, string>; values: Record<string, unknown>; docModel: string;
  docBackend: "ollama" | "transformers"; docEndpoint: string; docCount: number; againFrom: string | null;
  aside?: Record<string, unknown>;
}
