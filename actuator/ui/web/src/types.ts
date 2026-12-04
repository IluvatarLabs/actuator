export type Stage = "setup" | "training" | "results" | "chat" | "export";
export type LibraryPage = "models" | "addons" | "server";
export type ActiveSurface =
  | {
      kind: "project";
      project: string;
      jobId: string | null;
      stage: Stage;
      overview?: boolean;
      compare?: boolean;
    }
  | { kind: "library"; page: LibraryPage };

export interface BootstrapState {
  stage: string;
  message: string;
  progress: number;
}

export type ThemePreference = "system" | "light" | "dark";

export interface ServerConnection {
  mode: "local" | "remote";
  baseUrl: string;
  token: string;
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
  outcome?: string | null;
  verified?: boolean | null;
  heldout?: Record<string, unknown> | null;
  generation_sanity?: Record<string, unknown> | null;
  integrity_problems?: string[] | null;
  lost?: boolean;
  stop_requested?: boolean;
  trains_to_end?: boolean;
  again_from?: string | null;
}

export interface LiveRunProgress {
  jobId: string;
  step: number | null;
  maxSteps: number | null;
  loss: number | null;
  progress: number | null;
  etaSeconds: number | null;
}

export interface ProjectExample {
  path: string;
  name: string;
  job_id: string;
  kind: string;
}

export interface ProjectSummary {
  name: string;
  job_ids: string[];
  run_count: number;
  job_count: number;
  active: boolean;
  latest_job_id: string;
  latest_finished: string | null;
  latest_outcome?: string | null;
  latest_verified?: boolean | null;
  latest_heldout?: Record<string, unknown> | null;
  latest_generation_sanity?: Record<string, unknown> | null;
  updated_at: string;
  examples: ProjectExample[];
}

export interface ModelCatalogEntry {
  id: string;
  name?: string;
  family?: string;
  revision: string;
  parameters: number;
  size_label?: string;
  tasks?: string[];
  hardware: string[];
  min_vram_gib?: number;
  recommended_mac_gb?: number;
  peak_memory_gib?: number;
  gated?: boolean;
  vision?: boolean;
  context_length?: number;
  note?: string;
}

export interface ModelsResponse {
  models: ModelCatalogEntry[];
  device: string;
  gpu_memory_gib: number[];
  default: {
    id: string | null;
    revision: string | null;
    reason: string;
  };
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

export interface AddonInfo {
  name: string;
  title: string;
  description: string;
  category: string;
  installed: boolean;
  version: string | null;
  status: "installed" | "installing" | "failed" | "not_installed";
  bundled_desktop: boolean;
  packages: string[];
  install_id: string | null;
  error: string | null;
}

export interface UploadRecord {
  id: string;
  filename: string;
  path: string;
  size_bytes: number;
  sha256: string;
  content_type: string;
  kind: "dataset" | "document" | "image";
  project: string | null;
}

export interface DataPreviewResponse {
  shape?: string;
  rows?: number;
  columns?: string[];
  mapping?: Record<string, string>;
  sample?: Record<string, unknown>[];
  targets?: string[];
  warning?: string | null;
}

export interface RemedyItem {
  recipe?: string;
  set?: Record<string, unknown>;
  choose?: "model" | "data" | "reward";
  command?: string;
}

export interface RefusalRecord {
  schema?: string;
  code: string;
  message?: string;
  reason?: string;
  facts?: Record<string, unknown>;
  remedies?: RemedyItem[];
}

export interface TrainPreviewResponse {
  recipe: string | null;
  settings: { key: string; value: unknown; why?: string }[] | null;
  split: { train?: number; dev?: number; unseen?: number } | null;
  command: string | null;
  out: string | null;
  estimate: Record<string, unknown> | null;
  refused: RefusalRecord | null;
}

export interface ValidateResponse {
  ok: boolean;
  valid: boolean;
  errors: string[];
  warnings: string[];
  summary: { model?: string; method?: string; keys?: string[] } | null;
  refused: RefusalRecord | null;
}

export interface RecipeKeySchema {
  type?: string;
  anyOf?: { type?: string; enum?: unknown[] }[];
  enum?: unknown[];
  default?: unknown;
  description?: string;
}

export interface RecipeListing {
  recipes: { name: string; about?: string; sets?: Record<string, unknown>; values?: Record<string, unknown> }[];
  keys: {
    key: string;
    flag?: string;
    type?: string;
    description?: string;
    enum?: unknown[];
    default?: unknown;
    schema?: RecipeKeySchema;
  }[];
}

export interface MetricRow {
  step?: number;
  max_steps?: number;
  total_steps?: number;
  epoch?: number;
  loss?: number;
  eval_loss?: number;
  learning_rate?: number;
  grad_norm?: number;
  tokens_per_second?: number;
  reward?: number;
  extra?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface PhaseRow {
  phase: string;
  state: string;
  at?: string;
  bytes?: number;
  total_bytes?: number;
  [key: string]: unknown;
}

export interface HeldoutExample {
  prompt?: string;
  question?: string;
  expected?: string;
  reference?: string;
  before?: string;
  original?: string;
  baseline?: string;
  after?: string;
  trained?: string;
  outcome?: string;
  delta?: number;
  eos_ok?: boolean;
  repetition_loop?: boolean;
}

export interface JobDocuments {
  receipt: Record<string, unknown> | null;
  qualification: Record<string, unknown> | null;
  search: Record<string, unknown> | null;
  refusal: RefusalRecord | null;
  recipe: string | null;
  verified?: boolean | null;
  outcome?: string | null;
}

export interface ExplainResponse {
  exit_code: number;
  lines: string[];
  document: Record<string, unknown> | null;
}

export interface DoctorReport {
  actuator: string;
  python: string;
  platform: string;
  device: string;
  gpus: { id: string; name: string | null; memory_gib: number | null }[];
  memory_gib: number[];
  host_memory_gib: number | null;
  packages: Record<string, string | null>;
  engines: Record<string, string | null>;
  tools: Record<string, string | null>;
  hugging_face: Record<string, unknown>;
  disk: { path: string; free_gib: number; total_gib: number }[];
  models: {
    id: string;
    revision: string;
    fit: string;
    peak_gib: number | null;
    reason: string;
    downloaded: boolean;
  }[];
  default_model: { id: string | null; revision: string | null; reason: string };
  home: string;
  addons?: AddonInfo[];
  quarantined_jobs?: { id: string; quarantined_to: string; reason: string }[];
}

export interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
  tokensPerSec?: number;
  elapsedSec?: number;
}

export interface CompareTurn {
  id: string;
  prompt: string;
  base: string;
  trained: string;
  streaming?: boolean;
  instantToggle?: boolean;
  tokensPerSec?: number;
  elapsedSec?: number;
  error?: string;
}

export interface ChatSessionState {
  singleHistory: ChatMessage[];
  compareTurns: CompareTurn[];
  compareMode: boolean;
}

export interface QaPair {
  id: string;
  system: string;
  prompt: string;
  completion: string;
}

export interface SetupDraft {
  project: string;
  inputMode: "upload" | "paste" | "hub" | "documents";
  pasteSubMode: "qa" | "raw";
  uploadedFile: UploadRecord | null;
  uploadedDoc: UploadRecord | null;
  qaPairs: QaPair[];
  rawText: string;
  rawFormat: "source.jsonl" | "source.csv" | "source.txt";
  hubDataset: string;
  columns: Record<string, string>;
  docLocalModel: string;
  docBackend: "ollama" | "transformers";
  docEndpoint: string;
  docMaxTokens: number;
  docSamples: number;
  model: string;
  goal: "auto" | "sft" | "preference" | "grpo" | "distill" | "reward";
  teacherModel: string;
  rlEnvironment: string;
  rlReward: string;
  preset: "fast" | "balanced" | "best" | "low-memory";
  evalMode: "fast" | "strict" | "none";
  engine: "actuator" | "unsloth" | "trl" | "mlx";
  adaptation: "lora" | "qlora" | "full";
  strictGate: boolean;
  rollingCheckpoints: boolean;
  controlSafetyGuard: boolean;
  controlPreserveKl: string;
  controlReplayDataset: string;
  controlReplayMix: string;
  controlAdaptiveKl: boolean;
  controlAdaptiveKlTarget: string;
  controlEarlyStop: boolean;
  overrides: Record<string, unknown>;
  againFrom: string | null;
}

export interface ActivityEntry {
  id: string;
  at: string;
  kind: string;
  summary: string;
}
