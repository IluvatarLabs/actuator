// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// Shapes the screens read from the server. A field the server has not sent is not known, never zero.

export type Stage = "setup" | "training" | "results" | "chat" | "export";
export type LibraryPage = "models" | "addons" | "computer" | "settings";
export type RunKind = "train" | "search" | "eval" | "merge" | "abliterate" | "recipe";

/** Where the window is. One value drives the sidebar's selection, the toolbar and the canvas. */
export type Place =
  | { to: "setup"; project: string | null; kind: RunKind; from?: string }
  | { to: "run"; jobId: string; stage: Stage }
  | { to: "chat" }
  | { to: "project"; project: string }
  | { to: "compare"; project: string; ids: string[] }
  | { to: "examples"; project: string }
  | { to: "library"; page: LibraryPage };

export type ThemePreference = "system" | "light" | "dark";

export interface ServerConnection {
  mode: "local" | "remote";
  baseUrl: string;
  token: string;
}

/** How a run ended; null while queued or running. */
export type Ended = "completed" | "stopped" | "cancelled" | "refused" | "failed" | "lost";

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
  /** It ended keeping a model to chat with and export (the server's one rule for finding it). */
  model?: boolean;
  /** Where a run that failed after it began, or was stopped and kept, stopped; null otherwise. */
  stopped_at?: { phase: string | null; step: number | null; total_steps: number | null } | null;
  /** A training run's number in its project, fixed when it was made and never reused; null for a
   * job that is not a training run, absent from a server that does not number runs. */
  run_number?: number | null;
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

export interface PlanPreview {
  engine: string | null;
  engine_installed: boolean | null;
  steps: number | null;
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
  } | null;
  refused: RefusalRecord | null;
  plan?: PlanPreview | null;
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
  choices: string[] | null;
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

export interface ValidateResponse {
  ok: boolean;
  errors: string[];
  warnings: string[];
  /** Why it is not valid, as a refusal; null when it is. */
  refused?: RefusalRecord | null;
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
  min_vram_gb?: number;
  description?: string;
  path?: string;
  available?: boolean;
  hardware_note?: string | null;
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

export interface JobDocuments {
  receipt: Record<string, unknown> | null;
  search: Record<string, unknown> | null;
  /** A search's tries; null while it runs. */
  tries?: SearchTry[] | null;
  refusal: RefusalRecord | null;
  recipe: string | null;
  /** What the export check found, in plain words; absent where the server does not say. */
  gate_plain?: string | null;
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
  state: "ready" | "held" | "unverified" | "no_model";
  reason: string | null;
  main: ExportEntry[];
  more: ExportEntry[];
  /** Whether Ollama is installed here and the models it already has; absent where the server does not say. */
  ollama?: { installed: boolean; names: string[] };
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
}
