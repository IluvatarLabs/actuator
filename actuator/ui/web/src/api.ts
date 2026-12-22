// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import type {
  AddonInfo,
  BuiltinEnvironment,
  CacheReport,
  ChatThreadRecord,
  ChatThreadSummary,
  ConvertPlanResponse,
  CorpusPreviewResponse,
  CorpusVibeDraftResponse,
  DataPreviewResponse,
  DatasetReviewResponse,
  DatasetRowsResponse,
  DescribeDraftResponse,
  DoctorReport,
  ExplainResponse,
  ExportOptions,
  ExportQuality,
  JobDocuments,
  JobSummary,
  LocalModelsResponse,
  ModelDiffReport,
  ModelsResponse,
  PipelineBlocksResponse,
  PipelineDocument,
  PipelinePlanResponse,
  ProjectSummary,
  ProvidersClisResponse,
  RecipeListing,
  RefusalRecord,
  RegradeReport,
  ServerConnection,
  SettingsState,
  SteeringChatInfo,
  TrainOption,
  TrainPreviewResponse,
  UploadRecord,
  ValidateResponse,
} from "./types";

const STORAGE_KEY = "actuator.server.connection.v2";

export class ApiError extends Error {
  status: number;
  code: string;
  refusal?: RefusalRecord;

  constructor(status: number, code: string, message: string, refusal?: RefusalRecord) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.refusal = refusal;
  }
}

interface InjectedServer {
  baseUrl?: string;
  token?: string;
  ready?: boolean;
}

const injectedServer = () => (window as unknown as { __ACTUATOR_SERVER__?: InjectedServer }).__ACTUATOR_SERVER__;
const trimSlash = (s?: string) => (s || "").replace(/\/+$/, "");

export function loadConnection(): ServerConnection {
  const inj = injectedServer();
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const p = JSON.parse(raw) as Partial<ServerConnection>;
      if (p.mode === "remote" && p.baseUrl) return { mode: "remote", baseUrl: trimSlash(p.baseUrl), token: p.token || "" };
    }
  } catch { /* storage unavailable */ }
  return { mode: "local", baseUrl: trimSlash(inj?.baseUrl), token: inj?.token || "" };
}

export function localConnection(): ServerConnection {
  const inj = injectedServer();
  return { mode: "local", baseUrl: trimSlash(inj?.baseUrl), token: inj?.token || "" };
}

export function saveConnection(conn: ServerConnection): void {
  try {
    if (conn.mode === "local") localStorage.removeItem(STORAGE_KEY);
    else localStorage.setItem(STORAGE_KEY, JSON.stringify({ mode: "remote", baseUrl: trimSlash(conn.baseUrl), token: conn.token }));
  } catch { /* storage unavailable */ }
}

export interface SseEvent {
  event: string;
  data: unknown;
}

const quitting = new AbortController();
export function abortEverything(): void {
  quitting.abort();
}

function linked(signal?: AbortSignal | null): { signal: AbortSignal; release: () => void } {
  const ctrl = new AbortController();
  const forward = () => ctrl.abort();
  if (quitting.signal.aborted || signal?.aborted) ctrl.abort();
  quitting.signal.addEventListener("abort", forward);
  signal?.addEventListener("abort", forward);
  return {
    signal: ctrl.signal,
    release: () => {
      quitting.signal.removeEventListener("abort", forward);
      signal?.removeEventListener("abort", forward);
    },
  };
}

async function reach(url: string, init: RequestInit): Promise<Response> {
  try {
    return await fetch(url, init);
  } catch (err) {
    if ((err as Error)?.name === "AbortError") throw err;
    throw new ApiError(0, "network", "Actuator did not answer.");
  }
}

function parseJsonObject(text: string): Record<string, unknown> | null {
  try {
    return text ? (JSON.parse(text) as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

function toApiError(status: number, parsed: Record<string, unknown> | null, fallbackCode: string, fallbackMsg: string): ApiError {
  const err = (parsed?.error as { code?: string; reason?: string } | undefined) || {};
  return new ApiError(status, err.code || fallbackCode, err.reason || fallbackMsg, parsed?.refusal as RefusalRecord | undefined);
}

export class ActuatorClient {
  connection: ServerConnection;
  constructor(connection: ServerConnection) {
    this.connection = connection;
  }

  private url(path: string): string {
    return `${trimSlash(this.connection.baseUrl)}${path}`;
  }

  private headers(extra?: Record<string, string>): Record<string, string> {
    const out: Record<string, string> = { ...(extra || {}) };
    if (this.connection.token) out.Authorization = `Bearer ${this.connection.token}`;
    return out;
  }

  async request<T>(path: string, init?: RequestInit): Promise<T> {
    const link = linked(init?.signal);
    let resp: Response;
    let text: string;
    try {
      resp = await reach(this.url(path), {
        ...init,
        signal: link.signal,
        credentials: this.connection.mode === "local" ? "same-origin" : "omit",
        headers: this.headers(init?.body ? { "Content-Type": "application/json" } : undefined),
      });
      if (resp.status === 204) return undefined as T;
      text = await resp.text();
    } finally {
      link.release();
    }
    const parsed = parseJsonObject(text);
    if (!resp.ok) throw toApiError(resp.status, parsed, "http_error", `Actuator answered with an error (${resp.status}).`);
    return parsed as T;
  }

  private post<T>(path: string, body: unknown = {}, signal?: AbortSignal): Promise<T> {
    return this.request<T>(path, { method: "POST", body: JSON.stringify(body), signal });
  }

  version = () => this.request<{ actuator: string; api: string }>("/v0/version");
  doctor = (refresh = false) => this.request<DoctorReport>(`/v0/doctor${refresh ? "?refresh=true" : ""}`);
  projects = () => this.request<{ projects: ProjectSummary[] }>("/v0/projects");
  renameProject = (name: string, to: string) => this.post<{ name: string }>("/v0/projects/rename", { name, to });
  jobs = () => this.request<{ jobs: JobSummary[] }>("/v0/jobs");
  createJob = (body: Record<string, unknown>) => this.post<JobSummary>("/v0/jobs", body);
  cancelJob = (id: string) => this.post<JobSummary>(`/v0/jobs/${encodeURIComponent(id)}/cancel`);
  stopJob = (id: string) => this.post<JobSummary>(`/v0/jobs/${encodeURIComponent(id)}/stop`);
  resumeJob = (id: string) => this.post<JobSummary>(`/v0/jobs/${encodeURIComponent(id)}/resume`);
  convertPlan = (body: Record<string, unknown>, signal?: AbortSignal) => this.post<ConvertPlanResponse>("/v0/convert/plan", body, signal);
  deleteJob = (id: string) => this.request<void>(`/v0/jobs/${encodeURIComponent(id)}`, { method: "DELETE" });
  jobDocuments = (id: string) => this.request<JobDocuments>(`/v0/jobs/${encodeURIComponent(id)}/documents`);
  jobExplain = (id: string) => this.request<ExplainResponse>(`/v0/jobs/${encodeURIComponent(id)}/explain`);
  jobDiff = (id: string) => this.request<ModelDiffReport>(`/v0/jobs/${encodeURIComponent(id)}/diff`);
  regrade = (id: string, body: { verifier?: string }) => this.post<RegradeReport>(`/v0/jobs/${encodeURIComponent(id)}/regrade`, body);
  jobMetrics = (id: string) => this.request<{ rows: Record<string, unknown>[] }>(`/v0/jobs/${encodeURIComponent(id)}/metrics?after=0`);
  jobLog = (id: string) => this.request<{ lines: string[] }>(`/v0/jobs/${encodeURIComponent(id)}/log?after=0`);
  exportOptions = (id: string) => this.request<ExportOptions>(`/v0/jobs/${encodeURIComponent(id)}/export/options`);
  exportQuality = (id: string) => this.request<ExportQuality>(`/v0/jobs/${encodeURIComponent(id)}/quality`);

  async artifactUrl(id: string): Promise<string> {
    const made = await this.post<{ url: string }>(`/v0/jobs/${encodeURIComponent(id)}/artifact/ticket`);
    return new URL(this.url(made.url), window.location.href).href;
  }

  models = () => this.request<ModelsResponse>("/v0/models");
  localModels = () => this.request<LocalModelsResponse>("/v0/local-models");
  providersClis = () => this.request<ProvidersClisResponse>("/v0/providers/clis");
  recipes = () => this.request<RecipeListing>("/v0/recipes");
  fetchPipelineBlocks = () => this.request<PipelineBlocksResponse>("/v0/pipeline/blocks");
  planPipeline = (body: { source_text?: string; doc?: PipelineDocument; operations?: Record<string, unknown>[] }, signal?: AbortSignal) =>
    this.post<PipelinePlanResponse>("/v0/pipeline/plan", body, signal);
  trainOptions = () => this.request<{ options: TrainOption[]; environments?: BuiltinEnvironment[] }>("/v0/train/options");
  jobOptions = (kind: string) => this.request<{ options: TrainOption[] }>(`/v0/jobs/options?kind=${encodeURIComponent(kind)}`);
  dataPreview = (body: Record<string, unknown>) => this.post<DataPreviewResponse>("/v0/data/preview", body);
  trainPreview = (body: Record<string, unknown>) => this.post<TrainPreviewResponse>("/v0/train/preview", body);
  validateRecipe = (sourceText: string, signal?: AbortSignal) => this.post<ValidateResponse>("/v0/validate", { source_text: sourceText }, signal);
  validateRecipePath = (path: string, signal?: AbortSignal) => this.post<ValidateResponse>("/v0/validate", { source_path: path }, signal);
  validatePipeline = (body: Record<string, unknown>, signal?: AbortSignal) => this.post<ValidateResponse>("/v0/validate", body, signal);
  validateRecipeFile = (sourcePath: string, reflection: { reflection_model?: string; reflection_api_base?: string } = {}, signal?: AbortSignal) =>
    this.post<ValidateResponse>("/v0/validate", { source_path: sourcePath, ...reflection }, signal);

  hubModels = (search: string) =>
    this.request<{ models: { id: string; revision: string | null; downloads: number | null; gated: boolean; size_bytes: number | null }[] }>(
      `/v0/hub/models?${new URLSearchParams({ search, filter: "safetensors" }).toString()}`,
    );
  hubDatasets = (search: string) =>
    this.request<{ datasets: { id: string; downloads: number | null; gated: boolean }[] }>(`/v0/hub/datasets?search=${encodeURIComponent(search)}`);
  hubToken = () => this.request<{ saved: boolean; name: string | null }>("/v0/hub/token");
  saveHubToken = (token: string) => this.post<{ saved: boolean; name: string | null }>("/v0/hub/token", { token });
  deleteHubToken = () => this.request<void>("/v0/hub/token", { method: "DELETE" });
  cache = () => this.request<CacheReport>("/v0/cache");
  settings = () => this.request<SettingsState>("/v0/settings");
  saveSettings = (changes: Partial<{ offline: boolean | null; models_folder: string | null; runs_folder: string | null; allow_abliteration: boolean | null; allow_vocab_trim: boolean | null; allow_mcp: boolean | null }>) =>
    this.post<SettingsState>("/v0/settings", changes);
  deleteCachedModel = (id: string) => this.post<CacheReport>("/v0/cache/delete", { id });
  addons = () => this.request<{ addons: AddonInfo[] }>("/v0/addons");
  installAddon = (name: string) => this.post<{ already_installed: boolean }>(`/v0/addons/${encodeURIComponent(name)}/install`);

  chatInfo(params: { artifact?: string; job_id?: string; backend?: string; allow_unisolated_cli?: boolean }) {
    const q = new URLSearchParams();
    if (params.artifact) q.set("artifact", params.artifact);
    if (params.job_id) q.set("job_id", params.job_id);
    if (params.backend) q.set("backend", params.backend);
    if (params.allow_unisolated_cli) q.set("allow_unisolated_cli", "true");
    return this.request<{
      artifact: string;
      backend?: string;
      external?: boolean;
      device?: string | null;
      dtype?: string | null;
      is_adapter: boolean;
      base_model: string | null;
      images: boolean;
      thinking: { offered: boolean; trained: boolean | null };
      steering?: SteeringChatInfo | null;
      reversible_surgery?: boolean;
      warm: boolean;
      context_length?: number | null;
    }>(`/v0/chat?${q.toString()}`);
  }

  unloadChat = () => this.post<{ unloaded: boolean }>("/v0/chat/unload");
  chatThreads = () => this.request<{ threads: ChatThreadSummary[] }>("/v0/chats");
  chatThread = (threadId: string) => this.request<ChatThreadRecord>(`/v0/chats/${encodeURIComponent(threadId)}`);
  saveChatThread = (body: Record<string, unknown>) => this.post<ChatThreadRecord>("/v0/chats", body);
  deleteChatThread = (threadId: string) => this.request<void>(`/v0/chats/${encodeURIComponent(threadId)}`, { method: "DELETE" });
  uploads = () => this.request<{ uploads: UploadRecord[] }>("/v0/uploads");
  datasetRows = (uploadId: string, offset = 0, limit = 50) =>
    this.request<DatasetRowsResponse>(`/v0/datasets/${encodeURIComponent(uploadId)}/rows?${new URLSearchParams({ offset: String(offset), limit: String(limit) }).toString()}`);
  reviewDataset = (uploadId: string, body: { edits?: Record<string, Record<string, unknown>>; rejected?: number[]; golden?: number[]; redact_secrets?: boolean }) =>
    this.post<DatasetReviewResponse>(`/v0/datasets/${encodeURIComponent(uploadId)}/review`, body);
  describeDraft = (body: Record<string, unknown>) => this.post<DescribeDraftResponse>("/v0/describe/draft", body);
  saveDescribeTemplate = (name: string, recipeYaml: string) => this.post<{ name: string; path: string }>("/v0/describe/templates", { name, recipe_yaml: recipeYaml });
  corpusVibeDraft = (body: Record<string, unknown>) => this.post<CorpusVibeDraftResponse>("/v0/corpus/vibe-draft", body);
  corpusPreview = (body: Record<string, unknown>) => this.post<CorpusPreviewResponse>("/v0/corpus/preview", body);
  corpusBuild = (body: Record<string, unknown>) => this.post<JobSummary>("/v0/corpus/build", body);
  corpusPull = (body: Record<string, unknown>) => this.post<JobSummary>("/v0/corpus/pull", body);

  uploadFile(file: File, onProgress?: (fraction: number) => void): Promise<UploadRecord> {
    return new Promise((resolve, reject) => {
      const form = new FormData();
      form.append("file", file);
      const xhr = new XMLHttpRequest();
      xhr.open("POST", this.url("/v0/uploads"), true);
      xhr.withCredentials = this.connection.mode === "local";
      if (this.connection.token) xhr.setRequestHeader("Authorization", `Bearer ${this.connection.token}`);
      xhr.upload.onprogress = (ev) => ev.lengthComputable && onProgress?.(ev.loaded / ev.total);
      const link = linked();
      link.signal.addEventListener("abort", () => xhr.abort());
      xhr.onloadend = () => link.release();
      xhr.onabort = () => reject(new ApiError(0, "aborted", "The app is quitting."));
      xhr.onerror = () => reject(new ApiError(0, "network", "The file could not be sent to Actuator."));
      xhr.onload = () => {
        const parsed = parseJsonObject(xhr.responseText);
        if (xhr.status >= 200 && xhr.status < 300 && parsed) resolve(parsed as unknown as UploadRecord);
        else reject(toApiError(xhr.status, parsed, "upload_failed", "The file was not accepted."));
      };
      if (link.signal.aborted) {
        link.release();
        reject(new ApiError(0, "aborted", "The app is quitting."));
        return;
      }
      xhr.send(form);
    });
  }

  async consumeSse(path: string, options: { method?: "GET" | "POST"; body?: Record<string, unknown>; signal?: AbortSignal; onEvent: (ev: SseEvent) => void }): Promise<void> {
    if (quitting.signal.aborted) return;
    const link = linked(options.signal);
    try {
      const method = options.method || "GET";
      const resp = await reach(this.url(path), {
        method,
        credentials: this.connection.mode === "local" ? "same-origin" : "omit",
        headers: this.headers(method === "POST" ? { "Content-Type": "application/json", Accept: "text/event-stream" } : { Accept: "text/event-stream" }),
        body: options.body ? JSON.stringify(options.body) : undefined,
        signal: link.signal,
      });
      if (!resp.ok) throw toApiError(resp.status, parseJsonObject(await resp.text()), "stream_error", `Actuator answered with an error (${resp.status}).`);
      if (!resp.body) return;
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      const flush = (block: string) => {
        if (!block.trim() || block.startsWith(":")) return;
        let name = "message";
        const data: string[] = [];
        for (const line of block.split(/\r?\n/)) {
          if (line.startsWith("event:")) name = line.slice(6).trim();
          else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
        }
        if (!data.length) return;
        let payload: unknown = data.join("\n");
        try { payload = JSON.parse(payload as string); } catch { /* plain text */ }
        options.onEvent({ event: name, data: payload });
      };
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          for (let at = buffer.indexOf("\n\n"); at !== -1; at = buffer.indexOf("\n\n")) {
            flush(buffer.slice(0, at));
            buffer = buffer.slice(at + 2);
          }
        }
        if (buffer.trim()) flush(buffer);
      } finally {
        reader.releaseLock();
      }
    } finally {
      link.release();
    }
  }
}
