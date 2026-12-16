// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import type {
  AddonInfo,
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
  ProjectSummary,
  ProvidersClisResponse,
  BuiltinEnvironment,
  RegradeReport,
  RecipeListing,
  RefusalRecord,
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

export function loadConnection(): ServerConnection {
  const injected = (window as unknown as { __ACTUATOR_SERVER__?: InjectedServer }).__ACTUATOR_SERVER__;
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<ServerConnection>;
      if (parsed.mode === "remote" && parsed.baseUrl) {
        return { mode: "remote", baseUrl: parsed.baseUrl.replace(/\/+$/, ""), token: parsed.token || "" };
      }
    }
  } catch {
    // Storage unavailable: use the local server.
  }
  if (injected?.baseUrl) {
    return { mode: "local", baseUrl: injected.baseUrl.replace(/\/+$/, ""), token: injected.token || "" };
  }
  return { mode: "local", baseUrl: "", token: "" };
}

/** The server on this computer: the desktop app's own, or the page's origin in a browser. */
export function localConnection(): ServerConnection {
  const injected = (window as unknown as { __ACTUATOR_SERVER__?: InjectedServer }).__ACTUATOR_SERVER__;
  return { mode: "local", baseUrl: (injected?.baseUrl || "").replace(/\/+$/, ""), token: injected?.token || "" };
}

export function saveConnection(conn: ServerConnection): void {
  try {
    if (conn.mode === "local") localStorage.removeItem(STORAGE_KEY);
    else
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ mode: "remote", baseUrl: conn.baseUrl.replace(/\/+$/, ""), token: conn.token }),
      );
  } catch {
    // Storage unavailable: the connection lasts this session.
  }
}

export interface SseEvent {
  event: string;
  data: unknown;
}

/** Quitting (`actuator:quitting`) aborts every request and stream at once, and any started after it. */
const quitting = new AbortController();

export function abortEverything(): void {
  quitting.abort();
}

/** A signal that aborts on the caller's own signal or on quitting; `release` drops the links once the request is done. */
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

/** `fetch`, with a server that cannot be reached at all said plainly: `fetch` itself rejects with
 * the browser's own words then ("Failed to fetch", "Load failed"), which no one should read. An
 * abort (the caller's, or quitting) stays an abort. */
async function reach(url: string, init: RequestInit): Promise<Response> {
  try {
    return await fetch(url, init);
  } catch (err) {
    if ((err as Error)?.name === "AbortError") throw err;
    throw new ApiError(0, "network", "Actuator did not answer.");
  }
}

export class ActuatorClient {
  connection: ServerConnection;

  constructor(connection: ServerConnection) {
    this.connection = connection;
  }

  private url(path: string): string {
    return `${this.connection.baseUrl.replace(/\/+$/, "")}${path}`;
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
    let parsed: Record<string, unknown> | null = null;
    try {
      parsed = text ? (JSON.parse(text) as Record<string, unknown>) : null;
    } catch {
      parsed = null;
    }
    if (!resp.ok) {
      const err = (parsed?.error as { code?: string; reason?: string } | undefined) || {};
      throw new ApiError(
        resp.status,
        err.code || "http_error",
        err.reason || `Actuator answered with an error (${resp.status}).`,
        parsed?.refusal as RefusalRecord | undefined,
      );
    }
    return parsed as T;
  }

  private post<T>(path: string, body: unknown = {}): Promise<T> {
    return this.request<T>(path, { method: "POST", body: JSON.stringify(body) });
  }

  version() {
    return this.request<{ actuator: string; api: string }>("/v0/version");
  }
  doctor(refresh = false) {
    return this.request<DoctorReport>(`/v0/doctor${refresh ? "?refresh=true" : ""}`);
  }
  projects() {
    return this.request<{ projects: ProjectSummary[] }>("/v0/projects");
  }
  renameProject(name: string, to: string) {
    return this.post<{ name: string }>("/v0/projects/rename", { name, to });
  }
  jobs() {
    return this.request<{ jobs: JobSummary[] }>("/v0/jobs");
  }
  createJob(body: Record<string, unknown>) {
    return this.post<JobSummary>("/v0/jobs", body);
  }
  cancelJob(id: string) {
    return this.post<JobSummary>(`/v0/jobs/${encodeURIComponent(id)}/cancel`);
  }
  stopJob(id: string) {
    return this.post<JobSummary>(`/v0/jobs/${encodeURIComponent(id)}/stop`);
  }
  /** Carry on a paused or interrupted conversion, in place: the same job, from its saved place. */
  resumeJob(id: string) {
    return this.post<JobSummary>(`/v0/jobs/${encodeURIComponent(id)}/resume`);
  }
  /** What a conversion would do on this computer, from its own dry run, or why it would not start. */
  convertPlan(body: Record<string, unknown>, signal?: AbortSignal) {
    return this.request<ConvertPlanResponse>("/v0/convert/plan", { method: "POST", body: JSON.stringify(body), signal });
  }
  deleteJob(id: string) {
    return this.request<void>(`/v0/jobs/${encodeURIComponent(id)}`, { method: "DELETE" });
  }
  jobDocuments(id: string) {
    return this.request<JobDocuments>(`/v0/jobs/${encodeURIComponent(id)}/documents`);
  }
  jobExplain(id: string) {
    return this.request<ExplainResponse>(`/v0/jobs/${encodeURIComponent(id)}/explain`);
  }
  jobDiff(id: string) {
    return this.request<ModelDiffReport>(`/v0/jobs/${encodeURIComponent(id)}/diff`);
  }
  /** Scores a finished run's saved held-back answers again with another checker; no model loads. */
  regrade(id: string, body: { verifier?: string }) {
    return this.post<RegradeReport>(`/v0/jobs/${encodeURIComponent(id)}/regrade`, body);
  }
  jobMetrics(id: string) {
    return this.request<{ rows: Record<string, unknown>[] }>(`/v0/jobs/${encodeURIComponent(id)}/metrics?after=0`);
  }
  jobLog(id: string) {
    return this.request<{ lines: string[] }>(`/v0/jobs/${encodeURIComponent(id)}/log?after=0`);
  }
  exportOptions(id: string) {
    return this.request<ExportOptions>(`/v0/jobs/${encodeURIComponent(id)}/export/options`);
  }
  /** How the GGUF files a finished job made compare with the full-size model. */
  exportQuality(id: string) {
    return this.request<ExportQuality>(`/v0/jobs/${encodeURIComponent(id)}/quality`);
  }
  /** A completed export's download, as a full address a browser can fetch, with a ticket the
   * server makes for this download alone, used once within a minute, so the key never goes in an
   * address. Asked for on every server, the page's own too: the server checks the download before
   * it makes one, so a refusal (its files gone, a link among them) comes back here as an
   * `ApiError` the app shows, never as a failed or wrong file in the browser's downloads. */
  async artifactUrl(id: string): Promise<string> {
    const made = await this.post<{ url: string }>(`/v0/jobs/${encodeURIComponent(id)}/artifact/ticket`);
    return new URL(this.url(made.url), window.location.href).href;
  }
  models() {
    return this.request<ModelsResponse>("/v0/models");
  }
  localModels() {
    return this.request<LocalModelsResponse>("/v0/local-models");
  }
  providersClis() {
    return this.request<ProvidersClisResponse>("/v0/providers/clis");
  }
  recipes() {
    return this.request<RecipeListing>("/v0/recipes");
  }
  fetchPipelineBlocks() {
    return this.request<PipelineBlocksResponse>("/v0/pipeline/blocks");
  }
  trainOptions() {
    return this.request<{ options: TrainOption[]; environments?: BuiltinEnvironment[] }>("/v0/train/options");
  }
  /** The settings of every other kind of job, in the same shape as training's. */
  jobOptions(kind: string) {
    return this.request<{ options: TrainOption[] }>(`/v0/jobs/options?kind=${encodeURIComponent(kind)}`);
  }
  dataPreview(body: Record<string, unknown>) {
    return this.post<DataPreviewResponse>("/v0/data/preview", body);
  }
  trainPreview(body: Record<string, unknown>) {
    return this.post<TrainPreviewResponse>("/v0/train/preview", body);
  }
  validateRecipe(sourceText: string, signal?: AbortSignal) {
    return this.request<ValidateResponse>("/v0/validate", {
      method: "POST",
      body: JSON.stringify({ source_text: sourceText }),
      signal,
    });
  }
  /** A recipe file on the server (a catalog recipe), checked as `actuator run` checks it. */
  validateRecipePath(path: string, signal?: AbortSignal) {
    return this.request<ValidateResponse>("/v0/validate", {
      method: "POST",
      body: JSON.stringify({ source_path: path }),
      signal,
    });
  }
  /** A pipeline checked as `actuator run` checks it before it starts, with the run's own
   * overrides (`model`, `data`, `eval_data`); a catalog recipe is named by `recipe`. */
  validatePipeline(body: Record<string, unknown>, signal?: AbortSignal) {
    return this.request<ValidateResponse>("/v0/validate", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    });
  }
  /** A recipe file on the server (a catalog recipe's `path`), checked as `validateRecipe` checks
   * text, with the reflection model a recipe job would run it with (`reflection_model`,
   * `reflection_api_base`), where one is given. */
  validateRecipeFile(
    sourcePath: string,
    reflection: { reflection_model?: string; reflection_api_base?: string } = {},
    signal?: AbortSignal,
  ) {
    return this.request<ValidateResponse>("/v0/validate", {
      method: "POST",
      body: JSON.stringify({ source_path: sourcePath, ...reflection }),
      signal,
    });
  }
  hubModels(search: string) {
    return this.request<{
      models: { id: string; revision: string | null; downloads: number | null; gated: boolean; size_bytes: number | null }[];
    }>(`/v0/hub/models?${new URLSearchParams({ search, filter: "safetensors" }).toString()}`);
  }
  hubDatasets(search: string) {
    return this.request<{ datasets: { id: string; downloads: number | null; gated: boolean }[] }>(
      `/v0/hub/datasets?search=${encodeURIComponent(search)}`,
    );
  }
  hubToken() {
    return this.request<{ saved: boolean; name: string | null }>("/v0/hub/token");
  }
  saveHubToken(token: string) {
    return this.post<{ saved: boolean; name: string | null }>("/v0/hub/token", { token });
  }
  deleteHubToken() {
    return this.request<void>("/v0/hub/token", { method: "DELETE" });
  }
  cache() {
    return this.request<CacheReport>("/v0/cache");
  }
  settings() {
    return this.request<SettingsState>("/v0/settings");
  }
  saveSettings(
    changes: Partial<{
      offline: boolean | null;
      models_folder: string | null;
      runs_folder: string | null;
      allow_abliteration: boolean | null;
      allow_vocab_trim: boolean | null;
      allow_mcp: boolean | null;
    }>,
  ) {
    return this.post<SettingsState>("/v0/settings", changes);
  }
  deleteCachedModel(id: string) {
    return this.post<CacheReport>("/v0/cache/delete", { id });
  }
  addons() {
    return this.request<{ addons: AddonInfo[] }>("/v0/addons");
  }
  installAddon(name: string) {
    return this.post<{ already_installed: boolean }>(`/v0/addons/${encodeURIComponent(name)}/install`);
  }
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
  unloadChat() {
    return this.post<{ unloaded: boolean }>("/v0/chat/unload");
  }
  chatThreads() {
    return this.request<{ threads: ChatThreadSummary[] }>("/v0/chats");
  }
  chatThread(threadId: string) {
    return this.request<ChatThreadRecord>(`/v0/chats/${encodeURIComponent(threadId)}`);
  }
  saveChatThread(body: Record<string, unknown>) {
    return this.post<ChatThreadRecord>("/v0/chats", body);
  }
  deleteChatThread(threadId: string) {
    return this.request<void>(`/v0/chats/${encodeURIComponent(threadId)}`, { method: "DELETE" });
  }
  uploads() {
    return this.request<{ uploads: UploadRecord[] }>("/v0/uploads");
  }
  datasetRows(uploadId: string, offset = 0, limit = 50) {
    const q = new URLSearchParams({ offset: String(offset), limit: String(limit) });
    return this.request<DatasetRowsResponse>(`/v0/datasets/${encodeURIComponent(uploadId)}/rows?${q.toString()}`);
  }
  reviewDataset(
    uploadId: string,
    body: {
      edits?: Record<string, Record<string, unknown>>;
      rejected?: number[];
      golden?: number[];
      redact_secrets?: boolean;
    },
  ) {
    return this.post<DatasetReviewResponse>(`/v0/datasets/${encodeURIComponent(uploadId)}/review`, body);
  }
  describeDraft(body: Record<string, unknown>) {
    return this.post<DescribeDraftResponse>("/v0/describe/draft", body);
  }
  saveDescribeTemplate(name: string, recipeYaml: string) {
    return this.post<{ name: string; path: string }>("/v0/describe/templates", {
      name,
      recipe_yaml: recipeYaml,
    });
  }
  corpusVibeDraft(body: Record<string, unknown>) {
    return this.post<CorpusVibeDraftResponse>("/v0/corpus/vibe-draft", body);
  }
  corpusPreview(body: Record<string, unknown>) {
    return this.post<CorpusPreviewResponse>("/v0/corpus/preview", body);
  }
  corpusBuild(body: Record<string, unknown>) {
    return this.post<JobSummary>("/v0/corpus/build", body);
  }
  corpusPull(body: Record<string, unknown>) {
    return this.post<JobSummary>("/v0/corpus/pull", body);
  }

  uploadFile(file: File, onProgress?: (fraction: number) => void): Promise<UploadRecord> {
    return new Promise((resolve, reject) => {
      const form = new FormData();
      form.append("file", file);
      const xhr = new XMLHttpRequest();
      xhr.open("POST", this.url("/v0/uploads"), true);
      xhr.withCredentials = this.connection.mode === "local";
      if (this.connection.token) xhr.setRequestHeader("Authorization", `Bearer ${this.connection.token}`);
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && onProgress) onProgress(ev.loaded / ev.total);
      };
      const link = linked();
      link.signal.addEventListener("abort", () => xhr.abort());
      xhr.onloadend = () => link.release();
      xhr.onabort = () => reject(new ApiError(0, "aborted", "The app is quitting."));
      xhr.onerror = () => reject(new ApiError(0, "network", "The file could not be sent to Actuator."));
      xhr.onload = () => {
        let parsed: Record<string, unknown> | null = null;
        try {
          parsed = JSON.parse(xhr.responseText) as Record<string, unknown>;
        } catch {
          parsed = null;
        }
        if (xhr.status >= 200 && xhr.status < 300 && parsed) {
          resolve(parsed as unknown as UploadRecord);
        } else {
          const err = (parsed?.error as { code?: string; reason?: string } | undefined) || {};
          reject(
            new ApiError(xhr.status, err.code || "upload_failed", err.reason || "The file was not accepted.", parsed?.refusal as RefusalRecord | undefined),
          );
        }
      };
      if (link.signal.aborted) {
        link.release();
        reject(new ApiError(0, "aborted", "The app is quitting."));
        return;
      }
      xhr.send(form);
    });
  }

  async consumeSse(
    path: string,
    options: {
      method?: "GET" | "POST";
      body?: Record<string, unknown>;
      signal?: AbortSignal;
      onEvent: (ev: SseEvent) => void;
    },
  ): Promise<void> {
    if (quitting.signal.aborted) return;
    const link = linked(options.signal);
    try {
      const method = options.method || "GET";
      const resp = await reach(this.url(path), {
        method,
        credentials: this.connection.mode === "local" ? "same-origin" : "omit",
        headers: this.headers(
          method === "POST"
            ? { "Content-Type": "application/json", Accept: "text/event-stream" }
            : { Accept: "text/event-stream" },
        ),
        body: options.body ? JSON.stringify(options.body) : undefined,
        signal: link.signal,
      });
      if (!resp.ok) {
        const txt = await resp.text();
        let parsed: Record<string, unknown> | null = null;
        try {
          parsed = JSON.parse(txt) as Record<string, unknown>;
        } catch {
          parsed = null;
        }
        const err = (parsed?.error as { code?: string; reason?: string } | undefined) || {};
        throw new ApiError(
          resp.status,
          err.code || "stream_error",
          err.reason || `Actuator answered with an error (${resp.status}).`,
          parsed?.refusal as RefusalRecord | undefined,
        );
      }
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
        if (data.length === 0) return;
        let payload: unknown = data.join("\n");
        try {
          payload = JSON.parse(payload as string);
        } catch {
          // A plain text payload stays text.
        }
        options.onEvent({ event: name, data: payload });
      };
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          let at = buffer.indexOf("\n\n");
          while (at !== -1) {
            flush(buffer.slice(0, at));
            buffer = buffer.slice(at + 2);
            at = buffer.indexOf("\n\n");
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
