import type {
  AddonInfo,
  ChatMessage,
  DataPreviewResponse,
  DoctorReport,
  ExplainResponse,
  JobDocuments,
  JobSummary,
  LocalModelsResponse,
  ModelsResponse,
  ProjectSummary,
  RecipeListing,
  RefusalRecord,
  ServerConnection,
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

export function loadConnection(): ServerConnection {
  // Desktop Tauri shell can inject initial local backend connection info.
  const injected = (window as unknown as { __ACTUATOR_SERVER__?: { baseUrl?: string; token?: string } })
    .__ACTUATOR_SERVER__;
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<ServerConnection>;
      if (parsed.mode === "remote" && parsed.baseUrl) {
        return {
          mode: "remote",
          baseUrl: parsed.baseUrl.replace(/\/+$/, ""),
          token: parsed.token || "",
        };
      }
    }
  } catch {
    // Ignore unavailable storage.
  }
  if (injected?.baseUrl) {
    return {
      mode: "local",
      baseUrl: injected.baseUrl.replace(/\/+$/, ""),
      token: injected.token || "",
    };
  }
  return { mode: "local", baseUrl: "", token: "" };
}

export function saveConnection(conn: ServerConnection): void {
  try {
    if (conn.mode === "local") {
      localStorage.removeItem(STORAGE_KEY);
    } else {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({
          mode: "remote",
          baseUrl: conn.baseUrl.replace(/\/+$/, ""),
          token: conn.token,
        }),
      );
    }
  } catch {
    // Ignore storage errors.
  }
}

export interface SseEvent {
  event: string;
  data: unknown;
}

export class ActuatorClient {
  connection: ServerConnection;

  constructor(connection: ServerConnection) {
    this.connection = connection;
  }

  private url(path: string): string {
    const base = this.connection.baseUrl.replace(/\/+$/, "");
    return `${base}${path}`;
  }

  private headers(extra?: Record<string, string>): Record<string, string> {
    const out: Record<string, string> = { ...(extra || {}) };
    if (this.connection.token) {
      out.Authorization = `Bearer ${this.connection.token}`;
    }
    return out;
  }

  async request<T>(path: string, init?: RequestInit): Promise<T> {
    const headers = this.headers(
      init?.body && !(init.body instanceof FormData)
        ? { "Content-Type": "application/json" }
        : undefined,
    );
    const resp = await fetch(this.url(path), {
      ...init,
      credentials: this.connection.mode === "local" ? "same-origin" : "omit",
      headers: { ...headers, ...(init?.headers as Record<string, string> | undefined) },
    });
    if (resp.status === 204) {
      return undefined as T;
    }
    const text = await resp.text();
    let parsed: Record<string, unknown> | null = null;
    try {
      parsed = text ? (JSON.parse(text) as Record<string, unknown>) : null;
    } catch {
      parsed = null;
    }
    if (!resp.ok) {
      const errObj = (parsed?.error as { code?: string; reason?: string } | undefined) || {};
      const refusal = parsed?.refusal as RefusalRecord | undefined;
      throw new ApiError(
        resp.status,
        errObj.code || "http_error",
        errObj.reason || text || `Request failed (${resp.status})`,
        refusal,
      );
    }
    return parsed as T;
  }

  // ------------------------------------------------------------------ core endpoints
  version() {
    return this.request<{ actuator: string; api: string; streaming?: boolean; features?: string[] }>(
      "/v0/version",
    );
  }

  doctor(refresh = false) {
    return this.request<DoctorReport>(`/v0/doctor${refresh ? "?refresh=true" : ""}`);
  }

  projects() {
    return this.request<{ projects: ProjectSummary[] }>("/v0/projects");
  }

  renameProject(name: string, to: string) {
    return this.request<{ name: string; previous: string; count: number }>("/v0/projects/rename", {
      method: "POST",
      body: JSON.stringify({ name, to }),
    });
  }

  jobs(project?: string) {
    const q = project ? `?project=${encodeURIComponent(project)}` : "";
    return this.request<{ jobs: JobSummary[]; quarantined?: unknown[] }>(`/v0/jobs${q}`);
  }

  job(id: string) {
    return this.request<JobSummary>(`/v0/jobs/${encodeURIComponent(id)}`);
  }

  createJob(body: Record<string, unknown>) {
    return this.request<JobSummary>("/v0/jobs", {
      method: "POST",
      body: JSON.stringify(body),
    });
  }

  cancelJob(id: string) {
    return this.request<JobSummary>(`/v0/jobs/${encodeURIComponent(id)}/cancel`, {
      method: "POST",
      body: "{}",
    });
  }

  stopJob(id: string) {
    return this.request<JobSummary>(`/v0/jobs/${encodeURIComponent(id)}/stop`, {
      method: "POST",
      body: "{}",
    });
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

  jobMetrics(id: string, after = 0) {
    return this.request<{ rows: Record<string, unknown>[]; next: number }>(
      `/v0/jobs/${encodeURIComponent(id)}/metrics?after=${after}`,
    );
  }

  jobLog(id: string, after = 0) {
    return this.request<{ lines: string[]; next: number }>(
      `/v0/jobs/${encodeURIComponent(id)}/log?after=${after}`,
    );
  }

  models() {
    return this.request<ModelsResponse>("/v0/models");
  }

  localModels() {
    return this.request<LocalModelsResponse>("/v0/local-models");
  }

  recipes() {
    return this.request<RecipeListing>("/v0/recipes");
  }

  exportTypes() {
    return this.request<{ default: string; gguf: { type: string; label: string }[] }>(
      "/v0/export/types",
    );
  }

  dataPreview(body: Record<string, unknown>) {
    return this.request<DataPreviewResponse>("/v0/data/preview", {
      method: "POST",
      body: JSON.stringify(body),
    });
  }

  trainPreview(body: Record<string, unknown>) {
    return this.request<TrainPreviewResponse>("/v0/train/preview", {
      method: "POST",
      body: JSON.stringify(body),
    });
  }

  validateRecipe(body: { source_text?: string; source_path?: string }) {
    return this.request<ValidateResponse>("/v0/validate", {
      method: "POST",
      body: JSON.stringify(body),
    });
  }

  hubModels(search: string, filter?: string) {
    const params = new URLSearchParams({ search });
    if (filter) params.set("filter", filter);
    return this.request<{
      models: {
        id: string;
        revision: string | null;
        downloads: number | null;
        likes: number | null;
        gated: boolean;
        parameters: number | null;
        size_bytes: number | null;
      }[];
    }>(`/v0/hub/models?${params.toString()}`);
  }

  hubDatasets(search: string) {
    return this.request<{
      datasets: {
        id: string;
        revision: string | null;
        downloads: number | null;
        likes: number | null;
        gated: boolean;
      }[];
    }>(`/v0/hub/datasets?search=${encodeURIComponent(search)}`);
  }

  hubDatasetParts(id: string, revision?: string) {
    const params = new URLSearchParams({ id });
    if (revision) params.set("revision", revision);
    return this.request<{ configs: { config: string; splits: string[] }[] }>(
      `/v0/hub/datasets/parts?${params.toString()}`,
    );
  }

  hubToken() {
    return this.request<{ saved: boolean; name: string | null }>("/v0/hub/token");
  }

  saveHubToken(token: string) {
    return this.request<{ saved: boolean; name: string | null }>("/v0/hub/token", {
      method: "POST",
      body: JSON.stringify({ token }),
    });
  }

  deleteHubToken() {
    return this.request<void>("/v0/hub/token", { method: "DELETE" });
  }

  cache() {
    return this.request<{
      cache: string;
      size_bytes: number;
      models: { id: string; size_bytes: number; revisions: string[]; downloaded: string[] }[];
      disks: {
        downloads: { path: string; free_bytes: number; total_bytes: number };
        jobs: { path: string; free_bytes: number; total_bytes: number };
      };
    }>("/v0/cache");
  }

  deleteCachedModel(id: string) {
    return this.request<Record<string, unknown>>("/v0/cache/delete", {
      method: "POST",
      body: JSON.stringify({ id }),
    });
  }

  addons() {
    return this.request<{ addons: AddonInfo[] }>("/v0/addons");
  }

  installAddon(name: string) {
    return this.request<{
      addon: string;
      status: string;
      already_installed: boolean;
      install_id: string | null;
    }>(`/v0/addons/${encodeURIComponent(name)}/install`, { method: "POST", body: "{}" });
  }

  chatInfo(params: { artifact?: string; job_id?: string }) {
    const q = new URLSearchParams();
    if (params.artifact) q.set("artifact", params.artifact);
    if (params.job_id) q.set("job_id", params.job_id);
    return this.request<{
      artifact: string;
      is_adapter: boolean;
      base_model: string | null;
      images: boolean;
      thinking: { offered: boolean; trained: boolean | null };
      warm: boolean;
    }>(`/v0/chat?${q.toString()}`);
  }

  unloadChat() {
    return this.request<{ unloaded: boolean }>("/v0/chat/unload", { method: "POST", body: "{}" });
  }

  // ------------------------------------------------------------------ multipart binary upload
  uploadFile(
    file: File,
    project?: string,
    onProgress?: (fraction: number) => void,
  ): Promise<UploadRecord> {
    return new Promise((resolve, reject) => {
      const form = new FormData();
      form.append("file", file);
      if (project) form.append("project", project);

      const xhr = new XMLHttpRequest();
      xhr.open("POST", this.url("/v0/uploads"), true);
      xhr.withCredentials = this.connection.mode === "local";
      if (this.connection.token) {
        xhr.setRequestHeader("Authorization", `Bearer ${this.connection.token}`);
      }
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && onProgress) {
          onProgress(ev.loaded / ev.total);
        }
      };
      xhr.onerror = () => reject(new ApiError(0, "network", "Upload failed due to network error."));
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
          const errObj = (parsed?.error as { code?: string; reason?: string } | undefined) || {};
          reject(
            new ApiError(
              xhr.status,
              errObj.code || "upload_failed",
              errObj.reason || xhr.responseText || `Upload failed (${xhr.status})`,
            ),
          );
        }
      };
      xhr.send(form);
    });
  }

  // ------------------------------------------------------------------ SSE streaming helpers
  async consumeSse(
    path: string,
    options: {
      method?: "GET" | "POST";
      body?: Record<string, unknown>;
      signal?: AbortSignal;
      onEvent: (ev: SseEvent) => void;
    },
  ): Promise<void> {
    const method = options.method || "GET";
    const resp = await fetch(this.url(path), {
      method,
      credentials: this.connection.mode === "local" ? "same-origin" : "omit",
      headers: this.headers(
        method === "POST"
          ? { "Content-Type": "application/json", Accept: "text/event-stream" }
          : { Accept: "text/event-stream" },
      ),
      body: options.body ? JSON.stringify(options.body) : undefined,
      signal: options.signal,
    });

    if (!resp.ok) {
      const txt = await resp.text();
      let parsed: Record<string, unknown> | null = null;
      try {
        parsed = JSON.parse(txt) as Record<string, unknown>;
      } catch {
        parsed = null;
      }
      const errObj = (parsed?.error as { code?: string; reason?: string } | undefined) || {};
      throw new ApiError(
        resp.status,
        errObj.code || "stream_error",
        errObj.reason || txt || `Stream failed (${resp.status})`,
      );
    }

    if (!resp.body) return;
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    const flushBlock = (block: string) => {
      if (!block.trim() || block.startsWith(":")) return;
      let eventName = "message";
      const dataLines: string[] = [];
      for (const rawLine of block.split(/\r?\n/)) {
        if (rawLine.startsWith(":")) continue;
        if (rawLine.startsWith("event:")) {
          eventName = rawLine.slice(6).trim();
        } else if (rawLine.startsWith("data:")) {
          dataLines.push(rawLine.slice(5).trimStart());
        }
      }
      if (dataLines.length === 0) return;
      const joined = dataLines.join("\n");
      let data: unknown = joined;
      try {
        data = JSON.parse(joined);
      } catch {
        // Keep string payload if not JSON.
      }
      options.onEvent({ event: eventName, data });
    };

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let splitIdx = buffer.indexOf("\n\n");
        while (splitIdx !== -1) {
          const block = buffer.slice(0, splitIdx);
          buffer = buffer.slice(splitIdx + 2);
          flushBlock(block);
          splitIdx = buffer.indexOf("\n\n");
        }
      }
      if (buffer.trim()) {
        flushBlock(buffer);
      }
    } finally {
      reader.releaseLock();
    }
  }

  streamChat(
    params: {
      artifact?: string;
      job_id?: string;
      messages: ChatMessage[];
      compare?: boolean;
      original_messages?: ChatMessage[];
      compare_model?: string;
      temperature?: number;
      max_tokens?: number;
      thinking?: boolean | null;
    },
    onEvent: (ev: SseEvent) => void,
    signal?: AbortSignal,
  ) {
    const endpoint = params.compare ? "/v0/chat/compare/stream" : "/v0/chat/stream";
    return this.consumeSse(endpoint, {
      method: "POST",
      body: params as unknown as Record<string, unknown>,
      onEvent,
      signal,
    });
  }
}
