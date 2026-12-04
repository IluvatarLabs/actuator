import { useEffect, useState } from "react";
import type { ActuatorClient } from "../api";
import { IconCheck, IconTrash } from "../components/Icons";
import { FIT_META, formatBytes } from "../strings";
import type { DoctorReport, ModelCatalogEntry } from "../types";

interface ModelsViewProps {
  client: ActuatorClient;
  models: ModelCatalogEntry[];
  doctor: DoctorReport | null;
  selectedModel: string;
  onChooseModel: (modelId: string) => void;
}

const TASK_FILTERS = ["all", "chat", "reasoning", "coding", "vision", "fast"] as const;

export function ModelsView({
  client,
  models,
  doctor,
  selectedModel,
  onChooseModel,
}: ModelsViewProps) {
  const [taskFilter, setTaskFilter] = useState<(typeof TASK_FILTERS)[number]>("all");
  const [hubQuery, setHubQuery] = useState("");
  const [hubResults, setHubResults] = useState<
    { id: string; revision: string | null; downloads: number | null; gated: boolean; size_bytes: number | null }[]
  >([]);
  const [hubBusy, setHubBusy] = useState(false);
  const [hubErr, setHubErr] = useState<string | null>(null);
  const [cache, setCache] = useState<{
    size_bytes: number;
    models: { id: string; size_bytes: number; downloaded: string[] }[];
  } | null>(null);

  useEffect(() => {
    client
      .cache()
      .then((res) => setCache({ size_bytes: res.size_bytes, models: res.models }))
      .catch(() => {});
  }, [client]);

  const fitById = new Map((doctor?.models || []).map((m) => [m.id, m]));
  const filtered =
    taskFilter === "all"
      ? models
      : models.filter((m) => (m.tasks || []).includes(taskFilter));

  const searchHub = async () => {
    if (!hubQuery.trim()) return;
    setHubBusy(true);
    setHubErr(null);
    try {
      const res = await client.hubModels(hubQuery.trim(), "safetensors");
      setHubResults(res.models);
    } catch (err) {
      setHubErr((err as Error).message);
    } finally {
      setHubBusy(false);
    }
  };

  const removeCached = async (id: string) => {
    try {
      const updated = (await client.deleteCachedModel(id)) as {
        size_bytes: number;
        models: { id: string; size_bytes: number; downloaded: string[] }[];
      };
      setCache(updated);
    } catch (err) {
      setHubErr((err as Error).message);
    }
  };

  return (
    <div className="workspace-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Starting Models</h1>
          <p className="page-sub">
            Canonical open checkpoints across 0.6B–32B with hardware fit tags, plus live Hugging
            Face search.
          </p>
        </div>
        <div className="segmented segmented-sm">
          {TASK_FILTERS.map((f) => (
            <button
              key={f}
              type="button"
              className={`seg-btn ${taskFilter === f ? "is-active" : ""}`}
              onClick={() => setTaskFilter(f)}
            >
              {f === "all" ? "All" : f[0].toUpperCase() + f.slice(1)}
            </button>
          ))}
        </div>
      </div>

      {/* Curated Catalog Table */}
      <section className="panel panel-flush">
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Size</th>
                <th>Capabilities</th>
                <th>Hardware Fit</th>
                <th className="num">Action</th>
              </tr>
            </thead>
            <tbody>
              {filtered.map((m) => {
                const fit = fitById.get(m.id);
                const fitInfo = fit ? FIT_META[fit.fit] : null;
                const isSelected = selectedModel === m.id;
                return (
                  <tr key={m.id}>
                    <td>
                      <div className="stack-xs">
                        <strong>{m.name || m.id}</strong>
                        <span className="muted">
                          <code>{m.id}</code>
                          {m.gated ? " · Gated" : ""}
                        </span>
                        {m.note && <span className="muted">{m.note}</span>}
                      </div>
                    </td>
                    <td className="num">{m.size_label || `${(m.parameters / 1e9).toFixed(1)}B`}</td>
                    <td>
                      <div className="pill-row">
                        {(m.tasks || []).map((t) => (
                          <span key={t} className="pill">
                            {t}
                          </span>
                        ))}
                      </div>
                    </td>
                    <td>
                      <div className="stack-xs">
                        {fitInfo ? (
                          <span className={`pill pill-${fitInfo.tone}`}>{fitInfo.label}</span>
                        ) : (
                          <span className="muted">
                            {m.min_vram_gib ? `${m.min_vram_gib} GB GPU` : "—"}
                            {m.recommended_mac_gb ? ` · ${m.recommended_mac_gb} GB Mac` : ""}
                          </span>
                        )}
                        {fit?.downloaded && (
                          <span className="status-inline status-good">
                            <IconCheck size={12} /> Downloaded
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="num">
                      <button
                        type="button"
                        className={`btn btn-sm ${isSelected ? "btn-primary" : "btn-secondary"}`}
                        onClick={() => onChooseModel(m.id)}
                      >
                        {isSelected ? "Selected" : "Use in Setup"}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Search Any Hugging Face Model */}
      <section className="panel">
        <h2>Search Any Hugging Face Checkpoint</h2>
        <div className="search-row">
          <input
            className="input"
            placeholder="Search any Hugging Face model (e.g. Qwen3, Llama-3, Gemma, DeepSeek)..."
            value={hubQuery}
            onChange={(e) => setHubQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") void searchHub();
            }}
          />
          <button
            type="button"
            className="btn btn-secondary"
            disabled={hubBusy}
            onClick={() => void searchHub()}
          >
            {hubBusy ? "Searching..." : "Search Hub"}
          </button>
        </div>
        {hubErr && <div className="banner banner-warn">{hubErr}</div>}
        {hubResults.length > 0 && (
          <div className="compact-list">
            {hubResults.slice(0, 8).map((item) => (
              <div key={item.id} className="list-select-row">
                <div>
                  <strong>{item.id}</strong>
                  <span className="muted">
                    {item.size_bytes ? ` · ${formatBytes(item.size_bytes)}` : ""}
                    {item.downloads ? ` · ${item.downloads.toLocaleString()} downloads` : ""}
                    {item.gated ? " · Gated" : ""}
                  </span>
                </div>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() =>
                    onChooseModel(item.revision ? `${item.id}@${item.revision}` : item.id)
                  }
                >
                  Use Model
                </button>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Downloaded Local Cache */}
      {cache && cache.models.length > 0 && (
        <section className="panel">
          <div className="panel-head">
            <h2>Downloaded Local Models</h2>
            <span className="muted">Total cache: {formatBytes(cache.size_bytes)}</span>
          </div>
          <div className="compact-list">
            {cache.models.map((item) => (
              <div key={item.id} className="list-select-row">
                <div>
                  <strong>{item.id}</strong>
                  <span className="muted"> · {formatBytes(item.size_bytes)}</span>
                </div>
                <div className="btn-group">
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => onChooseModel(item.id)}
                  >
                    Use
                  </button>
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    title="Remove from local cache"
                    onClick={() => void removeCached(item.id)}
                  >
                    <IconTrash size={14} />
                  </button>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
