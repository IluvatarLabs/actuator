import { useEffect, useRef, useState } from "react";
import type { ActuatorClient } from "../api";
import {
  GOAL_OPTIONS,
  PRESET_OPTIONS,
  SHAPE_LABELS,
  TARGET_LABELS,
  describeRefusal,
  formatBytes,
} from "../strings";
import type {
  AddonInfo,
  DataPreviewResponse,
  DoctorReport,
  LocalModelsResponse,
  ModelCatalogEntry,
  RemedyItem,
  SetupDraft,
  TrainPreviewResponse,
} from "../types";
import { IconAlert, IconCheck, IconPlay, IconPlus, IconTrash, IconUpload } from "../components/Icons";

interface SetupViewProps {
  client: ActuatorClient;
  draft: SetupDraft;
  onChangeDraft: (patch: Partial<SetupDraft>) => void;
  models: ModelCatalogEntry[];
  doctor: DoctorReport | null;
  addons: AddonInfo[];
  preview: TrainPreviewResponse | null;
  previewLoading: boolean;
  onRequestAddon: (addonName: string, onReady?: () => void) => void;
  onOpenModels: () => void;
  onOpenServer: () => void;
  onStartTrain: () => Promise<void>;
  onStartGenerateDocs: () => Promise<void>;
  submitting: boolean;
  submitError: string | null;
}

const SAMPLE_QA = [
  {
    id: "s1",
    system: "You are a concise support assistant for Boreal Field Sensors.",
    prompt: "How do I reset my sensor hub to factory defaults?",
    completion: "Hold the recessed reset button on the back panel for 8 seconds until the status LED blinks amber twice, then release.",
  },
  {
    id: "s2",
    system: "You are a concise support assistant for Boreal Field Sensors.",
    prompt: "What is the warranty period for commercial deployments?",
    completion: "Commercial deployments include a 3-year hardware replacement warranty and next-business-day advance shipping.",
  },
  {
    id: "s3",
    system: "You are a concise support assistant for Boreal Field Sensors.",
    prompt: "Can the gateway operate without cloud connectivity?",
    completion: "Yes. Enable Local Relay Mode in Settings to stream telemetry directly to your local MQTT broker over LAN.",
  },
];

export function qaPairsToJsonl(pairs: SetupDraft["qaPairs"]): string {
  return pairs
    .filter((p) => p.prompt.trim() || p.completion.trim())
    .map((p) => {
      if (p.system.trim()) {
        return JSON.stringify({
          messages: [
            { role: "system", content: p.system.trim() },
            { role: "user", content: p.prompt.trim() },
            { role: "assistant", content: p.completion.trim() },
          ],
        });
      }
      return JSON.stringify({ prompt: p.prompt.trim(), completion: p.completion.trim() });
    })
    .join("\n");
}

export function SetupView({
  client,
  draft,
  onChangeDraft,
  models,
  doctor,
  addons,
  preview,
  previewLoading,
  onRequestAddon,
  onOpenModels,
  onOpenServer,
  onStartTrain,
  onStartGenerateDocs,
  submitting,
  submitError,
}: SetupViewProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const docInputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploadPct, setUploadPct] = useState<number | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [dataPreview, setDataPreview] = useState<DataPreviewResponse | null>(null);
  const [dataPreviewErr, setDataPreviewErr] = useState<string | null>(null);

  // Hub dataset search
  const [hubQuery, setHubQuery] = useState("");
  const [hubResults, setHubResults] = useState<
    { id: string; revision: string | null; downloads: number | null; gated: boolean }[]
  >([]);
  const [hubSearching, setHubSearching] = useState(false);

  // Local models auto-detection for Documents -> Examples
  const [localModels, setLocalModels] = useState<LocalModelsResponse | null>(null);

  useEffect(() => {
    if (draft.inputMode !== "documents") return;
    let active = true;
    client
      .localModels()
      .then((res) => {
        if (!active) return;
        setLocalModels(res);
        if (!draft.docLocalModel && res.recommended) {
          onChangeDraft({
            docLocalModel: res.recommended.spec || res.recommended.id,
            docBackend: res.recommended.backend,
            docEndpoint: res.recommended.endpoint || "http://127.0.0.1:11434",
          });
        }
      })
      .catch(() => {
        // Non-fatal if offline or no local server running.
      });
    return () => {
      active = false;
    };
  }, [draft.inputMode, client]);

  // Live data preview when input changes
  useEffect(() => {
    let cancelled = false;
    const timer = setTimeout(async () => {
      const payload: Record<string, unknown> = {
        columns: Object.keys(draft.columns).length > 0 ? draft.columns : undefined,
        goal: draft.goal === "auto" ? undefined : draft.goal,
      };
      if (draft.inputMode === "upload" && draft.uploadedFile) {
        if (draft.uploadedFile.kind === "document") {
          setDataPreview(null);
          return;
        }
        payload.source = draft.uploadedFile.path;
      } else if (draft.inputMode === "paste") {
        const text =
          draft.pasteSubMode === "qa" ? qaPairsToJsonl(draft.qaPairs) : draft.rawText.trim();
        if (!text) {
          setDataPreview(null);
          setDataPreviewErr(null);
          return;
        }
        payload.source_text = text;
        payload.source_name = draft.pasteSubMode === "qa" ? "examples.jsonl" : draft.rawFormat;
      } else if (draft.inputMode === "hub" && draft.hubDataset.trim()) {
        payload.source = draft.hubDataset.trim();
      } else {
        setDataPreview(null);
        setDataPreviewErr(null);
        return;
      }

      try {
        const res = await client.dataPreview(payload);
        if (!cancelled) {
          setDataPreview(res);
          setDataPreviewErr(null);
        }
      } catch (err) {
        if (!cancelled) {
          setDataPreview(null);
          setDataPreviewErr((err as Error).message);
        }
      }
    }, 280);
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [
    client,
    draft.inputMode,
    draft.pasteSubMode,
    draft.uploadedFile,
    draft.qaPairs,
    draft.rawText,
    draft.rawFormat,
    draft.hubDataset,
    draft.columns,
    draft.goal,
  ]);

  const handleUpload = async (file: File, target: "dataset" | "document") => {
    setUploadError(null);
    setUploadPct(0.05);
    try {
      const record = await client.uploadFile(file, draft.project, (p) => setUploadPct(p));
      if (target === "document" || record.kind === "document") {
        onChangeDraft({
          uploadedDoc: record,
          inputMode: "documents",
          project: draft.project || record.filename.replace(/\.[^.]+$/, ""),
        });
      } else {
        onChangeDraft({
          uploadedFile: record,
          inputMode: "upload",
          project: draft.project || record.filename.replace(/\.[^.]+$/, ""),
        });
      }
    } catch (err) {
      setUploadError((err as Error).message);
    } finally {
      setUploadPct(null);
    }
  };

  const searchHub = async () => {
    if (!hubQuery.trim()) return;
    setHubSearching(true);
    try {
      const res = await client.hubDatasets(hubQuery.trim());
      setHubResults(res.datasets);
    } catch (err) {
      setDataPreviewErr((err as Error).message);
    } finally {
      setHubSearching(false);
    }
  };

  const applyRemedy = (remedy: RemedyItem) => {
    if (remedy.recipe) {
      if (remedy.recipe === "low-memory") {
        onChangeDraft({ preset: "low-memory", adaptation: "qlora" });
      } else if (
        remedy.recipe === "fast" ||
        remedy.recipe === "balanced" ||
        remedy.recipe === "best"
      ) {
        onChangeDraft({ preset: remedy.recipe });
      }
    } else if (remedy.set) {
      onChangeDraft({ overrides: { ...draft.overrides, ...remedy.set } });
    } else if (remedy.choose === "model") {
      onOpenModels();
    } else if (remedy.choose === "data") {
      fileInputRef.current?.click();
    } else if (remedy.choose === "reward") {
      onChangeDraft({ goal: "reward" });
    }
  };

  const documentsAddon = addons.find((a) => a.name === "documents");
  const fitByModel = new Map((doctor?.models || []).map((m) => [m.id, m]));
  const refused = preview?.refused;
  const refusedCopy = refused ? describeRefusal(refused) : null;

  const canTrain =
    draft.inputMode === "documents"
      ? Boolean(draft.uploadedDoc && draft.docLocalModel)
      : (draft.inputMode === "upload" && Boolean(draft.uploadedFile)) ||
        (draft.inputMode === "paste" &&
          (draft.pasteSubMode === "qa"
            ? draft.qaPairs.some((p) => p.prompt.trim() && p.completion.trim())
            : Boolean(draft.rawText.trim()))) ||
        (draft.inputMode === "hub" && Boolean(draft.hubDataset.trim()));

  return (
    <div className="workspace-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Setup Training</h1>
          <p className="page-sub">
            Drop examples, choose a starting model, and review the live fit before starting.
          </p>
        </div>
        <div className="header-actions">
          <label className="inline-project-input">
            <span className="muted">Project</span>
            <input
              className="input input-sm"
              placeholder="Project name"
              value={draft.project}
              onChange={(e) => onChangeDraft({ project: e.target.value })}
            />
          </label>
          {draft.inputMode === "documents" ? (
            <button
              type="button"
              className="btn btn-primary"
              disabled={!canTrain || submitting}
              onClick={() => {
                if (documentsAddon && !documentsAddon.installed) {
                  onRequestAddon("documents", () => void onStartGenerateDocs());
                } else {
                  void onStartGenerateDocs();
                }
              }}
            >
              <IconPlay size={14} />
              {submitting ? "Starting..." : "Generate Examples"}
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-primary"
              disabled={!canTrain || submitting}
              onClick={() => void onStartTrain()}
            >
              <IconPlay size={14} />
              {submitting ? "Starting..." : "Start Training"}
            </button>
          )}
        </div>
      </div>

      {submitError && <div className="banner banner-bad">{submitError}</div>}

      {/* Structured Refusal Banner with Clickable Remedy Buttons */}
      {refused && refusedCopy && (
        <div className="refusal-panel" role="alert">
          <div className="refusal-head">
            <IconAlert size={17} />
            <strong>{refusedCopy.title}</strong>
          </div>
          <p className="refusal-body">{refusedCopy.body}</p>
          <div className="remedy-row">
            {(refused.remedies || []).map((rem, idx) => {
              const label = rem.recipe
                ? `Apply ${rem.recipe}`
                : rem.choose === "model"
                  ? "Choose Another Model"
                  : rem.choose === "data"
                    ? "Choose Other Examples"
                    : rem.choose === "reward"
                      ? "Configure Reward / Judge"
                      : rem.set
                        ? `Set ${Object.entries(rem.set)
                            .map(([k, v]) => `${k}=${String(v)}`)
                            .join(", ")}`
                        : null;
              if (!label) return null;
              return (
                <button
                  key={idx}
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => applyRemedy(rem)}
                >
                  {label}
                </button>
              );
            })}
            {(refused.code === "gated_model" || refused.code === "hub_denied") && (
              <button type="button" className="btn btn-secondary btn-sm" onClick={onOpenServer}>
                Sign In to Hugging Face
              </button>
            )}
            {refused.code === "out_of_memory" && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => onChangeDraft({ preset: "low-memory", adaptation: "qlora" })}
              >
                Switch to 4-bit QLoRA
              </button>
            )}
          </div>
        </div>
      )}

      {/* 1. Data Source Section */}
      <section className="panel">
        <div className="panel-head">
          <h2>Training Data</h2>
          <div className="segmented" role="tablist" aria-label="Data input mode">
            {(
              [
                ["upload", "Upload File"],
                ["paste", "Q&A / Paste"],
                ["hub", "Hugging Face"],
                ["documents", "Documents → Examples"],
              ] as const
            ).map(([mode, label]) => (
              <button
                key={mode}
                type="button"
                role="tab"
                aria-selected={draft.inputMode === mode}
                className={`seg-btn ${draft.inputMode === mode ? "is-active" : ""}`}
                onClick={() => onChangeDraft({ inputMode: mode })}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {draft.inputMode === "upload" && (
          <div className="stack-md">
            <div
              className={`dropzone ${dragging ? "is-dragging" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                const file = e.dataTransfer.files?.[0];
                if (file) void handleUpload(file, "dataset");
              }}
            >
              <input
                ref={fileInputRef}
                type="file"
                hidden
                accept=".jsonl,.json,.csv,.parquet,.txt,.md,.pdf,.docx,.pptx,.xlsx"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) void handleUpload(file, "dataset");
                }}
              />
              <IconUpload size={20} className="muted" />
              <div className="dropzone-copy">
                <strong>Drop a dataset or document here</strong>
                <span className="muted">
                  Supports JSONL, JSON, CSV, Parquet (binary streaming), TXT, PDF, DOCX, PPTX, XLSX
                </span>
              </div>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => fileInputRef.current?.click()}
              >
                Choose File
              </button>
            </div>

            {uploadPct !== null && (
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${Math.round(uploadPct * 100)}%` }} />
              </div>
            )}
            {uploadError && <div className="banner banner-bad">{uploadError}</div>}
            {draft.uploadedFile && (
              <div className="file-pill">
                <IconCheck size={15} className="tone-good" />
                <strong>{draft.uploadedFile.filename}</strong>
                <span className="muted">{formatBytes(draft.uploadedFile.size_bytes)}</span>
                <span className="muted">· uploaded cleanly</span>
                <button
                  type="button"
                  className="btn btn-ghost btn-sm"
                  onClick={() => onChangeDraft({ uploadedFile: null })}
                >
                  Clear
                </button>
              </div>
            )}
          </div>
        )}

        {draft.inputMode === "paste" && (
          <div className="stack-md">
            <div className="row-between">
              <div className="segmented segmented-sm">
                <button
                  type="button"
                  className={`seg-btn ${draft.pasteSubMode === "qa" ? "is-active" : ""}`}
                  onClick={() => onChangeDraft({ pasteSubMode: "qa" })}
                >
                  Q&A Pair Editor
                </button>
                <button
                  type="button"
                  className={`seg-btn ${draft.pasteSubMode === "raw" ? "is-active" : ""}`}
                  onClick={() => onChangeDraft({ pasteSubMode: "raw" })}
                >
                  Raw JSONL / CSV / Text
                </button>
              </div>
              {draft.pasteSubMode === "qa" && (
                <div className="btn-group">
                  <button
                    type="button"
                    className="btn btn-ghost btn-sm"
                    onClick={() => onChangeDraft({ qaPairs: SAMPLE_QA })}
                  >
                    Load Sample
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() =>
                      onChangeDraft({
                        qaPairs: [
                          ...draft.qaPairs,
                          {
                            id: `qa-${Date.now()}`,
                            system: draft.qaPairs[0]?.system || "",
                            prompt: "",
                            completion: "",
                          },
                        ],
                      })
                    }
                  >
                    <IconPlus size={14} />
                    Add Example
                  </button>
                </div>
              )}
            </div>

            {draft.pasteSubMode === "qa" ? (
              <div className="qa-editor">
                {draft.qaPairs.map((pair, index) => (
                  <div key={pair.id} className="qa-row">
                    <div className="qa-row-head">
                      <span className="muted">Example {index + 1}</span>
                      {draft.qaPairs.length > 1 && (
                        <button
                          type="button"
                          className="icon-btn-subtle"
                          aria-label={`Remove example ${index + 1}`}
                          onClick={() =>
                            onChangeDraft({
                              qaPairs: draft.qaPairs.filter((p) => p.id !== pair.id),
                            })
                          }
                        >
                          <IconTrash size={14} />
                        </button>
                      )}
                    </div>
                    <div className="qa-fields">
                      <textarea
                        className="input textarea-sm"
                        rows={2}
                        placeholder="User prompt / question..."
                        value={pair.prompt}
                        onChange={(e) =>
                          onChangeDraft({
                            qaPairs: draft.qaPairs.map((p) =>
                              p.id === pair.id ? { ...p, prompt: e.target.value } : p,
                            ),
                          })
                        }
                      />
                      <textarea
                        className="input textarea-sm"
                        rows={2}
                        placeholder="Ideal assistant answer..."
                        value={pair.completion}
                        onChange={(e) =>
                          onChangeDraft({
                            qaPairs: draft.qaPairs.map((p) =>
                              p.id === pair.id ? { ...p, completion: e.target.value } : p,
                            ),
                          })
                        }
                      />
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="stack-sm">
                <div className="row-between">
                  <span className="muted">Format</span>
                  <select
                    className="input input-sm"
                    style={{ width: 170 }}
                    value={draft.rawFormat}
                    onChange={(e) =>
                      onChangeDraft({ rawFormat: e.target.value as SetupDraft["rawFormat"] })
                    }
                  >
                    <option value="source.jsonl">JSON Lines (.jsonl)</option>
                    <option value="source.csv">CSV (.csv)</option>
                    <option value="source.txt">Plain Text (.txt)</option>
                  </select>
                </div>
                <textarea
                  className="input mono-area"
                  rows={7}
                  placeholder={'{"prompt": "Summarize the quarterly operations report", "completion": "..."}'}
                  value={draft.rawText}
                  onChange={(e) => onChangeDraft({ rawText: e.target.value })}
                />
              </div>
            )}
          </div>
        )}

        {draft.inputMode === "hub" && (
          <div className="stack-md">
            <div className="search-row">
              <input
                className="input"
                placeholder="Search Hugging Face datasets (e.g. gsm8k, ultrafeedback, alpaca)..."
                value={hubQuery}
                onChange={(e) => setHubQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void searchHub();
                }}
              />
              <button
                type="button"
                className="btn btn-secondary"
                disabled={hubSearching}
                onClick={() => void searchHub()}
              >
                {hubSearching ? "Searching..." : "Search Hub"}
              </button>
            </div>
            <label className="field">
              <span>Dataset ID (owner/name or owner/name/config/split@revision)</span>
              <input
                className="input"
                placeholder="HuggingFaceH4/ultrafeedback_binarized"
                value={draft.hubDataset}
                onChange={(e) => onChangeDraft({ hubDataset: e.target.value })}
              />
            </label>
            {hubResults.length > 0 && (
              <div className="compact-list">
                {hubResults.slice(0, 6).map((ds) => (
                  <button
                    key={ds.id}
                    type="button"
                    className={`list-select-row ${draft.hubDataset.startsWith(ds.id) ? "is-active" : ""}`}
                    onClick={() =>
                      onChangeDraft({
                        hubDataset: ds.revision ? `${ds.id}@${ds.revision}` : ds.id,
                        project: draft.project || ds.id.split("/").pop() || ds.id,
                      })
                    }
                  >
                    <span className="strong">{ds.id}</span>
                    <span className="muted">
                      {ds.gated ? "Gated · " : ""}
                      {ds.downloads ? `${ds.downloads.toLocaleString()} downloads` : ""}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}

        {draft.inputMode === "documents" && (
          <div className="stack-md">
            {documentsAddon && !documentsAddon.installed && (
              <div className="banner banner-warn">
                <span>
                  Documents Reader add-on is not installed yet (needed for PDF/Word/PowerPoint/Excel).
                </span>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => onRequestAddon("documents")}
                >
                  Install Add-on
                </button>
              </div>
            )}
            <div className="dropzone">
              <input
                ref={docInputRef}
                type="file"
                hidden
                accept=".pdf,.docx,.pptx,.xlsx,.md,.txt"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) void handleUpload(file, "document");
                }}
              />
              <IconUpload size={20} className="muted" />
              <div className="dropzone-copy">
                <strong>Drop company docs, manuals, or PDFs</strong>
                <span className="muted">
                  Actuator extracts passages and generates Q&A training examples automatically.
                </span>
              </div>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => docInputRef.current?.click()}
              >
                Select Document
              </button>
            </div>
            {draft.uploadedDoc && (
              <div className="file-pill">
                <IconCheck size={15} className="tone-good" />
                <strong>{draft.uploadedDoc.filename}</strong>
                <span className="muted">{formatBytes(draft.uploadedDoc.size_bytes)}</span>
              </div>
            )}

            <div className="grid-2">
              <label className="field">
                <span>Local Writer Model (auto-detected)</span>
                <select
                  className="input"
                  value={draft.docLocalModel}
                  onChange={(e) => {
                    const val = e.target.value;
                    const isOllama = localModels?.ollama.some((m) => m.id === val);
                    onChangeDraft({
                      docLocalModel: val,
                      docBackend: isOllama ? "ollama" : "transformers",
                    });
                  }}
                >
                  {localModels && localModels.ollama.length > 0 && (
                    <optgroup label="Installed in Ollama (fast local)">
                      {localModels.ollama.map((m) => (
                        <option key={`ollama-${m.id}`} value={m.id}>
                          Ollama: {m.id}
                        </option>
                      ))}
                    </optgroup>
                  )}
                  {localModels && localModels.cached_hf.length > 0 && (
                    <optgroup label="Downloaded Hugging Face Models">
                      {localModels.cached_hf.map((m) => (
                        <option key={`hf-${m.id}`} value={m.spec || m.id}>
                          Local HF: {m.id}
                        </option>
                      ))}
                    </optgroup>
                  )}
                  <optgroup label="Starting Models">
                    {models.slice(0, 6).map((m) => (
                      <option key={`cat-${m.id}`} value={m.id}>
                        {m.name || m.id}
                      </option>
                    ))}
                  </optgroup>
                </select>
              </label>
              <label className="field">
                <span>Examples to generate</span>
                <input
                  className="input"
                  type="number"
                  min={10}
                  max={2000}
                  value={draft.docCount}
                  onChange={(e) => onChangeDraft({ docCount: Number(e.target.value) || 50 })}
                />
              </label>
            </div>
          </div>
        )}

        {/* Live Data Preview & Column Mapper */}
        {dataPreviewErr && <div className="banner banner-warn">{dataPreviewErr}</div>}
        {dataPreview && (
          <div className="preview-box">
            <div className="row-between">
              <div className="preview-meta">
                <strong>{dataPreview.rows ?? 0} rows detected</strong>
                {dataPreview.shape && (
                  <span className="pill">{SHAPE_LABELS[dataPreview.shape] || dataPreview.shape}</span>
                )}
              </div>
              {preview?.estimate && (
                <span className="muted">
                  Est. peak:{" "}
                  <strong>
                    {String((preview.estimate as { peak_gib?: unknown }).peak_gib ?? "—")} GiB
                  </strong>
                </span>
              )}
            </div>

            {dataPreview.columns && dataPreview.columns.length > 0 && dataPreview.targets && (
              <div className="column-mapper">
                {dataPreview.columns.slice(0, 6).map((col) => (
                  <label key={col} className="col-map-item">
                    <code>{col}</code>
                    <select
                      className="input input-sm"
                      value={draft.columns[col] || dataPreview.mapping?.[col] || ""}
                      onChange={(e) => {
                        const next = { ...draft.columns };
                        if (!e.target.value) delete next[col];
                        else next[col] = e.target.value;
                        onChangeDraft({ columns: next });
                      }}
                    >
                      <option value="">Auto ({dataPreview.mapping?.[col] || "ignore"})</option>
                      {dataPreview.targets!.map((t) => (
                        <option key={t} value={t}>
                          {TARGET_LABELS[t] || t}
                        </option>
                      ))}
                    </select>
                  </label>
                ))}
              </div>
            )}

            {dataPreview.sample && dataPreview.sample.length > 0 && (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      {Object.keys(dataPreview.sample[0])
                        .slice(0, 4)
                        .map((k) => (
                          <th key={k}>{k}</th>
                        ))}
                    </tr>
                  </thead>
                  <tbody>
                    {dataPreview.sample.slice(0, 3).map((row, idx) => (
                      <tr key={idx}>
                        {Object.keys(dataPreview.sample![0])
                          .slice(0, 4)
                          .map((k) => (
                            <td key={k}>
                              {typeof row[k] === "string"
                                ? (row[k] as string).slice(0, 120)
                                : JSON.stringify(row[k]).slice(0, 120)}
                            </td>
                          ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </section>

      {/* 2. Starting Model & Goal / Preset */}
      <div className="grid-2">
        <section className="panel">
          <div className="panel-head">
            <h2>Starting Model</h2>
            <button type="button" className="btn btn-ghost btn-sm" onClick={onOpenModels}>
              Browse Catalog
            </button>
          </div>
          <label className="field">
            <span>Model checkpoint (canonical Hugging Face ID or local path)</span>
            <input
              className="input"
              list="catalog-models"
              value={draft.model}
              placeholder="Qwen/Qwen3-4B"
              onChange={(e) => onChangeDraft({ model: e.target.value })}
            />
            <datalist id="catalog-models">
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name || m.id} ({m.size_label || ""})
                </option>
              ))}
            </datalist>
          </label>
          <div className="quick-models">
            {models.slice(0, 6).map((m) => {
              const fit = fitByModel.get(m.id);
              const active = draft.model === m.id || draft.model.startsWith(`${m.id}@`);
              return (
                <button
                  key={m.id}
                  type="button"
                  className={`model-chip ${active ? "is-active" : ""}`}
                  onClick={() => onChangeDraft({ model: m.id })}
                >
                  <span className="model-chip-name">{m.name || m.id}</span>
                  <span className="model-chip-meta">
                    {m.size_label}
                    {m.min_vram_gib ? ` · ${m.min_vram_gib} GB+` : ""}
                    {fit?.fit === "fits" ? " · Fits" : fit?.fit === "too_big" ? " · Tight" : ""}
                  </span>
                </button>
              );
            })}
          </div>
        </section>

        <section className="panel">
          <div className="panel-head">
            <h2>Goal & Speed</h2>
            {previewLoading && <span className="muted">Updating plan...</span>}
          </div>
          <label className="field">
            <span>Training goal</span>
            <select
              className="input"
              value={draft.goal}
              onChange={(e) => onChangeDraft({ goal: e.target.value as SetupDraft["goal"] })}
            >
              {GOAL_OPTIONS.map((g) => (
                <option key={g.id} value={g.id}>
                  {g.label} — {g.detail}
                </option>
              ))}
            </select>
          </label>

          <div className="preset-grid">
            {PRESET_OPTIONS.map((p) => (
              <button
                key={p.id}
                type="button"
                className={`preset-card ${draft.preset === p.id ? "is-active" : ""}`}
                onClick={() =>
                  onChangeDraft({
                    preset: p.id,
                    adaptation: p.id === "low-memory" ? "qlora" : draft.adaptation,
                  })
                }
              >
                <strong>{p.label}</strong>
                <span className="muted">{p.detail}</span>
              </button>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
