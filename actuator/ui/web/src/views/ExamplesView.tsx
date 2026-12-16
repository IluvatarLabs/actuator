// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useMemo, useRef, useState } from "react";
import { CorpusModal } from "../components/CorpusModal";
import { KindOptionRows, useKindOptions } from "../components/KindOptions";
import { Failure } from "../components/Refusal";
import { Sheet } from "../components/Sheet";
import { useApp, usePrimary } from "../context";
import { awaitsModel, emptyDraft, examplesName, SAMPLE_SPEC } from "../draft";
import { listedValues, optionMap } from "../settings";
import { KIND_WORDS, readRun, runName } from "../run";
import { formatWhen, plural } from "../strings";
import type {
  DataPreviewResponse,
  DatasetReviewResponse,
  DatasetRowItem,
  DatasetRowStatus,
  DatasetRowsResponse,
  SetupDraft,
  TrainPreviewResponse,
  UploadRecord,
} from "../types";
import { ColumnsPanel } from "./SetupView";

type DataJob = "data-validate" | "data-split" | "data-filter";

const isLocal = (path: string) => /^([A-Za-z]:)?[\\/]/.test(path);
const REVIEW_PAGE_SIZE = 25;

function uploadIdFromPath(filePath: string | null | undefined, uploads: UploadRecord[]): string | null {
  if (!filePath) return null;
  const exact = uploads.find((u) => u.path === filePath);
  if (exact) return exact.id;
  const match = /[\\/]\.?uploads[\\/]([A-Za-z0-9_-]{8,128})[\\/]/.exec(filePath);
  return match ? match[1] : null;
}

const isBuiltinEnv = (path: string) => path.startsWith("env:");
const isExternalEnv = (path: string) => path.startsWith("vf:") || path.startsWith("harbor:");
const isEnvironment = (path: string) => isBuiltinEnv(path) || isExternalEnv(path);

/** A project's examples: the rows, the columns and how each is used, the split, and the data commands. */
export function ExamplesView({ project }: { project: string }) {
  const { client, projects, jobs, usable, startDraft, upsertJob, openRun, catalog, options } = useApp();
  const summary = projects.find((p) => p.name === project) ?? null;
  const files = summary?.examples ?? [];
  const [pick, setPick] = useState(0);
  const file = files[Math.min(pick, files.length - 1)] ?? null;
  const [columns, setColumns] = useState<Record<string, string>>({});
  const [rows, setRows] = useState<DataPreviewResponse | null>(null);
  const [rowsError, setRowsError] = useState<unknown>(null);
  const [split, setSplit] = useState<TrainPreviewResponse["split"]>(null);
  const [sheet, setSheet] = useState<DataJob | null>(null);
  const [corpusOpen, setCorpusOpen] = useState(false);
  const docRef = useRef<HTMLInputElement | null>(null);
  const reviewUploadRef = useRef<HTMLInputElement | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [uploads, setUploads] = useState<UploadRecord[]>([]);
  const [manualUploadId, setManualUploadId] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    client
      .uploads()
      .then((res) => live && setUploads(res.uploads || []))
      .catch(() => live && setUploads([]));
    return () => {
      live = false;
    };
  }, [client, project]);

  const activeUploadId = useMemo(
    () => manualUploadId || uploadIdFromPath(file?.path, uploads),
    [manualUploadId, file?.path, uploads],
  );

  useEffect(() => setColumns({}), [file?.path]);

  useEffect(() => {
    if (!file) return;
    let live = true;
    setRows(null);
    setRowsError(null);
    const cols = Object.keys(columns).length ? columns : undefined;
    client.dataPreview({ source: file.path, columns: cols }).then(
      (r) => live && setRows(r),
      (err) => live && setRowsError(err),
    );
    return () => {
      live = false;
    };
    // `usable`: rows refused for want of an add-on are read again once it can be used.
  }, [client, file?.path, project, columns, usable]); // eslint-disable-line react-hooks/exhaustive-deps

  // The split, from the plan of a run on these examples. It does not depend on the model, so the
  // recommended one is named, and the plan waits while the server works it out (`awaitsModel`).
  const recommended = catalog?.default?.id ?? null;
  const waiting = awaitsModel({}, options, catalog);
  useEffect(() => {
    setSplit(null);
    if (!file || waiting) return;
    let live = true;
    const cols = Object.keys(columns).length ? columns : undefined;
    const body: Record<string, unknown> = { kind: "train", project, ...(cols ? { columns: cols } : {}) };
    if (isLocal(file.path)) body.source_path = file.path;
    else body.source_hub = file.path;
    if (recommended && optionMap(options).has("model")) body.model = recommended;
    client.trainPreview(body).then(
      (p) => live && setSplit(p.split),
      () => live && setSplit(null),
    );
    return () => {
      live = false;
    };
  }, [client, file?.path, project, columns, usable, recommended, waiting]); // eslint-disable-line react-hooks/exhaustive-deps

  const trainOnThese = () => {
    if (!file) return;
    const d = emptyDraft(project);
    d.source = isLocal(file.path)
      ? { type: "file", path: file.path, name: file.name, size: null }
      : file.path === SAMPLE_SPEC
        ? { type: "sample" }
        : isBuiltinEnv(file.path)
          ? { type: "environment", spec: file.path }
          : { type: "hub", id: file.path };
    d.columns = columns;
    startDraft(d);
  };
  usePrimary(file ? "Train on These" : null, trainOnThese, rowsError !== null ? "These examples could not be read." : null);

  /** Two files can share a name (the same file chosen twice): name them by the run that used them. */
  const label = (f: (typeof files)[number]) => {
    const name = examplesName(f.path, f.name);
    if (files.filter((x) => x.name === f.name).length < 2) return name;
    const job = jobs.find((j) => j.id === f.job_id);
    return job ? `${name} (${runName(job)})` : name;
  };

  const dataJobs = useMemo(
    () =>
      jobs
        .filter((j) => j.project === project && (j.kind === "generate" || j.kind.startsWith("data-") || j.kind.startsWith("corpus-")))
        .sort((a, b) => b.created_at.localeCompare(a.created_at)),
    [jobs, project],
  );

  const dataJobLabel = (kind: string) => {
    if (kind === "corpus-build") return "Build Corpus";
    if (kind === "corpus-pull") return "Pull Trace Corpus";
    return KIND_WORDS[kind] ?? kind;
  };

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>Examples</h1>
          <p className="subline">{project}</p>
        </div>
        <div className="head-actions">
          <button type="button" className="btn btn-primary" onClick={() => setCorpusOpen(true)}>
            Build Corpus…
          </button>
          <button type="button" className="btn" onClick={() => reviewUploadRef.current?.click()}>
            Review Dataset…
          </button>
          <button type="button" className="btn" onClick={() => docRef.current?.click()}>
            Write More Examples…
          </button>
        </div>
      </header>
      <input
        ref={reviewUploadRef}
        type="file"
        hidden
        accept=".jsonl,.json,.csv,.parquet,.txt"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (!f) return;
          setError(null);
          client.uploadFile(f).then(
            (rec) => {
              setUploads((prev) => [rec, ...prev.filter((x) => x.id !== rec.id)]);
              setManualUploadId(rec.id);
            },
            (err) => setError(err),
          );
        }}
      />
      <input
        ref={docRef}
        type="file"
        hidden
        accept=".pdf,.docx,.md,.markdown,.txt"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (!f) return;
          client.uploadFile(f).then(
            (rec) => {
              const d: SetupDraft = emptyDraft(project);
              d.source = { type: "documents", path: rec.path, name: rec.filename, size: rec.size_bytes };
              startDraft(d);
            },
            (err) => setError(err),
          );
        }}
      />
      {error !== null && <Failure error={error} where={{ failed: "Can't open that file" }} />}

      {files.length === 0 ? (
        <div className="empty-card">This project has no example files yet. Its runs' examples appear here.</div>
      ) : (
        <>
          {files.length > 1 && (
            <div className="chips" role="tablist" aria-label="Example files">
              {files.map((f, i) => (
                <button key={f.path} type="button" role="tab" aria-selected={i === pick} className={`chip ${i === pick ? "is-on" : ""}`} onClick={() => setPick(i)}>
                  {label(f)}
                </button>
              ))}
            </div>
          )}
          {file && (
            <section className="panel">
              <div className="panel-head">
                <h2>{label(file)}</h2>
                <span className="muted">
                  {[
                    rows ? plural(rows.rows, "row") : null,
                    rows?.shape ? `read as ${rows.shape}` : null,
                    split && split.train !== undefined ? `${split.train} to train on` : null,
                    split && split.unseen !== undefined ? `${split.unseen} held back` : null,
                    split && split.dev ? `${split.dev} to watch training` : null,
                  ]
                    .filter(Boolean)
                    .join(" · ")}
                </span>
              </div>
              {rowsError !== null && <Failure error={rowsError} where={{ failed: "Can't read these examples" }} />}
              {rows && isExternalEnv(file.path) && rows.rows === 0 && rows.sample.length === 0 ? (
                <p className="muted">This external environment loads its tasks when training starts.</p>
              ) : rows ? (
                <ColumnsPanel
                  data={rows}
                  draft={{ columns }}
                  setDraft={(update) => setColumns(update({ ...emptyDraft(), columns }).columns)}
                  readOnly={isEnvironment(file.path)}
                />
              ) : null}
              {isLocal(file.path) && (
                <div className="row-actions">
                  <button type="button" className="btn btn-sm" onClick={() => setSheet("data-validate")}>
                    Check…
                  </button>
                  <button type="button" className="btn btn-sm" onClick={() => setSheet("data-split")}>
                    Split…
                  </button>
                  <button type="button" className="btn btn-sm" onClick={() => setSheet("data-filter")}>
                    Filter…
                  </button>
                </div>
              )}
            </section>
          )}
        </>
      )}

      {activeUploadId && (
        <DatasetReviewPanel
          uploadId={activeUploadId}
          project={project}
          onTrainCurated={(curatedPath, name) => {
            const d = emptyDraft(project);
            d.source = { type: "file", path: curatedPath, name, size: null };
            startDraft(d);
          }}
        />
      )}

      {dataJobs.length > 0 && (
        <section className="panel">
          <div className="panel-head">
            <h2>Work on These Examples</h2>
          </div>
          <div className="list">
            {dataJobs.map((j) => {
              const r = readRun(j);
              return (
                <div key={j.id} className="list-row">
                  <button type="button" className="list-main link-row" onClick={() => openRun(j)}>
                    {dataJobLabel(j.kind)}
                  </button>
                  <span className={`tone-${r.tone}`}>{r.word}</span>
                  <span className="muted">{formatWhen(j.created_at)}</span>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {corpusOpen && (
        <CorpusModal
          project={project}
          onClose={() => setCorpusOpen(false)}
          onOpenDocuments={() => {
            setCorpusOpen(false);
            docRef.current?.click();
          }}
          onJobCreated={(created) => {
            upsertJob(created);
            setCorpusOpen(false);
            openRun(created);
          }}
        />
      )}

      {sheet && file && (
        <DataJobSheet
          kind={sheet}
          path={file.path}
          onClose={() => setSheet(null)}
          onStart={async (body) => {
            const created = await client.createJob({ ...body, kind: sheet, source_path: file.path, project });
            upsertJob(created);
            setSheet(null);
            openRun(created);
          }}
        />
      )}
    </div>
  );
}

const SHEETS: Record<DataJob, { title: string; about: string; start: string }> = {
  "data-validate": { title: "Check These Examples", about: "Reads every row the way training would and says which ways of training fit them.", start: "Check" },
  "data-split": { title: "Split These Examples", about: "Writes the examples to train on, to watch training with, and to hold back for the verdict.", start: "Split" },
  "data-filter": {
    title: "Filter These Examples",
    about: "Keeps the prompts a model answers well sometimes but not always: the ones scored training learns most from.",
    start: "Filter",
  },
};

function DataJobSheet({ kind, onClose, onStart }: { kind: DataJob; path: string; onClose: () => void; onStart: (body: Record<string, unknown>) => Promise<void> }) {
  const { usable } = useApp();
  const meta = SHEETS[kind];
  const { options, error: optionsError } = useKindOptions(kind);
  const [values, setValues] = useState<Record<string, unknown>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => setError(null), [usable]);
  const missing = options === null && !optionsError ? "Reading the settings…" : null;
  const body = listedValues(values, options);

  return (
    <Sheet
      title={meta.title}
      onClose={onClose}
      actions={
        <>
          <button type="button" className="btn" onClick={onClose}>
            Cancel
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={busy || missing !== null}
            onClick={() => {
              setBusy(true);
              setError(null);
              onStart(body).catch((err) => {
                setError(err);
                setBusy(false);
              });
            }}
          >
            {busy ? "Starting…" : meta.start}
          </button>
        </>
      }
    >
      <p>{meta.about}</p>
      {options && (
        <div className="group">
          <KindOptionRows
            kind={kind}
            options={options}
            values={values}
            onChange={(name, v) => setValues((x) => ({ ...x, [name]: v }))}
            skip={["file", "data", "spec"]}
          />
        </div>
      )}
      {optionsError && <div className="banner banner-bad">{optionsError}</div>}
      {error !== null && <Failure error={error} where="start" />}
    </Sheet>
  );
}

function DatasetReviewPanel({
  uploadId,
  onTrainCurated,
}: {
  uploadId: string;
  project: string;
  onTrainCurated: (curatedPath: string, filename: string) => void;
}) {
  const { client } = useApp();
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState<DatasetRowsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<unknown>(null);
  const [rejected, setRejected] = useState<Set<number>>(new Set());
  const [golden, setGolden] = useState<Set<number>>(new Set());
  const [edits, setEdits] = useState<Record<string, Record<string, unknown>>>({});
  const [editingIdx, setEditingIdx] = useState<number | null>(null);
  const [editDraft, setEditDraft] = useState<Record<string, string>>({});
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<unknown>(null);
  const [savedResult, setSavedResult] = useState<DatasetReviewResponse | null>(null);
  const initializedUploadRef = useRef<string | null>(null);

  useEffect(() => {
    initializedUploadRef.current = null;
    setOffset(0);
    setEdits({});
    setRejected(new Set());
    setGolden(new Set());
    setEditingIdx(null);
    setSavedResult(null);
    setSaveError(null);
  }, [uploadId]);

  useEffect(() => {
    let live = true;
    setLoading(true);
    setLoadError(null);
    client
      .datasetRows(uploadId, offset, REVIEW_PAGE_SIZE)
      .then((res) => {
        if (!live) return;
        setPage(res);
        if (initializedUploadRef.current !== uploadId) {
          initializedUploadRef.current = uploadId;
          if (Array.isArray(res.rejected) && Array.isArray(res.golden)) {
            setRejected(new Set(res.rejected));
            setGolden(new Set(res.golden));
          } else {
            const initRejected = new Set<number>();
            const initGolden = new Set<number>();
            for (const row of res.rows) {
              if (row.status === "rejected") initRejected.add(row.index);
              else if (row.status === "golden") initGolden.add(row.index);
            }
            setRejected(initRejected);
            setGolden(initGolden);
          }
        }
      })
      .catch((err) => live && setLoadError(err))
      .finally(() => live && setLoading(false));
    return () => {
      live = false;
    };
  }, [client, uploadId, offset]);

  const statusOf = (row: DatasetRowItem): DatasetRowStatus => {
    if (rejected.has(row.index)) return "rejected";
    if (golden.has(row.index)) return "golden";
    return "keep";
  };

  const toggleReject = (idx: number) => {
    setSavedResult(null);
    setRejected((prev) => {
      const next = new Set(prev);
      if (next.has(idx)) next.delete(idx);
      else next.add(idx);
      return next;
    });
    setGolden((prev) => {
      if (!prev.has(idx)) return prev;
      const next = new Set(prev);
      next.delete(idx);
      return next;
    });
  };

  const toggleGolden = (idx: number) => {
    setSavedResult(null);
    setGolden((prev) => {
      const next = new Set(prev);
      if (next.has(idx)) next.delete(idx);
      else next.add(idx);
      return next;
    });
    setRejected((prev) => {
      if (!prev.has(idx)) return prev;
      const next = new Set(prev);
      next.delete(idx);
      return next;
    });
  };

  const beginEdit = (row: DatasetRowItem) => {
    const current = edits[String(row.index)] ?? row.data;
    const fields: Record<string, string> = {};
    for (const [k, v] of Object.entries(current)) {
      fields[k] = typeof v === "string" ? v : JSON.stringify(v);
    }
    setEditingIdx(row.index);
    setEditDraft(fields);
  };

  const commitEdit = (row: DatasetRowItem) => {
    const base = { ...(edits[String(row.index)] ?? row.data) };
    for (const [k, rawVal] of Object.entries(editDraft)) {
      const orig = base[k];
      if (typeof orig === "string" || orig === undefined) {
        base[k] = rawVal;
      } else {
        try {
          base[k] = JSON.parse(rawVal);
        } catch {
          base[k] = rawVal;
        }
      }
    }
    setEdits((prev) => ({ ...prev, [String(row.index)]: base }));
    setEditingIdx(null);
    setSavedResult(null);
  };

  const saveSplit = async () => {
    setSaving(true);
    setSaveError(null);
    try {
      const result = await client.reviewDataset(uploadId, {
        edits,
        rejected: Array.from(rejected).sort((a, b) => a - b),
        golden: Array.from(golden).sort((a, b) => a - b),
      });
      setSavedResult(result);
      setEdits({});
      const refreshed = await client.datasetRows(uploadId, offset, REVIEW_PAGE_SIZE);
      setPage(refreshed);
      if (Array.isArray(refreshed.rejected)) setRejected(new Set(refreshed.rejected));
      if (Array.isArray(refreshed.golden)) setGolden(new Set(refreshed.golden));
    } catch (err) {
      setSaveError(err);
    } finally {
      setSaving(false);
    }
  };

  const total = page?.total ?? 0;
  const keepCount = Math.max(0, total - rejected.size - golden.size);
  const piiEntries = Object.entries(page?.pii_summary?.by_type || {});

  return (
    <section className="panel" aria-label="Row review and golden set editor">
      <div className="panel-head">
        <div>
          <h2>Row Review &amp; Golden Set{page?.filename ? ` · ${page.filename}` : ""}</h2>
          <span className="muted">
            {total > 0
              ? `${keepCount} keep · ${golden.size} golden (held-out) · ${rejected.size} rejected`
              : "Inspect, edit, reject, or mark held-out golden rows before training."}
          </span>
        </div>
        <div className="row-actions">
          <button
            type="button"
            className="btn btn-primary btn-sm"
            disabled={saving || total === 0}
            onClick={() => void saveSplit()}
          >
            {saving ? "Saving…" : "Save Curated + Golden Split"}
          </button>
          {(savedResult?.curated_path || page?.curated_path) && (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() =>
                onTrainCurated(
                  savedResult?.curated_path || page!.curated_path!,
                  `curated-${page?.filename || "examples.jsonl"}`,
                )
              }
            >
              Train on Curated
            </button>
          )}
        </div>
      </div>

      {page && page.pii_summary.total > 0 && (
        <div className="banner banner-warn" role="note">
          Detected {plural(page.pii_summary.total, "PII or secret match")}:{" "}
          {piiEntries.map(([k, v]) => `${k} (${v})`).join(", ")}. Raw secrets are redacted in preview.
        </div>
      )}

      {savedResult && (
        <div className="banner banner-good" role="status">
          Saved {plural(savedResult.curated_count, "curated training row")} and{" "}
          {plural(savedResult.golden_count, "held-out golden row")} ({savedResult.rejected_count} rejected).
        </div>
      )}

      {loadError !== null && <Failure error={loadError} where={{ failed: "Can't load dataset rows" }} />}
      {saveError !== null && <Failure error={saveError} where={{ failed: "Can't save curated split" }} />}

      {loading && !page && <p className="muted">Loading rows…</p>}

      {page && page.rows.length > 0 && (
        <>
          <div className="review-list">
            {page.rows.map((row) => {
              const status = statusOf(row);
              const isEditing = editingIdx === row.index;
              const displayData = edits[String(row.index)] ?? row.data;
              return (
                <div key={row.index} className={`review-row is-${status}`}>
                  <div className="review-row-head">
                    <span className="mono muted">#{row.index + 1}</span>
                    <span className={`review-badge is-${status}`}>
                      {status === "golden" ? "Golden (held-out)" : status === "rejected" ? "Rejected" : "Keep"}
                    </span>
                    {row.quality_flags.map((flag) => (
                      <span key={flag} className="review-flag">
                        {flag.replace(/_/g, " ")}
                      </span>
                    ))}
                    {row.pii_total > 0 && (
                      <span className="review-flag is-warn">
                        {plural(row.pii_total, "PII match")}
                      </span>
                    )}
                    <span className="spacer" />
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => (isEditing ? setEditingIdx(null) : beginEdit(row))}
                    >
                      {isEditing ? "Cancel" : "Edit"}
                    </button>
                    <button
                      type="button"
                      className={`btn btn-sm ${status === "golden" ? "is-selected" : ""}`}
                      onClick={() => toggleGolden(row.index)}
                    >
                      {status === "golden" ? "Unmark Golden" : "Mark Golden"}
                    </button>
                    <button
                      type="button"
                      className={`btn btn-sm ${status === "rejected" ? "btn-danger" : ""}`}
                      onClick={() => toggleReject(row.index)}
                    >
                      {status === "rejected" ? "Restore" : "Reject"}
                    </button>
                  </div>

                  {isEditing ? (
                    <div className="review-edit-box">
                      {Object.entries(editDraft).map(([field, val]) => (
                        <label key={field} className="review-edit-field">
                          <span className="mono muted">{field}</span>
                          <textarea
                            className="input"
                            rows={2}
                            value={val}
                            onChange={(e) => setEditDraft((prev) => ({ ...prev, [field]: e.target.value }))}
                          />
                        </label>
                      ))}
                      <div className="row-actions">
                        <button type="button" className="btn btn-primary btn-sm" onClick={() => commitEdit(row)}>
                          Apply Row Edit
                        </button>
                      </div>
                    </div>
                  ) : (
                    <div className="review-row-body">
                      {Object.entries(displayData)
                        .slice(0, 4)
                        .map(([k, v]) => (
                          <div key={k} className="review-kv">
                            <span className="mono muted">{k}:</span>{" "}
                            <span>{typeof v === "string" ? v : JSON.stringify(v)}</span>
                          </div>
                        ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {total > REVIEW_PAGE_SIZE && (
            <div className="row-actions">
              <button
                type="button"
                className="btn btn-sm"
                disabled={offset === 0 || loading}
                onClick={() => setOffset((n) => Math.max(0, n - REVIEW_PAGE_SIZE))}
              >
                Previous
              </button>
              <span className="muted">
                Showing {offset + 1}–{Math.min(total, offset + page.rows.length)} of {total}
              </span>
              <button
                type="button"
                className="btn btn-sm"
                disabled={offset + REVIEW_PAGE_SIZE >= total || loading}
                onClick={() => setOffset((n) => n + REVIEW_PAGE_SIZE)}
              >
                Next
              </button>
            </div>
          )}
        </>
      )}
    </section>
  );
}
