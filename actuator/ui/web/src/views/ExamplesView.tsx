// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useMemo, useRef, useState } from "react";
import { KindOptionRows, useKindOptions } from "../components/KindOptions";
import { Failure } from "../components/Refusal";
import { Sheet } from "../components/Sheet";
import { useApp, usePrimary } from "../context";
import { awaitsModel, emptyDraft, examplesName, SAMPLE_SPEC } from "../draft";
import { listedValues, optionMap } from "../settings";
import { KIND_WORDS, readRun, runName } from "../run";
import { formatWhen, plural } from "../strings";
import type { DataPreviewResponse, SetupDraft, TrainPreviewResponse } from "../types";
import { ColumnsPanel } from "./SetupView";

type DataJob = "data-validate" | "data-split" | "data-filter";

const isLocal = (path: string) => /^([A-Za-z]:)?[\\/]/.test(path);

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
  const docRef = useRef<HTMLInputElement | null>(null);
  const [error, setError] = useState<unknown>(null);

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
    () => jobs.filter((j) => j.project === project && (j.kind === "generate" || j.kind.startsWith("data-"))).sort((a, b) => b.created_at.localeCompare(a.created_at)),
    [jobs, project],
  );

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>Examples</h1>
          <p className="subline">{project}</p>
        </div>
        <div className="head-actions">
          <button type="button" className="btn" onClick={() => docRef.current?.click()}>
            Write More Examples…
          </button>
        </div>
      </header>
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
              {rows && (
                <ColumnsPanel
                  data={rows}
                  draft={{ columns }}
                  setDraft={(update) => setColumns(update({ ...emptyDraft(), columns }).columns)}
                />
              )}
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
                    {KIND_WORDS[j.kind] ?? j.kind}
                  </button>
                  <span className={`tone-${r.tone}`}>{r.word}</span>
                  <span className="muted">{formatWhen(j.created_at)}</span>
                </div>
              );
            })}
          </div>
        </section>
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
