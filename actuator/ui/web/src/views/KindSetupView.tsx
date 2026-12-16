// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useMemo, useRef, useState } from "react";
import { useApp, usePrimary } from "../context";
import { projectRuns, readRun, runName } from "../run";
import { KindOptionRows, useKindOptions } from "../components/KindOptions";
import { processorNote } from "../components/Sidebar";
import { Failure } from "../components/Refusal";
import { agentTasksRefusal } from "../components/HarnessSetup";
import { listedValues, optionMap } from "../settings";
import { formatBytes } from "../strings";
import type { RunKind } from "../types";

interface KindSetupViewProps {
  /** Training, conversions, shrinking, and pipelines each have their own views. */
  kind: Exclude<RunKind, "train" | "convert" | "compress" | "recipe">;
  project: string | null;
  /** The run it starts from (Judge on Another Test). */
  from: string | null;
}

const KINDS: Record<Exclude<RunKind, "train" | "convert" | "compress" | "recipe">, { title: string; about: string; start: string }> = {
  search: {
    title: "Search",
    about: "Tries settings from a search file and keeps the best, judged on examples held back for it.",
    start: "Start Search",
  },
  eval: {
    title: "Judge on Another Test",
    about: "Scores a trained model on examples it has not seen, or on a standard benchmark, against the original.",
    start: "Start Judging",
  },
  merge: { title: "Merge Models", about: "Combines models as a merge file says, and judges the result.", start: "Merge" },
  abliterate: { title: "Remove Refusals", about: "Removes a model's tendency to refuse, then checks what else changed.", start: "Remove Refusals" },
  steer: {
    title: "Concept Steering",
    about: "Extracts a steering vector from contrastive examples or a preset, with live chat strength control and optional baking.",
    start: "Extract Steering Vector",
  },
};

/** YAML read in the page (uploads take examples and documents, not config files). */
function YamlSource({
  label,
  text,
  onText,
}: {
  label: string;
  text: string;
  onText: (t: string, name: string | null) => void;
}) {
  const ref = useRef<HTMLInputElement | null>(null);
  const [name, setName] = useState<string | null>(null);
  return (
    <div className="stack-sm">
      <div className="row-actions">
        <span className="field-label">{label}</span>
        <span className="spacer" />
        {name && <span className="muted">{name}</span>}
        <button type="button" className="btn btn-sm" onClick={() => ref.current?.click()}>
          Open File…
        </button>
      </div>
      <textarea
        className="input code-edit"
        rows={14}
        spellCheck={false}
        aria-label={label}
        placeholder="Open a file, or paste it here"
        value={text}
        onChange={(e) => onText(e.target.value, name)}
      />
      <input
        ref={ref}
        type="file"
        hidden
        accept=".yaml,.yml"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (!file) return;
          void file.text().then((t) => {
            setName(file.name);
            onText(t, file.name);
          });
        }}
      />
    </div>
  );
}

/** A file of examples sent to the server, for the kinds that read one. */
export function ExamplesFile({
  label,
  value,
  onValue,
  note,
}: {
  label: string;
  value: { path: string; name: string; size: number } | null;
  onValue: (v: { path: string; name: string; size: number } | null) => void;
  note?: string;
}) {
  const { client } = useApp();
  const ref = useRef<HTMLInputElement | null>(null);
  const [sending, setSending] = useState<number | null>(null);
  const [error, setError] = useState<unknown>(null);
  return (
    <>
      <div className="g-row">
        <span className="g-label">{label}</span>
        <div>
          <div className="g-val">{sending !== null ? `Sending… ${Math.round(sending * 100)}%` : value ? value.name : "None chosen"}</div>
          <div className="g-meta">{value ? formatBytes(value.size) : note ?? ""}</div>
        </div>
        <div className="g-actions">
          {value && (
            <button type="button" className="btn btn-sm" onClick={() => onValue(null)}>
              Clear
            </button>
          )}
          <button type="button" className="btn btn-sm" onClick={() => ref.current?.click()}>
            Choose…
          </button>
        </div>
        <input
          ref={ref}
          type="file"
          hidden
          accept=".jsonl,.json,.csv,.parquet,.txt"
          onChange={(e) => {
            const file = e.target.files?.[0];
            if (!file) return;
            setError(null);
            setSending(0);
            client.uploadFile(file, setSending).then(
              (rec) => {
                setSending(null);
                onValue({ path: rec.path, name: rec.filename, size: rec.size_bytes });
              },
              (err) => {
                setSending(null);
                setError(err);
              },
            );
          }}
        />
      </div>
      {error !== null && <Failure error={error} where={{ failed: "Can't send that file" }} />}
    </>
  );
}

/** Judging on agent tasks (`actuator eval --harness`): its settings in the app's words. */
const EVAL_HARNESS_WORDS: Record<string, { label: string; help: string }> = {
  harness: {
    label: "Agent harness",
    help: "To judge on agent tasks: the agent program that works through them (for example pi, opencode, hermes or codex). Name the tasks under Eval as harbor:owner/name, or a folder of tasks.",
  },
  reasoning_effort: {
    label: "Reasoning setting",
    help: "With agent tasks: the reasoning setting both models are judged at. Left as Default, it is the one the model was trained at, where that was recorded. A model judged at a lower setting than it was trained at can do worse than the original.",
  },
  k_attempts: { label: "Tries per task", help: "With agent tasks: how many times each task is tried (3 when left empty)." },
  llm_url: {
    label: "Model server",
    help: "With agent tasks: the address of the OpenAI-compatible server the agent's model runs on. Left empty, it is the one Actuator was started with, else http://127.0.0.1:8000/v1.",
  },
  effort_frontier: {
    label: "Effort comparison",
    help: "With agent tasks: also judge both models at low and at high reasoning effort (full), or not (off).",
  },
};

export function KindSetupView({ kind, project: initialProject, from }: KindSetupViewProps) {
  const { client, jobs, catalog, usable, go, upsertJob, doctor, settings: appSettings } = useApp();
  const allowAbliteration = appSettings?.allow_abliteration?.value === true;
  const meta = KINDS[kind];
  const { options, error: optionsError } = useKindOptions(kind);
  const listed = optionMap(options);
  const [project, setProject] = useState(initialProject ?? "");
  const [text, setText] = useState("");
  const [examples, setExamples] = useState<{ path: string; name: string; size: number } | null>(null);
  const [model, setModel] = useState("");
  const [runId, setRunId] = useState<string>(from ?? "");
  // Default to overrefusal ("De-Preachify") when Allow Refusal Removal is locked so users can
  // calibrate false refusals immediately without unlocking For Experts.
  const [values, setValues] = useState<Record<string, unknown>>(() =>
    kind === "abliterate" && !allowAbliteration ? { mode: "overrefusal" } : {},
  );
  const selectedAblMode = kind === "abliterate" ? String(values.mode ?? (allowAbliteration ? "refusal" : "overrefusal")) : "";
  const selectedAblEngine = kind === "abliterate" ? String(values.engine ?? "actuator") : "";
  const abliterationLocked =
    kind === "abliterate" &&
    !allowAbliteration &&
    (selectedAblEngine === "heretic" || selectedAblMode !== "overrefusal");

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => setError(null), [usable]);

  const modelRuns = useMemo(
    () => (initialProject ? projectRuns(jobs, initialProject) : jobs).filter((j) => readRun(j).hasModel),
    [jobs, initialProject],
  );

  let body: Record<string, unknown> | null = null;
  let missing: string | null = null;
  const base: Record<string, unknown> = { kind };
  if (project.trim()) base.project = project.trim();
  const settings = listedValues({ ...values, ...(examples ? { data: examples.path } : {}) }, options);
  if (kind === "search" || kind === "merge") {
    if (!text.trim()) missing = kind === "search" ? "Open or paste a search file." : "Open or paste a merge file.";
    else body = { ...base, ...settings, source_text: text };
  } else if (kind === "abliterate" || kind === "steer") {
    if (!model.trim()) missing = kind === "steer" ? "Name the model to steer." : "Name the model to change.";
    else body = { ...base, ...settings, model: model.trim() };
  } else if (kind === "eval") {
    const named = (v: unknown) => (Array.isArray(v) ? v.length > 0 : typeof v === "string" ? v.trim() !== "" : v != null);
    const hasEvalTarget =
      named(settings.eval) ||
      named(settings.pack) ||
      settings.redteam === true ||
      named(settings.redteam_pack);
    if (!runId) missing = "Choose the trained model to judge.";
    else if (!hasEvalTarget) missing = "Say what to judge it on.";
    else body = { ...base, ...settings, job: runId };
  }

  const start = async () => {
    if (!body) return;
    setBusy(true);
    setError(null);
    try {
      const created = await client.createJob(body);
      upsertJob(created);
      go({ to: "run", jobId: created.id, stage: "training" });
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };

  const evalHarnessNotHere =
    kind === "eval" && typeof settings.harness === "string" && settings.harness.trim() !== ""
      ? agentTasksRefusal(doctor)
      : null;

  usePrimary(
    abliterationLocked ? null : meta.start,
    start,
    abliterationLocked
      ? "Enable Allow Refusal Removal in Settings → For Experts."
      : evalHarnessNotHere
        ? "Agent tasks need a Linux computer with Docker"
        : missing || (busy ? "Starting…" : null),
  );

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>{meta.title}</h1>
          <p className="subline">{meta.about}</p>
        </div>
      </header>

      {abliterationLocked && (
        <div className="banner banner-warn banner-row" role="alert">
          <span>
            Full refusal removal and topic abliteration are locked by default. Switch{" "}
            <strong>What to change</strong> to <code>overrefusal</code> to reduce false refusals now, or enable{" "}
            <strong>Allow Refusal Removal (Abliteration)</strong> in <strong>Settings → For Experts</strong>.
          </span>
          <span className="spacer" />
          <button type="button" className="btn btn-sm" onClick={() => setValues((x) => ({ ...x, mode: "overrefusal", engine: "actuator" }))}>
            Use Over-Refusal Mode
          </button>
          <button type="button" className="btn btn-sm btn-primary" onClick={() => go({ to: "library", page: "settings" })}>
            Open Settings
          </button>
        </div>
      )}

      {kind === "search" && processorNote(doctor) && (
        <div className="banner banner-warn" role="note">
          {processorNote(doctor)}
        </div>
      )}
      <div className="group">
        <div className="g-row">
          <label className="g-label" htmlFor="kind-project">
            Project
          </label>
          <input id="kind-project" className="input" maxLength={80} placeholder="Named after its file" value={project} onChange={(e) => setProject(e.target.value)} />
        </div>
        {kind === "eval" && (
          <div className="g-row">
            <label className="g-label" htmlFor="eval-run">
              Trained model
            </label>
            <select id="eval-run" className="select" value={runId} onChange={(e) => setRunId(e.target.value)}>
              <option value="">Choose a run</option>
              {modelRuns.map((j) => (
                <option key={j.id} value={j.id}>
                  {j.project} · {runName(j)}
                </option>
              ))}
            </select>
          </div>
        )}
        {(kind === "abliterate" || kind === "steer") && (
          <div className="g-row">
            <label className="g-label" htmlFor="abl-model">
              Model
            </label>
            <input id="abl-model" className="input mono" list="abl-models" spellCheck={false} placeholder="owner/name" value={model} onChange={(e) => setModel(e.target.value)} />
            <datalist id="abl-models">
              {(catalog?.models || []).map((m) => (
                <option key={m.id} value={m.id} />
              ))}
            </datalist>
          </div>
        )}
        {listed.has("data") && <ExamplesFile label={kind === "eval" ? "Test examples" : "Examples"} value={examples} onValue={setExamples} />}
        {options && (
          <KindOptionRows
            kind={kind}
            options={options}
            values={values}
            onChange={(name, v) => setValues((x) => ({ ...x, [name]: v }))}
            skip={[
              "data",
              "artifact",
              "job",
              "model",
              "spec",
              "config",
              ...(kind === "eval"
                ? ["tokenizer", "device", "dtype", "batch_size", "chat_template", "max_new_tokens", "regrade", "verifier", "group_col"]
                : []),
            ]}
            plain={kind === "eval" ? EVAL_HARNESS_WORDS : undefined}
          />
        )}
      </div>
      {optionsError && <div className="banner banner-bad">{optionsError}</div>}

      {(kind === "search" || kind === "merge") && (
        <section className="panel">
          <YamlSource label={kind === "search" ? "Search file" : "Merge file"} text={text} onText={(t) => setText(t)} />
        </section>
      )}

      {evalHarnessNotHere && (
        <div className="banner banner-warn" role="note">
          {evalHarnessNotHere}
        </div>
      )}
      {missing && <p className="muted note">{missing}</p>}
      {error !== null && <Failure error={error} where="start" />}
    </div>
  );
}
