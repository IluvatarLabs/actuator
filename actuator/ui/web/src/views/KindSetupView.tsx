// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { Fragment, useEffect, useMemo, useRef, useState } from "react";
import { useApp, usePrimary } from "../context";
import { projectRuns, readRun, runName } from "../run";
import { KindOptionRows, useKindOptions } from "../components/KindOptions";
import { processorNote } from "../components/Sidebar";
import { Failure, RecipeCheck } from "../components/Refusal";
import { agentTasksRefusal, CompatibilityNotes, hardwareRefused, platformRefused, ReadinessList } from "../components/HarnessSetup";
import { listedValues, optionHelp, optionMap } from "../settings";
import { formatBytes, lastPart, words } from "../strings";
import type { RunKind, ValidateResponse } from "../types";

interface KindSetupViewProps {
  /** Conversions and shrinking have their own setups (`ConvertSetupView`, `CompressView`). */
  kind: Exclude<RunKind, "train" | "convert" | "compress">;
  project: string | null;
  /** The run it starts from: the one judged (Judge on Another Test), or the recipe file's run
   * run again (Train Again). */
  from: string | null;
  /** A catalog recipe to start with chosen (Setup's Agent Tasks, Open Recipe…). */
  recipe?: string | null;
}

const KINDS: Record<Exclude<RunKind, "train" | "convert" | "compress">, { title: string; about: string; start: string }> = {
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
  recipe: { title: "Run a Recipe File", about: "Runs a recipe file as written, the same as `actuator run`.", start: "Run Recipe" },
};

/** What the catalog's recipes of each kind do (`recipes/catalog/index.json`'s categories). */
const CATEGORY_WORDS: Record<string, string> = {
  sft: "Learn from Examples",
  vision: "Learn from Pictures and Text",
  preference: "Learn from Better and Worse Answers",
  rl: "Learn by Trying",
  distill: "Learn from a Larger Model",
  compress: "Shrink and Size to Fit",
};

/** A chosen recipe file's check: valid, with what its blocks' check notes; or why it can't run. */
function RecipeFileCheck({ check }: { check: { result: ValidateResponse | null; error: unknown } | null }) {
  if (!check) return null;
  if (check.result) return <RecipeCheck result={check.result} />;
  if (check.error !== null) return <Failure error={check.error} where={{ failed: "Can't check the recipe" }} />;
  return <p className="muted note">Checking the recipe…</p>;
}

/** YAML read in the page (uploads take examples and documents, not recipe files). */
function YamlSource({
  label,
  text,
  onText,
  validate,
}: {
  label: string;
  text: string;
  onText: (t: string, name: string | null) => void;
  validate?: boolean;
}) {
  const { client, usable } = useApp();
  const ref = useRef<HTMLInputElement | null>(null);
  const [name, setName] = useState<string | null>(null);
  const [result, setResult] = useState<ValidateResponse | null>(null);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => {
    setResult(null);
    setError(null);
  }, [usable]);
  return (
    <div className="stack-sm">
      <div className="row-actions">
        <span className="field-label">{label}</span>
        <span className="spacer" />
        {name && <span className="muted">{name}</span>}
        <button type="button" className="btn btn-sm" onClick={() => ref.current?.click()}>
          Open File…
        </button>
        {validate && (
          <button
            type="button"
            className="btn btn-sm"
            disabled={!text.trim()}
            onClick={() => {
              setError(null);
              client.validateRecipe(text).then(setResult, setError);
            }}
          >
            Validate
          </button>
        )}
      </div>
      <textarea
        className="input code-edit"
        rows={14}
        spellCheck={false}
        aria-label={label}
        placeholder="Open a file, or paste it here"
        value={text}
        onChange={(e) => {
          setResult(null);
          onText(e.target.value, name);
        }}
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
            setResult(null);
            onText(t, file.name);
          });
        }}
      />
      {result && <RecipeCheck result={result} />}
      {error !== null && <Failure error={error} where={{ failed: "Can't check the recipe" }} />}
    </div>
  );
}

/** A file of examples sent to the server, for the kinds that read one. */
export function ExamplesFile({ label, value, onValue, note }: { label: string; value: { path: string; name: string; size: number } | null; onValue: (v: { path: string; name: string; size: number } | null) => void; note?: string }) {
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

/** The setup for each other kind of run, and the recipe catalog. */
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
  llm_url: { label: "Model server", help: "With agent tasks: the address of the OpenAI-compatible server the agent's model runs on. Left empty, it is the one Actuator was started with, else http://127.0.0.1:8000/v1." },
  effort_frontier: { label: "Effort comparison", help: "With agent tasks: also judge both models at low and at high reasoning effort (full), or not (off)." },
};

export function KindSetupView({ kind, project: initialProject, from, recipe: initialRecipe = null }: KindSetupViewProps) {
  const { client, jobs, catalog, recipes, usable, go, upsertJob, doctor, settings: appSettings } = useApp();
  const allowAbliteration = appSettings?.allow_abliteration?.value === true;
  const again = kind === "recipe" && from ? jobs.find((j) => j.id === from) ?? null : null;
  const initialCatalog =
    kind === "recipe" && from && !again
      ? (recipes?.catalog ?? []).find((c) => c.id === from) ?? null
      : null;
  const meta = KINDS[kind];
  // A recipe file is run as written; every other kind's settings come from the server's list.
  const { options, error: optionsError } = useKindOptions(kind === "recipe" ? null : kind);
  const listed = optionMap(options);
  const [project, setProject] = useState(initialProject ?? "");
  const [text, setText] = useState("");
  const [examples, setExamples] = useState<{ path: string; name: string; size: number } | null>(null);
  const [model, setModel] = useState("");
  const [runId, setRunId] = useState<string>(() => (kind === "recipe" ? (again?.id ?? "") : (from ?? "")));
  // Default to overrefusal ("De-Preachify") when Allow Refusal Removal is locked so users can
  // calibrate false refusals immediately without unlocking For Experts. Train Again of a recipe
  // job keeps the reflection model and server it ran with.
  const [values, setValues] = useState<Record<string, unknown>>(() => {
    if (kind === "abliterate" && !allowAbliteration) return { mode: "overrefusal" };
    const req = again?.request ?? null;
    const kept: Record<string, unknown> = {};
    for (const name of ["reflection_model", "reflection_api_base"]) {
      if (typeof req?.[name] === "string" && (req[name] as string).trim()) kept[name] = req[name];
    }
    return kept;
  });
  const selectedAblMode = kind === "abliterate" ? String(values.mode ?? (allowAbliteration ? "refusal" : "overrefusal")) : "";
  const selectedAblEngine = kind === "abliterate" ? String(values.engine ?? "actuator") : "";
  const abliterationLocked =
    kind === "abliterate" &&
    !allowAbliteration &&
    (selectedAblEngine === "heretic" || selectedAblMode !== "overrefusal");
  /** The recipe file run by its path: one from the catalog, or the file a run ran (Train Again). */
  const [recipePath, setRecipePath] = useState<string | null>(again?.source || initialRecipe || initialCatalog?.path || null);
  const appliedFromRef = useRef(Boolean(again?.source || initialRecipe || initialCatalog?.path));
  useEffect(() => {
    if (!appliedFromRef.current && initialCatalog?.path && !recipePath) {
      appliedFromRef.current = true;
      setRecipePath(initialCatalog.path);
    }
  }, [initialCatalog, recipePath]);
  const chosenHarness = kind === "recipe" && recipePath ? (recipes?.catalog ?? []).find((c) => c.path === recipePath && c.category === "harness") ?? null : null;
  // A chosen catalog recipe that runs agent tasks, checked here before Start: what cannot run
  // on this computer, and what it still needs (`POST /v0/validate`'s compatibility and readiness).
  const [harnessCheck, setHarnessCheck] = useState<ValidateResponse | null>(null);
  const [harnessCheckError, setHarnessCheckError] = useState<unknown>(null);
  const [recheck, setRecheck] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  // A refusal for want of an add-on is over once it installs: Start is pressed again on a clean page.
  useEffect(() => setError(null), [usable]);
  // A non-harness recipe file (from the catalog, or the one a run ran) checked as `actuator run`
  // checks it before anything downloads, so what keeps it from running, or how its blocks fit
  // together, is said before Run Recipe.
  const [fileCheck, setFileCheck] = useState<{ path: string; result: ValidateResponse | null; error: unknown } | null>(null);
  useEffect(() => {
    if (kind !== "recipe" || !recipePath || chosenHarness) return;
    let live = true;
    setFileCheck({ path: recipePath, result: null, error: null });
    client.validateRecipePath(recipePath).then(
      (result) => live && setFileCheck({ path: recipePath, result, error: null }),
      (failed) => live && setFileCheck({ path: recipePath, result: null, error: failed }),
    );
    return () => {
      live = false;
    };
  }, [client, kind, recipePath, chosenHarness, usable]);

  const modelRuns = useMemo(
    () => (initialProject ? projectRuns(jobs, initialProject) : jobs).filter((j) => readRun(j).hasModel),
    [jobs, initialProject],
  );
  // A recipe that improves the harness runs as written, but its reflection model can be named here
  // (`actuator run --reflection-model`): one served on this computer instead of the hosted one it names.
  // (A rerun of the file its run ran keeps the one that run used.)
  const reranWithReflection =
    recipePath !== null &&
    recipePath === again?.source &&
    (typeof again?.request?.reflection_model === "string" || typeof again?.request?.reflection_api_base === "string");
  const reflects = Boolean(chosenHarness?.preset?.harness_opt) || reranWithReflection;
  const { options: recipeOptions } = useKindOptions(reflects ? "recipe" : null);
  const reflectionOptions = useMemo(() => (recipeOptions ?? []).filter((o) => o.name === "reflection_model" || o.name === "reflection_api_base"), [recipeOptions]);
  const reflectionBaseOption = reflectionOptions.find((o) => o.name === "reflection_api_base") ?? null;

  let body: Record<string, unknown> | null = null;
  let missing: string | null = null;
  const base: Record<string, unknown> = { kind };
  if (project.trim()) base.project = project.trim();
  // The file of examples is the `data` setting when the server lists one.
  const settings = listedValues({ ...values, ...(examples ? { data: examples.path } : {}) }, options);
  if (kind === "search" || kind === "merge") {
    if (!text.trim()) missing = kind === "search" ? "Open or paste a search file." : "Open or paste a merge file.";
    else body = { ...base, ...settings, source_text: text };
  } else if (kind === "recipe") {
    if (recipePath) body = { ...base, source_path: recipePath, ...(reflects ? listedValues(values, reflectionOptions) : {}) };
    else if (!text.trim()) missing = "Open or paste a recipe file, or choose one from the catalog.";
    else body = { ...base, source_text: text };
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
  // The check is said, not enforced: the run checks the file again itself (as `actuator run`, which
  // differs from this check in what it reads of this computer), and refuses at once where it can't.
  const checked = !chosenHarness && fileCheck && fileCheck.path === recipePath ? fileCheck : null;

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
  // The reflection model this job would run the recipe with (its rows below), checked with it.
  const reflectionModel = reflects && typeof values.reflection_model === "string" ? values.reflection_model.trim() : "";
  const reflectionBase = reflects && typeof values.reflection_api_base === "string" ? values.reflection_api_base.trim() : "";
  useEffect(() => {
    setHarnessCheck(null);
    setHarnessCheckError(null);
  }, [chosenHarness?.path]);
  useEffect(() => {
    if (!chosenHarness?.path) return;
    let live = true;
    // Typed values settle before they are checked; the last check stays shown meanwhile.
    const timer = window.setTimeout(() => {
      client
        .validateRecipeFile(chosenHarness.path!, {
          ...(reflectionModel ? { reflection_model: reflectionModel } : {}),
          ...(reflectionBase ? { reflection_api_base: reflectionBase } : {}),
        })
        .then(
          (res) => live && (setHarnessCheck(res), setHarnessCheckError(null)),
          (err) => live && setHarnessCheckError(err),
        );
    }, 350);
    return () => {
      live = false;
      window.clearTimeout(timer);
    };
  }, [client, chosenHarness?.path, usable, recheck, reflectionModel, reflectionBase]);
  const harnessBlocked = !chosenHarness
    ? null
    : harnessCheckError
      ? "This recipe couldn't be checked"
      : !harnessCheck
        ? "Checking this recipe…"
        : platformRefused(harnessCheck.readiness)
          ? "Agent tasks need a Linux computer with Docker"
        : !harnessCheck.ok
      ? !harnessCheck.compatibility
        ? "Fix the recipe's errors first"
        : hardwareRefused(harnessCheck.compatibility)
          ? "This computer can't run this recipe"
          : "Fix what the recipe check lists first"
      : harnessCheck.readiness && harnessCheck.readiness.length > 0
        ? `This computer needs ${harnessCheck.readiness.length === 1 ? "one more thing" : `${harnessCheck.readiness.length} more things`} first`
        : null;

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
        : missing || harnessBlocked || (busy ? "Starting…" : null),
  );

  const catalogEntries = useMemo(() => {
    const raw = recipes?.catalog ?? null;
    if (!raw) return null;
    // Compatible catalog recipes first, preserving catalog order within each group.
    return [...raw.filter((c) => c.available !== false), ...raw.filter((c) => c.available === false)];
  }, [recipes]);
  // The catalog by what its recipes do, in the catalog's own order of kinds.
  const catalogGroups = useMemo(() => {
    const groups = new Map<string, NonNullable<typeof catalogEntries>>();
    for (const c of catalogEntries ?? []) groups.set(c.category ?? "", [...(groups.get(c.category ?? "") ?? []), c]);
    return Array.from(groups.entries());
  }, [catalogEntries]);
  const chosenCatalog = recipePath ? catalogEntries?.find((c) => c.path === recipePath) ?? null : null;
  const fromCatalog = Boolean(chosenCatalog);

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

      {/* A search and a recipe file train, as a training run does: said before Start, as there. */}
      {(kind === "search" || kind === "recipe") && processorNote(doctor) && (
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
          <>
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
          </>
        )}
        {(kind === "abliterate" || kind === "steer") && (
          <>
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
          </>
        )}
        {listed.has("data") && <ExamplesFile label={kind === "eval" ? "Test examples" : "Examples"} value={examples} onValue={setExamples} />}
        {options && (
          <KindOptionRows
            kind={kind}
            options={options}
            values={values}
            onChange={(name, v) => setValues((x) => ({ ...x, [name]: v }))}
            skip={[
              "data", "artifact", "job", "model", "spec", "config",
              // Judging against the original scores both as a run does, so the core reads none of
              // these; re-scoring a run's saved answers is the verdict's own action, not a judging.
              ...(kind === "eval" ? ["tokenizer", "device", "dtype", "batch_size", "chat_template", "max_new_tokens", "regrade", "verifier", "group_col"] : []),
            ]}
            plain={kind === "eval" ? EVAL_HARNESS_WORDS : undefined}
          />
        )}
        {kind === "recipe" && chosenCatalog && (
          <div className="g-row">
            <span className="g-label">Recipe</span>
            <span className="g-val truncate" title={chosenCatalog.title || chosenCatalog.id}>
              {chosenCatalog.title || chosenCatalog.id}
            </span>
          </div>
        )}
        {reflects && reflectionOptions.length > 0 && (
          <KindOptionRows
            kind="recipe"
            options={reflectionOptions}
            values={values}
            onChange={(name, v) => setValues((x) => ({ ...x, [name]: v }))}
            plain={{
              reflection_model: {
                label: "Reflection model",
                help: `The model that reads what went wrong and suggests changes to the harness.${chosenHarness?.preset?.reflection_model ? ` Left empty, it is the one the recipe names, ${chosenHarness.preset.reflection_model}.` : ""} A Claude or OpenAI model needs its API key set where Actuator starts; a model served on this computer, through Ollama (ollama/name, for example ollama/qwen3:8b) or any OpenAI-compatible server at the address below, needs none.`,
              },
              reflection_api_base: { label: "Reflection model's server", help: reflectionBaseOption ? optionHelp(reflectionBaseOption) : "" },
            }}
          />
        )}
        {kind === "recipe" && recipePath && !fromCatalog && (
          <div className="g-row">
            <span className="g-label">Recipe file</span>
            <span className="g-val truncate" title={recipePath}>
              {lastPart(recipePath)}
            </span>
            <div className="g-actions">
              <button type="button" className="btn btn-sm" onClick={() => setRecipePath(null)}>
                Use Another…
              </button>
            </div>
          </div>
        )}
      </div>
      {optionsError && <div className="banner banner-bad">{optionsError}</div>}

      {(kind === "search" || kind === "merge" || kind === "recipe") && !recipePath && (
        <section className="panel">
          <YamlSource
            label={kind === "search" ? "Search file" : kind === "merge" ? "Merge file" : "Recipe file"}
            text={text}
            onText={(t) => setText(t)}
            validate={kind === "recipe"}
          />
        </section>
      )}

      {chosenCatalog?.available === false && chosenCatalog.hardware_note && !(chosenHarness && harnessCheck?.compatibility && !harnessCheck.compatibility.ok) && !(chosenHarness && platformRefused(harnessCheck?.readiness)) && (
        <div className="banner banner-warn" role="note">
          {chosenCatalog.title || chosenCatalog.id}: {chosenCatalog.hardware_note}.
        </div>
      )}
      {/* A recipe file a run ran (Train Again) is checked here; a non-harness catalog recipe under its row. */}
      {kind === "recipe" && recipePath && !fromCatalog && !chosenHarness && <RecipeFileCheck check={checked} />}
      {chosenHarness && harnessCheckError != null && <Failure error={harnessCheckError} where={{ failed: "This recipe couldn't be checked" }} />}
      {chosenHarness && harnessCheck?.compatibility && <CompatibilityNotes report={harnessCheck.compatibility} skip={new Set((harnessCheck.readiness ?? []).map((r) => r.code))} />}
      {chosenHarness && harnessCheck && !harnessCheck.ok && !harnessCheck.compatibility && !platformRefused(harnessCheck.readiness) && <RecipeCheck result={harnessCheck} />}
      {chosenHarness && harnessCheck?.readiness && (
        <ReadinessList
          items={harnessCheck.readiness}
          onRecheck={() => setRecheck((n) => n + 1)}
          onField={reflects && reflectionOptions.length > 0 ? (field) => document.getElementById(`kind-opt-${field}`)?.focus() : undefined}
        />
      )}

      {kind === "recipe" && catalogEntries && catalogEntries.length > 0 && (
        <section className="panel">
          <div className="panel-head">
            <h2>From the Recipe Catalog</h2>
            {fromCatalog && (
              <button type="button" className="link" onClick={() => setRecipePath(null)}>
                Use a File Instead
              </button>
            )}
          </div>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Recipe</th>
                  <th>Model</th>
                  <th>Method</th>
                  <th className="num">Needs</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {catalogGroups.map(([category, entries]) => (
                  <Fragment key={category || "other"}>
                    {catalogGroups.length > 1 && (
                      <tr className="table-group">
                        <th colSpan={5} scope="colgroup">
                          {CATEGORY_WORDS[category] ?? (category ? words(category) : "Other")}
                        </th>
                      </tr>
                    )}
                    {entries.map((c) => (
                      <Fragment key={c.id}>
                        <tr className={recipePath === c.path ? "is-chosen" : ""}>
                          <td className="cell-text">
                            <strong>{c.title || c.id}</strong>
                            {c.available === false && c.hardware_note && <div className="tone-warn">{c.hardware_note}</div>}
                            {c.description && <div className="muted">{c.description}</div>}
                          </td>
                          <td className="mono">{c.model}</td>
                          <td>{c.method}</td>
                          <td className="num">{c.min_vram_gb != null ? `${c.min_vram_gb} GiB` : ""}</td>
                          <td>
                            <button type="button" className="btn btn-sm" disabled={!c.path} onClick={() => c.path && setRecipePath(c.path)}>
                              {recipePath === c.path ? "Chosen" : "Use"}
                            </button>
                          </td>
                        </tr>
                        {recipePath !== null && recipePath === c.path && !chosenHarness && (
                          <tr className="table-check">
                            <td colSpan={5}>
                              <RecipeFileCheck check={checked} />
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    ))}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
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
