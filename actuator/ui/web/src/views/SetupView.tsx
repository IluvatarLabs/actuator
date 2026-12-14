// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { Failure, focusWhenShown, Refusal, refusalTitle } from "../components/Refusal";
import { compatNotes } from "../compat";
import { Fragment, useEffect, useMemo, useRef, useState, type Dispatch, type SetStateAction } from "react";
import { usePrimary, useApp } from "../context";
import { commandLine, type InspectorTab } from "../components/Inspector";
import { IconCheck, IconChevronDown, IconCloudDown, IconEdit, IconFile, IconSliders, IconUpload, IconX } from "../components/Icons";
import { Menu, useMenu } from "../components/Menu";
import { SettingControl } from "../components/SettingControl";
import { MOD } from "../desktop";
import {
  awaitsModel,
  draftModel,
  examplesName,
  FIT_WORDS,
  generateRequest,
  needsMark,
  newPair,
  pairsToJsonl,
  SAMPLE_SPEC,
  withRemedy,
} from "../draft";
import { readRun, runName } from "../run";
import { ADVANCED_NAMES, BIND, ES_BIND, optionForFlag, optionForMachine, optionHelp, optionLabel, optionMap, showValue } from "../settings";
import { errorText, formatBytes, formatGib, modelShort, plural, productName, words } from "../strings";
import { ApiError } from "../api";
import { machineName, processorNote } from "../components/Sidebar";
import type {
  DataPreviewResponse,
  JobSummary,
  LocalModelItem,
  ModelCatalogEntry,
  RefusalRecord,
  RemedyItem,
  SetupDraft,
  TrainOption,
  TrainPreviewResponse,
} from "../types";

/** The core's fit (`estimate.fit.fit`) as the pill's and meter's tone. */
const FIT_TONE: Record<string, string> = { fits: "is-good", fits_low_memory: "is-warn", too_big: "is-bad", not_checked: "" };

const DATA_TYPES = ".jsonl,.json,.csv,.parquet,.txt";
const DOC_TYPES = ".pdf,.docx,.md,.markdown,.txt";

const DEPTH_WORDS: Record<string, string> = { fast: "Quick try", balanced: "Balanced", best: "Thorough" };
/** Shortest to longest, as the words read; any other length the server lists follows. */
const depthRank = (name: string) => {
  const i = ["fast", "balanced", "best"].indexOf(name);
  return i < 0 ? 3 : i;
};
/** A goal in the server's own words (its option's `choice_words`), first letter capital. */
function goalWords(goal: TrainOption | undefined, value: string): string {
  if (value === "es") return "Evolution Strategies (backprop-free RL)";
  const said = goal?.choice_words?.[value];
  if (said) return said[0].toUpperCase() + said.slice(1);
  if (value === "circuit-breaker" || value === "circuit_breaker") return "Circuit breaker (safety guardrails)";
  return words(value);
}

interface SetupViewProps {
  draft: SetupDraft;
  setDraft: Dispatch<SetStateAction<SetupDraft>>;
  preview: TrainPreviewResponse | null;
  previewError: string | null;
  previewLoading: boolean;
  /** Why the request cannot be sent yet. */
  missing: string | null;
  submitting: boolean;
  /** Start Training's own refused request. */
  submitError: unknown;
  onStart: () => void;
  onOpenInspector: (tab: InspectorTab) => void;
}

export function SetupView(props: SetupViewProps) {
  const { draft, setDraft, preview } = props;
  const app = useApp();
  const { client, options, addons, jobs, doctor, usable, installEngine, everySetting, upsertJob, go } = app;
  const listed = useMemo(() => optionMap(options), [options]);
  const [mode, setMode] = useState<"basic" | "advanced">("basic");
  const [generating, setGenerating] = useState(false);
  const [generateError, setGenerateError] = useState<unknown>(null);
  useEffect(() => setGenerateError(null), [usable]);

  const engine = addons.find((a) => a.name === "engine") ?? null;
  const refused = preview?.refused ?? null;
  // Whether this computer trains comes from the plan where there is one, else from the engine's
  // own report; a part the engine adds that training does not use is offered where it is needed.
  const plan = preview?.plan;
  const engineMissing = plan
    ? plan.engine_installed === false
    : refused?.code === "engine_missing" || (engine !== null && engine.ready === false);
  /** The engine card is shown: it alone says the engine is missing. */
  const engineCard = engineMissing && engine !== null;
  const documents = draft.source?.type === "documents";
  const gen = generateRequest(draft);

  const writeExamples = async () => {
    if (!gen.body) return;
    setGenerating(true);
    setGenerateError(null);
    try {
      const created = await client.createJob(gen.body);
      upsertJob(created);
      go({ to: "run", jobId: created.id, stage: "training" });
    } catch (err) {
      setGenerateError(err);
    } finally {
      setGenerating(false);
    }
  };

  let primaryLabel = "Start Training";
  let primaryRun = props.onStart;
  let blocked: string | null = null;
  if (documents) {
    primaryLabel = "Write Examples";
    primaryRun = writeExamples;
    blocked = gen.missing || (generating ? "Starting…" : null);
  } else if (engineMissing) {
    primaryLabel = "Install the Training Engine";
    primaryRun = installEngine;
  } else {
    blocked =
      props.missing ||
      (refused ? refusalTitle(refused, "start") : null) ||
      props.previewError ||
      (props.submitting ? "Starting…" : null);
  }
  usePrimary(primaryLabel, primaryRun, blocked);

  const set = (name: string, value: unknown) =>
    setDraft((d) => {
      const values = { ...d.values };
      if (value === undefined) delete values[name];
      else values[name] = value;
      return { ...d, values };
    });

  const setGoal = (next: string | undefined) =>
    setDraft((d) => {
      const values = { ...d.values };
      const wasEs = values[BIND.goal] === "es";
      if (next === undefined) delete values[BIND.goal];
      else values[BIND.goal] = next;
      if (wasEs && next !== "es") {
        for (const key of Object.keys(values)) {
          if (key.startsWith("es_")) delete values[key];
        }
      }
      return { ...d, values };
    });

  // Low Memory takes the 4-bit scheme this machine's engine uses, once the plan names it.
  const quant4 = preview?.plan?.quant_4bit ?? null;
  const lowName = optionForFlag(options, "--low-memory")?.name ?? null;
  const quantName = listed.get(BIND.quantization)?.name ?? null;
  const lowOn = lowName !== null && draft.values[lowName] === true;
  const quantSet = quantName !== null && draft.values[quantName] !== undefined;
  useEffect(() => {
    if (lowOn && quantName && quant4 && !quantSet) set(quantName, quant4);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lowOn, quantSet, quantName, quant4]);

  // A remedy applied to this draft: the field it names, or the settings it sets; none where it
  // would change nothing (a setting the server does not list, or one already set).
  const applyRemedy = (remedy: RemedyItem): (() => void) | null => {
    if (remedy.choose === "model")
      return listed.has(BIND.model)
        ? () => {
            setMode("basic");
            focusWhenShown("setup-model");
          }
        : null;
    if (remedy.choose === "data") return () => document.getElementById("data-choose")?.click();
    if (remedy.choose === "reward")
      return listed.has(BIND.reward)
        ? () => {
            setMode("basic");
            focusWhenShown("setup-reward");
          }
        : null;
    const quant = preview?.plan?.quant_4bit ?? null;
    const changes = JSON.stringify(withRemedy(draft, remedy, options, quant).values) !== JSON.stringify(draft.values);
    return changes ? () => setDraft((d) => withRemedy(d, remedy, options, quant)) : null;
  };

  const again = draft.againFrom ? jobs.find((j) => j.id === draft.againFrom) ?? null : null;
  const rows = useDataPreview(draft);
  const onProcessor = processorNote(doctor);
  const isEs = draft.values[BIND.goal] === "es";
  // How answers are scored: asked of prompts without answers and Evolution Strategies runs
  // (an environment scores its own tasks).
  const scored =
    draft.source?.type !== "environment" &&
    (isEs || rows.data?.shape === "prompt-only" || refused?.code === "reward_needed" || draft.values[BIND.reward] !== undefined);

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>{again ? "Train Again" : "New Training Run"}</h1>
          <p className="subline">
            {again
              ? `${again.project ?? ""} · starting from ${runName(again)}'s examples and settings`
              : "Choose your examples. Everything else can stay as it is, or open Advanced to change it."}
          </p>
        </div>
      </header>

      {/* Said once: this card names what is missing, for which computer and its size; Start
          Training (the toolbar's and Run Preview's) is the one Install. */}
      {engineCard && engine && (
        <section className="engine-card">
          <div>
            <h2>This computer needs the Training Engine to train</h2>
            <p className="muted">
              {engine.status === "installing"
                ? "Installing…"
                : [
                    engine.for ? `For ${engine.for}` : machineName(doctor),
                    engine.download_bytes ? `${formatBytes(engine.download_bytes)} to download` : null,
                  ]
                    .filter(Boolean)
                    .join(" · ") || engine.description}
            </p>
          </div>
          <div className="engine-actions">
            <button type="button" className="btn btn-plain" onClick={() => go({ to: "library", page: "computer" })}>
              Train on Another Computer…
            </button>
          </div>
        </section>
      )}

      <div className="wells">
        <DataWell draft={draft} setDraft={setDraft} preview={preview} rows={rows} />
        <HeldBackWell draft={draft} set={set} preview={preview} />
        <ObjectiveWell draft={draft} setGoal={setGoal} />
      </div>

      {/* The examples' refusal, once, with its action (the engine's is the card's). */}
      {rows.refusal && !(engineCard && needsEngine(rows.refusal)) && (
        <Refusal record={rows.refusal} where={{ failed: "Can't read these examples" }} act={applyRemedy} />
      )}
      <SourceEditor draft={draft} setDraft={setDraft} rows={rows} engineSaid={engineCard} />
      {documents && generateError !== null && <Failure error={generateError} where={{ failed: "Can't write the examples" }} />}

      {!documents && (
        <div className="setup-lower">
          <div>
            <div className="section-head">
              <h2>Model and Settings</h2>
              <div className="seg" role="radiogroup" aria-label="How much to show">
                <button type="button" role="radio" aria-checked={mode === "basic"} className={mode === "basic" ? "is-active" : ""} onClick={() => setMode("basic")}>
                  Basic
                </button>
                <button type="button" role="radio" aria-checked={mode === "advanced"} className={mode === "advanced" ? "is-active" : ""} onClick={() => setMode("advanced")}>
                  Advanced
                </button>
                <button type="button" role="radio" aria-checked={false} onClick={() => props.onOpenInspector("settings")} title="Every setting, in the Inspector">
                  All
                </button>
              </div>
            </div>
            {/* Standing, not a toast: training here is on the processor, slow, and not recommended. */}
            {onProcessor && (
              <div className="banner banner-warn" role="note">
                {onProcessor}
              </div>
            )}
            {isEs && (
              <div className="banner banner-note" role="note">
                Optimizes full weights with inference-only VRAM (~1× model size) — ideal for verifiable rewards and tight GPUs.
              </div>
            )}
            <div className="group">
              <div className="g-row">
                <label className="g-label" htmlFor="setup-project">
                  Project
                </label>
                <input
                  id="setup-project"
                  className="input"
                  placeholder="Named after the examples"
                  value={draft.project}
                  maxLength={80}
                  onChange={(e) => setDraft((d) => ({ ...d, project: e.target.value }))}
                />
              </div>
              {listed.has(BIND.model) && <ModelRow draft={draft} set={set} />}
              <DepthRow draft={draft} setDraft={setDraft} preview={preview} />
              {draft.values[BIND.goal] === "distill" && listed.has(BIND.teacher) && (
                <OptionRow opt={listed.get(BIND.teacher)!} value={draft.values[BIND.teacher]} set={set} id="setup-teacher" />
              )}
              {scored && listed.has(BIND.reward) && (
                <OptionRow opt={listed.get(BIND.reward)!} value={draft.values[BIND.reward]} set={set} id="setup-reward" />
              )}
              {mode === "advanced" && <AdvancedGrid draft={draft} set={set} setDraft={setDraft} preview={preview} onAll={() => props.onOpenInspector("settings")} />}
            </div>
          </div>
          <RunPreview {...props} engineSaid={engineCard} label={primaryLabel} run={primaryRun} blocked={blocked} onRemedy={applyRemedy} />
        </div>
      )}
      {documents && everySetting && gen.body && (
        <pre className="code code-under">{JSON.stringify(gen.body, null, 2)}</pre>
      )}
      {!options && (
        <p className="muted note">
          Actuator did not list its training settings, so only the examples and the project can be chosen here.
        </p>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ the three wells

type Rows = { data: DataPreviewResponse | null; error: string | null; refusal: RefusalRecord | null };

/** A refusal that installing the training engine answers. */
function needsEngine(refusal: RefusalRecord | null | undefined): boolean {
  return Boolean(refusal?.remedies?.some((r) => r.addon === "engine"));
}

function DataWell({
  draft,
  setDraft,
  preview,
  rows,
}: {
  draft: SetupDraft;
  setDraft: Dispatch<SetStateAction<SetupDraft>>;
  preview: TrainPreviewResponse | null;
  rows: Rows;
}) {
  const { client, environments } = useApp();
  const menu = useMenu();
  const fileRef = useRef<HTMLInputElement | null>(null);
  const docRef = useRef<HTMLInputElement | null>(null);
  const [sending, setSending] = useState<{ name: string; fraction: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const src = draft.source;

  const send = async (file: File, asDocuments: boolean) => {
    setError(null);
    setSending({ name: file.name, fraction: 0 });
    try {
      const rec = await client.uploadFile(file, (fraction) => setSending({ name: file.name, fraction }));
      setDraft((d) => ({
        ...d,
        columns: {},
        source: asDocuments
          ? { type: "documents", path: rec.path, name: rec.filename, size: rec.size_bytes }
          : { type: "file", path: rec.path, name: rec.filename, size: rec.size_bytes },
      }));
    } catch (err) {
      setError(errorText(err));
    } finally {
      setSending(null);
    }
  };

  let main = "Drop a file here";
  let sub = "JSONL, JSON, CSV, Parquet or text; or documents to write examples from";
  let icon = <IconUpload size={18} />;
  let tone = "";
  if (src?.type === "file") {
    main = src.name;
    sub = [rows.data ? plural(rows.data.rows, "row") : null, formatBytes(src.size)].filter(Boolean).join(" · ") || "Reading…";
    icon = <IconFile size={18} />;
    tone = "is-good";
  } else if (src?.type === "sample") {
    main = "The sample";
    sub = rows.data ? `${plural(rows.data.rows, "short answer")} to try training with` : "Short answers to try training with";
    icon = <IconFile size={18} />;
    tone = "is-good";
  } else if (src?.type === "pairs") {
    const n = pairsToJsonl(draft.pairs).split("\n").filter(Boolean).length;
    main = n ? plural(n, "typed example") : "Type your examples below";
    sub = "Each is a question and the answer to give";
    icon = <IconEdit size={18} />;
    tone = n ? "is-good" : "";
  } else if (src?.type === "text") {
    main = "Pasted examples";
    sub = rows.data ? plural(rows.data.rows, "row") : draft.rawText.trim() ? "Reading…" : "Paste them below";
    icon = <IconEdit size={18} />;
  } else if (src?.type === "hub") {
    main = src.id || "A Hugging Face dataset";
    sub = rows.data ? plural(rows.data.rows, "row") : src.id ? "From Hugging Face" : "Name it below";
    icon = <IconCloudDown size={18} />;
  } else if (src?.type === "environment") {
    const env = environments?.find((e) => e.spec === src.spec);
    main = env ? env.title : "A built-in environment";
    sub = env ? `${plural(env.num_tasks, "task")} a checker scores` : "Choose it below";
    icon = <IconSliders size={18} />;
    tone = env ? "is-good" : "";
  } else if (src?.type === "documents") {
    main = src.name;
    sub = "Examples are written from it first";
    icon = <IconFile size={18} />;
  }
  if (sending) {
    main = sending.name;
    sub = `Sending… ${Math.round(sending.fraction * 100)}%`;
  }
  const split = preview?.split;
  const sampleNote =
    src?.type === "sample" && split && (split.unseen ?? 0) === 0
      ? "This sample is too small to hold examples back, so it trains without a verdict."
      : null;

  return (
    <section
      className="well is-primary"
      aria-label="Training data"
      onDragOver={(e) => e.preventDefault()}
      onDrop={(e) => {
        e.preventDefault(); // this well takes the drop; the window does not start a new project
        const file = e.dataTransfer.files?.[0];
        if (file) void send(file, /\.(pdf|docx|md|markdown)$/i.test(file.name));
      }}
    >
      <div className="well-top">
        <span>Training Data</span>
        {!src && (
          <button type="button" className="link" onClick={() => setDraft((d) => ({ ...d, source: { type: "sample" }, columns: {} }))}>
            Try the Sample
          </button>
        )}
        {src && (
          <button type="button" className="link" onClick={() => setDraft((d) => ({ ...d, source: null, columns: {} }))}>
            Clear
          </button>
        )}
      </div>
      <div className="well-center">
        <span className={`well-icon ${tone}`}>{icon}</span>
        <div className="well-main truncate" title={main}>
          {main}
        </div>
        <div className="well-sub">{error || (rows.refusal ? null : rows.error) || sampleNote || sub}</div>
      </div>
      <div className="well-foot">
        <button
          id="data-choose"
          type="button"
          className="select-button"
          aria-haspopup="menu"
          onClick={(e) => menu.openUnder(e.currentTarget)}
        >
          <span>Choose…</span>
          <IconChevronDown size={12} />
        </button>
      </div>
      <input ref={fileRef} type="file" hidden accept={DATA_TYPES} onChange={(e) => e.target.files?.[0] && void send(e.target.files[0], false)} />
      <input ref={docRef} type="file" hidden accept={DOC_TYPES} onChange={(e) => e.target.files?.[0] && void send(e.target.files[0], true)} />
      {menu.at && (
        <Menu
          label="Training data"
          at={menu.at}
          onClose={menu.close}
          items={[
            { label: "Choose File…", run: () => fileRef.current?.click() },
            { label: "Try the Sample", run: () => setDraft((d) => ({ ...d, source: { type: "sample" }, columns: {} })) },
            "separator",
            { label: "Type Examples", run: () => setDraft((d) => ({ ...d, source: { type: "pairs" }, columns: {} })) },
            { label: "Paste a File's Text", run: () => setDraft((d) => ({ ...d, source: { type: "text", format: "source.jsonl" }, columns: {} })) },
            { label: "From Hugging Face…", run: () => setDraft((d) => ({ ...d, source: { type: "hub", id: "" }, columns: {} })) },
            ...(environments && environments.length > 0
              ? [
                  {
                    label: "From a Built-in Environment…",
                    run: () => setDraft((d) => ({ ...d, source: { type: "environment" as const, spec: "" }, columns: {} })),
                  },
                ]
              : []),
            "separator",
            { label: "Write Examples from Documents…", run: () => docRef.current?.click() },
          ]}
        />
      )}
    </section>
  );
}

function HeldBackWell({ draft, set, preview }: { draft: SetupDraft; set: (n: string, v: unknown) => void; preview: TrainPreviewResponse | null }) {
  const { options } = useApp();
  const listed = optionMap(options);
  const none = draft.values[BIND.noEval] === true;
  const strict = draft.values[BIND.strict] === true;
  const share = draft.values[BIND.unseen];
  const unseenOpt = listed.get(BIND.unseen);
  const choice = none ? "none" : share !== undefined ? "share" : strict ? "strict" : "auto";
  const split = preview?.split;

  // The core holds examples back only when there are enough of them; then the run has no verdict.
  const tooFew = !none && split?.unseen === 0;
  const main = none || tooFew ? "No verdict" : share !== undefined ? `${Math.round(Number(share) * 100)}% held back` : "Automatic";
  const sub = none
    ? "Trains on every example and skips the verdict"
    : tooFew
      ? "Too few examples to hold any back, so this run will have no verdict"
      : split && split.unseen !== undefined
      ? `${plural(split.unseen, "example")} held back${split.dev ? `, ${split.dev} to watch training` : ""}`
      : "How many is decided from your examples";

  const choose = (next: string) => {
    if (listed.has(BIND.noEval)) set(BIND.noEval, next === "none" ? true : undefined);
    if (listed.has(BIND.strict)) set(BIND.strict, next === "strict" ? true : undefined);
    if (unseenOpt) set(BIND.unseen, next === "share" ? (typeof unseenOpt.default === "number" ? unseenOpt.default : 0.1) : undefined);
  };

  return (
    <section className="well" aria-label="Held back for the verdict">
      <div className="well-top">
        <span>Held Back for the Verdict</span>
        <span className={none || tooFew ? "tone-warn" : "tone-good"}>{none || tooFew ? "Off" : "On"}</span>
      </div>
      <div className="well-center">
        <span className="well-icon is-neutral">
          <IconCheck size={18} />
        </span>
        <div className="well-main">{main}</div>
        <div className="well-sub">{sub}</div>
        {choice === "share" && unseenOpt && (
          <label className="inline-field">
            <span>Share held back</span>
            <input
              className="input input-sm is-number"
              inputMode="decimal"
              value={String(share ?? "")}
              aria-label="Share of examples held back"
              onChange={(e) => {
                const n = Number(e.target.value);
                set(BIND.unseen, e.target.value.trim() === "" ? undefined : Number.isFinite(n) ? n : e.target.value);
              }}
            />
          </label>
        )}
      </div>
      <div className="well-foot">
        <select className="select" aria-label="How examples are held back" value={choice} onChange={(e) => choose(e.target.value)}>
          <option value="auto">Automatic (recommended)</option>
          {unseenOpt && <option value="share">Hold Back a Share…</option>}
          {listed.has(BIND.strict) && <option value="strict">Automatic, Judged on the Saved File</option>}
          {listed.has(BIND.noEval) && <option value="none">None (skip the verdict)</option>}
        </select>
      </div>
    </section>
  );
}

function ObjectiveWell({ draft, setGoal }: { draft: SetupDraft; setGoal: (v: string | undefined) => void }) {
  const { options } = useApp();
  const goal = optionMap(options).get(BIND.goal);
  const value = (draft.values[BIND.goal] as string | undefined) ?? (typeof goal?.default === "string" ? goal.default : "auto");
  const main = goalWords(goal, value);
  return (
    <section className="well" aria-label="What it learns">
      <div className="well-top">
        <span>What It Learns</span>
        {value === "auto" && <span className="muted">Automatic</span>}
      </div>
      <div className="well-center">
        <span className="well-icon is-neutral">
          <IconSliders size={18} />
        </span>
        <div className="well-main">{main}</div>
      </div>
      <div className="well-foot">
        {goal?.choices ? (
          <select
            className="select"
            aria-label="What it learns"
            value={value}
            onChange={(e) => setGoal(e.target.value === goal.default ? undefined : e.target.value)}
          >
            {goal.choices.map((c) => (
              <option key={String(c)} value={String(c)}>
                {goalWords(goal, String(c)) + (c === goal.default ? " (default)" : "")}
              </option>
            ))}
          </select>
        ) : (
          <span className="muted">Read from your examples</span>
        )}
      </div>
    </section>
  );
}

// ------------------------------------------------------------------ the chosen source

function useDataPreview(draft: SetupDraft): Rows {
  const { client, usable } = useApp();
  const [state, setState] = useState<Rows>({ data: null, error: null, refusal: null });
  const src = draft.source;
  const body = useMemo((): Record<string, unknown> | null => {
    const columns = Object.keys(draft.columns).length ? draft.columns : undefined;
    if (src?.type === "file") return { source: src.path, columns };
    if (src?.type === "hub" && src.id.trim()) return { source: src.id.trim(), columns };
    if (src?.type === "sample") return { source: SAMPLE_SPEC, columns };
    if (src?.type === "text" && draft.rawText.trim()) return { source_text: draft.rawText, source_name: src.format, columns };
    return null;
  }, [src, draft.columns, draft.rawText]);
  const key = JSON.stringify(body);
  useEffect(() => {
    if (!body) {
      setState({ data: null, error: null, refusal: null });
      return;
    }
    let live = true;
    const t = setTimeout(() => {
      client.dataPreview(body).then(
        (data) => live && setState({ data, error: null, refusal: null }),
        (err) => live && setState({ data: null, error: errorText(err), refusal: err instanceof ApiError ? (err.refusal ?? null) : null }),
      );
    }, 350);
    return () => {
      live = false;
      clearTimeout(t);
    };
    // `usable`: rows refused for want of an add-on are read again once it can be used.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [client, key, usable]);
  return state;
}

function SourceEditor({
  draft,
  setDraft,
  rows,
  engineSaid,
}: {
  draft: SetupDraft;
  setDraft: Dispatch<SetStateAction<SetupDraft>>;
  rows: Rows;
  /** The page already says the training engine is missing. */
  engineSaid: boolean;
}) {
  const src = draft.source;
  const [showRows, setShowRows] = useState(false);
  if (!src) return null;

  if (src.type === "pairs") {
    return (
      <section className="panel" aria-label="Typed examples">
        <div className="panel-head">
          <h2>Your Examples</h2>
          <span className="muted">A question, and the answer the trained model should give.</span>
        </div>
        <div className="pairs">
          {draft.pairs.map((p, i) => (
            <div key={p.id} className="pair">
              <textarea
                className="input"
                rows={2}
                placeholder="Question"
                aria-label={`Question ${i + 1}`}
                value={p.prompt}
                onChange={(e) => setDraft((d) => ({ ...d, pairs: d.pairs.map((x) => (x.id === p.id ? { ...x, prompt: e.target.value } : x)) }))}
              />
              <textarea
                className="input"
                rows={2}
                placeholder="Answer"
                aria-label={`Answer ${i + 1}`}
                value={p.completion}
                onChange={(e) => setDraft((d) => ({ ...d, pairs: d.pairs.map((x) => (x.id === p.id ? { ...x, completion: e.target.value } : x)) }))}
              />
              <button
                type="button"
                className="icon-btn"
                aria-label={`Remove example ${i + 1}`}
                disabled={draft.pairs.length === 1}
                onClick={() => setDraft((d) => ({ ...d, pairs: d.pairs.filter((x) => x.id !== p.id) }))}
              >
                <IconX size={14} />
              </button>
            </div>
          ))}
        </div>
        <button type="button" className="btn btn-sm" onClick={() => setDraft((d) => ({ ...d, pairs: [...d.pairs, newPair()] }))}>
          Add Example
        </button>
      </section>
    );
  }

  if (src.type === "text") {
    return (
      <section className="panel" aria-label="Pasted examples">
        <div className="panel-head">
          <h2>Paste Your Examples</h2>
          <select
            className="select select-auto"
            aria-label="Format"
            value={src.format}
            onChange={(e) => setDraft((d) => ({ ...d, source: { type: "text", format: e.target.value as "source.jsonl" | "source.csv" | "source.txt" } }))}
          >
            <option value="source.jsonl">JSON Lines</option>
            <option value="source.csv">CSV</option>
            <option value="source.txt">Plain text</option>
          </select>
        </div>
        <textarea
          className="input code-edit"
          rows={10}
          spellCheck={false}
          aria-label="Examples"
          value={draft.rawText}
          onChange={(e) => setDraft((d) => ({ ...d, rawText: e.target.value }))}
        />
        {rows.data && <ColumnsPanel data={rows.data} draft={draft} setDraft={setDraft} />}
      </section>
    );
  }

  if (src.type === "hub") return <HubPicker draft={draft} setDraft={setDraft} rows={rows} engineSaid={engineSaid} />;
  if (src.type === "environment") return <EnvironmentPicker draft={draft} setDraft={setDraft} />;
  if (src.type === "documents") return <DocumentsPanel draft={draft} setDraft={setDraft} />;

  // A file or the sample: its rows and columns, one click away.
  if (!rows.data) return null;
  return (
    <section className="panel is-quiet" aria-label="Rows">
      <div className="panel-head">
        <h2>
          {plural(rows.data.rows, "row")}
          {rows.data.shape ? <span className="muted"> · read as {words(rows.data.shape)}</span> : null}
        </h2>
        <button type="button" className="link" onClick={() => setShowRows((v) => !v)}>
          {showRows ? "Hide Rows" : "Show Rows and Columns"}
        </button>
      </div>
      {(showRows || !rows.data.shape) && <ColumnsPanel data={rows.data} draft={draft} setDraft={setDraft} />}
    </section>
  );
}

/** The rows as training reads them, and which column fills which field (Change Columns). */
export function ColumnsPanel({
  data,
  draft,
  setDraft,
}: {
  data: DataPreviewResponse;
  draft: { columns: Record<string, string> };
  setDraft: (update: (d: SetupDraft) => SetupDraft) => void;
}) {
  const readAs = useMemo(() => {
    const out: Record<string, string> = {};
    for (const [field, column] of Object.entries(data.read || {})) out[column] = field;
    return out;
  }, [data.read]);
  const current = Object.keys(draft.columns).length ? draft.columns : readAs;
  const sample = data.sample.slice(0, 5);
  const shownColumns = sample.length ? Array.from(new Set(sample.flatMap((r) => Object.keys(r)))).slice(0, 6) : [];

  return (
    <div className="columns-panel">
      {!data.shape && (
        <div className="banner banner-warn">
          These columns are not ones training knows. Say which column is the question and which the answer.
        </div>
      )}
      <div className="column-map">
        {data.columns.map((col) => (
          <label key={col} className="column-map-row">
            <span className="mono truncate">{col}</span>
            <select
              className="select"
              value={current[col] ?? ""}
              onChange={(e) =>
                setDraft((d) => {
                  const next = { ...current };
                  if (e.target.value) next[col] = e.target.value;
                  else delete next[col];
                  return { ...d, columns: next };
                })
              }
            >
              <option value="">Not used</option>
              {data.targets.map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
          </label>
        ))}
      </div>
      {Object.keys(draft.columns).length > 0 && (
        <button type="button" className="link" onClick={() => setDraft((d) => ({ ...d, columns: {} }))}>
          Read the Columns as Training Would
        </button>
      )}
      {sample.length > 0 && (
        <div className="table-wrap">
          <table className="table">
            <thead>
              <tr>
                {shownColumns.map((c) => (
                  <th key={c}>{c}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {sample.map((row, i) => (
                <tr key={i}>
                  {shownColumns.map((c) => (
                    <td key={c} className="cell-text">
                      {typeof row[c] === "string" ? (row[c] as string) : JSON.stringify(row[c] ?? "")}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/** A built-in environment, from the server's list: tasks the model tries and a checker scores. */
function EnvironmentPicker({ draft, setDraft }: { draft: SetupDraft; setDraft: Dispatch<SetStateAction<SetupDraft>> }) {
  const { environments } = useApp();
  const spec = draft.source?.type === "environment" ? draft.source.spec : "";
  return (
    <section className="panel" aria-label="Built-in environment">
      <div className="panel-head">
        <h2>A Built-in Environment</h2>
        <span className="muted">The model tries each task, and learns from how a checker scores its answers.</span>
      </div>
      <div className="choice-list" role="radiogroup" aria-label="Environment">
        {(environments ?? []).map((env) => (
          <button
            key={env.spec}
            type="button"
            role="radio"
            aria-checked={env.spec === spec}
            className={`choice is-stacked${env.spec === spec ? " is-selected" : ""}`}
            onClick={() => setDraft((d) => ({ ...d, source: { type: "environment", spec: env.spec }, columns: {} }))}
          >
            <span className="choice-name">{env.title}</span>
            <span className="muted">{env.description}</span>
          </button>
        ))}
      </div>
    </section>
  );
}

function HubPicker({
  draft,
  setDraft,
  rows,
  engineSaid,
}: {
  draft: SetupDraft;
  setDraft: Dispatch<SetStateAction<SetupDraft>>;
  rows: Rows;
  engineSaid: boolean;
}) {
  const { client, usable } = useApp();
  const id = draft.source?.type === "hub" ? draft.source.id : "";
  const [found, setFound] = useState<{ id: string; downloads: number | null; gated: boolean }[]>([]);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => {
    if (id.trim().length < 2) {
      setFound([]);
      setError(null);
      return;
    }
    let live = true;
    const t = setTimeout(() => {
      client.hubDatasets(id.trim()).then(
        (r) => live && (setFound(r.datasets.slice(0, 8)), setError(null)),
        (err) => live && setError(err),
      );
    }, 350);
    return () => {
      live = false;
      clearTimeout(t);
    };
  }, [client, id, usable]);
  // Said once: the search's refusal is not repeated where the rows' refusal or the engine card says it.
  const refusal = error instanceof ApiError ? error.refusal ?? null : null;
  const said = refusal !== null && ((engineSaid && needsEngine(refusal)) || (rows.refusal !== null && rows.refusal.code === refusal.code));
  return (
    <section className="panel" aria-label="Hugging Face dataset">
      <div className="panel-head">
        <h2>A Dataset from Hugging Face</h2>
      </div>
      <input
        className="input"
        placeholder="owner/name"
        aria-label="Dataset"
        spellCheck={false}
        value={id}
        onChange={(e) => setDraft((d) => ({ ...d, source: { type: "hub", id: e.target.value }, columns: {} }))}
      />
      {error !== null && !said && <Failure error={error} where={{ failed: "Can't search Hugging Face" }} />}
      {found.length > 0 && !found.some((f) => f.id === id) && (
        <div className="choice-list">
          {found.map((f) => (
            <button key={f.id} type="button" className="choice" onClick={() => setDraft((d) => ({ ...d, source: { type: "hub", id: f.id }, columns: {} }))}>
              <span className="mono">{f.id}</span>
              <span className="muted">
                {f.downloads != null ? `${f.downloads.toLocaleString()} downloads` : ""}
                {f.gated ? " · needs access" : ""}
              </span>
            </button>
          ))}
        </div>
      )}
      {rows.data && <ColumnsPanel data={rows.data} draft={draft} setDraft={setDraft} />}
    </section>
  );
}

function DocumentsPanel({ draft, setDraft }: { draft: SetupDraft; setDraft: Dispatch<SetStateAction<SetupDraft>> }) {
  const { client, go } = useApp();
  const [local, setLocal] = useState<LocalModelItem[] | null>(null);
  const [ollama, setOllama] = useState<boolean | null>(null);
  useEffect(() => {
    let live = true;
    client.localModels().then(
      (r) => {
        if (!live) return;
        setLocal([...r.ollama, ...r.cached_hf]);
        setOllama(r.ollama_reachable);
        if (!draft.docModel && r.recommended) {
          const rec = r.recommended;
          setDraft((d) => ({ ...d, docModel: rec.spec || rec.id, docBackend: rec.backend, docEndpoint: rec.endpoint || "" }));
        }
      },
      () => live && setLocal([]),
    );
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [client]);

  const pick = (spec: string) => {
    const item = (local || []).find((m) => (m.spec || m.id) === spec);
    setDraft((d) => ({ ...d, docModel: spec, docBackend: item?.backend ?? d.docBackend, docEndpoint: item?.endpoint || "" }));
  };

  return (
    <section className="panel" aria-label="Write examples from documents">
      <div className="panel-head">
        <h2>Write Examples from {draft.source?.type === "documents" ? draft.source.name : "Documents"}</h2>
        <span className="muted">A model on this computer reads it and writes questions and answers. You train on them next.</span>
      </div>
      <div className="group">
        <div className="g-row">
          <label className="g-label" htmlFor="doc-model">
            Model that writes
          </label>
          {local === null ? (
            <span className="muted">Looking for models on this computer…</span>
          ) : local.length === 0 ? (
            <span className="muted">
              No model is on this computer yet.{" "}
              <button type="button" className="link" onClick={() => go({ to: "library", page: "models" })}>
                Starting Models
              </button>
            </span>
          ) : (
            <select id="doc-model" className="select" value={draft.docModel} onChange={(e) => pick(e.target.value)}>
              {!draft.docModel && <option value="">Choose a model</option>}
              {local.map((m) => (
                <option key={`${m.backend}-${m.spec || m.id}`} value={m.spec || m.id}>
                  {m.id} · {m.backend === "ollama" ? "Ollama" : "downloaded"}
                </option>
              ))}
            </select>
          )}
        </div>
        {draft.docBackend === "ollama" && ollama === false && (
          <div className="g-row">
            <span className="g-label" />
            <span className="tone-warn">Ollama is not answering on this computer.</span>
          </div>
        )}
        <div className="g-row">
          <label className="g-label" htmlFor="doc-count">
            How many
          </label>
          <input
            id="doc-count"
            className="input is-number input-short"
            inputMode="numeric"
            placeholder="Default"
            value={draft.docCount > 0 ? String(draft.docCount) : ""}
            onChange={(e) => setDraft((d) => ({ ...d, docCount: Math.max(0, Math.floor(Number(e.target.value) || 0)) }))}
          />
        </div>
      </div>
    </section>
  );
}

// ------------------------------------------------------------------ model and settings

function OptionRow({ opt, value, set, id }: { opt: TrainOption; value: unknown; set: (n: string, v: unknown) => void; id: string }) {
  const { doctor, catalog, everySetting } = useApp();
  const shownOpt = optionForMachine(opt, doctor, catalog, value);
  return (
    <div className="g-row">
      <label className="g-label" htmlFor={id}>
        {optionLabel(opt)}
      </label>
      <div>
        <SettingControl id={id} opt={shownOpt} value={value} onChange={(v) => set(opt.name, v)} label={optionLabel(opt)} />
        <div className="g-meta">
          {optionHelp(opt)}
          {everySetting && <code className="flag">{opt.flag}</code>}
        </div>
      </div>
    </div>
  );
}

/** The catalog's models in its order, those this computer can train first (reason null), then one
 * group per distinct reason the rest cannot (`needsMark`). */
function modelGroups(models: ModelCatalogEntry[], device: string | null | undefined): [string | null, ModelCatalogEntry[]][] {
  const groups = new Map<string | null, ModelCatalogEntry[]>([[null, []]]);
  for (const m of models) {
    const needs = needsMark(m, device);
    groups.set(needs, [...(groups.get(needs) ?? []), m]);
  }
  return Array.from(groups.entries());
}

function ModelRow({ draft, set }: { draft: SetupDraft; set: (n: string, v: unknown) => void }) {
  const { catalog, doctor, go, everySetting, options } = useApp();
  const chosen = draftModel(draft, catalog);
  const models = catalog?.models ?? [];
  const inCatalog = chosen ? models.some((m) => m.id === chosen) : true;
  const [other, setOther] = useState(!inCatalog);
  const entry = models.find((m) => m.id === chosen);
  const mark = needsMark(entry, catalog?.device);
  const fit = doctor?.models?.find((m) => m.id === chosen);
  const recommended = catalog?.default?.id ?? null;
  // Nothing to show as chosen (none picked, none recommended): the server is still finding one
  // (`awaitsModel`), or has none to recommend here. The list's first model is never shown instead.
  const finding = chosen === null && awaitsModel({}, options, catalog);

  return (
    <div className="g-row is-model">
      <label className="g-label" htmlFor="setup-model">
        Starting model
      </label>
      <div className="g-field">
        {other || models.length === 0 ? (
          <input
            id="setup-model"
            className="input mono"
            placeholder="owner/name, or a folder on this computer"
            spellCheck={false}
            value={typeof draft.values.model === "string" ? draft.values.model : ""}
            onChange={(e) => set(BIND.model, e.target.value.trim() ? e.target.value : undefined)}
          />
        ) : (
          <select
            id="setup-model"
            className="select"
            value={chosen ?? ""}
            onChange={(e) => {
              if (e.target.value === "__other") {
                setOther(true);
                set(BIND.model, undefined);
              } else set(BIND.model, e.target.value); // chosen: it stays, even when the recommendation changes
            }}
          >
            {chosen === null && (
              <option value="" disabled>
                {finding ? "Finding the best model for this computer…" : "Choose a starting model"}
              </option>
            )}
            {/* Models this computer cannot train go after the others, under a heading saying why, so the
                list warns before one is picked and a chosen name stays short enough for the menu. */}
            {modelGroups(models, catalog?.device).map(([needs, group]) => {
              const options = group.map((m) => (
                <option key={m.id} value={m.id}>
                  {(m.name || modelShort(m.id)) + (m.size_label ? ` · ${m.size_label}` : "") + (m.id === recommended ? " (recommended here)" : "")}
                </option>
              ));
              return needs ? (
                <optgroup key={needs} label={needs}>
                  {options}
                </optgroup>
              ) : (
                options
              );
            })}
            <option value="__other">Another Model…</option>
          </select>
        )}
        <div className="g-meta" title={chosen === recommended && catalog?.default?.reason ? catalog.default.reason : undefined}>
          {/* Where the line is too long for its column it breaks between its parts, never inside one. */}
          {[chosen, fit ? FIT_WORDS[fit.fit] ?? words(fit.fit) : null, fit ? (fit.downloaded ? "Downloaded" : "Downloads when training starts") : null]
            .filter(Boolean)
            .map((part, i, all) => (
              <Fragment key={i}>
                <span className="nowrap">{i < all.length - 1 ? `${part} ·` : part}</span>
                {i < all.length - 1 && " "}
              </Fragment>
            ))}
          {entry?.gated && <span className="tone-warn"> · <span className="nowrap">Needs access on Hugging Face</span></span>}
          {mark && <span className="tone-warn"> · <span className="nowrap">{mark}</span></span>}
          {everySetting && <code className="flag">--model</code>}
        </div>
      </div>
      <div className="g-actions">
        {other && models.length > 0 && (
          <button type="button" className="btn btn-sm" onClick={() => setOther(false)}>
            From the List
          </button>
        )}
        <button type="button" className="btn btn-sm" onClick={() => go({ to: "library", page: "models" })}>
          Browse…
        </button>
      </div>
    </div>
  );
}

function DepthRow({ draft, setDraft, preview }: { draft: SetupDraft; setDraft: Dispatch<SetStateAction<SetupDraft>>; preview: TrainPreviewResponse | null }) {
  const { options, recipes } = useApp();
  const lengths = (recipes?.recipes || [])
    .filter((r) => r.length)
    .map((r) => ({ recipe: r, opt: optionForFlag(options, `--${r.name}`) }))
    .filter((x): x is { recipe: typeof x.recipe; opt: TrainOption } => x.opt !== null)
    .sort((a, b) => depthRank(a.recipe.name) - depthRank(b.recipe.name));
  if (lengths.length === 0) return null;
  const picked = lengths.find((x) => draft.values[x.opt.name] === true) ?? lengths.find((x) => x.recipe.name === recipes?.default) ?? null;
  const pick = (name: string) =>
    setDraft((d) => {
      const values = { ...d.values };
      for (const x of lengths) delete values[x.opt.name];
      if (name !== recipes?.default) {
        const hit = lengths.find((x) => x.opt.name === name);
        if (hit) values[hit.opt.name] = true;
      }
      return { ...d, values };
    });
  const steps = preview?.plan?.steps;
  return (
    <div className="g-row">
      <span className="g-label">Training length</span>
      <div>
        <div className="seg" role="radiogroup" aria-label="Training length">
          {lengths.map((x) => (
            <button
              key={x.opt.name}
              type="button"
              role="radio"
              aria-checked={picked?.opt.name === x.opt.name}
              className={picked?.opt.name === x.opt.name ? "is-active" : ""}
              title={x.recipe.about || undefined}
              onClick={() => pick(x.opt.name)}
            >
              {DEPTH_WORDS[x.recipe.name] ?? words(x.recipe.name)}
            </button>
          ))}
        </div>
        {typeof steps === "number" && <div className="g-meta">{plural(steps, "step")} planned</div>}
      </div>
    </div>
  );
}

function canarySuitesOf(value: unknown): string[] {
  if (value === true) return ["general"];
  if (typeof value !== "string") return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of value.split(",")) {
    const suite = raw.trim().toLowerCase();
    if (suite && !seen.has(suite)) {
      seen.add(suite);
      out.push(suite);
    }
  }
  return out;
}

function toggleCanarySuite(current: unknown, suite: string, enabled: boolean): string | undefined {
  const suites = canarySuitesOf(current).filter((s) => s !== suite);
  if (enabled) suites.push(suite);
  return suites.length > 0 ? suites.join(",") : undefined;
}

function AdvancedGrid({
  draft,
  set,
  setDraft,
  preview,
  onAll,
}: {
  draft: SetupDraft;
  set: (n: string, v: unknown) => void;
  setDraft: Dispatch<SetStateAction<SetupDraft>>;
  preview: TrainPreviewResponse | null;
  onAll: () => void;
}) {
  const { options, doctor, catalog, everySetting } = useApp();
  const listed = optionMap(options);
  const quantOpt = listed.get(BIND.quantization);
  const full = listed.get(BIND.fullFinetuning);
  const low = optionForFlag(options, "--low-memory");
  const gpus = listed.get(BIND.gpus);
  const quant4 = preview?.plan?.quant_4bit ?? null;
  const isEs = draft.values[BIND.goal] === "es";
  const adaptation = draft.values[BIND.fullFinetuning] === true ? "full" : quantOpt && draft.values[quantOpt.name] !== undefined ? "4bit" : "lora";
  const esPopOpt = listed.get(ES_BIND.population) ?? null;
  const esSigmaOpt = listed.get(ES_BIND.sigma) ?? null;
  const esAlphaOpt = listed.get(ES_BIND.alpha) ?? null;
  const esAntiOpt = listed.get(ES_BIND.antithetic) ?? null;
  const esLoraOpt = listed.get(ES_BIND.lora) ?? null;
  const esLoraOn = draft.values[ES_BIND.lora] === true;
  const fields = (isEs ? (esLoraOn ? ["lora_r", "lora_alpha"] : []) : ADVANCED_NAMES)
    .map((n) => listed.get(n))
    .filter((o): o is TrainOption => Boolean(o));
  const safetyCanaryOpt = listed.get("safety_canary") ?? null;
  const scienceCanaryOpt = listed.get("science_canary") ?? null;
  const canaryOpt = listed.get("canary") ?? null;
  const canarySupportsScience = Boolean(
    canaryOpt &&
      canaryOpt.type !== "switch" &&
      (!canaryOpt.choices || canaryOpt.choices.includes("science")),
  );
  const preserveSafetyOpt = listed.get("preserve_safety") ?? null;
  const fp8Opt = listed.get(BIND.fp8Training) ?? null;
  const qatSchemeOpt = listed.get(BIND.qatScheme) ?? null;
  const qatWarmupOpt = listed.get(BIND.qatWarmupSteps) ?? null;
  const gpuCount = doctor?.gpus?.length ?? 0;
  const onNvidia = doctor?.device === "cuda" || gpuCount > 0;
  const hasQatScheme = Boolean(draft.values[BIND.qatScheme]);
  const showFp8 = !isEs && fp8Opt !== null && ((onNvidia && adaptation !== "4bit") || draft.values[fp8Opt.name] !== undefined);
  const showQatScheme =
    !isEs &&
    qatSchemeOpt !== null &&
    qatWarmupOpt !== null &&
    ((onNvidia && adaptation !== "4bit") || hasQatScheme);
  const showQatWarmup =
    !isEs &&
    qatWarmupOpt !== null &&
    ((onNvidia && hasQatScheme) || draft.values[qatWarmupOpt.name] !== undefined);

  return (
    <div className="adv-grid">
      {isEs && esPopOpt && (
        <label className="adv-field" title={optionHelp(esPopOpt)}>
          <span>Population Size</span>
          <SettingControl
            opt={esPopOpt}
            value={draft.values[esPopOpt.name]}
            onChange={(v) => set(esPopOpt.name, v)}
            label="Population Size"
            placeholder="30"
          />
          {everySetting && <code className="flag">{esPopOpt.flag}</code>}
        </label>
      )}
      {isEs && esSigmaOpt && (
        <label className="adv-field" title={optionHelp(esSigmaOpt)}>
          <span>Noise Scale (σ)</span>
          <SettingControl
            opt={esSigmaOpt}
            value={draft.values[esSigmaOpt.name]}
            onChange={(v) => set(esSigmaOpt.name, v)}
            label="Noise Scale (σ)"
            placeholder="0.001"
          />
          {everySetting && <code className="flag">{esSigmaOpt.flag}</code>}
        </label>
      )}
      {isEs && esAlphaOpt && (
        <label className="adv-field" title={optionHelp(esAlphaOpt)}>
          <span>Step Size (α)</span>
          <SettingControl
            opt={esAlphaOpt}
            value={draft.values[esAlphaOpt.name]}
            onChange={(v) => set(esAlphaOpt.name, v)}
            label="Step Size (α)"
            placeholder="σ/2"
          />
          {everySetting && <code className="flag">{esAlphaOpt.flag}</code>}
        </label>
      )}
      {isEs && esAntiOpt && (
        <label className="adv-field" title={optionHelp(esAntiOpt)}>
          <span>Antithetic Mirrored Pairs</span>
          <SettingControl
            opt={esAntiOpt}
            value={draft.values[esAntiOpt.name]}
            onChange={(v) => set(esAntiOpt.name, v)}
            label="Antithetic Mirrored Pairs"
          />
          {everySetting && <code className="flag">{esAntiOpt.flag}</code>}
        </label>
      )}
      {isEs && esLoraOpt && (
        <label className="adv-field" title={optionHelp(esLoraOpt)}>
          <span>Parameter Space</span>
          <select
            className="select"
            aria-label="Parameter Space"
            value={esLoraOn ? "lora" : "full"}
            onChange={(e) => {
              const nextLora = e.target.value === "lora";
              setDraft((d) => {
                const values = { ...d.values };
                if (nextLora) {
                  values[esLoraOpt.name] = true;
                } else {
                  delete values[esLoraOpt.name];
                  for (const key of [
                    "lora_r",
                    "lora_alpha",
                    "lora_dropout",
                    "lora_targets",
                    "low_memory",
                    "quantization",
                    BIND.quantization,
                    low?.name,
                    quantOpt?.name,
                  ]) {
                    if (key) delete values[key];
                  }
                }
                return { ...d, values };
              });
            }}
          >
            <option value="full">Full Weights</option>
            <option value="lora">LoRA Adapter</option>
          </select>
          {everySetting && <code className="flag">{esLoraOpt.flag}</code>}
        </label>
      )}
      {!isEs && (full || (quantOpt && quant4)) && (
        <label className="adv-field">
          <span>What trains</span>
          <select
            className="select"
            value={adaptation}
            onChange={(e) => {
              if (full) set(full.name, e.target.value === "full" ? true : undefined);
              if (quantOpt) set(quantOpt.name, e.target.value === "4bit" && quant4 ? quant4 : undefined);
            }}
          >
            <option value="lora">An adapter (LoRA)</option>
            {quantOpt && quant4 && <option value="4bit">An adapter on a 4-bit model ({quant4})</option>}
            {full && <option value="full">Every weight</option>}
          </select>
          {everySetting && <code className="flag">{[full?.flag, quantOpt?.flag].filter(Boolean).join(" ")}</code>}
        </label>
      )}
      {!isEs && low && (
        <label className="adv-field">
          <span>Low memory</span>
          <input
            type="checkbox"
            role="switch"
            className="switch"
            checked={draft.values[low.name] === true}
            onChange={(e) => {
              set(low.name, e.target.checked ? true : undefined);
              if (quantOpt && quant4) set(quantOpt.name, e.target.checked ? quant4 : undefined);
            }}
          />
          {everySetting && <code className="flag">{low.flag}</code>}
        </label>
      )}
      {gpus && gpuCount > 1 && (
        <label className="adv-field">
          <span>Graphics cards to use</span>
          <SettingControl opt={gpus} value={draft.values[gpus.name]} onChange={(v) => set(gpus.name, v)} label="Graphics cards to use" />
          {everySetting && <code className="flag">{gpus.flag}</code>}
        </label>
      )}
      {fields.map((o) => {
        const shownOpt = optionForMachine(o, doctor, catalog, draft.values[o.name]);
        // Protect what it knew (A-GEM) is unavailable on the Mac (MLX) engine: disable turning it
        // on while MLX is explicitly selected (if already on, keep enabled so it can be turned off
        // while Run Preview shows the refusal).
        const mlxBlocksAgem = o.name === "agem" && draft.values[BIND.engine] === "mlx" && draft.values[o.name] !== true;
        return (
          <label
            key={o.name}
            className="adv-field"
            title={mlxBlocksAgem ? "Not available with the Mac (MLX) engine. Leave Training engine on Default or choose TRL." : optionHelp(o)}
          >
            <span>{optionLabel(o)}</span>
            <SettingControl opt={shownOpt} value={draft.values[o.name]} onChange={(v) => set(o.name, v)} label={optionLabel(o)} disabled={mlxBlocksAgem} />
            {everySetting && <code className="flag">{o.flag}</code>}
          </label>
        );
      })}
      {safetyCanaryOpt && (
        <label className="adv-field" title={optionHelp(safetyCanaryOpt)}>
          <span>Safety &amp; Over-Refusal Audit</span>
          <input
            type="checkbox"
            role="switch"
            className="switch"
            checked={draft.values[safetyCanaryOpt.name] === true}
            onChange={(e) => set(safetyCanaryOpt.name, e.target.checked ? true : undefined)}
          />
          {everySetting && <code className="flag">{safetyCanaryOpt.flag}</code>}
        </label>
      )}
      {(scienceCanaryOpt || canarySupportsScience) && (
        <label className="adv-field" title={optionHelp(scienceCanaryOpt ?? canaryOpt!)}>
          <span>Scientific Retention Check</span>
          <input
            type="checkbox"
            role="switch"
            className="switch"
            checked={
              scienceCanaryOpt
                ? draft.values[scienceCanaryOpt.name] === true
                : canarySuitesOf(draft.values[canaryOpt!.name]).includes("science")
            }
            onChange={(e) =>
              scienceCanaryOpt
                ? set(scienceCanaryOpt.name, e.target.checked ? true : undefined)
                : set(
                    canaryOpt!.name,
                    toggleCanarySuite(draft.values[canaryOpt!.name], "science", e.target.checked),
                  )
            }
          />
          {everySetting && <code className="flag">{(scienceCanaryOpt ?? canaryOpt!).flag}</code>}
        </label>
      )}
      {!isEs && preserveSafetyOpt && (
        <label className="adv-field" title={optionHelp(preserveSafetyOpt)}>
          <span>Preserve Safety Guardrails</span>
          <input
            type="checkbox"
            role="switch"
            className="switch"
            checked={draft.values[preserveSafetyOpt.name] === true}
            onChange={(e) => set(preserveSafetyOpt.name, e.target.checked ? true : undefined)}
          />
          {everySetting && <code className="flag">{preserveSafetyOpt.flag}</code>}
        </label>
      )}
      {showFp8 && fp8Opt && (
        <label className="adv-field" title={optionHelp(fp8Opt)}>
          <span>FP8 Training</span>
          <select
            className="select"
            aria-label="FP8 Training"
            value={typeof draft.values[fp8Opt.name] === "string" ? String(draft.values[fp8Opt.name]) : ""}
            onChange={(e) => set(fp8Opt.name, e.target.value || undefined)}
          >
            <option value="">Off (default)</option>
            {(fp8Opt.choices && fp8Opt.choices.length > 0 ? fp8Opt.choices.map(String) : ["tensorwise", "rowwise"]).map((choice) => (
              <option key={choice} value={choice}>
                {choice === "tensorwise" ? "Tensorwise (fastest)" : choice === "rowwise" ? "Rowwise (higher accuracy)" : words(choice)}
              </option>
            ))}
          </select>
          {everySetting && <code className="flag">{fp8Opt.flag}</code>}
        </label>
      )}
      {showQatScheme && qatSchemeOpt && (
        <label className="adv-field" title={optionHelp(qatSchemeOpt)}>
          <span>Quantization-Aware Training</span>
          <select
            className="select"
            aria-label="Quantization-Aware Training"
            value={typeof draft.values[qatSchemeOpt.name] === "string" ? String(draft.values[qatSchemeOpt.name]) : ""}
            onChange={(e) => {
              const next = e.target.value || undefined;
              set(qatSchemeOpt.name, next);
              if (!next && qatWarmupOpt) set(qatWarmupOpt.name, undefined);
            }}
          >
            <option value="">Off (default)</option>
            {["nvfp4", "mxfp4", "mxfp8", "ste-1.58", "ste-2bit", "fp8-fp8", "int4", "int8"].map((scheme) => (
              <option key={scheme} value={scheme}>
                {scheme.toUpperCase()}
              </option>
            ))}
            {typeof draft.values[qatSchemeOpt.name] === "string" &&
              !["nvfp4", "mxfp4", "mxfp8", "ste-1.58", "ste-2bit", "fp8-fp8", "int4", "int8"].includes(String(draft.values[qatSchemeOpt.name])) && (
                <option value={String(draft.values[qatSchemeOpt.name])}>{String(draft.values[qatSchemeOpt.name])}</option>
              )}
          </select>
          {everySetting && <code className="flag">{qatSchemeOpt.flag}</code>}
        </label>
      )}
      {showQatWarmup && qatWarmupOpt && (
        <label className="adv-field" title={optionHelp(qatWarmupOpt)}>
          <span>QAT Warmup Steps</span>
          <SettingControl
            opt={qatWarmupOpt}
            value={draft.values[qatWarmupOpt.name]}
            onChange={(v) => set(qatWarmupOpt.name, v)}
            label="QAT Warmup Steps"
            placeholder="0"
          />
          {everySetting && <code className="flag">{qatWarmupOpt.flag}</code>}
        </label>
      )}
      <div className="adv-more">
        <button type="button" className="link" onClick={onAll}>
          Every Setting…
        </button>
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ run preview

function RunPreview(
  props: SetupViewProps & { engineSaid: boolean; label: string; run: () => void; blocked: string | null; onRemedy: (r: RemedyItem) => (() => void) | null },
) {
  const { preview, previewError, previewLoading, draft } = props;
  const { catalog, everySetting, options } = useApp();
  const plan = preview?.plan ?? null;
  const refused = preview?.refused ?? null;
  // The engine card says it, and Start Training installs it: the refusal is not said again here.
  const shownRefusal = refused && !(props.engineSaid && needsEngine(refused)) ? refused : null;
  // The run's own start-up check: its figure, what it compared it with, its verdict and reason. The
  // figure is called what the server says it is (`basis`), and nothing where it does not say.
  const fit = preview?.estimate?.fit ?? null;
  const judged = fit && fit.fit !== "not_checked" ? fit : null;
  const fitPeak = fit?.peak_gib ?? null;
  const peak = fitPeak ?? preview?.estimate?.peak_gib ?? null;
  const memory = fitPeak !== null ? fit?.memory_gib ?? null : null;
  const peakLabel =
    fitPeak !== null && fit?.basis === "measured"
      ? "Measured peak memory"
      : fitPeak !== null && fit?.basis === "estimated"
        ? "Estimated peak memory"
        : "Peak memory";
  const reason = fit?.reason?.trim() ? fit.reason.trim()[0].toUpperCase() + fit.reason.trim().slice(1) : null;
  const tone = judged ? FIT_TONE[judged.fit] : "";
  const catalogPeak = catalog?.models.find((m) => m.id === draftModel(draft, catalog))?.peak_memory_gib ?? null;
  const changed = Object.keys(draft.values).filter((n) => optionMap(options).has(n)).length;
  const verdict = draft.values[BIND.noEval] === true ? "None" : draft.values[BIND.strict] === true ? "Judged on the saved file" : "Automatic";
  const method = preview?.settings?.find((s) => /(^|\.)method$/.test(s.key))?.value;

  const pendingPreview = Boolean(preview && !preview.plan && !preview.recipe && !preview.refused && preview.command);
  // The plan's own notes, then what the blocks' check found that does not stop the run (a costlier
  // way, an order kept), in plain words; what stops it is the refusal below.
  const notes = [...(plan?.notes ?? []), ...compatNotes(preview?.compatibility)];

  return (
    <aside className="run-preview" aria-label="Run preview">
      <div className="rp-head">
        <span className="rp-title">Run Preview</span>
        {refused ? (
          <span className="pill-status is-bad">Won't start</span>
        ) : judged ? (
          <span className={`pill-status ${tone}`} title={judged.reason}>
            {FIT_WORDS[judged.fit]}
          </span>
        ) : previewLoading || pendingPreview ? (
          <span className="pill-status">Checking…</span>
        ) : null}
      </div>

      {peak !== null ? (
        <div className="rp-memory">
          <div className="rp-line">
            <span>{peakLabel}</span>
            <strong>{memory ? `${formatGib(peak)} of ${formatGib(memory)}` : formatGib(peak)}</strong>
          </div>
          {memory ? (
            <div className={`meter ${tone}`}>
              <span style={{ width: `${Math.min(100, (peak / memory) * 100)}%` }} />
            </div>
          ) : null}
          {reason && <p className="rp-reason">{reason}</p>}
        </div>
      ) : catalogPeak !== null ? (
        <div className="rp-line">
          <span>Peak memory, the catalog's figure for this model</span>
          <strong>{formatGib(catalogPeak)}</strong>
        </div>
      ) : reason ? (
        <p className="rp-reason">{reason}</p>
      ) : null}

      <dl className="kv">
        {/* What the plan says; nothing where there is no plan (no examples yet, or refused). */}
        {plan?.engine && (
          <div className="kv-row">
            <dt>Engine</dt>
            <dd>
              {productName(plan.engine)}
              {plan.engine_installed === false ? " (not installed)" : ""}
            </dd>
          </div>
        )}
        {method !== undefined && (
          <div className="kv-row">
            <dt>Method</dt>
            <dd>{showValue(method)}</dd>
          </div>
        )}
        {/* Without the engine nothing was planned, so the length is not said to be unknowable. */}
        {plan && plan.engine_installed !== false && (
          <div className="kv-row">
            <dt>Planned length</dt>
            <dd>{typeof plan.steps === "number" ? plural(plan.steps, "step") : "Not known before it starts"}</dd>
          </div>
        )}
        {preview?.split && (
          <div className="kv-row">
            <dt>Examples</dt>
            <dd>
              {[
                preview.split.train !== undefined ? `${preview.split.train} to train on` : null,
                preview.split.unseen !== undefined ? `${preview.split.unseen} held back` : null,
              ]
                .filter(Boolean)
                .join(", ")}
            </dd>
          </div>
        )}
        <div className="kv-row">
          <dt>Verdict</dt>
          <dd>{verdict}</dd>
        </div>
        <div className="kv-row">
          <dt>Settings</dt>
          <dd>
            <button type="button" className="link" onClick={() => props.onOpenInspector("settings")}>
              {changed ? `${changed} changed` : "Defaults"}
            </button>
          </dd>
        </div>
      </dl>

      {notes.length > 0 && (
        <ul className="rp-notes">
          {notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      )}

      {shownRefusal && <Refusal record={shownRefusal} where="start" act={props.onRemedy} />}
      {previewError && (
        <div className="banner banner-bad" role="alert">
          {previewError}
        </div>
      )}
      {props.submitError !== null && props.submitError !== undefined && <Failure error={props.submitError} where="start" act={props.onRemedy} />}

      <button type="button" className="rp-start" disabled={Boolean(props.blocked)} onClick={props.run}>
        {props.submitting ? "Starting…" : props.label}
        {!props.blocked && <kbd>{MOD}↵</kbd>}
      </button>
      {props.blocked && !shownRefusal && !previewError && <p className="rp-why">{props.blocked}</p>}
      {everySetting && preview?.command && <pre className="code code-under">{preview.command}</pre>}
      <div className="rp-links">
        <button type="button" className="link" onClick={() => props.onOpenInspector("recipe")}>
          Recipe and Command
        </button>
        <button type="button" className="link" onClick={() => props.onOpenInspector("settings")}>
          Every Setting
        </button>
      </div>
    </aside>
  );
}

// ------------------------------------------------------------------ a run's own setup

/** The Setup tab of a run that has started: what it was started with, read-only. */
export function RunPlan({ job }: { job: JobSummary }) {
  const { options, everySetting, trainAgain } = useApp();
  const listed = optionMap(options);
  const req = (job.request || {}) as Record<string, unknown>;
  const reading = readRun(job);
  const entries = Object.entries(req).filter(
    ([k, v]) => v !== null && v !== undefined && !["kind", "project", "source_text", "source_path", "source_name", "source_hub", "again_from"].includes(k),
  );
  const source = typeof req.source_hub === "string" ? examplesName(req.source_hub) : (req.source_name as string) || job.source;
  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>
            {job.project} — {runName(job)}
          </h1>
          <p className="subline">How this run was set up. {reading.phase === "ended" ? "Train Again starts a new run from it." : ""}</p>
        </div>
        {["train", "recipe"].includes(job.kind) && reading.phase === "ended" && (
          <button type="button" className="btn" onClick={() => trainAgain(job)}>
            Train Again
          </button>
        )}
      </header>
      <div className="group">
        <div className="g-row">
          <span className="g-label">{job.kind === "convert" ? "Model" : "Examples"}</span>
          <span className="g-val truncate">{source}</span>
        </div>
        {entries.map(([k, v]) => {
          const opt = listed.get(k);
          return (
            <div key={k} className="g-row">
              <span className="g-label">{opt ? optionLabel(opt) : words(k)}</span>
              <span className="g-val">
                {k === BIND.goal && typeof v === "string" ? goalWords(opt, v) : showValue(v)}
                {everySetting && opt && <code className="flag">{opt.flag}</code>}
              </span>
            </div>
          );
        })}
      </div>
      {everySetting && job.command?.length > 0 && <pre className="code code-under">{commandLine(job.command)}</pre>}
    </div>
  );
}
