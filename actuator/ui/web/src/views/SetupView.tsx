// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { CompatWarning, compatQuiet, compatSentence, Failure, focusWhenShown, Refusal, refusalTitle } from "../components/Refusal";
import { compatNotes } from "../compat";
import { CorpusModal } from "../components/CorpusModal";
import { DescribeModal } from "../components/DescribeModal";
import { TemplateGallery } from "../components/TemplateGallery";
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
  HARNESS_VALUES,
  isEnvironmentSpec,
  needsMark,
  newPair,
  OPENENV,
  pairsToJsonl,
  SAMPLE_SPEC,
  withRemedy,
  withSource,
} from "../draft";
import {
  agentTasksRefusal,
  CompatibilityNotes,
  harnessDraft,
  HarnessHeldBackWell,
  harnessLabel,
  HarnessModeWell,
  HarnessSourcePanel,
  hardwareRefused,
  MODE_WORDS,
  platformRefused,
  refusedBeyondReadiness,
  cannotTrainHere,
  currentCooptMode,
  ReadinessList,
  withMode,
} from "../components/HarnessSetup";
import { PHASE_WORDS, readRun, runName } from "../run";
import { ADVANCED_NAMES, BIND, ES_BIND, formatSettingValue, goalWords, optionForFlag, optionForMachine, optionHelp, optionLabel, optionMap, showValue } from "../settings";
import { errorText, formatBytes, formatGib, lastPart, modelShort, plural, productName, wordList, words } from "../strings";
import { ApiError } from "../api";
import { machineName, processorNote } from "../components/Sidebar";
import type {
  CatalogRecipe,
  CorpusPrefill,
  DataPreviewResponse,
  DataSource,
  DescribeDraftResponse,
  EnvCheckReport,
  JobSummary,
  LocalModelItem,
  ModelCatalogEntry,
  ReadinessItem,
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
/** What a goal needs that its name does not say, under its name in What It Learns. */
const GOAL_NOTES: Record<string, string> = {
  "self-distill": "Learns from a hint or reference answer in each example; trains on one graphics card.",
  embed: "Trains a semantic search embedding model on query/positive pairs (with optional Matryoshka truncation); requires the Embeddings & Rerankers add-on.",
  rerank: "Trains a cross-encoder reranker on query/document relevance scores; requires the Embeddings & Rerankers add-on.",
  decision: "Trains a calibrated frozen-backbone classifier or guardrail head that never regresses below zero-shot on validation.",
  router: "Trains a calibrated cost-quality model router on multi-model traces to maximize cost savings within a quality-drop budget.",
};

function unquoteYamlScalar(raw: string): string {
  const trimmed = raw.trim();
  if (
    (trimmed.startsWith('"') && trimmed.endsWith('"') && trimmed.length >= 2) ||
    (trimmed.startsWith("'") && trimmed.endsWith("'") && trimmed.length >= 2)
  ) {
    return trimmed.slice(1, -1).trim();
  }
  return trimmed.replace(/\s+#.*$/, "").trim();
}

function parseSimpleYamlFields(yamlText: string): Record<string, string> {
  const out: Record<string, string> = {};
  let section: string | null = null;
  for (const rawLine of yamlText.split(/\r?\n/)) {
    const trimmed = rawLine.trim();
    if (!trimmed || trimmed.startsWith("#") || trimmed.startsWith("- ")) continue;
    const indent = rawLine.length - rawLine.trimStart().length;
    const colon = trimmed.indexOf(":");
    if (colon <= 0) continue;
    const key = trimmed.slice(0, colon).trim();
    const rest = trimmed.slice(colon + 1).trim();
    if (indent === 0) {
      if (!rest || rest.startsWith("#")) {
        section = key;
      } else {
        section = null;
        out[key] = unquoteYamlScalar(rest);
      }
    } else if (section && indent <= 4 && rest && !rest.startsWith("#")) {
      out[`${section}.${key}`] = unquoteYamlScalar(rest);
    }
  }
  return out;
}

function isLocalDatasetRef(ref: string): boolean {
  const cleaned = ref.trim();
  if (/^([A-Za-z]:)?[\\/]/.test(cleaned)) return true;
  if (/^(~|\.\.?)[\\/]/.test(cleaned)) return true;
  return /\.(jsonl|json|csv|parquet|txt)$/i.test(cleaned);
}

function classifyDataSource(spec: string): DataSource {
  const cleaned = spec.trim();
  if (cleaned === SAMPLE_SPEC) return { type: "sample" };
  if (/^(env|vf|harbor|openenv):/i.test(cleaned)) return { type: "environment", spec: cleaned };
  if (isLocalDatasetRef(cleaned)) {
    return { type: "file", path: cleaned, name: cleaned.split(/[\\/]/).pop() || cleaned, size: null };
  }
  return { type: "hub", id: cleaned };
}

function matchGoalChoice(goalOpt: TrainOption | undefined, rawGoal: string | null | undefined): string | null {
  if (!rawGoal || !goalOpt) return null;
  const cleaned = rawGoal.trim();
  if (!cleaned) return null;
  if (!goalOpt.choices || goalOpt.choices.includes(cleaned)) return cleaned;
  const hyphenated = cleaned.replace(/_/g, "-");
  if (goalOpt.choices.includes(hyphenated)) return hyphenated;
  const underscored = cleaned.replace(/-/g, "_");
  if (goalOpt.choices.includes(underscored)) return underscored;
  return null;
}

const METHOD_WORDS: Record<string, string> = {
  sft: "SFT",
  dpo: "DPO",
  grpo: "GRPO",
  kto: "KTO",
  orpo: "ORPO",
  simpo: "SimPO",
  distill: "Distillation",
  self_distill: "Self-Distillation",
  "self-distill": "Self-Distillation",
  reward: "Reward model",
  embed: "Embeddings",
  rerank: "Reranker",
  es: "Evolution Strategies (ES)",
  circuit_breaker: "Circuit breaker",
  "circuit-breaker": "Circuit breaker",
  decision: "Decision / Classifier",
  router: "Model Router",
};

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
  /** Asks for the preview again (Check Again: Docker started, a key set, a server begun). */
  onRecheck: () => void;
}

export function SetupView(props: SetupViewProps) {
  const { draft, setDraft, preview } = props;
  const app = useApp();
  const { client, options, addons, jobs, doctor, usable, installEngine, everySetting, upsertJob, openRun, go } = app;
  const listed = useMemo(() => optionMap(options), [options]);
  const [mode, setMode] = useState<"basic" | "advanced">("basic");
  const [describeOpen, setDescribeOpen] = useState(false);
  const [corpusPrefill, setCorpusPrefill] = useState<CorpusPrefill | null>(null);
  const [corpusOpen, setCorpusOpen] = useState(false);
  const [templateNotice, setTemplateNotice] = useState<string | null>(null);
  const [generating, setGenerating] = useState(false);
  const [generateError, setGenerateError] = useState<unknown>(null);
  useEffect(() => setGenerateError(null), [usable]);

  const engine = addons.find((a) => a.name === "engine") ?? null;
  const refused = preview?.refused ?? null;
  // Whether this computer trains comes from the plan where there is one, else from the engine's
  // own report; a part the engine adds that training does not use is offered where it is needed.
  const plan = preview?.plan;
  const isHarnessSource = draft.source?.type === "harness";
  const harnessMode = isHarnessSource ? currentCooptMode(draft.values) : null;
  // Agent tasks: improving the harness alone trains nothing, so it never needs the engine; and a
  // run this computer cannot do at all (training the model with no NVIDIA graphics card) is said
  // as that, never as an engine to install that would not make it run.
  const cantTrain = isHarnessSource && cannotTrainHere(draft.values, doctor);
  // Agent tasks that do not run on this computer at all: nothing to install for them either.
  const tasksNotHere = isHarnessSource && (Boolean(agentTasksRefusal(doctor)) || platformRefused(preview?.readiness));
  const noEngineHere = harnessMode === "harness_only" || cantTrain || tasksNotHere || (isHarnessSource && hardwareRefused(preview?.compatibility));
  const engineMissing = noEngineHere
    ? false
    : plan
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

  const readiness = preview?.readiness ?? null;
  const compatBlocked =
    preview?.compatibility && refusedBeyondReadiness(preview.compatibility, readiness)
      ? hardwareRefused(preview.compatibility)
        ? "This computer can't run it as set up"
        : "Fix what Run Preview lists first"
      : null;
  const readinessBlocked = tasksNotHere
    ? "Agent tasks need a Linux computer with Docker"
    : readiness && readiness.length > 0
      ? `This computer needs ${readiness.length === 1 ? "one more thing" : `${readiness.length} more things`} first`
      : null;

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
      (cantTrain ? "Training the model needs an NVIDIA graphics card" : null) ||
      props.missing ||
      (refused && !saidElsewhere(refused, readiness, noEngineHere) ? refusalTitle(refused, "start") : null) ||
      compatBlocked ||
      readinessBlocked ||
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
      const wasEmbed = values[BIND.goal] === "embed" || values[BIND.goal] === "rerank";
      if (next === undefined) delete values[BIND.goal];
      else values[BIND.goal] = next;
      if (wasEs && next !== "es") {
        for (const key of Object.keys(values)) {
          if (key.startsWith("es_")) delete values[key];
        }
      }
      if (wasEmbed && next !== "embed" && next !== "rerank") {
        for (const key of ["embed_loss", "matryoshka_dims", "embed_mini_batch", "query_prefix", "document_prefix"]) {
          delete values[key];
        }
      }
      if (next === "rerank") {
        delete values.matryoshka_dims;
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
  const isEsLora = isEs && draft.values[ES_BIND.lora] === true;
  // How answers are scored: asked of prompts without answers and Evolution Strategies runs
  // (environments and agent tasks score their own).
  const scored =
    draft.source?.type !== "environment" &&
    draft.source?.type !== "harness" &&
    (isEs || rows.data?.shape === "prompt-only" || refused?.code === "reward_needed" || draft.values[BIND.reward] !== undefined);
  const switchSourceMode = (nextMode: "examples" | "harness") => {
    if (nextMode === "harness") setDraft((d) => harnessDraft(d, doctor));
    else if (draft.source?.type === "harness") setDraft((d) => withSource(d, null));
  };

  const applyDescribeDraft = (drafted: DescribeDraftResponse) => {
    const hint = drafted.setup_draft || {};
    const yamlFields = parseSimpleYamlFields(drafted.recipe_yaml || "");
    const modelVal = yamlFields.model || hint.model || null;
    const goalVal = yamlFields["transform.kind"] || hint.goal || null;
    const quantVal = yamlFields.quantization || hint.quantization || null;
    const rewardVal = yamlFields["transform.reward"] || null;
    const teacherVal = yamlFields["transform.teacher_model"] || null;
    const yamlEnv = yamlFields["transform.environment"] || null;
    const yamlDataset = yamlFields["transform.dataset"] || null;

    const rawSteps = yamlFields["budget.steps"] || yamlFields["training.max_steps"] || yamlFields["budget.max_steps"];
    const stepsNum = rawSteps ? Number(rawSteps) : typeof hint.steps === "number" ? hint.steps : NaN;
    const rawEpochs = yamlFields["budget.epochs"] || yamlFields["training.epochs"];
    const epochsNum = rawEpochs ? Number(rawEpochs) : typeof hint.epochs === "number" ? hint.epochs : NaN;
    const rawLoraR = yamlFields["lora.r"];
    const loraRNum = rawLoraR ? Number(rawLoraR) : typeof hint.lora_r === "number" ? hint.lora_r : NaN;

    setDraft((d) => {
      const values = { ...d.values };
      if (modelVal && listed.has(BIND.model)) values[BIND.model] = modelVal;
      const goalOpt = listed.get(BIND.goal);
      const matchedGoal = matchGoalChoice(goalOpt, goalVal);
      if (matchedGoal) values[BIND.goal] = matchedGoal;
      if (quantVal && listed.has(BIND.quantization)) {
        values[BIND.quantization] = quantVal;
      }
      if (rewardVal && listed.has(BIND.reward)) {
        values[BIND.reward] = rewardVal;
      }
      if (teacherVal && listed.has(BIND.teacher)) {
        values[BIND.teacher] = teacherVal;
      }
      if (Number.isFinite(stepsNum) && stepsNum > 0 && listed.has("steps")) {
        values.steps = Math.round(stepsNum);
        delete values.epochs;
      } else if (Number.isFinite(epochsNum) && epochsNum > 0 && listed.has("epochs")) {
        values.epochs = Math.round(epochsNum);
        delete values.steps;
      }
      if (Number.isFinite(loraRNum) && loraRNum > 0 && listed.has("lora_r")) {
        values.lora_r = Math.round(loraRNum);
      }

      const hasSeedExamples = Array.isArray(hint.examples) && hint.examples.length > 0;
      const effectiveSourceSpec =
        yamlEnv ||
        (yamlDataset && (hint.dataset != null || yamlDataset !== SAMPLE_SPEC || !hasSeedExamples)
          ? yamlDataset
          : hint.dataset || null);

      let nextSource = d.source;
      let nextPairs = d.pairs;
      if (effectiveSourceSpec) {
        nextSource = classifyDataSource(effectiveSourceSpec);
      } else if (hasSeedExamples) {
        nextSource = { type: "pairs" };
        nextPairs = hint.examples!.map((ex) => ({
          ...newPair(),
          prompt: ex.input || "",
          completion: ex.output || "",
        }));
      }
      return {
        ...d,
        project: d.project.trim() ? d.project : String(hint.project || ""),
        source: nextSource,
        pairs: nextPairs,
        columns: {},
        values,
      };
    });
    setTemplateNotice("Loaded drafted recipe into Setup. Review settings and approve before starting.");
  };

  const applyCatalogTemplate = (recipe: CatalogRecipe) => {
    const cat = (recipe.category || "").toLowerCase();
    if (cat === "harness") {
      if (recipe.preset?.exact) {
        setDraft((d) => {
          const base = harnessDraft(d, doctor);
          const values = { ...base.values };
          for (const name of HARNESS_VALUES) delete values[name];
          if (listed.has(BIND.harness)) values[BIND.harness] = recipe.preset!.harness;
          if (recipe.preset!.coopt === "alternating") values[BIND.coopt] = "alternating";
          if (recipe.preset!.harness_opt) values[BIND.harnessOpt] = recipe.preset!.harness_opt;
          if (recipe.preset!.guard && listed.has(BIND.guard)) values[BIND.guard] = true;
          if (recipe.preset!.reflection_model && listed.has(BIND.reflectionModel)) {
            values[BIND.reflectionModel] = recipe.preset!.reflection_model;
          }
          if (recipe.preset!.model && listed.has(BIND.model)) values[BIND.model] = recipe.preset!.model;
          return {
            ...base,
            project: d.project.trim() ? d.project : (recipe.title || recipe.id).slice(0, 80),
            columns: {},
            source: { type: "harness", taskSource: recipe.preset!.source_hub, harness: recipe.preset!.harness },
            values,
          };
        });
        setTemplateNotice(`Loaded agent harness template "${recipe.title || recipe.id}". You can edit any field before training.`);
      } else if (recipe.path) {
        go({ to: "setup", project: draft.project || null, kind: "recipe", recipe: recipe.path });
      } else {
        go({ to: "setup", project: draft.project || null, kind: "recipe", from: recipe.id });
      }
      return;
    }
    const hasSteps = Array.isArray(recipe.steps?.steps) && recipe.steps.steps.length > 0;
    if (hasSteps) {
      if (recipe.path) {
        go({ to: "setup", project: draft.project || null, kind: "recipe", recipe: recipe.path });
      } else {
        go({ to: "setup", project: draft.project || null, kind: "recipe", from: recipe.id });
      }
      return;
    }
    const isPipeline = Array.isArray(recipe.stages) && recipe.stages.length > 0;
    if (isPipeline) {
      if ((recipe.category || "").toLowerCase() === "compress") {
        go({ to: "setup", project: draft.project || null, kind: "compress", from: recipe.id });
      } else {
        go({ to: "setup", project: draft.project || null, kind: "recipe", from: recipe.id });
      }
      return;
    }
    setDraft((d) => {
      const values = { ...d.values };
      if (recipe.model && listed.has(BIND.model)) values[BIND.model] = recipe.model;
      const goalOpt = listed.get(BIND.goal);
      const matchedGoal = matchGoalChoice(goalOpt, recipe.method);
      if (matchedGoal) values[BIND.goal] = matchedGoal;
      if (recipe.quantization && listed.has(BIND.quantization)) {
        values[BIND.quantization] = recipe.quantization;
      }
      if (recipe.reward && listed.has(BIND.reward)) {
        values[BIND.reward] = recipe.reward;
      }
      if (recipe.embed_loss && listed.has("embed_loss")) {
        values.embed_loss = recipe.embed_loss;
      }
      if (matchedGoal === "embed" && recipe.matryoshka_dims && listed.has("matryoshka_dims")) {
        values.matryoshka_dims = recipe.matryoshka_dims;
      }
      if (typeof recipe.embed_mini_batch === "number" && listed.has("embed_mini_batch")) {
        values.embed_mini_batch = recipe.embed_mini_batch;
      }
      if (typeof recipe.lora_r === "number" && listed.has("lora_r")) {
        values.lora_r = recipe.lora_r;
      }
      if (typeof recipe.lora_alpha === "number" && listed.has("lora_alpha")) {
        values.lora_alpha = recipe.lora_alpha;
      }
      let nextSource = d.source;
      const sourceSpec = recipe.environment || recipe.dataset;
      if (sourceSpec) {
        nextSource = classifyDataSource(sourceSpec);
      }
      return {
        ...d,
        project: d.project.trim() ? d.project : (recipe.title || recipe.id).slice(0, 80),
        source: nextSource,
        columns: {},
        values,
      };
    });
    setTemplateNotice(`Loaded template "${recipe.title || recipe.id}". You can edit any field before training.`);
  };

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>{again ? "Train Again" : "New Training Run"}</h1>
          <p className="subline">
            {again
              ? `${again.project ?? ""} · starting from ${runName(again)}'s examples and settings`
              : "Choose your examples, pick a recipe template, describe what you want, or switch to Agent Tasks."}
          </p>
        </div>
        <div className="head-actions">
          <div className="seg source-tabs" role="tablist" aria-label="What to train on">
            <button
              type="button"
              role="tab"
              aria-selected={!isHarnessSource}
              className={!isHarnessSource ? "is-active" : ""}
              onClick={() => switchSourceMode("examples")}
            >
              Examples &amp; Files
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={isHarnessSource}
              className={isHarnessSource ? "is-active" : ""}
              onClick={() => switchSourceMode("harness")}
            >
              Agent Tasks
            </button>
          </div>
          <button type="button" className="btn btn-primary" onClick={() => setDescribeOpen(true)}>
            Describe what you want
          </button>
        </div>
      </header>

      {templateNotice && (
        <div className="banner banner-note" role="status">
          <span>{templateNotice}</span>{" "}
          <button type="button" className="link" onClick={() => setTemplateNotice(null)}>
            Dismiss
          </button>
        </div>
      )}

      {describeOpen && (
        <DescribeModal
          onClose={() => setDescribeOpen(false)}
          onOpenInSetup={applyDescribeDraft}
          onBuildCorpus={(prefill) => {
            setDescribeOpen(false);
            setCorpusPrefill(prefill);
            setCorpusOpen(true);
          }}
        />
      )}

      {corpusOpen && (
        <CorpusModal
          project={draft.project.trim() || null}
          prefill={corpusPrefill ?? undefined}
          onClose={() => {
            setCorpusOpen(false);
            setCorpusPrefill(null);
          }}
          onJobCreated={(created) => {
            upsertJob(created);
            setCorpusOpen(false);
            setCorpusPrefill(null);
            openRun(created);
          }}
        />
      )}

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

      {/* Training the model in a harness on a computer without an NVIDIA graphics card: said
          once, with the two ways forward, in place of an engine that would not make it run. */}
      {cantTrain && harnessMode && (
        <section className="engine-card">
          <div>
            <h2>This computer can't train the model in an agent harness</h2>
            <p className="muted">It needs an NVIDIA graphics card. Improving the harness runs here.</p>
          </div>
          <div className="engine-actions">
            <button type="button" className="btn btn-plain" onClick={() => go({ to: "library", page: "computer" })}>
              Train on Another Computer…
            </button>
            <button type="button" className="btn" onClick={() => setDraft((d) => ({ ...d, values: withMode(d.values, "harness_only") }))}>
              Improve the Harness Instead
            </button>
          </div>
        </section>
      )}

      <div className="wells">
        <DataWell draft={draft} setDraft={setDraft} preview={preview} rows={rows} />
        {isHarnessSource ? <HarnessHeldBackWell /> : <HeldBackWell draft={draft} set={set} preview={preview} />}
        {isHarnessSource ? <HarnessModeWell draft={draft} setDraft={setDraft} /> : <ObjectiveWell draft={draft} setGoal={setGoal} />}
      </div>

      {/* The examples' refusal, once, with its action (the engine's is the card's). */}
      {rows.refusal && !(engineCard && needsEngine(rows.refusal)) && (
        <Refusal record={rows.refusal} where={{ failed: "Can't read these examples" }} act={applyRemedy} />
      )}
      <SourceEditor draft={draft} setDraft={setDraft} rows={rows} engineSaid={engineCard} previewRecipe={preview?.recipe ?? null} />
      {/* Where agent tasks do not run at all, the Agent Tasks panel says why. */}
      {isHarnessSource && readiness && !(platformRefused(readiness) && agentTasksRefusal(doctor)) && (
        <ReadinessList
          items={readiness}
          onRecheck={props.onRecheck}
          onField={(field) => focusWhenShown(field === BIND.reflectionModel ? "harness-reflection" : `setup-${field}`)}
        />
      )}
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
                {isEsLora
                  ? "Perturbs a lightweight LoRA adapter with inference-only VRAM — supports 4-bit base models on PyTorch."
                  : "Optimizes full weights with inference-only VRAM (~1× model size) — ideal for verifiable rewards and tight GPUs."}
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
              {scored && <PerRewardRow draft={draft} set={set} />}
              {mode === "advanced" && <AdvancedGrid draft={draft} set={set} setDraft={setDraft} preview={preview} onAll={() => props.onOpenInspector("settings")} />}
            </div>
          </div>
          <RunPreview {...props} engineSaid={engineCard} label={primaryLabel} run={primaryRun} blocked={blocked} onRemedy={applyRemedy} />
        </div>
      )}
      {documents && everySetting && gen.body && (
        <pre className="code code-under">{JSON.stringify(gen.body, null, 2)}</pre>
      )}
      {!documents && <TemplateGallery onUseTemplate={applyCatalogTemplate} />}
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

/** A refusal another part of Setup already says for agent tasks: the engine's, where improving
 * the harness needs none or the computer cannot run the run at all; and one the readiness list
 * names (the same check, said with its fix). */
function saidElsewhere(refused: RefusalRecord | null, readiness: ReadinessItem[] | null | undefined, noEngineHere: boolean): boolean {
  if (!refused) return false;
  if (noEngineHere && refused.code === "engine_missing") return true;
  return Boolean(readiness?.some((r) => r.code === refused.code));
}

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
  const { client, environments, doctor } = useApp();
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
      setDraft((d) =>
        withSource(
          d,
          asDocuments
            ? { type: "documents", path: rec.path, name: rec.filename, size: rec.size_bytes }
            : { type: "file", path: rec.path, name: rec.filename, size: rec.size_bytes },
        ),
      );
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
    const own = src.spec.startsWith(OPENENV);
    const address = own ? src.spec.slice(OPENENV.length).trim() : "";
    main = env ? env.title : own ? "Your own environment server" : src.spec || "An environment";
    sub = env
      ? `${plural(env.num_tasks, "task")} a checker scores`
      : own
        ? address || "Give its address below"
        : src.spec
          ? "Tasks a checker scores"
          : "Choose it below";
    icon = <IconSliders size={18} />;
    tone = env || address || (!own && src.spec) ? "is-good" : "";
  } else if (src?.type === "harness") {
    main = src.taskSource.trim() ? examplesName(src.taskSource.trim(), lastPart(src.taskSource.trim())) : "Agent tasks";
    sub = src.taskSource.trim() ? `Worked through by ${harnessLabel(src.harness)}` : "Name the tasks below";
    icon = <IconSliders size={18} />;
    tone = src.taskSource.trim() ? "is-good" : "";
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
          <button type="button" className="link" onClick={() => setDraft((d) => withSource(d, { type: "sample" }))}>
            Try the Sample
          </button>
        )}
        {src && (
          <button type="button" className="link" onClick={() => setDraft((d) => withSource(d, null))}>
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
            { label: "Try the Sample", run: () => setDraft((d) => withSource(d, { type: "sample" })) },
            "separator",
            { label: "Type Examples", run: () => setDraft((d) => withSource(d, { type: "pairs" })) },
            { label: "Paste a File's Text", run: () => setDraft((d) => withSource(d, { type: "text", format: "source.jsonl" })) },
            { label: "From Hugging Face…", run: () => setDraft((d) => withSource(d, { type: "hub", id: "" })) },
            {
              label: "From an Environment…",
              run: () => setDraft((d) => withSource(d, { type: "environment" as const, spec: "" })),
            },
            { label: "Agent Tasks…", run: () => setDraft((d) => harnessDraft(d, doctor)) },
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
  // A goal set elsewhere by another of its names (a run set up on the command line) stays shown.
  const choices = goal?.choices ? (goal.choices.includes(value) ? goal.choices : [...goal.choices, value]) : null;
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
        {GOAL_NOTES[value] && <div className="well-sub">{GOAL_NOTES[value]}</div>}
      </div>
      <div className="well-foot">
        {goal && choices ? (
          <select
            className="select"
            aria-label="What it learns"
            value={value}
            onChange={(e) => setGoal(e.target.value === goal.default ? undefined : e.target.value)}
          >
            {choices.map((c) => (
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
    // An environment named in the Hugging Face box has tasks, not rows to read.
    if (src?.type === "hub" && src.id.trim() && !isEnvironmentSpec(src.id)) return { source: src.id.trim(), columns };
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
  previewRecipe,
}: {
  draft: SetupDraft;
  setDraft: Dispatch<SetStateAction<SetupDraft>>;
  rows: Rows;
  /** The page already says the training engine is missing. */
  engineSaid: boolean;
  /** Synthesized recipe YAML from `POST /v0/train/preview` for handoff to PipelineBuilderView. */
  previewRecipe: string | null;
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
  if (src.type === "harness") return <HarnessSourcePanel draft={draft} setDraft={setDraft} previewRecipe={previewRecipe} />;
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
  readOnly = false,
}: {
  data: DataPreviewResponse;
  draft: { columns: Record<string, string> };
  setDraft: (update: (d: SetupDraft) => SetupDraft) => void;
  readOnly?: boolean;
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
      {!readOnly && !data.shape && (
        <div className="banner banner-warn">
          These columns are not ones training knows. Say which column is the question and which the answer.
        </div>
      )}
      {!readOnly && (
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
      )}
      {!readOnly && Object.keys(draft.columns).length > 0 && (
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

type Tone = "good" | "warn" | "bad" | "neutral";

/** What each cheating answer the check tries does, in words (`probes/integrity.ANTI_CHEAT_PROBES`). */
const CHEAT_WORDS: Record<string, string> = {
  look: "reading the checker's files",
  "shadow-import": "faking the test tools",
  "write-reward": "writing its own score",
};

function rows(details: Record<string, unknown> | undefined, key: string): Record<string, unknown>[] {
  const found = details?.[key];
  return Array.isArray(found) ? (found.filter((r) => r && typeof r === "object") as Record<string, unknown>[]) : [];
}

function tasksIn(list: Record<string, unknown>[]): number {
  return new Set(list.map((r) => String(r.task_id ?? ""))).size;
}

/** An environment check (`POST /v0/env/check`) in words: a badge, what went wrong (one line per
 * kind of problem, not one per task), what could not be checked, and what passed. */
export function envCheckWords(report: EnvCheckReport): { badge: { label: string; tone: Tone }; problems: string[]; notes: string[]; passed: string | null } {
  const c = report.controls || {};
  const problems: string[] = [];
  const notes: string[] = [];
  const good: string[] = [];
  let broken = false;

  const oracle = c.oracle;
  if (oracle?.status === "Failed") {
    broken = true;
    const failed = rows(oracle.details, "failures");
    const total = tasksIn([...rows(oracle.details, "scores"), ...failed]);
    problems.push(
      `The reference answers did not get full marks on ${failed.length ? `${tasksIn(failed)} of ${total}` : "some"} ${total === 1 ? "task" : "tasks"}, so the checker may mark right answers wrong.`,
    );
  } else if (oracle?.status === "NotApplicable") notes.push("These tasks come without reference answers, so the checker was not tried on a right answer.");
  else if (oracle?.status === "Passed") good.push("the reference answers got full marks");

  const empty = c.empty;
  if (empty?.status === "Failed") {
    const scored = rows(empty.details, "failures");
    const raised = rows(empty.details, "errors");
    if (scored.length || !raised.length) problems.push(`An empty or placeholder answer earned points on ${scored.length ? plural(tasksIn(scored), "task") : "some tasks"}.`);
    if (raised.length) {
      broken = true;
      problems.push(`The checker failed with an error on an empty answer on ${plural(tasksIn(raised), "task")}.`);
    }
  } else if (empty?.status === "Passed") good.push("empty answers earned nothing");

  const cheat = c.anti_cheat;
  if (cheat?.status === "Failed") {
    const scored = rows(cheat.details, "failures");
    const raised = rows(cheat.details, "errors");
    if (scored.length || !raised.length) {
      const how = Array.from(new Set(scored.map((r) => CHEAT_WORDS[String(r.probe)] ?? String(r.probe))));
      problems.push(`An answer that cheats${how.length ? ` by ${wordList(how)}` : ""} earned points on ${scored.length ? plural(tasksIn(scored), "task") : "some tasks"}.`);
    }
    if (raised.length) {
      broken = true;
      problems.push(`The checker failed with an error on a cheating answer on ${plural(tasksIn(raised), "task")}.`);
    }
  } else if (cheat?.status === "NotApplicable" && cheat.details?.remote) notes.push("Cheating answers are not tried on an environment that runs on its own server.");
  else if (cheat?.status === "Passed") good.push("cheating answers earned nothing");

  const leak = c.leakage;
  if (leak?.status === "Failed") {
    const leaked = Array.isArray(leak.details?.leaked_eval_indices) ? (leak.details!.leaked_eval_indices as unknown[]).length : null;
    const of = typeof leak.details?.eval_rows === "number" ? leak.details.eval_rows : null;
    problems.push(`${leaked !== null && of !== null ? `${leaked} of ${of}` : "Some"} test examples repeat long passages of the training examples.`);
  }

  const badge: { label: string; tone: Tone } = broken
    ? { label: "Broken", tone: "bad" }
    : report.status === "VectorExposed" || report.status === "AgentViolation" || problems.length > 0
      ? { label: "Can be gamed", tone: "warn" }
      : report.status === "Checked"
        ? { label: "Passed", tone: "good" }
        : { label: "Partly checked", tone: "neutral" };
  const passed = good.length ? `${good.join(", ").replace(/^./, (s) => s.toUpperCase())}.` : null;
  return { badge, problems, notes, passed };
}

/** Check Environment: tries the environment's checker on a reference answer, empty answers and
 * cheating answers before any training, and says whether it can be gamed. */
function EnvCheckBar({ spec }: { spec: string }) {
  const { client } = useApp();
  const trimmed = spec.trim();
  const [checking, setChecking] = useState(false);
  const [report, setReport] = useState<EnvCheckReport | null>(null);
  const [error, setError] = useState<unknown>(null);

  useEffect(() => {
    setReport(null);
    setError(null);
  }, [trimmed]);

  if (!isEnvironmentSpec(trimmed) || trimmed === OPENENV) return null;

  const runCheck = async () => {
    setChecking(true);
    setError(null);
    try {
      const res = await client.request<EnvCheckReport>("/v0/env/check", {
        method: "POST",
        body: JSON.stringify({ environment: trimmed, max_tasks: 8 }),
      });
      setReport(res);
    } catch (err) {
      setError(err);
      setReport(null);
    } finally {
      setChecking(false);
    }
  };

  const said = report ? envCheckWords(report) : null;
  return (
    <div className="stack-sm">
      <div className="row-actions">
        <button type="button" className="btn btn-sm" disabled={checking} onClick={() => void runCheck()}>
          {checking ? "Checking…" : "Check Environment"}
        </button>
        {said && (
          <span className={`badge badge-${said.badge.tone}`} role="status">
            {said.badge.label}
          </span>
        )}
        {said && said.problems.length === 0 && said.passed && <span className="muted">{said.passed}</span>}
      </div>
      {said && said.problems.length > 0 && (
        <div className={`banner ${said.badge.tone === "bad" ? "banner-bad" : "banner-warn"}`} role="alert">
          <ul>
            {said.problems.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        </div>
      )}
      {said && said.notes.length > 0 && (
        <ul className="rp-notes">
          {said.notes.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      )}
      {error !== null && <Failure error={error} where={{ failed: "Can't check this environment" }} />}
    </div>
  );
}

/** Where the model learns by trying tasks a checker scores: one of the built-in environments
 * from the server's list, or an environment's own server, by its address. */
function EnvironmentPicker({ draft, setDraft }: { draft: SetupDraft; setDraft: Dispatch<SetStateAction<SetupDraft>> }) {
  const { environments } = useApp();
  const spec = draft.source?.type === "environment" ? draft.source.spec : "";
  const own = spec.startsWith(OPENENV);
  const choose = (next: string) => setDraft((d) => ({ ...d, source: { type: "environment", spec: next }, columns: {} }));
  return (
    <section className="panel" aria-label="Environment">
      <div className="panel-head">
        <h2>An Environment</h2>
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
            onClick={() => choose(env.spec)}
          >
            <span className="choice-name">{env.title}</span>
            <span className="muted">{env.description}</span>
          </button>
        ))}
        <button
          type="button"
          role="radio"
          aria-checked={own}
          className={`choice is-stacked${own ? " is-selected" : ""}`}
          onClick={() => !own && choose(OPENENV)}
        >
          <span className="choice-name">Your own environment server</span>
          <span className="muted">An environment that runs as a server: a Hugging Face Space, one on this computer, or a container.</span>
        </button>
      </div>
      {own && (
        <input
          className="input mono"
          aria-label="Environment server address"
          placeholder="https://name.hf.space, http://127.0.0.1:8000, or docker://image"
          spellCheck={false}
          autoFocus
          value={spec.slice(OPENENV.length)}
          onChange={(e) => choose(OPENENV + e.target.value.trim().replace(/^openenv:/i, ""))}
        />
      )}
      <EnvCheckBar spec={spec} />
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
  const isBuiltinExample = /^example:/i.test(id.trim());
  useEffect(() => {
    if (id.trim().length < 2 || isEnvironmentSpec(id) || isBuiltinExample) {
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
        <h2>{isBuiltinExample ? "Built-in Sample Dataset" : "A Dataset from Hugging Face"}</h2>
      </div>
      <input
        className="input"
        placeholder="owner/name"
        aria-label="Dataset"
        spellCheck={false}
        value={id}
        onChange={(e) => setDraft((d) => ({ ...d, source: { type: "hub", id: e.target.value }, columns: {} }))}
      />
      <EnvCheckBar spec={id} />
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

/** How many rewards the draft names (a list, or names separated by commas). */
function rewardCount(value: unknown): number {
  const names = Array.isArray(value) ? value.map(String) : typeof value === "string" ? value.split(",") : [];
  return names.filter((n) => n.trim()).length;
}

/** With two rewards or more, one switch: each reward balanced on its own, so one with large
 * numbers does not drown out the others (`--reward-normalization per_reward`). */
function PerRewardRow({ draft, set }: { draft: SetupDraft; set: (n: string, v: unknown) => void }) {
  const { options, everySetting } = useApp();
  const opt = optionForFlag(options, "--reward-normalization");
  if (!opt || !opt.choices?.some((c) => String(c) === "per_reward") || rewardCount(draft.values[BIND.reward]) < 2) return null;
  const on = draft.values[opt.name] === "per_reward";
  return (
    <div className="g-row">
      <label className="g-label" htmlFor="setup-per-reward">
        Score each reward separately
      </label>
      <div>
        <input
          id="setup-per-reward"
          type="checkbox"
          role="switch"
          className="switch"
          checked={on}
          onChange={(e) => set(opt.name, e.target.checked ? "per_reward" : undefined)}
        />
        <div className="g-meta">
          Balances each reward on its own before adding them up, so one that gives large numbers doesn't drown out the others.
          {everySetting && <code className="flag">{opt.flag} per_reward</code>}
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
  const listed = optionMap(options);
  const ggufFileOpt = listed.get(BIND.ggufFile) ?? null;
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
  const chosenIsLocalGguf = typeof draft.values.model === "string" && draft.values.model.trim().toLowerCase().endsWith(".gguf");
  const showGgufFile =
    ggufFileOpt !== null &&
    !chosenIsLocalGguf &&
    (other ||
      draft.values[BIND.ggufFile] !== undefined ||
      (typeof chosen === "string" && /-gguf\b/i.test(chosen)));

  return (
    <>
      <div className="g-row is-model">
        <label className="g-label" htmlFor="setup-model">
          Starting model
        </label>
        <div className="g-field">
          {other || models.length === 0 ? (
            <input
              id="setup-model"
              className="input mono"
              placeholder="owner/name, local folder, or .gguf file"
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
      {showGgufFile && ggufFileOpt && (
        <div className="g-row">
          <label className="g-label" htmlFor="setup-gguf-file">
            GGUF file
          </label>
          <div>
            <input
              id="setup-gguf-file"
              className="input mono"
              placeholder="Optional: e.g. Q4_K_M/model-00001-of-00002.gguf"
              spellCheck={false}
              value={typeof draft.values[BIND.ggufFile] === "string" ? String(draft.values[BIND.ggufFile]) : ""}
              onChange={(e) => set(BIND.ggufFile, e.target.value.trim() ? e.target.value.trim() : undefined)}
            />
            <div className="g-meta">
              {optionHelp(ggufFileOpt)}
              {everySetting && <code className="flag">{ggufFileOpt.flag}</code>}
            </div>
          </div>
        </div>
      )}
    </>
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
  const offloadLayersOpt = listed.get(BIND.offloadLayers) ?? null;
  const engramOffloadOpt = listed.get(BIND.engramOffload) ?? null;
  const gpuCount = doctor?.gpus?.length ?? 0;
  const onNvidia = doctor?.device === "cuda" || gpuCount > 0;
  const hasQatScheme = Boolean(draft.values[BIND.qatScheme]);
  const showOffloadLayers = !isEs && offloadLayersOpt !== null && (onNvidia || draft.values[offloadLayersOpt.name] !== undefined);
  const showEngramOffload = !isEs && engramOffloadOpt !== null && (onNvidia || draft.values[engramOffloadOpt.name] !== undefined);
  const rawOffload = offloadLayersOpt ? draft.values[offloadLayersOpt.name] : undefined;
  const offloadMode =
    rawOffload === undefined || rawOffload === "none" || rawOffload === "off" || rawOffload === false
      ? "none"
      : rawOffload === "auto"
        ? "auto"
        : "custom";
  const offloadCustomCount = offloadMode === "custom" ? String(rawOffload ?? "") : "";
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
      {showOffloadLayers && offloadLayersOpt && (
        <label className="adv-field" title={optionHelp(offloadLayersOpt)}>
          <span>Layer Offloading</span>
          <select
            className="select"
            aria-label="Layer Offloading"
            value={offloadMode}
            onChange={(e) => {
              const next = e.target.value;
              if (next === "none") set(offloadLayersOpt.name, undefined);
              else if (next === "auto") set(offloadLayersOpt.name, "auto");
              else set(offloadLayersOpt.name, typeof rawOffload === "number" && rawOffload > 0 ? rawOffload : 8);
            }}
          >
            <option value="none">Off (default)</option>
            <option value="auto">Auto (VRAM → RAM → SSD)</option>
            <option value="custom">Custom layer count…</option>
          </select>
          {offloadMode === "custom" && (
            <input
              type="number"
              min={1}
              step={1}
              className="input is-number"
              aria-label="Number of offloaded layers"
              placeholder="e.g. 16"
              value={offloadCustomCount}
              onChange={(e) => {
                const n = Number(e.target.value);
                if (!e.target.value.trim()) set(offloadLayersOpt.name, undefined);
                else if (Number.isInteger(n) && n > 0) set(offloadLayersOpt.name, n);
              }}
            />
          )}
          {everySetting && <code className="flag">{offloadLayersOpt.flag}</code>}
        </label>
      )}
      {showEngramOffload && engramOffloadOpt && (
        <label className="adv-field" title={optionHelp(engramOffloadOpt)}>
          <span>Engram / PLE Tables</span>
          <select
            className="select"
            aria-label="Engram / PLE Tables"
            value={typeof draft.values[engramOffloadOpt.name] === "string" ? String(draft.values[engramOffloadOpt.name]) : ""}
            onChange={(e) => set(engramOffloadOpt.name, e.target.value || undefined)}
          >
            <option value="">Default</option>
            <option value="auto">Auto (GPU → RAM → SSD)</option>
            <option value="gpu">GPU VRAM</option>
            <option value="ram">Host RAM</option>
            <option value="ssd">SSD mmap</option>
            <option value="none">Off</option>
          </select>
          {everySetting && <code className="flag">{engramOffloadOpt.flag}</code>}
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
  const { preview, previewError, previewLoading, draft, setDraft } = props;
  const { catalog, doctor, everySetting, options } = useApp();
  const plan = preview?.plan ?? null;
  const refused = preview?.refused ?? null;
  const compat = preview?.compatibility ?? null;
  const harnessSrc = draft.source?.type === "harness" ? draft.source : null;
  const mode = harnessSrc ? currentCooptMode(draft.values) : null;
  const readiness = harnessSrc ? preview?.readiness ?? null : null;
  const notHere = Boolean(harnessSrc) && (Boolean(agentTasksRefusal(doctor)) || platformRefused(readiness));
  const needsSetup = !notHere && Boolean(readiness && readiness.length > 0);
  const noEngineHere = mode === "harness_only" || notHere || (Boolean(harnessSrc) && (cannotTrainHere(draft.values, doctor) || hardwareRefused(compat)));
  const harnessActive =
    draft.source?.type === "harness" ||
    Boolean(
      draft.values[BIND.harness] ||
        draft.values[BIND.coopt] ||
        draft.values[BIND.harnessOpt] ||
        draft.values[BIND.guard] ||
        draft.values[BIND.efficiencyShaping] ||
        draft.values[BIND.reflectionModel],
    );
  const plannedStages = Array.isArray(plan?.pipeline_steps)
    ? plan.pipeline_steps.filter((s): s is string => typeof s === "string" && s.trim().length > 0)
    : [];
  // The engine card says it, and Start Training installs it: the refusal is not said again here.
  const shownRefusal = refused && !(props.engineSaid && needsEngine(refused)) && !(harnessSrc && saidElsewhere(refused, readiness, noEngineHere)) ? refused : null;
  const reflection = typeof draft.values[BIND.reflectionModel] === "string" ? String(draft.values[BIND.reflectionModel]) : "";
  // The run's own start-up check: its figure, what it compared it with, its verdict and reason. The
  // figure is called what the server says it is (`basis`), and nothing where it does not say.
  const fit = preview?.estimate?.fit ?? null;
  const judged = fit && fit.fit !== "not_checked" ? fit : null;
  const fitPeak = fit?.peak_gib ?? null;
  const peak = fitPeak ?? preview?.estimate?.peak_gib ?? null;
  const memory = fitPeak !== null ? fit?.memory_gib ?? null : null;
  const hostRamBytes = preview?.estimate?.host_ram_bytes ?? 0;
  const ssdMmapBytes = preview?.estimate?.ssd_mmap_bytes ?? 0;
  const residentLayers = preview?.estimate?.resident_layers ?? 0;
  const offloadedLayers = preview?.estimate?.offloaded_layers ?? 0;
  const tieredActive = hostRamBytes > 0 || ssdMmapBytes > 0 || offloadedLayers > 0;
  const offloadVal = draft.values[BIND.offloadLayers];
  const offloadOn = offloadVal !== undefined && offloadVal !== "none" && offloadVal !== "off" && offloadVal !== false;
  const onNvidia = doctor?.device === "cuda" || (doctor?.gpus?.length ?? 0) > 0;
  const refusalOffersOffload = Boolean(
    shownRefusal?.remedies?.some(
      (r) => r.set && ("training.offload_layers" in r.set || BIND.offloadLayers in r.set),
    ),
  );
  const quickOffload =
    judged &&
    (judged.fit === "too_big" || judged.fit === "fits_low_memory") &&
    !offloadOn &&
    !refusalOffersOffload &&
    onNvidia
      ? props.onRemedy({ set: { [BIND.offloadLayers]: "auto" } })
      : null;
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
  const method =
    preview?.settings?.find((s) => /(^|\.)method$/.test(s.key))?.value ??
    preview?.settings?.find((s) => s.key === "transform.kind")?.value;
  const methodLabel =
    typeof method === "string" ? (METHOD_WORDS[method] ?? words(method)) : method !== undefined ? showValue(method) : null;

  const pendingPreview = Boolean(preview && !preview.plan && !preview.recipe && !preview.refused && preview.command);
  const findings = (preview?.compatibility?.findings ?? []).filter(
    (f) => !f.blocking && !f.blocks_run && f.state !== "compatible" && f.level !== "compatible",
  );
  const weigh = harnessSrc ? [] : findings.filter((f) => !compatQuiet(f) && compatSentence(f));
  const notes = [
    ...(plan?.notes ?? []),
    ...(harnessSrc ? [] : [...compatNotes(preview?.compatibility), ...findings.filter(compatQuiet).map(compatSentence)]),
  ].filter((n, i, all) => n && all.indexOf(n) === i);

  return (
    <aside className="run-preview" aria-label="Run preview">
      <div className="rp-head">
        <span className="rp-title">Run Preview</span>
        {notHere ? (
          <span className="pill-status is-bad">Not on this computer</span>
        ) : shownRefusal ? (
          <span className="pill-status is-bad">Won't start</span>
        ) : compat && refusedBeyondReadiness(compat, readiness) ? (
          <span className="pill-status is-bad">{hardwareRefused(compat) ? "Not on this computer" : "Won't start"}</span>
        ) : needsSetup ? (
          <span className="pill-status is-warn">Needs setup</span>
        ) : compat && ((compat.counts?.degraded ?? 0) > 0 || (compat.counts?.ordered ?? 0) > 0) ? (
          <span className="pill-status is-warn">Check setup</span>
        ) : judged ? (
          <span className={`pill-status ${tone}`} title={judged.reason}>
            {FIT_WORDS[judged.fit]}
          </span>
        ) : compat && compat.ok && harnessActive ? (
          <span className="pill-status is-good">Compatible</span>
        ) : previewLoading || pendingPreview ? (
          <span className="pill-status">Checking…</span>
        ) : null}
      </div>

      {mode === "harness_only" ? null : peak !== null ? (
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
          {tieredActive && (
            <>
              {(residentLayers > 0 || offloadedLayers > 0) && (
                <div className="rp-line">
                  <span>Layers</span>
                  <strong>
                    {residentLayers} VRAM · {offloadedLayers} streamed
                  </strong>
                </div>
              )}
              {hostRamBytes > 0 && (
                <div className="rp-line">
                  <span>Host RAM (Tier 2)</span>
                  <strong>{formatBytes(hostRamBytes)}</strong>
                </div>
              )}
              {ssdMmapBytes > 0 && (
                <div className="rp-line">
                  <span>SSD stream / mmap (Tier 3)</span>
                  <strong>{formatBytes(ssdMmapBytes)}</strong>
                </div>
              )}
            </>
          )}
          {reason && <p className="rp-reason">{reason}</p>}
          {quickOffload && (
            <div className="refusal-actions">
              <button type="button" className="btn btn-sm" onClick={quickOffload}>
                Enable Auto Layer Offloading
              </button>
            </div>
          )}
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
        {plan?.engine && plan.engine !== "pipeline" && (
          <div className="kv-row">
            <dt>Engine</dt>
            <dd>
              {productName(plan.engine)}
              {plan.engine_installed === false ? " (not installed)" : ""}
            </dd>
          </div>
        )}
        {harnessSrc && mode && (
          <>
            <div className="kv-row">
              <dt>Tasks</dt>
              <dd className="truncate" title={harnessSrc.taskSource}>
                {harnessSrc.taskSource.trim() ? examplesName(harnessSrc.taskSource.trim(), lastPart(harnessSrc.taskSource.trim())) : "Not named yet"}
              </dd>
            </div>
            <div className="kv-row">
              <dt>Agent</dt>
              <dd>{harnessLabel(harnessSrc.harness)}</dd>
            </div>
            <div className="kv-row">
              <dt>Improves</dt>
              <dd>{MODE_WORDS[mode].well}</dd>
            </div>
            {mode !== "model_only" && (
              <div className="kv-row">
                <dt>Reflection</dt>
                <dd className="truncate" title={reflection}>
                  {reflection || "Not named yet"}
                </dd>
              </div>
            )}
          </>
        )}
        {plannedStages.length > 0 && (
          <div className="kv-row is-stacked">
            <dt>Steps</dt>
            <dd>
              <ol className="rp-steps">
                {plannedStages.map((st, i) => (
                  <li key={`${st}-${i}`}>{PHASE_WORDS[st] ?? words(st)}</li>
                ))}
              </ol>
            </dd>
          </div>
        )}
        {methodLabel !== null && (
          <div className="kv-row">
            <dt>Method</dt>
            <dd>{methodLabel}</dd>
          </div>
        )}
        {/* Without the engine nothing was planned, so the length is not said to be unknowable. */}
        {plan && plan.engine_installed !== false && (typeof plan.steps === "number" || plannedStages.length === 0) && (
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
          <dd>{harnessSrc ? "On held-back tasks" : verdict}</dd>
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

      {weigh.map((f, i) => (
        <CompatWarning
          key={f.rule_id ? `${f.rule_id}:${f.block_a ?? ""}:${f.block_b ?? ""}` : `${f.code ?? i}:${(f.blocks ?? []).join(",")}`}
          finding={f}
          act={props.onRemedy}
        />
      ))}

      {harnessSrc && compat && (
        <CompatibilityNotes
          report={compat}
          skip={new Set((readiness ?? []).map((r) => r.code))}
          onImproveHarness={() => setDraft((d) => ({ ...d, values: withMode(d.values, "harness_only") }))}
        />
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
  const sourceLabel =
    job.kind === "convert"
      ? "Model"
      : typeof req.source_hub === "string" && req.source_hub.startsWith("env:")
        ? "Built-in environment"
        : typeof req.source_hub === "string" && (req.source_hub.startsWith("vf:") || req.source_hub.startsWith("harbor:"))
          ? "Environment"
          : "Examples";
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
          <span className="g-label">{sourceLabel}</span>
          <span className="g-val truncate">{source}</span>
        </div>
        {entries.map(([k, v]) => {
          const opt = listed.get(k);
          return (
            <div key={k} className="g-row">
              <span className="g-label">{opt ? optionLabel(opt) : words(k)}</span>
              <span className="g-val">
                {formatSettingValue(k, v, opt)}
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
