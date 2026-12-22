// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useMemo, useState, type Dispatch, type SetStateAction } from "react";
import { CorpusModal } from "../components/CorpusModal";
import { DescribeModal } from "../components/DescribeModal";
import {
  agentTasksRefusal, cannotTrainHere, currentCooptMode, harnessDraft, HarnessHeldBackWell,
  HarnessModeWell, hardwareRefused, platformRefused, ReadinessList, refusedBeyondReadiness, withMode,
} from "../components/HarnessSetup";
import type { InspectorTab } from "../components/Inspector";
import { Failure, focusWhenShown, Refusal, refusalTitle } from "../components/Refusal";
import { machineName, processorNote } from "../components/Sidebar";
import { TemplateGallery } from "../components/TemplateGallery";
import { ColumnsPanel, DataWell, envCheckWords, HeldBackWell, needsEngine, ObjectiveWell, SourceEditor, useDataPreview } from "../components/setup/SetupDataPanel";
import { AdvancedGrid, DepthRow, ModelRow, OptionRow, PerRewardRow, RunPlan, RunPreview, saidElsewhere } from "../components/setup/SetupPlanPanel";
import { useApp, usePrimary } from "../context";
import { generateRequest, HARNESS_VALUES, newPair, SAMPLE_SPEC, withRemedy, withSource } from "../draft";
import { runName } from "../run";
import { BIND, optionForFlag, optionMap } from "../settings";
import { formatBytes } from "../strings";
import type { CatalogRecipe, CorpusPrefill, DataSource, DescribeDraftResponse, RemedyItem, SetupDraft, TrainOption, TrainPreviewResponse } from "../types";

export { ColumnsPanel, envCheckWords, RunPlan };

function unquoteScalar(raw: string): string {
  const t = raw.trim();
  if (((t.startsWith('"') && t.endsWith('"')) || (t.startsWith("'") && t.endsWith("'"))) && t.length >= 2) return t.slice(1, -1).trim();
  return t.replace(/\s+#.*$/, "").trim();
}

function parseSimpleYamlFields(yamlText: string): Record<string, string> {
  const out: Record<string, string> = {};
  let section: string | null = null;
  for (const rawLine of yamlText.split(/\r?\n/)) {
    const t = rawLine.trim();
    if (!t || t.startsWith("#") || t.startsWith("- ")) continue;
    const indent = rawLine.length - rawLine.trimStart().length, colon = t.indexOf(":");
    if (colon <= 0) continue;
    const key = t.slice(0, colon).trim(), rest = t.slice(colon + 1).trim();
    if (indent === 0) {
      if (!rest || rest.startsWith("#")) section = key;
      else { section = null; out[key] = unquoteScalar(rest); }
    } else if (section && indent <= 4 && rest && !rest.startsWith("#")) out[`${section}.${key}`] = unquoteScalar(rest);
  }
  return out;
}

function classifyDataSource(spec: string): DataSource {
  const c = spec.trim();
  if (c === SAMPLE_SPEC) return { type: "sample" };
  if (/^(env|vf|harbor|openenv):/i.test(c)) return { type: "environment", spec: c };
  if (/^([A-Za-z]:)?[\\/]/.test(c) || /^(~|\.\.?)[\\/]/.test(c) || /\.(jsonl|json|csv|parquet|txt)$/i.test(c))
    return { type: "file", path: c, name: c.split(/[\\/]/).pop() || c, size: null };
  return { type: "hub", id: c };
}

function matchGoalChoice(goalOpt: TrainOption | undefined, rawGoal: string | null | undefined): string | null {
  if (!rawGoal || !goalOpt) return null;
  const c = rawGoal.trim();
  if (!c) return null;
  if (!goalOpt.choices || goalOpt.choices.includes(c)) return c;
  const hy = c.replace(/_/g, "-"), un = c.replace(/-/g, "_");
  return goalOpt.choices.includes(hy) ? hy : goalOpt.choices.includes(un) ? un : null;
}

interface SetupViewProps {
  draft: SetupDraft;
  setDraft: Dispatch<SetStateAction<SetupDraft>>;
  preview: TrainPreviewResponse | null;
  previewError: string | null;
  previewLoading: boolean;
  missing: string | null;
  submitting: boolean;
  submitError: unknown;
  onStart: () => void;
  onOpenInspector: (tab: InspectorTab) => void;
  onRecheck: () => void;
}

export function SetupView(props: SetupViewProps) {
  const { draft, setDraft, preview } = props;
  const { client, options, addons, jobs, doctor, usable, installEngine, everySetting, upsertJob, openRun, go } = useApp();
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
  const refused = preview?.refused ?? null, plan = preview?.plan;
  const isHarness = draft.source?.type === "harness";
  const harnessMode = isHarness ? currentCooptMode(draft.values) : null;
  const cantTrain = isHarness && cannotTrainHere(draft.values, doctor);
  const tasksNotHere = isHarness && (Boolean(agentTasksRefusal(doctor)) || platformRefused(preview?.readiness));
  const noEngineHere = harnessMode === "harness_only" || cantTrain || tasksNotHere || (isHarness && hardwareRefused(preview?.compatibility));
  const engineMissing = noEngineHere ? false : plan ? plan.engine_installed === false : refused?.code === "engine_missing" || (engine !== null && engine.ready === false);
  const engineCard = engineMissing && engine !== null;
  const documents = draft.source?.type === "documents";
  const gen = generateRequest(draft);

  const writeExamples = async () => {
    if (!gen.body) return;
    setGenerating(true); setGenerateError(null);
    try { const created = await client.createJob(gen.body); upsertJob(created); go({ to: "run", jobId: created.id, stage: "training" }); }
    catch (err) { setGenerateError(err); } finally { setGenerating(false); }
  };

  const readiness = preview?.readiness ?? null;
  const compatBlocked = preview?.compatibility && refusedBeyondReadiness(preview.compatibility, readiness)
    ? (hardwareRefused(preview.compatibility) ? "This computer can't run it as set up" : "Fix what Run Preview lists first") : null;
  const readinessBlocked = tasksNotHere ? "Agent tasks need a Linux computer with Docker" : readiness && readiness.length > 0 ? `This computer needs ${readiness.length === 1 ? "one more thing" : `${readiness.length} more things`} first` : null;

  let primaryLabel = "Start Training", primaryRun = props.onStart, blocked: string | null = null;
  if (documents) { primaryLabel = "Write Examples"; primaryRun = writeExamples; blocked = gen.missing || (generating ? "Starting…" : null); }
  else if (engineMissing) { primaryLabel = "Install the Training Engine"; primaryRun = installEngine; }
  else {
    blocked = (cantTrain ? "Training the model needs an NVIDIA graphics card" : null) || props.missing ||
      (refused && !saidElsewhere(refused, readiness, noEngineHere) ? refusalTitle(refused, "start") : null) ||
      compatBlocked || readinessBlocked || props.previewError || (props.submitting ? "Starting…" : null);
  }
  usePrimary(primaryLabel, primaryRun, blocked);

  const set = (name: string, value: unknown) => setDraft((d) => { const values = { ...d.values }; if (value === undefined) delete values[name]; else values[name] = value; return { ...d, values }; });
  const setGoal = (next: string | undefined) => setDraft((d) => {
    const values = { ...d.values }, wasEs = values[BIND.goal] === "es", wasEmbed = values[BIND.goal] === "embed" || values[BIND.goal] === "rerank";
    if (next === undefined) delete values[BIND.goal]; else values[BIND.goal] = next;
    if (wasEs && next !== "es") for (const k of Object.keys(values)) if (k.startsWith("es_")) delete values[k];
    if (wasEmbed && next !== "embed" && next !== "rerank") for (const k of ["embed_loss", "matryoshka_dims", "embed_mini_batch", "query_prefix", "document_prefix"]) delete values[k];
    if (next === "rerank") delete values.matryoshka_dims;
    return { ...d, values };
  });

  const quant4 = preview?.plan?.quant_4bit ?? null;
  const lowName = optionForFlag(options, "--low-memory")?.name ?? null;
  const quantName = listed.get(BIND.quantization)?.name ?? null;
  const lowOn = lowName !== null && draft.values[lowName] === true;
  const quantSet = quantName !== null && draft.values[quantName] !== undefined;
  useEffect(() => {
    if (lowOn && quantName && quant4 && !quantSet) {
      setDraft((d) => (d.values[quantName] !== undefined ? d : { ...d, values: { ...d.values, [quantName]: quant4 } }));
    }
  }, [lowOn, quantSet, quantName, quant4, setDraft]);

  const applyRemedy = (remedy: RemedyItem): (() => void) | null => {
    if (remedy.choose === "model") return listed.has(BIND.model) ? () => { setMode("basic"); focusWhenShown("setup-model"); } : null;
    if (remedy.choose === "data") return () => document.getElementById("data-choose")?.click();
    if (remedy.choose === "reward") return listed.has(BIND.reward) ? () => { setMode("basic"); focusWhenShown("setup-reward"); } : null;
    const quant = preview?.plan?.quant_4bit ?? null;
    return JSON.stringify(withRemedy(draft, remedy, options, quant).values) !== JSON.stringify(draft.values) ? () => setDraft((d) => withRemedy(d, remedy, options, quant)) : null;
  };

  const again = draft.againFrom ? jobs.find((j) => j.id === draft.againFrom) ?? null : null;
  const rows = useDataPreview(draft);
  const onProcessor = processorNote(doctor);
  const scored = draft.source?.type !== "environment" && !isHarness && (rows.data?.shape === "prompt-only" || refused?.code === "reward_needed" || draft.values[BIND.reward] !== undefined);
  const switchSourceMode = (nextMode: "examples" | "harness") => {
    if (nextMode === "harness") setDraft((d) => harnessDraft(d, doctor));
    else if (isHarness) setDraft((d) => withSource(d, null));
  };

  const applyDescribeDraft = (drafted: DescribeDraftResponse) => {
    const hint = drafted.setup_draft || {}, yf = parseSimpleYamlFields(drafted.recipe_yaml || "");
    const modelVal = yf.model || hint.model || null, goalVal = yf["transform.kind"] || hint.goal || null;
    const quantVal = yf.quantization || hint.quantization || null, rewardVal = yf["transform.reward"] || null, teacherVal = yf["transform.teacher_model"] || null;
    const stepsNum = Number(yf["budget.steps"] || yf["training.max_steps"] || yf["budget.max_steps"] || hint.steps);
    const epochsNum = Number(yf["budget.epochs"] || yf["training.epochs"] || hint.epochs);
    const loraRNum = Number(yf["lora.r"] || hint.lora_r);
    setDraft((d) => {
      const values = { ...d.values };
      if (modelVal && listed.has(BIND.model)) values[BIND.model] = modelVal;
      const mg = matchGoalChoice(listed.get(BIND.goal), goalVal);
      if (mg) values[BIND.goal] = mg;
      if (quantVal && listed.has(BIND.quantization)) values[BIND.quantization] = quantVal;
      if (rewardVal && listed.has(BIND.reward)) values[BIND.reward] = rewardVal;
      if (teacherVal && listed.has(BIND.teacher)) values[BIND.teacher] = teacherVal;
      if (Number.isFinite(stepsNum) && stepsNum > 0 && listed.has("steps")) { values.steps = Math.round(stepsNum); delete values.epochs; }
      else if (Number.isFinite(epochsNum) && epochsNum > 0 && listed.has("epochs")) { values.epochs = Math.round(epochsNum); delete values.steps; }
      if (Number.isFinite(loraRNum) && loraRNum > 0 && listed.has("lora_r")) values.lora_r = Math.round(loraRNum);
      const hasSeed = Array.isArray(hint.examples) && hint.examples.length > 0;
      const effSpec = yf["transform.environment"] || (yf["transform.dataset"] && (hint.dataset != null || yf["transform.dataset"] !== SAMPLE_SPEC || !hasSeed) ? yf["transform.dataset"] : hint.dataset || null);
      return {
        ...d,
        project: d.project.trim() ? d.project : String(hint.project || ""),
        source: effSpec ? classifyDataSource(effSpec) : hasSeed ? { type: "pairs" } : d.source,
        pairs: !effSpec && hasSeed ? hint.examples!.map((ex) => ({ ...newPair(), prompt: ex.input || "", completion: ex.output || "" })) : d.pairs,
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
          const base = harnessDraft(d, doctor), values = { ...base.values };
          for (const n of HARNESS_VALUES) delete values[n];
          if (listed.has(BIND.harness)) values[BIND.harness] = recipe.preset!.harness;
          if (recipe.preset!.coopt === "alternating") values[BIND.coopt] = "alternating";
          if (recipe.preset!.harness_opt) values[BIND.harnessOpt] = recipe.preset!.harness_opt;
          if (recipe.preset!.guard && listed.has(BIND.guard)) values[BIND.guard] = true;
          if (recipe.preset!.reflection_model && listed.has(BIND.reflectionModel)) values[BIND.reflectionModel] = recipe.preset!.reflection_model;
          if (recipe.preset!.model && listed.has(BIND.model)) values[BIND.model] = recipe.preset!.model;
          return { ...base, project: d.project.trim() ? d.project : (recipe.title || recipe.id).slice(0, 80), columns: {}, source: { type: "harness", taskSource: recipe.preset!.source_hub, harness: recipe.preset!.harness }, values };
        });
        setTemplateNotice(`Loaded agent harness template "${recipe.title || recipe.id}".`);
      } else go({ to: "setup", project: draft.project || null, kind: "recipe", ...(recipe.path ? { recipe: recipe.path } : { from: recipe.id }) });
      return;
    }
    if ((Array.isArray(recipe.steps?.steps) && recipe.steps.steps.length > 0) || (Array.isArray(recipe.stages) && recipe.stages.length > 0)) {
      const targetKind = Array.isArray(recipe.stages) && cat === "compress" ? "compress" : "recipe";
      go({ to: "setup", project: draft.project || null, kind: targetKind, ...(recipe.path && targetKind === "recipe" ? { recipe: recipe.path } : { from: recipe.id }) });
      return;
    }
    setDraft((d) => {
      const values = { ...d.values }, mg = matchGoalChoice(listed.get(BIND.goal), recipe.method);
      if (recipe.model && listed.has(BIND.model)) values[BIND.model] = recipe.model;
      if (mg) values[BIND.goal] = mg;
      if (recipe.quantization && listed.has(BIND.quantization)) values[BIND.quantization] = recipe.quantization;
      if (recipe.reward && listed.has(BIND.reward)) values[BIND.reward] = recipe.reward;
      if (recipe.embed_loss && listed.has("embed_loss")) values.embed_loss = recipe.embed_loss;
      if (mg === "embed" && recipe.matryoshka_dims && listed.has("matryoshka_dims")) values.matryoshka_dims = recipe.matryoshka_dims;
      if (typeof recipe.embed_mini_batch === "number" && listed.has("embed_mini_batch")) values.embed_mini_batch = recipe.embed_mini_batch;
      if (typeof recipe.lora_r === "number" && listed.has("lora_r")) values.lora_r = recipe.lora_r;
      if (typeof recipe.lora_alpha === "number" && listed.has("lora_alpha")) values.lora_alpha = recipe.lora_alpha;
      const spec = recipe.environment || recipe.dataset;
      return { ...d, project: d.project.trim() ? d.project : (recipe.title || recipe.id).slice(0, 80), source: spec ? classifyDataSource(spec) : d.source, columns: {}, values };
    });
    setTemplateNotice(`Loaded template "${recipe.title || recipe.id}".`);
  };

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>{again ? "Train Again" : "New Training Run"}</h1>
          <p className="subline">{again ? `${again.project ?? ""} · starting from ${runName(again)}` : "Choose examples, pick a template, describe what you want, or switch to Agent Tasks."}</p>
        </div>
        <div className="head-actions">
          <div className="seg source-tabs" role="tablist" aria-label="What to train on">
            <button type="button" role="tab" aria-selected={!isHarness} className={!isHarness ? "is-active" : ""} onClick={() => switchSourceMode("examples")}>Examples &amp; Files</button>
            <button type="button" role="tab" aria-selected={isHarness} className={isHarness ? "is-active" : ""} onClick={() => switchSourceMode("harness")}>Agent Tasks</button>
          </div>
          <button type="button" className="btn btn-primary" onClick={() => setDescribeOpen(true)}>Describe what you want</button>
        </div>
      </header>

      {templateNotice && <div className="banner banner-note" role="status"><span>{templateNotice}</span> <button type="button" className="link" onClick={() => setTemplateNotice(null)}>Dismiss</button></div>}
      {describeOpen && <DescribeModal onClose={() => setDescribeOpen(false)} onOpenInSetup={applyDescribeDraft} onBuildCorpus={(p) => { setDescribeOpen(false); setCorpusPrefill(p); setCorpusOpen(true); }} />}
      {corpusOpen && <CorpusModal project={draft.project.trim() || null} prefill={corpusPrefill ?? undefined} onClose={() => { setCorpusOpen(false); setCorpusPrefill(null); }} onJobCreated={(c) => { upsertJob(c); setCorpusOpen(false); setCorpusPrefill(null); openRun(c); }} />}

      {engineCard && engine && (
        <section className="engine-card">
          <div>
            <h2>This computer needs the Training Engine to train</h2>
            <p className="muted">{engine.status === "installing" ? "Installing…" : [engine.for ? `For ${engine.for}` : machineName(doctor), engine.download_bytes ? `${formatBytes(engine.download_bytes)} to download` : null].filter(Boolean).join(" · ") || engine.description}</p>
          </div>
          <div className="engine-actions"><button type="button" className="btn btn-plain" onClick={() => go({ to: "library", page: "computer" })}>Train on Another Computer…</button></div>
        </section>
      )}
      {cantTrain && harnessMode && (
        <section className="engine-card">
          <div><h2>This computer can't train the model in an agent harness</h2><p className="muted">It needs an NVIDIA graphics card. Improving the harness runs here.</p></div>
          <div className="engine-actions">
            <button type="button" className="btn btn-plain" onClick={() => go({ to: "library", page: "computer" })}>Train on Another Computer…</button>
            <button type="button" className="btn" onClick={() => setDraft((d) => ({ ...d, values: withMode(d.values, "harness_only") }))}>Improve the Harness Instead</button>
          </div>
        </section>
      )}

      <div className="wells">
        <DataWell draft={draft} setDraft={setDraft} preview={preview} rows={rows} />
        {isHarness ? <HarnessHeldBackWell /> : <HeldBackWell draft={draft} set={set} preview={preview} />}
        {isHarness ? <HarnessModeWell draft={draft} setDraft={setDraft} /> : <ObjectiveWell draft={draft} setGoal={setGoal} />}
      </div>

      {rows.refusal && !(engineCard && needsEngine(rows.refusal)) && <Refusal record={rows.refusal} where={{ failed: "Can't read these examples" }} act={applyRemedy} />}
      <SourceEditor draft={draft} setDraft={setDraft} rows={rows} engineSaid={engineCard} previewRecipe={preview?.recipe ?? null} />
      {isHarness && readiness && !(platformRefused(readiness) && agentTasksRefusal(doctor)) && (
        <ReadinessList items={readiness} onRecheck={props.onRecheck} onField={(field) => focusWhenShown(field === BIND.reflectionModel ? "harness-reflection" : `setup-${field}`)} />
      )}
      {documents && generateError !== null && <Failure error={generateError} where={{ failed: "Can't write the examples" }} />}

      {!documents && (
        <div className="setup-lower">
          <div>
            <div className="section-head">
              <h2>Model and Settings</h2>
              <div className="seg" role="radiogroup" aria-label="How much to show">
                <button type="button" role="radio" aria-checked={mode === "basic"} className={mode === "basic" ? "is-active" : ""} onClick={() => setMode("basic")}>Basic</button>
                <button type="button" role="radio" aria-checked={mode === "advanced"} className={mode === "advanced" ? "is-active" : ""} onClick={() => setMode("advanced")}>Advanced</button>
                <button type="button" role="radio" aria-checked={false} onClick={() => props.onOpenInspector("settings")}>All</button>
              </div>
            </div>
            {onProcessor && <div className="banner banner-warn" role="note">{onProcessor}</div>}
            <div className="group">
              <div className="g-row"><label className="g-label" htmlFor="setup-project">Project</label><input id="setup-project" className="input" placeholder="Named after the examples" value={draft.project} maxLength={80} onChange={(e) => setDraft((d) => ({ ...d, project: e.target.value }))} /></div>
              {listed.has(BIND.model) && <ModelRow draft={draft} set={set} />}
              <DepthRow draft={draft} setDraft={setDraft} preview={preview} />
              {draft.values[BIND.goal] === "distill" && listed.has(BIND.teacher) && <OptionRow opt={listed.get(BIND.teacher)!} value={draft.values[BIND.teacher]} set={set} id="setup-teacher" />}
              {scored && listed.has(BIND.reward) && <OptionRow opt={listed.get(BIND.reward)!} value={draft.values[BIND.reward]} set={set} id="setup-reward" />}
              {scored && <PerRewardRow draft={draft} set={set} />}
              {mode === "advanced" && <AdvancedGrid draft={draft} set={set} preview={preview} onAll={() => props.onOpenInspector("settings")} />}
            </div>
          </div>
          <RunPreview {...props} engineSaid={engineCard} label={primaryLabel} run={primaryRun} blocked={blocked} onRemedy={applyRemedy} />
        </div>
      )}
      {documents && everySetting && gen.body && <pre className="code code-under">{JSON.stringify(gen.body, null, 2)}</pre>}
      {!documents && <TemplateGallery onUseTemplate={applyCatalogTemplate} />}
      {!options && <p className="muted note">Actuator did not list its training settings, so only examples and project can be chosen here.</p>}
    </div>
  );
}
