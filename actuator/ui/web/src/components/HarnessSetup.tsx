// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// Setup's Agent Tasks source: the tasks, the agent harness that works through them, what to
// improve (the model, the harness, or both in turns), how, and what this computer still needs.
// One draft drives it all: the source (`{type: "harness", taskSource, harness}`) and the train
// options it sets (`HARNESS_VALUES`), which `trainRequest` sends as `actuator train` takes them.

import type { Dispatch, SetStateAction } from "react";
import { useApp } from "../context";
import { canInvoke, chooseFolder } from "../desktop";
import { EXAMPLE_ONLY_VALUES, HARNESS_VALUES, swapAside } from "../draft";
import { BIND, optionMap } from "../settings";
import { serializePipelineDocument } from "../pipelineYaml";
import { stripPaths } from "../strings";
import type { CatalogRecipe, CompatFinding, CompatReport, DoctorReport, HarnessPreset, PipelineDocument, PipelineStepDraft, ReadinessItem, SetupDraft } from "../types";
import { installLabel } from "./AddonSheet";
import { IconAlert, IconCheck, IconSliders } from "./Icons";

export const HARNESS_CHOICES: { id: string; label: string; note: string }[] = [
  { id: "pi", label: "Pi", note: "a light coding and terminal agent" },
  { id: "opencode", label: "OpenCode", note: "an open-source terminal coding agent" },
  { id: "hermes", label: "Hermes", note: "a multi-step tool-using agent" },
  { id: "codex", label: "Codex", note: "a command-line coding agent" },
];

export function harnessLabel(id: string): string {
  return HARNESS_CHOICES.find((h) => h.id === id)?.label ?? id;
}

export type CooptMode = "model_only" | "harness_only" | "coopt_both";

export function currentCooptMode(values: Record<string, unknown>): CooptMode {
  if (values[BIND.coopt] === "alternating") return "coopt_both";
  if (typeof values[BIND.harnessOpt] === "string" && values[BIND.harnessOpt]) return "harness_only";
  return "model_only";
}

/** Each way to improve an agent, as its button, its well and its help say it. */
export const MODE_WORDS: Record<CooptMode, { button: string; well: string; help: string; gpu: boolean }> = {
  model_only: {
    button: "The Model",
    well: "The model",
    help: "Trains the model inside the agent harness (as an adapter) and keeps the harness as it is. A share of the tasks is held back from training, and the agent is scored on them with the original model and with the trained one, so the run ends with a verdict.",
    gpu: true,
  },
  harness_only: {
    button: "The Harness",
    well: "The harness",
    help: "Improves the agent's instructions and skills; the model itself does not change.",
    gpu: false,
  },
  coopt_both: {
    button: "Both",
    well: "Both, in turns",
    help: "Improves the harness and trains the model in turns (co-optimization). It also trains the model alone on the same number of tries, one more training run, so the verdict on the held-back tasks can say whether improving both beat training the model alone.",
    gpu: true,
  },
};

/** The readiness code of a computer where agent tasks do not run at all (`stages.AGENT_TASKS_PLATFORM_CODE`). */
export const AGENT_TASKS_PLATFORM = "agent_tasks_need_linux";

/** Why the connected computer runs no agent tasks (their containers) at all, in its words; null where
 * it runs them, or until the computer is known. */
export function agentTasksRefusal(doctor: DoctorReport | null): string | null {
  return doctor?.agent_tasks ?? null;
}

/** Whether a readiness list holds the one reason agent tasks do not run on this computer. */
export function platformRefused(items: ReadinessItem[] | null | undefined): boolean {
  return Boolean(items?.some((i) => i.code === AGENT_TASKS_PLATFORM));
}

const OPTIMIZER_WORDS: Record<string, { button: string; help: string }> = {
  gepa: {
    button: "Rewrite Instructions",
    help: "Rewrites the agent's instructions from what went wrong on practice tasks (GEPA).",
  },
  skillopt: {
    button: "Teach Skills",
    help: "Writes reusable skills for the agent from what went wrong on practice tasks (SkillOpt).",
  },
};

/** Whether the connected computer can train model weights in a harness: an NVIDIA graphics card. */
export function trainsWeightsHere(doctor: DoctorReport | null): boolean {
  return doctor?.device === "cuda";
}

/** Whether the way to improve in `values` trains the model, which the connected computer cannot do
 * (no NVIDIA graphics card); false until the computer is known, and where it runs no agent tasks at
 * all (`agentTasksRefusal` says that instead). */
export function cannotTrainHere(values: Record<string, unknown>, doctor: DoctorReport | null): boolean {
  return doctor !== null && !agentTasksRefusal(doctor) && !trainsWeightsHere(doctor) && MODE_WORDS[currentCooptMode(values)].gpu;
}

/** `values` with the way to improve set to `mode` (the optimizer kept where one was chosen). */
export function withMode(values: Record<string, unknown>, mode: CooptMode): Record<string, unknown> {
  const next = { ...values };
  const optimizer = typeof next[BIND.harnessOpt] === "string" && next[BIND.harnessOpt] ? next[BIND.harnessOpt] : "gepa";
  delete next[BIND.coopt];
  delete next[BIND.harnessOpt];
  if (mode === "harness_only") next[BIND.harnessOpt] = optimizer;
  if (mode === "coopt_both") {
    next[BIND.coopt] = "alternating";
    next[BIND.harnessOpt] = optimizer;
  }
  return next;
}

/** The draft as agent tasks, as Setup starts it: on a computer that cannot train the model, set
 * to improve the harness, which it can. */
export function harnessDraft(d: SetupDraft, doctor: DoctorReport | null): SetupDraft {
  if (d.source?.type === "harness") return d;
  const { values, aside } = swapAside(d, EXAMPLE_ONLY_VALUES, HARNESS_VALUES);
  const harness = typeof values[BIND.harness] === "string" && values[BIND.harness] ? String(values[BIND.harness]) : "pi";
  const mode = trainsWeightsHere(doctor) ? currentCooptMode(values) : "harness_only";
  return { ...d, columns: {}, source: { type: "harness", taskSource: "", harness }, values: withMode(values, mode), aside };
}

/** What a catalog recipe chooses, set in the draft: its tasks, harness, way and optimizer, guard,
 * reflection model and starting model. */
function applyPreset(d: SetupDraft, preset: HarnessPreset, listed: Set<string>): SetupDraft {
  const values = { ...d.values };
  for (const name of HARNESS_VALUES) delete values[name];
  if (listed.has(BIND.harness)) values[BIND.harness] = preset.harness;
  if (preset.coopt === "alternating") values[BIND.coopt] = "alternating";
  if (preset.harness_opt) values[BIND.harnessOpt] = preset.harness_opt;
  if (preset.guard && listed.has(BIND.guard)) values[BIND.guard] = true;
  if (preset.reflection_model && listed.has(BIND.reflectionModel)) values[BIND.reflectionModel] = preset.reflection_model;
  if (preset.model && listed.has(BIND.model)) values[BIND.model] = preset.model;
  return { ...d, columns: {}, source: { type: "harness", taskSource: preset.source_hub, harness: preset.harness }, values };
}

/** A harness recipe in plain words, from what it chooses. */
function recipeWords(c: CatalogRecipe): string {
  const p = c.preset;
  if (!p) return c.method === "harness_adapter" ? "Train the model for several harnesses, then combine them" : c.title || c.id;
  const harness = harnessLabel(p.harness);
  if (p.coopt === "alternating") return `Improve the harness and train the model in turns · ${harness}`;
  if (p.harness_opt) return `Improve the harness: ${(OPTIMIZER_WORDS[p.harness_opt]?.button ?? p.harness_opt).toLowerCase()} · ${harness}`;
  return `Train the model in the harness · ${harness}`;
}

/** Build a fallback multi-step `steps:` YAML when the user clicks "Customize blocks ->" before
 * the debounced preview recipe arrives from the server. */
function synthesizeAgentPipelineYaml(draft: SetupDraft): string {
  const src = draft.source?.type === "harness" ? draft.source : { type: "harness" as const, taskSource: "", harness: "pi" };
  const rawTask = src.taskSource.trim();
  const dataset =
    /^(harbor|vf|env|openenv):/i.test(rawTask) || /^([A-Za-z]:)?[\\/.~]/.test(rawTask)
      ? rawTask
      : `harbor:${rawTask}`;
  const harness = src.harness || "pi";
  const mode = currentCooptMode(draft.values);
  const optimizer = typeof draft.values[BIND.harnessOpt] === "string" && draft.values[BIND.harnessOpt] ? String(draft.values[BIND.harnessOpt]) : "gepa";
  const reflection = typeof draft.values[BIND.reflectionModel] === "string" ? String(draft.values[BIND.reflectionModel]).trim() : "";
  const guard = draft.values[BIND.guard] === true;
  const model = typeof draft.values[BIND.model] === "string" && draft.values[BIND.model] ? String(draft.values[BIND.model]) : undefined;

  const steps: PipelineStepDraft[] = [
    {
      id: "hygiene",
      kind: "verifier_hygiene",
      config: { dataset, sandbox: "docker", timeout_sec: 120 },
    },
    {
      id: "qualify",
      kind: "qualify",
      inputs: { quarantine: { from_step: "hygiene", artifact: "quarantine_report" } },
      config: { dataset, harness, k_attempts: 3, sandbox: "docker" },
    },
  ];

  const evalInputs: Record<string, unknown> = { split: { from_step: "qualify", artifact: "qualified_split" } };
  const bundleInputs: Record<string, unknown> = {};

  if (mode === "harness_only") {
    steps.push({
      id: "refine_harness",
      kind: "harness_refine",
      inputs: { split: { from_step: "qualify", artifact: "qualified_split" } },
      config: {
        engine: optimizer,
        harness,
        weights_frozen: true,
        ...(reflection ? { reflection_model: reflection } : {}),
        guard,
        sandbox: "docker",
      },
    });
    evalInputs.harness_patch = { from_step: "refine_harness", artifact: "harness_patch" };
    bundleInputs.harness_patch = { from_step: "refine_harness", artifact: "harness_patch" };
  } else if (mode === "coopt_both") {
    steps.push({
      id: "coopt",
      kind: "coopt",
      inputs: { split: { from_step: "qualify", artifact: "qualified_split" } },
      config: {
        schedule: "alternating",
        harness_engine: optimizer,
        harness,
        cycles: 2,
        ...(reflection ? { reflection_model: reflection } : {}),
        run_matched_budget_arm: true,
        guard,
        sandbox: "docker",
      },
      recipe: {
        transform: { kind: "grpo", environment: dataset },
        budget: { steps: 100 },
        training: { engine: "actuator" },
      },
    });
    evalInputs.adapter = { from_step: "coopt", artifact: "adapter" };
    evalInputs.harness_patch = { from_step: "coopt", artifact: "harness_patch" };
    bundleInputs.adapter = { from_step: "coopt", artifact: "adapter" };
    bundleInputs.harness_patch = { from_step: "coopt", artifact: "harness_patch" };
  } else {
    steps.push({
      id: "train_adapter",
      kind: "harness_adapter",
      inputs: { split: { from_step: "qualify", artifact: "qualified_split" } },
      config: { harness, sandbox: "docker", guard },
      recipe: {
        transform: { kind: "grpo", environment: dataset },
        budget: { steps: 100 },
        training: { engine: "actuator" },
      },
    });
    evalInputs.adapter = { from_step: "train_adapter", artifact: "adapter" };
    bundleInputs.adapter = { from_step: "train_adapter", artifact: "adapter" };
  }

  steps.push({
    id: "eval_harness",
    kind: "eval_harness",
    inputs: evalInputs,
    config: { harness, k_attempts: 3, sandbox: "docker", ...(mode === "coopt_both" ? { report_attribution: true } : {}) },
  });
  bundleInputs.verdict = { from_step: "eval_harness", artifact: "verdict" };
  steps.push({
    id: "bundle",
    kind: "bundle",
    inputs: bundleInputs,
    config: { format: mode === "harness_only" ? "harness_patch" : "bundle", include_verifiers_manifest: true },
  });

  const doc: PipelineDocument = {
    ...(model ? { model } : {}),
    harness,
    acl_scope: "org",
    steps,
  };
  return serializePipelineDocument(doc);
}

/** Agent Tasks: the source's own panel. */
export function HarnessSourcePanel({
  draft,
  setDraft,
  previewRecipe = null,
}: {
  draft: SetupDraft;
  setDraft: Dispatch<SetStateAction<SetupDraft>>;
  previewRecipe?: string | null;
}) {
  const { options, everySetting, recipes, doctor, go } = useApp();
  const listed = optionMap(options);
  const names = new Set(listed.keys());
  const src = draft.source?.type === "harness" ? draft.source : { type: "harness" as const, taskSource: "", harness: "pi" };
  const mode = currentCooptMode(draft.values);
  const optimizer = typeof draft.values[BIND.harnessOpt] === "string" ? String(draft.values[BIND.harnessOpt]) : "gepa";
  const guardOn = draft.values[BIND.guard] === true;
  const reflection = typeof draft.values[BIND.reflectionModel] === "string" ? String(draft.values[BIND.reflectionModel]) : "";
  const reflectionBase = typeof draft.values[BIND.reflectionBase] === "string" ? String(draft.values[BIND.reflectionBase]) : "";
  const weightsHere = trainsWeightsHere(doctor);
  const notHere = agentTasksRefusal(doctor);
  const improvesHarness = mode !== "model_only";
  const harnessRecipes = (recipes?.catalog ?? []).filter((c) => c.category === "harness");
  // Recipes this computer runs first, in the catalog's order within each.
  const shownRecipes = [...harnessRecipes.filter((c) => c.available !== false), ...harnessRecipes.filter((c) => c.available === false)];

  const setValue = (name: string, value: unknown) =>
    setDraft((d) => {
      const values = { ...d.values };
      if (value === undefined || value === "") delete values[name];
      else values[name] = value;
      return { ...d, values };
    });
  const setSource = (change: Partial<{ taskSource: string; harness: string }>) =>
    setDraft((d) => {
      const cur = d.source?.type === "harness" ? d.source : src;
      const next = { type: "harness" as const, taskSource: change.taskSource ?? cur.taskSource, harness: change.harness ?? cur.harness };
      const values = change.harness && listed.has(BIND.harness) ? { ...d.values, [BIND.harness]: change.harness } : d.values;
      return { ...d, source: next, values };
    });
  const pickFolder = () =>
    chooseFolder("Choose the folder of agent tasks").then(
      (folder) => folder && setSource({ taskSource: folder }),
      () => undefined,
    );

  const hasTaskSource = src.taskSource.trim().length > 0;
  const openInBuilder = () => {
    if (!hasTaskSource) return;
    const yamlText = previewRecipe && previewRecipe.trim() ? previewRecipe : synthesizeAgentPipelineYaml(draft);
    go({
      to: "setup",
      project: draft.project.trim() || null,
      kind: "recipe",
      sourceText: yamlText,
    });
  };

  return (
    <section className="panel harness-panel" aria-label="Agent tasks">
      <div className="panel-head">
        <h2>Agent Tasks</h2>
        <button
          type="button"
          className="btn btn-sm"
          disabled={!hasTaskSource}
          title={!hasTaskSource ? "Enter a task source above to customize its pipeline blocks" : "Open these steps in the Visual Pipeline Builder"}
          onClick={openInBuilder}
        >
          Customize blocks →
        </button>
      </div>
      <p className="muted harness-intro">
        Improve an AI agent on tasks that check themselves: each task passes or fails on its own, so every change is scored.
      </p>
      {notHere && (
        <div className="banner banner-warn" role="note">
          {notHere}
        </div>
      )}

      {shownRecipes.length > 0 && (
        <div className="group harness-recipes" aria-label="Preconfigured recipes">
          <div className="harness-recipes-head">Start from a recipe</div>
          {shownRecipes.map((c) => (
            <div key={c.id} className="harness-recipe">
              <div className="harness-recipe-text">
                <span className="harness-recipe-name" title={c.title || c.id}>
                  {recipeWords(c)}
                </span>
                <span className={c.available === false ? "harness-recipe-note tone-warn" : "harness-recipe-note tone-good"}>
                  {c.available === false ? c.hardware_note || "Not for this computer" : "Runs on this computer"}
                  {everySetting && <code className="flag">{c.id}</code>}
                </span>
              </div>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!c.path}
                onClick={() =>
                  c.preset?.exact
                    ? setDraft((d) => applyPreset(d, c.preset!, names))
                    : c.path && go({ to: "setup", project: draft.project.trim() || null, kind: "recipe", recipe: c.path })
                }
              >
                {c.preset?.exact ? "Use" : "Open Recipe…"}
              </button>
            </div>
          ))}
        </div>
      )}

      <div className="group">
        <div className="g-row is-top">
          <label className="g-label" htmlFor="harness-tasks">
            Tasks
          </label>
          <div>
            <input
              id="harness-tasks"
              className="input mono"
              placeholder="owner/name, or a folder of tasks"
              spellCheck={false}
              value={src.taskSource}
              onChange={(e) => setSource({ taskSource: e.target.value })}
            />
            <div className="g-meta">
              A Harbor task set on Hugging Face, by its owner/name (for example <code>harness-hub/termgrade-train-harbor</code>), or a folder on this computer with one folder per task.
            </div>
          </div>
          {canInvoke() && (
            <div className="g-actions">
              <button type="button" className="btn btn-sm" onClick={pickFolder}>
                Choose Folder…
              </button>
            </div>
          )}
        </div>

        <div className="g-row">
          <label className="g-label" htmlFor="harness-select">
            Agent harness
          </label>
          <div>
            <select id="harness-select" className="select" value={src.harness} onChange={(e) => setSource({ harness: e.target.value })}>
              {HARNESS_CHOICES.map((h) => (
                <option key={h.id} value={h.id}>
                  {h.label}, {h.note}
                </option>
              ))}
              {!HARNESS_CHOICES.some((h) => h.id === src.harness) && <option value={src.harness}>{src.harness}</option>}
            </select>
            <div className="g-meta">
              The agent program that works through each task, running its commands and tools.
              {everySetting && listed.has(BIND.harness) && <code className="flag">--harness</code>}
            </div>
          </div>
        </div>

        {(listed.has(BIND.coopt) || listed.has(BIND.harnessOpt)) && (
          <div className="g-row">
            <span className="g-label">What to improve</span>
            <div>
              <div className="seg seg-wrap" role="radiogroup" aria-label="What to improve">
                {(Object.keys(MODE_WORDS) as CooptMode[]).map((m) => (
                  <button
                    key={m}
                    type="button"
                    role="radio"
                    aria-checked={mode === m}
                    className={mode === m ? "is-active" : ""}
                    onClick={() => setDraft((d) => ({ ...d, values: withMode(d.values, m) }))}
                  >
                    {MODE_WORDS[m].button}
                  </button>
                ))}
              </div>
              <div className="g-meta">
                {MODE_WORDS[mode].help}{" "}
                {notHere ? null : MODE_WORDS[mode].gpu && !weightsHere ? (
                  <span className="tone-warn">Training the model needs an NVIDIA graphics card, which this computer does not have.</span>
                ) : !MODE_WORDS[mode].gpu && !weightsHere ? (
                  "This is the one that runs on this computer."
                ) : null}
                {everySetting && (
                  <code className="flag">
                    {[mode === "coopt_both" ? "--coopt alternating" : null, improvesHarness ? `--harness-opt ${optimizer}` : null].filter(Boolean).join(" ") || "(no flag)"}
                  </code>
                )}
              </div>
            </div>
          </div>
        )}

        {improvesHarness && listed.has(BIND.harnessOpt) && (
          <div className="g-row">
            <span className="g-label">How</span>
            <div>
              <div className="seg seg-wrap" role="radiogroup" aria-label="How the harness improves">
                {Object.entries(OPTIMIZER_WORDS).map(([id, w]) => (
                  <button
                    key={id}
                    type="button"
                    role="radio"
                    aria-checked={optimizer === id}
                    className={optimizer === id ? "is-active" : ""}
                    onClick={() => setValue(BIND.harnessOpt, id)}
                  >
                    {w.button}
                  </button>
                ))}
              </div>
              <div className="g-meta">
                {OPTIMIZER_WORDS[optimizer]?.help} A change is kept only if it scores better on separate tuning tasks and keeps the safety checks passing.
              </div>
            </div>
          </div>
        )}

        {improvesHarness && listed.has(BIND.reflectionModel) && (
          <div className="g-row is-top">
            <label className="g-label" htmlFor="harness-reflection">
              Reflection model
            </label>
            <div className="harness-reflection">
              <input
                id="harness-reflection"
                className="input mono"
                placeholder="ollama/qwen3:8b, or claude-sonnet-5-5"
                spellCheck={false}
                value={reflection}
                onChange={(e) => setValue(BIND.reflectionModel, e.target.value.trim() ? e.target.value : undefined)}
              />
              <div className="g-meta">
                Required to improve the harness: a second model that reads what went wrong and suggests changes. A Claude or OpenAI model needs its API key set where Actuator starts; a model served on this computer, through Ollama (ollama/name) or any OpenAI-compatible server at the address below, needs none.
                {everySetting && <code className="flag">--reflection-model</code>}
              </div>
              {listed.has(BIND.reflectionBase) && (
                <input
                  id="harness-reflection-base"
                  className="input mono input-sm"
                  aria-label="Reflection model's server address"
                  placeholder="Its server, if not the usual one (http://…/v1)"
                  spellCheck={false}
                  value={reflectionBase}
                  onChange={(e) => setValue(BIND.reflectionBase, e.target.value.trim() ? e.target.value : undefined)}
                />
              )}
            </div>
          </div>
        )}

        {listed.has(BIND.guard) && (
          <div className="g-row">
            <label className="g-label" htmlFor="harness-guard">
              Safety guard
            </label>
            <div>
              <input
                id="harness-guard"
                type="checkbox"
                role="switch"
                className="switch"
                checked={guardOn}
                onChange={(e) => setValue(BIND.guard, e.target.checked ? true : undefined)}
              />
              <div className="g-meta">
                Checks every command the agent is about to run, on this computer, and blocks unsafe ones.
                {everySetting && <code className="flag">--guard</code>}
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

/** The verdict's well for agent tasks: every way to improve the agent holds a share of the tasks
 * back and judges on them (`recipes.train` builds the judged pipeline for each). */
export function HarnessHeldBackWell() {
  return (
    <section className="well" aria-label="Held back for the verdict">
      <div className="well-top">
        <span>Held Back for the Verdict</span>
        <span className="tone-good">On</span>
      </div>
      <div className="well-center">
        <span className="well-icon is-neutral">
          <IconCheck size={18} />
        </span>
        <div className="well-main">Automatic</div>
        <div className="well-sub">A share of the tasks is never used to train or improve the agent, only to judge it</div>
      </div>
      <div className="well-foot">
        <span className="muted well-foot-note">Always on for agent tasks</span>
      </div>
    </section>
  );
}

/** What It Learns, for agent tasks: what is improved. */
export function HarnessModeWell({ draft, setDraft }: { draft: SetupDraft; setDraft: Dispatch<SetStateAction<SetupDraft>> }) {
  const { doctor } = useApp();
  const mode = currentCooptMode(draft.values);
  const weightsHere = trainsWeightsHere(doctor);
  const notHere = agentTasksRefusal(doctor);
  return (
    <section className="well" aria-label="What it improves">
      <div className="well-top">
        <span>What It Improves</span>
        {notHere ? <span className="tone-warn">Needs Linux</span> : MODE_WORDS[mode].gpu && !weightsHere && <span className="tone-warn">Needs NVIDIA</span>}
      </div>
      <div className="well-center">
        <span className="well-icon is-neutral">
          <IconSliders size={18} />
        </span>
        <div className="well-main">{MODE_WORDS[mode].well}</div>
      </div>
      <div className="well-foot">
        <select
          className="select"
          aria-label="What it improves"
          value={mode}
          onChange={(e) => setDraft((d) => ({ ...d, values: withMode(d.values, e.target.value as CooptMode) }))}
        >
          {(Object.keys(MODE_WORDS) as CooptMode[]).map((m) => (
            <option key={m} value={m}>
              {MODE_WORDS[m].well}
              {!notHere && MODE_WORDS[m].gpu && !weightsHere ? " (needs an NVIDIA graphics card)" : ""}
            </option>
          ))}
        </select>
      </div>
    </section>
  );
}

/** Each piece this computer still needs before the run can start, with the action that gives it:
 * an add-on's Install, the field to fill in, or, for what only the person can do (start Docker),
 * the fix in words and Check Again. */
export function ReadinessList({ items, onField, onRecheck }: { items: ReadinessItem[]; onField?: (field: string) => void; onRecheck: () => void }) {
  const { addons, requestAddon } = useApp();
  if (items.length === 0) return null;
  // Agent tasks do not run on this computer at all: that one reason, which nothing here changes.
  const platform = items.find((i) => i.code === AGENT_TASKS_PLATFORM);
  if (platform)
    return (
      <div className="refusal compat-notes" role="alert">
        <strong>Can't run on this computer</strong>
        <ul className="refusal-list">
          <li>{stripPaths(platform.plain)}</li>
        </ul>
      </div>
    );
  // Two or more parts the suite holds, missing: its one install offered beside theirs.
  const suite = addons.find((a) => a.name === "harness") ?? null;
  const partsMissing = items.filter((i) => i.addon && SUITE_PARTS.has(i.addon) && addons.some((a) => a.name === i.addon && !a.installed)).length;
  const offerSuite = suite && !suite.installed && !suite.unavailable_reason && partsMissing >= 2;
  return (
    <section className="readiness" aria-label="What this computer still needs">
      <div className="readiness-head">
        <h2>Before This Can Run Here</h2>
        <div className="g-actions">
          {offerSuite && (
            <button type="button" className="btn btn-sm" onClick={() => requestAddon(suite.name)}>
              {suite.status === "installing" ? "Show Progress" : "Install All Agent Add-ons…"}
            </button>
          )}
          <button type="button" className="btn btn-sm" onClick={onRecheck}>
            Check Again
          </button>
        </div>
      </div>
      <ul className="readiness-list">
        {items.map((item) => {
          const addon = item.addon ? addons.find((a) => a.name === item.addon) ?? null : null;
          return (
            <li key={item.code} className="readiness-item">
              <span className="readiness-mark" aria-hidden="true">
                <IconAlert size={14} />
              </span>
              <div className="readiness-text">
                <span>{stripPaths(item.plain)}</span>
                {item.detail && <span className="muted">{item.detail}</span>}
              </div>
              {addon && !addon.installed ? (
                <button type="button" className="btn btn-sm" disabled={Boolean(addon.unavailable_reason)} title={addon.unavailable_reason ?? undefined} onClick={() => requestAddon(addon.name)}>
                  {installLabel(addon)}
                </button>
              ) : item.field && onField ? (
                <button type="button" className="btn btn-sm" onClick={() => onField(item.field!)}>
                  {item.field === BIND.reflectionModel ? "Set Reflection Model" : "Change It"}
                </button>
              ) : null}
            </li>
          );
        })}
      </ul>
    </section>
  );
}

/** The add-ons the Agent Harness Suite installs in one go (`pyproject.toml`'s `harness` extra). */
const SUITE_PARTS = new Set(["harbor", "safeagents", "optimize"]);

/** Codes the compatibility check gives for hardware this computer lacks. */
const HARDWARE_CODES = new Set(["cuda_harness_grpo_requires_cuda", "hardware_kernel_unsupported", "multi_gpu_distill_requires_cuda", "mlx_harness_unsupported", "async_vllm_requires_two_gpus", "multi_gpu_distill_requires_two_gpus"]);

/** Whether the check refused the run for hardware this computer does not have. */
export function hardwareRefused(report: CompatReport | null | undefined): boolean {
  return Boolean(report?.findings.some((f) => f.level === "incompatible" && HARDWARE_CODES.has(f.code)));
}

/** Whether the check refuses the run for a reason the readiness list does not already name with
 * its fix: a refusal it names is something to set up ("Needs setup"), not a run that won't start. */
export function refusedBeyondReadiness(report: CompatReport | null | undefined, readiness: ReadinessItem[] | null | undefined): boolean {
  if (!report || report.ok) return false;
  const named = new Set((readiness ?? []).map((r) => r.code));
  const issues = report.findings.filter((f) => f.level === "incompatible");
  return issues.length === 0 || issues.some((f) => !named.has(f.code));
}

/** A finding in the app's words: the ones the form can cause, said plainly; any other, the core's
 * sentence without its step names. */
function findingWords(f: CompatFinding): { text: string; fix: string | null } {
  if (f.code === "cuda_harness_grpo_requires_cuda")
    return { text: "Training the model in an agent harness needs an NVIDIA graphics card, which this computer does not have.", fix: "Improve the harness instead (it runs here), or train on a computer with an NVIDIA graphics card." };
  if (f.code === "async_vllm_requires_two_gpus" || f.code === "multi_gpu_distill_requires_two_gpus")
    return { text: "This needs two graphics cards, and this computer has fewer.", fix: null };
  if (f.code === "reflection_model_required")
    return { text: "Improving the harness needs a reflection model, and none is named.", fix: "Name one under Reflection model: a Claude or OpenAI model with its API key set where Actuator starts, or a model served on this computer (Ollama or any OpenAI-compatible server), which needs no key." };
  const text = stripPaths(f.message.replace(/^(Harness weight-training )?[Ss]tep '[^']+' \([a-z_]+\)\s*/, "This run ").trim());
  return { text: text[0].toUpperCase() + text.slice(1), fix: f.remedy ? stripPaths(f.remedy) : null };
}

/** The compatibility check's findings, in the app's words: what cannot run (hardware this computer
 * lacks, or blocks that do not fit together), then what runs in a weaker way or wants another
 * order. Codes the readiness list already says are left to it. */
export function CompatibilityNotes({ report, skip, onImproveHarness }: { report: CompatReport; skip?: Set<string>; onImproveHarness?: () => void }) {
  const hidden = skip ?? new Set<string>();
  // One line per finding as said: a recipe with two steps of a kind gives the same finding twice.
  const once = (fs: CompatFinding[]) => fs.filter((f, i) => fs.findIndex((g) => findingWords(g).text === findingWords(f).text) === i);
  const issues = once(report.findings.filter((f) => f.level === "incompatible" && !hidden.has(f.code)));
  const notes = once(report.findings.filter((f) => (f.level === "degraded" || f.level === "ordered") && !hidden.has(f.code)));
  if (issues.length > 0) {
    const hardware = issues.every((f) => HARDWARE_CODES.has(f.code));
    return (
      <div className="refusal compat-notes" role="alert">
        <strong>{hardware ? "Can't run on this computer" : "Can't start as set up"}</strong>
        <ul className="refusal-list">
          {issues.map((f, i) => {
            const w = findingWords(f);
            return (
              <li key={`${f.code}-${i}`}>
                {w.text}
                {w.fix && <span className="compat-fix"> {w.fix}</span>}
              </li>
            );
          })}
        </ul>
        {onImproveHarness && issues.some((f) => f.code === "cuda_harness_grpo_requires_cuda") && (
          <div className="refusal-actions">
            <button type="button" className="btn btn-sm" onClick={onImproveHarness}>
              Improve the Harness Instead
            </button>
          </div>
        )}
      </div>
    );
  }
  if (notes.length > 0) {
    return (
      <div className="banner banner-warn compat-notes" role="status">
        <strong>{notes.some((f) => f.level === "ordered") ? "Runs, with notes on the order" : "Runs, with notes"}</strong>
        <ul>
          {notes.map((f, i) => {
            const w = findingWords(f);
            return (
              <li key={`${f.code}-${i}`}>
                {w.text}
                {w.fix && <span className="compat-fix"> {w.fix}</span>}
              </li>
            );
          })}
        </ul>
      </div>
    );
  }
  return null;
}
