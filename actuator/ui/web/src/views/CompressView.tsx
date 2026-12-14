// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// Shrink a Model: make a smaller copy of any model (one trained here, a folder, a Hugging Face
// name), from a recipe that is already put together or from steps a person picks and orders;
// or check how close a smaller copy someone already has stays to its full model. A pipeline is
// checked by the server as `actuator run` checks it, before anything downloads, and its
// refusal is shown here before Start.

import { useEffect, useMemo, useRef, useState } from "react";
import {
  addonReady,
  defaultTarget,
  judgesCopy,
  machineMemoryGb,
  MLX_SIZES,
  mlxSize,
  newStep,
  OPTION_OF,
  optionKind,
  pipelineRoot,
  pipelineYaml,
  recipeMissingAddon,
  recipeName,
  SAMPLE,
  SAMPLE_FILE,
  SIMPLE_KEYS,
  stageKeys,
  stageDetail,
  stageTitle,
  starterSteps,
  STEP_WORDS,
  stepAddon,
  missingAddon,
  stepsOf,
  stepTitle,
  stepTunes,
  targetBlocked,
  TARGETS,
  VLLM_SCHEMES,
  withMerge,
  type Step,
  type StepKind,
  type Target,
} from "../compress";
import { useApp, usePrimary } from "../context";
import { madeFromJob, readRun, runName } from "../run";
import { listedValues, optionMap, showValue } from "../settings";
import { formatBytes, lastPart, modelShort, stripPaths, words } from "../strings";
import type { CompatIssue, JobSummary, RefusalRecord, TrainOption } from "../types";
import { installLabel } from "../components/AddonSheet";
import { IconArrowDown, IconArrowUp, IconChevronDown, IconChevronRight, IconX } from "../components/Icons";
import { useKindOptions } from "../components/KindOptions";
import { exportLabel } from "./ExportView";
import { Menu, useMenu } from "../components/Menu";
import { Failure } from "../components/Refusal";
import { CheckResult, usePipelineCheck } from "../components/Shrink";
import { SettingControl } from "../components/SettingControl";

interface CompressViewProps {
  project: string | null;
  /** A job to start from: a smaller copy made before (Shrink Again), or one to check. */
  from: string | null;
}

/** A rows file the person chose, sent to the server. */
interface Chosen {
  path: string;
  name: string;
  size: number | null;
}

/** The built-in sample of questions and answers (`example:tiny-sft`), which the server resolves. */

/** The order steps run in, when a person asks for it: changes to the 16-bit weights first,
 * then the shrink, then post-quant recovery and draft head, then the check. */
const ORDER: Record<StepKind, number> = { merge: -1, rotate: 0, prune: 1, shrink: 2, recover: 3, draft_head: 4, check: 5 };

const CONTEXTS = [2048, 4096, 8192, 16384, 32768, 65536, 131072];

/** A choosable rows file: Choose… sends it to the server. */
function RowsFile({
  id,
  label,
  value,
  fallback,
  onValue,
  attention,
}: {
  id: string;
  label: string;
  value: Chosen | null;
  /** What is used when no file is chosen. */
  fallback: string;
  onValue: (v: Chosen | null) => void;
  attention?: boolean;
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
          <div className={`g-val ${attention && !value ? "tone-warn" : ""}`}>
            {sending !== null ? `Sending… ${Math.round(sending * 100)}%` : value ? value.name : fallback}
          </div>
          {value?.size != null && <div className="g-meta">{formatBytes(value.size)}</div>}
        </div>
        <div className="g-actions">
          {value && (
            <button type="button" className="btn btn-sm" onClick={() => onValue(null)}>
              Clear
            </button>
          )}
          <button id={id} type="button" className="btn btn-sm" onClick={() => ref.current?.click()}>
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
            e.target.value = "";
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

/** A step's own settings beyond its simple controls, by the command line's own names. */
function StepSettings({ step, options, onChange }: { step: Step; options: TrainOption[] | null; onChange: (key: string, value: unknown) => void }) {
  const { everySetting, settings } = useApp();
  const allowVocabTrim = settings?.allow_vocab_trim?.value === true;
  const listed = optionMap(options);
  const simple = SIMPLE_KEYS[step.kind === "shrink" ? step.target ?? "gguf" : step.kind] ?? [];
  const rows = stageKeys(step)
    .filter((key) => !simple.includes(key) && (key !== "trim_vocab" || allowVocabTrim))
    .flatMap((key) => {
      const opt = listed.get(OPTION_OF[key] ?? key);
      return opt ? [{ key, opt }] : [];
    });
  if (rows.length === 0) return null;
  return (
    <details className="fold step-more">
      <summary>
        <IconChevronRight size={13} className="fold-caret" />
        More Settings
      </summary>
      <div className="step-settings">
        {rows.map(({ key, opt }) => {
          const id = `${step.id}-${key}`;
          const value = step.values[key];
          return (
            <div key={key} className="step-setting">
              <label htmlFor={id} className="step-setting-label">
                {words(key)}
              </label>
              <SettingControl id={id} opt={opt} label={words(key)} value={Array.isArray(value) ? value.join(",") : value} onChange={(v) => onChange(key, v)} />
              <div className="g-meta">
                {stripPaths(opt.help)}
                {everySetting && <code className="flag">{opt.flag}</code>}
              </div>
            </div>
          );
        })}
      </div>
    </details>
  );
}

interface StepCardProps {
  step: Step;
  /** Every step, in order: a check needs what the shrink before it made. */
  steps: Step[];
  index: number;
  count: number;
  /** The step above it is the merge, which stays first. */
  pinnedAbove: boolean;
  options: TrainOption[] | null;
  /** Whether examples to tune on are available (one of your runs, or a file chosen). */
  canTune: boolean;
  onChange: (next: Step) => void;
  onMove: (by: -1 | 1) => void;
  onRemove: () => void;
}

function StepCard({ step, steps, index, count, pinnedAbove, options, canTune, onChange, onMove, onRemove }: StepCardProps) {
  const { doctor, addons, requestAddon } = useApp();
  const set = (key: string, value: unknown) => onChange({ ...step, values: { ...step.values, [key]: value } });
  const setMany = (values: Record<string, unknown>) => onChange({ ...step, values: { ...step.values, ...values } });
  const target = step.target ?? "gguf";
  const blocked = step.kind === "shrink" ? targetBlocked(target, doctor) : null;
  const addonName = stepAddon(step, steps);
  const addon = addonName ? addons.find((a) => a.name === addonName) ?? null : null;
  const needsAddon = addon !== null && !addonReady(addons, addon.name);
  const memory = machineMemoryGb(doctor);
  const about = step.kind === "shrink" ? TARGETS[target].about : STEP_WORDS[step.kind].about;
  const fitGb = typeof step.values.target_vram === "string" ? step.values.target_vram.replace(/\s*(GB|GiB)$/i, "") : "";

  return (
    <li className="step-card">
      <div className="step-head">
        <span className="step-num">{index + 1}</span>
        <div className="step-title">
          <strong>{stepTitle(step)}</strong>
          <span className="muted">{about}</span>
        </div>
        {step.kind !== "merge" && (
        <div className="step-tools">
          <button type="button" className="icon-btn" aria-label={`Move ${stepTitle(step)} up`} title="Move Up" disabled={index === 0 || pinnedAbove} onClick={() => onMove(-1)}>
            <IconArrowUp size={14} />
          </button>
          <button type="button" className="icon-btn" aria-label={`Move ${stepTitle(step)} down`} title="Move Down" disabled={index === count - 1} onClick={() => onMove(1)}>
            <IconArrowDown size={14} />
          </button>
          <button type="button" className="icon-btn" aria-label={`Remove ${stepTitle(step)}`} title="Remove" onClick={onRemove}>
            <IconX size={13} />
          </button>
        </div>
        )}
      </div>

      {blocked && <p className="step-note tone-warn">{blocked}</p>}
      {!blocked && needsAddon && addon && (
        <div className="step-note step-addon">
          {addon.available === false ? (
            <span>{addon.unavailable_reason ? stripPaths(addon.unavailable_reason) : `${addon.title} is not available on this computer.`}</span>
          ) : (
            <>
              <span>{step.kind === "check" ? `Checks a copy made for vLLM in ${addon.title}` : `Runs in ${addon.title}`}, which is not installed.</span>
              <button type="button" className="btn btn-sm" onClick={() => requestAddon(addon.name)}>
                {installLabel(addon)}
              </button>
            </>
          )}
        </div>
      )}

      {step.kind === "shrink" && target === "gguf" && (
        <div className="step-fields">
          <label className="step-field">
            <span className="step-field-label">Fit in</span>
            <span className="input-unit">
              <input
                className="input is-number"
                inputMode="decimal"
                aria-label="Memory to fit in, in gigabytes"
                value={fitGb}
                onChange={(e) => set("target_vram", e.target.value.trim() ? `${e.target.value.trim()}GB` : undefined)}
              />
              <span className="muted">GB</span>
            </span>
            {memory !== null && (
              <span className="step-hint">
                This computer: {memory} GB{" "}
                {fitGb !== String(memory) && (
                  <button type="button" className="link" onClick={() => set("target_vram", `${memory}GB`)}>
                    Use
                  </button>
                )}
              </span>
            )}
          </label>
          <label className="step-field">
            <span className="step-field-label">Room for a conversation of</span>
            <select className="select" value={String(step.values.context ?? 4096)} onChange={(e) => set("context", Number(e.target.value))}>
              {[...new Set([...CONTEXTS, Number(step.values.context ?? 4096)])].sort((a, b) => a - b).map((c) => (
                <option key={c} value={c}>
                  {c.toLocaleString()} tokens
                </option>
              ))}
            </select>
          </label>
          <label className="step-field step-switch">
            <input
              type="checkbox"
              role="switch"
              className="switch"
              checked={step.values.imatrix === true}
              onChange={(e) => setMany(e.target.checked ? { imatrix: true, calibration_mode: "assistant-dense" } : { imatrix: undefined, calibration_mode: undefined })}
            />
            <span>
              Tune on examples
              <span className="step-hint">
                Keeps the weights your examples use most at higher precision.
                {!canTune && " Turn it on, then choose the examples to tune on above."}
              </span>
            </span>
          </label>
        </div>
      )}

      {step.kind === "shrink" && target === "mlx" && (
        <div className="step-fields">
          <div className="step-field">
            <span className="step-field-label">Size</span>
            <div className="seg seg-sm" role="radiogroup" aria-label="Size">
              {MLX_SIZES.map((s) => (
                <button key={s.id} type="button" role="radio" aria-checked={mlxSize(step.values) === s.id} className={mlxSize(step.values) === s.id ? "is-active" : ""} onClick={() => setMany(s.values)}>
                  {s.label}
                </button>
              ))}
              {mlxSize(step.values) === "custom" && (
                <button type="button" role="radio" aria-checked className="is-active">
                  Custom
                </button>
              )}
            </div>
          </div>
          <label className="step-field">
            <span className="step-field-label">Method</span>
            <select className="select" value={String(step.values.mlx_method ?? "convert")} onChange={(e) => set("mlx_method", e.target.value === "convert" ? undefined : e.target.value)}>
              <option value="convert">Quick: rounds every weight</option>
              <option value="dwq">Distilled (DWQ): best quality for its size, takes longer</option>
              {!["convert", "dwq"].includes(String(step.values.mlx_method ?? "convert")) && <option value={String(step.values.mlx_method)}>{String(step.values.mlx_method)}</option>}
            </select>
          </label>
        </div>
      )}

      {step.kind === "shrink" && target === "vllm" && (
        <div className="step-fields">
          <label className="step-field">
            <span className="step-field-label">Format</span>
            <select className="select" value={String(step.values.scheme ?? "W4A16")} onChange={(e) => set("scheme", e.target.value)}>
              {VLLM_SCHEMES.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.label}
                </option>
              ))}
            </select>
          </label>
          <label className="step-field">
            <span className="step-field-label">Method</span>
            <select className="select" value={String(step.values.algorithm ?? "rtn")} onChange={(e) => set("algorithm", e.target.value === "rtn" ? undefined : e.target.value)}>
              <option value="rtn">Quick: rounds every weight</option>
              <option value="autoround">AutoRound: tuned on examples, better at 4 bits</option>
              <option value="gptq">GPTQ: tuned on examples</option>
            </select>
          </label>
        </div>
      )}

      {step.kind === "prune" && (
        <div className="step-fields">
          <label className="step-field">
            <span className="step-field-label">Keep</span>
            <select className="select" value={String(step.values.keep_ratio ?? 0.75)} onChange={(e) => set("keep_ratio", Number(e.target.value))}>
              {[0.9, 0.75, 0.5].map((r) => (
                <option key={r} value={r}>
                  {Math.round(r * 100)}% of the experts
                </option>
              ))}
            </select>
          </label>
        </div>
      )}

      {step.kind === "recover" && (
        <div className="step-fields">
          <label className="step-field">
            <span className="step-field-label">Adapter rank</span>
            <select className="select" value={String(step.values.rank ?? 64)} onChange={(e) => set("rank", Number(e.target.value))}>
              {[16, 32, 64, 128].map((r) => (
                <option key={r} value={r}>
                  Rank {r}{r === 64 ? " (recommended)" : ""}
                </option>
              ))}
            </select>
          </label>
        </div>
      )}

      {step.kind === "draft_head" && (
        <div className="step-fields">
          <label className="step-field">
            <span className="step-field-label">Method</span>
            <select className="select" value={String(step.values.method ?? "eagle3")} onChange={(e) => set("method", e.target.value)}>
              <option value="eagle3">EAGLE-3 (recommended)</option>
              <option value="mtp">Multi-Token Prediction (MTP)</option>
            </select>
          </label>
        </div>
      )}

      <StepSettings step={step} options={options} onChange={set} />
    </li>
  );
}

/** Where the smaller copy comes from, for the Check form: a job's artifact, or one typed. */
interface CopyChoice {
  id: string;
  label: string;
  path: string;
  original: string | null;
}

export function CompressView({ project: initialProject, from }: CompressViewProps) {
  const { client, jobs, catalog, recipes, doctor, usable, addons, requestAddon, upsertJob, go } = useApp();
  const fromJob = from ? jobs.find((j) => j.id === from) ?? null : null;
  // Check Again starts from what the check it repeats was given.
  const checkFrom = fromJob && judgesCopy(fromJob) ? ((fromJob.request || {}) as Record<string, unknown>) : null;
  const [mode, setMode] = useState<"make" | "check">(fromJob?.kind === "export" || checkFrom ? "check" : "make");
  const [project, setProject] = useState(initialProject ?? "");

  // The models a person may start from: their runs whose kept model may be exported.
  const runs = useMemo(
    () =>
      jobs
        .filter((j) => readRun(j).canExport && j.kind !== "export")
        .sort((a, b) => (b.finished_at || b.created_at).localeCompare(a.finished_at || a.created_at)),
    [jobs],
  );
  // Shrink Again starts from what the pipeline it repeats was given: its model (a run's, where it
  // was one), the examples it was checked on and those it was tuned on.
  const firstRun = fromJob ? pipelineRoot(fromJob, jobs) : null;
  const again = firstRun ? ((firstRun.request || {}) as Record<string, unknown>) : null;
  const [runId, setRunId] = useState<string>(() => {
    if (fromJob && readRun(fromJob).canExport && fromJob.kind !== "export" && !firstRun) return fromJob.id;
    const maker = typeof again?.model === "string" ? jobs.find((j) => j.report === again.model && readRun(j).canExport && j.kind !== "export") : undefined;
    return maker?.id ?? "";
  });
  const [modelText, setModelText] = useState(() => (typeof again?.model === "string" && !jobs.some((j) => j.report === again.model) ? again.model : ""));
  const run = runId ? runs.find((j) => j.id === runId) ?? null : null;
  const model = run ? run.report : modelText.trim();

  const compressRecipes = useMemo(
    () => (recipes?.catalog ?? []).filter((c) => c.category === "compress" && Array.isArray(c.stages) && c.stages.length > 0),
    [recipes],
  );
  const fromCatalog = useMemo(
    () => (from && !fromJob ? compressRecipes.find((c) => c.id === from) ?? null : null),
    [from, fromJob, compressRecipes],
  );
  const [start, setStart] = useState<"recipe" | "steps">(() =>
    typeof again?.recipe === "string" || fromCatalog ? "recipe" : "steps",
  );
  const [recipeId, setRecipeId] = useState<string | null>(() =>
    typeof again?.recipe === "string" ? again.recipe : fromCatalog?.id ?? null,
  );
  const appliedFromRef = useRef(Boolean(typeof again?.recipe === "string" || fromCatalog));
  useEffect(() => {
    if (!appliedFromRef.current && fromCatalog && !recipeId) {
      appliedFromRef.current = true;
      setStart("recipe");
      setRecipeId(fromCatalog.id);
    }
  }, [fromCatalog, recipeId]);
  const chosenRecipe = recipeId ? compressRecipes.find((c) => c.id === recipeId) ?? null : null;
  const chosen = (v: unknown): Chosen | null => (typeof v === "string" && v && v !== SAMPLE && !SAMPLE_FILE.test(v) ? { path: v, name: lastPart(v), size: null } : null);
  const [evalFile, setEvalFile] = useState<Chosen | null>(() => chosen(again ? again.eval_data : checkFrom?.data));
  const [calFile, setCalFile] = useState<Chosen | null>(() => chosen(again ? again.data : checkFrom?.calibration_data));
  const canTune = Boolean(run) || calFile !== null;
  // A run that kept a LoRA adapter: merged into the model first, whatever else is chosen.
  const adapter = run?.model_adapter === true;
  const [steps, setSteps] = useState<Step[]>(() => starterSteps(doctor, false, adapter));
  const [touched, setTouched] = useState(false);

  // Until the person changes a step, the steps follow what this computer suits once its report arrives.
  useEffect(() => {
    if (!touched && doctor) setSteps(starterSteps(doctor, canTune, adapter));
  }, [doctor, touched, canTune, adapter]);
  // Once changed, a model of another kind keeps the person's steps, with the merge added or taken away.
  useEffect(() => {
    if (touched) setSteps((now) => withMerge(now, adapter, doctor));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [adapter]);

  // Shrink Again: the steps of the pipeline it starts from, as it ran them.
  useEffect(() => {
    if (!fromJob || !again || typeof again.recipe === "string") return;
    let live = true;
    client.jobDocuments(fromJob.id).then(
      (d) => {
        if (!live || !d.pipeline) return;
        const back = stepsOf(d.pipeline.stages);
        if (back && back.length > 0) {
          setSteps(back);
          setTouched(true);
        }
        const was = d.pipeline.model;
        if (typeof was === "string" && !modelText && !jobs.some((j) => j.report === was)) setModelText(was);
      },
      () => {},
    );
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [client, fromJob?.id]);

  const exportOpts = useKindOptions("export");
  const rotateOpts = useKindOptions("compress-rotate");
  const pruneOpts = useKindOptions("compress-prune");
  const recoverOpts = useKindOptions("compress-recover");
  const draftHeadOpts = useKindOptions("compress-draft-head");
  const evalOpts = useKindOptions("eval");
  const pipelineOpts = useKindOptions("pipeline");
  const optionsFor = (step: Step): TrainOption[] | null => {
    const kind = optionKind(step);
    if (kind === null) return null;
    if (kind === "export") return exportOpts.options;
    if (kind === "compress-rotate") return rotateOpts.options;
    if (kind === "compress-prune") return pruneOpts.options;
    if (kind === "compress-recover") return recoverOpts.options;
    if (kind === "compress-draft-head") return draftHeadOpts.options;
    return evalOpts.options;
  };

  const changeSteps = (next: Step[]) => {
    setTouched(true);
    setSteps(next);
  };
  // Change These Steps: a recipe's own steps, to change one by one (with the merge a run needs).
  const fromRecipe = (stages: { kind: string; config: Record<string, unknown> }[]) => {
    const back = stepsOf(stages);
    if (!back) return;
    changeSteps(withMerge(back, adapter, doctor));
    setStart("steps");
  };
  const addMenu = useMenu();

  // ---------------------------------------------------------------- the request, checked as it runs
  const evalData = evalFile ? evalFile.path : run ? null : SAMPLE;
  const calData = calFile ? calFile.path : null;
  const name = recipeName(run ? `${run.project ?? ""}-${runName(run)}` : model);
  const yaml = useMemo(() => pipelineYaml(name, model, steps), [name, model, steps]);
  const runOverrides: Record<string, unknown> = { model: model || null, data: calData, eval_data: evalData };
  const missing =
    mode !== "make"
      ? null
      : start === "recipe"
        ? recipeId
          ? null
          : "Choose a recipe."
        : !model
          ? "Name the model to shrink, or choose one of your runs."
          : !steps.some((s) => s.kind === "shrink" || s.kind === "draft_head" || s.kind === "recover")
            ? "Add a step that shrinks or speeds up the model."
            : null;
  // The check compares the transformed copy with the full model, so it comes after a shrink,
  // recovery, or draft-head step: the one rule the page keeps itself, since it is what its own
  // step means (the server's check would compare the full model with itself). Every other rule is
  // the server's.
  const checkFirst =
    mode === "make" &&
    start === "steps" &&
    steps.some(
      (s, i) =>
        s.kind === "check" &&
        !steps.slice(0, i).some((p) => p.kind === "shrink" || p.kind === "draft_head" || p.kind === "recover"),
    );
  const localRefusal: RefusalRecord | null = checkFirst
    ? {
        code: "refused",
        message: "",
        facts: { issues: [{ state: "incompatible", code: "check_before_shrink", block: "eval-quantized", message: "", remedy: "" }] },
      }
    : null;
  const checkBody = useMemo(() => {
    if (mode !== "make" || missing || checkFirst) return null;
    if (start === "recipe" && recipeId) return { recipe: recipeId, ...runOverrides };
    return { source_text: yaml, ...runOverrides };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, missing, checkFirst, start, recipeId, yaml, model, calData, evalData]);

  const { check, checking } = usePipelineCheck(checkBody);

  // What a finding offers to change here.
  const fileButton = (id: string) => () => document.getElementById(id)?.click();
  const fixFor = (issue: CompatIssue): { label: string; run: () => void } | null => {
    if (issue.code === "calibration_data_missing") return { label: "Choose Examples to Tune On…", run: fileButton("compress-cal") };
    if (issue.code === "eval_data_missing") return { label: "Choose Examples to Check On…", run: fileButton("compress-eval") };
    if (issue.code === "calibration_eval_overlap") return { label: "Choose Other Examples to Check On…", run: fileButton("compress-eval") };
    if (issue.code === "unmerged_adapter")
      return start === "steps"
        ? { label: "Merge the Adapter First", run: () => changeSteps(withMerge(steps, true, doctor)) }
        : chosenRecipe?.stages && stepsOf(chosenRecipe.stages)
          ? { label: "Change These Steps", run: () => fromRecipe(chosenRecipe.stages!) }
          : null;
    if (start === "steps" && (issue.code.startsWith("ordered_") || issue.code === "order_violation" || issue.code === "artifact_kind_mismatch" || issue.code === "check_before_shrink"))
      return { label: "Put the Steps in Order", run: () => changeSteps([...steps].sort((a, b) => ORDER[a.kind] - ORDER[b.kind])) };
    if (start === "steps" && issue.block === "export-mlx")
      return { label: "Shrink for Ollama or LM Studio Instead", run: () => changeSteps(steps.map((s) => (s.kind === "shrink" ? newStep("shrink", doctor, canTune, "gguf") : s))) };
    return null;
  };

  const refused = Boolean(localRefusal ?? check.refusal);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => setError(null), [usable]);

  // ---------------------------------------------------------------- check a smaller copy
  const copies: CopyChoice[] = useMemo(() => {
    const out: CopyChoice[] = [];
    for (const j of jobs) {
      if (j.status !== "finished" || j.ended !== "completed" || !j.artifact?.path) continue;
      const first = pipelineRoot(j, jobs);
      if (j.kind !== "export" && !first) continue;
      // The full model a copy was made from: a shrink's starting model; for an export, the run it
      // was made from (named by id, or by the model folder it took, as the Export page starts one),
      // or the export whose folder it took.
      const madeFrom = j.kind === "export" ? madeFromJob(j, jobs) : null;
      const root = madeFrom ? pipelineRoot(madeFrom, jobs) : null;
      const startedFrom = (r: JobSummary | null) => (r && typeof r.request?.model === "string" ? r.request.model : null);
      const original = first
        ? startedFrom(first)
        : !madeFrom
          ? null
          : root
            ? startedFrom(root)
            : madeFrom.kind === "export"
              ? madeFrom.artifact?.path ?? null
              : madeFrom.report;
      // Told apart by the run it came from, what it is (an export's way out, as its Export page
      // names it; a shrink's file name) and its size: two exports of one run are both model.gguf.
      const file = lastPart(j.artifact.path);
      const what = j.kind === "export" ? exportLabel(j, []) : /\.gguf$/i.test(file) ? file : null;
      const size = j.artifact.size_bytes != null ? formatBytes(j.artifact.size_bytes) : null;
      out.push({
        id: j.id,
        label: [j.project, runName(madeFrom ?? j), what, size].filter(Boolean).join(" · "),
        path: j.artifact.path,
        original,
      });
    }
    return out;
  }, [jobs]);
  const [copyId, setCopyId] = useState<string>(() => {
    if (checkFrom) return copies.find((c) => c.path === checkFrom.artifact)?.id ?? "";
    return fromJob && (fromJob.kind === "export" || firstRun) && fromJob.artifact?.path ? fromJob.id : "";
  });
  const [copyText, setCopyText] = useState(() =>
    checkFrom && typeof checkFrom.artifact === "string" && !copies.some((c) => c.path === checkFrom.artifact) ? checkFrom.artifact : "",
  );
  const [originalText, setOriginalText] = useState(() => (typeof checkFrom?.against === "string" ? checkFrom.against : ""));
  const chosenCopy = copyId ? copies.find((c) => c.id === copyId) ?? null : null;
  useEffect(() => {
    if (chosenCopy?.original && !originalText) setOriginalText(chosenCopy.original);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [chosenCopy?.id]);
  const copyPath = chosenCopy ? chosenCopy.path : copyText.trim();
  const originalRun = runs.find((r) => r.report === originalText.trim()) ?? null;
  const [checkValues, setCheckValues] = useState<Record<string, unknown>>(() => {
    if (!checkFrom) return {};
    const { kind: _k, project: _p, artifact: _a, against: _o, eval: _e, data: _d, calibration_data: _c, ...rest } = checkFrom;
    void [_k, _p, _a, _o, _e, _d, _c];
    return rest;
  });
  const checkMissing = !copyPath ? "Choose the smaller copy to check." : !originalText.trim() ? "Name the full model it was made from." : null;

  // ---------------------------------------------------------------- start
  const startIt = async () => {
    setBusy(true);
    setError(null);
    try {
      let body: Record<string, unknown>;
      if (mode === "make") {
        const named = project.trim() || (run?.project ?? (model ? modelShort(model) : recipeId?.split("/").pop() ?? "Smaller copy"));
        body = {
          kind: "pipeline",
          project: named,
          ...(start === "recipe" && recipeId ? { recipe: recipeId } : { source_text: yaml }),
          ...listedValues({ model: model || undefined, data: calData ?? undefined, eval_data: evalData ?? undefined }, pipelineOpts.options),
        };
      } else {
        const listed = optionMap(evalOpts.options);
        const evalOpt = listed.get("eval");
        const named = project.trim() || modelShort(originalText.trim()) || "Smaller copy";
        body = {
          kind: "eval",
          project: named,
          artifact: copyPath,
          ...listedValues(
            {
              ...checkValues,
              against: originalText.trim(),
              eval: Array.isArray(evalOpt?.default) ? ["quantized"] : "quantized",
              data: evalFile ? evalFile.path : originalRun ? undefined : SAMPLE,
              calibration_data: calFile?.path,
            },
            evalOpts.options,
          ),
        };
      }
      const created = await client.createJob(body);
      upsertJob(created);
      go({ to: "run", jobId: created.id, stage: "training" });
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };
  // A step whose add-on is not installed would stop the run at that step, after the steps
  // before it: it waits for the install its card offers.
  const recipeSteps = useMemo(() => (chosenRecipe?.stages ? stepsOf(chosenRecipe.stages) : null), [chosenRecipe]);
  const addonMissing =
    mode === "make"
      ? start === "steps"
        ? missingAddon(steps, addons, doctor)
        : chosenRecipe?.stages && chosenRecipe.available !== false
          ? recipeMissingAddon(chosenRecipe.stages, addons, doctor)
          : null
      : null;
  const blockedWhy =
    mode === "make"
      ? missing ||
        (addonMissing
          ? addonMissing.available === false
            ? addonMissing.unavailable_reason
              ? stripPaths(addonMissing.unavailable_reason)
              : `${addonMissing.title} is not available on this computer.`
            : `Install ${addonMissing.title} first.`
          : null) ||
        (checking ? "Checking the steps…" : refused ? "These steps can't run as they are." : null) ||
        (busy ? "Starting…" : null)
      : checkMissing || (busy ? "Starting…" : null);
  usePrimary(mode === "make" ? "Shrink It" : "Check It", () => void startIt(), blockedWhy);

  const sampleWords = "The built-in sample questions";
  const evalFallback = (mode === "make" ? run : originalRun) ? "Its held-back examples" : sampleWords;
  const tuneNeeded = mode === "make" && (start === "steps" ? steps.some(stepTunes) : true);
  const calFallback = run ? "Its training examples" : "None chosen";
  const calAttention = Boolean(check.refusal && ((check.refusal.facts?.issues as CompatIssue[] | undefined) ?? []).some((i) => i.code === "calibration_data_missing"));

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>Shrink a Model</h1>
          <p className="subline">
            {mode === "make"
              ? "Makes a smaller copy of a model that fits the memory it will run in, then checks how close it stays to the full model."
              : "Checks how close a smaller copy you already have stays to the full model it was made from."}
          </p>
        </div>
        <div className="head-actions">
          <div className="seg" role="radiogroup" aria-label="What to do">
            <button type="button" role="radio" aria-checked={mode === "make"} className={mode === "make" ? "is-active" : ""} onClick={() => setMode("make")}>
              Make a Smaller Copy
            </button>
            <button type="button" role="radio" aria-checked={mode === "check"} className={mode === "check" ? "is-active" : ""} onClick={() => setMode("check")}>
              Check One You Have
            </button>
          </div>
        </div>
      </header>

      <div className="group">
        <div className="g-row">
          <label className="g-label" htmlFor="compress-project">
            Project
          </label>
          <input id="compress-project" className="input" maxLength={80} placeholder="Named after the model" value={project} onChange={(e) => setProject(e.target.value)} />
        </div>

        {mode === "make" ? (
          <>
            <div className="g-row">
              <label className="g-label" htmlFor="compress-from">
                Model
              </label>
              <div className="g-field-stack">
                <select id="compress-from" className="select" value={runId} onChange={(e) => setRunId(e.target.value)}>
                  <option value="">A model on Hugging Face or in a folder</option>
                  {runs.length > 0 && (
                    <optgroup label="Your runs">
                      {runs.map((j) => (
                        <option key={j.id} value={j.id}>
                          {j.project ? `${j.project} · ` : ""}
                          {runName(j)}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
                {!run && (
                  <>
                    <input
                      className="input mono"
                      list="compress-models"
                      spellCheck={false}
                      aria-label="Model name or folder"
                      placeholder={start === "recipe" && recipeId ? "Leave empty to use the recipe's model" : "owner/name, or a folder on this computer"}
                      value={modelText}
                      onChange={(e) => setModelText(e.target.value)}
                    />
                    <datalist id="compress-models">
                      {(catalog?.models || []).map((m) => (
                        <option key={m.id} value={m.id} />
                      ))}
                    </datalist>
                  </>
                )}
              </div>
            </div>
            <RowsFile id="compress-eval" label="Check it on" value={evalFile} fallback={evalFallback} onValue={setEvalFile} />
            {tuneNeeded && <RowsFile id="compress-cal" label="Tune it on" value={calFile} fallback={calFallback} onValue={setCalFile} attention={calAttention} />}
          </>
        ) : (
          <>
            <div className="g-row">
              <label className="g-label" htmlFor="check-copy">
                Smaller copy
              </label>
              <div className="g-field-stack">
                <select
                  id="check-copy"
                  className="select"
                  value={copyId}
                  onChange={(e) => {
                    const nextId = e.target.value;
                    setCopyId(nextId);
                    if (nextId) {
                      const nextCopy = copies.find((c) => c.id === nextId) ?? null;
                      setOriginalText(nextCopy?.original ?? "");
                    }
                  }}
                >
                  <option value="">One you name: a folder, a .gguf file or owner/name</option>
                  {copies.length > 0 && (
                    <optgroup label="Made here">
                      {copies.map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.label}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
                {!chosenCopy && (
                  <input className="input mono" spellCheck={false} aria-label="Smaller copy" placeholder="/path/to/model.gguf, a folder, or owner/name" value={copyText} onChange={(e) => setCopyText(e.target.value)} />
                )}
              </div>
            </div>
            <div className="g-row">
              <label className="g-label" htmlFor="check-original">
                Full model
              </label>
              <input
                id="check-original"
                className="input mono"
                list="compress-models"
                spellCheck={false}
                placeholder="owner/name, or a folder: the model it was made from"
                value={originalText}
                onChange={(e) => setOriginalText(e.target.value)}
              />
              <datalist id="compress-models">
                {(catalog?.models || []).map((m) => (
                  <option key={m.id} value={m.id} />
                ))}
              </datalist>
            </div>
            <RowsFile id="compress-eval" label="Check it on" value={evalFile} fallback={evalFallback} onValue={setEvalFile} />
          </>
        )}
      </div>

      {mode === "make" && (
        <>
          <div className="section-head">
            <h2>How to Shrink It</h2>
            <div className="seg seg-sm" role="radiogroup" aria-label="Start from">
              <button type="button" role="radio" aria-checked={start === "steps"} className={start === "steps" ? "is-active" : ""} onClick={() => setStart("steps")}>
                Choose the Steps
              </button>
              <button type="button" role="radio" aria-checked={start === "recipe"} className={start === "recipe" ? "is-active" : ""} onClick={() => setStart("recipe")}>
                Use a Recipe
              </button>
            </div>
          </div>

          {start === "recipe" ? (
            compressRecipes.length === 0 ? (
              <div className="empty-card">This version of Actuator lists no shrinking recipes.</div>
            ) : (
              <>
                <div className="recipe-cards" role="radiogroup" aria-label="Recipes">
                  {compressRecipes.map((c) => {
                    const chosen = recipeId === c.id;
                    const off = c.available === false;
                    return (
                      <button
                        key={c.id}
                        type="button"
                        role="radio"
                        aria-checked={chosen}
                        className={`recipe-card ${chosen ? "is-chosen" : ""} ${off ? "is-off" : ""}`}
                        onClick={() => setRecipeId(c.id)}
                      >
                        <strong>{c.title || c.id}</strong>
                        {/* What it does, step by step, in the words the steps use; the catalog's own description on hover. */}
                        {c.stages && c.stages.length > 0 ? (
                          <ol className="recipe-steps" title={c.description}>
                            {c.stages.map((st, i) => {
                              const detail = stageDetail(st);
                              return (
                                <li key={i}>
                                  <span>{stageTitle(st)}</span>
                                  {detail && <span className="muted"> · {detail}</span>}
                                </li>
                              );
                            })}
                          </ol>
                        ) : (
                          c.description && <span className="muted">{c.description}</span>
                        )}
                        <span className="recipe-meta">
                          {c.model && <span className="mono" title="The model it is written for; name another above">{modelShort(c.model)}</span>}
                          {off && c.hardware_note ? <span className="tone-warn">{c.hardware_note}</span> : c.hardware ? <span className="muted">{c.hardware}</span> : null}
                        </span>
                      </button>
                    );
                  })}
                </div>
                {addonMissing && (
                  <div className="step-note step-addon">
                    {addonMissing.available === false ? (
                      <span>{addonMissing.unavailable_reason ? stripPaths(addonMissing.unavailable_reason) : `${addonMissing.title} is not available on this computer.`}</span>
                    ) : (
                      <>
                        <span>This recipe needs {addonMissing.title}, which is not installed.</span>
                        <button type="button" className="btn btn-sm" onClick={() => requestAddon(addonMissing.name)}>
                          {installLabel(addonMissing)}
                        </button>
                      </>
                    )}
                  </div>
                )}
                {chosenRecipe?.stages && recipeSteps && (
                  <div className="step-add">
                    <button type="button" className="btn btn-sm" onClick={() => fromRecipe(chosenRecipe.stages!)}>
                      Change These Steps
                    </button>
                    <span className="muted">Starts from this recipe's steps, so you can change, add, remove or reorder them.</span>
                  </div>
                )}
              </>
            )
          ) : (
            <>
              <ol className="step-list" aria-label="Steps, in the order they run">
                {steps.map((s, i) => (
                  <StepCard
                    key={s.id}
                    step={s}
                    steps={steps}
                    index={i}
                    count={steps.length}
                    pinnedAbove={i > 0 && steps[i - 1].kind === "merge"}
                    options={optionsFor(s)}
                    canTune={canTune}
                    onChange={(next) => changeSteps(steps.map((x) => (x.id === s.id ? next : x)))}
                    onMove={(by) => {
                      const next = [...steps];
                      const j = i + by;
                      [next[i], next[j]] = [next[j], next[i]];
                      changeSteps(next);
                    }}
                    onRemove={() => changeSteps(steps.filter((x) => x.id !== s.id))}
                  />
                ))}
              </ol>
              <div className="step-add">
                <button type="button" className="btn btn-sm" aria-haspopup="menu" onClick={(e) => addMenu.openUnder(e.currentTarget)}>
                  Add a Step
                  <IconChevronDown size={12} />
                </button>
                <span className="muted">Steps run from top to bottom: change the full-size weights first, then shrink, then check.</span>
              </div>
            </>
          )}

          <section className="panel compress-check" aria-label="Check">
            <CheckResult
              result={localRefusal ? null : check.result}
              refusal={localRefusal ?? check.refusal}
              error={localRefusal ? null : check.error}
              checking={!localRefusal && checking}
              actions={fixFor}
              waiting={
                addonMissing
                  ? addonMissing.available === false
                    ? addonMissing.unavailable_reason
                      ? stripPaths(addonMissing.unavailable_reason)
                      : `${addonMissing.title} is not available on this computer.`
                    : `They run once ${addonMissing.title} is installed.`
                  : undefined
              }
            />
          </section>

          <ShownRecipe yaml={start === "steps" ? yaml : null} body={checkBody} />
        </>
      )}

      {mode === "check" && evalOpts.options && (
        <details className="fold">
          <summary>
            <IconChevronRight size={13} className="fold-caret" />
            More Settings
          </summary>
          <div className="step-settings">
            {evalOpts.options
              .filter((o) => ["runtime", "kv_quant", "context", "cpu_moe", "rollout_tokens", "max_rollout_prompts"].includes(o.name))
              .map((opt) => (
                <div key={opt.name} className="step-setting">
                  <label htmlFor={`check-${opt.name}`} className="step-setting-label">
                    {words(opt.name)}
                  </label>
                  <SettingControl id={`check-${opt.name}`} opt={opt} label={words(opt.name)} value={checkValues[opt.name]} onChange={(v) => setCheckValues((x) => ({ ...x, [opt.name]: v }))} />
                  <div className="g-meta">{stripPaths(opt.help)}</div>
                </div>
              ))}
          </div>
        </details>
      )}

      {mode === "check" && checkMissing && <p className="muted note">{checkMissing}</p>}
      {mode === "make" && missing && <p className="muted note">{missing}</p>}
      {error !== null && <Failure error={error} where="start" />}

      {addMenu.at && (
        <Menu
          label="Add a step"
          at={addMenu.at}
          onClose={addMenu.close}
          items={[
            { label: STEP_WORDS.rotate.title, run: () => changeSteps([...steps, newStep("rotate", doctor, canTune)]) },
            { label: STEP_WORDS.prune.title, run: () => changeSteps([...steps, newStep("prune", doctor, canTune)]) },
            "separator",
            ...(Object.keys(TARGETS) as Target[]).map((t) => ({
              label: `Shrink for ${TARGETS[t].forWords}`,
              detail: targetBlocked(t, doctor) ?? (t === defaultTarget(doctor) ? "Suits this computer" : undefined),
              run: () => changeSteps([...steps, newStep("shrink", doctor, canTune, t)]),
            })),
            "separator",
            { label: STEP_WORDS.recover.title, run: () => changeSteps([...steps, newStep("recover", doctor, canTune)]) },
            { label: STEP_WORDS.draft_head.title, run: () => changeSteps([...steps, newStep("draft_head", doctor, canTune)]) },
            "separator",
            { label: STEP_WORDS.check.title, run: () => changeSteps([...steps, newStep("check", doctor, canTune)]) },
          ]}
        />
      )}
    </div>
  );
}

/** The recipe file the steps make, and the command that runs it, for people who use them. */
function ShownRecipe({ yaml, body }: { yaml: string | null; body: Record<string, unknown> | null }) {
  const { everySetting } = useApp();
  if (!everySetting || !body) return null;
  const flags = ["model", "data", "eval_data"]
    .filter((k) => typeof body[k] === "string" && body[k])
    .map((k) => `--${k.replace(/_/g, "-")} ${JSON.stringify(String(body[k]))}`)
    .join(" ");
  const recipe = typeof body.recipe === "string" ? body.recipe : "pipeline.yaml";
  return (
    <details className="fold">
      <summary>
        <IconChevronRight size={13} className="fold-caret" />
        Recipe File and Command
      </summary>
      {yaml && <pre className="code">{yaml}</pre>}
      <pre className="code code-under">{`actuator run ${recipe} ${flags} --out <folder>`.replace(/\s+/g, " ")}</pre>
      {!yaml && <p className="muted">{showValue(body.recipe)} runs as the catalog writes it.</p>}
    </details>
  );
}

