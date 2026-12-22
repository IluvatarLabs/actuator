// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { Fragment, useState, type Dispatch, type SetStateAction } from "react";
import { compatNotes } from "../../compat";
import { useApp } from "../../context";
import { MOD } from "../../desktop";
import { awaitsModel, draftModel, examplesName, FIT_WORDS, needsMark } from "../../draft";
import { canTrainAgain } from "../../exportHelpers";
import { PHASE_WORDS, readRun, runName } from "../../run";
import { ADVANCED_NAMES, BIND, formatSettingValue, optionForFlag, optionForMachine, optionHelp, optionLabel, optionMap, showValue } from "../../settings";
import { formatBytes, formatGib, lastPart, modelShort, plural, productName, words } from "../../strings";
import type { JobSummary, ModelCatalogEntry, ReadinessItem, RefusalRecord, RemedyItem, SetupDraft, TrainOption, TrainPreviewResponse } from "../../types";
import {
  agentTasksRefusal, cannotTrainHere, CompatibilityNotes, currentCooptMode, hardwareRefused,
  harnessLabel, MODE_WORDS, platformRefused, refusedBeyondReadiness, withMode,
} from "../HarnessSetup";
import { commandLine, type InspectorTab } from "../Inspector";
import { CompatWarning, compatQuiet, compatSentence, Failure, Refusal } from "../Refusal";
import { SettingControl } from "../SettingControl";
import { needsEngine } from "./SetupDataPanel";

const FIT_TONE: Record<string, string> = { fits: "is-good", fits_low_memory: "is-warn", too_big: "is-bad", not_checked: "" };
const DEPTH_WORDS: Record<string, string> = { fast: "Quick try", balanced: "Balanced", best: "Thorough" };
const depthRank = (name: string) => { const i = ["fast", "balanced", "best"].indexOf(name); return i < 0 ? 3 : i; };
const METHOD_WORDS: Record<string, string> = {
  sft: "SFT", dpo: "DPO", grpo: "GRPO", kto: "KTO", orpo: "ORPO", simpo: "SimPO", distill: "Distillation",
  self_distill: "Self-Distillation", "self-distill": "Self-Distillation", reward: "Reward model", embed: "Embeddings",
  rerank: "Reranker", es: "Evolution Strategies (ES)", circuit_breaker: "Circuit breaker", "circuit-breaker": "Circuit breaker",
  decision: "Decision / Classifier", router: "Model Router",
};

export function saidElsewhere(refused: RefusalRecord | null, readiness: ReadinessItem[] | null | undefined, noEngineHere: boolean): boolean {
  if (!refused) return false;
  if (noEngineHere && refused.code === "engine_missing") return true;
  return Boolean(readiness?.some((r) => r.code === refused.code));
}

export function OptionRow({ opt, value, set, id }: { opt: TrainOption; value: unknown; set: (n: string, v: unknown) => void; id: string }) {
  const { doctor, catalog, everySetting } = useApp();
  const shownOpt = optionForMachine(opt, doctor, catalog, value);
  return (
    <div className="g-row">
      <label className="g-label" htmlFor={id}>{optionLabel(opt)}</label>
      <div>
        <SettingControl id={id} opt={shownOpt} value={value} onChange={(v) => set(opt.name, v)} label={optionLabel(opt)} />
        <div className="g-meta">{optionHelp(opt)}{everySetting && <code className="flag">{opt.flag}</code>}</div>
      </div>
    </div>
  );
}

const rewardCount = (value: unknown) => (Array.isArray(value) ? value.map(String) : typeof value === "string" ? value.split(",") : []).filter((n) => n.trim()).length;

export function PerRewardRow({ draft, set }: { draft: SetupDraft; set: (n: string, v: unknown) => void }) {
  const { options, everySetting } = useApp();
  const opt = optionForFlag(options, "--reward-normalization");
  if (!opt || !opt.choices?.some((c) => String(c) === "per_reward") || rewardCount(draft.values[BIND.reward]) < 2) return null;
  const on = draft.values[opt.name] === "per_reward";
  return (
    <div className="g-row">
      <label className="g-label" htmlFor="setup-per-reward">Score each reward separately</label>
      <div>
        <input id="setup-per-reward" type="checkbox" role="switch" className="switch" checked={on} onChange={(e) => set(opt.name, e.target.checked ? "per_reward" : undefined)} />
        <div className="g-meta">Balances each reward on its own before adding them up.{everySetting && <code className="flag">{opt.flag} per_reward</code>}</div>
      </div>
    </div>
  );
}

function modelGroups(models: ModelCatalogEntry[], device: string | null | undefined): [string | null, ModelCatalogEntry[]][] {
  const groups = new Map<string | null, ModelCatalogEntry[]>([[null, []]]);
  for (const m of models) { const needs = needsMark(m, device); groups.set(needs, [...(groups.get(needs) ?? []), m]); }
  return Array.from(groups.entries());
}

export function ModelRow({ draft, set }: { draft: SetupDraft; set: (n: string, v: unknown) => void }) {
  const { catalog, doctor, go, everySetting, options } = useApp();
  const listed = optionMap(options), ggufFileOpt = listed.get(BIND.ggufFile) ?? null;
  const chosen = draftModel(draft, catalog), models = catalog?.models ?? [];
  const [other, setOther] = useState(!(chosen ? models.some((m) => m.id === chosen) : true));
  const entry = models.find((m) => m.id === chosen), mark = needsMark(entry, catalog?.device), fit = doctor?.models?.find((m) => m.id === chosen);
  const recommended = catalog?.default?.id ?? null;
  const finding = chosen === null && awaitsModel({}, options, catalog);
  const chosenIsLocalGguf = typeof draft.values.model === "string" && draft.values.model.trim().toLowerCase().endsWith(".gguf");
  const showGgufFile = ggufFileOpt !== null && !chosenIsLocalGguf && (other || draft.values[BIND.ggufFile] !== undefined || (typeof chosen === "string" && /-gguf\b/i.test(chosen)));

  return (
    <>
      <div className="g-row is-model">
        <label className="g-label" htmlFor="setup-model">Starting model</label>
        <div className="g-field">
          {other || models.length === 0 ? (
            <input id="setup-model" className="input mono" placeholder="owner/name, local folder, or .gguf file" spellCheck={false} value={typeof draft.values.model === "string" ? draft.values.model : ""} onChange={(e) => set(BIND.model, e.target.value.trim() ? e.target.value : undefined)} />
          ) : (
            <select id="setup-model" className="select" value={chosen ?? ""} onChange={(e) => e.target.value === "__other" ? (setOther(true), set(BIND.model, undefined)) : set(BIND.model, e.target.value)}>
              {chosen === null && <option value="" disabled>{finding ? "Finding the best model for this computer…" : "Choose a starting model"}</option>}
              {modelGroups(models, catalog?.device).map(([needs, group]) => {
                const opts = group.map((m) => <option key={m.id} value={m.id}>{(m.name || modelShort(m.id)) + (m.size_label ? ` · ${m.size_label}` : "") + (m.id === recommended ? " (recommended here)" : "")}</option>);
                return needs ? <optgroup key={needs} label={needs}>{opts}</optgroup> : opts;
              })}
              <option value="__other">Another Model…</option>
            </select>
          )}
          <div className="g-meta" title={chosen === recommended && catalog?.default?.reason ? catalog.default.reason : undefined}>
            {[chosen, fit ? FIT_WORDS[fit.fit] ?? words(fit.fit) : null, fit ? (fit.downloaded ? "Downloaded" : "Downloads when training starts") : null].filter(Boolean).map((part, i, all) => (
              <Fragment key={i}><span className="nowrap">{i < all.length - 1 ? `${part} ·` : part}</span>{i < all.length - 1 && " "}</Fragment>
            ))}
            {entry?.gated && <span className="tone-warn"> · <span className="nowrap">Needs access on Hugging Face</span></span>}
            {mark && <span className="tone-warn"> · <span className="nowrap">{mark}</span></span>}
            {everySetting && <code className="flag">--model</code>}
          </div>
        </div>
        <div className="g-actions">
          {other && models.length > 0 && <button type="button" className="btn btn-sm" onClick={() => setOther(false)}>From the List</button>}
          <button type="button" className="btn btn-sm" onClick={() => go({ to: "library", page: "models" })}>Browse…</button>
        </div>
      </div>
      {showGgufFile && ggufFileOpt && (
        <div className="g-row">
          <label className="g-label" htmlFor="setup-gguf-file">GGUF file</label>
          <div>
            <input id="setup-gguf-file" className="input mono" placeholder="Optional: e.g. Q4_K_M/model-00001-of-00002.gguf" spellCheck={false} value={typeof draft.values[BIND.ggufFile] === "string" ? String(draft.values[BIND.ggufFile]) : ""} onChange={(e) => set(BIND.ggufFile, e.target.value.trim() ? e.target.value.trim() : undefined)} />
            <div className="g-meta">{optionHelp(ggufFileOpt)}{everySetting && <code className="flag">{ggufFileOpt.flag}</code>}</div>
          </div>
        </div>
      )}
    </>
  );
}

export function DepthRow({ draft, setDraft, preview }: { draft: SetupDraft; setDraft: Dispatch<SetStateAction<SetupDraft>>; preview: TrainPreviewResponse | null }) {
  const { options, recipes } = useApp();
  const lengths = (recipes?.recipes || []).filter((r) => r.length).map((r) => ({ recipe: r, opt: optionForFlag(options, `--${r.name}`) })).filter((x): x is { recipe: typeof x.recipe; opt: TrainOption } => x.opt !== null).sort((a, b) => depthRank(a.recipe.name) - depthRank(b.recipe.name));
  if (!lengths.length) return null;
  const picked = lengths.find((x) => draft.values[x.opt.name] === true) ?? lengths.find((x) => x.recipe.name === recipes?.default) ?? null;
  const pick = (name: string) => setDraft((d) => { const values = { ...d.values }; for (const x of lengths) delete values[x.opt.name]; if (name !== recipes?.default) { const hit = lengths.find((x) => x.opt.name === name); if (hit) values[hit.opt.name] = true; } return { ...d, values }; });
  const steps = preview?.plan?.steps;
  return (
    <div className="g-row">
      <span className="g-label">Training length</span>
      <div>
        <div className="seg" role="radiogroup" aria-label="Training length">
          {lengths.map((x) => <button key={x.opt.name} type="button" role="radio" aria-checked={picked?.opt.name === x.opt.name} className={picked?.opt.name === x.opt.name ? "is-active" : ""} title={x.recipe.about || undefined} onClick={() => pick(x.opt.name)}>{DEPTH_WORDS[x.recipe.name] ?? words(x.recipe.name)}</button>)}
        </div>
        {typeof steps === "number" && <div className="g-meta">{plural(steps, "step")} planned</div>}
      </div>
    </div>
  );
}

const canarySuitesOf = (v: unknown) => v === true ? ["general"] : typeof v === "string" ? [...new Set(v.split(",").map((s) => s.trim().toLowerCase()).filter(Boolean))] : [];
const toggleCanarySuite = (cur: unknown, suite: string, on: boolean) => { const s = canarySuitesOf(cur).filter((x) => x !== suite); if (on) s.push(suite); return s.length ? s.join(",") : undefined; };

export function AdvancedGrid({ draft, set, preview, onAll }: { draft: SetupDraft; set: (n: string, v: unknown) => void; preview: TrainPreviewResponse | null; onAll: () => void }) {
  const { options, doctor, catalog, everySetting } = useApp();
  const listed = optionMap(options);
  const quantOpt = listed.get(BIND.quantization), full = listed.get(BIND.fullFinetuning), low = optionForFlag(options, "--low-memory"), gpus = listed.get(BIND.gpus);
  const quant4 = preview?.plan?.quant_4bit ?? null;
  const adaptation = draft.values[BIND.fullFinetuning] === true ? "full" : quantOpt && draft.values[quantOpt.name] !== undefined ? "4bit" : "lora";
  const fields = ADVANCED_NAMES.map((n) => listed.get(n)).filter((o): o is TrainOption => Boolean(o));
  const safetyCanaryOpt = listed.get("safety_canary") ?? null, scienceCanaryOpt = listed.get("science_canary") ?? null, canaryOpt = listed.get("canary") ?? null;
  const canarySupportsScience = Boolean(canaryOpt && canaryOpt.type !== "switch" && (!canaryOpt.choices || canaryOpt.choices.includes("science")));
  const preserveSafetyOpt = listed.get("preserve_safety") ?? null, fp8Opt = listed.get(BIND.fp8Training) ?? null;
  const qatSchemeOpt = listed.get(BIND.qatScheme) ?? null, qatWarmupOpt = listed.get(BIND.qatWarmupSteps) ?? null;
  const offloadOpt = listed.get(BIND.offloadLayers) ?? null, engramOpt = listed.get(BIND.engramOffload) ?? null;
  const gpuCount = doctor?.gpus?.length ?? 0, onNvidia = doctor?.device === "cuda" || gpuCount > 0;
  const hasQat = Boolean(draft.values[BIND.qatScheme]);
  const rawOff = offloadOpt ? draft.values[offloadOpt.name] : undefined;
  const offMode = rawOff === undefined || rawOff === "none" || rawOff === "off" || rawOff === false ? "none" : rawOff === "auto" ? "auto" : "custom";

  return (
    <div className="adv-grid">
      {(full || (quantOpt && quant4)) && (
        <label className="adv-field"><span>What trains</span>
          <select className="select" value={adaptation} onChange={(e) => { if (full) set(full.name, e.target.value === "full" ? true : undefined); if (quantOpt) set(quantOpt.name, e.target.value === "4bit" && quant4 ? quant4 : undefined); }}>
            <option value="lora">An adapter (LoRA)</option>{quantOpt && quant4 && <option value="4bit">An adapter on a 4-bit model ({quant4})</option>}{full && <option value="full">Every weight</option>}
          </select>
          {everySetting && <code className="flag">{[full?.flag, quantOpt?.flag].filter(Boolean).join(" ")}</code>}
        </label>
      )}
      {low && (
        <label className="adv-field"><span>Low memory</span>
          <input type="checkbox" role="switch" className="switch" checked={draft.values[low.name] === true} onChange={(e) => { set(low.name, e.target.checked ? true : undefined); if (quantOpt && quant4) set(quantOpt.name, e.target.checked ? quant4 : undefined); }} />
          {everySetting && <code className="flag">{low.flag}</code>}
        </label>
      )}
      {gpus && gpuCount > 1 && <label className="adv-field"><span>Graphics cards to use</span><SettingControl opt={gpus} value={draft.values[gpus.name]} onChange={(v) => set(gpus.name, v)} label="Graphics cards to use" />{everySetting && <code className="flag">{gpus.flag}</code>}</label>}
      {fields.map((o) => {
        const shownOpt = optionForMachine(o, doctor, catalog, draft.values[o.name]);
        const mlxBlocksAgem = o.name === "agem" && draft.values[BIND.engine] === "mlx" && draft.values[o.name] !== true;
        return (
          <label key={o.name} className="adv-field" title={mlxBlocksAgem ? "Not available with the Mac (MLX) engine." : optionHelp(o)}>
            <span>{optionLabel(o)}</span>
            <SettingControl opt={shownOpt} value={draft.values[o.name]} onChange={(v) => set(o.name, v)} label={optionLabel(o)} disabled={mlxBlocksAgem} />
            {everySetting && <code className="flag">{o.flag}</code>}
          </label>
        );
      })}
      {safetyCanaryOpt && <label className="adv-field" title={optionHelp(safetyCanaryOpt)}><span>Safety &amp; Over-Refusal Audit</span><input type="checkbox" role="switch" className="switch" checked={draft.values[safetyCanaryOpt.name] === true} onChange={(e) => set(safetyCanaryOpt.name, e.target.checked ? true : undefined)} />{everySetting && <code className="flag">{safetyCanaryOpt.flag}</code>}</label>}
      {(scienceCanaryOpt || canarySupportsScience) && (
        <label className="adv-field" title={optionHelp(scienceCanaryOpt ?? canaryOpt!)}><span>Scientific Retention Check</span>
          <input type="checkbox" role="switch" className="switch" checked={scienceCanaryOpt ? draft.values[scienceCanaryOpt.name] === true : canarySuitesOf(draft.values[canaryOpt!.name]).includes("science")} onChange={(e) => scienceCanaryOpt ? set(scienceCanaryOpt.name, e.target.checked ? true : undefined) : set(canaryOpt!.name, toggleCanarySuite(draft.values[canaryOpt!.name], "science", e.target.checked))} />
          {everySetting && <code className="flag">{(scienceCanaryOpt ?? canaryOpt!).flag}</code>}
        </label>
      )}
      {preserveSafetyOpt && <label className="adv-field" title={optionHelp(preserveSafetyOpt)}><span>Preserve Safety Guardrails</span><input type="checkbox" role="switch" className="switch" checked={draft.values[preserveSafetyOpt.name] === true} onChange={(e) => set(preserveSafetyOpt.name, e.target.checked ? true : undefined)} />{everySetting && <code className="flag">{preserveSafetyOpt.flag}</code>}</label>}
      {offloadOpt && (onNvidia || rawOff !== undefined) && (
        <label className="adv-field" title={optionHelp(offloadOpt)}><span>Layer Offloading</span>
          <select className="select" aria-label="Layer Offloading" value={offMode} onChange={(e) => set(offloadOpt.name, e.target.value === "none" ? undefined : e.target.value === "auto" ? "auto" : typeof rawOff === "number" && rawOff > 0 ? rawOff : 8)}>
            <option value="none">Off (default)</option><option value="auto">Auto (VRAM → RAM → SSD)</option><option value="custom">Custom layer count…</option>
          </select>
          {offMode === "custom" && <input type="number" min={1} step={1} className="input is-number" aria-label="Number of offloaded layers" placeholder="e.g. 16" value={String(rawOff ?? "")} onChange={(e) => { const n = Number(e.target.value); if (!e.target.value.trim()) set(offloadOpt.name, undefined); else if (Number.isInteger(n) && n > 0) set(offloadOpt.name, n); }} />}
          {everySetting && <code className="flag">{offloadOpt.flag}</code>}
        </label>
      )}
      {engramOpt && (onNvidia || draft.values[engramOpt.name] !== undefined) && (
        <label className="adv-field" title={optionHelp(engramOpt)}><span>Engram / PLE Tables</span>
          <select className="select" aria-label="Engram / PLE Tables" value={typeof draft.values[engramOpt.name] === "string" ? String(draft.values[engramOpt.name]) : ""} onChange={(e) => set(engramOpt.name, e.target.value || undefined)}>
            <option value="">Default</option><option value="auto">Auto (GPU → RAM → SSD)</option><option value="gpu">GPU VRAM</option><option value="ram">Host RAM</option><option value="ssd">SSD mmap</option><option value="none">Off</option>
          </select>
          {everySetting && <code className="flag">{engramOpt.flag}</code>}
        </label>
      )}
      {fp8Opt && ((onNvidia && adaptation !== "4bit") || draft.values[fp8Opt.name] !== undefined) && (
        <label className="adv-field" title={optionHelp(fp8Opt)}><span>FP8 Training</span>
          <select className="select" aria-label="FP8 Training" value={typeof draft.values[fp8Opt.name] === "string" ? String(draft.values[fp8Opt.name]) : ""} onChange={(e) => set(fp8Opt.name, e.target.value || undefined)}>
            <option value="">Off (default)</option>
            {(fp8Opt.choices?.length ? fp8Opt.choices.map(String) : ["tensorwise", "rowwise"]).map((c) => <option key={c} value={c}>{c === "tensorwise" ? "Tensorwise (fastest)" : c === "rowwise" ? "Rowwise (higher accuracy)" : words(c)}</option>)}
          </select>
          {everySetting && <code className="flag">{fp8Opt.flag}</code>}
        </label>
      )}
      {qatSchemeOpt && qatWarmupOpt && ((onNvidia && adaptation !== "4bit") || hasQat) && (
        <label className="adv-field" title={optionHelp(qatSchemeOpt)}><span>Quantization-Aware Training</span>
          <select className="select" aria-label="Quantization-Aware Training" value={typeof draft.values[qatSchemeOpt.name] === "string" ? String(draft.values[qatSchemeOpt.name]) : ""} onChange={(e) => { const next = e.target.value || undefined; set(qatSchemeOpt.name, next); if (!next) set(qatWarmupOpt.name, undefined); }}>
            <option value="">Off (default)</option>
            {["nvfp4", "mxfp4", "mxfp8", "ste-1.58", "ste-2bit", "fp8-fp8", "int4", "int8"].map((s) => <option key={s} value={s}>{s.toUpperCase()}</option>)}
          </select>
          {everySetting && <code className="flag">{qatSchemeOpt.flag}</code>}
        </label>
      )}
      {qatWarmupOpt && ((onNvidia && hasQat) || draft.values[qatWarmupOpt.name] !== undefined) && (
        <label className="adv-field" title={optionHelp(qatWarmupOpt)}><span>QAT Warmup Steps</span><SettingControl opt={qatWarmupOpt} value={draft.values[qatWarmupOpt.name]} onChange={(v) => set(qatWarmupOpt.name, v)} label="QAT Warmup Steps" placeholder="0" />{everySetting && <code className="flag">{qatWarmupOpt.flag}</code>}</label>
      )}
      <div className="adv-more"><button type="button" className="link" onClick={onAll}>Every Setting…</button></div>
    </div>
  );
}

export interface RunPreviewProps {
  draft: SetupDraft;
  setDraft: Dispatch<SetStateAction<SetupDraft>>;
  preview: TrainPreviewResponse | null;
  previewError: string | null;
  previewLoading: boolean;
  submitting: boolean;
  submitError: unknown;
  onOpenInspector: (tab: InspectorTab) => void;
  engineSaid: boolean;
  label: string;
  run: () => void;
  blocked: string | null;
  onRemedy: (r: RemedyItem) => (() => void) | null;
}

export function RunPreview(props: RunPreviewProps) {
  const { preview, previewError, previewLoading, draft, setDraft } = props;
  const { catalog, doctor, everySetting, options } = useApp();
  const plan = preview?.plan ?? null, refused = preview?.refused ?? null, compat = preview?.compatibility ?? null;
  const harnessSrc = draft.source?.type === "harness" ? draft.source : null;
  const mode = harnessSrc ? currentCooptMode(draft.values) : null;
  const readiness = harnessSrc ? preview?.readiness ?? null : null;
  const notHere = Boolean(harnessSrc) && (Boolean(agentTasksRefusal(doctor)) || platformRefused(readiness));
  const needsSetup = !notHere && Boolean(readiness && readiness.length > 0);
  const noEngineHere = mode === "harness_only" || notHere || (Boolean(harnessSrc) && (cannotTrainHere(draft.values, doctor) || hardwareRefused(compat)));
  const harnessActive = Boolean(harnessSrc || draft.values[BIND.harness] || draft.values[BIND.coopt] || draft.values[BIND.harnessOpt] || draft.values[BIND.guard] || draft.values[BIND.efficiencyShaping] || draft.values[BIND.reflectionModel]);
  const plannedStages = Array.isArray(plan?.pipeline_steps) ? plan.pipeline_steps.filter((s): s is string => typeof s === "string" && s.trim().length > 0) : [];
  const shownRefusal = refused && !(props.engineSaid && needsEngine(refused)) && !(harnessSrc && saidElsewhere(refused, readiness, noEngineHere)) ? refused : null;
  const reflection = typeof draft.values[BIND.reflectionModel] === "string" ? String(draft.values[BIND.reflectionModel]) : "";
  const fit = preview?.estimate?.fit ?? null, judged = fit && fit.fit !== "not_checked" ? fit : null;
  const fitPeak = fit?.peak_gib ?? null, peak = fitPeak ?? preview?.estimate?.peak_gib ?? null, memory = fitPeak !== null ? fit?.memory_gib ?? null : null;
  const hostRam = preview?.estimate?.host_ram_bytes ?? 0, ssdMmap = preview?.estimate?.ssd_mmap_bytes ?? 0, resL = preview?.estimate?.resident_layers ?? 0, offL = preview?.estimate?.offloaded_layers ?? 0;
  const offloadVal = draft.values[BIND.offloadLayers], offloadOn = offloadVal !== undefined && offloadVal !== "none" && offloadVal !== "off" && offloadVal !== false;
  const onNvidia = doctor?.device === "cuda" || (doctor?.gpus?.length ?? 0) > 0;
  const refusalOffersOffload = Boolean(shownRefusal?.remedies?.some((r) => r.set && ("training.offload_layers" in r.set || BIND.offloadLayers in r.set)));
  const quickOffload = judged && (judged.fit === "too_big" || judged.fit === "fits_low_memory") && !offloadOn && !refusalOffersOffload && onNvidia ? props.onRemedy({ set: { [BIND.offloadLayers]: "auto" } }) : null;
  const peakLabel = fitPeak !== null && fit?.basis === "measured" ? "Measured peak memory" : fitPeak !== null && fit?.basis === "estimated" ? "Estimated peak memory" : "Peak memory";
  const reason = fit?.reason?.trim() ? fit.reason.trim()[0].toUpperCase() + fit.reason.trim().slice(1) : null;
  const tone = judged ? FIT_TONE[judged.fit] : "";
  const catalogPeak = catalog?.models.find((m) => m.id === draftModel(draft, catalog))?.peak_memory_gib ?? null;
  const changed = Object.keys(draft.values).filter((n) => optionMap(options).has(n)).length;
  const verdict = draft.values[BIND.noEval] === true ? "None" : draft.values[BIND.strict] === true ? "Judged on the saved file" : "Automatic";
  const method = preview?.settings?.find((s) => /(^|\.)method$/.test(s.key))?.value ?? preview?.settings?.find((s) => s.key === "transform.kind")?.value;
  const methodLabel = typeof method === "string" ? (METHOD_WORDS[method] ?? words(method)) : method !== undefined ? showValue(method) : null;
  const pendingPreview = Boolean(preview && !preview.plan && !preview.recipe && !preview.refused && preview.command);
  const findings = (preview?.compatibility?.findings ?? []).filter((f) => !f.blocking && !f.blocks_run && f.state !== "compatible" && f.level !== "compatible");
  const weigh = harnessSrc ? [] : findings.filter((f) => !compatQuiet(f) && compatSentence(f));
  const notes = [...(plan?.notes ?? []), ...(harnessSrc ? [] : [...compatNotes(preview?.compatibility), ...findings.filter(compatQuiet).map(compatSentence)])].filter((n, i, all) => n && all.indexOf(n) === i);

  return (
    <aside className="run-preview" aria-label="Run preview">
      <div className="rp-head">
        <span className="rp-title">Run Preview</span>
        {notHere ? <span className="pill-status is-bad">Not on this computer</span>
          : shownRefusal ? <span className="pill-status is-bad">Won't start</span>
          : compat && refusedBeyondReadiness(compat, readiness) ? <span className="pill-status is-bad">{hardwareRefused(compat) ? "Not on this computer" : "Won't start"}</span>
          : needsSetup ? <span className="pill-status is-warn">Needs setup</span>
          : compat && ((compat.counts?.degraded ?? 0) > 0 || (compat.counts?.ordered ?? 0) > 0) ? <span className="pill-status is-warn">Check setup</span>
          : judged ? <span className={`pill-status ${tone}`} title={judged.reason}>{FIT_WORDS[judged.fit]}</span>
          : compat && compat.ok && harnessActive ? <span className="pill-status is-good">Compatible</span>
          : previewLoading || pendingPreview ? <span className="pill-status">Checking…</span> : null}
      </div>

      {mode === "harness_only" ? null : peak !== null ? (
        <div className="rp-memory">
          <div className="rp-line"><span>{peakLabel}</span><strong>{memory ? `${formatGib(peak)} of ${formatGib(memory)}` : formatGib(peak)}</strong></div>
          {memory ? <div className={`meter ${tone}`}><span style={{ width: `${Math.min(100, (peak / memory) * 100)}%` }} /></div> : null}
          {(hostRam > 0 || ssdMmap > 0 || offL > 0) && (
            <>
              {(resL > 0 || offL > 0) && <div className="rp-line"><span>Layers</span><strong>{resL} VRAM · {offL} streamed</strong></div>}
              {hostRam > 0 && <div className="rp-line"><span>Host RAM (Tier 2)</span><strong>{formatBytes(hostRam)}</strong></div>}
              {ssdMmap > 0 && <div className="rp-line"><span>SSD stream / mmap (Tier 3)</span><strong>{formatBytes(ssdMmap)}</strong></div>}
            </>
          )}
          {reason && <p className="rp-reason">{reason}</p>}
          {quickOffload && <div className="refusal-actions"><button type="button" className="btn btn-sm" onClick={quickOffload}>Enable Auto Layer Offloading</button></div>}
        </div>
      ) : catalogPeak !== null ? (
        <div className="rp-line"><span>Peak memory (catalog)</span><strong>{formatGib(catalogPeak)}</strong></div>
      ) : reason ? <p className="rp-reason">{reason}</p> : null}

      <dl className="kv">
        {plan?.engine && plan.engine !== "pipeline" && <div className="kv-row"><dt>Engine</dt><dd>{productName(plan.engine)}{plan.engine_installed === false ? " (not installed)" : ""}</dd></div>}
        {harnessSrc && mode && (
          <>
            <div className="kv-row"><dt>Tasks</dt><dd className="truncate" title={harnessSrc.taskSource}>{harnessSrc.taskSource.trim() ? examplesName(harnessSrc.taskSource.trim(), lastPart(harnessSrc.taskSource.trim())) : "Not named yet"}</dd></div>
            <div className="kv-row"><dt>Agent</dt><dd>{harnessLabel(harnessSrc.harness)}</dd></div>
            <div className="kv-row"><dt>Improves</dt><dd>{MODE_WORDS[mode].well}</dd></div>
            {mode !== "model_only" && <div className="kv-row"><dt>Reflection</dt><dd className="truncate" title={reflection}>{reflection || "Not named yet"}</dd></div>}
          </>
        )}
        {plannedStages.length > 0 && <div className="kv-row is-stacked"><dt>Steps</dt><dd><ol className="rp-steps">{plannedStages.map((st, i) => <li key={`${st}-${i}`}>{PHASE_WORDS[st] ?? words(st)}</li>)}</ol></dd></div>}
        {methodLabel !== null && <div className="kv-row"><dt>Method</dt><dd>{methodLabel}</dd></div>}
        {plan && plan.engine_installed !== false && (typeof plan.steps === "number" || !plannedStages.length) && <div className="kv-row"><dt>Planned length</dt><dd>{typeof plan.steps === "number" ? plural(plan.steps, "step") : "Not known before it starts"}</dd></div>}
        {preview?.split && <div className="kv-row"><dt>Examples</dt><dd>{[preview.split.train !== undefined ? `${preview.split.train} to train on` : null, preview.split.unseen !== undefined ? `${preview.split.unseen} held back` : null].filter(Boolean).join(", ")}</dd></div>}
        <div className="kv-row"><dt>Verdict</dt><dd>{harnessSrc ? "On held-back tasks" : verdict}</dd></div>
        <div className="kv-row"><dt>Settings</dt><dd><button type="button" className="link" onClick={() => props.onOpenInspector("settings")}>{changed ? `${changed} changed` : "Defaults"}</button></dd></div>
      </dl>

      {notes.length > 0 && <ul className="rp-notes">{notes.map((n) => <li key={n}>{n}</li>)}</ul>}
      {weigh.map((f, i) => <CompatWarning key={f.rule_id ? `${f.rule_id}:${f.block_a ?? ""}:${f.block_b ?? ""}` : `${f.code ?? i}`} finding={f} act={props.onRemedy} />)}
      {harnessSrc && compat && <CompatibilityNotes report={compat} skip={new Set((readiness ?? []).map((r) => r.code))} onImproveHarness={() => setDraft((d) => ({ ...d, values: withMode(d.values, "harness_only") }))} />}
      {shownRefusal && <Refusal record={shownRefusal} where="start" act={props.onRemedy} />}
      {previewError && <div className="banner banner-bad" role="alert">{previewError}</div>}
      {props.submitError !== null && props.submitError !== undefined && <Failure error={props.submitError} where="start" act={props.onRemedy} />}

      <button type="button" className="rp-start" disabled={Boolean(props.blocked)} onClick={props.run}>
        {props.submitting ? "Starting…" : props.label}{!props.blocked && <kbd>{MOD}↵</kbd>}
      </button>
      {props.blocked && !shownRefusal && !previewError && <p className="rp-why">{props.blocked}</p>}
      {everySetting && preview?.command && <pre className="code code-under">{preview.command}</pre>}
      <div className="rp-links">
        <button type="button" className="link" onClick={() => props.onOpenInspector("recipe")}>Recipe and Command</button>
        <button type="button" className="link" onClick={() => props.onOpenInspector("settings")}>Every Setting</button>
      </div>
    </aside>
  );
}

export function RunPlan({ job }: { job: JobSummary }) {
  const { options, everySetting, jobs, trainAgain } = useApp();
  const listed = optionMap(options);
  const req = (job.request || {}) as Record<string, unknown>;
  const reading = readRun(job);
  const entries = Object.entries(req).filter(([k, v]) => v != null && !["kind", "project", "source_text", "source_path", "source_name", "source_hub", "again_from"].includes(k));
  const source = typeof req.source_hub === "string" ? examplesName(req.source_hub) : (req.source_name as string) || job.source;
  const sourceLabel = job.kind === "convert" ? "Model" : typeof req.source_hub === "string" && req.source_hub.startsWith("env:") ? "Built-in environment" : typeof req.source_hub === "string" && (req.source_hub.startsWith("vf:") || req.source_hub.startsWith("harbor:")) ? "Environment" : "Examples";
  return (
    <div className="view">
      <header className="view-head">
        <div><h1>{job.project} — {runName(job)}</h1><p className="subline">How this run was set up.{reading.phase === "ended" ? " Train Again starts a new run from it." : ""}</p></div>
        {canTrainAgain(job, jobs) && reading.phase === "ended" && <button type="button" className="btn" onClick={() => trainAgain(job)}>Train Again</button>}
      </header>
      <div className="group">
        <div className="g-row"><span className="g-label">{sourceLabel}</span><span className="g-val truncate">{source}</span></div>
        {entries.map(([k, v]) => { const opt = listed.get(k); return <div key={k} className="g-row"><span className="g-label">{opt ? optionLabel(opt) : words(k)}</span><span className="g-val">{formatSettingValue(k, v, opt)}{everySetting && opt && <code className="flag">{opt.flag}</code>}</span></div>; })}
      </div>
      {everySetting && job.command?.length > 0 && <pre className="code code-under">{commandLine(job.command)}</pre>}
    </div>
  );
}
