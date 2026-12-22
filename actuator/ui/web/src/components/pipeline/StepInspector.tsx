// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useState } from "react";
import { IconChevronRight, IconPlus, IconX } from "../Icons";
import type { PipelineBlockMeta, PipelineDocument, PipelineFieldDescriptor, PipelineStepDraft } from "../../types";

interface StepInspectorProps {
  doc: PipelineDocument | null;
  step: PipelineStepDraft | null;
  block: PipelineBlockMeta | undefined;
  allSteps: PipelineStepDraft[];
  blockByKind: Map<string, PipelineBlockMeta>;
  busy: boolean;
  onUpdateStep: (id: string, next: PipelineStepDraft) => void;
  onRenameStep: (oldId: string, newId: string) => Promise<boolean>;
  onUpdateTopLevel: (fields: Record<string, unknown>) => void;
}

function getAtPath(obj: Record<string, unknown> | null | undefined, path: string): unknown {
  let cur: unknown = obj;
  for (const seg of path.split(".")) {
    if (!cur || typeof cur !== "object") return undefined;
    cur = (cur as Record<string, unknown>)[seg];
  }
  return cur;
}

function setAtPath(obj: Record<string, unknown> | null | undefined, path: string, val: unknown): Record<string, unknown> {
  const root = JSON.parse(JSON.stringify(obj ?? {})) as Record<string, unknown>;
  const parts = path.split(".");
  let cur: Record<string, unknown> = root;
  for (let i = 0; i < parts.length - 1; i++) {
    const k = parts[i];
    if (!cur[k] || typeof cur[k] !== "object" || Array.isArray(cur[k])) cur[k] = {};
    cur = cur[k] as Record<string, unknown>;
  }
  const leaf = parts[parts.length - 1];
  if (val === undefined || val === "") delete cur[leaf];
  else cur[leaf] = val;
  return root;
}

function FieldInput({
  field,
  value,
  disabled,
  onCommit,
}: {
  field: PipelineFieldDescriptor;
  value: unknown;
  disabled: boolean;
  onCommit: (next: unknown) => void;
}) {
  const display =
    value === undefined || value === null
      ? ""
      : field.type === "string_list" && Array.isArray(value)
        ? value.join(", ")
        : field.type === "json" && typeof value === "object"
          ? JSON.stringify(value)
          : String(value);
  const [text, setText] = useState(display);
  useEffect(() => setText(display), [display]);

  if (field.type === "boolean") {
    return (
      <input
        type="checkbox"
        role="switch"
        className="switch"
        checked={Boolean(value ?? field.default ?? false)}
        disabled={disabled}
        onChange={(e) => onCommit(e.target.checked)}
      />
    );
  }
  if (field.type === "select" && field.choices?.length) {
    const cur = value === undefined || value === null ? "" : String(value);
    const opts = field.choices.includes(cur) || !cur ? field.choices : [cur, ...field.choices];
    return (
      <select className="select input-sm" value={cur} disabled={disabled} onChange={(e) => onCommit(e.target.value || undefined)}>
        {!opts.includes("") && <option value="">Default</option>}
        {opts.map((c) => (
          <option key={c || "__empty"} value={c}>{c || "Default"}</option>
        ))}
      </select>
    );
  }
  const commit = (raw: string) => {
    const t = raw.trim();
    if (!t) { onCommit(undefined); return; }
    if (field.type === "integer" || field.type === "number") {
      const n = Number(t);
      if (Number.isFinite(n)) onCommit(field.type === "integer" ? Math.trunc(n) : n);
      else if (field.name === "target_vram" && /^\d+(\.\d+)?\s*(GB|GiB|MB|MiB)$/i.test(t)) onCommit(t);
      return;
    }
    if (field.type === "string_list") {
      onCommit(t.split(",").map((s) => s.trim()).filter(Boolean));
      return;
    }
    if (field.type === "json") {
      try { onCommit(JSON.parse(t)); } catch { /* wait for valid JSON */ }
      return;
    }
    onCommit(t);
  };
  return (
    <input
      className={`input input-sm ${field.type === "integer" || field.type === "number" ? "is-number" : "mono"}`}
      placeholder={field.placeholder || (field.default != null ? String(field.default) : "")}
      value={text}
      disabled={disabled}
      onChange={(e) => setText(e.target.value)}
      onBlur={(e) => { if (e.currentTarget.value !== display) commit(e.currentTarget.value); }}
      onKeyDown={(e) => { if (e.key === "Enter") { e.preventDefault(); commit(e.currentTarget.value); } }}
    />
  );
}

export function StepInspector({
  doc, step, block, allSteps, blockByKind, busy, onUpdateStep, onRenameStep, onUpdateTopLevel,
}: StepInspectorProps) {
  const [draftId, setDraftId] = useState(step?.id ?? "");
  const [modelText, setModelText] = useState(doc?.model ?? "");
  const [costText, setCostText] = useState(doc?.budget?.max_cost_usd != null ? String(doc.budget.max_cost_usd) : "");
  const [deliverText, setDeliverText] = useState(typeof doc?.deliver === "string" ? doc.deliver : "");
  const [aclText, setAclText] = useState(doc?.acl_scope ?? "");
  const [harnessText, setHarnessText] = useState(doc?.harness ?? "");
  const [newInKey, setNewInKey] = useState("");
  const [newInVal, setNewInVal] = useState("");

  useEffect(() => setDraftId(step?.id ?? ""), [step?.id]);
  useEffect(() => setModelText(doc?.model ?? ""), [doc?.model]);
  useEffect(() => setCostText(doc?.budget?.max_cost_usd != null ? String(doc.budget.max_cost_usd) : ""), [doc?.budget?.max_cost_usd]);
  useEffect(() => setDeliverText(typeof doc?.deliver === "string" ? doc.deliver : ""), [doc?.deliver]);
  useEffect(() => setAclText(doc?.acl_scope ?? ""), [doc?.acl_scope]);
  useEffect(() => setHarnessText(doc?.harness ?? ""), [doc?.harness]);

  const commitCost = (raw: string) => {
    const t = raw.trim();
    const cur = doc?.budget?.max_cost_usd != null ? String(doc.budget.max_cost_usd) : "";
    if (t === cur) return;
    const prev = doc?.budget ? { ...doc.budget } : {};
    if (!t) {
      delete prev.max_cost_usd;
      onUpdateTopLevel({ budget: Object.keys(prev).length ? prev : null });
      return;
    }
    const n = Number(t);
    if (Number.isFinite(n) && n > 0) onUpdateTopLevel({ budget: { ...prev, max_cost_usd: n } });
  };
  const commitStr = (key: string, raw: string, cur: string) => {
    if (raw !== cur) onUpdateTopLevel({ [key]: raw.trim() || null });
  };

  const fields = block?.fields ?? [];
  const primaryFields = fields.filter((f) => !f.advanced);
  const advFields = fields.filter((f) => f.advanced);
  const knownCfg = new Set(fields.filter((f) => f.section === "config").map((f) => f.name));
  const extraCfgKeys = step?.config ? Object.keys(step.config).filter((k) => !knownCfg.has(k)) : [];

  const readField = (f: PipelineFieldDescriptor): unknown => {
    if (!step) return undefined;
    const bag = f.section === "recipe" ? step.recipe : f.section === "inputs" ? step.inputs : step.config;
    return getAtPath(bag, f.path || f.name);
  };

  const writeField = (f: PipelineFieldDescriptor, nextVal: unknown) => {
    if (!step) return;
    const path = f.path || f.name;
    if (f.section === "recipe") onUpdateStep(step.id, { ...step, recipe: setAtPath(step.recipe, path, nextVal) });
    else if (f.section === "inputs") onUpdateStep(step.id, { ...step, inputs: setAtPath(step.inputs, path, nextVal) });
    else onUpdateStep(step.id, { ...step, config: setAtPath(step.config, path, nextVal) });
  };

  const stepIndex = step ? allSteps.findIndex((s) => s.id === step.id) : -1;
  const upstreamRefs = stepIndex > 0
    ? allSteps.slice(0, stepIndex).flatMap((up) => {
        const hints = blockByKind.get(up.kind)?.outputs_hint ?? [];
        const cleanHints = hints.map((h) => h.split(" ")[0]).filter((h) => /^[a-z0-9_]+$/i.test(h));
        return cleanHints.length ? [`$${up.id}`, ...cleanHints.map((a) => `$${up.id}.${a}`)] : [`$${up.id}`];
      })
    : [];

  const inputsEntries = Object.entries(step?.inputs ?? {});
  const formatInputVal = (v: unknown) =>
    typeof v === "string"
      ? v
      : v && typeof v === "object" && typeof (v as Record<string, unknown>).from_step === "string"
        ? `$${String((v as Record<string, unknown>).from_step)}${typeof (v as Record<string, unknown>).artifact === "string" ? `.${String((v as Record<string, unknown>).artifact)}` : ""}`
        : JSON.stringify(v);

  return (
    <section className="panel pb-inspector-panel" aria-label="Step inspector">
      <details className="fold pb-settings-fold" open>
        <summary><IconChevronRight size={13} className="fold-caret" />Pipeline Settings</summary>
        <div className="pb-field-grid">
          <label className="pb-field">
            <span>Model</span>
            <input
              className="input input-sm mono"
              placeholder="Qwen/Qwen3-4B"
              value={modelText}
              disabled={busy}
              onChange={(e) => setModelText(e.target.value)}
              onBlur={(e) => commitStr("model", e.currentTarget.value, doc?.model ?? "")}
              onKeyDown={(e) => e.key === "Enter" && (e.preventDefault(), commitStr("model", e.currentTarget.value, doc?.model ?? ""))}
            />
          </label>
          <label className="pb-field">
            <span>Max Cost (USD)</span>
            <input
              className="input input-sm is-number"
              data-testid="pipeline-budget-max-cost"
              placeholder="e.g. 2.50"
              value={costText}
              disabled={busy}
              onChange={(e) => setCostText(e.target.value)}
              onBlur={(e) => commitCost(e.currentTarget.value)}
              onKeyDown={(e) => e.key === "Enter" && (e.preventDefault(), commitCost(e.currentTarget.value))}
            />
          </label>
          <label className="pb-field">
            <span>Deliver</span>
            <input
              className="input input-sm mono"
              placeholder="step_id or $step.artifact"
              value={deliverText}
              disabled={busy}
              onChange={(e) => setDeliverText(e.target.value)}
              onBlur={(e) => commitStr("deliver", e.currentTarget.value, typeof doc?.deliver === "string" ? doc.deliver : "")}
              onKeyDown={(e) => e.key === "Enter" && (e.preventDefault(), commitStr("deliver", e.currentTarget.value, typeof doc?.deliver === "string" ? doc.deliver : ""))}
            />
          </label>
          <label className="pb-field">
            <span>ACL Scope</span>
            <input
              className="input input-sm mono"
              placeholder="org"
              value={aclText}
              disabled={busy}
              onChange={(e) => setAclText(e.target.value)}
              onBlur={(e) => commitStr("acl_scope", e.currentTarget.value, doc?.acl_scope ?? "")}
              onKeyDown={(e) => e.key === "Enter" && (e.preventDefault(), commitStr("acl_scope", e.currentTarget.value, doc?.acl_scope ?? ""))}
            />
          </label>
          <label className="pb-field">
            <span>Harness</span>
            <input
              className="input input-sm mono"
              placeholder="pi, opencode, hermes, codex"
              value={harnessText}
              disabled={busy}
              onChange={(e) => setHarnessText(e.target.value)}
              onBlur={(e) => commitStr("harness", e.currentTarget.value, doc?.harness ?? "")}
              onKeyDown={(e) => e.key === "Enter" && (e.preventDefault(), commitStr("harness", e.currentTarget.value, doc?.harness ?? ""))}
            />
          </label>
        </div>
      </details>

      {step ? (
        <div className="pb-step-editor">
          <div className="panel-head">
            <h3>{block?.label ?? step.kind}</h3>
            <code className="muted mono">{step.kind}</code>
          </div>
          {block?.description && <p className="muted pb-desc">{block.description}</p>}

          <div className="pb-rename-row">
            <label className="pb-field pb-field-grow">
              <span>Step ID</span>
              <input
                className="input input-sm mono"
                data-testid="rename-step-input"
                value={draftId}
                disabled={busy}
                onChange={(e) => setDraftId(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && (e.preventDefault(), void onRenameStep(step.id, draftId))}
              />
            </label>
            <button
              type="button"
              className="btn btn-sm"
              data-testid="rename-step-btn"
              disabled={busy || !draftId.trim() || draftId.trim() === step.id}
              onClick={() => void onRenameStep(step.id, draftId)}
            >
              Rename
            </button>
          </div>

          {primaryFields.length > 0 && (
            <div className="pb-field-grid">
              {primaryFields.map((f) => (
                <label key={`${f.section}:${f.path}`} className="pb-field">
                  <span>{f.label}</span>
                  <FieldInput field={f} value={readField(f)} disabled={busy} onCommit={(v) => writeField(f, v)} />
                </label>
              ))}
            </div>
          )}

          <div className="pb-inputs-section">
            <div className="pb-subhead">Inputs Wiring</div>
            {inputsEntries.map(([k, v]) => (
              <div key={k} className="pb-input-row">
                <code className="mono">{k}</code>
                <span className="muted">→</span>
                <code className="mono truncate">{formatInputVal(v)}</code>
                <button
                  type="button"
                  className="icon-btn"
                  aria-label={`Remove input ${k}`}
                  disabled={busy}
                  onClick={() => {
                    const nextIn = { ...(step.inputs ?? {}) };
                    delete nextIn[k];
                    onUpdateStep(step.id, { ...step, inputs: nextIn });
                  }}
                >
                  <IconX size={12} />
                </button>
              </div>
            ))}
            <div className="pb-input-add">
              <input className="input input-sm mono" placeholder="key (e.g. model)" value={newInKey} onChange={(e) => setNewInKey(e.target.value)} />
              <input className="input input-sm mono" list="pb-upstream-refs" placeholder="$step.artifact" value={newInVal} onChange={(e) => setNewInVal(e.target.value)} />
              <datalist id="pb-upstream-refs">{upstreamRefs.map((r) => <option key={r} value={r} />)}</datalist>
              <button
                type="button"
                className="btn btn-sm"
                disabled={busy || !newInKey.trim() || !newInVal.trim()}
                onClick={() => {
                  onUpdateStep(step.id, { ...step, inputs: { ...(step.inputs ?? {}), [newInKey.trim()]: newInVal.trim() } });
                  setNewInKey("");
                  setNewInVal("");
                }}
              >
                <IconPlus size={12} />
              </button>
            </div>
          </div>

          {(advFields.length > 0 || extraCfgKeys.length > 0) && (
            <details className="fold">
              <summary><IconChevronRight size={13} className="fold-caret" />Advanced ({advFields.length + extraCfgKeys.length})</summary>
              <div className="pb-field-grid">
                {advFields.map((f) => (
                  <label key={`${f.section}:${f.path}`} className="pb-field">
                    <span>{f.label}</span>
                    <FieldInput field={f} value={readField(f)} disabled={busy} onCommit={(v) => writeField(f, v)} />
                  </label>
                ))}
                {extraCfgKeys.map((k) => {
                  const val = step.config?.[k];
                  const synthetic: PipelineFieldDescriptor = {
                    name: k, label: k.replace(/_/g, " "),
                    type: typeof val === "boolean" ? "boolean" : typeof val === "number" ? "number" : Array.isArray(val) ? "string_list" : typeof val === "object" && val !== null ? "json" : "string",
                    section: "config", path: k,
                  };
                  return (
                    <label key={`extra:${k}`} className="pb-field">
                      <span>{synthetic.label}</span>
                      <FieldInput field={synthetic} value={val} disabled={busy} onCommit={(v) => writeField(synthetic, v)} />
                    </label>
                  );
                })}
              </div>
            </details>
          )}
        </div>
      ) : (
        <p className="muted note">Select a step in the pipeline to configure its fields and inputs.</p>
      )}
    </section>
  );
}
