// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// Deterministic YAML serializer for `steps:` pipeline documents (zero external YAML deps).
// Parsing from raw YAML back to a structured `PipelineDocument` is owned by the server via
// `POST /v0/validate` (`validate.pipeline`).

import type { PipelineDocument, PipelineStepDraft } from "./types";

const PLAIN_SCALAR = /^[A-Za-z_][A-Za-z0-9_./-]*$/;
const PLAIN_KEY = /^[A-Za-z_][A-Za-z0-9_-]*$/;
const YAML_RESERVED = /^(true|false|yes|no|on|off|null|~|y|n|\.?nan|[+-]?\.?inf)$/i;
const STEP_ID_CHAR = /[^a-zA-Z0-9._-]/g;

function formatKey(key: string): string {
  return PLAIN_KEY.test(key) && !YAML_RESERVED.test(key) ? key : JSON.stringify(key);
}

function formatScalar(value: unknown): string {
  if (value === null || value === undefined) return "null";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "null";
  const text = String(value);
  return PLAIN_SCALAR.test(text) && !YAML_RESERVED.test(text) ? text : JSON.stringify(text);
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function definedEntries(obj: Record<string, unknown>): [string, unknown][] {
  return Object.entries(obj).filter(([, v]) => v !== undefined);
}

function pushValue(lines: string[], keyPrefix: string, value: unknown, indent: number): void {
  const pad = " ".repeat(indent);
  if (value === null || value === undefined || typeof value !== "object") {
    lines.push(`${keyPrefix} ${formatScalar(value)}`);
    return;
  }
  if (Array.isArray(value)) {
    const items = value.filter((item) => item !== undefined);
    if (items.length === 0) {
      lines.push(`${keyPrefix} []`);
      return;
    }
    lines.push(keyPrefix);
    pushArrayItems(lines, items, indent + 2);
    return;
  }
  const entries = definedEntries(value as Record<string, unknown>);
  if (entries.length === 0) {
    lines.push(`${keyPrefix} {}`);
    return;
  }
  lines.push(keyPrefix);
  for (const [k, v] of entries) {
    pushValue(lines, `${pad}  ${formatKey(k)}:`, v, indent + 2);
  }
}

function pushArrayItems(lines: string[], items: unknown[], indent: number): void {
  const pad = " ".repeat(indent);
  for (const item of items) {
    if (item === null || item === undefined || typeof item !== "object") {
      lines.push(`${pad}- ${formatScalar(item)}`);
      continue;
    }
    if (Array.isArray(item)) {
      const inner = item.filter((v) => v !== undefined);
      if (inner.length === 0) {
        lines.push(`${pad}- []`);
      } else {
        lines.push(`${pad}-`);
        pushArrayItems(lines, inner, indent + 2);
      }
      continue;
    }
    const entries = definedEntries(item as Record<string, unknown>);
    if (entries.length === 0) {
      lines.push(`${pad}- {}`);
      continue;
    }
    entries.forEach(([k, v], idx) => {
      const prefix = idx === 0 ? `${pad}- ${formatKey(k)}:` : `${pad}  ${formatKey(k)}:`;
      pushValue(lines, prefix, v, indent + 2);
    });
  }
}

function normalizeStepForYaml(step: PipelineStepDraft): Record<string, unknown> {
  const out: Record<string, unknown> = {
    id: step.id,
    kind: step.kind,
  };
  if (step.enabled === false) out.enabled = false;
  if (typeof step.acl_scope === "string" && step.acl_scope.trim()) out.acl_scope = step.acl_scope.trim();
  if (step.allow_degraded === true) out.allow_degraded = true;
  if (isPlainObject(step.inputs) && definedEntries(step.inputs).length > 0) {
    out.inputs = step.inputs;
  }
  if (isPlainObject(step.config)) {
    const cleanedCfg: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(step.config)) {
      if (v === undefined || v === "") continue;
      cleanedCfg[k] = v;
    }
    if (Object.keys(cleanedCfg).length > 0) {
      out.config = cleanedCfg;
    }
  }
  if (isPlainObject(step.recipe) && definedEntries(step.recipe).length > 0) {
    out.recipe = step.recipe;
  }
  return out;
}

/** Serialize a structured multi-step `PipelineDocument` into deterministic PyYAML-valid YAML. */
export function serializePipelineDocument(doc: PipelineDocument): string {
  const lines: string[] = [];
  const emitted = new Set<string>([
    "steps",
    "run",
    "model",
    "harness",
    "harness_versions",
    "acl_scope",
    "deliver",
    "report",
  ]);

  if (isPlainObject(doc.run) && definedEntries(doc.run).length > 0) {
    pushValue(lines, "run:", doc.run, 0);
  }
  if (typeof doc.model === "string" && doc.model.trim()) {
    pushValue(lines, "model:", doc.model.trim(), 0);
  }
  if (typeof doc.harness === "string" && doc.harness.trim()) {
    pushValue(lines, "harness:", doc.harness.trim(), 0);
  }
  if (isPlainObject(doc.harness_versions) && definedEntries(doc.harness_versions).length > 0) {
    pushValue(lines, "harness_versions:", doc.harness_versions, 0);
  }
  if (typeof doc.acl_scope === "string" && doc.acl_scope.trim()) {
    pushValue(lines, "acl_scope:", doc.acl_scope.trim(), 0);
  }
  if (typeof doc.deliver === "string" && doc.deliver.trim()) {
    pushValue(lines, "deliver:", doc.deliver.trim(), 0);
  }
  if (typeof doc.report === "string" && doc.report.trim()) {
    pushValue(lines, "report:", doc.report.trim(), 0);
  } else if (isPlainObject(doc.report) && definedEntries(doc.report).length > 0) {
    pushValue(lines, "report:", doc.report, 0);
  }

  // Preserve any extra top-level metadata keys returned by the server.
  for (const [k, v] of Object.entries(doc as unknown as Record<string, unknown>)) {
    if (emitted.has(k) || v === undefined || v === null || v === "") continue;
    pushValue(lines, `${formatKey(k)}:`, v, 0);
  }

  const steps = Array.isArray(doc.steps) ? doc.steps.map(normalizeStepForYaml) : [];
  if (lines.length > 0) lines.push("");
  if (steps.length === 0) {
    lines.push("steps: []");
  } else {
    lines.push("steps:");
    pushArrayItems(lines, steps, 2);
  }
  return `${lines.join("\n")}\n`;
}

/** Generate a valid, unique step ID matching `^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$`. */
export function uniqueStepId(base: string, existing: Iterable<string>): string {
  const taken = new Set(existing);
  const cleaned = base
    .trim()
    .replace(STEP_ID_CHAR, "_")
    .replace(/^[^a-zA-Z0-9]+/, "")
    .slice(0, 56) || "step";
  if (!taken.has(cleaned)) return cleaned;
  for (let n = 2; n < 1000; n += 1) {
    const candidate = `${cleaned}_${n}`;
    if (!taken.has(candidate)) return candidate;
  }
  return `${cleaned}_${Date.now()}`;
}

/** Deep-clone a JSON-compatible pipeline document so edits never alias catalog state. */
export function clonePipelineDocument(doc: PipelineDocument): PipelineDocument {
  return JSON.parse(JSON.stringify(doc)) as PipelineDocument;
}

/** Reorder `steps` to match `suggestedOrder` (preserving any step IDs not listed at the end). */
export function applySuggestedOrder(steps: PipelineStepDraft[], suggestedOrder: string[]): PipelineStepDraft[] {
  const byId = new Map(steps.map((s) => [s.id, s]));
  const next: PipelineStepDraft[] = [];
  const seen = new Set<string>();
  for (const id of suggestedOrder) {
    const step = byId.get(id);
    if (step && !seen.has(id)) {
      next.push(step);
      seen.add(id);
    }
  }
  for (const step of steps) {
    if (!seen.has(step.id)) next.push(step);
  }
  return next;
}

/** Whether `suggestedOrder` actually changes the current ordering of `steps`. */
export function orderDiffers(steps: PipelineStepDraft[], suggestedOrder: string[] | null | undefined): boolean {
  if (!suggestedOrder || suggestedOrder.length === 0) return false;
  const reordered = applySuggestedOrder(steps, suggestedOrder);
  if (reordered.length !== steps.length) return false;
  return reordered.some((s, i) => s.id !== steps[i].id);
}

/** Heuristic check for whether raw YAML text declares a top-level `steps:` list (used before
 * server validation completes; `validate.pipeline` is authoritative once returned). */
export function yamlLooksMultiStep(text: string): boolean {
  return /^steps\s*:/m.test(text);
}
