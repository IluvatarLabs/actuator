// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { IconArrowDown, IconArrowUp, IconX } from "../Icons";
import type { CompatFinding, PipelineBlockMeta, PipelineStageGroup, PipelineStepDraft, ValidateResponse } from "../../types";

interface CanvasProps {
  steps: PipelineStepDraft[];
  selectedStepId: string | null;
  blockByKind: Map<string, PipelineBlockMeta>;
  stages: PipelineStageGroup[];
  validation: ValidateResponse | null;
  busy: boolean;
  onSelect: (id: string) => void;
  onMove: (id: string, delta: -1 | 1) => void;
  onToggle: (id: string, enabled: boolean) => void;
  onRemove: (id: string) => void;
  onFixOrder: () => void;
  onClear: () => void;
}

function wiredBadges(step: PipelineStepDraft): string[] {
  const out: string[] = [];
  const scan = (val: unknown) => {
    if (typeof val === "string" && val.trim().startsWith("$")) out.push(val.trim());
    else if (Array.isArray(val)) val.forEach(scan);
    else if (val && typeof val === "object") {
      const rec = val as Record<string, unknown>;
      if (typeof rec.from_step === "string") out.push(`$${rec.from_step}${typeof rec.artifact === "string" ? `.${rec.artifact}` : ""}`);
      else Object.values(rec).forEach(scan);
    }
  };
  if (step.inputs) scan(step.inputs);
  if (step.config) scan(step.config);
  return [...new Set(out)];
}

function stepFindingsMap(validation: ValidateResponse | null): Map<string, CompatFinding[]> {
  const map = new Map<string, CompatFinding[]>();
  for (const f of validation?.compatibility?.findings ?? []) {
    for (const sid of f.stage_ids ?? []) {
      const list = map.get(sid) ?? [];
      list.push(f);
      map.set(sid, list);
    }
  }
  return map;
}

export function Canvas({
  steps,
  selectedStepId,
  blockByKind,
  stages,
  validation,
  busy,
  onSelect,
  onMove,
  onToggle,
  onRemove,
  onFixOrder,
  onClear,
}: CanvasProps) {
  const findingsByStep = stepFindingsMap(validation);
  const suggested = validation?.suggested_order;
  const canFixOrder = Boolean(suggested && suggested.length > 0 && (suggested.length !== steps.length || suggested.some((id, i) => steps[i]?.id !== id)));

  return (
    <section className="panel pb-canvas-panel" aria-label="Pipeline steps">
      <div className="panel-head">
        <h2>Pipeline ({steps.length} {steps.length === 1 ? "step" : "steps"})</h2>
        <div className="g-actions">
          {canFixOrder && (
            <button type="button" className="btn btn-sm btn-primary" data-testid="fix-order-btn" disabled={busy} onClick={onFixOrder}>
              Fix Order
            </button>
          )}
          {steps.length > 0 && (
            <button type="button" className="btn btn-sm" disabled={busy} onClick={onClear}>
              Clear
            </button>
          )}
        </div>
      </div>

      {steps.length === 0 ? (
        <div className="empty-card">
          Add blocks from the palette, or pick a starter recipe above to build your pipeline.
        </div>
      ) : (
        <ol className="pb-step-list">
          {steps.map((step, idx) => {
            const meta = blockByKind.get(step.kind);
            const stageIdx = validation?.stage_indices?.[step.id] ?? meta?.stage_index ?? 1;
            const stageLabel = meta?.stage_label ?? stages.find((s) => s.index === stageIdx)?.label ?? `Stage ${stageIdx}`;
            const enabled = step.enabled !== false;
            const selected = step.id === selectedStepId;
            const refs = wiredBadges(step);
            const findings = findingsByStep.get(step.id) ?? [];
            const hasErr = findings.some((f) => (f.level ?? f.state) === "incompatible");
            const hasOrd = findings.some((f) => (f.level ?? f.state) === "ordered");
            const hasWarn = findings.some((f) => (f.level ?? f.state) === "degraded");

            return (
              <li
                key={step.id}
                data-step-id={step.id}
                className={`pb-step-card ${selected ? "is-selected" : ""} ${!enabled ? "is-disabled" : ""} ${hasErr ? "is-bad" : hasOrd ? "is-ordered" : ""}`}
                onClick={() => onSelect(step.id)}
              >
                <div className="pb-step-top">
                  <span className="pb-step-num">{idx + 1}</span>
                  <div className="pb-step-title">
                    <strong>{meta?.label ?? step.kind}</strong>
                    <span className="pb-step-meta">
                      <code className="mono">{step.id}</code>
                      <span className="pb-stage-pill">S{stageIdx} · {stageLabel}</span>
                      {!enabled && <span className="badge badge-neutral">Disabled</span>}
                      {hasErr && <span className="badge badge-bad">Error</span>}
                      {!hasErr && hasOrd && <span className="badge badge-ordered">Order</span>}
                      {!hasErr && !hasOrd && hasWarn && <span className="badge badge-warn">Note</span>}
                    </span>
                  </div>
                  <div className="pb-step-actions" onClick={(e) => e.stopPropagation()}>
                    <label className="pb-enable-toggle" title={enabled ? "Disable step" : "Enable step"}>
                      <input
                        type="checkbox"
                        role="switch"
                        className="switch"
                        aria-label={`Enable ${step.id}`}
                        checked={enabled}
                        disabled={busy}
                        onChange={(e) => onToggle(step.id, e.target.checked)}
                      />
                    </label>
                    <button type="button" className="icon-btn" title="Move up" aria-label={`Move ${step.id} up`} disabled={busy || idx === 0} onClick={() => onMove(step.id, -1)}>
                      <IconArrowUp size={13} />
                    </button>
                    <button type="button" className="icon-btn" title="Move down" aria-label={`Move ${step.id} down`} disabled={busy || idx === steps.length - 1} onClick={() => onMove(step.id, 1)}>
                      <IconArrowDown size={13} />
                    </button>
                    <button type="button" className="icon-btn" title="Remove step" aria-label={`Remove ${step.id}`} disabled={busy} onClick={() => onRemove(step.id)}>
                      <IconX size={13} />
                    </button>
                  </div>
                </div>
                {refs.length > 0 && (
                  <div className="pb-step-refs">
                    {refs.map((r) => (
                      <span key={r} className="pb-ref-pill mono">{r}</span>
                    ))}
                  </div>
                )}
              </li>
            );
          })}
        </ol>
      )}
    </section>
  );
}
