// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useMemo, useState } from "react";
import { useApp, usePrimary } from "../context";
import { MOD } from "../desktop";
import { recipeName, shrinkStep, shrinkStepsYaml, starterSteps } from "../exportHelpers";
import { modelShort, stripPaths } from "../strings";
import type { CompatFinding } from "../types";
import { agentTasksRefusal, hardwareRefused, platformRefused, ReadinessList } from "../components/HarnessSetup";
import { IconCheck } from "../components/Icons";
import { Failure, RecipeCheck } from "../components/Refusal";
import { processorNote } from "../components/Sidebar";
import { Canvas } from "../components/pipeline/Canvas";
import { Palette } from "../components/pipeline/Palette";
import { StepInspector } from "../components/pipeline/StepInspector";
import { usePipelinePlanner } from "../components/pipeline/usePipelinePlanner";
import { YamlEditor } from "../components/pipeline/YamlEditor";

export interface PipelineBuilderViewProps {
  project: string | null;
  from: string | null;
  recipe?: string | null;
  initialYaml?: string | null;
  shrinkStarter?: boolean;
}

const VERIFIED_ORDER = new Set(["surgery_before_ptq", "rotate_before_ptq", "prune_before_ptq", "merge_base_intermediate_barrier", "steer_baked_before_export"]);

export function PipelineBuilderView({ project: initialProject, from, recipe = null, initialYaml = null, shrinkStarter = false }: PipelineBuilderViewProps) {
  const { client, catalog, recipes, doctor, settings, go, upsertJob } = useApp();
  const allowAbliteration = settings?.allow_abliteration?.value === true;
  const planner = usePipelinePlanner({ project: initialProject, from, recipe, initialYaml, shrinkStarter });

  const [project, setProject] = useState(initialProject ?? "");
  const [showCatalog, setShowCatalog] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<unknown>(null);

  const defaultModel = catalog?.default?.id ?? "Qwen/Qwen3-4B";
  const steps = planner.doc?.steps ?? [];
  const selectedStep = steps.find((s) => s.id === planner.selectedStepId) ?? null;

  const findings = useMemo<CompatFinding[]>(() => {
    const raw = planner.validation?.compatibility?.findings ?? [];
    return raw.filter((f) => {
      const lvl = f.level ?? f.state;
      return lvl !== "compatible" && !(lvl === "ordered" && VERIFIED_ORDER.has(f.code));
    });
  }, [planner.validation]);

  const readiness = planner.validation?.readiness ?? null;
  const suggested = planner.validation?.suggested_order;
  const canFixOrder = Boolean(suggested && suggested.length > 0 && (suggested.length !== steps.length || suggested.some((id, i) => steps[i]?.id !== id)));
  const hasContent = Boolean(planner.yamlText.trim());
  const blockedReason = useMemo(() => {
    if (!hasContent) return "Add a block or open a recipe to start.";
    if (submitting) return "Starting…";
    if (planner.busy) return "Checking pipeline…";
    if (platformRefused(readiness)) return agentTasksRefusal(doctor) ?? "Needs a Linux computer with Docker.";
    if (hardwareRefused(planner.validation?.compatibility)) return "This computer does not meet the hardware requirements.";
    if (planner.validation && !planner.validation.ok) return planner.validation.errors[0] || "Fix validation issues before starting.";
    if (readiness && readiness.length > 0) return "Complete the setup items listed before starting.";
    return null;
  }, [hasContent, submitting, planner.busy, planner.validation, readiness, doctor]);

  const startPipeline = async () => {
    if (blockedReason) return;
    setSubmitting(true);
    setSubmitError(null);
    try {
      const created = await client.createJob({
        kind: "recipe",
        source_text: planner.yamlText,
        ...(project.trim() ? { project: project.trim() } : {}),
      });
      upsertJob(created);
      go({ to: "run", jobId: created.id, stage: "training" });
    } catch (err) {
      setSubmitError(err);
    } finally {
      setSubmitting(false);
    }
  };

  usePrimary("Start Pipeline", () => void startPipeline(), blockedReason);

  const catalogList = useMemo(() => {
    const all = recipes?.catalog ?? [];
    return [...all.filter((c) => c.available !== false), ...all.filter((c) => c.available === false)];
  }, [recipes]);

  const cpuNote = processorNote(doctor, false);
  const statusPill = !hasContent
    ? { cls: "pill-status", text: "Empty" }
    : planner.busy
      ? { cls: "pill-status", text: "Checking…" }
      : planner.validation?.ok
        ? { cls: "pill-status is-good", text: "Ready" }
        : { cls: "pill-status is-bad", text: "Needs attention" };

  return (
    <div className="view view-wide pb-view">
      <header className="view-head">
        <div>
          <h1>{shrinkStarter ? "Shrink a Model" : "Build a Pipeline"}</h1>
          <p className="subline">
            {planner.chosenTitle
              ? `Loaded: ${planner.chosenTitle}`
              : shrinkStarter
                ? "Quantize and verify a model in modular steps — edit visually or as YAML."
                : "Compose training, surgery, quantization, and evaluation blocks with live Core validation."}
          </p>
        </div>
        <div className="head-actions">
          <input
            className="input input-sm"
            aria-label="Project name"
            placeholder="Project name (optional)"
            value={project}
            onChange={(e) => setProject(e.target.value)}
          />
          <div className="seg seg-sm" role="tablist" aria-label="Editor view">
            <button type="button" role="tab" aria-selected={planner.mode === "visual"} className={planner.mode === "visual" ? "is-active" : ""} onClick={() => planner.setMode("visual")}>
              Visual
            </button>
            <button type="button" role="tab" aria-selected={planner.mode === "yaml"} className={planner.mode === "yaml" ? "is-active" : ""} onClick={() => planner.setMode("yaml")}>
              YAML
            </button>
          </div>
          <button type="button" className="btn btn-sm" onClick={() => setShowCatalog((v) => !v)}>
            {showCatalog ? "Hide Recipes" : "Recipes…"}
          </button>
        </div>
      </header>

      {cpuNote && <div className="banner banner-warn">{cpuNote}</div>}

      <div className="pb-starters">
        <span className="muted">Quick starters:</span>
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => planner.loadYaml(shrinkStepsYaml(recipeName(defaultModel), defaultModel, [shrinkStep("gguf", doctor, false), { id: "c", kind: "check", values: {} }]), "Shrink to GGUF")}
        >
          Shrink to GGUF
        </button>
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => planner.loadYaml(shrinkStepsYaml(recipeName(defaultModel), defaultModel, [shrinkStep("mlx", doctor, false), { id: "c", kind: "check", values: {} }]), "Shrink for Mac (MLX)")}
        >
          Shrink for Mac (MLX)
        </button>
        <button
          type="button"
          className="btn btn-sm"
          onClick={() => planner.loadYaml(shrinkStepsYaml(recipeName(defaultModel), defaultModel, starterSteps(doctor, false)), "Recommended Shrink")}
        >
          Recommended Shrink
        </button>
        <button
          type="button"
          className="btn btn-sm"
          onClick={() =>
            planner.loadYaml(
              `model: ${JSON.stringify(defaultModel)}\nsteps:\n  - id: sft\n    kind: sft\n    recipe:\n      transform:\n        kind: sft\n        dataset: example:tiny-sft\n      budget:\n        steps: 20\n  - id: merge_base\n    kind: merge_base\n    config:\n      method: adapter\n  - id: quantize\n    kind: quantize\n    config:\n      format: gguf\n      quant: q4_k_m\n`,
              "Train + Merge + Quantize",
            )
          }
        >
          Train + Quantize
        </button>
      </div>

      {showCatalog && (
        <section className="panel pb-catalog-panel" aria-label="Catalog recipes">
          <div className="panel-head">
            <h2>Catalog Recipes ({catalogList.length})</h2>
            <button type="button" className="btn btn-sm" onClick={() => setShowCatalog(false)}>Close</button>
          </div>
          <div className="pb-catalog-grid">
            {catalogList.map((c) => (
              <div key={c.id} className="pb-catalog-row">
                <div className="pb-catalog-meta">
                  <strong>{c.title || c.id}</strong>
                  <span className="muted">
                    {[c.category, c.model ? modelShort(c.model) : null, c.available === false ? c.hardware_note || "Incompatible" : null].filter(Boolean).join(" · ")}
                  </span>
                </div>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={!c.path && !c.steps}
                  onClick={() => {
                    planner.loadCatalogRecipe(c);
                    setShowCatalog(false);
                  }}
                >
                  Load
                </button>
              </div>
            ))}
          </div>
        </section>
      )}

      <div className="pb-workspace">
        {planner.mode === "visual" ? (
          <div className="pb-visual-grid">
            <Palette
              blocks={planner.blocks}
              stages={planner.stages}
              allowAbliteration={allowAbliteration}
              error={planner.blocksError}
              busy={planner.busy}
              onAdd={planner.addBlock}
            />
            <Canvas
              steps={steps}
              selectedStepId={planner.selectedStepId}
              blockByKind={planner.blockByKind}
              stages={planner.stages}
              validation={planner.validation}
              busy={planner.busy}
              onSelect={planner.setSelectedStepId}
              onMove={planner.moveStep}
              onToggle={planner.toggleStep}
              onRemove={planner.removeStep}
              onFixOrder={planner.fixOrder}
              onClear={() => planner.loadYaml("")}
            />
            <StepInspector
              doc={planner.doc}
              step={selectedStep}
              block={selectedStep ? planner.blockByKind.get(selectedStep.kind) : undefined}
              allSteps={steps}
              blockByKind={planner.blockByKind}
              busy={planner.busy}
              onUpdateStep={planner.updateStep}
              onRenameStep={planner.renameStep}
              onUpdateTopLevel={planner.updateTopLevel}
            />
          </div>
        ) : (
          <YamlEditor yamlText={planner.yamlText} validation={planner.validation} busy={planner.busy} onChange={planner.setYamlText} />
        )}

        <aside className="run-preview pb-aside" aria-label="Compatibility and readiness">
          <div className="rp-head">
            <span className="rp-title">Compatibility &amp; Readiness</span>
            <span className={statusPill.cls}>{statusPill.text}</span>
          </div>

          {planner.error && <div className="banner banner-bad">{stripPaths(planner.error)}</div>}

          {canFixOrder && (
            <button type="button" className="btn btn-sm btn-primary pb-fix-order-btn" disabled={planner.busy} onClick={planner.fixOrder}>
              Fix Order Automatically
            </button>
          )}

          {findings.length > 0 && (
            <ul className="pb-aside-findings">
              {findings.map((f, i) => {
                const lvl = f.level ?? f.state ?? "degraded";
                const sid = f.stage_ids?.[0];
                return (
                  <li key={`${f.code}-${i}`} className={`pb-aside-finding is-${lvl}`}>
                    <span className={`badge ${lvl === "incompatible" ? "badge-bad" : lvl === "ordered" ? "badge-ordered" : "badge-warn"}`}>
                      {lvl === "incompatible" ? "Blocked" : lvl === "ordered" ? "Order" : "Note"}
                    </span>
                    <div className="pb-aside-finding-body">
                      <span>{stripPaths(f.plain || f.message)}</span>
                      {f.remedy && <span className="muted"> {stripPaths(f.remedy)}</span>}
                      {sid && planner.mode === "visual" && (
                        <button type="button" className="link pb-jump-link" onClick={() => planner.setSelectedStepId(sid)}>
                          Inspect {sid}
                        </button>
                      )}
                    </div>
                  </li>
                );
              })}
            </ul>
          )}

          {planner.validation && !planner.validation.ok && findings.length === 0 && <RecipeCheck result={planner.validation} />}

          {readiness && readiness.length > 0 ? (
            <ReadinessList items={readiness} onRecheck={planner.recheck} />
          ) : planner.validation?.ok ? (
            <div className="pb-ready-ok">
              <IconCheck size={14} />
              <span>Ready to run on this computer</span>
            </div>
          ) : null}

          {submitError !== null && <Failure error={submitError} where="start" />}

          <button type="button" className="rp-start" disabled={Boolean(blockedReason)} onClick={() => void startPipeline()}>
            {submitting ? "Starting…" : "Start Pipeline"}
            {!blockedReason && <kbd>{MOD}↵</kbd>}
          </button>
          {blockedReason && <p className="rp-why">{blockedReason}</p>}
        </aside>
      </div>
    </div>
  );
}
