import { useEffect, useMemo, useState } from "react";
import type { ActuatorClient } from "../api";
import { IconAlert, IconCheck, IconExport } from "../components/Icons";
import { OUTCOME_META } from "../strings";
import type { AddonInfo, JobDocuments, JobSummary, ModelCatalogEntry } from "../types";
import {
  estimateGgufSizeLabel,
  extractGenerationSanity,
  inferModelParameters,
  isReceiptTampered,
  resolveEffectiveOutcome,
} from "../utils/verdict";

interface ExportViewProps {
  client: ActuatorClient;
  job: JobSummary | null;
  jobDocs?: JobDocuments | null;
  models?: ModelCatalogEntry[];
  project: string;
  addons: AddonInfo[];
  recentExports: JobSummary[];
  onRequestAddon: (addonName: string, onReady?: () => void) => void;
  onJobStarted: (created: JobSummary) => void;
}

type ExportFormat = "ollama" | "gguf" | "mlx" | "hub";

const CURATED_QUANT_TYPES: { type: string; note?: string }[] = [
  { type: "q3_k_m", note: "Smallest" },
  { type: "q4_k_m", note: "Recommended" },
  { type: "q5_k_m", note: "Balanced" },
  { type: "q8_0", note: "Near-lossless" },
  { type: "f16", note: "Full precision" },
];

export function ExportView({
  client,
  job,
  jobDocs,
  models = [],
  project,
  addons,
  recentExports,
  onRequestAddon,
  onJobStarted,
}: ExportViewProps) {
  const [section, setSection] = useState<"export" | "transform">("export");
  const [format, setFormat] = useState<ExportFormat>("ollama");
  const [ggufTypes, setGgufTypes] = useState<{ type: string; label: string }[]>([]);
  const [quant, setQuant] = useState("q4_k_m");
  const [ollamaName, setOllamaName] = useState("");
  const [imatrix, setImatrix] = useState(false);
  const [mlxBits, setMlxBits] = useState("4");
  const [vllmMethod, setVllmMethod] = useState("fp8");
  const [hfRepo, setHfRepo] = useState("");
  const [hfPrivate, setHfPrivate] = useState(true);
  const [overrideGate, setOverrideGate] = useState(false);
  const [fetchedDocs, setFetchedDocs] = useState<JobDocuments | null>(null);
  const [mergeConfig, setMergeConfig] = useState(
    "merge_method: slerp\ndtype: bfloat16\nbase_model: Qwen/Qwen3-4B\nmodels:\n  - model: Qwen/Qwen3-4B\n",
  );
  const [abliterateModel, setAbliterateModel] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    setOverrideGate(false);
    setErr(null);
    setFetchedDocs(null);
    if (!job || jobDocs) return;
    let active = true;
    client
      .jobDocuments(job.id)
      .then((res) => {
        if (active) setFetchedDocs(res);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [client, job?.id, jobDocs]);

  useEffect(() => {
    client
      .exportTypes()
      .then((res) => {
        if (Array.isArray(res?.gguf)) setGgufTypes(res.gguf);
        if (res?.default) setQuant(res.default);
      })
      .catch(() => {});
  }, [client]);

  const effectiveDocs = jobDocs || fetchedDocs;
  const receipt = (effectiveDocs?.receipt as Record<string, unknown> | undefined) || null;
  const heldout =
    (receipt?.heldout as Record<string, unknown> | undefined) ||
    (job?.heldout as Record<string, unknown> | undefined) ||
    null;
  const shipGate = (receipt?.ship_gate as Record<string, unknown> | undefined) || null;
  const tampered = isReceiptTampered(receipt, job, effectiveDocs);
  const sanity = extractGenerationSanity(heldout, job);
  const effectiveOutcome = resolveEffectiveOutcome(job, receipt, effectiveDocs);
  const outcomeMeta = effectiveOutcome ? OUTCOME_META[effectiveOutcome] : null;

  const isRunning = Boolean(job && (job.status === "running" || job.status === "queued"));
  const isFailed = Boolean(
    job &&
      (job.cancelled ||
        (job.exit_code !== null && job.exit_code !== 0 && !receipt) ||
        effectiveOutcome === "failed" ||
        effectiveOutcome === "cancelled"),
  );

  const gateBlocked = Boolean(
    job &&
      !isRunning &&
      !isFailed &&
      (tampered ||
        sanity.hasWarning ||
        effectiveOutcome === "worse" ||
        effectiveOutcome === "generation_warning" ||
        shipGate?.blocks_export === true ||
        shipGate?.status === "blocked" ||
        shipGate?.status === "regressed" ||
        shipGate?.status === "generation_warning"),
  );

  const exportDisabled = !job || isRunning || isFailed || (gateBlocked && !overrideGate) || busy !== null;

  const statusBadge = useMemo(() => {
    if (!job) return null;
    if (isRunning) return { tone: "accent", label: "Training in progress" };
    if (isFailed) {
      return {
        tone: effectiveOutcome === "cancelled" ? "warn" : "bad",
        label: effectiveOutcome === "cancelled" ? "Stopped — incomplete" : "Run failed",
      };
    }
    if (tampered) return { tone: "bad", label: "Unverified receipt" };
    if (effectiveOutcome === "generation_warning" || sanity.hasWarning) {
      return { tone: "warn", label: "Generation warning" };
    }
    if (
      effectiveOutcome === "worse" ||
      shipGate?.status === "regressed" ||
      shipGate?.status === "blocked"
    ) {
      return { tone: "bad", label: "Regressed — review before export" };
    }
    if (effectiveOutcome === "better") return { tone: "good", label: "Improved · Ready to ship" };
    if (effectiveOutcome === "same") return { tone: "neutral", label: "Held · Ready to ship" };
    if (effectiveOutcome === "too_few") return { tone: "warn", label: "Small held-out split" };
    if (effectiveOutcome === "not_checked") return { tone: "neutral", label: "Not checked" };
    return { tone: outcomeMeta?.tone || "neutral", label: outcomeMeta?.short || "Finished" };
  }, [job, isRunning, isFailed, tampered, effectiveOutcome, sanity.hasWarning, shipGate?.status, outcomeMeta]);

  const modelId = String(
    (receipt?.model as string | undefined) ||
      (job?.request as Record<string, unknown> | null)?.model ||
      "",
  );
  const modelParams = useMemo(() => inferModelParameters(modelId, models), [modelId, models]);

  const { curatedChoices, extraChoices } = useMemo(() => {
    const curatedSet = new Set(CURATED_QUANT_TYPES.map((p) => p.type));
    const curated = CURATED_QUANT_TYPES.map((preset) => {
      const size = estimateGgufSizeLabel(modelParams, preset.type);
      const parts = [size, preset.note].filter(Boolean);
      return {
        type: preset.type,
        label: preset.type.toUpperCase(),
        meta: parts.join(" · "),
      };
    });
    const extras = ggufTypes
      .filter((g) => !curatedSet.has(g.type.toLowerCase()))
      .map((g) => {
        const size = estimateGgufSizeLabel(modelParams, g.type);
        return {
          type: g.type,
          label: g.type.toUpperCase(),
          meta: size || g.label || "",
        };
      });
    return { curatedChoices: curated, extraChoices: extras };
  }, [ggufTypes, modelParams]);

  const selectedExtra = extraChoices.find((e) => e.type === quant) || null;

  const addonInstalled = (name: string) =>
    Boolean(addons.find((a) => a.name === name)?.installed);

  const launch = async (label: string, body: Record<string, unknown>, requiredAddon?: string) => {
    if (requiredAddon && !addonInstalled(requiredAddon)) {
      onRequestAddon(requiredAddon, () => void launch(label, body));
      return;
    }
    setBusy(label);
    setErr(null);
    try {
      const created = await client.createJob({ project, ...body });
      onJobStarted(created);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(null);
    }
  };

  const targetRef = job ? { job: job.id } : {};
  const overridePayload = gateBlocked && overrideGate ? { export_anyway: true } : {};
  const defaultSlug = project.toLowerCase().replace(/[^a-z0-9-]+/g, "-") || "my-model";
  const effectiveOllamaName = ollamaName.trim() || defaultSlug;

  return (
    <div className="workspace-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">
            {section === "export" ? "Export & Package" : "Merge & Transform"}
          </h1>
          <p className="page-sub">
            {section === "export"
              ? `${project}${modelId ? ` · ${modelId}` : ""}`
              : "Merge multiple checkpoints (mergekit) or run directional refusal removal (heretic)."}
          </p>
        </div>
        <div className="segmented segmented-sm" role="tablist" aria-label="Export or transform">
          <button
            type="button"
            role="tab"
            aria-selected={section === "export"}
            className={`seg-btn ${section === "export" ? "is-active" : ""}`}
            onClick={() => setSection("export")}
          >
            Export
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={section === "transform"}
            className={`seg-btn ${section === "transform" ? "is-active" : ""}`}
            onClick={() => setSection("transform")}
          >
            Merge &amp; Transform
          </button>
        </div>
      </div>

      {!job && section === "export" && (
        <div className="banner banner-warn">
          Select a finished training run to export its weights.
        </div>
      )}

      {job && isRunning && section === "export" && (
        <div className="banner banner-warn">
          <IconAlert size={15} />
          <span>This run is still in progress. Wait for training to finish before exporting weights.</span>
        </div>
      )}

      {job && isFailed && section === "export" && (
        <div className="banner banner-bad">
          <IconAlert size={15} />
          <span>
            {effectiveOutcome === "cancelled"
              ? "This run was stopped before completion and cannot be packaged for shipping."
              : "This run failed before producing a valid artifact. Review the Training log before exporting."}
          </span>
        </div>
      )}

      {gateBlocked && section === "export" && (
        <div className={`override-box ${tampered || effectiveOutcome === "worse" ? "is-bad" : "is-warn"}`}>
          <div className="override-box-head">
            <IconAlert size={15} />
            <strong>
              {tampered
                ? "Receipt integrity check failed"
                : effectiveOutcome === "generation_warning" || sanity.hasWarning
                  ? "Generation quality warning detected"
                  : "Held-out gate flagged a regression"}
            </strong>
          </div>
          <p className="override-box-body">
            {tampered
              ? "Files in this run folder changed after the run finished, so its verdict and metrics cannot be verified."
              : effectiveOutcome === "generation_warning" || sanity.hasWarning
                ? sanity.warnings[0] ||
                  "The trained model showed EOS or repetition-loop issues during generation checks."
                : "The trained model scored worse than the base model on held-out checks. Exporting requires an explicit override."}
          </p>
          <label className="toggle-row">
            <input
              type="checkbox"
              checked={overrideGate}
              onChange={(e) => setOverrideGate(e.target.checked)}
            />
            <span>I understand the warning — override safety gate and allow export anyway</span>
          </label>
        </div>
      )}

      {err && <div className="banner banner-bad">{err}</div>}

      {section === "export" ? (
        <>
          <div className="section-kicker">
            <span>Export Format</span>
            {statusBadge && (
              <span className={`pill pill-${statusBadge.tone}`}>{statusBadge.label}</span>
            )}
          </div>

          <div className="export-methods">
            <button
              type="button"
              className={`exp-method ${format === "ollama" ? "is-active" : ""}`}
              onClick={() => setFormat("ollama")}
            >
              <strong>Ollama</strong>
              <span>1-click local install &amp; CLI</span>
            </button>
            <button
              type="button"
              className={`exp-method ${format === "gguf" ? "is-active" : ""}`}
              onClick={() => setFormat("gguf")}
            >
              <strong>GGUF File</strong>
              <span>llama.cpp &amp; LM Studio portable</span>
            </button>
            <button
              type="button"
              className={`exp-method ${format === "mlx" ? "is-active" : ""}`}
              onClick={() => setFormat("mlx")}
            >
              <strong>Apple MLX</strong>
              <span>Native Apple Silicon weights</span>
            </button>
            <button
              type="button"
              className={`exp-method ${format === "hub" ? "is-active" : ""}`}
              onClick={() => setFormat("hub")}
            >
              <strong>Hub / vLLM / Adapter</strong>
              <span>Push or serve checkpoints</span>
            </button>
          </div>

          {(format === "ollama" || format === "gguf") && (
            <>
              <div className="section-kicker">
                <span>
                  {modelParams ? "Quantization & Estimated Size" : "Quantization Format"}
                </span>
                {modelParams && (
                  <span className="muted" style={{ fontWeight: 450, fontSize: 12 }}>
                    Est. for {(modelParams / 1e9).toFixed(modelParams >= 10e9 ? 0 : 1)}B weights
                  </span>
                )}
              </div>
              <div className="quant-pills">
                {curatedChoices.map((q) => {
                  const active = quant === q.type;
                  return (
                    <button
                      key={q.type}
                      type="button"
                      className={`q-pill ${active ? "is-active" : ""}`}
                      onClick={() => setQuant(q.type)}
                    >
                      <span>
                        {active ? "✓ " : ""}
                        {q.label}
                      </span>
                      {q.meta && <span className="q-sz">{q.meta}</span>}
                    </button>
                  );
                })}
              </div>

              {extraChoices.length > 0 && (
                <details className="quant-accordion">
                  <summary>
                    All quantization formats ({extraChoices.length} more)
                    {selectedExtra ? ` · Selected: ${selectedExtra.label}` : ""}
                  </summary>
                  <div className="quant-pills" style={{ marginTop: 10 }}>
                    {extraChoices.map((q) => {
                      const active = quant === q.type;
                      return (
                        <button
                          key={q.type}
                          type="button"
                          className={`q-pill ${active ? "is-active" : ""}`}
                          onClick={() => setQuant(q.type)}
                        >
                          <span>
                            {active ? "✓ " : ""}
                            {q.label}
                          </span>
                          {q.meta && <span className="q-sz">{q.meta}</span>}
                        </button>
                      );
                    })}
                  </div>
                </details>
              )}

              <div className="apple-group-box">
                {format === "ollama" && (
                  <div className="g-row">
                    <div className="g-label">Ollama name</div>
                    <div>
                      <input
                        className="input input-sm"
                        style={{ maxWidth: 320 }}
                        placeholder={defaultSlug}
                        value={ollamaName}
                        onChange={(e) => setOllamaName(e.target.value)}
                      />
                    </div>
                    <code className="muted">ollama run {effectiveOllamaName}</code>
                  </div>
                )}
                <div className="g-row">
                  <div className="g-label">Calibration</div>
                  <label className="toggle-row">
                    <input
                      type="checkbox"
                      checked={imatrix}
                      onChange={(e) => setImatrix(e.target.checked)}
                    />
                    <span>Importance-matrix (imatrix) quantization calibration</span>
                  </label>
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={exportDisabled}
                    onClick={() =>
                      void launch("gguf", {
                        kind: "export",
                        format: "gguf",
                        ...targetRef,
                        quant,
                        ollama: format === "ollama" ? effectiveOllamaName : undefined,
                        imatrix,
                        ...overridePayload,
                      })
                    }
                  >
                    <IconExport size={14} />
                    {busy === "gguf"
                      ? "Exporting…"
                      : format === "ollama"
                        ? "Export & Add to Ollama"
                        : "Export GGUF"}
                  </button>
                </div>
              </div>
            </>
          )}

          {format === "mlx" && (
            <div className="apple-group-box">
              <div className="g-row">
                <div className="g-label">Precision</div>
                <div className="segmented segmented-sm">
                  <button
                    type="button"
                    className={`seg-btn ${mlxBits === "4" ? "is-active" : ""}`}
                    onClick={() => setMlxBits("4")}
                  >
                    4-bit (fastest)
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${mlxBits === "8" ? "is-active" : ""}`}
                    onClick={() => setMlxBits("8")}
                  >
                    8-bit (high fidelity)
                  </button>
                </div>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={exportDisabled}
                  onClick={() =>
                    void launch("mlx", {
                      kind: "export",
                      format: "mlx",
                      ...targetRef,
                      bits: mlxBits,
                      ...overridePayload,
                    })
                  }
                >
                  {busy === "mlx" ? "Exporting…" : "Export MLX"}
                </button>
              </div>
            </div>
          )}

          {format === "hub" && (
            <div className="apple-group-box">
              <div className="g-row">
                <div className="g-label">Hugging Face Hub</div>
                <div className="row-inline-gap">
                  <input
                    className="input input-sm"
                    style={{ maxWidth: 290 }}
                    placeholder="your-org/my-finetuned-model"
                    value={hfRepo}
                    onChange={(e) => setHfRepo(e.target.value)}
                  />
                  <label className="toggle-row">
                    <input
                      type="checkbox"
                      checked={hfPrivate}
                      onChange={(e) => setHfPrivate(e.target.checked)}
                    />
                    <span>Private</span>
                  </label>
                </div>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  disabled={exportDisabled || !hfRepo.trim()}
                  onClick={() =>
                    void launch("push", {
                      kind: "push",
                      ...targetRef,
                      repo: hfRepo.trim(),
                      private: hfPrivate,
                      ...overridePayload,
                    })
                  }
                >
                  {busy === "push" ? "Pushing…" : "Push to Hub"}
                </button>
              </div>

              <div className="g-row">
                <div className="g-label">LoRA Adapter</div>
                <div className="g-meta" style={{ marginTop: 0 }}>
                  Save lightweight adapter weights without merging the base checkpoint.
                </div>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={exportDisabled}
                  onClick={() =>
                    void launch("adapter", {
                      kind: "export",
                      format: "adapter",
                      ...targetRef,
                      ...overridePayload,
                    })
                  }
                >
                  {busy === "adapter" ? "Saving…" : "Export Adapter"}
                </button>
              </div>

              <div className="g-row">
                <div className="g-label">vLLM Serving</div>
                <div className="row-inline-gap">
                  <select
                    className="input input-sm"
                    style={{ width: 165 }}
                    value={vllmMethod}
                    onChange={(e) => setVllmMethod(e.target.value)}
                  >
                    <option value="fp8">FP8 (Ada / Hopper)</option>
                    <option value="awq">4-bit AWQ</option>
                  </select>
                  <span
                    className={`pill ${addonInstalled("vllm-export") ? "pill-good" : "pill-neutral"}`}
                  >
                    {addonInstalled("vllm-export") ? "Ready" : "1-Click Add-on"}
                  </span>
                </div>
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  disabled={exportDisabled}
                  onClick={() =>
                    void launch(
                      "vllm",
                      {
                        kind: "export",
                        format: "vllm",
                        ...targetRef,
                        method: vllmMethod,
                        ...overridePayload,
                      },
                      "vllm-export",
                    )
                  }
                >
                  {busy === "vllm"
                    ? "Exporting…"
                    : addonInstalled("vllm-export")
                      ? "Export vLLM"
                      : "Install & Export"}
                </button>
              </div>
            </div>
          )}
        </>
      ) : (
        <div className="grid-2">
          <section className="panel">
            <div className="panel-head">
              <h2>Merge Models</h2>
              <span className={`pill ${addonInstalled("merge") ? "pill-good" : "pill-neutral"}`}>
                {addonInstalled("merge") ? "Ready" : "1-Click Add-on"}
              </span>
            </div>
            <p className="muted">Combine checkpoints with SLERP, TIES, or DARE via mergekit.</p>
            <textarea
              className="input mono-area"
              rows={5}
              value={mergeConfig}
              onChange={(e) => setMergeConfig(e.target.value)}
            />
            <button
              type="button"
              className="btn btn-secondary"
              disabled={!mergeConfig.trim() || busy !== null}
              onClick={() =>
                void launch("merge", { kind: "merge", source_text: mergeConfig }, "merge")
              }
            >
              {busy === "merge"
                ? "Merging…"
                : addonInstalled("merge")
                  ? "Run Model Merge"
                  : "Install Merge Add-on & Run"}
            </button>
          </section>

          <section className="panel">
            <div className="panel-head">
              <h2>Remove Refusals</h2>
              <span className={`pill ${addonInstalled("heretic") ? "pill-good" : "pill-neutral"}`}>
                {addonInstalled("heretic") ? "Ready" : "1-Click Add-on"}
              </span>
            </div>
            <p className="muted">
              Apply directional abliteration (heretic) to reduce false refusals on a checkpoint.
            </p>
            <label className="field">
              <span>Model folder or Hugging Face ID</span>
              <input
                className="input"
                placeholder={job ? job.report : "Qwen/Qwen3-4B"}
                value={abliterateModel}
                onChange={(e) => setAbliterateModel(e.target.value)}
              />
            </label>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={(!abliterateModel.trim() && !job) || busy !== null}
              onClick={() =>
                void launch(
                  "abliterate",
                  { kind: "abliterate", model: abliterateModel.trim() || job?.report },
                  "heretic",
                )
              }
            >
              {busy === "abliterate"
                ? "Running…"
                : addonInstalled("heretic")
                  ? "Remove Refusals"
                  : "Install Add-on & Run"}
            </button>
          </section>
        </div>
      )}

      {recentExports.length > 0 && (
        <section className="panel panel-flush">
          <div className="panel-head panel-head-pad">
            <h2>Recent Exports &amp; Transforms</h2>
          </div>
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Kind</th>
                  <th>Status</th>
                  <th>Output Folder</th>
                </tr>
              </thead>
              <tbody>
                {recentExports.slice(0, 6).map((item) => (
                  <tr key={item.id}>
                    <td>
                      <strong>{item.kind}</strong>
                    </td>
                    <td>
                      {item.status === "finished" && item.exit_code === 0 ? (
                        <span className="status-inline status-good">
                          <IconCheck size={13} /> Done
                        </span>
                      ) : item.status === "finished" && item.exit_code !== 0 ? (
                        <span className="status-inline status-bad">
                          {item.cancelled ? "Stopped" : "Failed"}
                        </span>
                      ) : (
                        <span className="status-inline status-neutral">{item.status}</span>
                      )}
                    </td>
                    <td>
                      <code>{item.report}</code>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
