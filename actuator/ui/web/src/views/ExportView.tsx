import { useEffect, useState } from "react";
import type { ActuatorClient } from "../api";
import { IconCheck, IconExport } from "../components/Icons";
import type { AddonInfo, JobSummary } from "../types";

interface ExportViewProps {
  client: ActuatorClient;
  job: JobSummary | null;
  project: string;
  addons: AddonInfo[];
  recentExports: JobSummary[];
  onRequestAddon: (addonName: string, onReady?: () => void) => void;
  onJobStarted: (created: JobSummary) => void;
}

export function ExportView({
  client,
  job,
  project,
  addons,
  recentExports,
  onRequestAddon,
  onJobStarted,
}: ExportViewProps) {
  const [ggufTypes, setGgufTypes] = useState<{ type: string; label: string }[]>([]);
  const [quant, setQuant] = useState("q4_k_m");
  const [ollamaName, setOllamaName] = useState("");
  const [imatrix, setImatrix] = useState(false);
  const [mlxBits, setMlxBits] = useState("4");
  const [vllmMethod, setVllmMethod] = useState("fp8");
  const [hfRepo, setHfRepo] = useState("");
  const [hfPrivate, setHfPrivate] = useState(true);
  const [mergeConfig, setMergeConfig] = useState(
    "merge_method: slerp\ndtype: bfloat16\nbase_model: Qwen/Qwen3-4B\nmodels:\n  - model: Qwen/Qwen3-4B\n",
  );
  const [abliterateModel, setAbliterateModel] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    client
      .exportTypes()
      .then((res) => {
        setGgufTypes(res.gguf);
        if (res.default) setQuant(res.default);
      })
      .catch(() => {});
  }, [client]);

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

  return (
    <div className="workspace-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Export & Transform</h1>
          <p className="page-sub">
            Ship to Ollama, Apple Silicon MLX, vLLM, or Hugging Face Hub — or transform checkpoints
            with 1-click add-ons.
          </p>
        </div>
      </div>

      {!job && (
        <div className="banner banner-warn">
          Select a finished training run to export its weights, or use Merge / Remove Refusals on
          any model below.
        </div>
      )}
      {err && <div className="banner banner-bad">{err}</div>}

      <div className="grid-2">
        {/* Ollama / GGUF */}
        <section className="panel">
          <div className="panel-head">
            <h2>Ollama & GGUF</h2>
            <span className="pill">Auto-judged</span>
          </div>
          <p className="muted">
            Export quantized GGUF for Ollama, LM Studio, and llama.cpp with automatic quality checks.
          </p>
          <div className="stack-sm">
            <label className="field">
              <span>Quantization</span>
              <select className="input" value={quant} onChange={(e) => setQuant(e.target.value)}>
                {ggufTypes.length > 0 ? (
                  ggufTypes.map((g) => (
                    <option key={g.type} value={g.type}>
                      {g.type} {g.label ? `— ${g.label}` : ""}
                    </option>
                  ))
                ) : (
                  <>
                    <option value="q4_k_m">q4_k_m — Recommended 4-bit</option>
                    <option value="q8_0">q8_0 — High fidelity 8-bit</option>
                    <option value="f16">f16 — Unquantized 16-bit</option>
                  </>
                )}
              </select>
            </label>
            <label className="field">
              <span>Ollama model name (optional)</span>
              <input
                className="input"
                placeholder={`${project.toLowerCase().replace(/[^a-z0-9-]+/g, "-") || "my-model"}`}
                value={ollamaName}
                onChange={(e) => setOllamaName(e.target.value)}
              />
            </label>
            <label className="toggle-row">
              <input
                type="checkbox"
                checked={imatrix}
                onChange={(e) => setImatrix(e.target.checked)}
              />
              <span>Importance-matrix (imatrix) calibration</span>
            </label>
            <button
              type="button"
              className="btn btn-primary"
              disabled={!job || busy !== null}
              onClick={() =>
                void launch("gguf", {
                  kind: "export",
                  format: "gguf",
                  ...targetRef,
                  quant,
                  ollama: ollamaName.trim() || undefined,
                  imatrix,
                  export_anyway: true,
                })
              }
            >
              <IconExport size={14} />
              {busy === "gguf" ? "Exporting..." : ollamaName.trim() ? "Export & Add to Ollama" : "Export GGUF"}
            </button>
          </div>
        </section>

        {/* MLX & Adapter */}
        <section className="panel">
          <div className="panel-head">
            <h2>Apple Silicon MLX & Adapter</h2>
          </div>
          <p className="muted">
            Export quantized MLX weights for native Mac inference or save a lightweight LoRA adapter.
          </p>
          <div className="stack-sm">
            <label className="field">
              <span>MLX quantization bits</span>
              <select
                className="input"
                value={mlxBits}
                onChange={(e) => setMlxBits(e.target.value)}
              >
                <option value="4">4-bit (smallest & fastest on Apple Silicon)</option>
                <option value="8">8-bit (near-lossless)</option>
              </select>
            </label>
            <div className="btn-group">
              <button
                type="button"
                className="btn btn-secondary"
                disabled={!job || busy !== null}
                onClick={() =>
                  void launch("mlx", {
                    kind: "export",
                    format: "mlx",
                    ...targetRef,
                    bits: mlxBits,
                    export_anyway: true,
                  })
                }
              >
                {busy === "mlx" ? "Exporting..." : "Export MLX"}
              </button>
              <button
                type="button"
                className="btn btn-secondary"
                disabled={!job || busy !== null}
                onClick={() =>
                  void launch("adapter", {
                    kind: "export",
                    format: "adapter",
                    ...targetRef,
                    export_anyway: true,
                  })
                }
              >
                {busy === "adapter" ? "Saving..." : "Export Adapter"}
              </button>
            </div>
          </div>
        </section>

        {/* vLLM Quantization */}
        <section className="panel">
          <div className="panel-head">
            <h2>vLLM Serving Quantization</h2>
            <span className={`pill ${addonInstalled("vllm-export") ? "pill-good" : "pill-neutral"}`}>
              {addonInstalled("vllm-export") ? "Add-on Ready" : "1-Click Add-on"}
            </span>
          </div>
          <p className="muted">
            Produce compressed FP8 or 4-bit AWQ checkpoints ready for high-throughput vLLM serving.
          </p>
          <div className="stack-sm">
            <label className="field">
              <span>Compression scheme</span>
              <select
                className="input"
                value={vllmMethod}
                onChange={(e) => setVllmMethod(e.target.value)}
              >
                <option value="fp8">FP8 (Ada / Hopper / Blackwell GPUs)</option>
                <option value="awq">4-bit AWQ (wide GPU compatibility)</option>
              </select>
            </label>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={!job || busy !== null}
              onClick={() =>
                void launch(
                  "vllm",
                  {
                    kind: "export",
                    format: "vllm",
                    ...targetRef,
                    method: vllmMethod,
                    export_anyway: true,
                  },
                  "vllm-export",
                )
              }
            >
              {busy === "vllm"
                ? "Exporting..."
                : addonInstalled("vllm-export")
                  ? "Export for vLLM"
                  : "Install vLLM Add-on & Export"}
            </button>
          </div>
        </section>

        {/* Hugging Face Hub Push */}
        <section className="panel">
          <div className="panel-head">
            <h2>Push to Hugging Face Hub</h2>
          </div>
          <p className="muted">
            Publish your trained weights or adapter directly to a Hugging Face model repository.
          </p>
          <div className="stack-sm">
            <label className="field">
              <span>Repository (username/model-name)</span>
              <input
                className="input"
                placeholder="your-org/my-finetuned-qwen3"
                value={hfRepo}
                onChange={(e) => setHfRepo(e.target.value)}
              />
            </label>
            <label className="toggle-row">
              <input
                type="checkbox"
                checked={hfPrivate}
                onChange={(e) => setHfPrivate(e.target.checked)}
              />
              <span>Create as private repository</span>
            </label>
            <button
              type="button"
              className="btn btn-secondary"
              disabled={!job || !hfRepo.trim() || busy !== null}
              onClick={() =>
                void launch("push", {
                  kind: "push",
                  ...targetRef,
                  repo: hfRepo.trim(),
                  private: hfPrivate,
                  export_anyway: true,
                })
              }
            >
              {busy === "push" ? "Pushing..." : "Push to Hub"}
            </button>
          </div>
        </section>

        {/* Model Merge (mergekit) */}
        <section className="panel">
          <div className="panel-head">
            <h2>Merge Models</h2>
            <span className={`pill ${addonInstalled("merge") ? "pill-good" : "pill-neutral"}`}>
              {addonInstalled("merge") ? "Add-on Ready" : "1-Click Add-on"}
            </span>
          </div>
          <p className="muted">
            Blend checkpoints using SLERP, TIES, or DARE via mergekit without leaving the studio.
          </p>
          <div className="stack-sm">
            <textarea
              className="input mono-area"
              rows={4}
              value={mergeConfig}
              onChange={(e) => setMergeConfig(e.target.value)}
            />
            <button
              type="button"
              className="btn btn-secondary"
              disabled={!mergeConfig.trim() || busy !== null}
              onClick={() =>
                void launch(
                  "merge",
                  { kind: "merge", source_text: mergeConfig },
                  "merge",
                )
              }
            >
              {busy === "merge"
                ? "Merging..."
                : addonInstalled("merge")
                  ? "Run Model Merge"
                  : "Install Merge Add-on & Run"}
            </button>
          </div>
        </section>

        {/* Remove Refusals (heretic) */}
        <section className="panel">
          <div className="panel-head">
            <h2>Remove Refusals</h2>
            <span className={`pill ${addonInstalled("heretic") ? "pill-good" : "pill-neutral"}`}>
              {addonInstalled("heretic") ? "Add-on Ready" : "1-Click Add-on"}
            </span>
          </div>
          <p className="muted">
            Apply directional abliteration to remove unnecessary refusals from a checkpoint.
          </p>
          <div className="stack-sm">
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
                  {
                    kind: "abliterate",
                    model: abliterateModel.trim() || job?.report,
                  },
                  "heretic",
                )
              }
            >
              {busy === "abliterate"
                ? "Running..."
                : addonInstalled("heretic")
                  ? "Remove Refusals"
                  : "Install Refusal Removal Add-on"}
            </button>
          </div>
        </section>
      </div>

      {recentExports.length > 0 && (
        <section className="panel">
          <h2>Recent Exports & Transforms</h2>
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
                      ) : (
                        item.status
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
