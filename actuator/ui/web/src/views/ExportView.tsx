// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { CopyButton } from "../chat/Markdown";
import { useKindOptions } from "../components/KindOptions";
import { IconCheck, IconChevronRight } from "../components/Icons";
import { canInvoke, openExternal } from "../desktop";
import { listedValues, optionMap } from "../settings";
import { useEffect, useMemo, useRef, useState } from "react";
import { useApp, usePrimary } from "../context";
import { PathAction } from "../components/PathAction";
import { DownloadButton } from "../components/Download";
import { belongsTo, busyForRemoval, countsSentence, readRun, runName } from "../run";
import { formatBytes, formatWhen, productName, stripPaths } from "../strings";
import { Failure, type Where } from "../components/Refusal";
import { ApiError } from "../api";
import type { AddonInfo, ExportEntry, ExportOptions, HarnessArtifactInfo, HarnessVerdictSummary, JobSummary, TrainOption } from "../types";
import {
  addonReady,
  defaultTarget,
  machineMemoryGb,
  MLX_SIZES,
  mlxSize,
  newStep,
  onAppleSilicon,
  OPTION_OF,
  percent,
  pipelineRoot,
  pipelineYaml,
  recipeName,
  shrinkStep,
  SIMPLE_KEYS,
  stageDetail,
  stageKeys,
  stageTitle,
  stepAddon,
  targetBlocked,
  TARGETS,
  VLLM_SCHEMES,
  withMerge,
  type Step,
  type Target,
} from "../compress";
import { installLabel } from "../components/AddonSheet";
import { QualityText, RunFileRow, useQuality } from "../components/ExportQuality";
import { reasoningRows, reasoningWords, ReasoningWarning } from "../components/Reasoning";
import { CheckResult, useJobDocuments, usePipelineCheck } from "../components/Shrink";
import { SettingControl } from "../components/SettingControl";
import { words } from "../strings";

interface ExportViewProps {
  job: JobSummary;
  /** Open with Push to Hugging Face in view (the Run menu's Push). */
  focus: "push" | null;
  onFocused: () => void;
}

const STATE_WORDS: Record<ExportOptions["state"], { word: string; tone: string }> = {
  ready: { word: "Ready", tone: "is-good" },
  held: { word: "Held back", tone: "is-warn" },
  blocked: { word: "Held back by its checks", tone: "is-bad" },
  unverified: { word: "Record does not verify", tone: "is-bad" },
  no_model: { word: "No model to export", tone: "is-bad" },
};

function slug(text: string): string {
  return text.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 60);
}

/** A name Ollama takes, `[[host/]namespace/]model[:tag]`: the rule the export itself checks
 * (`quantize._OLLAMA_NAME`, after Ollama's own), so a name it would refuse is said here first. */
const OLLAMA_PART = "[A-Za-z0-9_][A-Za-z0-9_.\\-]{0,79}";
const OLLAMA_NAME = new RegExp(
  `^(?:(?:(?:[A-Za-z]+://)?[A-Za-z0-9_][A-Za-z0-9_.:\\-]{0,349}/)?[A-Za-z0-9_][A-Za-z0-9_\\-]{0,79}/)?${OLLAMA_PART}(?::${OLLAMA_PART})?$`,
);

/** One model's name as Ollama lists it: without its default registry, with its default tag. */
function ollamaKey(name: string): string {
  const n = name.trim().toLowerCase().replace(/^(?:[a-z]+:\/\/)?registry\.ollama\.ai\/library\//, "");
  const last = n.slice(n.lastIndexOf("/") + 1);
  return last.includes(":") ? n : `${n}:latest`;
}

/** The "Add to Ollama" way out: its request names the model Ollama is to have. */
const addsToOllama = (entry: ExportEntry) => typeof entry.request.ollama === "string";

/** The fields an export request names its way out by (the server's export options' `request`). */
const WAY_OUT = [
  "gguf",
  "lora_gguf",
  "lora_dtype",
  "base_gguf",
  "quant",
  "ollama",
  "merged",
  "mlx",
  "q_bits",
  "q_mode",
  "quant_predicate",
  "torchao",
  "vllm",
  "algorithm",
  "adapter",
  "target_vram",
  "max_kld",
];

/** The forms `actuator export` writes, by their flags (`jobs.FORMATS`). */
const FORMS = ["gguf", "lora-gguf", "merged", "torchao", "vllm", "mlx", "adapter"];

/** Whether an export job writes a direct llama.cpp --lora GGUF adapter (not a standalone full-model GGUF). */
function isLoraGgufJob(job: JobSummary): boolean {
  const r = (job.request || {}) as Record<string, unknown>;
  return (
    r.lora_gguf === true ||
    r.format === "lora-gguf" ||
    (job.command || []).includes("--lora-gguf")
  );
}

/** An export job's own words: the label of the way out it took, as the server lists it; else
 * what it wrote, from its request and the command it ran (which always names its form, `format`
 * or the server's default included). */
export function exportLabel(job: JobSummary, ways: ExportEntry[]): string {
  const r = (job.request || {}) as Record<string, unknown>;
  if (job.kind === "push") return `Pushed to ${typeof r.repo === "string" ? r.repo : "Hugging Face"}`;
  const way = ways.find((e) => WAY_OUT.every((k) => (e.request[k] ?? null) === (r[k] ?? null)));
  if (way) return way.label;
  if (typeof r.ollama === "string") return `Ollama, ${r.ollama}`;
  if (isLoraGgufJob(job)) {
    const dtype = typeof r.lora_dtype === "string" && r.lora_dtype.trim() ? r.lora_dtype.trim().toLowerCase() : "q8_0";
    return dtype !== "q8_0" ? `GGUF LoRA Adapter (${dtype.toUpperCase()})` : "GGUF LoRA Adapter (llama.cpp --lora)";
  }
  const ran = (job.command || []).find((w) => FORMS.includes(w.replace(/^--/, "")) && w.startsWith("--"));
  const form =
    FORMS.find((f) => {
      const key = f.replace(/-/g, "_");
      return (r[f] !== undefined && r[f] !== null && r[f] !== false) || (r[key] !== undefined && r[key] !== null && r[key] !== false);
    }) ?? (ran ? ran.slice(2) : null);
  const level = r.quant;
  const trimmed = r.trim_vocab != null && r.trim_vocab !== false && r.trim_vocab !== "" ? ", vocabulary trimmed" : "";
  if (form === "gguf" && typeof r.target_vram === "string") return `GGUF, sized to fit ${r.target_vram.replace(/(\d)([A-Za-z])/, "$1 $2")}${trimmed}`;
  if (form === "gguf") return `${typeof level === "string" ? `GGUF ${level.toUpperCase()}` : "GGUF"}${trimmed}`;
  if (form === "mlx") {
    if (r.quant_predicate === "mixed_4_6") return "MLX, Mixed 4/6-bit";
    if (typeof r.quant_predicate === "string" && r.quant_predicate) return `MLX, ${r.quant_predicate.replace(/_/g, " ")}`;
    if (typeof r.q_mode === "string" && r.q_mode && r.q_mode !== "affine") return `MLX, ${r.q_mode.toUpperCase()}`;
    return typeof r.q_bits === "number" ? `MLX, ${r.q_bits}-bit` : "MLX";
  }
  if (form === "torchao") return typeof r.torchao === "string" ? `torchao ${r.torchao}` : "torchao";
  if (form === "vllm") {
    const algo =
      typeof r.algorithm === "string" && r.algorithm && r.algorithm !== "rtn"
        ? r.algorithm === "autoround"
          ? "AutoRound"
          : r.algorithm.toUpperCase()
        : null;
    const scheme = typeof r.vllm === "string" ? r.vllm : null;
    return ["vLLM", algo, scheme].filter(Boolean).join(" ");
  }
  if (form === "merged") return "Hugging Face model, merged";
  if (form === "adapter") return "LoRA adapter";
  return form ? productName(form) : "Export";
}

/** A finished GGUF export's comparison with the full-size model, under its name in the list. */
function ExportQualityLine({ job }: { job: JobSummary }) {
  // A full-size file is the model it would be compared with, and a direct llama.cpp --lora GGUF
  // adapter is not a standalone full-model GGUF expecting standalone KLD: nothing to say under it.
  const asked = job.request?.quant;
  const level = typeof asked === "string" ? asked.toLowerCase() : null;
  const fullSize = level !== null && ["f16", "bf16", "f32"].includes(level);
  const loraGguf = isLoraGgufJob(job);
  // Sized to a memory asked (its name says which), or to a quality floor alone.
  const sizedTo = typeof job.request?.target_vram === "string" && job.request.target_vram.trim() !== "";
  return <QualityText quality={useQuality(fullSize || loraGguf ? null : job)} sizedTo={sizedTo} />;
}

/** Who a bundle is marked for (`acl_scope`: public, org, tenant:<id>, group:<id>), in words. */
function accessWords(scope: string): string {
  if (scope === "public") return "Anyone";
  if (scope === "org") return "Your organization";
  const [kind, id] = scope.split(":", 2);
  if (kind === "tenant" && id) return `Tenant ${id}`;
  if (kind === "group" && id) return `Group ${id}`;
  return scope;
}

function sharePct(value: number): string {
  const p = Math.round(value * 1000) / 10;
  return `${Number.isInteger(p) ? p.toFixed(0) : p.toFixed(1)}%`;
}

/** An agent-harness run's result: the improved harness (its changed files and their diff), or the
 * bundle of the trained adapter, those changes and the verdict; what the verdict said of it, its
 * reasoning setting, and how to use it. */
function HarnessArtifactPanel({
  jobId,
  artifact,
  verdict,
  outcome,
  shipGateBlocksExport,
  optsState,
  onPathError,
}: {
  jobId: string;
  artifact: HarnessArtifactInfo;
  verdict: HarnessVerdictSummary | null;
  outcome: string | null;
  shipGateBlocksExport: boolean;
  optsState: ExportOptions["state"];
  onPathError: (msg: string) => void;
}) {
  const { client, say, fail } = useApp();
  const [downloading, setDownloading] = useState(false);
  const adapter = artifact.kind === "bundle" && artifact.has_adapter;
  const patch = artifact.kind === "harness_patch" || artifact.has_harness_patch;
  const title = adapter && patch ? "Trained Model + Improved Harness" : adapter ? "Trained Model for the Harness" : "Improved Agent Harness";
  const isTampered =
    artifact.verified === false ||
    optsState === "unverified" ||
    (Array.isArray(artifact.integrity_problems) && artifact.integrity_problems.length > 0);
  const isArchiveUnsealed = !isTampered && artifact.archive_sealed === false;
  const isVerified =
    !isTampered &&
    (artifact.verified === true || (artifact.verified === undefined && optsState === "ready"));
  const what =
    artifact.kind === "bundle"
      ? `${[adapter ? "the trained adapter" : null, patch ? "the harness changes" : null, artifact.has_verdict ? "the verdict" : null].filter(Boolean).join(", ").replace(/, ([^,]*)$/, " and $1")} in one folder, checked against its record`
      : artifact.engine === "skillopt"
        ? isArchiveUnsealed
          ? "The agent's new skills"
          : "The agent's new skills, checked against its record"
        : isArchiveUnsealed
          ? "The agent's new instructions"
          : "The agent's new instructions, checked against its record";
  const diffLines = artifact.diff_text ? artifact.diff_text.split("\n") : [];
  const warning = artifact.reasoning_warning ?? verdict?.reasoning_warning ?? null;
  const trained = artifact.trained_reasoning ?? verdict?.trained_reasoning ?? null;
  const trainedWords = reasoningWords(trained);
  const files = artifact.changed_files;
  const manifestFiles = Array.isArray(artifact.files) ? artifact.files : [];
  const downloadLabel = artifact.kind === "harness_patch" ? "Download Patch (.zip)" : "Download Bundle (.zip)";

  const startDownload = async () => {
    if (isTampered || isArchiveUnsealed || shipGateBlocksExport) return;
    setDownloading(true);
    try {
      const url = await client.artifactUrl(jobId);
      if (canInvoke()) {
        await openExternal(url);
        say("The download opens in your web browser.", "neutral");
      } else {
        const link = document.createElement("a");
        link.href = url;
        link.setAttribute("download", "");
        link.rel = "noopener";
        document.body.appendChild(link);
        link.click();
        link.remove();
      }
    } catch (err) {
      fail(err, { failed: "Can't download bundle" });
    } finally {
      setDownloading(false);
    }
  };

  const use = [
    patch && files.length > 0
      ? `Replace your agent's ${files.join(", ")} with the ${files.length === 1 ? "copy" : "copies"} in ${/[\\/]harness_patch$/.test(artifact.path) ? "this folder" : "its harness_patch folder"}; the changes are shown below.`
      : null,
    adapter ? `Load the adapter folder onto the same starting model${trainedWords ? `, and run it with ${trainedWords}` : ""}.` : null,
  ].filter(Boolean);

  return (
    <section className="panel" aria-label={title}>
      <div className="panel-head">
        <div>
          <h2>{title}</h2>
          <p className="muted">{[what[0].toUpperCase() + what.slice(1), artifact.size_bytes != null ? formatBytes(artifact.size_bytes) : null].filter(Boolean).join(" · ")}</p>
        </div>
        <div className="head-actions">
          {isTampered ? (
            <button
              type="button"
              className="btn btn-sm"
              disabled
              title="Download disabled: integrity verification failed"
            >
              {downloadLabel}
            </button>
          ) : isArchiveUnsealed ? (
            <button
              type="button"
              className="btn btn-sm"
              disabled
              title="Created without per-file SHA-256 digests — inspect files on disk"
            >
              {downloadLabel}
            </button>
          ) : isVerified && !shipGateBlocksExport ? (
            <button
              type="button"
              className="btn btn-sm btn-primary"
              disabled={downloading}
              title="Download a verified .zip archive"
              onClick={() => void startDownload()}
            >
              {downloading ? "Preparing…" : downloadLabel}
            </button>
          ) : null}
          <PathAction path={artifact.path} onError={onPathError} />
          {artifact.diff_text && <CopyButton text={artifact.diff_text} label="Copy Changes" className="btn btn-sm" />}
        </div>
      </div>

      {isTampered && (
        <div className="banner banner-bad" role="alert">
          <strong>Integrity check failed — download disabled.</strong>{" "}
          Files in this {artifact.kind === "harness_patch" ? "patch" : "bundle"} no longer match their recorded SHA-256 digests.
          {Array.isArray(artifact.integrity_problems) && artifact.integrity_problems.length > 0 && (
            <ul className="refusal-list">
              {artifact.integrity_problems.map((p, i) => (
                <li key={i}>{stripPaths(p)}</li>
              ))}
            </ul>
          )}
        </div>
      )}

      {isArchiveUnsealed && (
        <div className="banner banner-note" role="note">
          Created without per-file SHA-256 digests — inspect files on disk.
        </div>
      )}

      <ReasoningWarning warning={warning} trained={trained} />
      {verdict && outcome !== "better" && (
        <div className={`banner ${outcome === "worse" ? "banner-bad" : "banner-note"}`} role="note">
          {outcome === "worse"
            ? "The verdict found this made the agent worse on the held-back tasks, so do not use it."
            : outcome === "same"
              ? "The verdict found no change on the held-back tasks."
              : verdict.infra_errors > 0
                ? `The verdict could not tell whether this helps: ${verdict.infra_errors === 1 ? "one try" : `${verdict.infra_errors} tries`} hit a setup error rather than a real pass or fail. Fix the setup and judge it again before you rely on it.`
                : "The verdict could not tell whether this helps: too few held-back tasks, or too small a difference. Run it on more tasks before you rely on it."}
        </div>
      )}

      <dl className="facts">
        {verdict && (
          <div className="facts-row">
            <dt>On held-back tasks</dt>
            <dd>
              {sharePct(verdict.candidate_avg_at_k)} of tries passed, against {sharePct(verdict.base_avg_at_k)} before
            </dd>
          </div>
        )}
        {files.length > 0 && (
          <div className="facts-row">
            <dt>Changed files</dt>
            <dd className="mono">{files.join(", ")}</dd>
          </div>
        )}
        {reasoningRows(trained, verdict?.evaluated_reasoning).map(([label, value]) => (
          <div key={label} className="facts-row">
            <dt>{label}</dt>
            <dd>{value}</dd>
          </div>
        ))}
        {use.length > 0 && (
          <div className="facts-row">
            <dt>How to use it</dt>
            <dd>{use.join(" ")}</dd>
          </div>
        )}
        {typeof artifact.dev_score_before === "number" && typeof artifact.dev_score_after === "number" && (
          <div className="facts-row">
            <dt>On tuning tasks</dt>
            <dd>
              {sharePct(artifact.dev_score_before)} → <strong>{sharePct(artifact.dev_score_after)}</strong>
              <p className="facts-prose">The separate tasks each change was checked on before it was kept, which is why this can differ from the verdict.</p>
            </dd>
          </div>
        )}
        {artifact.acl_scope && (
          <div className="facts-row">
            <dt>Marked for</dt>
            <dd>{accessWords(artifact.acl_scope)}</dd>
          </div>
        )}
        {artifact.bundle_sha256 && (
          <div className="facts-row">
            <dt>Fingerprint</dt>
            <dd className="mono" title={artifact.bundle_sha256}>
              {artifact.bundle_sha256.slice(0, 16)}…
            </dd>
          </div>
        )}
      </dl>

      {manifestFiles.length > 0 && (
        <details className="fold pb-manifest-fold">
          <summary>
            <IconChevronRight size={13} className="fold-caret" />
            {artifact.kind === "harness_patch" ? "Patch Contents" : "Bundle Contents"} ({manifestFiles.length}{" "}
            {manifestFiles.length === 1 ? "file" : "files"})
          </summary>
          <div className="table-wrap">
            <table className="table table-compact">
              <thead>
                <tr>
                  <th>Path</th>
                  <th className="num">Size</th>
                  <th>SHA-256</th>
                </tr>
              </thead>
              <tbody>
                {manifestFiles.map((entry) => (
                  <tr key={entry.path}>
                    <td className="mono">{entry.path}</td>
                    <td className="num muted">{formatBytes(entry.size_bytes)}</td>
                    <td className="mono pb-sha-cell" title={entry.sha256}>
                      {!isTampered && !isArchiveUnsealed && artifact.verified !== false && Boolean(entry.sha256) && (
                        <span className="tone-good pb-sha-tick" aria-label="SHA-256 verified">
                          <IconCheck size={13} />
                        </span>
                      )}
                      <span>{entry.sha256 ? `${entry.sha256.slice(0, 12)}…` : "—"}</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}

      {diffLines.length > 0 && (
        <div className="diff-wrap">
          <div className="diff-head">
            <span>The changes</span>
          </div>
          <pre className="diff-view" aria-label="The harness changes">
            <span className="diff-body">
              {diffLines.map((line, i) => {
                const cls = line.startsWith("+++") || line.startsWith("---")
                  ? "diff-meta"
                  : line.startsWith("+")
                    ? "diff-add"
                    : line.startsWith("-")
                      ? "diff-del"
                      : line.startsWith("@@")
                        ? "diff-hunk"
                        : "";
                return (
                  <span key={i} className={`diff-line ${cls}`}>
                    {line}
                    {"\n"}
                  </span>
                );
              })}
            </span>
          </pre>
        </div>
      )}
    </section>
  );
}

export function ExportView({ job, focus, onFocused }: ExportViewProps) {
  const { client, doctor, jobs, go, upsertJob, ask, everySetting, openRun, usable, removeRun } = useApp();
  const reading = readRun(job);
  const [opts, setOpts] = useState<ExportOptions | null>(null);
  const [optsError, setOptsError] = useState<unknown>(null);
  const [busy, setBusy] = useState<string | null>(null);
  // A refused export or push, with the add-on it needs (llama.cpp's tools, vLLM Quantization) offered.
  const [error, setError] = useState<{ error: unknown; where: Where } | null>(null);
  const [hub, setHub] = useState<{ saved: boolean; name: string | null } | null>(null);
  // Signing in cannot be read here (Hugging Face's library not installed yet): its refusal, not "sign in".
  const [hubError, setHubError] = useState<unknown>(null);
  const [repo, setRepo] = useState("");
  const [privateRepo, setPrivateRepo] = useState(true);
  const pushRef = useRef<HTMLElement | null>(null);
  const repoRef = useRef<HTMLInputElement | null>(null);

  // Asked again once an add-on can be used: the ways out an install brings are then offered.
  useEffect(() => {
    let live = true;
    setError(null);
    client.exportOptions(job.id).then(
      (o) => live && (setOpts(o), setOptsError(null)),
      (err) => live && setOptsError(err),
    );
    client.hubToken().then(
      (h) => {
        if (!live) return;
        setHub(h);
        setHubError(null);
        if (h.name && job.project) setRepo((prev) => prev || `${h.name}/${slug(job.project!)}`);
      },
      (err) => live && (setHub(null), setHubError(err)),
    );
    return () => {
      live = false;
    };
  }, [client, job.id, job.project, usable]);

  useEffect(() => {
    if (focus !== "push") return;
    pushRef.current?.scrollIntoView({ block: "start", behavior: "smooth" });
    repoRef.current?.focus();
    onFocused();
  }, [focus, onFocused]);

  const exports = useMemo(
    () =>
      jobs
        .filter((j) => (j.kind === "export" || j.kind === "push") && belongsTo(j, job, jobs))
        .sort((a, b) => b.created_at.localeCompare(a.created_at)),
    [jobs, job],
  );

  // Smaller copies made from this run: pipelines whose model is this run's (Make a Smaller Copy
  // below, or Shrink a Model with this run chosen), and each Resume of one; each is a run of its
  // own in the project, listed as the project lists it.
  const copies = useMemo(
    () =>
      jobs
        .filter((j) => (pipelineRoot(j, jobs)?.request || {}).model === job.report)
        .sort((a, b) => b.created_at.localeCompare(a.created_at)),
    [jobs, job],
  );

  const pushOptions = useKindOptions("push");
  const pushListed = optionMap(pushOptions.options);
  const held = opts?.state === "held";
  const canExport = opts?.state === "ready" || held;

  // The name the model gets in Ollama: the server's default for this run until the person types another.
  const ollamaDefault = useMemo(() => {
    const entry = opts?.main.find(addsToOllama);
    return entry ? String(entry.request.ollama) : null;
  }, [opts]);
  const [ollamaName, setOllamaName] = useState<string | null>(null);
  const name = (ollamaName ?? ollamaDefault ?? "").trim();
  const nameOk = OLLAMA_NAME.test(name);
  const taken = nameOk && (opts?.ollama?.names ?? []).some((n) => ollamaKey(n) === ollamaKey(name));

  const askReplace = (model: string, replace: () => void) =>
    ask({
      title: `Replace ${model} in Ollama?`,
      message: `Ollama already has a model named ${model}. Adding this one under the same name replaces it, and the model Ollama has under that name now is gone. To keep both, choose Cancel and type another name.`,
      confirm: "Replace It",
      danger: true,
      run: replace,
    });

  const start = async (entry: ExportEntry, anyway: boolean, replace = false) => {
    setBusy(entry.id);
    setError(null);
    const body: Record<string, unknown> = { ...entry.request };
    if (addsToOllama(entry)) {
      body.ollama = name;
      if (replace) body.ollama_replace = true;
    }
    try {
      if (job.project && body.project === undefined) body.project = job.project;
      if (anyway) body.export_anyway = true;
      upsertJob(await client.createJob(body));
    } catch (err) {
      // Ollama gained a model of that name since the list was read: asked, as when it was listed.
      if (err instanceof ApiError && err.code === "ollama_name_taken" && addsToOllama(entry) && !replace) {
        askReplace(name, () => void start(entry, anyway, true));
      } else {
        setError({ error: err, where: { failed: "Can't export" } });
      }
    } finally {
      setBusy(null);
    }
  };
  const choose = (entry: ExportEntry) => {
    if (addsToOllama(entry) && !nameOk) return;
    const named = (anyway: boolean) => (addsToOllama(entry) && taken ? askReplace(name, () => void start(entry, anyway, true)) : void start(entry, anyway));
    if (!held) return named(false);
    ask({
      title: "Export a model that was held back?",
      message: opts?.reason ? stripPaths(opts.reason) : "This model was held back from export.",
      confirm: "Export Anyway",
      danger: true,
      run: () => named(true),
    });
  };

  const push = async (anyway: boolean) => {
    setBusy("push");
    setError(null);
    try {
      // Only the names the server lists for push are sent; the run, the project and the person's
      // choice to push a held-back model are the job's own fields, sent whether or not it lists them.
      const body: Record<string, unknown> = {
        kind: "push",
        job: job.id,
        // The command line takes `--public` (private is its default); an older list may name `private` instead.
        ...listedValues({ repo: repo.trim(), private: privateRepo, public: privateRepo ? undefined : true }, pushOptions.options),
      };
      if (anyway) body.export_anyway = true;
      if (job.project) body.project = job.project;
      upsertJob(await client.createJob(body));
    } catch (err) {
      setError({ error: err, where: { failed: "Can't push" } });
    } finally {
      setBusy(null);
    }
  };

  const first = canExport && opts?.main[0] ? opts.main[0] : null;
  usePrimary(first ? first.label : null, () => first && choose(first), busy ? "Starting…" : first && addsToOllama(first) && !nameOk ? "Choose a name Ollama takes" : null);

  const harnessArt = opts?.harness_artifact ?? null;
  const hasModelWays = Boolean(opts && (opts.main.length > 0 || opts.more.length > 0));
  const hasModelForPush = Boolean(opts && (hasModelWays || !harnessArt));
  const stateWords = opts ? STATE_WORDS[opts.state] : null;
  const counts = reading.counts;
  const hasMlxOption = opts != null && [...opts.main, ...opts.more].some((e) => e.id === "mlx" || e.id.startsWith("mlx-"));
  const mlxBlocked =
    opts != null &&
    onAppleSilicon(doctor) &&
    !hasMlxOption &&
    (opts.reason?.includes("MLX is not offered") || (job.kind === "convert" && opts.main.length > 0))
      ? "Its custom full-attention layer placement is not a fixed interval that Apple's MLX can load."
      : null;
  // The GGUF file a recipe's run exported itself (its `export.format: gguf`), listed with its exports.
  const runQuality = useQuality(["train", "recipe", "resume"].includes(job.kind) ? job : null);
  const madeByRecipe = Boolean(runQuality && runQuality.state !== "none" && runQuality.files.length > 0);

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>Export</h1>
          <p className="subline">
            {job.project} · {runName(job)}
            {counts ? ` · ${countsSentence(counts, reading.outcome)}` : ""}
          </p>
        </div>
        <div className="head-actions">
          {/* The run's verdict beside how it can be exported; the server's export state is the only gate. */}
          {reading.outcome && <span className={`pill-status is-${reading.tone}`}>{reading.word}</span>}
          {stateWords && <span className={`pill-status ${stateWords.tone}`}>{stateWords.word}</span>}
        </div>
      </header>

      {optsError !== null && <Failure error={optsError} where={{ failed: "Can't list the ways to export" }} />}
      {/* Why it is held back or cannot be exported; a ready run's reason is said with its ways out. */}
      {opts?.reason && opts.state !== "ready" && (
        <div className={`banner ${held ? "banner-warn" : "banner-bad"}`}>{stripPaths(opts.reason)}</div>
      )}
      {error !== null && <Failure error={error.error} where={error.where} />}

      {opts && harnessArt && (canExport || harnessArt.verified === false) && (
        <HarnessArtifactPanel
          jobId={job.id}
          artifact={harnessArt}
          verdict={reading.unverified ? null : job.harness_verdict ?? null}
          outcome={reading.outcome}
          shipGateBlocksExport={opts.state === "held" || opts.state === "blocked" || opts.state === "unverified"}
          optsState={opts.state}
          onPathError={(text) => setError({ error: new Error(text), where: { failed: "Can't open the folder" } })}
        />
      )}

      {opts && canExport && hasModelWays && (
        <>
          <div className="section-head">
            <h2>Ways Out</h2>
          </div>
          {/* Ready: why a way out is not offered here (Ollama not installed, no merging here), where the ways are chosen. */}
          {opts.reason && opts.state === "ready" && <div className="banner banner-note">{stripPaths(opts.reason)}</div>}
          <div className="export-cards">
            {opts.main.map((e) => (
              <div key={e.id} className="export-card">
                <strong>{e.label}</strong>
                <span className="muted">
                  {e.size_bytes != null
                    ? `About ${formatBytes(e.size_bytes)}`
                    : e.id === "lora-gguf"
                      ? "Loads in llama.cpp with --lora (no 16-bit base required)"
                      : ""}
                </span>
                {addsToOllama(e) && (
                  <div className="export-name">
                    <label className="muted" htmlFor="ollama-name">
                      Name in Ollama
                    </label>
                    <input id="ollama-name" className="input input-sm mono" spellCheck={false} value={ollamaName ?? ollamaDefault ?? ""} onChange={(ev) => setOllamaName(ev.target.value)} />
                    {!nameOk ? (
                      // Which characters Ollama refuses, and that an empty name adds nothing (the rule above, `OLLAMA_NAME`).
                      <span className="tone-bad">
                        {name
                          ? "Ollama refuses spaces and any character but letters, digits, _, - and . (up to 80 of them, starting with a letter, a digit or _; an owner/ in front and a :tag at the end are allowed too)."
                          : "Type a name: without one, it cannot be added to Ollama."}
                      </span>
                    ) : taken ? (
                      <span className="tone-warn">Ollama already has a model with this name: you are asked before it is replaced.</span>
                    ) : null}
                    {nameOk && (
                      <span className="export-run">
                        <code>ollama run {name}</code>
                        <button type="button" className="link" onClick={() => void navigator.clipboard.writeText(`ollama run ${name}`)}>
                          Copy
                        </button>
                      </span>
                    )}
                  </div>
                )}
                <button type="button" className={`btn ${e === first ? "btn-primary" : ""}`} disabled={busy !== null || (addsToOllama(e) && !nameOk)} onClick={() => choose(e)}>
                  {held ? "Export Anyway…" : busy === e.id ? "Starting…" : "Export"}
                </button>
                {everySetting && <code className="flag">{e.command}</code>}
              </div>
            ))}
          </div>

          <MakeSmaller job={job} held={held} mlxBlocked={mlxBlocked} />

          {opts.more.length > 0 && (
            // Folded beside the usual ways out; open where they are the only ones.
            <details className="fold" open={opts.main.length === 0}>
              <summary>
                <IconChevronRight size={13} className="fold-caret" />
                More Formats
              </summary>
              <div className="list">
                {opts.more.map((e) => (
                  <div key={e.id} className="list-row">
                    <span className="list-main">
                      {e.label}
                      {everySetting && <code className="flag list-flag">{e.command}</code>}
                    </span>
                    <span className="muted">{e.size_bytes != null ? `About ${formatBytes(e.size_bytes)}` : ""}</span>
                    <button type="button" className="btn btn-sm" disabled={busy !== null} onClick={() => choose(e)}>
                      {held ? "Export Anyway…" : "Export"}
                    </button>
                  </div>
                ))}
              </div>
            </details>
          )}
        </>
      )}

      {opts && canExport && !hasModelWays && !harnessArt && opts.reason && opts.state === "ready" && (
        <div className="banner banner-note">{stripPaths(opts.reason)}</div>
      )}

      {opts && canExport && hasModelForPush && (
        <section ref={pushRef} id="push" className="panel">
            <div className="panel-head">
              <h2>Push to Hugging Face</h2>
            </div>
            {hubError !== null ? (
              <Failure error={hubError} where={{ failed: "Can't push" }} />
            ) : hub && !hub.saved ? (
              <p className="muted">
                Sign in to Hugging Face to push.{" "}
                <button type="button" className="link" onClick={() => go({ to: "library", page: "settings" })}>
                  Settings
                </button>
              </p>
            ) : (
              <div className="group">
                <div className="g-row">
                  <label className="g-label" htmlFor="push-repo">
                    Repository
                  </label>
                  <input
                    ref={repoRef}
                    id="push-repo"
                    className="input mono"
                    placeholder="owner/name"
                    spellCheck={false}
                    value={repo}
                    onChange={(e) => setRepo(e.target.value)}
                  />
                </div>
                {(pushListed.has("private") || pushListed.has("public")) && (
                  <div className="g-row">
                    <label className="g-label" htmlFor="push-private">
                      Private
                    </label>
                    <input id="push-private" type="checkbox" role="switch" className="switch" checked={privateRepo} onChange={(e) => setPrivateRepo(e.target.checked)} />
                  </div>
                )}
                <div className="g-row">
                  <span className="g-label" />
                  <div>
                    <button
                      type="button"
                      className="btn"
                      disabled={!repo.trim().includes("/") || busy !== null || !pushListed.has("repo")}
                      title={
                        pushOptions.error ?? (pushOptions.options && !pushListed.has("repo") ? "This version of Actuator does not list a repository setting for push." : undefined)
                      }
                      onClick={() =>
                        held
                          ? ask({
                              title: "Push a model that was held back?",
                              message: opts.reason ? stripPaths(opts.reason) : "This model was held back from export.",
                              confirm: "Push Anyway",
                              danger: true,
                              run: () => void push(true),
                            })
                          : void push(false)
                      }
                    >
                      {busy === "push" ? "Starting…" : held ? "Push Anyway…" : "Push"}
                    </button>
                  </div>
                </div>
              </div>
            )}
          </section>
      )}

      {copies.length > 0 && (
        <section className="panel">
          <div className="panel-head">
            <h2>Smaller Copies of This Run</h2>
          </div>
          <div className="list">
            {copies.map((c) => (
              <CopyRow key={c.id} job={c} onError={(text) => setError({ error: new Error(text), where: { failed: "Can't show the file" } })} />
            ))}
          </div>
        </section>
      )}

      {(exports.length > 0 || madeByRecipe) && (
        <section className="panel">
          <div className="panel-head">
            <h2>Exports of This Run</h2>
          </div>
          <div className="list">
            {madeByRecipe && runQuality && (
              <RunFileRow quality={runQuality} onError={(text) => setError({ error: new Error(text), where: { failed: "Can't show the file" } })} />
            )}
            {exports.map((e) => {
              const r = readRun(e);
              const label = exportLabel(e, opts ? [...opts.main, ...opts.more] : []);
              return (
                <div key={e.id} className="list-row">
                  <span className="list-main">
                    <button type="button" className="link-row" onClick={() => openRun(e)}>
                      {label}
                    </button>
                    {e.kind === "export" && <ExportQualityLine job={e} />}
                  </span>
                  <span className={`tone-${r.tone}`}>{r.word}</span>
                  {e.kind === "export" && r.ended === "completed" && <CloseWord job={e} />}
                  <span className="muted">{e.artifact?.size_bytes != null ? formatBytes(e.artifact.size_bytes) : formatWhen(e.created_at)}</span>
                  {e.artifact?.path && (
                    <PathAction path={e.artifact.path} onError={(text) => setError({ error: new Error(text), where: { failed: "Can't show the file" } })} />
                  )}
                  <DownloadButton job={e} />
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={busyForRemoval(e, jobs)}
                    title={busyForRemoval(e, jobs) ? "Can be removed once it finishes" : undefined}
                    onClick={() => removeRun(e, label)}
                  >
                    Remove…
                  </button>
                </div>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}

/** How close a finished export stays to the full model, in a few words, where it was compared.
 * GGUF exports show their full quality line under the label via ExportQualityLine, so this badge
 * shows only sanity warnings for GGUF and the compact agreement badge for non-GGUF formats. */
function CloseWord({ job }: { job: JobSummary }) {
  const { docs } = useJobDocuments(job);
  const q = docs?.quantized;
  if (!q || q.integrity_problems.length > 0 || !q.files?.length) return null;
  const failed = q.files.some((f) => f.sanity?.passed === false);
  if (failed) return <span className="tone-warn">Replies failed the check</span>;
  const isGguf = q.runtime === "gguf" || q.files.some((f) => typeof f.file === "string" && f.file.endsWith(".gguf"));
  if (isGguf) return null;
  const top = q.files[0].top_token_agreement;
  return typeof top === "number" ? <span className="muted">{percent(top)} same next token</span> : null;
}

/** Make a smaller copy of this run's model that fits where it will run (a GGUF file sized to a
 * memory budget, this computer's by default; an MLX model for a Mac; a vLLM checkpoint): a run of
 * its own in this project, with the steps Shrink a Model puts together (the merge of the LoRA
 * adapter where the run kept one, the shrink, then the check against this model on the run's
 * held-back examples), so every copy ends with how close it stays. Each setting is the export's
 * own by name under More Settings. */
function MakeSmaller({ job, held, mlxBlocked = null }: { job: JobSummary; held: boolean; mlxBlocked?: string | null }) {
  const { client, doctor, addons, requestAddon, everySetting, upsertJob, go, ask, settings, jobs } = useApp();
  const allowVocabTrim = settings?.allow_vocab_trim?.value === true;
  const exportOpts = useKindOptions("export");
  const pipelineOpts = useKindOptions("pipeline");
  const adapter = job.model_adapter === true;
  const hasHeldout =
    job.kind === "train" ||
    job.kind === "recipe" ||
    job.kind === "search" ||
    (job.kind === "resume" && pipelineRoot(job, jobs) === null);
  const initialTarget = (): Target => {
    const t = defaultTarget(doctor);
    return mlxBlocked && t === "mlx" ? "gguf" : t;
  };
  const [target, setTarget] = useState<Target>(() => initialTarget());
  const [step, setStep] = useState<Step>(() => shrinkStep(initialTarget(), doctor, hasHeldout));
  const [touched, setTouched] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => {
    if (touched || !doctor) return;
    const t = initialTarget();
    setTarget(t);
    setStep(shrinkStep(t, doctor, hasHeldout));
  }, [doctor, touched, mlxBlocked, hasHeldout]);
  const pick = (t: Target) => {
    setTouched(true);
    setTarget(t);
    setStep(shrinkStep(t, doctor, hasHeldout));
  };
  const set = (values: Record<string, unknown>) => {
    setTouched(true);
    setStep((s) => ({ ...s, values: { ...s.values, ...values } }));
  };
  const blockedFor = (t: Target): string | null =>
    targetBlocked(t, doctor) ?? (t === "mlx" ? mlxBlocked : null);
  const blocked = blockedFor(target);
  // What it is made in (vLLM Quantization, for vLLM), and what the check after it runs in (vLLM).
  const checkStep = useMemo(() => (hasHeldout ? newStep("check", doctor, true) : null), [doctor, hasHeldout]);
  const stages = useMemo(() => (checkStep ? [step, checkStep] : [step]), [step, checkStep]);
  const needed = [stepAddon(step), ...(checkStep ? [stepAddon(checkStep, stages)] : [])]
    .map((name) => (name ? addons.find((a) => a.name === name) ?? null : null))
    .filter((a): a is AddonInfo => a !== null && !addonReady(addons, a.name));
  const needsAddon = needed.length > 0;
  const memory = machineMemoryGb(doctor);
  const fitGb = typeof step.values.target_vram === "string" ? step.values.target_vram.replace(/\s*(GB|GiB)$/i, "") : "";
  const sized = target !== "gguf" || Boolean(fitGb) || step.values.quant != null || step.values.max_kld != null;

  const yaml = useMemo(
    () => pipelineYaml(recipeName(`${job.project ?? ""}-${runName(job)}`), job.report, withMerge(stages, adapter, doctor)),
    [job, stages, adapter, doctor],
  );
  const { check, checking } = usePipelineCheck(
    blocked || needsAddon || !sized
      ? null
      : { source_text: yaml, model: job.report, ...(held ? { export_anyway: true } : {}) },
  );
  const refused = Boolean(check.refusal);

  const start = async (anyway: boolean) => {
    setBusy(true);
    setError(null);
    try {
      const created = await client.createJob({
        kind: "pipeline",
        project: job.project ?? runName(job),
        source_text: yaml,
        ...listedValues({ model: job.report, export_anyway: anyway ? true : undefined }, pipelineOpts.options),
      });
      upsertJob(created);
      go({ to: "run", jobId: created.id, stage: "training" });
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  };
  const choose = () =>
    held
      ? ask({
          title: "Make a smaller copy of a model that was held back?",
          message: hasHeldout
            ? "This model was held back from export. A smaller copy of it can be made anyway, and is compared with it as usual."
            : "This model was held back from export. A smaller copy of it can be made anyway.",
          confirm: "Make It Anyway",
          danger: true,
          run: () => void start(true),
        })
      : void start(false);

  const listed = optionMap(exportOpts.options);
  const simple = SIMPLE_KEYS[target];
  const more = stageKeys(step)
    .filter((k) => !simple.includes(k) && (k !== "trim_vocab" || allowVocabTrim))
    .flatMap((k) => {
      const opt = listed.get(OPTION_OF[k] ?? k);
      return opt ? [{ key: k, opt }] : [];
    });
  const why = blocked ?? (needsAddon ? null : !sized ? "Say how much memory it should fit in." : checking ? "Checking…" : refused ? "These steps can't run as they are." : busy ? "Starting…" : null);

  return (
    <section className="panel make-smaller" aria-label="Make a smaller copy">
      <div className="panel-head">
        <h2>Make a Smaller Copy</h2>
        <span className="muted">
          {hasHeldout ? "Sized for where it will run, then compared with this model." : "Sized for where it will run."}
        </span>
      </div>
      <div className="target-cards" role="radiogroup" aria-label="Where it will run">
        {(Object.keys(TARGETS) as Target[]).map((t) => {
          const off = blockedFor(t);
          return (
            <button key={t} type="button" role="radio" aria-checked={target === t} className={`target-card ${target === t ? "is-chosen" : ""}`} disabled={off !== null} title={off ?? undefined} onClick={() => pick(t)}>
              <strong>{TARGETS[t].title}</strong>
              <span className="muted">{off ?? TARGETS[t].about}</span>
            </button>
          );
        })}
      </div>
      <div className="make-body">
        {target === "gguf" && (
          <div className="step-fields">
            <label className="step-field">
              <span className="step-field-label">Fit in</span>
              <span className="input-unit">
                <input className="input is-number" inputMode="decimal" aria-label="Memory to fit in, in gigabytes" value={fitGb} onChange={(e) => set({ target_vram: e.target.value.trim() ? `${e.target.value.trim()}GB` : undefined })} />
                <span className="muted">GB</span>
              </span>
              {memory !== null && (
                <span className="step-hint">
                  This computer: {memory} GB{" "}
                  {fitGb !== String(memory) && (
                    <button type="button" className="link" onClick={() => set({ target_vram: `${memory}GB` })}>
                      Use
                    </button>
                  )}
                </span>
              )}
            </label>
            <label className="step-field">
              <span className="step-field-label">Room for a conversation of</span>
              <select className="select" value={String(step.values.context ?? 4096)} onChange={(e) => set({ context: Number(e.target.value) })}>
                {[...new Set([2048, 4096, 8192, 16384, 32768, 65536, 131072, Number(step.values.context ?? 4096)])].sort((a, b) => a - b).map((c) => (
                  <option key={c} value={c}>
                    {c.toLocaleString()} tokens
                  </option>
                ))}
              </select>
            </label>
            {hasHeldout && (
              <label className="step-field step-switch">
                <input
                  type="checkbox"
                  role="switch"
                  className="switch"
                  checked={step.values.imatrix === true}
                  onChange={(e) => set(e.target.checked ? { imatrix: true, calibration_mode: "assistant-dense" } : { imatrix: undefined, calibration_mode: undefined })}
                />
                <span>
                  Tune on its training examples
                  <span className="step-hint">Keeps the weights your examples use most at higher precision.</span>
                </span>
              </label>
            )}
          </div>
        )}
        {target === "mlx" && (
          <div className="step-fields">
            <div className="step-field">
              <span className="step-field-label">Size</span>
              <div className="seg seg-sm" role="radiogroup" aria-label="Size">
                {MLX_SIZES.map((s) => (
                  <button key={s.id} type="button" role="radio" aria-checked={mlxSize(step.values) === s.id} className={mlxSize(step.values) === s.id ? "is-active" : ""} onClick={() => set(s.values)}>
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
              <select className="select" value={String(step.values.mlx_method ?? "convert")} onChange={(e) => set({ mlx_method: e.target.value === "convert" ? undefined : e.target.value })}>
                <option value="convert">Quick: rounds every weight</option>
                <option value="dwq">Distilled (DWQ): best quality for its size, takes longer</option>
                {!["convert", "dwq"].includes(String(step.values.mlx_method ?? "convert")) && <option value={String(step.values.mlx_method)}>{String(step.values.mlx_method)}</option>}
              </select>
            </label>
          </div>
        )}
        {target === "vllm" && (
          <div className="step-fields">
            <label className="step-field">
              <span className="step-field-label">Format</span>
              <select className="select" value={String(step.values.scheme ?? "W4A16")} onChange={(e) => set({ scheme: e.target.value })}>
                {VLLM_SCHEMES.map((s) => (
                  <option key={s.id} value={s.id}>
                    {s.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="step-field">
              <span className="step-field-label">Method</span>
              <select className="select" value={String(step.values.algorithm ?? "rtn")} onChange={(e) => set({ algorithm: e.target.value === "rtn" ? undefined : e.target.value })}>
                <option value="rtn">Quick: rounds every weight</option>
                <option value="autoround">AutoRound: tuned on examples, better at 4 bits</option>
                <option value="gptq">GPTQ: tuned on examples</option>
              </select>
            </label>
          </div>
        )}
        {needed.map((addon) => (
          <div key={addon.name} className="step-note step-addon">
            {addon.available === false ? (
              <span>{addon.unavailable_reason ? stripPaths(addon.unavailable_reason) : `${addon.title} is not available on this computer.`}</span>
            ) : (
              <>
                <span>{addon.name === "vllm" ? "Checked" : "Made"} in {addon.title}, which is not installed.</span>
                <button type="button" className="btn btn-sm" onClick={() => requestAddon(addon.name)}>
                  {installLabel(addon)}
                </button>
              </>
            )}
          </div>
        ))}
        {more.length > 0 && (
          <details className="fold step-more">
            <summary>
              <IconChevronRight size={13} className="fold-caret" />
              More Settings
            </summary>
            <div className="step-settings">
              {more.map(({ key, opt }: { key: string; opt: TrainOption }) => (
                <div key={key} className="step-setting">
                  <label htmlFor={`smaller-${key}`} className="step-setting-label">
                    {words(key)}
                  </label>
                  <SettingControl id={`smaller-${key}`} opt={opt} label={words(key)} value={step.values[key]} onChange={(v) => set({ [key]: v })} />
                  <div className="g-meta">
                    {stripPaths(opt.help)}
                    {everySetting && <code className="flag">{opt.flag}</code>}
                  </div>
                </div>
              ))}
            </div>
          </details>
        )}
        <CheckResult result={check.result} refusal={check.refusal} error={check.error} checking={checking} actions={() => null} quiet />
        {error !== null && <Failure error={error} where="start" />}
        <div className="row-actions">
          <button type="button" className="btn" disabled={why !== null || needsAddon} title={why ?? undefined} onClick={choose}>
            {held ? "Make It Anyway…" : "Make the Smaller Copy"}
          </button>
          <span className="muted">
            {hasHeldout
              ? `${adapter ? "Merges the adapter, shrinks, then compares the copy with this model" : "Shrinks, then compares the copy with this model"} on its held-back examples, as a new run in this project.`
              : `${adapter ? "Merges the adapter and shrinks this model" : "Shrinks this model"} as a new run in this project.`}
          </span>
        </div>
        {everySetting && (
          <details className="fold">
            <summary>
              <IconChevronRight size={13} className="fold-caret" />
              Recipe File
            </summary>
            <pre className="code">{yaml}</pre>
            <pre className="code code-under">{`actuator run pipeline.yaml --model ${JSON.stringify(job.report)}${held ? " --export-anyway" : ""} --out <folder>`}</pre>
          </details>
        )}
      </div>
    </section>
  );
}

/** A smaller copy made from this run (a pipeline whose model is this run's), as the Export page
 * lists it: what it was made for, how far it got, how close it stays, its file. */
function CopyRow({ job, onError }: { job: JobSummary; onError: (text: string) => void }) {
  const { openRun, removeRun, jobs } = useApp();
  const { docs } = useJobDocuments(job);
  const r = readRun(job);
  const shrink = docs?.pipeline?.stages.find((s) => s.kind === "export") ?? null;
  const label = `${runName(job)}${job.kind === "resume" ? ", resumed" : ""}${shrink ? `: ${stageTitle(shrink)}${stageDetail(shrink) ? ` · ${stageDetail(shrink)}` : ""}` : ""}`;
  const q = docs?.quantized;
  const close =
    q && q.integrity_problems.length === 0 && q.files?.length
      ? q.files.some((f) => f.sanity?.passed === false)
        ? { text: "Replies failed the check", cls: "tone-warn" }
        : typeof q.files[0].top_token_agreement === "number"
          ? { text: `${percent(q.files[0].top_token_agreement)} same next token`, cls: "muted" }
          : null
      : null;
  return (
    <div className="list-row">
      <button type="button" className="list-main link-row" onClick={() => openRun(job)} title={runName(job)}>
        {label}
      </button>
      <span className={`tone-${r.tone}`}>{r.word}</span>
      {close && <span className={close.cls}>{close.text}</span>}
      <span className="muted">{job.artifact?.size_bytes != null ? formatBytes(job.artifact.size_bytes) : formatWhen(job.created_at)}</span>
      {job.artifact?.path && <PathAction path={job.artifact.path} onError={onError} />}
      <button
        type="button"
        className="btn btn-sm"
        disabled={busyForRemoval(job, jobs)}
        title={busyForRemoval(job, jobs) ? "Can be removed once it finishes" : undefined}
        onClick={() => removeRun(job, label)}
      >
        Remove…
      </button>
    </div>
  );
}
