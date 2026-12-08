// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useKindOptions } from "../components/KindOptions";
import { IconChevronRight } from "../components/Icons";
import { listedValues, optionMap } from "../settings";
import { useEffect, useMemo, useRef, useState } from "react";
import { useApp, usePrimary } from "../context";
import { PathAction } from "../components/PathAction";
import { belongsTo, busyForRemoval, countsSentence, readRun, runName } from "../run";
import { formatBytes, formatWhen, productName, stripPaths } from "../strings";
import { Failure, type Where } from "../components/Refusal";
import { ApiError } from "../api";
import type { ExportEntry, ExportOptions, JobSummary } from "../types";

interface ExportViewProps {
  job: JobSummary;
  /** Open with Push to Hugging Face in view (the Run menu's Push). */
  focus: "push" | null;
  onFocused: () => void;
}

const STATE_WORDS: Record<ExportOptions["state"], { word: string; tone: string }> = {
  ready: { word: "Ready", tone: "is-good" },
  held: { word: "Held back", tone: "is-warn" },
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
const WAY_OUT = ["gguf", "quant", "ollama", "merged", "mlx", "q_bits", "torchao", "vllm", "adapter"];

/** The forms `actuator export` writes, by their flags (`jobs.FORMATS`). */
const FORMS = ["gguf", "merged", "torchao", "vllm", "mlx", "adapter"];

/** An export job's own words: the label of the way out it took, as the server lists it; else
 * what it wrote, from its request and the command it ran (which always names its form, `format`
 * or the server's default included). */
export function exportLabel(job: JobSummary, ways: ExportEntry[]): string {
  const r = (job.request || {}) as Record<string, unknown>;
  if (job.kind === "push") return `Pushed to ${typeof r.repo === "string" ? r.repo : "Hugging Face"}`;
  const way = ways.find((e) => WAY_OUT.every((k) => (e.request[k] ?? null) === (r[k] ?? null)));
  if (way) return way.label;
  if (typeof r.ollama === "string") return `Ollama, ${r.ollama}`;
  const ran = (job.command || []).find((w) => FORMS.includes(w.replace(/^--/, "")) && w.startsWith("--"));
  const form = FORMS.find((f) => r[f] !== undefined && r[f] !== null && r[f] !== false) ?? (ran ? ran.slice(2) : null);
  const level = r.quant;
  if (form === "gguf") return typeof level === "string" ? `GGUF ${level.toUpperCase()}` : "GGUF";
  if (form === "mlx") return typeof r.q_bits === "number" ? `MLX, ${r.q_bits}-bit` : "MLX";
  if (form === "torchao") return typeof r.torchao === "string" ? `torchao ${r.torchao}` : "torchao";
  if (form === "vllm") return typeof r.vllm === "string" ? `vLLM ${r.vllm}` : "vLLM";
  if (form === "merged") return "Hugging Face model, merged";
  if (form === "adapter") return "LoRA adapter";
  return form ? productName(form) : "Export";
}

export function ExportView({ job, focus, onFocused }: ExportViewProps) {
  const { client, jobs, go, upsertJob, ask, everySetting, openRun, usable, removeRun } = useApp();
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

  const stateWords = opts ? STATE_WORDS[opts.state] : null;
  const counts = reading.counts;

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

      {opts && canExport && (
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
                <span className="muted">{e.size_bytes != null ? `About ${formatBytes(e.size_bytes)}` : ""}</span>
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
        </>
      )}

      {exports.length > 0 && (
        <section className="panel">
          <div className="panel-head">
            <h2>Exports of This Run</h2>
          </div>
          <div className="list">
            {exports.map((e) => {
              const r = readRun(e);
              const label = exportLabel(e, opts ? [...opts.main, ...opts.more] : []);
              return (
                <div key={e.id} className="list-row">
                  <button type="button" className="list-main link-row" onClick={() => openRun(e)}>
                    {label}
                  </button>
                  <span className={`tone-${r.tone}`}>{r.word}</span>
                  <span className="muted">{e.artifact?.size_bytes != null ? formatBytes(e.artifact.size_bytes) : formatWhen(e.created_at)}</span>
                  {e.artifact?.path && (
                    <PathAction path={e.artifact.path} onError={(text) => setError({ error: new Error(text), where: { failed: "Can't show the file" } })} />
                  )}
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
