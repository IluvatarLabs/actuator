// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// A new training run as the person is setting it up, and the request it becomes.

import { listedValues, optionForFlag, optionMap } from "./settings";
import { lastPart } from "./strings";
import type { JobSummary, ModelCatalogEntry, ModelsResponse, QaPair, RemedyItem, SetupDraft, TrainOption } from "./types";

/** The sample the product ships (`actuator train example:tiny-sft`). */
export const SAMPLE_SPEC = "example:tiny-sft";

/** A run's examples named as Setup names them: the sample by its name there, never its spec;
 * any other source by `name` (the file's name), else as given. */
export function examplesName(source: string, name: string = source): string {
  return source === SAMPLE_SPEC ? "The sample" : name;
}

let pairSeq = 0;
export function newPair(): QaPair {
  pairSeq += 1;
  return { id: `pair-${Date.now()}-${pairSeq}`, prompt: "", completion: "" };
}

export function emptyDraft(project = ""): SetupDraft {
  return {
    project,
    startProject: project,
    source: null,
    pairs: [newPair()],
    rawText: "",
    columns: {},
    values: {},
    docModel: "",
    docBackend: "ollama",
    docEndpoint: "",
    docCount: 0,
    againFrom: null,
  };
}

export function pairsToJsonl(pairs: QaPair[]): string {
  return pairs
    .filter((p) => p.prompt.trim() && p.completion.trim())
    .map((p) => JSON.stringify({ prompt: p.prompt.trim(), completion: p.completion.trim() }))
    .join("\n");
}

/** Something the person typed that a new draft would throw away. */
export function draftDirty(d: SetupDraft): boolean {
  return (
    d.pairs.some((p) => p.prompt.trim() || p.completion.trim()) ||
    d.rawText.trim().length > 0 ||
    d.project.trim() !== d.startProject.trim() ||
    (d.source?.type === "hub" && d.source.id.trim().length > 0) ||
    Object.keys(d.values).length > 0
  );
}

export function changedCount(d: SetupDraft, options: TrainOption[] | null): number {
  return Object.keys(listedValues(d.values, options)).length;
}

/** The model the run would start from: the person's choice, else the catalog's for this machine. */
export function draftModel(d: SetupDraft, catalog: ModelsResponse | null): string | null {
  const chosen = d.values.model;
  if (typeof chosen === "string" && chosen.trim()) return chosen.trim();
  return catalog?.default?.id ?? null;
}

/** Whether the plan of `body` waits for the recommended model: the server takes a model, none was
 * chosen, and the server is still working out which listed model suits this computer (`default`
 * all null). Planned without one, the server would work it out while the person waits, reading
 * every listed model's files from the Hugging Face Hub; `models.changed` brings it instead. */
export function awaitsModel(body: Record<string, unknown>, options: TrainOption[] | null, catalog: ModelsResponse | null): boolean {
  const recommended = catalog?.default;
  return optionMap(options).has("model") && body.model === undefined && !!recommended && recommended.id === null && recommended.reason === null;
}

/**
 * The train request for a draft, and why it cannot be sent yet. Only names the server lists go
 * in; the source and the project are the job's own fields. `body` is what the plan preview is
 * asked with; a run starts from it only when `missing` is null. Where the server takes a model
 * and none is known (none chosen, and none recommended yet), `body` is there for the preview but
 * `missing` says so: started without one, `actuator train` would pick its own, reading every
 * listed model's files from the Hugging Face Hub while the run sits at Starting.
 */
export function trainRequest(
  d: SetupDraft,
  options: TrainOption[] | null,
  catalog: ModelsResponse | null,
): { body: Record<string, unknown> | null; missing: string | null } {
  const body: Record<string, unknown> = {
    kind: "train",
    ...listedValues(d.values, options),
  };
  if (d.project.trim()) body.project = d.project.trim();
  if (d.againFrom) body.again_from = d.againFrom;
  if (Object.keys(d.columns).length > 0) body.columns = d.columns;
  let noModel: string | null = null;
  if (optionMap(options).has("model") && body.model === undefined) {
    const model = draftModel(d, catalog);
    if (model) body.model = model;
    else {
      // The server's reason where it has said none of its models suits this computer, else it
      // is still finding one (or the list has not come yet).
      const recommended = catalog?.default;
      noModel =
        recommended && recommended.id === null && recommended.reason
          ? recommended.reason
          : "Choose a starting model, or wait while Actuator finds the best one for this computer.";
    }
  }

  const src = d.source;
  if (!src) return { body: null, missing: "Choose the examples to train on." };
  if (src.type === "file") {
    body.source_path = src.path;
    body.source_name = src.name;
  } else if (src.type === "pairs") {
    const text = pairsToJsonl(d.pairs);
    if (!text) return { body: null, missing: "Type at least one question and its answer." };
    body.source_text = text;
    body.source_name = "examples.jsonl";
  } else if (src.type === "text") {
    if (!d.rawText.trim()) return { body: null, missing: "Paste the examples' text." };
    body.source_text = d.rawText;
    body.source_name = src.format;
  } else if (src.type === "hub") {
    if (!src.id.trim()) return { body: null, missing: "Name the Hugging Face dataset." };
    body.source_hub = src.id.trim();
  } else if (src.type === "sample") {
    body.source_hub = SAMPLE_SPEC;
  } else if (src.type === "environment") {
    if (!src.spec) return { body: null, missing: "Choose the environment to learn in." };
    body.source_hub = src.spec;
  } else {
    return { body: null, missing: "Write examples from the documents first." };
  }
  return { body, missing: noModel };
}

/** Documents to examples: the documents and the model that writes from them. */
export function generateRequest(d: SetupDraft): { body: Record<string, unknown> | null; missing: string | null } {
  if (d.source?.type !== "documents") return { body: null, missing: "Choose the documents first." };
  if (!d.docModel.trim()) return { body: null, missing: "Choose the model that writes the examples." };
  const body: Record<string, unknown> = {
    kind: "generate",
    documents: d.source.path,
    model: d.docModel.trim(),
    backend: d.docBackend,
  };
  if (d.project.trim()) body.project = d.project.trim();
  if (d.docEndpoint.trim()) body.endpoint = d.docEndpoint.trim();
  if (d.docCount > 0) body.count = d.docCount;
  return { body, missing: null };
}

/** A dotted recipe key's flag, by the command line's rule, to read requests that used `overrides`. */
export function keyFlag(key: string): string {
  if (key === "quantization") return "--quant";
  if (key.startsWith("lora.")) return `--lora-${key.slice(5).replace(/_/g, "-")}`;
  if (key.startsWith("evaluation.")) return `--eval-${key.slice(11).replace(/_/g, "-")}`;
  return `--${key.split(".").pop()!.replace(/_/g, "-")}`;
}

/** Train Again: the run's own source, settings and columns, as a new draft in its project. */
export function draftFromJob(job: JobSummary, options: TrainOption[] | null): SetupDraft {
  const req = (job.request || {}) as Record<string, unknown>;
  const listed = optionMap(options);
  const values: Record<string, unknown> = {};
  for (const [name, value] of Object.entries(req)) {
    if (listed.has(name) && value !== null && value !== undefined) values[name] = value;
  }
  // Older requests named presets as `mode`/`recipe` and settings as dotted keys.
  for (const preset of [req.mode, req.recipe]) {
    if (typeof preset === "string") {
      const opt = optionForFlag(options, `--${preset}`);
      if (opt) values[opt.name] = true;
    }
  }
  if (req.overrides && typeof req.overrides === "object") {
    for (const [key, value] of Object.entries(req.overrides as Record<string, unknown>)) {
      const opt = optionForFlag(options, keyFlag(key));
      if (opt) values[opt.name] = value;
    }
  }
  const draft = emptyDraft(job.project || "");
  draft.values = values;
  draft.againFrom = job.id;
  if (req.columns && typeof req.columns === "object") draft.columns = req.columns as Record<string, string>;
  if (typeof req.source_hub === "string") {
    draft.source =
      req.source_hub === SAMPLE_SPEC
        ? { type: "sample" }
        : req.source_hub.startsWith("env:")
          ? { type: "environment", spec: req.source_hub }
          : { type: "hub", id: req.source_hub };
  } else if (job.source) {
    const name = typeof req.source_name === "string" ? req.source_name : lastPart(job.source);
    draft.source = { type: "file", path: job.source, name, size: null };
  }
  return draft;
}

/** A file the run's report folder holds, in the server's own path style. */
export function reportFile(job: JobSummary, name: string): string {
  const sep = job.report.includes("\\") && !job.report.includes("/") ? "\\" : "/";
  return `${job.report.replace(/[\\/]+$/, "")}${sep}${name}`;
}

/**
 * A refusal's remedy applied to a draft: a named recipe, or settings, by the names the server
 * lists. Low Memory also takes the 4-bit scheme the plan says this machine's engine uses.
 */
export function withRemedy(
  d: SetupDraft,
  remedy: RemedyItem,
  options: TrainOption[] | null,
  quant4: string | null,
): SetupDraft {
  const values = { ...d.values };
  if (remedy.recipe) {
    const opt = optionForFlag(options, `--${remedy.recipe}`);
    if (opt) values[opt.name] = true;
    const quantOpt = optionForFlag(options, "--quant");
    if (remedy.recipe === "low-memory" && quantOpt && quant4) values[quantOpt.name] = quant4;
  }
  for (const [key, value] of Object.entries(remedy.set || {})) {
    const opt = optionForFlag(options, keyFlag(key)) ?? optionMap(options).get(key) ?? null;
    // A switch set back to its default is not sent, as the screens' own switches leave it; one
    // with no default (a recipe key's `--x/--no-x`) is sent as set.
    if (opt?.type === "switch" && typeof opt.default === "boolean" && value === opt.default) delete values[opt.name];
    else if (opt) values[opt.name] = value;
  }
  return { ...d, values };
}

export const FIT_WORDS: Record<string, string> = {
  fits: "Fits",
  fits_low_memory: "Fits with Low Memory",
  too_big: "Too big for this computer",
  not_checked: "Fit not checked",
};

/** The kinds of computer a listed model trains on (its `hardware`), in words. */
const HARDWARE_WORDS: Record<string, string> = {
  cuda: "an NVIDIA graphics card",
  mps: "a Mac with Apple silicon",
};

/** The mark of a listed model whose `hardware` does not hold this computer's `device`: what it
 * needs, "Needs an NVIDIA graphics card"; null where it trains here or either is not known. The
 * fit and the recommendation never contradict it: the server judges only the models listed for
 * this kind of computer (`hardware._candidates`). */
export function needsMark(entry: ModelCatalogEntry | null | undefined, device: string | null | undefined): string | null {
  const hardware = entry?.hardware;
  if (!hardware || !device || hardware.includes(device)) return null;
  const needs = hardware.map((h) => HARDWARE_WORDS[h]).filter(Boolean);
  return needs.length ? `Needs ${needs.join(" or ")}` : null;
}
