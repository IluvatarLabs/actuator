// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import type { ReactNode } from "react";
import { ApiError } from "../api";
import { useApp } from "../context";
import { draftFromJob, keyFlag, withRemedy } from "../draft";
import { canTrainAgain } from "../exportHelpers";
import { BIND, optionForFlag, optionLabel, optionMap, showValue } from "../settings";
import { errorText, stripPaths } from "../strings";
import type { AddonInfo, CompatFinding, JobSummary, RefusalRecord, RemedyItem, TrainOption, ValidateResponse } from "../types";
import { compatNotes, compatRefusal, findingSays } from "../compat";
import { installLabel } from "./AddonSheet";
import { IconCheck } from "./Icons";

/** Where a refusal stands, which its title fits: a run that never began, a run that began and
 * stopped, or a request refused on a screen, named by what could not be done. */
export type Where = "start" | "stopped" | { failed: string };

/** What went wrong, by the refusal's code (`actuator/errors.py` CODES), as the end of a
 * sentence. Any other code (`refused`) has no cause of its own, so the title is where it stands. */
const CAUSES: Record<string, string> = {
  engine_missing: "the Training Engine is not installed",
  export_tools_missing: "the export tools are not installed",
  ollama_missing: "Ollama is not installed",
  out_of_memory: "not enough memory",
  disk_full: "the disk is full",
  gated_model: "the model needs access on Hugging Face",
  hub_denied: "Hugging Face would not give access",
  hub_unreachable: "Hugging Face cannot be reached",
  offline_missing: "it is not downloaded, and Offline is on",
  columns_unknown: "the examples' columns are not recognized",
  reward_needed: "nothing scores the answers",
  no_chat_template: "the model has no chat format",
  no_model: "no model was kept",
  no_original_model: "the model it started from is not known",
  model_parts_unsupported: "on a Mac, Actuator trains text models only",
  abliteration_locked: "refusal removal is locked in Settings",
  vocab_trim_locked: "vocabulary trimming is locked in Settings",
  addon_locked: "this add-on is locked in Settings",
  budget_infeasible: "it will not fit in that memory budget",
  kld_target_unmet: "no file in that memory is close enough",
  calibration_eval_overlap: "the tuning and checking examples overlap",
  compat_conflict: "two settings conflict",
  order_violation: "the steps are out of order",
  hardware_unsupported: "this computer's hardware cannot run it",
  eval_data_missing: "no examples were given to check it on",
  calibration_data_missing: "no examples were given to tune it on",
  max_kld_unmet: "no smaller size stayed within the divergence limit",
  imatrix_mapping_unsupported: "this model architecture does not support importance-matrix tuning",
  addon_missing: "a required add-on is not installed",
  runtime_failed: "the step failed while running",
  in_use: "another run still uses its files",
  incompatible: "these choices don't work together",
};

/** The command the core names for signing in to Hugging Face; the app signs in from Settings. */
const SIGN_IN = "hf auth login";

/** A refusal for want of vLLM: the check of a copy made for a vLLM server, refused before it
 * starts (`addon_missing`, the `vllm` add-on) or stopped where it ran (`engine_missing` with the
 * vLLM runtime, which only vLLM's add-on answers, never the Training Engine). */
function wantsVllm(record: RefusalRecord): boolean {
  const facts = record.facts ?? {};
  return (record.code === "engine_missing" && facts.runtime === "vllm") || (record.code === "addon_missing" && facts.addon === "vllm");
}

/** What went wrong, by the refusal's code, as the end of a sentence ("not enough memory"); null
 * for a code with no cause of its own. */
export function refusalCause(record: RefusalRecord): string | null {
  return wantsVllm(record) ? "vLLM is not installed" : (CAUSES[record.code] ?? null);
}

export function refusalTitle(record: RefusalRecord, where: Where): string {
  const cause = wantsVllm(record) ? "vLLM is not installed" : CAUSES[record.code];
  if (where === "start") return cause ? `Can't start: ${cause}` : "Can't start as set up";
  // A cause that begins with a name keeps its spelling (vLLM).
  if (where === "stopped") return cause ? (cause.startsWith("vLLM") ? cause : cause[0].toUpperCase() + cause.slice(1)) : "Why it stopped";
  return cause ? `${where.failed}: ${cause}` : where.failed;
}

/** The record's own sentence: `plain` where the server gives it, else the screens' words for a
 * compatibility finding (`compatRefusal`), else `message`. */
function refusalSentence(record: RefusalRecord): string {
  const said = record.plain || compatRefusal(record)?.plain || record.message || record.reason || "";
  return stripPaths(said.replace(/\bValue error,\s*/g, "").trim());
}

/** A remedy that changes what is being set up, in the design's words; null for one the screens
 * cannot apply (a setting the server does not list). A switch is turned on or off. */
function remedyLabel(remedy: RemedyItem, options: TrainOption[] | null): string | null {
  const entries = Object.entries(remedy.set || {});
  if (entries.length === 1 && typeof entries[0][1] === "boolean") {
    const [key, value] = entries[0];
    const opt = optionForFlag(options, keyFlag(key)) ?? optionMap(options).get(key) ?? null;
    if (opt?.type === "switch") {
      if (typeof remedy.label === "string" && remedy.label.trim()) return remedy.label.trim();
      return `Turn ${value ? "On" : "Off"} ${titleCase(optionLabel(opt))}`;
    }
  }
  if (remedy.choose === "model") return "Choose Another Model";
  if (remedy.choose === "data") return "Choose Other Examples";
  if (remedy.choose === "reward") return "Set How Answers Are Scored";
  if (remedy.recipe) return `Use ${remedy.recipe.split(/[-_]+/).map((w) => (w ? w[0].toUpperCase() + w.slice(1) : w)).join(" ")}`;
  if (remedy.set) {
    const listed = optionMap(options);
    const resolved: [TrainOption, unknown][] = [];
    for (const [key, value] of Object.entries(remedy.set)) {
      const opt = optionForFlag(options, keyFlag(key)) ?? listed.get(key) ?? null;
      if (!opt) return null;
      resolved.push([opt, value]);
    }
    if (resolved.length === 0) return null;
    if (typeof remedy.label === "string" && remedy.label.trim()) return remedy.label.trim();
    if (resolved.every(([, value]) => value !== null && value !== undefined)) {
      return `Set ${resolved.map(([opt, value]) => `${optionLabel(opt)} to ${showValue(value)}`).join(", ")}`;
    }
    return resolved
      .map(([opt, value]) =>
        value === null || value === undefined ? `Clear ${optionLabel(opt)}` : `Set ${optionLabel(opt)} to ${showValue(value)}`,
      )
      .join(", ");
  }
  return null;
}

/** A button's words: each word's first letter capital ("Turn Off Protect What It Knew"). */
function titleCase(text: string): string {
  return text.replace(/(^|\s)(\p{L})/gu, (_, gap: string, letter: string) => gap + letter.toUpperCase());
}

/** An add-on a remedy names that answers it now: installed; or, for a refusal for want of the
 * engine to train, the engine ready to train though a part of it is still to install. */
function answered(addon: AddonInfo, record: RefusalRecord): boolean {
  return addon.installed || (record.code === "engine_missing" && addon.ready === true);
}

function addonName(addon: AddonInfo): string {
  return addon.name === "engine" ? "the Training Engine" : addon.title;
}

interface RefusalProps {
  record: RefusalRecord;
  where: Where;
  /** The action for a remedy that changes what is being set up; null where it cannot change it
   * here, and then the remedy is not offered. Installing an add-on and signing in are the box's own. */
  act?: (remedy: RemedyItem) => (() => void) | null;
  /** What retries the refused request, offered once the add-on a remedy names is installed. */
  retry?: { label: string; run: () => void };
  /** A screen's own words for a remedy it applies to what it sets up (an export's choices, which
   * are not training settings); null, or absent, for the box's own. */
  labelFor?: (remedy: RemedyItem) => string | null;
  children?: ReactNode;
}

/**
 * Every refusal, everywhere: the server's record and nothing else. Its title from its code, for
 * where it stands; its sentence; each remedy as the one button that applies it. A command is
 * never shown (signing in to Hugging Face is Settings' Sign In); an add-on the record names that
 * is installed now is said to be, with the action that tries again.
 */
export function Refusal({ record, where, act, retry, labelFor, children }: RefusalProps) {
  const { addons, options, requestAddon, go } = useApp();
  const sentence = refusalSentence(record);
  const done: AddonInfo[] = [];
  const unavailable: AddonInfo[] = [];
  const actions: ReactNode[] = [];
  // A compatibility finding's remedies are the command line's hints; the screens' own stand in.
  const compat = record.plain ? null : compatRefusal(record);
  const remedies = compat ? compat.remedies : record.remedies || [];
  // A check stopped for want of vLLM names its command alone; the add-on is what installs it here.
  const offered = wantsVllm(record) && !remedies.some((r) => r.addon) ? [{ addon: "vllm" }, ...remedies] : remedies;
  offered.forEach((remedy, i) => {
    if (remedy.addon) {
      const addon = addons.find((a) => a.name === remedy.addon);
      if (!addon) return; // not an add-on this server installs: nothing to press
      if (addon.locked) {
        actions.push(
          <button key={i} type="button" className="btn btn-sm" onClick={() => go({ to: "library", page: "settings" })}>
            Open Settings…
          </button>,
        );
        return;
      }
      if (addon.available === false) {
        unavailable.push(addon);
        return;
      }
      if (answered(addon, record)) done.push(addon);
      else
        actions.push(
          <button key={i} type="button" className="btn btn-sm" onClick={() => requestAddon(addon.name)}>
            {installLabel(addon)}
          </button>,
        );
      return;
    }
    if (remedy.command !== undefined) {
      if (remedy.command === SIGN_IN)
        actions.push(
          <button key={i} type="button" className="btn btn-sm" onClick={() => go({ to: "library", page: "settings" })}>
            Sign In to Hugging Face…
          </button>,
        );
      return;
    }
    const label = labelFor?.(remedy) ?? remedyLabel(remedy, options);
    const run = label && act ? act(remedy) : null;
    if (label && run)
      actions.push(
        <button key={i} type="button" className="btn btn-sm" onClick={run}>
          {label}
        </button>,
      );
  });
  if (done.length > 0 && retry)
    actions.unshift(
      <button key="retry" type="button" className="btn btn-sm" onClick={retry.run}>
        {retry.label}
      </button>,
    );
  if ((record.code === "abliteration_locked" || record.code === "vocab_trim_locked" || record.code === "addon_locked") && actions.length === 0)
    actions.push(
      <button key="settings" type="button" className="btn btn-sm" onClick={() => go({ to: "library", page: "settings" })}>
        Open Settings…
      </button>,
    );

  return (
    <div className="refusal" role="alert">
      <strong>{refusalTitle(record, where)}</strong>
      {sentence && <p>{sentence}</p>}
      {children}
      {done.map((a) => (
        <p key={a.name} className="refusal-done">
          <IconCheck size={14} />
          {`${addonName(a)[0].toUpperCase()}${addonName(a).slice(1)} is ${a.installed ? "installed" : "ready to train"} now.`}
        </p>
      ))}
      {unavailable.map((a) => (
        <p key={a.name} className="muted">
          {a.unavailable_reason ? stripPaths(a.unavailable_reason) : `${a.title} is not available on this computer.`}
        </p>
      ))}
      {actions.length > 0 && <div className="refusal-actions">{actions}</div>}
    </div>
  );
}

/** A finding's sentence for a person: its `plain` sentence, else the screens' words by `code`,
 * else the command line's `message`. */
export function compatSentence(finding: CompatFinding): string {
  const said = finding.plain || (typeof finding.code === "string" ? findingSays(finding) : finding.message) || "";
  return stripPaths(said.trim());
}

/** A finding said as one quiet line among the plan's notes: a change Actuator makes to the run
 * by itself, with nothing for the person to do. */
export function compatQuiet(finding: CompatFinding): boolean {
  return finding.state !== "degraded" && finding.state !== "incompatible" && !(finding.remedies && finding.remedies.length > 0);
}

/** A finding a person should weigh (`compatibility.findings`, not {@link compatQuiet}): its
 * sentence in a warning, and each of its remedies as the one button that applies it, as a
 * refusal's are. */
export function CompatWarning({ finding, act }: { finding: CompatFinding; act?: (remedy: RemedyItem) => (() => void) | null }) {
  const { options } = useApp();
  const sentence = compatSentence(finding);
  if (!sentence) return null;
  const actions: ReactNode[] = [];
  (finding.remedies || []).forEach((remedy, i) => {
    const label = remedyLabel(remedy, options);
    const run = label && act ? act(remedy) : null;
    if (label && run)
      actions.push(
        <button key={i} type="button" className="btn btn-sm" onClick={run}>
          {label}
        </button>,
      );
  });
  return (
    <div className="banner banner-warn" role="status">
      {sentence}
      {actions.length > 0 && <div className="refusal-actions">{actions}</div>}
    </div>
  );
}

/** Focus the field a remedy names once it is on the page: Setup draws some fields (how answers
 * are scored) only after it has read the examples again, so it is looked for a few seconds. */
export function focusWhenShown(id: string, within = 3000): void {
  const until = performance.now() + within;
  const look = () => {
    const el = document.getElementById(id);
    if (el) {
      el.scrollIntoView({ block: "center", behavior: "smooth" });
      el.focus({ preventScroll: true });
    } else if (performance.now() < until) requestAnimationFrame(look);
  };
  requestAnimationFrame(look);
}

/** Kinds whose source the request may give as text, which the server keeps as the job's source file. */
const TEXT_SOURCES = new Set(["search", "merge", "pipeline"]);

/** What tries a refused or stopped job again: Train Again (its setup, from the run) for a training
 * run or a recipe file's run; for any other job, the same request again. */
export function useTryAgain(job: JobSummary): { label: string; run: () => void } {
  const { client, jobs, trainAgain, upsertJob, go, fail } = useApp();
  if (canTrainAgain(job, jobs)) return { label: "Train Again", run: () => trainAgain(job) };
  return {
    label: "Try Again",
    run: () => {
      const body: Record<string, unknown> = { ...(job.request || {}), kind: job.kind };
      if (body.recipe === undefined && body.source_path === undefined && body.source_hub === undefined && TEXT_SOURCES.has(job.kind) && job.source) body.source_path = job.source;
      if (job.project && body.project === undefined) body.project = job.project;
      client.createJob(body).then(
        (created) => {
          upsertJob(created);
          go({ to: "run", jobId: created.id, stage: "training" });
        },
        (err) => fail(err, "start"),
      );
    },
  };
}

/** A finished run's remedies, each applied to the run it would train again: only a training run's
 * setup takes them (a recipe file runs as written, and the other kinds take none of these
 * settings), and only a remedy that changes that setup. */
export function useRunRemedies(job: JobSummary): (remedy: RemedyItem) => (() => void) | null {
  const { options, trainAgain } = useApp();
  return (remedy) => {
    if (job.kind !== "train") return null;
    const listed = optionMap(options);
    if (remedy.choose === "model")
      return listed.has(BIND.model) ? () => (trainAgain(job), focusWhenShown("setup-model")) : null;
    if (remedy.choose === "data") return () => trainAgain(job, (d) => ({ ...d, source: null }));
    if (remedy.choose === "reward")
      return listed.has(BIND.reward) ? () => (trainAgain(job), focusWhenShown("setup-reward")) : null;
    // Offered only where it changes the run's own setup (turning off a switch it had on counts).
    const before = draftFromJob(job, options);
    if (JSON.stringify(withRemedy(before, remedy, options, null).values) === JSON.stringify(before.values)) return null;
    return () => trainAgain(job, (d) => withRemedy(d, remedy, options, null));
  };
}

/** A failed request: its refusal record in a {@link Refusal}; where the server sent none (it did
 * not answer, or answered with no record), one line: what could not be done, and its error. */
export function Failure({ error, where, act, retry }: { error: unknown; where: Where } & Pick<RefusalProps, "act" | "retry">) {
  if (error instanceof ApiError && error.refusal) return <Refusal record={error.refusal} where={where} act={act} retry={retry} />;
  const what = where === "start" ? "Can't start" : where === "stopped" ? "It stopped" : where.failed;
  return (
    <div className="banner banner-bad" role="alert">
      <strong>{what}:</strong> {errorText(error)}
    </div>
  );
}

/** A recipe's check (`POST /v0/validate`): valid, with any warnings; or its refusal, with every
 * other problem the check found listed under it. */
export function RecipeCheck({ result }: { result: ValidateResponse }) {
  if (result.ok) {
    // How its choices go together, in the same plain words the preview gives, then the rest, each once.
    const compatLines = (result.compatibility?.findings ?? [])
      .filter((f) => !f.blocking && !f.blocks_run && f.state !== "compatible" && f.level !== "compatible")
      .map(compatSentence);
    const lines = [
      ...compatLines,
      ...compatNotes(result.compatibility),
      ...result.warnings.map(stripPaths),
    ].filter((line, i, all) => line && all.indexOf(line) === i);
    return (
      <div className="banner banner-good" role="status">
        The recipe is valid.
        {lines.length > 0 && (
          <ul>
            {lines.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        )}
      </div>
    );
  }
  // The server's refusal is its first error; without one, the first error is the sentence.
  const record = result.refused ?? { code: "refused", message: result.errors[0] ?? "" };
  const rest = [...result.errors.slice(1), ...result.warnings];
  return (
    <Refusal record={record} where={{ failed: "This recipe can't run" }}>
      {rest.length > 0 && (
        <ul className="refusal-list">
          {rest.map((m) => (
            <li key={m}>{stripPaths(m)}</li>
          ))}
        </ul>
      )}
    </Refusal>
  );
}
