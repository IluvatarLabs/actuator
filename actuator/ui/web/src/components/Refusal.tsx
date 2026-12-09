// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import type { ReactNode } from "react";
import { ApiError } from "../api";
import { useApp } from "../context";
import { emptyDraft, keyFlag, withRemedy } from "../draft";
import { BIND, optionForFlag, optionLabel, optionMap, showValue } from "../settings";
import { errorText, stripPaths } from "../strings";
import type { AddonInfo, JobSummary, RefusalRecord, RemedyItem, TrainOption, ValidateResponse } from "../types";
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
  addon_locked: "this add-on is locked in Settings",
};

/** The command the core names for signing in to Hugging Face; the app signs in from Settings. */
const SIGN_IN = "hf auth login";

export function refusalTitle(record: RefusalRecord, where: Where): string {
  const cause = CAUSES[record.code];
  if (where === "start") return cause ? `Can't start: ${cause}` : "Can't start as set up";
  if (where === "stopped") return cause ? cause[0].toUpperCase() + cause.slice(1) : "Why it stopped";
  return cause ? `${where.failed}: ${cause}` : where.failed;
}

/** The record's own sentence: `plain` where the server gives it, else `message`. */
function refusalSentence(record: RefusalRecord): string {
  return stripPaths((record.plain || record.message || record.reason || "").trim());
}

/** A remedy that changes what is being set up, in the design's words; null for one the screens
 * cannot apply (a setting the server does not list). */
function remedyLabel(remedy: RemedyItem, options: TrainOption[] | null): string | null {
  if (remedy.choose === "model") return "Choose Another Model";
  if (remedy.choose === "data") return "Choose Other Examples";
  if (remedy.choose === "reward") return "Set How Answers Are Scored";
  if (remedy.recipe) return `Use ${remedy.recipe.split(/[-_]+/).map((w) => (w ? w[0].toUpperCase() + w.slice(1) : w)).join(" ")}`;
  if (remedy.set) {
    const listed = optionMap(options);
    const parts = Object.entries(remedy.set).map(([key, value]) => {
      const opt = optionForFlag(options, keyFlag(key)) ?? listed.get(key) ?? null;
      return opt ? `${optionLabel(opt)} to ${showValue(value)}` : null;
    });
    return parts.length > 0 && parts.every(Boolean) ? `Set ${parts.join(", ")}` : null;
  }
  return null;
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
  children?: ReactNode;
}

/**
 * Every refusal, everywhere: the server's record and nothing else. Its title from its code, for
 * where it stands; its sentence; each remedy as the one button that applies it. A command is
 * never shown (signing in to Hugging Face is Settings' Sign In); an add-on the record names that
 * is installed now is said to be, with the action that tries again.
 */
export function Refusal({ record, where, act, retry, children }: RefusalProps) {
  const { addons, options, requestAddon, go } = useApp();
  const sentence = refusalSentence(record);
  const done: AddonInfo[] = [];
  const actions: ReactNode[] = [];
  (record.remedies || []).forEach((remedy, i) => {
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
    const label = remedyLabel(remedy, options);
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
  if ((record.code === "abliteration_locked" || record.code === "addon_locked") && actions.length === 0)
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
const TEXT_SOURCES = new Set(["search", "merge"]);

/** What tries a refused or stopped job again: Train Again (its setup, from the run) for a training
 * run or a recipe file's run; for any other job, the same request again. */
export function useTryAgain(job: JobSummary): { label: string; run: () => void } {
  const { client, trainAgain, upsertJob, go, fail } = useApp();
  if (job.kind === "train" || job.kind === "recipe") return { label: "Train Again", run: () => trainAgain(job) };
  return {
    label: "Try Again",
    run: () => {
      const body: Record<string, unknown> = { ...(job.request || {}), kind: job.kind };
      if (body.source_path === undefined && body.source_hub === undefined && TEXT_SOURCES.has(job.kind) && job.source) body.source_path = job.source;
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
    if (Object.keys(withRemedy(emptyDraft(), remedy, options, null).values).length === 0) return null;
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
    return (
      <div className="banner banner-good" role="status">
        The recipe is valid.
        {result.warnings.length > 0 && (
          <ul>
            {result.warnings.map((w) => (
              <li key={w}>{stripPaths(w)}</li>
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
