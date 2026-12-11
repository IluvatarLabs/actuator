// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useMemo } from "react";
import { useApp } from "../context";
import { CONVERT_CHECK_WORDS, CONVERT_STAGE_WORDS, convertKernelsMissingWords, convertWhereWords, type RunReading } from "../run";
import { formatDuration, formatNumber, tokenWords, words } from "../strings";
import type { ConvertWhere, JobSummary } from "../types";
import { Chart } from "./Chart";

/** Where a conversion is: the summary's while it runs, where it stopped once it has ended. */
export function convertAt(job: JobSummary): ConvertWhere | null {
  return (job.status === "running" ? job.progress?.convert : job.stopped_at?.convert) ?? null;
}

/** The line under a conversion's name: the stage it is in and how far, its time left; the check it
 * runs; getting ready before its first step (or before it carries on, once resumed). */
export function convertSubline(job: JobSummary, reading: RunReading): string | null {
  if (reading.phase !== "running" || reading.cancelling) return null;
  const at = job.progress?.convert ?? null;
  const parts: (string | null)[] = [];
  if (at?.checking) parts.push(CONVERT_CHECK_WORDS[at.checking]);
  else if (at && at.stage_index != null && at.fresh) {
    parts.push(`Stage ${at.stage_index}${at.stages ? ` of ${at.stages}` : ""} · ${CONVERT_STAGE_WORDS[at.stage ?? ""] ?? words(at.stage ?? "")}`);
    if (at.fraction != null) parts.push(`${Math.floor(at.fraction * 100)}%`);
    const left = at.run_eta_seconds ?? null;
    parts.push(left != null ? `about ${formatDuration(left)} left` : at.stage_eta_seconds != null ? `this stage: about ${formatDuration(at.stage_eta_seconds)} left` : null);
  } else if (at && at.stage_index != null) {
    // A run carried on logs no new step until the one it is on ends (a long one can take minutes):
    // said so once loading is behind it, rather than "getting ready" all that time.
    const began = job.started_at ? Date.parse(job.started_at) : Number.NaN;
    const waiting = Number.isFinite(began) && Date.now() - began > 90000;
    parts.push(`${waiting ? "Carrying on" : "Getting ready to carry on"} ${convertWhereWords(at)}${waiting ? "; its next step is not logged yet" : ""}`);
  } else parts.push("Getting the model and its text ready");
  parts.push(reading.stopping);
  return parts.filter(Boolean).join(" · ");
}

/** What a conversion's progress rows say of one stage's training: how far it still is from the
 * original, lower being closer (stage 1: its new layers' outputs against the layers they replace;
 * later stages: its next-word predictions against the original's). */
function lossTitle(stage: string): string {
  return stage === "stage1" ? "How far its new layers are from the original's (lower is closer)" : "How far its answers are from the original's (lower is closer)";
}

/** The stages a conversion logged steps in, in order: the stage list of a conversion that ran to
 * its checks, whose summary carries no plan (a running one's is in its `progress`, a stopped one's
 * in its `stopped_at`). */
function loggedStages(rows: Record<string, unknown>[]): ConvertWhere["plan"] {
  const seen = new Map<string, { at: number; stage: string; tokens: number }>();
  for (const row of rows) {
    if (typeof row.stage !== "string" || typeof row.stage_index !== "number") continue;
    if (!seen.has(row.stage)) seen.set(row.stage, { at: row.stage_index, stage: row.stage, tokens: typeof row.stage_tokens === "number" ? row.stage_tokens : 0 });
  }
  return [...seen.values()].sort((a, b) => a.at - b.at).map(({ stage, tokens }) => ({ stage, tokens }));
}

/** A conversion's stages and checks, its figures while it trains, the curve of the stage it is in
 * or ended in (drawn from its logged steps), and a missing fast kernel said beside its speed (on
 * an NVIDIA card; elsewhere the run's own note says it runs without them). `settled`: its stream
 * has delivered everything for a job that has ended. */
export function ConvertProgress({ job, reading, rows, settled }: { job: JobSummary; reading: RunReading; rows: Record<string, unknown>[]; settled: boolean }) {
  const { doctor } = useApp();
  const at = convertAt(job);
  const running = reading.phase === "running" && !reading.cancelling;
  // Said only while it runs: afterwards its result says which rules it really ran on.
  const kernels = running && doctor?.device === "cuda" ? convertKernelsMissingWords(at?.kernels) : null;
  // With no plan in the summary (a conversion that ran to its checks), the stages are those that
  // logged steps, and it ended in the last stage that did.
  const logged = useMemo(() => loggedStages(rows), [rows]);
  const plan = at?.plan?.length ? at.plan : logged;
  const lastLogged = useMemo(() => {
    for (let i = rows.length - 1; i >= 0; i -= 1) if (typeof rows[i].stage === "string") return rows[i].stage as string;
    return null;
  }, [rows]);
  const current = at?.stage ?? lastLogged ?? null;
  const checking = at?.checking ?? null;
  const done = reading.ended === "completed";
  const index = current ? plan.findIndex((p) => p.stage === current) : -1;
  const stageState = (i: number): "done" | "now" | "todo" => {
    if (done || (checking && checking !== "saving")) return "done";
    if (i < index) return "done";
    if (i === index) {
      // The last step logged at its last planned step: that stage is trained.
      const trained = at?.step != null && at?.steps != null && at.step >= at.steps;
      return trained ? "done" : "now";
    }
    return "todo";
  };
  const checksState = done ? "done" : checking && checking !== "saving" ? "now" : "todo";

  // The curve of the stage it is in (or ended in): each stage measures a different difference.
  const shownStage = current ?? (plan.length ? plan[plan.length - 1].stage : null);
  const series = useMemo(() => {
    const pts = rows
      .filter((r) => r.stage === shownStage && typeof r.step === "number" && typeof r.loss === "number" && Number.isFinite(r.loss))
      .map((r) => ({ step: r.step as number, value: r.loss as number }));
    // A resumed stage logs its steps again from its saved place: the newest value of each step.
    const byStep = new Map(pts.map((p) => [p.step, p]));
    return [...byStep.values()].sort((a, b) => a.step - b.step);
  }, [rows, shownStage]);

  const kpis: { label: string; value: string; unit?: string }[] =
    running && at && at.fresh && !checking
      ? [
          at.tokens != null && at.stage_tokens != null ? { label: "This stage", value: `${tokenWords(at.tokens)} of ${tokenWords(at.stage_tokens)}`, unit: "tokens" } : null,
          at.tokens_per_second != null ? { label: "Speed", value: formatNumber(Math.round(at.tokens_per_second)), unit: "tokens a second" } : null,
          at.run_eta_seconds != null
            ? { label: "Time left", value: formatDuration(at.run_eta_seconds) }
            : at.stage_eta_seconds != null
              ? { label: "Time left in this stage", value: formatDuration(at.stage_eta_seconds) }
              : null,
          at.memory_gib != null ? { label: "Memory", value: formatNumber(at.memory_gib), unit: "GiB" } : null,
        ].filter((k): k is { label: string; value: string; unit?: string } => k !== null)
      : [];

  return (
    <>
      {plan.length > 0 && (
        <div className="phases" aria-label="Stages">
          {plan.map((p, i) => {
            const state = stageState(i);
            return (
              <span key={p.stage} className={state === "done" ? "is-done" : state === "now" && running ? "is-now" : "is-stopped"}>
                {state === "done" ? "✓" : state === "now" && running ? "●" : "○"} {i + 1}. {CONVERT_STAGE_WORDS[p.stage] ?? words(p.stage)}
              </span>
            );
          })}
          <span className={checksState === "done" ? "is-done" : checksState === "now" && running ? "is-now" : "is-stopped"}>
            {checksState === "done" ? "✓" : checksState === "now" && running ? "●" : "○"} {checking && checking !== "saving" && running ? CONVERT_CHECK_WORDS[checking] : "Checks"}
          </span>
        </div>
      )}

      {kernels && (
        <div className="banner banner-note" role="note">
          {kernels}
        </div>
      )}

      {kpis.length > 0 && (
        <div className="kpis">
          {kpis.map((k) => (
            <div key={k.label} className="kpi">
              <div className="kpi-label">{k.label}</div>
              <div className="kpi-value">
                {k.value}
                {k.unit && <span className="kpi-unit">{k.unit}</span>}
              </div>
            </div>
          ))}
        </div>
      )}

      {series.length > 0 && shownStage ? (
        <div className="chart-card">
          <Chart title={lossTitle(shownStage)} series={[{ id: "loss", label: CONVERT_STAGE_WORDS[shownStage] ?? words(shownStage), color: "var(--accent)", points: series }]} height={210} smoothable />
        </div>
      ) : (
        // "No steps" is said only of a job that has ended and whose steps have all arrived.
        <div className="empty-card">{running || reading.phase === "queued" ? "Its curve appears when it logs its first step." : settled ? "It logged no steps." : "Reading its steps…"}</div>
      )}
    </>
  );
}
