// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useMemo, useState } from "react";
import { IconChevronDown, IconMore } from "../components/Icons";
import { Menu, useMenu, type MenuEntry } from "../components/Menu";
import { judgesCopy, pipelineRoot } from "../compress";
import { useApp, usePrimary } from "../context";
import { PathAction } from "../components/PathAction";
import { DownloadButton } from "../components/Download";
import { filesHere, REVEAL_LABEL, revealOrCopy } from "../desktop";
import { emptyDraft } from "../draft";
import { busyForRemoval, isLeftover, KIND_WORDS, projectRuns, readRun, runName } from "../run";
import { formatBytes, formatWhen, modelShort, took } from "../strings";
import type { JobSummary, RunKind } from "../types";
import { exportLabel } from "./ExportView";
import { CONVERT_TITLE } from "./ConvertSetupView";

/** The kind of a comparison of a smaller copy with its full model. */
const CHECKED_COPY = "Smaller copy checked";

type SortKey = "run" | "result" | "better" | "started" | "took";

const TONE_ORDER: Record<string, number> = { good: 0, neutral: 1, live: 2, warn: 3, bad: 4 };

function seconds(job: JobSummary): number {
  if (!job.started_at || !job.finished_at) return -1;
  return (Date.parse(job.finished_at) - Date.parse(job.started_at)) / 1000;
}

/** Labels for New Run's kinds. */
const NEW_RUN_KINDS: [RunKind, string][] = [
  ["search", "Search"],
  ["eval", "Judge on Another Test"],
  ["merge", "Merge Models"],
  ["steer", "Concept Steering"],
  ["abliterate", "Remove Refusals"],
  ["convert", CONVERT_TITLE],
  ["recipe", "Run a Recipe File"],
  ["compress", "Shrink a Model"],
];

/** Project overview: best run summary and a sortable table of all runs. */
export function ProjectView({ project }: { project: string }) {
  const { client, jobs, projects, go, openRun, trainAgain, removeRun, startDraft, everySetting, say, settings } = useApp();
  // Show in Finder where the run's folder is on this computer; else Copy Folder Path.
  const here = filesHere(client.connection.mode);
  const allowAbliteration = settings?.allow_abliteration?.value === true;
  const summary = projects.find((p) => p.name === project) ?? null;
  const runs = useMemo(() => projectRuns(jobs, project), [jobs, project]);
  // Exports, pushes and judgings whose run was removed without them: no run's page shows them, so
  // they are listed here, apart from the runs, to be found and removed.
  const leftovers = useMemo(
    () => jobs.filter((j) => j.project === project && isLeftover(j, jobs)).sort((a, b) => b.created_at.localeCompare(a.created_at)),
    [jobs, project],
  );
  const [sort, setSort] = useState<{ key: SortKey; dir: 1 | -1 }>({ key: "run", dir: -1 });
  const [checked, setChecked] = useState<string[]>([]);
  const newRun = useMenu();
  const rowMenu = useMenu();
  const [menuJob, setMenuJob] = useState<JobSummary | null>(null);

  usePrimary("New Training Run", () => startDraft(emptyDraft(project)));

  const index = useMemo(() => new Map(runs.map((r, i) => [r.id, i])), [runs]);
  const sorted = useMemo(() => {
    const value = (j: JobSummary): number | string => {
      const r = readRun(j);
      if (sort.key === "run") return index.get(j.id) ?? 0;
      if (sort.key === "result") return `${TONE_ORDER[r.tone] ?? 9}-${r.word}`;
      if (sort.key === "better") return r.counts && r.counts.n ? r.counts.better / r.counts.n : -1;
      if (sort.key === "started") return j.created_at;
      return seconds(j);
    };
    return [...runs].sort((a, b) => {
      const va = value(a);
      const vb = value(b);
      return (va < vb ? -1 : va > vb ? 1 : 0) * sort.dir;
    });
  }, [runs, sort, index]);

  const best = useMemo(() => {
    let top: { job: JobSummary; score: number } | null = null;
    for (const j of runs) {
      const r = readRun(j);
      if (r.outcome !== "better" || !r.counts || !r.counts.n || !r.hasModel) continue;
      const score = (r.counts.better - r.counts.worse) / r.counts.n;
      if (!top || score > top.score) top = { job: j, score };
    }
    return top?.job ?? null;
  }, [runs]);
  const latest = runs[runs.length - 1] ?? null;
  const againFrom = [...runs].reverse().find((j) => ["train", "recipe"].includes(j.kind) && readRun(j).phase === "ended") ?? null;

  const header = (key: SortKey, label: string, numeric = false) => (
    <th aria-sort={sort.key === key ? (sort.dir === 1 ? "ascending" : "descending") : "none"} className={numeric ? "num" : ""}>
      <button type="button" className="th-sort" onClick={() => setSort((s) => ({ key, dir: s.key === key ? (s.dir === 1 ? -1 : 1) : key === "run" || key === "started" ? -1 : 1 }))}>
        {label}
        {sort.key === key && <span className="th-arrow">{sort.dir === 1 ? "▲" : "▼"}</span>}
      </button>
    </th>
  );

  const rowItems = (job: JobSummary): MenuEntry[] => {
    const r = readRun(job);
    return [
      { label: "Open", run: () => openRun(job) },
      { label: "Chat", disabled: !r.hasModel, run: () => go({ to: "run", jobId: job.id, stage: "chat" }) },
      { label: "Export…", disabled: !(r.canExport || r.hasHarnessArtifact), run: () => go({ to: "run", jobId: job.id, stage: "export" }) },
      { label: "Train Again", disabled: !(["train", "recipe"].includes(job.kind) && r.phase === "ended"), run: () => trainAgain(job) },
      { label: here ? REVEAL_LABEL : "Copy Folder Path", run: () => revealOrCopy(job.report, here, say) },
      "separator",
      {
        label: "Remove…",
        danger: true,
        disabled: busyForRemoval(job, jobs),
        detail: busyForRemoval(job, jobs) ? "while it or a job using it is running" : undefined,
        run: () => removeRun(job),
      },
    ];
  };

  const bestReading = best ? readRun(best) : null;
  const latestReading = latest ? readRun(latest) : null;

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>{project}</h1>
          <p className="subline">
            {runs.length ? `${runs.length} ${runs.length === 1 ? "run" : "runs"}` : leftovers.length ? "No runs" : "No runs yet"}
            {summary?.updated_at ? ` · last changed ${formatWhen(summary.updated_at)}` : ""}
          </p>
        </div>
        <div className="head-actions">
          <button type="button" className="btn" disabled={checked.length < 2} title={checked.length < 2 ? "Tick two or more runs to compare them" : undefined} onClick={() => go({ to: "compare", project, ids: checked })}>
            Compare{checked.length >= 2 ? ` ${checked.length}` : ""}
          </button>
          <button type="button" className="btn" aria-haspopup="menu" onClick={(e) => newRun.openUnder(e.currentTarget, true)}>
            New Run
            <IconChevronDown size={12} />
          </button>
        </div>
      </header>

      {best && bestReading?.counts ? (
        <section className="best">
          <div>
            <strong>{runName(best)} is the best so far.</strong>{" "}
            <span>
              Better than the original on {bestReading.counts.better} of {bestReading.counts.n} held-back examples, worse on {bestReading.counts.worse}.
            </span>
          </div>
          <div className="best-actions">
            <button type="button" className="btn btn-sm" onClick={() => go({ to: "run", jobId: best.id, stage: "chat" })}>
              Chat
            </button>
            <button type="button" className="btn btn-sm" onClick={() => go({ to: "run", jobId: best.id, stage: "export" })}>
              Export…
            </button>
          </div>
        </section>
      ) : latest && latestReading ? (
        <section className="best">
          <div>
            <strong>{runName(latest)}:</strong> <span className={`tone-${latestReading.tone}`}>{latestReading.headline}</span>
          </div>
        </section>
      ) : (
        <section className="empty-card">
          {leftovers.length ? "No runs in this project." : "No runs in this project yet."}{" "}
          <button type="button" className="link" onClick={() => startDraft(emptyDraft(project))}>
            Set one up
          </button>
        </section>
      )}

      {runs.length > 0 && (
        <div className="table-wrap">
          <table className="table runs-table">
            <thead>
              <tr>
                <th className="col-check">
                  <span className="sr-only">Compare</span>
                </th>
                {header("run", "Run")}
                {header("result", "Result")}
                {header("better", "Better", true)}
                <th className="num">Same</th>
                <th className="num">Worse</th>
                <th>Starting model</th>
                <th>Kind</th>
                {header("started", "Started")}
                {header("took", "Took")}
                <th className="col-menu">
                  <span className="sr-only">Actions</span>
                </th>
              </tr>
            </thead>
            <tbody>
              {sorted.map((job) => {
                const r = readRun(job);
                // A resumed pipeline started from its first run's model; a check, from the full model it compared with.
                const req = ((pipelineRoot(job, jobs) ?? job).request || {}) as Record<string, unknown>;
                const startedFrom = typeof req.model === "string" ? req.model : judgesCopy(job) && typeof req.against === "string" ? req.against : null;
                // A model one of this project's runs kept reads as that run.
                const fromRun = (path: string) => {
                  const maker = jobs.find((j) => j.report === path);
                  return maker ? runName(maker) : null;
                };
                const isChecked = checked.includes(job.id);
                return (
                  <tr
                    key={job.id}
                    tabIndex={0}
                    onClick={() => openRun(job)}
                    onKeyDown={(e) => e.key === "Enter" && openRun(job)}
                    onContextMenu={(e) => {
                      e.preventDefault();
                      setMenuJob(job);
                      rowMenu.openAt(e.clientX, e.clientY);
                    }}
                  >
                    <td className="col-check" onClick={(e) => e.stopPropagation()}>
                      <input
                        type="checkbox"
                        aria-label={`Compare ${runName(job)}`}
                        checked={isChecked}
                        onChange={() => setChecked((c) => (isChecked ? c.filter((x) => x !== job.id) : [...c, job.id]))}
                      />
                    </td>
                    <td className="cell-strong">{runName(job)}</td>
                    <td>
                      <span className={`dot dot-${r.tone}`} /> <span className={`tone-${r.tone}`}>{r.word}</span>
                      {r.stop && r.outcome && <span className="muted">, {r.stop}</span>}
                    </td>
                    {/* No better / same / worse for a run whose answers failed their check: those counts only say how closely it predicts the expected answers (its own page shows them so). */}
                    <td className="num mono">{r.counts && r.outcome !== "generation_warning" ? r.counts.better : ""}</td>
                    <td className="num mono">{r.counts && r.outcome !== "generation_warning" ? r.counts.same : ""}</td>
                    <td className="num mono">{r.counts && r.outcome !== "generation_warning" ? r.counts.worse : ""}</td>
                    <td className="truncate">{startedFrom ? (fromRun(startedFrom) ?? modelShort(startedFrom)) : ""}</td>
                    <td>
                      {judgesCopy(job)
                        ? CHECKED_COPY
                        : job.kind === "resume" && pipelineRoot(job, jobs)
                          ? `${KIND_WORDS.pipeline}, resumed`
                          : KIND_WORDS[job.kind] ?? job.kind}
                    </td>
                    <td>{formatWhen(job.created_at)}</td>
                    <td>{took(job.started_at, job.finished_at)}</td>
                    <td className="col-menu" onClick={(e) => e.stopPropagation()}>
                      <button
                        type="button"
                        className="icon-btn"
                        aria-label={`${runName(job)} actions`}
                        onClick={(e) => {
                          setMenuJob(job);
                          rowMenu.openUnder(e.currentTarget, true);
                        }}
                      >
                        <IconMore size={15} />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
      {leftovers.length > 0 && (
        <section className="panel">
          <div className="panel-head">
            <h2>Left Over From Removed Runs</h2>
          </div>
          <div className="list">
            {leftovers.map((j) => {
              const r = readRun(j);
              const what = judgesCopy(j) ? CHECKED_COPY : j.kind === "eval" ? KIND_WORDS.eval : exportLabel(j, []);
              return (
                <div key={j.id} className="list-row">
                  <button type="button" className="list-main link-row" onClick={() => openRun(j)}>
                    {what}
                  </button>
                  <span className={`tone-${r.tone}`}>{r.word}</span>
                  <span className="muted">
                    {[j.artifact?.size_bytes != null ? formatBytes(j.artifact.size_bytes) : null, formatWhen(j.created_at)].filter(Boolean).join(" · ")}
                  </span>
                  {j.artifact?.path && <PathAction path={j.artifact.path} onError={(text) => say(text)} />}
                  <DownloadButton job={j} />
                  <button
                    type="button"
                    className="btn btn-sm"
                    disabled={busyForRemoval(j, jobs)}
                    title={busyForRemoval(j, jobs) ? "Can be removed once it finishes" : undefined}
                    onClick={() => removeRun(j, what)}
                  >
                    Remove…
                  </button>
                </div>
              );
            })}
          </div>
        </section>
      )}
      {everySetting && summary && <p className="muted note mono">{summary.job_ids.length} jobs · {summary.examples.length} example files</p>}

      {newRun.at && (
        <Menu
          label="New run"
          at={newRun.at}
          onClose={newRun.close}
          items={[
            { label: "Training Run", run: () => startDraft(emptyDraft(project)) },
            { label: "Train Again", disabled: !againFrom, detail: againFrom ? runName(againFrom) : undefined, run: () => againFrom && trainAgain(againFrom) },
            "separator",
            ...NEW_RUN_KINDS.filter(([kind]) => kind !== "abliterate" || allowAbliteration).map(([kind, label]) => ({
              label: `${label}…`,
              disabled: kind === "eval" && !runs.some((j) => readRun(j).hasModel),
              run: () => go({ to: "setup", project, kind, from: kind === "eval" ? best?.id ?? [...runs].reverse().find((j) => readRun(j).hasModel)?.id : undefined }),
            })),
          ]}
        />
      )}
      {rowMenu.at && menuJob && (
        <Menu
          label={`${runName(menuJob)} actions`}
          at={rowMenu.at}
          onClose={() => {
            rowMenu.close();
            setMenuJob(null);
          }}
          items={rowItems(menuJob)}
        />
      )}
    </div>
  );
}
