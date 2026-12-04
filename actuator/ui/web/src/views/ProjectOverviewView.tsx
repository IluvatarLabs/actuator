import { useEffect, useState } from "react";
import type { ActuatorClient } from "../api";
import { IconAlert, IconChat, IconCheck, IconCompare, IconExport, IconPlay, IconPlus } from "../components/Icons";
import { OUTCOME_META, formatRelativeTime } from "../strings";
import {
  extractHeldoutCounts,
  isReceiptTampered,
  resolveEffectiveOutcome,
} from "../utils/verdict";
import type { JobDocuments, JobSummary, ProjectSummary } from "../types";

interface ProjectOverviewViewProps {
  client: ActuatorClient;
  project: ProjectSummary;
  runs: JobSummary[];
  docsByJobId?: Record<string, JobDocuments>;
  onNewRun: () => void;
  onSelectRun: (jobId: string, stage?: "setup" | "training" | "results" | "chat" | "export") => void;
  onTrainAgain: (job: JobSummary) => void;
  onCompare: (selectedIds?: string[]) => void;
}

export function ProjectOverviewView({
  client,
  project,
  runs,
  docsByJobId,
  onNewRun,
  onSelectRun,
  onTrainAgain,
  onCompare,
}: ProjectOverviewViewProps) {
  const [checkedIds, setCheckedIds] = useState<string[]>([]);
  const [localDocs, setLocalDocs] = useState<Record<string, JobDocuments>>({});

  const mergedDocs = { ...localDocs, ...(docsByJobId || {}) };

  useEffect(() => {
    let active = true;
    const finished = runs.filter((r) => r.status === "finished").slice(0, 10);
    for (const run of finished) {
      if (mergedDocs[run.id]) continue;
      client
        .jobDocuments(run.id)
        .then((d) => {
          if (active) setLocalDocs((prev) => ({ ...prev, [run.id]: d }));
        })
        .catch(() => {});
    }
    return () => {
      active = false;
    };
  }, [client, runs, docsByJobId]);

  const bestRun =
    runs.find(
      (r) =>
        r.status === "finished" &&
        resolveEffectiveOutcome(r, mergedDocs[r.id]?.receipt, mergedDocs[r.id]) === "better",
    ) ||
    runs.find(
      (r) =>
        r.status === "finished" &&
        r.exit_code === 0 &&
        !isReceiptTampered(mergedDocs[r.id]?.receipt, r, mergedDocs[r.id]),
    ) ||
    runs[0] ||
    null;

  const toggleChecked = (id: string) => {
    setCheckedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev.slice(-3), id],
    );
  };

  const bestDocs = bestRun ? mergedDocs[bestRun.id] : null;
  const bestReceipt = bestDocs?.receipt || null;
  const bestTampered = isReceiptTampered(bestReceipt, bestRun, bestDocs);
  const bestHeldout =
    (bestReceipt?.heldout as Record<string, unknown> | undefined) ||
    (bestRun?.heldout as Record<string, unknown> | undefined) ||
    null;
  const bestCounts = !bestTampered ? extractHeldoutCounts(bestHeldout) : null;
  const bestOutcomeKey = resolveEffectiveOutcome(bestRun, bestReceipt, bestDocs);
  const bestOutcome = bestOutcomeKey ? OUTCOME_META[bestOutcomeKey] : null;
  const bestRunNumber = bestRun ? runs.length - runs.findIndex((r) => r.id === bestRun.id) : null;

  return (
    <div className="workspace-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">{project.name}</h1>
          <p className="page-sub">
            {Array.isArray(project.examples) && project.examples.length > 0
              ? `${project.examples.map((e) => e.name).slice(0, 2).join(", ")} · `
              : ""}
            {runs.length} {runs.length === 1 ? "run" : "runs"} · updated{" "}
            {formatRelativeTime(project.updated_at)}
          </p>
        </div>
        <div className="header-actions">
          {runs.length >= 2 && (
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => onCompare(checkedIds.length >= 2 ? checkedIds : undefined)}
            >
              <IconCompare size={14} />
              {checkedIds.length >= 2 ? `Compare (${checkedIds.length})` : "Compare Runs"}
            </button>
          )}
          <button type="button" className="btn btn-primary" onClick={onNewRun}>
            <IconPlus size={14} />
            New Run
          </button>
        </div>
      </div>

      {/* Quiet best-result summary row — strictly verified */}
      {bestRun && bestRun.status === "finished" && (
        <section className="verdict-quiet-row">
          <div className="verdict-quiet-left">
            <span className={`verdict-mark verdict-mark-${bestOutcome?.tone || "neutral"}`}>
              {bestOutcome?.tone === "good" ? <IconCheck size={15} /> : <IconAlert size={15} />}
            </span>
            <div className="verdict-quiet-copy">
              <strong>
                Run {bestRunNumber}{" "}
                {bestOutcome ? `— ${bestOutcome.label.toLowerCase()}` : "finished"}
              </strong>
              {bestCounts && (
                <span className="muted">
                  {bestCounts.better} better · {bestCounts.ties} same · {bestCounts.worse} worse
                  {bestCounts.n ? ` of ${bestCounts.n} held-out` : ""}
                </span>
              )}
            </div>
          </div>
          {!bestTampered && bestRun.exit_code === 0 && (
            <div className="btn-group">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => onSelectRun(bestRun.id, "chat")}
              >
                <IconChat size={14} />
                Chat &amp; Compare
              </button>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => onSelectRun(bestRun.id, "export")}
              >
                <IconExport size={14} />
                Export
              </button>
            </div>
          )}
        </section>
      )}

      {/* Runs Table */}
      <section className="panel panel-flush">
        <div className="panel-head panel-head-pad">
          <h2>Runs</h2>
          {runs.length >= 2 && (
            <span className="muted">Select 2–4 rows to overlay curves and diff settings</span>
          )}
        </div>
        {runs.length === 0 ? (
          <div className="empty-state">
            <h3>No runs in this project yet</h3>
            <p className="muted">Start a run to train, evaluate on held-out examples, and export.</p>
            <button type="button" className="btn btn-primary" onClick={onNewRun}>
              <IconPlus size={14} />
              Start First Run
            </button>
          </div>
        ) : (
          <div className="table-scroll">
            <table className="data-table data-table-interactive">
              <thead>
                <tr>
                  {runs.length >= 2 && <th className="col-check" aria-label="Select for compare" />}
                  <th>Run</th>
                  <th>Result</th>
                  <th className="num">Better</th>
                  <th className="num">Same</th>
                  <th className="num">Worse</th>
                  <th>Starting Model</th>
                  <th>Schedule</th>
                  <th>Started</th>
                  <th className="num">Actions</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((run, idx) => {
                  const runNum = runs.length - idx;
                  const req = (run.request || {}) as Record<string, unknown>;
                  const runDocs = mergedDocs[run.id] || null;
                  const receipt = runDocs?.receipt || null;
                  const tampered = isReceiptTampered(receipt, run, runDocs);
                  const effKey = resolveEffectiveOutcome(run, receipt, runDocs);
                  const outcome = effKey ? OUTCOME_META[effKey] : null;
                  const held =
                    (receipt?.heldout as Record<string, unknown> | undefined) ||
                    (run.heldout as Record<string, unknown> | undefined) ||
                    null;
                  const counts = !tampered ? extractHeldoutCounts(held) : null;
                  const isChecked = checkedIds.includes(run.id);
                  const modelName = String(req.model || "Auto");
                  const preset = String(req.mode || req.recipe || run.kind);
                  return (
                    <tr
                      key={run.id}
                      className={isChecked ? "is-selected" : ""}
                      onClick={() =>
                        onSelectRun(run.id, run.status === "finished" ? "results" : "training")
                      }
                    >
                      {runs.length >= 2 && (
                        <td
                          className="col-check"
                          onClick={(e) => {
                            e.stopPropagation();
                          }}
                        >
                          <input
                            type="checkbox"
                            checked={isChecked}
                            aria-label={`Select Run ${runNum} for comparison`}
                            onChange={() => toggleChecked(run.id)}
                          />
                        </td>
                      )}
                      <td>
                        <strong>Run {runNum}</strong>
                        <span className="run-sub-id">{run.kind}</span>
                      </td>
                      <td>
                        {run.status === "running" ? (
                          <span className="status-inline status-live">
                            <span className="dot dot-live dot-pulse" /> Training
                          </span>
                        ) : run.status === "queued" ? (
                          <span className="status-inline status-warn">
                            <span className="dot dot-warn" /> Queued
                          </span>
                        ) : outcome ? (
                          <span className={`status-inline status-${outcome.tone}`}>
                            <span className={`dot dot-${outcome.tone}`} /> {outcome.short}
                          </span>
                        ) : run.exit_code === 0 ? (
                          <span className="status-inline">
                            <span className="dot dot-neutral" /> Finished
                          </span>
                        ) : (
                          <span className="status-inline status-bad">
                            <span className="dot dot-bad" /> Failed
                          </span>
                        )}
                      </td>
                      <td className="num">{counts ? String(counts.better) : "—"}</td>
                      <td className="num">{counts ? String(counts.ties) : "—"}</td>
                      <td className="num">{counts ? String(counts.worse) : "—"}</td>
                      <td>
                        <span className="truncate-inline" title={modelName}>
                          {modelName}
                        </span>
                      </td>
                      <td className="muted">{preset}</td>
                      <td className="muted">{formatRelativeTime(run.created_at)}</td>
                      <td
                        className="num"
                        onClick={(e) => {
                          e.stopPropagation();
                        }}
                      >
                        <div className="row-actions">
                          <button
                            type="button"
                            className="btn btn-ghost btn-sm"
                            onClick={() => onTrainAgain(run)}
                          >
                            <IconPlay size={13} />
                            Again
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
