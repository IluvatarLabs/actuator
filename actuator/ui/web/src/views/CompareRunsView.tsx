import { useEffect, useMemo, useState } from "react";
import type { ActuatorClient } from "../api";
import { LossChart } from "../components/LossChart";
import { OUTCOME_META } from "../strings";
import type { JobDocuments, JobSummary, MetricRow } from "../types";
import {
  extractHeldoutCounts,
  isReceiptTampered,
  resolveEffectiveOutcome,
} from "../utils/verdict";

interface CompareRunsViewProps {
  client: ActuatorClient;
  project: string;
  runs: JobSummary[];
  docsByJobId?: Record<string, JobDocuments>;
  initialSelected?: string[];
  onClose: () => void;
  onSelectRun: (jobId: string) => void;
}

const SERIES_COLORS = ["var(--accent-text)", "var(--warn)", "var(--good)", "#9b6dff"];

const TOP_LEVEL_DIFF_KEYS = [
  "model",
  "goal",
  "eval",
  "engine",
  "full_finetuning",
  "strict_gate",
  "no_eval",
  "verify_export",
  "teacher",
  "reward",
  "source_hub",
  "preserve_kl",
  "adaptive_kl",
  "replay_mix",
  "early_stop",
  "safety_interlock",
  "dev",
  "unseen",
  "gpus",
  "export",
] as const;

function formatDiffVal(v: unknown): string {
  if (v === undefined || v === null || v === "") return "—";
  if (typeof v === "string" || typeof v === "number" || typeof v === "boolean") {
    return String(v);
  }
  return JSON.stringify(v);
}

export function CompareRunsView({
  client,
  project,
  runs,
  docsByJobId,
  initialSelected,
  onClose,
  onSelectRun,
}: CompareRunsViewProps) {
  const [selectedIds, setSelectedIds] = useState<string[]>(() =>
    initialSelected && initialSelected.length >= 2
      ? initialSelected
      : runs.slice(0, 2).map((r) => r.id),
  );
  const [metricKey, setMetricKey] = useState<"loss" | "learning_rate" | "grad_norm">("loss");
  const [metricsByJob, setMetricsByJob] = useState<Record<string, MetricRow[]>>({});
  const [fetchedDocs, setFetchedDocs] = useState<Record<string, JobDocuments>>({});

  const mergedDocs = useMemo(
    () => ({ ...(docsByJobId || {}), ...fetchedDocs }),
    [docsByJobId, fetchedDocs],
  );

  const runNumById = useMemo(() => {
    const map: Record<string, number> = {};
    runs.forEach((r, idx) => {
      map[r.id] = runs.length - idx;
    });
    return map;
  }, [runs]);

  useEffect(() => {
    let active = true;
    for (const jid of selectedIds) {
      if (!metricsByJob[jid]) {
        client
          .jobMetrics(jid, 0)
          .then((res) => {
            if (active) setMetricsByJob((prev) => ({ ...prev, [jid]: res.rows as MetricRow[] }));
          })
          .catch(() => {});
      }
      if (!mergedDocs[jid]) {
        client
          .jobDocuments(jid)
          .then((res) => {
            if (active) setFetchedDocs((prev) => ({ ...prev, [jid]: res }));
          })
          .catch(() => {});
      }
    }
    return () => {
      active = false;
    };
  }, [client, selectedIds, mergedDocs, metricsByJob]);

  const selectedRuns = useMemo(
    () =>
      selectedIds
        .map((id) => runs.find((r) => r.id === id))
        .filter((r): r is JobSummary => Boolean(r)),
    [selectedIds, runs],
  );

  const toggleRun = (id: string) => {
    setSelectedIds((prev) => {
      if (prev.includes(id)) {
        return prev.length > 1 ? prev.filter((x) => x !== id) : prev;
      }
      return [...prev.slice(-3), id];
    });
  };

  const chartSeries = useMemo(
    () =>
      selectedRuns.map((run, idx) => ({
        id: run.id,
        label: `Run ${runNumById[run.id] ?? idx + 1}`,
        color: SERIES_COLORS[idx % SERIES_COLORS.length],
        points: (metricsByJob[run.id] || [])
          .filter((m) => typeof m.step === "number" && typeof m[metricKey] === "number")
          .map((m) => ({ step: m.step as number, value: m[metricKey] as number })),
      })),
    [selectedRuns, metricsByJob, runNumById, metricKey],
  );

  const diffKeys = useMemo(() => {
    const allKeys = new Set<string>();
    const perRun = selectedRuns.map((r) => {
      const req = (r.request || {}) as Record<string, unknown>;
      const flat: Record<string, string> = {
        kind: r.kind,
        preset: formatDiffVal(req.mode ?? req.recipe ?? "balanced"),
      };
      for (const k of TOP_LEVEL_DIFF_KEYS) {
        if (req[k] !== undefined && req[k] !== null && req[k] !== false) {
          flat[k] = formatDiffVal(req[k]);
        } else if (k === "model" || k === "goal" || k === "eval" || k === "engine") {
          flat[k] = formatDiffVal(
            req[k] ?? (k === "eval" ? "fast" : k === "engine" ? "actuator" : "auto"),
          );
        }
      }
      if (req.columns && typeof req.columns === "object") {
        flat.columns = JSON.stringify(req.columns);
      }
      const overrides = (req.overrides || {}) as Record<string, unknown>;
      for (const [k, v] of Object.entries(overrides)) {
        flat[k] = formatDiffVal(v);
      }
      Object.keys(flat).forEach((k) => allKeys.add(k));
      return flat;
    });
    return Array.from(allKeys)
      .filter((key) => new Set(perRun.map((m) => m[key] ?? "—")).size > 1)
      .map((key) => ({ key, values: perRun.map((m) => m[key] ?? "—") }));
  }, [selectedRuns]);

  return (
    <div className="workspace-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Compare Runs · {project}</h1>
          <p className="page-sub">
            Overlay training curves, paired held-out counts, and the exact settings that changed.
          </p>
        </div>
        <button type="button" className="btn btn-secondary" onClick={onClose}>
          Back to Project
        </button>
      </div>

      {/* Run selector chips */}
      <div className="chip-row">
        {runs.map((run) => {
          const idx = selectedIds.indexOf(run.id);
          const selected = idx !== -1;
          const num = runNumById[run.id];
          const runDocs = mergedDocs[run.id] || null;
          const effOutcome = resolveEffectiveOutcome(run, runDocs?.receipt, runDocs);
          const chipLabel = effOutcome ? OUTCOME_META[effOutcome]?.short || effOutcome : run.status;
          return (
            <button
              key={run.id}
              type="button"
              className={`compare-chip ${selected ? "is-active" : ""}`}
              onClick={() => toggleRun(run.id)}
            >
              {selected && (
                <span
                  className="chart-swatch"
                  style={{ background: SERIES_COLORS[idx % SERIES_COLORS.length] }}
                />
              )}
              <strong>Run {num}</strong>
              {chipLabel && <span className="muted">{chipLabel}</span>}
            </button>
          );
        })}
      </div>

      {/* Overlaid Curves */}
      <div className="stack-sm">
        <div className="row-between">
          <div className="segmented segmented-sm">
            {(
              [
                ["loss", "Training Loss"],
                ["learning_rate", "Learning Rate"],
                ["grad_norm", "Grad Norm"],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                className={`seg-btn ${metricKey === k ? "is-active" : ""}`}
                onClick={() => setMetricKey(k)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
        <LossChart
          series={chartSeries}
          yLabel={
            metricKey === "loss"
              ? "Overlaid Training Loss"
              : metricKey === "learning_rate"
                ? "Overlaid Learning Rate"
                : "Overlaid Gradient Norm"
          }
          showSmoothing={metricKey !== "learning_rate"}
          valueFormatter={
            metricKey === "learning_rate" ? (v) => (v === 0 ? "0" : v.toExponential(1)) : undefined
          }
          emptyText="Select runs with logged metrics to overlay their curves."
        />
      </div>

      {/* Verdict Summary Table */}
      <section className="panel panel-flush">
        <div className="panel-head panel-head-pad">
          <h2>Verdict Comparison</h2>
        </div>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Run</th>
                <th>Verdict</th>
                <th className="num">Better</th>
                <th className="num">Same</th>
                <th className="num">Worse</th>
                <th className="num">Final Loss</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {selectedRuns.map((run, idx) => {
                const m = metricsByJob[run.id] || [];
                const lastLoss = [...m].reverse().find((r) => typeof r.loss === "number")?.loss;
                const runDocs = mergedDocs[run.id] || null;
                const receipt = runDocs?.receipt || null;
                const tampered = isReceiptTampered(receipt, run, runDocs);
                const effOutcome = resolveEffectiveOutcome(run, receipt, runDocs);
                const outcome = effOutcome ? OUTCOME_META[effOutcome] : null;
                const held =
                  (receipt?.heldout as Record<string, unknown> | undefined) ||
                  (run.heldout as Record<string, unknown> | undefined) ||
                  null;
                const counts = tampered ? null : extractHeldoutCounts(held);
                return (
                  <tr key={run.id}>
                    <td>
                      <span className="compare-run-cell">
                        <span
                          className="chart-swatch"
                          style={{ background: SERIES_COLORS[idx % SERIES_COLORS.length] }}
                        />
                        <strong>Run {runNumById[run.id]}</strong>
                      </span>
                    </td>
                    <td>
                      <span className={`pill pill-${outcome?.tone || "neutral"}`}>
                        {outcome?.short || run.status}
                      </span>
                    </td>
                    <td className="num">{counts ? String(counts.better) : "—"}</td>
                    <td className="num">{counts ? String(counts.ties) : "—"}</td>
                    <td className="num">{counts ? String(counts.worse) : "—"}</td>
                    <td className="num">
                      {typeof lastLoss === "number" ? lastLoss.toFixed(4) : "—"}
                    </td>
                    <td className="num">
                      <button
                        type="button"
                        className="btn btn-ghost btn-sm"
                        onClick={() => onSelectRun(run.id)}
                      >
                        Open
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Settings Diff */}
      <section className="panel panel-flush">
        <div className="panel-head panel-head-pad">
          <h2>Settings That Differ</h2>
        </div>
        {diffKeys.length === 0 ? (
          <p className="muted panel-empty-pad">All selected runs share identical request settings.</p>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Setting</th>
                  {selectedRuns.map((r) => (
                    <th key={r.id}>Run {runNumById[r.id]}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {diffKeys.map((row) => (
                  <tr key={row.key}>
                    <td>
                      <code>{row.key}</code>
                    </td>
                    {row.values.map((val, i) => (
                      <td key={i}>{val}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
