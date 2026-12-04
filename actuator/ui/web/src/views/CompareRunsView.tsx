import { useEffect, useMemo, useState } from "react";
import type { ActuatorClient } from "../api";
import { LossChart } from "../components/LossChart";
import { OUTCOME_META } from "../strings";
import type { JobDocuments, JobSummary, MetricRow } from "../types";

interface CompareRunsViewProps {
  client: ActuatorClient;
  project: string;
  runs: JobSummary[];
  onClose: () => void;
  onSelectRun: (jobId: string) => void;
}

const SERIES_COLORS = ["var(--accent)", "#c97a16", "#168055", "#7a44c2"];

export function CompareRunsView({
  client,
  project,
  runs,
  onClose,
  onSelectRun,
}: CompareRunsViewProps) {
  const [selectedIds, setSelectedIds] = useState<string[]>(() =>
    runs.slice(0, 2).map((r) => r.id),
  );
  const [metricsByJob, setMetricsByJob] = useState<Record<string, MetricRow[]>>({});
  const [docsByJob, setDocsByJob] = useState<Record<string, JobDocuments>>({});

  useEffect(() => {
    let active = true;
    for (const jid of selectedIds) {
      if (!metricsByJob[jid]) {
        client
          .jobMetrics(jid, 0)
          .then((res) => {
            if (active) {
              setMetricsByJob((prev) => ({ ...prev, [jid]: res.rows as MetricRow[] }));
            }
          })
          .catch(() => {});
      }
      if (!docsByJob[jid]) {
        client
          .jobDocuments(jid)
          .then((res) => {
            if (active) {
              setDocsByJob((prev) => ({ ...prev, [jid]: res }));
            }
          })
          .catch(() => {});
      }
    }
    return () => {
      active = false;
    };
  }, [client, selectedIds]);

  const selectedRuns = useMemo(
    () => selectedIds.map((id) => runs.find((r) => r.id === id)).filter((r): r is JobSummary => Boolean(r)),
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
        label: `Run ${run.id.slice(0, 6)}`,
        color: SERIES_COLORS[idx % SERIES_COLORS.length],
        points: (metricsByJob[run.id] || [])
          .filter((m) => typeof m.step === "number" && typeof m.loss === "number")
          .map((m) => ({ step: m.step as number, value: m.loss as number })),
      })),
    [selectedRuns, metricsByJob],
  );

  // Settings diff across selected runs
  const diffKeys = useMemo(() => {
    const allKeys = new Set<string>();
    const perRun = selectedRuns.map((r) => {
      const req = (r.request || {}) as Record<string, unknown>;
      const flat: Record<string, string> = {
        kind: r.kind,
        model: String(req.model ?? "auto"),
        goal: String(req.goal ?? "auto"),
        preset: String(req.mode ?? req.recipe ?? "balanced"),
        eval: String(req.eval ?? "fast"),
        engine: String(req.engine ?? "actuator"),
      };
      const overrides = (req.overrides || {}) as Record<string, unknown>;
      for (const [k, v] of Object.entries(overrides)) {
        flat[k] = JSON.stringify(v);
      }
      Object.keys(flat).forEach((k) => allKeys.add(k));
      return flat;
    });
    return Array.from(allKeys)
      .filter((key) => {
        const vals = new Set(perRun.map((m) => m[key] ?? "—"));
        return vals.size > 1;
      })
      .map((key) => ({
        key,
        values: perRun.map((m) => m[key] ?? "—"),
      }));
  }, [selectedRuns]);

  return (
    <div className="workspace-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Compare Runs — {project}</h1>
          <p className="page-sub">
            Overlay training curves, compare paired Verdicts, and inspect exact settings diffs.
          </p>
        </div>
        <button type="button" className="btn btn-secondary" onClick={onClose}>
          Back to Run
        </button>
      </div>

      {/* Run selector chips */}
      <div className="chip-row">
        {runs.map((run) => {
          const idx = selectedIds.indexOf(run.id);
          const selected = idx !== -1;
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
              <span>
                {run.kind} · {run.id.slice(0, 6)}
              </span>
              {run.outcome && (
                <span className="muted">({OUTCOME_META[run.outcome]?.short || run.outcome})</span>
              )}
            </button>
          );
        })}
      </div>

      {/* Overlaid Loss Curves */}
      <section className="panel">
        <LossChart
          series={chartSeries}
          yLabel="Overlaid Training Loss"
          emptyText="Select runs with logged metrics to overlay their curves."
        />
      </section>

      {/* Verdict Summary Table */}
      <section className="panel">
        <h2>Verdict Comparison</h2>
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Run</th>
                <th>Status</th>
                <th>Verdict</th>
                <th>Final Loss</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {selectedRuns.map((run) => {
                const m = metricsByJob[run.id] || [];
                const lastLoss = [...m].reverse().find((r) => typeof r.loss === "number")?.loss;
                const outcome = run.outcome ? OUTCOME_META[run.outcome] : null;
                return (
                  <tr key={run.id}>
                    <td>
                      <code>{run.id.slice(0, 8)}</code>
                    </td>
                    <td>{run.status}</td>
                    <td>
                      <span className={`pill pill-${outcome?.tone || "neutral"}`}>
                        {outcome?.short || "—"}
                      </span>
                    </td>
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
      <section className="panel">
        <h2>Settings Diff</h2>
        {diffKeys.length === 0 ? (
          <p className="muted">All selected runs share identical request settings.</p>
        ) : (
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Setting</th>
                  {selectedRuns.map((r) => (
                    <th key={r.id}>{r.id.slice(0, 6)}</th>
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
