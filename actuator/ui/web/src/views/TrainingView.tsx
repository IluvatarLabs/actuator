import { useEffect, useMemo, useRef, useState } from "react";
import type { ActuatorClient } from "../api";
import { LossChart } from "../components/LossChart";
import { IconPlay, IconStop } from "../components/Icons";
import { PHASE_LABELS, formatDuration } from "../strings";
import type { JobSummary, MetricRow, PhaseRow } from "../types";

interface TrainingViewProps {
  client: ActuatorClient;
  job: JobSummary | null;
  onJobUpdated: (job: JobSummary) => void;
  onResume: (jobId: string) => Promise<void>;
  onGoResults: () => void;
}

const PHASE_ORDER = ["download", "measure_original", "train", "save", "measure_trained", "export"];

export function TrainingView({
  client,
  job,
  onJobUpdated,
  onResume,
  onGoResults,
}: TrainingViewProps) {
  const [metrics, setMetrics] = useState<MetricRow[]>([]);
  const [phases, setPhases] = useState<PhaseRow[]>([]);
  const [logs, setLogs] = useState<string[]>([]);
  const [completions, setCompletions] = useState<Record<string, unknown>[]>([]);
  const [etaSeconds, setEtaSeconds] = useState<number | null>(null);
  const [progress, setProgress] = useState<number | null>(null);
  const [showLogs, setShowLogs] = useState(false);
  const [actionBusy, setActionBusy] = useState(false);
  const [actionErr, setActionErr] = useState<string | null>(null);
  const logEndRef = useRef<HTMLPreElement | null>(null);

  useEffect(() => {
    setMetrics([]);
    setPhases([]);
    setLogs([]);
    setCompletions([]);
    setEtaSeconds(null);
    setProgress(null);
    setActionErr(null);

    if (!job) return;
    const ctrl = new AbortController();

    void client
      .consumeSse(`/v0/jobs/${encodeURIComponent(job.id)}/stream`, {
        signal: ctrl.signal,
        onEvent: (ev) => {
          const payload = ev.data as Record<string, unknown>;
          if (ev.event === "status" && payload?.job) {
            onJobUpdated(payload.job as JobSummary);
          } else if (ev.event === "log" && Array.isArray(payload?.lines)) {
            setLogs((prev) => [...prev.slice(-800), ...(payload.lines as string[])]);
          } else if (ev.event === "metric" && payload?.row) {
            setMetrics((prev) => [...prev, payload.row as MetricRow]);
            if (typeof payload.progress === "number") setProgress(payload.progress);
            if (typeof payload.eta_seconds === "number") setEtaSeconds(payload.eta_seconds);
          } else if (ev.event === "phase" && payload?.row) {
            setPhases((prev) => [...prev, payload.row as PhaseRow]);
          } else if (ev.event === "completion" && payload?.row) {
            setCompletions((prev) => [...prev.slice(-30), payload.row as Record<string, unknown>]);
          } else if (ev.event === "done" && payload?.job) {
            onJobUpdated(payload.job as JobSummary);
          }
        },
      })
      .catch(() => {
        // Stream aborted on unmount or navigation.
      });

    return () => ctrl.abort();
  }, [client, job?.id]);

  useEffect(() => {
    if (showLogs && logEndRef.current) {
      logEndRef.current.scrollTop = logEndRef.current.scrollHeight;
    }
  }, [logs, showLogs]);

  const lossPoints = useMemo(
    () =>
      metrics
        .filter((m) => typeof m.step === "number" && typeof m.loss === "number")
        .map((m) => ({
          step: m.step as number,
          value: m.loss as number,
          lr: typeof m.learning_rate === "number" ? m.learning_rate : undefined,
          gradNorm: typeof m.grad_norm === "number" ? m.grad_norm : undefined,
        })),
    [metrics],
  );

  const evalPoints = useMemo(
    () =>
      metrics
        .filter((m) => typeof m.step === "number" && typeof m.eval_loss === "number")
        .map((m) => ({ step: m.step as number, value: m.eval_loss as number })),
    [metrics],
  );

  const latestMetric = metrics[metrics.length - 1];
  const phaseState = useMemo(() => {
    const map: Record<string, string> = {};
    for (const p of phases) {
      map[p.phase] = p.state;
    }
    return map;
  }, [phases]);

  if (!job) {
    return (
      <div className="workspace-page">
        <div className="empty-state">
          <h2>No run selected</h2>
          <p className="muted">Start a training run in Setup or choose a run from the sidebar.</p>
        </div>
      </div>
    );
  }

  const isRunning = job.status === "running" || job.status === "queued";
  const canStopKeep =
    job.status === "running" &&
    ["train", "recipe", "resume"].includes(job.kind) &&
    !job.trains_to_end &&
    !job.stop_requested;

  const handleStopKeep = async () => {
    setActionBusy(true);
    setActionErr(null);
    try {
      const updated = await client.stopJob(job.id);
      onJobUpdated(updated);
    } catch (err) {
      setActionErr((err as Error).message);
    } finally {
      setActionBusy(false);
    }
  };

  const handleCancel = async () => {
    setActionBusy(true);
    setActionErr(null);
    try {
      const updated = await client.cancelJob(job.id);
      onJobUpdated(updated);
    } catch (err) {
      setActionErr((err as Error).message);
    } finally {
      setActionBusy(false);
    }
  };

  const chartSeries = [
    { id: "train-loss", label: "Train loss", color: "var(--accent)", points: lossPoints },
    ...(evalPoints.length > 0
      ? [{ id: "eval-loss", label: "Dev loss", color: "var(--warn)", points: evalPoints, dashed: true }]
      : []),
  ];

  return (
    <div className="workspace-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">
            {job.status === "running"
              ? "Training in Progress"
              : job.status === "queued"
                ? "Queued for GPU"
                : job.exit_code === 0
                  ? "Training Finished"
                  : "Run Stopped"}
          </h1>
          <p className="page-sub">
            Live SSE telemetry · Job <code>{job.id.slice(0, 8)}</code> ({job.kind})
          </p>
        </div>
        <div className="header-actions">
          {canStopKeep && (
            <button
              type="button"
              className="btn btn-secondary"
              disabled={actionBusy}
              onClick={() => void handleStopKeep()}
            >
              <IconStop size={14} />
              Stop & Keep Model
            </button>
          )}
          {isRunning && (
            <button
              type="button"
              className="btn btn-danger"
              disabled={actionBusy}
              onClick={() => void handleCancel()}
            >
              Cancel
            </button>
          )}
          {!isRunning && job.exit_code !== 0 && (
            <button
              type="button"
              className="btn btn-secondary"
              disabled={actionBusy}
              onClick={() => void onResume(job.id)}
            >
              <IconPlay size={14} />
              Resume Checkpoint
            </button>
          )}
          {!isRunning && (
            <button type="button" className="btn btn-primary" onClick={onGoResults}>
              Open Results
            </button>
          )}
        </div>
      </div>

      {actionErr && <div className="banner banner-bad">{actionErr}</div>}
      {job.stop_requested && isRunning && (
        <div className="banner banner-warn">
          Stop requested: finishing the current step cleanly and saving weights...
        </div>
      )}

      {/* Phase Strip */}
      <div className="phase-strip">
        {PHASE_ORDER.map((ph) => {
          const st = phaseState[ph];
          return (
            <div
              key={ph}
              className={`phase-step ${
                st === "done" || st === "completed" || st === "cached"
                  ? "is-done"
                  : st === "started" || st === "running"
                    ? "is-active"
                    : ""
              }`}
            >
              <span className="phase-dot" />
              <span>{PHASE_LABELS[ph] || ph}</span>
            </div>
          );
        })}
      </div>

      {/* Progress bar + Key Metrics Strip */}
      <section className="panel">
        {progress !== null && (
          <div className="progress-wrap">
            <div className="row-between">
              <span className="strong">
                Step {latestMetric?.step ?? 0}
                {latestMetric?.max_steps ? ` / ${latestMetric.max_steps}` : ""}
              </span>
              <span className="muted">
                {Math.round(progress * 100)}% · ETA {formatDuration(etaSeconds)}
              </span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${Math.round(progress * 100)}%` }} />
            </div>
          </div>
        )}

        <div className="kpi-strip">
          <div className="kpi-cell">
            <span className="kpi-label">Current loss</span>
            <strong className="kpi-value">
              {typeof latestMetric?.loss === "number" ? latestMetric.loss.toFixed(4) : "—"}
            </strong>
          </div>
          <div className="kpi-cell">
            <span className="kpi-label">Step</span>
            <strong className="kpi-value">
              {typeof latestMetric?.step === "number" ? latestMetric.step : "—"}
            </strong>
          </div>
          <div className="kpi-cell">
            <span className="kpi-label">Learning rate</span>
            <strong className="kpi-value">
              {typeof latestMetric?.learning_rate === "number"
                ? latestMetric.learning_rate.toExponential(2)
                : "—"}
            </strong>
          </div>
          <div className="kpi-cell">
            <span className="kpi-label">ETA</span>
            <strong className="kpi-value">
              {isRunning ? formatDuration(etaSeconds) : job.exit_code === 0 ? "Complete" : "—"}
            </strong>
          </div>
        </div>

        <LossChart
          series={chartSeries}
          yLabel="Training & Dev Loss"
          emptyText={
            isRunning
              ? "Model preparing — loss curve appears after the first logged step..."
              : "No scalar loss metrics were recorded for this job."
          }
        />
      </section>

      {completions.length > 0 && (
        <section className="panel">
          <div className="panel-head">
            <h2>Live RL Rollout Samples</h2>
            <span className="muted">{completions.length} latest</span>
          </div>
          <div className="stack-sm">
            {completions.slice(-4).map((item, idx) => (
              <div key={idx} className="sample-item">
                <div className="row-between">
                  <span className="strong">Prompt</span>
                  {item.reward !== undefined && (
                    <span className="pill">Reward: {String(item.reward)}</span>
                  )}
                </div>
                <p className="muted">{String(item.prompt || "").slice(0, 220)}</p>
                <p>{String(item.completion || item.response || "").slice(0, 320)}</p>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Collapsible Incremental Log Tail */}
      <section className="panel">
        <div className="panel-head">
          <h2>Raw Log Tail ({logs.length} lines)</h2>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => setShowLogs((v) => !v)}
          >
            {showLogs ? "Hide Logs" : "Show Logs"}
          </button>
        </div>
        {showLogs && (
          <pre ref={logEndRef} className="log-box">
            {logs.length > 0 ? logs.join("\n") : "No output logged yet."}
          </pre>
        )}
      </section>
    </div>
  );
}
