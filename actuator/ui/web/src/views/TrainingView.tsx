import { useEffect, useMemo, useRef, useState } from "react";
import type { ActuatorClient } from "../api";
import { LossChart } from "../components/LossChart";
import { IconAlert, IconPlay, IconStop } from "../components/Icons";
import { PHASE_LABELS, describeRefusal, formatDuration } from "../strings";
import type { JobDocuments, JobSummary, LiveRunProgress, MetricRow, PhaseRow } from "../types";

interface TrainingViewProps {
  client: ActuatorClient;
  job: JobSummary | null;
  runNumber: number | null;
  onJobUpdated: (job: JobSummary) => void;
  onLiveProgress?: (progress: LiveRunProgress | null) => void;
  onResume: (jobId: string) => Promise<void>;
  onGoResults: () => void;
}

const PHASE_ORDER = ["download", "measure_original", "train", "save", "measure_trained", "export"];

export function TrainingView({
  client,
  job,
  runNumber,
  onJobUpdated,
  onLiveProgress,
  onResume,
  onGoResults,
}: TrainingViewProps) {
  const [metrics, setMetrics] = useState<MetricRow[]>([]);
  const [phases, setPhases] = useState<PhaseRow[]>([]);
  const [logs, setLogs] = useState<string[]>([]);
  const [completions, setCompletions] = useState<Record<string, unknown>[]>([]);
  const [etaSeconds, setEtaSeconds] = useState<number | null>(null);
  const [progress, setProgress] = useState<number | null>(null);
  const [docs, setDocs] = useState<JobDocuments | null>(null);
  const [showConsole, setShowConsole] = useState(true);
  const [consoleTab, setConsoleTab] = useState<"log" | "metrics">("log");
  const [copiedLog, setCopiedLog] = useState(false);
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
    setDocs(null);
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
            const row = payload.row as MetricRow;
            setMetrics((prev) => [...prev, row]);
            const nextProg = typeof payload.progress === "number" ? payload.progress : null;
            const nextEta = typeof payload.eta_seconds === "number" ? payload.eta_seconds : null;
            if (nextProg !== null) setProgress(nextProg);
            if (nextEta !== null) setEtaSeconds(nextEta);
            if (onLiveProgress) {
              const step = typeof row.step === "number" ? row.step : null;
              const maxSteps =
                typeof row.max_steps === "number"
                  ? row.max_steps
                  : typeof row.total_steps === "number"
                    ? row.total_steps
                    : null;
              onLiveProgress({
                jobId: job.id,
                step,
                maxSteps,
                loss: typeof row.loss === "number" ? row.loss : null,
                progress:
                  nextProg ??
                  (step !== null && maxSteps && maxSteps > 0 ? Math.min(1, step / maxSteps) : null),
                etaSeconds: nextEta,
              });
            }
          } else if (ev.event === "phase" && payload?.row) {
            setPhases((prev) => [...prev, payload.row as PhaseRow]);
          } else if (ev.event === "completion" && payload?.row) {
            setCompletions((prev) => [...prev.slice(-30), payload.row as Record<string, unknown>]);
          } else if (ev.event === "done" && payload?.job) {
            onJobUpdated(payload.job as JobSummary);
          }
        },
      })
      .catch(() => {});

    return () => ctrl.abort();
  }, [client, job?.id]);

  // Fetch refusal/receipt metadata when finished so failed runs report exact refusal details
  useEffect(() => {
    if (!job || job.status !== "finished") return;
    let active = true;
    client
      .jobDocuments(job.id)
      .then((d) => {
        if (active) setDocs(d);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [client, job?.id, job?.status]);

  useEffect(() => {
    if (showConsole && consoleTab === "log" && logEndRef.current) {
      logEndRef.current.scrollTop = logEndRef.current.scrollHeight;
    }
  }, [logs, showConsole, consoleTab]);

  const lossPoints = useMemo(
    () =>
      metrics
        .filter((m) => typeof m.step === "number" && typeof m.loss === "number")
        .map((m) => ({ step: m.step as number, value: m.loss as number })),
    [metrics],
  );
  const evalPoints = useMemo(
    () =>
      metrics
        .filter((m) => typeof m.step === "number" && typeof m.eval_loss === "number")
        .map((m) => ({ step: m.step as number, value: m.eval_loss as number })),
    [metrics],
  );
  const lrPoints = useMemo(
    () =>
      metrics
        .filter((m) => typeof m.step === "number" && typeof m.learning_rate === "number")
        .map((m) => ({ step: m.step as number, value: m.learning_rate as number })),
    [metrics],
  );
  const gradPoints = useMemo(
    () =>
      metrics
        .filter((m) => typeof m.step === "number" && typeof m.grad_norm === "number")
        .map((m) => ({ step: m.step as number, value: m.grad_norm as number })),
    [metrics],
  );
  const tpsPoints = useMemo(
    () =>
      metrics
        .filter((m) => typeof m.step === "number" && typeof m.tokens_per_second === "number")
        .map((m) => ({ step: m.step as number, value: m.tokens_per_second as number })),
    [metrics],
  );

  const metricSummaryRows = useMemo(() => {
    const keys = [
      { key: "loss", label: "train/loss", fmt: (v: number) => v.toFixed(4) },
      { key: "eval_loss", label: "dev/loss", fmt: (v: number) => v.toFixed(4) },
      { key: "grad_norm", label: "grad_norm", fmt: (v: number) => v.toFixed(3) },
      { key: "tokens_per_second", label: "tokens/sec", fmt: (v: number) => `${Math.round(v)}` },
      { key: "memory_gib", label: "memory_gb", fmt: (v: number) => v.toFixed(2) },
      {
        key: "learning_rate",
        label: "learning_rate",
        fmt: (v: number) => (v === 0 ? "0" : v.toExponential(2)),
      },
    ];
    return keys
      .map((def) => {
        const vals = metrics
          .map((m) => m[def.key])
          .filter((v): v is number => typeof v === "number" && Number.isFinite(v));
        if (vals.length === 0) return null;
        return {
          label: def.label,
          latest: def.fmt(vals[vals.length - 1]),
          best: def.fmt(
            def.key === "tokens_per_second" ? Math.max(...vals) : Math.min(...vals),
          ),
        };
      })
      .filter((x): x is { label: string; latest: string; best: string } => Boolean(x));
  }, [metrics]);

  const latestMetric = metrics[metrics.length - 1];
  const latestEval = evalPoints[evalPoints.length - 1];
  const phaseState = useMemo(() => {
    const map: Record<string, string> = {};
    for (const p of phases) map[p.phase] = p.state;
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
  const isFinishedOk = job.status === "finished" && job.exit_code === 0;
  const isStopped = job.status === "finished" && Boolean(job.cancelled);
  const isFailed = job.status === "finished" && !isFinishedOk && !isStopped;

  const statusBadge: { label: string; tone: "live" | "warn" | "good" | "bad" | "neutral" } =
    job.status === "queued"
      ? { label: "Queued", tone: "warn" }
      : job.status === "running"
        ? { label: "Training in Progress", tone: "live" }
        : isFinishedOk
          ? { label: "Finished", tone: "good" }
          : isStopped
            ? { label: "Stopped", tone: "neutral" }
            : { label: "Failed", tone: "bad" };

  // Never offer Resume unless training actually produced steps or saved a checkpoint
  const hasCheckpointEvidence =
    !docs?.receipt &&
    (metrics.some((m) => typeof m.step === "number" && m.step > 0) ||
      phaseState.save === "done" ||
      phaseState.save === "completed" ||
      logs.some((line) => /checkpoint-\d+|saved checkpoint/i.test(line)));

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

  const handleResumeClick = async () => {
    setActionBusy(true);
    setActionErr(null);
    try {
      await onResume(job.id);
    } catch (err) {
      setActionErr((err as Error).message);
    } finally {
      setActionBusy(false);
    }
  };

  const copyLogs = () => {
    const text = logs.join("\n");
    if (!text) return;
    void navigator.clipboard.writeText(text);
    setCopiedLog(true);
    setTimeout(() => setCopiedLog(false), 1400);
  };

  const lossSeries = [
    { id: "train-loss", label: "Train loss", color: "var(--accent-text)", points: lossPoints },
    ...(evalPoints.length > 0
      ? [
          {
            id: "eval-loss",
            label: "Dev loss",
            color: "var(--good-tick)",
            points: evalPoints,
            dashed: true,
          },
        ]
      : []),
  ];

  // Never show 100% progress on failed, crashed, or stopped runs!
  const stepMax = latestMetric?.max_steps ?? latestMetric?.total_steps;
  const computedStepPct =
    typeof latestMetric?.step === "number" && typeof stepMax === "number" && stepMax > 0
      ? Math.min(100, Math.round((latestMetric.step / stepMax) * 100))
      : null;
  const pct =
    progress !== null
      ? Math.round(progress * 100)
      : computedStepPct !== null
        ? computedStepPct
        : isFinishedOk
          ? 100
          : 0;

  const refusalInfo = docs?.refusal ? describeRefusal(docs.refusal) : null;

  return (
    <div className="workspace-page">
      <div className="page-header">
        <div>
          <div className="row-inline-gap" style={{ flexWrap: "wrap" }}>
            <h1 className="page-title">
              {job.project || "Training"}
              {runNumber ? ` — Run ${runNumber}` : ""}
            </h1>
            <span
              className={`pill ${
                statusBadge.tone === "live"
                  ? "pill-accent"
                  : statusBadge.tone === "good"
                    ? "pill-good"
                    : statusBadge.tone === "warn"
                      ? "pill-warn"
                      : statusBadge.tone === "bad"
                        ? "pill-bad"
                        : "pill-neutral"
              }`}
            >
              {statusBadge.label}
            </span>
          </div>
          <p className="page-sub">
            {typeof latestMetric?.step === "number"
              ? `Step ${latestMetric.step}${stepMax ? ` of ${stepMax}` : ""} · ${pct}%`
              : String((job.request as Record<string, unknown> | null)?.model || job.kind)}
            {isRunning && etaSeconds !== null ? ` · ETA ${formatDuration(etaSeconds)}` : ""}
            {isFinishedOk ? " · Completed cleanly" : ""}
            {isFailed
              ? ` · Exited with code ${job.exit_code ?? "unknown"}`
              : isStopped
                ? " · Stopped before completion"
                : ""}
          </p>
        </div>

        <div className="header-actions">
          <div className="segmented segmented-sm">
            <button
              type="button"
              className={`seg-btn ${showConsole ? "is-active" : ""}`}
              onClick={() => setShowConsole(true)}
            >
              Show Console
            </button>
            <button
              type="button"
              className={`seg-btn ${!showConsole ? "is-active" : ""}`}
              onClick={() => setShowConsole(false)}
            >
              Focus Charts
            </button>
          </div>

          {canStopKeep && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={actionBusy}
              onClick={() => void handleStopKeep()}
            >
              <IconStop size={13} />
              Stop &amp; Save
            </button>
          )}
          {isRunning && (
            <button
              type="button"
              className="btn btn-danger btn-sm"
              disabled={actionBusy}
              onClick={() => void handleCancel()}
            >
              Cancel
            </button>
          )}
          {!isRunning && !isFinishedOk && hasCheckpointEvidence && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={actionBusy}
              onClick={() => void handleResumeClick()}
            >
              <IconPlay size={13} />
              Resume
            </button>
          )}
          {!isRunning && (isFinishedOk || Boolean(docs?.receipt)) && (
            <button type="button" className="btn btn-primary btn-sm" onClick={onGoResults}>
              View Verdict
            </button>
          )}
        </div>
      </div>

      {actionErr && <div className="banner banner-bad">{actionErr}</div>}
      {job.stop_requested && isRunning && (
        <div className="banner banner-warn">
          Stop requested — finishing the current step cleanly and saving weights…
        </div>
      )}
      {isFailed && (
        <div className="refusal-panel" role="alert">
          <div className="refusal-head">
            <IconAlert size={16} />
            <strong>{refusalInfo?.title || "Training run failed"}</strong>
          </div>
          <p className="refusal-body">
            {refusalInfo?.body ||
              `The job exited with status ${job.exit_code ?? "unknown"} without completing training. Inspect the Run Console below for exact error output.`}
          </p>
        </div>
      )}
      {isStopped && (
        <div className="banner banner-warn">
          This run was stopped before completion.
          {hasCheckpointEvidence
            ? " A rolling checkpoint was detected — click Resume to continue."
            : " No checkpoint was saved before stopping."}
        </div>
      )}

      {/* Slim Determinate Progress + Clean Phase Checklist */}
      <div className="stack-sm">
        <div className="progress-track">
          <div
            className={`progress-fill ${isFailed ? "is-bad" : isStopped ? "is-stopped" : ""}`}
            style={{ width: `${pct}%` }}
          />
        </div>
        <div className="phase-strip">
          {PHASE_ORDER.map((ph) => {
            const st = phaseState[ph];
            const isDone = st === "done" || st === "completed" || st === "cached";
            const isNow = st === "started" || st === "running";
            return (
              <span
                key={ph}
                className={`phase-step ${isDone ? "is-done" : isNow ? "is-active" : ""}`}
              >
                <span>{isDone ? "✓" : isNow ? "●" : "○"}</span>
                <span>{PHASE_LABELS[ph] || ph}</span>
              </span>
            );
          })}
        </div>
      </div>

      {/* Bare Typographic Telemetry Row */}
      <div className="bare-kpis">
        <div>
          <div className="bk-k">Train loss</div>
          <div className="bk-v">
            {typeof latestMetric?.loss === "number" ? latestMetric.loss.toFixed(3) : "—"}
          </div>
        </div>
        <div>
          <div className="bk-k">Dev loss</div>
          <div className="bk-v">
            {latestEval ? latestEval.value.toFixed(3) : "—"}
          </div>
        </div>
        <div>
          <div className="bk-k">Throughput</div>
          <div className="bk-v">
            {typeof latestMetric?.tokens_per_second === "number" ? (
              <>
                {Math.round(latestMetric.tokens_per_second)}
                <span className="bk-u">tok/s</span>
              </>
            ) : (
              "—"
            )}
          </div>
        </div>
        <div>
          <div className="bk-k">Peak memory</div>
          <div className="bk-v">
            {typeof latestMetric?.memory_gib === "number" ? (
              <>
                {latestMetric.memory_gib.toFixed(1)}
                <span className="bk-u">GB</span>
              </>
            ) : (
              "—"
            )}
          </div>
        </div>
        <div>
          <div className="bk-k">Learning rate</div>
          <div className="bk-v" style={{ fontSize: 21, paddingTop: 3 }}>
            {typeof latestMetric?.learning_rate === "number"
              ? latestMetric.learning_rate.toExponential(2)
              : "—"}
          </div>
        </div>
      </div>

      {/* Charts + Run Console / All Metrics Split */}
      <div className={`train-layout ${showConsole ? "" : "console-closed"}`}>
        <div className="stack-md">
          <LossChart
            series={lossSeries}
            yLabel="Training & Dev Loss"
            height={220}
            emptyText={
              isRunning
                ? "Preparing model — live loss curve begins after step 1…"
                : "No scalar loss metrics were recorded for this run."
            }
          />

          {(gradPoints.length > 0 || lrPoints.length > 0 || tpsPoints.length > 0) && (
            <div className="grid-2">
              {gradPoints.length > 0 && (
                <LossChart
                  series={[
                    { id: "grad", label: "Grad norm", color: "var(--warn)", points: gradPoints },
                  ]}
                  yLabel="Gradient Norm"
                  height={165}
                  compact
                  showSmoothing={false}
                />
              )}
              {lrPoints.length > 0 ? (
                <LossChart
                  series={[
                    {
                      id: "lr",
                      label: "Learning rate",
                      color: "var(--ink-muted)",
                      points: lrPoints,
                    },
                  ]}
                  yLabel="Learning Rate"
                  height={165}
                  compact
                  showSmoothing={false}
                  valueFormatter={(v) => (v === 0 ? "0" : v.toExponential(1))}
                />
              ) : (
                tpsPoints.length > 0 && (
                  <LossChart
                    series={[
                      {
                        id: "tps",
                        label: "Tokens / sec",
                        color: "var(--good-tick)",
                        points: tpsPoints,
                      },
                    ]}
                    yLabel="Throughput"
                    height={165}
                    compact
                    showSmoothing={false}
                    valueFormatter={(v) => `${Math.round(v)}`}
                  />
                )
              )}
            </div>
          )}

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
                        <span className="pill pill-neutral">Reward: {String(item.reward)}</span>
                      )}
                    </div>
                    <p className="muted">{String(item.prompt || "").slice(0, 220)}</p>
                    <p>{String(item.completion || item.response || "").slice(0, 320)}</p>
                  </div>
                ))}
              </div>
            </section>
          )}
        </div>

        {/* Toggleable Run Console / All Metrics Pane — zero invented log lines */}
        {showConsole && (
          <aside className="run-console" aria-label="Run console and metrics">
            <div className="rc-head">
              <div className="segmented segmented-sm">
                <button
                  type="button"
                  className={`seg-btn ${consoleTab === "log" ? "is-active" : ""}`}
                  onClick={() => setConsoleTab("log")}
                >
                  Run Console
                </button>
                <button
                  type="button"
                  className={`seg-btn ${consoleTab === "metrics" ? "is-active" : ""}`}
                  onClick={() => setConsoleTab("metrics")}
                >
                  All Metrics
                </button>
              </div>
              <button
                type="button"
                className="link-btn"
                disabled={logs.length === 0}
                onClick={copyLogs}
              >
                {copiedLog ? "Copied" : "Copy"}
              </button>
            </div>

            {consoleTab === "log" ? (
              <pre ref={logEndRef} className="rc-log">
                {logs.length > 0
                  ? logs.join("\n")
                  : isRunning
                    ? "Waiting for trainer output…"
                    : "No console log output was recorded for this run."}
              </pre>
            ) : (
              <div className="rc-metrics-tbl">
                <div className="mt-row muted" style={{ fontWeight: 600 }}>
                  <span>Metric</span>
                  <span>Latest</span>
                  <span>Best</span>
                </div>
                {metricSummaryRows.length === 0 ? (
                  <p className="muted" style={{ padding: "12px 0" }}>
                    No scalar metrics recorded yet.
                  </p>
                ) : (
                  metricSummaryRows.map((row) => (
                    <div key={row.label} className="mt-row">
                      <span>{row.label}</span>
                      <strong>{row.latest}</strong>
                      <strong>{row.best}</strong>
                    </div>
                  ))
                )}
              </div>
            )}
          </aside>
        )}
      </div>
    </div>
  );
}
