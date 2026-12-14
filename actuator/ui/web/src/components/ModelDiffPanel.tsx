// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useMemo, useRef, useState } from "react";
import { ApiError } from "../api";
import { useApp } from "../context";
import { errorText, formatNumber, stripPaths, words } from "../strings";
import type { JobSummary, ModelDiffReport } from "../types";

interface ModelDiffPanelProps {
  job: JobSummary;
  hasModel: boolean;
}

/** Layer activation-drift sparkline rendered in native pixels. */
function LayerDriftSparkline({
  layers,
  highlighted,
}: {
  layers: { layer_index: number; relative_l2_shift: number; mean_cosine_similarity?: number }[];
  highlighted: number[];
}) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(0);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => setWidth(Math.floor(entries[0].contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const topSet = useMemo(() => new Set(highlighted), [highlighted]);
  const maxShift = useMemo(
    () => Math.max(1e-6, ...layers.map((l) => (Number.isFinite(l.relative_l2_shift) ? l.relative_l2_shift : 0))),
    [layers],
  );
  const height = 84;
  const padX = 8;
  const padY = 8;
  const plotW = Math.max(40, width - padX * 2);
  const plotH = height - padY * 2;
  const barW = Math.max(2, plotW / Math.max(1, layers.length) - 1.5);
  const active = hoverIdx !== null ? layers[hoverIdx] ?? null : null;

  return (
    <div className="v3-subsection">
      <div className="v3-subhead">
        <h3>Layer Activation Drift</h3>
        <span className="muted mono">
          {active
            ? `Layer ${active.layer_index} · shift ${formatNumber(active.relative_l2_shift)}${
                typeof active.mean_cosine_similarity === "number"
                  ? ` · cos ${formatNumber(active.mean_cosine_similarity)}`
                  : ""
              }`
            : `${layers.length} layers · hover a bar to inspect`}
        </span>
      </div>
      <div ref={wrapRef} className="v3-spark-wrap" style={{ height }}>
        {width > 0 && (
          <svg
            width={width}
            height={height}
            role="img"
            aria-label="Relative activation shift by layer"
            onMouseLeave={() => setHoverIdx(null)}
          >
            <line
              className="chart-grid"
              x1={padX}
              x2={padX + plotW}
              y1={height - padY}
              y2={height - padY}
            />
            {layers.map((layer, idx) => {
              const frac = Math.min(1, Math.max(0, layer.relative_l2_shift / maxShift));
              const h = Math.max(2, frac * plotH);
              const x = padX + (idx / Math.max(1, layers.length)) * plotW;
              const y = height - padY - h;
              const hot = topSet.has(layer.layer_index) || hoverIdx === idx;
              return (
                <rect
                  key={layer.layer_index}
                  x={x}
                  y={y}
                  width={barW}
                  height={h}
                  rx={1.5}
                  className={hot ? "v3-spark-bar is-hot" : "v3-spark-bar"}
                  onMouseEnter={() => setHoverIdx(idx)}
                />
              );
            })}
          </svg>
        )}
      </div>
    </div>
  );
}

export function ModelDiffPanel({ job, hasModel }: ModelDiffPanelProps) {
  const { client, jobs, upsertJob, go } = useApp();
  const [diff, setDiff] = useState<ModelDiffReport | null>(null);
  const [loading, setLoading] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const matchingDiffs = useMemo(() => {
    const reportBase =
      typeof job.report === "string" ? job.report.replace(/[\\/]+$/, "") : "";
    const matches = jobs.filter((j) => {
      if (j.kind !== "diff") return false;
      if ((j.request || {}).job === job.id) return true;
      if (typeof j.source !== "string" || !reportBase) return false;
      return (
        j.source === reportBase ||
        j.source.startsWith(`${reportBase}/`) ||
        j.source.startsWith(`${reportBase}\\`)
      );
    });
    return matches.sort((a, b) => b.created_at.localeCompare(a.created_at));
  }, [jobs, job.id, job.report]);

  const childDiff = matchingDiffs[0] ?? null;
  const completedDiff =
    matchingDiffs.find(
      (j) =>
        j.status === "finished" &&
        j.ended === "completed" &&
        j.has_diff !== false,
    ) ?? null;

  const diffRunning = childDiff !== null && childDiff.status !== "finished";
  const childCompleted = completedDiff !== null;
  const diffAvailable = job.has_diff === true || childCompleted;
  const childKey = [
    childDiff ? `${childDiff.id}:${childDiff.status}:${childDiff.ended ?? ""}:${childDiff.has_diff ?? ""}` : "",
    completedDiff ? `${completedDiff.id}:${completedDiff.has_diff ?? ""}` : "",
  ].join("|");

  useEffect(() => {
    if ((!hasModel && job.kind !== "diff") || !diffAvailable) {
      setDiff(null);
      setError(null);
      setLoading(false);
      return;
    }
    let live = true;
    setLoading(true);
    client.jobDiff(job.id).then(
      (report) => {
        if (!live) return;
        setDiff(report);
        setError(null);
        setLoading(false);
      },
      (err) => {
        if (!live) return;
        if (err instanceof ApiError && err.status === 404) {
          setDiff(null);
          setError(null);
        } else {
          setError(errorText(err));
        }
        setLoading(false);
      },
    );
    return () => {
      live = false;
    };
  }, [client, job.id, job.kind, hasModel, diffAvailable, childKey]);

  if (!hasModel && job.kind !== "diff" && !diff) return null;

  const launchDiff = async () => {
    setStarting(true);
    setError(null);
    try {
      const body: Record<string, unknown> = { kind: "diff", job: job.id };
      if (job.project) body.project = job.project;
      const created = await client.createJob(body);
      upsertJob(created);
    } catch (err) {
      setError(errorText(err));
    } finally {
      setStarting(false);
    }
  };

  if (!diff) {
    return (
      <section className="panel v3-card v3-diff-trigger" aria-label="Model diff">
        <div className="panel-head">
          <div>
            <h2>Model Diff</h2>
            <p className="muted">
              Measure token distribution shift, layer drift, adapter spectrum, and concept shifts against the original model.
            </p>
          </div>
          <div className="row-actions">
            {diffRunning && childDiff ? (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => go({ to: "run", jobId: childDiff.id, stage: "training" })}
              >
                Computing diff…
              </button>
            ) : (
              hasModel && (
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={starting || loading}
                  onClick={() => void launchDiff()}
                >
                  {starting ? "Starting…" : "Inspect Model Diff"}
                </button>
              )
            )}
          </div>
        </div>
        {childDiff && childDiff.status === "finished" && childDiff.ended !== "completed" && (
          <div className="banner banner-warn">
            The last model diff ended ({childDiff.ended ?? "unfinished"}).{" "}
            <button
              type="button"
              className="link"
              onClick={() => go({ to: "run", jobId: childDiff.id, stage: "training" })}
            >
              View log
            </button>
          </div>
        )}
        {error && <p className="tone-bad">{error}</p>}
      </section>
    );
  }

  const problems = Array.isArray(diff.integrity_problems) ? diff.integrity_problems : [];
  const tampered = problems.length > 0;
  const tokens = !tampered && diff.tokens?.available ? diff.tokens : null;
  const eos = tokens?.eos_spotlight ?? null;
  const layers = !tampered && diff.layers?.available && Array.isArray(diff.layers.layers) ? diff.layers : null;
  const spectrum = !tampered && diff.lora_spectrum?.available ? diff.lora_spectrum : null;
  const concepts = !tampered && diff.concepts?.available && Array.isArray(diff.concepts.axes) ? diff.concepts.axes : [];
  const maxConceptDelta = Math.max(
    0.05,
    ...concepts.map((a) => (typeof a.delta_proj === "number" && Number.isFinite(a.delta_proj) ? Math.abs(a.delta_proj) : 0)),
  );
  const topTokens = tokens?.top_drifted_positions?.slice(0, 8) ?? [];
  const maxTokenKl = Math.max(1e-6, ...topTokens.map((t) => (Number.isFinite(t.kl) ? t.kl : 0)));

  return (
    <section className="panel v3-card" aria-label="Model diff report">
      <div className="panel-head">
        <div>
          <h2>Model Diff</h2>
          <span className="muted">
            {[
              diff.mode ? `${words(diff.mode)} mode` : null,
              typeof diff.n_examples === "number" ? `${diff.n_examples} prompts` : null,
              typeof diff.elapsed_seconds === "number" ? `${formatNumber(diff.elapsed_seconds)} s` : null,
            ]
              .filter(Boolean)
              .join(" · ")}
          </span>
        </div>
        {hasModel && (
          <button
            type="button"
            className="btn btn-sm"
            disabled={starting || diffRunning}
            onClick={() => void launchDiff()}
          >
            {diffRunning ? "Computing…" : starting ? "Starting…" : "Re-run Diff"}
          </button>
        )}
      </div>

      {tampered && (
        <div className="banner banner-bad" role="alert">
          <strong>Model diff failed digest verification</strong>
          <p>{problems.join("; ")}</p>
        </div>
      )}

      {eos?.eos_collapse_detected && (
        <div className="banner banner-bad" role="alert">
          <strong>End-of-sequence collapse detected</strong>
          <p>
            {eos.reason ? stripPaths(eos.reason) : "Stop-token probability shifted sharply compared to the original model."}
            {typeof eos.mean_p_base === "number" && typeof eos.mean_p_trained === "number"
              ? ` (original ${formatNumber(eos.mean_p_base)} → trained ${formatNumber(eos.mean_p_trained)})`
              : ""}
          </p>
        </div>
      )}

      {!tampered &&
        Array.isArray(diff.warnings) &&
        diff.warnings.map((w, i) => (
          <div key={i} className="banner banner-warn" role="status">
            {stripPaths(w)}
          </div>
        ))}

      {tokens && (
        <div className="v3-subsection">
          <div className="v3-subhead">
            <h3>Token Distribution Shift</h3>
            {typeof tokens.n_tokens === "number" && <span className="muted mono">{tokens.n_tokens.toLocaleString()} tokens</span>}
          </div>
          <div className="stats v3-stats">
            {typeof tokens.mean_kl === "number" && (
              <div className="stat">
                <div className="stat-label">Mean KL</div>
                <div className="stat-value mono">{formatNumber(tokens.mean_kl)}</div>
              </div>
            )}
            {typeof tokens.p95_kl === "number" && (
              <div className="stat">
                <div className="stat-label">p95 KL</div>
                <div className="stat-value mono">{formatNumber(tokens.p95_kl)}</div>
              </div>
            )}
            {typeof tokens.max_kl === "number" && (
              <div className="stat">
                <div className="stat-label">Max KL</div>
                <div className="stat-value mono">{formatNumber(tokens.max_kl)}</div>
              </div>
            )}
            {typeof tokens.mean_entropy_shift === "number" && (
              <div className="stat">
                <div className="stat-label">Entropy shift</div>
                <div className="stat-value mono">
                  {tokens.mean_entropy_shift > 0 ? "+" : ""}
                  {formatNumber(tokens.mean_entropy_shift)}
                </div>
              </div>
            )}
          </div>

          {topTokens.length > 0 && (
            <div className="v3-token-list" aria-label="Highest-shift tokens">
              {topTokens.map((item, idx) => {
                const intensity = Math.min(1, Math.max(0.15, item.kl / maxTokenKl));
                const promoted = (item.promoted ?? [])
                  .slice(0, 2)
                  .map((p) => `+${JSON.stringify(p.token)}`)
                  .join(", ");
                const demoted = (item.demoted ?? [])
                  .slice(0, 2)
                  .map((p) => `-${JSON.stringify(p.token)}`)
                  .join(", ");
                const tip = [`KL ${formatNumber(item.kl)}`, promoted && `Promoted: ${promoted}`, demoted && `Demoted: ${demoted}`]
                  .filter(Boolean)
                  .join(" · ");
                return (
                  <span
                    key={`${item.example_index}-${item.position}-${idx}`}
                    className="v3-token-chip mono"
                    title={tip}
                    style={{ background: `rgba(0, 102, 214, ${(intensity * 0.22).toFixed(2)})` }}
                  >
                    <span>{item.token.replace(/\n/g, "↵") || "␣"}</span>
                    <span className="muted">{formatNumber(item.kl)}</span>
                  </span>
                );
              })}
            </div>
          )}
        </div>
      )}

      {layers && layers.layers && layers.layers.length > 0 && (
        <LayerDriftSparkline
          layers={layers.layers}
          highlighted={
            Array.isArray(layers.most_drifted_layers)
              ? layers.most_drifted_layers
                  .map((x) => (typeof x === "number" ? x : x && typeof x === "object" ? x.layer_index : undefined))
                  .filter((x): x is number => typeof x === "number")
              : []
          }
        />
      )}

      {spectrum && (
        <div className="v3-subsection">
          <div className="v3-subhead">
            <h3>Adapter Spectral Footprint</h3>
            <span className={`badge ${spectrum.high_forgetting_risk ? "v3-badge-warn" : "v3-badge-good"}`}>
              {spectrum.high_forgetting_risk ? "Elevated forgetting risk" : "Low forgetting risk"}
            </span>
          </div>
          <div className="stats v3-stats">
            {typeof spectrum.mean_effective_rank === "number" && (
              <div className="stat">
                <div className="stat-label">Effective rank</div>
                <div className="stat-value mono">
                  {formatNumber(spectrum.mean_effective_rank)}
                  {typeof spectrum.nominal_rank === "number" && spectrum.nominal_rank > 0 ? ` / ${spectrum.nominal_rank}` : ""}
                </div>
              </div>
            )}
            {typeof spectrum.total_intruder_dimensions === "number" && (
              <div className="stat">
                <div className="stat-label">Intruder dimensions</div>
                <div className={`stat-value mono ${spectrum.high_forgetting_risk ? "tone-warn" : ""}`}>
                  {spectrum.total_intruder_dimensions}
                </div>
                {spectrum.max_intruder_module && (
                  <div className="stat-note truncate">
                    {typeof spectrum.max_intruder_module === "string"
                      ? spectrum.max_intruder_module
                      : `${spectrum.max_intruder_module.module} (${spectrum.max_intruder_module.intruder_dimensions})`}
                  </div>
                )}
              </div>
            )}
            {typeof spectrum.mean_frobenius_ratio === "number" && (
              <div className="stat">
                <div className="stat-label">Relative weight shift</div>
                <div className="stat-value mono">{formatNumber(spectrum.mean_frobenius_ratio)}</div>
              </div>
            )}
          </div>
          {spectrum.forgetting_risk_reason && (
            <p className="muted v3-summary">{stripPaths(spectrum.forgetting_risk_reason)}</p>
          )}
        </div>
      )}

      {concepts.length > 0 && (
        <div className="v3-subsection">
          <div className="v3-subhead">
            <h3>Concept-Axis Shifts</h3>
            <span className="muted">Mean projection delta with 95% bootstrap interval</span>
          </div>
          <div className="v3-concept-list">
            {concepts.map((axis) => {
              const hasDelta = typeof axis.delta_proj === "number" && Number.isFinite(axis.delta_proj);
              const deltaVal = hasDelta ? axis.delta_proj! : 0;
              const pct = hasDelta ? Math.min(50, (Math.abs(deltaVal) / maxConceptDelta) * 50) : 0;
              const positive = deltaVal >= 0;
              const ci =
                Array.isArray(axis.bootstrap_ci) &&
                axis.bootstrap_ci.length === 2 &&
                typeof axis.bootstrap_ci[0] === "number" &&
                typeof axis.bootstrap_ci[1] === "number"
                  ? `[${formatNumber(axis.bootstrap_ci[0])}, ${formatNumber(axis.bootstrap_ci[1])}]`
                  : null;
              return (
                <div key={axis.name} className="v3-concept-row" title={axis.description || undefined}>
                  <span className="v3-concept-name">{words(axis.name)}</span>
                  <div className="v3-concept-track" aria-hidden="true">
                    <span className="v3-concept-zero" />
                    {hasDelta && (
                      <span
                        className={`v3-concept-bar ${positive ? "is-pos" : "is-neg"} ${axis.significant ? "is-sig" : ""}`}
                        style={positive ? { left: "50%", width: `${pct}%` } : { left: `${50 - pct}%`, width: `${pct}%` }}
                      />
                    )}
                  </div>
                  <span className={`v3-concept-val mono ${axis.significant ? "" : "muted"}`}>
                    {hasDelta ? `${deltaVal > 0 ? "+" : ""}${formatNumber(deltaVal)}` : "—"}
                    {ci && <span className="muted"> {ci}</span>}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {error && <p className="tone-bad">{error}</p>}
    </section>
  );
}
