// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// Native SVG charts for agent-harness verdicts (Arm Progression, Token-Budget Efficiency Curve,
// and Effort Frontier). Strictly data-gated: never fabricates per-arm or synergy confidence
// intervals, and never renders empty placeholder boxes.

import { useEffect, useMemo, useRef, useState } from "react";
import type {
  EffortFrontierArm,
  EffortFrontierSummary,
  HarnessAttributionSummary,
  HarnessVerdictSummary,
  TokenBudgetPoint,
} from "../types";

function pct(rate: number): string {
  const p = Math.round(rate * 1000) / 10;
  return `${Number.isInteger(p) ? p.toFixed(0) : p.toFixed(1)}%`;
}

function pts(delta: number): string {
  const p = Math.round(delta * 1000) / 10;
  const clean = Object.is(p, -0) ? 0 : p;
  const sign = clean > 0 ? "+" : clean < 0 ? "−" : "";
  const abs = Math.abs(clean);
  return `${sign}${Number.isInteger(abs) ? abs.toFixed(0) : abs.toFixed(1)} pts`;
}

function fmtTokens(n: number): string {
  if (!Number.isFinite(n)) return "0";
  if (n >= 1000) {
    const k = n / 1000;
    return `${Number.isInteger(k) ? k.toFixed(0) : k.toFixed(1)}k`;
  }
  return String(Math.round(n));
}

function useContainerWidth(ref: React.RefObject<HTMLDivElement | null>): number {
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const next = Math.floor(entries[0].contentRect.width);
      if (next > 0) setWidth(next);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [ref]);
  return width;
}

// ------------------------------------------------------------------ 1. Arm Progression Bar Chart

interface ArmBar {
  id: string;
  label: string;
  score: number;
  color: string;
  emphasized?: boolean;
  muted?: boolean;
}

function ArmProgressionChart({
  attr,
  verdict,
}: {
  attr: HarnessAttributionSummary;
  verdict: HarnessVerdictSummary;
}) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const width = useContainerWidth(wrapRef);

  const bars = useMemo<ArmBar[]>(() => {
    const list: ArmBar[] = [];
    if (typeof attr.baseline_score === "number" && Number.isFinite(attr.baseline_score)) {
      list.push({ id: "baseline", label: "Baseline", score: attr.baseline_score, color: "var(--ink-faint)" });
    }
    if (typeof attr.harness_refined_score === "number" && Number.isFinite(attr.harness_refined_score)) {
      list.push({
        id: "harness",
        label: attr.harness_changed === false ? "Harness (unchanged)" : "Harness Only",
        score: attr.harness_refined_score,
        color: "var(--series-3)",
        muted: attr.harness_changed === false,
      });
    }
    const modelOnlyScore =
      typeof attr.base_harness_trained_adapter_score === "number" && Number.isFinite(attr.base_harness_trained_adapter_score)
        ? attr.base_harness_trained_adapter_score
        : typeof attr.weight_trained_score === "number" && Number.isFinite(attr.weight_trained_score)
          ? attr.weight_trained_score
          : null;
    if (modelOnlyScore !== null) {
      list.push({
        id: "model",
        label: "Model Only",
        score: modelOnlyScore,
        color: "var(--series-2)",
      });
    }
    if (typeof attr.matched_budget_weights_score === "number" && Number.isFinite(attr.matched_budget_weights_score)) {
      list.push({
        id: "matched",
        label: "Matched-Budget Weights",
        score: attr.matched_budget_weights_score,
        color: "var(--series-4)",
      });
    }
    if (typeof attr.co_optimized_score === "number" && Number.isFinite(attr.co_optimized_score)) {
      list.push({
        id: "coopt",
        label: "Co-Optimized",
        score: attr.co_optimized_score,
        color: "var(--accent)",
        emphasized: true,
      });
    }
    return list;
  }, [attr]);

  if (bars.length === 0) return null;

  const synergy =
    typeof attr.synergy_over_best_single_lever === "number" && Number.isFinite(attr.synergy_over_best_single_lever)
      ? attr.synergy_over_best_single_lever
      : null;
  const positiveSynergy = synergy !== null && synergy > 0 && verdict.verdict === "improved";
  const hasOverallCi =
    typeof verdict.ci_95_low === "number" &&
    typeof verdict.ci_95_high === "number" &&
    Number.isFinite(verdict.ci_95_low) &&
    Number.isFinite(verdict.ci_95_high);

  const labelW = Math.min(168, Math.max(118, Math.floor(width * 0.3)));
  const valueW = 114;
  const padTop = 8;
  const padBottom = 22;
  const rowH = 30;
  const barH = 14;
  const svgH = padTop + bars.length * rowH + padBottom;
  const trackW = Math.max(40, width - labelW - valueW - 12);
  const maxVal = Math.max(1, ...bars.map((b) => b.score));
  const xOf = (score: number) => labelW + (Math.max(0, Math.min(maxVal, score)) / maxVal) * trackW;
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => f * maxVal);
  const baseX = typeof attr.baseline_score === "number" ? xOf(attr.baseline_score) : null;

  return (
    <figure className="chart-card attr-chart-card" aria-label="Arm progression comparison">
      <figcaption className="attr-chart-head">
        <div className="attr-chart-title-wrap">
          <span className="chart-title">Arm Progression (Point Estimates)</span>
          {hasOverallCi && (
            <span className="attr-chart-sub muted">
              Overall Co-Optimized vs. Baseline 95% CI: {pts(verdict.ci_95_low)} to {pts(verdict.ci_95_high)}
            </span>
          )}
        </div>
        {synergy !== null && attr.harness_changed !== false && (
          <span
            className={`badge ${positiveSynergy ? "badge-good" : "badge-neutral"}`}
            title="Point estimate over the stronger single lever (no separate interval is computed)"
          >
            Synergy {pts(synergy)} (point est.)
          </span>
        )}
      </figcaption>

      <div ref={wrapRef} className="chart-plot" style={{ height: svgH }}>
        {width > 0 && (
          <svg
            width={width}
            height={svgH}
            role="img"
            aria-label="Horizontal bar chart comparing baseline, single-lever, and co-optimized success rates"
          >
            {ticks.map((t) => (
              <g key={t}>
                <line
                  className="chart-grid"
                  x1={xOf(t)}
                  x2={xOf(t)}
                  y1={padTop}
                  y2={padTop + bars.length * rowH - 4}
                />
                <text className="chart-tick" x={xOf(t)} y={svgH - 6} textAnchor="middle">
                  {Math.round(t * 100)}%
                </text>
              </g>
            ))}

            {bars.map((bar, i) => {
              const cy = padTop + i * rowH + rowH / 2;
              const y = cy - barH / 2;
              const w = Math.max(2, xOf(bar.score) - labelW);
              const delta = bar.id === "baseline" ? null : bar.score - attr.baseline_score;
              return (
                <g key={bar.id} opacity={bar.muted ? 0.55 : 1}>
                  <text
                    className={`attr-bar-label ${bar.emphasized ? "is-emph" : ""}`}
                    x={labelW - 10}
                    y={cy}
                    dy="0.35em"
                    textAnchor="end"
                  >
                    {bar.label}
                  </text>
                  <rect
                    className="attr-bar-track"
                    x={labelW}
                    y={y}
                    width={trackW}
                    height={barH}
                    rx={4}
                  />
                  <rect
                    x={labelW}
                    y={y}
                    width={w}
                    height={barH}
                    rx={4}
                    style={{ fill: bar.color }}
                  />
                  <text
                    className={`attr-bar-value ${bar.emphasized ? "is-emph" : ""}`}
                    x={labelW + trackW + 10}
                    y={cy}
                    dy="0.35em"
                    textAnchor="start"
                  >
                    {pct(bar.score)}
                    {delta !== null ? ` (${pts(delta)})` : ""}
                  </text>
                </g>
              );
            })}

            {baseX !== null && (
              <line
                className="attr-ref-line"
                x1={baseX}
                x2={baseX}
                y1={padTop}
                y2={padTop + bars.length * rowH - 4}
              />
            )}
          </svg>
        )}
      </div>
    </figure>
  );
}

// ------------------------------------------------------------------ 2. Token-Budget Efficiency Curve

const CURVE_PAD = { left: 46, right: 16, top: 12, bottom: 28 };

function TokenBudgetCurveChart({
  curve,
  suppressed,
  height = 190,
}: {
  curve: TokenBudgetPoint[];
  suppressed: boolean;
  height?: number;
}) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const width = useContainerWidth(wrapRef);
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const sorted = useMemo(
    () =>
      [...curve]
        .filter(
          (p) =>
            typeof p.max_output_tokens === "number" &&
            typeof p.base_avg_solved_rate === "number" &&
            typeof p.candidate_avg_solved_rate === "number",
        )
        .sort((a, b) => a.max_output_tokens - b.max_output_tokens),
    [curve],
  );

  if (sorted.length < 2) return null;

  const plotW = Math.max(40, width - CURVE_PAD.left - CURVE_PAD.right);
  const plotH = height - CURVE_PAD.top - CURVE_PAD.bottom;

  // Use uniform index spacing along ordered budget thresholds so small & large budgets stay legible.
  const xAt = (idx: number) =>
    CURVE_PAD.left + (sorted.length === 1 ? plotW / 2 : (idx / (sorted.length - 1)) * plotW);
  const maxRate = Math.max(
    0.25,
    ...sorted.flatMap((p) => [p.base_avg_solved_rate, p.candidate_avg_solved_rate]),
  );
  const yHi = Math.min(1, Math.ceil(maxRate * 4) / 4);
  const yOf = (rate: number) =>
    CURVE_PAD.top + plotH - (Math.max(0, Math.min(yHi, rate)) / (yHi || 1)) * plotH;
  const yTicks = [0, 0.25, 0.5, 0.75, 1].filter((t) => t <= yHi + 0.001);

  const active = hoverIdx !== null ? sorted[hoverIdx] : sorted[sorted.length - 1];

  return (
    <figure className="chart-card attr-chart-card" aria-label="Token-budget efficiency curve">
      <figcaption className="chart-head">
        <span className="chart-title">Solve Rate by Output Token Budget</span>
        <span className="chart-legend">
          <span className="chart-legend-item">
            <span className="chart-swatch is-dashed" style={{ color: "var(--ink-muted)" }} />
            <span>Original</span>
            <strong>{pct(active.base_avg_solved_rate)}</strong>
          </span>
          <span className="chart-legend-item">
            <span className="chart-swatch" style={{ color: "var(--accent)" }} />
            <span>Candidate</span>
            <strong>{pct(active.candidate_avg_solved_rate)}</strong>
          </span>
          <span className="chart-step">≤ {fmtTokens(active.max_output_tokens)} tok</span>
        </span>
      </figcaption>

      <div ref={wrapRef} className="chart-plot" style={{ height }}>
        {width > 0 && (
          <svg
            width={width}
            height={height}
            role="img"
            aria-label="Solved rate versus maximum output token budget for original and candidate"
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const px = Math.max(CURVE_PAD.left, Math.min(CURVE_PAD.left + plotW, e.clientX - rect.left));
              const frac = (px - CURVE_PAD.left) / (plotW || 1);
              setHoverIdx(Math.max(0, Math.min(sorted.length - 1, Math.round(frac * (sorted.length - 1)))));
            }}
            onMouseLeave={() => setHoverIdx(null)}
          >
            {yTicks.map((t) => (
              <g key={t}>
                <line className="chart-grid" x1={CURVE_PAD.left} x2={CURVE_PAD.left + plotW} y1={yOf(t)} y2={yOf(t)} />
                <text className="chart-tick" x={CURVE_PAD.left - 8} y={yOf(t)} dy="0.35em" textAnchor="end">
                  {Math.round(t * 100)}%
                </text>
              </g>
            ))}

            {sorted.map((p, i) => (
              <text key={p.max_output_tokens} className="chart-tick" x={xAt(i)} y={height - 8} textAnchor="middle">
                {fmtTokens(p.max_output_tokens)}
              </text>
            ))}

            <polyline
              fill="none"
              style={{ stroke: "var(--ink-muted)" }}
              strokeWidth={1.75}
              strokeDasharray="4 4"
              strokeLinejoin="round"
              strokeLinecap="round"
              points={sorted.map((p, i) => `${xAt(i).toFixed(1)},${yOf(p.base_avg_solved_rate).toFixed(1)}`).join(" ")}
            />
            <polyline
              fill="none"
              style={{ stroke: "var(--accent)" }}
              strokeWidth={2}
              strokeLinejoin="round"
              strokeLinecap="round"
              points={sorted.map((p, i) => `${xAt(i).toFixed(1)},${yOf(p.candidate_avg_solved_rate).toFixed(1)}`).join(" ")}
            />

            {sorted.map((p, i) => (
              <g key={p.max_output_tokens}>
                <circle
                  cx={xAt(i)}
                  cy={yOf(p.base_avg_solved_rate)}
                  r={hoverIdx === i ? 4 : 2.5}
                  style={{ fill: "var(--ink-muted)" }}
                />
                <circle
                  cx={xAt(i)}
                  cy={yOf(p.candidate_avg_solved_rate)}
                  r={hoverIdx === i ? 4.5 : 3}
                  style={{ fill: "var(--accent)" }}
                  className={hoverIdx === i ? "chart-dot" : undefined}
                />
              </g>
            ))}

            {hoverIdx !== null && (
              <line
                className="chart-cross"
                x1={xAt(hoverIdx)}
                x2={xAt(hoverIdx)}
                y1={CURVE_PAD.top}
                y2={CURVE_PAD.top + plotH}
              />
            )}
          </svg>
        )}
      </div>

      {suppressed && (
        <p className="attr-chart-note muted">
          Efficiency claim suppressed: too few tasks were solved in both versions for a statistical cost claim. This curve shows descriptive solve rates by token budget.
        </p>
      )}
    </figure>
  );
}

// ------------------------------------------------------------------ 3. Effort Frontier Plot

const FRONTIER_PAD = { left: 46, right: 20, top: 14, bottom: 28 };

interface FrontierPoint {
  name: string;
  arm: EffortFrontierArm;
  onFrontier: boolean;
}

function EffortFrontierChart({
  frontier,
  height = 200,
}: {
  frontier: EffortFrontierSummary;
  height?: number;
}) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const width = useContainerWidth(wrapRef);
  const [hovered, setHovered] = useState<FrontierPoint | null>(null);

  const { points, paretoLine, maxTokens, yHi } = useMemo(() => {
    const paretoSet = new Set(frontier.pareto_frontier ?? []);
    const entries = Object.entries(frontier.arms ?? {}).filter(
      ([, arm]) =>
        arm &&
        typeof arm.mean_output_tokens === "number" &&
        Number.isFinite(arm.mean_output_tokens) &&
        typeof arm.avg_at_k === "number" &&
        Number.isFinite(arm.avg_at_k),
    );
    const ptsList: FrontierPoint[] = entries.map(([name, arm]) => ({
      name,
      arm,
      onFrontier: paretoSet.has(name),
    }));
    const line = ptsList
      .filter((p) => p.onFrontier)
      .sort((a, b) => a.arm.mean_output_tokens - b.arm.mean_output_tokens);
    const hiTok = Math.max(100, ...ptsList.map((p) => p.arm.mean_output_tokens)) * 1.12;
    const hiScore = Math.max(0.25, ...ptsList.map((p) => p.arm.avg_at_k));
    return {
      points: ptsList,
      paretoLine: line,
      maxTokens: hiTok,
      yHi: Math.min(1, Math.ceil(hiScore * 4) / 4),
    };
  }, [frontier]);

  if (frontier.status !== "evaluated" || points.length === 0) return null;

  const plotW = Math.max(40, width - FRONTIER_PAD.left - FRONTIER_PAD.right);
  const plotH = height - FRONTIER_PAD.top - FRONTIER_PAD.bottom;
  const xOf = (tokens: number) => FRONTIER_PAD.left + (Math.max(0, tokens) / maxTokens) * plotW;
  const yOf = (score: number) =>
    FRONTIER_PAD.top + plotH - (Math.max(0, Math.min(yHi, score)) / (yHi || 1)) * plotH;
  const yTicks = [0, 0.25, 0.5, 0.75, 1].filter((t) => t <= yHi + 0.001);
  const xTicks = [0, 0.5, 1].map((f) => f * maxTokens);
  const focus = hovered ?? paretoLine[paretoLine.length - 1] ?? points[0];

  return (
    <figure className="chart-card attr-chart-card" aria-label="Reasoning effort frontier">
      <figcaption className="chart-head">
        <span className="chart-title">Effort Frontier (Quality vs. Output Tokens)</span>
        <span className="chart-legend">
          <span className="chart-legend-item">
            <span className="chart-swatch" style={{ color: focus.onFrontier ? "var(--accent)" : "var(--ink-muted)" }} />
            <span>{focus.name}</span>
            <strong>{pct(focus.arm.avg_at_k)}</strong>
            <span className="muted">at {fmtTokens(focus.arm.mean_output_tokens)} tok</span>
          </span>
          {focus.onFrontier && <span className="badge badge-good">Pareto frontier</span>}
        </span>
      </figcaption>

      <div ref={wrapRef} className="chart-plot" style={{ height }}>
        {width > 0 && (
          <svg
            width={width}
            height={height}
            role="img"
            aria-label="Scatter plot of average solve rate versus mean output tokens across reasoning effort arms"
            onMouseLeave={() => setHovered(null)}
          >
            {yTicks.map((t) => (
              <g key={t}>
                <line
                  className="chart-grid"
                  x1={FRONTIER_PAD.left}
                  x2={FRONTIER_PAD.left + plotW}
                  y1={yOf(t)}
                  y2={yOf(t)}
                />
                <text className="chart-tick" x={FRONTIER_PAD.left - 8} y={yOf(t)} dy="0.35em" textAnchor="end">
                  {Math.round(t * 100)}%
                </text>
              </g>
            ))}

            {xTicks.map((t) => (
              <text key={t} className="chart-tick" x={xOf(t)} y={height - 8} textAnchor="middle">
                {fmtTokens(t)} tok
              </text>
            ))}

            {paretoLine.length >= 2 && (
              <polyline
                fill="none"
                style={{ stroke: "var(--accent)" }}
                strokeWidth={1.75}
                strokeDasharray="4 3"
                points={paretoLine
                  .map((p) => `${xOf(p.arm.mean_output_tokens).toFixed(1)},${yOf(p.arm.avg_at_k).toFixed(1)}`)
                  .join(" ")}
              />
            )}

            {points.map((p) => {
              const cx = xOf(p.arm.mean_output_tokens);
              const cy = yOf(p.arm.avg_at_k);
              const isHover = hovered?.name === p.name;
              const alignRight = cx > FRONTIER_PAD.left + plotW * 0.72;
              return (
                <g key={p.name} onMouseEnter={() => setHovered(p)}>
                  <circle
                    cx={cx}
                    cy={cy}
                    r={isHover ? 6.5 : p.onFrontier ? 5 : 3.75}
                    style={{
                      fill: p.onFrontier ? "var(--accent)" : "var(--ink-faint)",
                      stroke: isHover || p.onFrontier ? "var(--window-bg)" : "none",
                      strokeWidth: isHover || p.onFrontier ? 1.5 : 0,
                    }}
                  />
                  <text
                    className={`chart-tick ${p.onFrontier ? "attr-frontier-label" : ""}`}
                    x={alignRight ? cx - 8 : cx + 8}
                    y={cy}
                    dy="0.35em"
                    textAnchor={alignRight ? "end" : "start"}
                  >
                    {p.name}
                  </text>
                </g>
              );
            })}
          </svg>
        )}
      </div>

      {frontier.coverage_note && <p className="attr-chart-note muted">{frontier.coverage_note}</p>}
    </figure>
  );
}

// ------------------------------------------------------------------ Composite export

export function AttributionCharts({ verdict }: { verdict: HarnessVerdictSummary }) {
  const attr = verdict.attribution ?? null;
  const curve = verdict.efficiency?.token_budget_curve;
  const hasCurve = Array.isArray(curve) && curve.length >= 2;
  const frontier = verdict.effort_frontier ?? null;
  const hasFrontier =
    frontier !== null &&
    frontier.status === "evaluated" &&
    frontier.arms !== undefined &&
    Object.keys(frontier.arms).length > 0;

  if (!attr && !hasCurve && !hasFrontier) return null;

  const effSuppressed =
    verdict.efficiency?.efficiency_claim_suppressed === true ||
    verdict.efficiency?.jointly_solved?.efficiency_claim_suppressed === true;

  return (
    <div className="attr-charts" aria-label="Evaluation charts">
      {attr && <ArmProgressionChart attr={attr} verdict={verdict} />}
      {hasCurve && <TokenBudgetCurveChart curve={curve!} suppressed={effSuppressed} />}
      {hasFrontier && <EffortFrontierChart frontier={frontier!} />}
    </div>
  );
}
