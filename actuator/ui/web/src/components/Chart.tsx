// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useMemo, useRef, useState } from "react";
import { formatNumber } from "../strings";

export interface ChartSeries {
  id: string;
  label: string;
  color: string;
  points: { step: number; value: number }[];
  dashed?: boolean;
}

interface ChartProps {
  title: string;
  series: ChartSeries[];
  height?: number;
  /** Offer Raw / Smooth / Heavy smoothing: draws a running average over steps with the raw
   * measured curve faint behind it; tooltip readouts stay the raw measured values. */
  smoothable?: boolean;
}

/** Exponential smoothing weights: share of the running average kept at each step. */
const SMOOTHING: [number, string][] = [
  [0, "Raw"],
  [0.6, "Smooth"],
  [0.85, "Heavy"],
];

function smoothed(points: ChartSeries["points"], weight: number): ChartSeries["points"] {
  if (weight <= 0 || points.length <= 2) return points;
  let acc = points[0].value;
  return points.map((p, i) => {
    acc = i === 0 ? p.value : weight * acc + (1 - weight) * p.value;
    return { step: p.step, value: acc };
  });
}

const PAD = { left: 48, right: 12, top: 10, bottom: 24 };

/** Integer-valued counters formatted without decimal places (e.g. "2", "32", "4"). */
export const INTEGER_METRICS = new Set([
  "es_iterations",
  "zero_variance_steps",
  "zero_var_skipped",
  "total_rollouts",
  "reward_timeouts",
  "valid_candidates",
]);

export function formatMetric(key: string, value: number): string {
  if (INTEGER_METRICS.has(key)) return Math.round(value).toLocaleString();
  return formatNumber(value);
}

function ticks(min: number, max: number, count: number, integerOnly = false): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [0, 1];
  const span = max - min || (integerOnly ? 1 : Math.abs(max) * 0.1 || 1);
  const raw = span / count;
  const pow = Math.pow(10, Math.floor(Math.log10(raw)));
  const unit = raw / pow;
  let step = (unit <= 1 ? 1 : unit <= 2 ? 2 : unit <= 5 ? 5 : 10) * pow;
  if (integerOnly && step < 1) step = 1;
  const lo = Math.floor(min / step) * step;
  const hi = Math.ceil(max / step) * step;
  // Rounded to the step's own decimals: a fixed six digits made every tick of a curve that barely
  // moves (a loss of 11.93216 to 11.93218) the same number, drawn on one line.
  const decimals = integerOnly ? 0 : Math.min(20, Math.max(0, -Math.floor(Math.log10(step))));
  const out: number[] = [];
  for (let i = 0; lo + i * step <= hi + step / 2; i += 1) out.push(Number((lo + i * step).toFixed(decimals)));
  return out.length >= 2 ? out : [lo, lo + step];
}

/** Integer step ticks for the horizontal axis (never fractional steps like 1.2, 1.4). */
function stepTicks(minStep: number, maxStep: number, maxCount: number): number[] {
  if (!Number.isFinite(minStep) || !Number.isFinite(maxStep)) return [0, 1];
  const lo = Math.ceil(minStep);
  const hi = Math.floor(maxStep);
  if (hi <= lo) return [lo];
  const span = hi - lo;
  if (span <= maxCount) {
    const out: number[] = [];
    for (let s = lo; s <= hi; s += 1) out.push(s);
    return out;
  }
  const raw = span / Math.max(1, maxCount);
  const pow = Math.pow(10, Math.floor(Math.log10(raw)));
  const unit = raw / pow;
  const step = Math.max(1, (unit <= 1 ? 1 : unit <= 2 ? 2 : unit <= 5 ? 5 : 10) * pow);
  const first = Math.ceil(lo / step) * step;
  const out: number[] = [];
  for (let s = first; s <= hi; s += step) out.push(s);
  if (out.length === 0 || out[0] > lo) out.unshift(lo);
  if (out[out.length - 1] < hi && hi - out[out.length - 1] >= step * 0.5) out.push(hi);
  return Array.from(new Set(out));
}

/** Axis labels that tell the ticks apart: the app's usual figures, or, where two of them read the
 * same (a curve that barely moves), as many significant digits as it takes. */
function tickLabels(values: number[], integerOnly = false): string[] {
  if (integerOnly) return values.map((v) => Math.round(v).toLocaleString());
  let labels = values.map(formatNumber);
  for (let digits = 4; new Set(labels).size < labels.length && digits <= 12; digits += 1) {
    labels = values.map((v) => (v === 0 ? "0" : String(Number(v.toPrecision(digits)))));
  }
  return labels;
}

/**
 * One measurement over steps, drawn in pixels at the size it is shown: the axis text stays
 * at the app's small text size however wide or narrow the window is.
 */
export function Chart({ title, series, height = 180, smoothable = false }: ChartProps) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(0);
  const [hover, setHover] = useState<number | null>(null);
  const [weight, setWeight] = useState(0);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => setWidth(Math.floor(entries[0].contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const drawn = useMemo(() => series.filter((s) => s.points.length > 0), [series]);
  const integerOnly = drawn.length > 0 && drawn.every((s) => INTEGER_METRICS.has(s.id));
  const scale = useMemo(() => {
    const all = drawn.flatMap((s) => s.points);
    if (all.length === 0) return null;
    const steps = all.map((p) => p.step);
    const values = all.map((p) => p.value);
    const minStep = Math.min(...steps);
    const maxStep = Math.max(...steps);
    const y = ticks(Math.min(...values), Math.max(...values), 3, integerOnly);
    return { minStep, maxStep: maxStep === minStep ? minStep + 1 : maxStep, y, yLabels: tickLabels(y, integerOnly) };
  }, [drawn, integerOnly]);

  const latest = drawn.map((s) => ({ s, p: s.points[s.points.length - 1] }));
  // Offered once there are at least six points to smooth.
  const canSmooth = smoothable && drawn.some((s) => s.points.length >= 6);
  const smoothing = canSmooth ? weight : 0;
  const plotW = Math.max(10, width - PAD.left - PAD.right);
  const plotH = height - PAD.top - PAD.bottom;

  const x = (step: number) =>
    scale ? PAD.left + ((step - scale.minStep) / (scale.maxStep - scale.minStep)) * plotW : 0;
  const y = (value: number) => {
    if (!scale) return 0;
    const lo = scale.y[0];
    const hi = scale.y[scale.y.length - 1];
    return PAD.top + plotH - ((value - lo) / (hi - lo || 1)) * plotH;
  };

  const nearest = (s: ChartSeries, step: number) =>
    s.points.reduce((best, p) => (Math.abs(p.step - step) < Math.abs(best.step - step) ? p : best), s.points[0]);

  const xTicks = scale ? stepTicks(scale.minStep, scale.maxStep, Math.max(2, Math.floor(plotW / 90))) : [];

  return (
    <figure className="chart" aria-label={title}>
      <figcaption className="chart-head">
        <span className="chart-title">{title}</span>
        <span className="chart-legend">
          {(hover === null ? latest : drawn.map((s) => ({ s, p: nearest(s, hover) }))).map(({ s, p }) => (
            <span key={s.id} className="chart-legend-item">
              <span className={`chart-swatch ${s.dashed ? "is-dashed" : ""}`} style={{ color: s.color }} />
              {drawn.length > 1 && <span>{s.label}</span>}
              <strong>{formatMetric(s.id, p.value)}</strong>
            </span>
          ))}
          {hover !== null && scale && <span className="chart-step">step {Math.round(hover)}</span>}
          {canSmooth && (
            <span className="seg seg-sm" role="radiogroup" aria-label="Smoothing">
              {SMOOTHING.map(([w, label]) => (
                <button key={label} type="button" role="radio" aria-checked={smoothing === w} className={smoothing === w ? "is-active" : ""} onClick={() => setWeight(w)}>
                  {label}
                </button>
              ))}
            </span>
          )}
        </span>
      </figcaption>
      <div ref={wrapRef} className="chart-plot" style={{ height }}>
        {scale && width > 0 && (
          <svg
            width={width}
            height={height}
            role="img"
            aria-label={`${title} by training step`}
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const px = Math.max(PAD.left, Math.min(PAD.left + plotW, e.clientX - rect.left));
              setHover(scale.minStep + ((px - PAD.left) / plotW) * (scale.maxStep - scale.minStep));
            }}
            onMouseLeave={() => setHover(null)}
          >
            {scale.y.map((t, i) => (
              <g key={t}>
                <line className="chart-grid" x1={PAD.left} x2={PAD.left + plotW} y1={y(t)} y2={y(t)} />
                <text className="chart-tick" x={PAD.left - 8} y={y(t)} dy="0.35em" textAnchor="end">
                  {scale.yLabels[i]}
                </text>
              </g>
            ))}
            {xTicks.map((t) => (
              <text key={t} className="chart-tick" x={x(t)} y={height - 6} textAnchor="middle">
                {t}
              </text>
            ))}
            {drawn.map((s) => (
              <g key={s.id}>
                {smoothing > 0 && (
                  <polyline
                    className="chart-raw"
                    fill="none"
                    style={{ stroke: s.color }}
                    strokeWidth={1.25}
                    strokeLinejoin="round"
                    strokeLinecap="round"
                    points={s.points.map((p) => `${x(p.step).toFixed(1)},${y(p.value).toFixed(1)}`).join(" ")}
                  />
                )}
                <polyline
                  fill="none"
                  style={{ stroke: s.color }}
                  strokeWidth={1.75}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                  strokeDasharray={s.dashed ? "4 4" : undefined}
                  points={smoothed(s.points, smoothing).map((p) => `${x(p.step).toFixed(1)},${y(p.value).toFixed(1)}`).join(" ")}
                />
                {s.points.length === 1 && <circle cx={x(s.points[0].step)} cy={y(s.points[0].value)} r={3} style={{ fill: s.color }} />}
              </g>
            ))}
            {hover !== null && (
              <g>
                <line className="chart-cross" x1={x(hover)} x2={x(hover)} y1={PAD.top} y2={PAD.top + plotH} />
                {drawn.map((s) => {
                  const p = nearest(s, hover);
                  return <circle key={s.id} cx={x(p.step)} cy={y(p.value)} r={3.5} style={{ fill: s.color }} className="chart-dot" />;
                })}
              </g>
            )}
          </svg>
        )}
      </div>
    </figure>
  );
}

/** Every numeric measurement a run logged, by key, in the order first seen. */
export function measurements(rows: Record<string, unknown>[]): Map<string, { step: number; value: number }[]> {
  const skip = new Set(["step", "max_steps", "total_steps", "epoch", "eta_s", "eta_seconds", "elapsed_s", "timestamp", "time"]);
  const out = new Map<string, { step: number; value: number }[]>();
  for (const row of rows) {
    const step = row.step;
    if (typeof step !== "number") continue;
    const flat: Record<string, unknown> = { ...row };
    if (row.extra && typeof row.extra === "object") {
      for (const [k, v] of Object.entries(row.extra as Record<string, unknown>)) flat[k] = v;
      delete flat.extra;
    }
    for (const [key, value] of Object.entries(flat)) {
      if (skip.has(key) || typeof value !== "number" || !Number.isFinite(value)) continue;
      const list = out.get(key) || [];
      list.push({ step, value });
      out.set(key, list);
    }
  }
  return out;
}

const MEASURE_WORDS: Record<string, string> = {
  loss: "Training loss",
  eval_loss: "Dev loss",
  learning_rate: "Learning rate",
  grad_norm: "Gradient size",
  tokens_per_second: "Speed (tokens a second)",
  memory_gib: "Memory (GiB)",
  reward: "Reward",
  reward_mean: "Mean reward",
  reward_std: "Reward spread (std)",
  reward_min: "Minimum reward",
  reward_max: "Maximum reward",
  eval_reward: "Eval reward",
  gen_len_mean: "Mean answer length (tokens)",
  zero_variance_steps: "Cumulative zero-variance steps",
  zero_var_skipped: "Zero-variance skipped (step)",
  total_rollouts: "Total rollouts",
  reward_timeouts: "Reward timeouts",
  valid_candidates: "Valid candidates",
};

export function measurementName(key: string): string {
  if (MEASURE_WORDS[key]) return MEASURE_WORDS[key];
  const text = key.replace(/[_/]+/g, " ");
  return text[0].toUpperCase() + text.slice(1);
}
