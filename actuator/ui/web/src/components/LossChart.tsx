import { useMemo, useState } from "react";

export interface ChartPoint {
  step: number;
  value: number;
  lr?: number;
  gradNorm?: number;
}

export interface ChartSeries {
  id: string;
  label: string;
  color: string;
  points: ChartPoint[];
  dashed?: boolean;
}

interface LossChartProps {
  series: ChartSeries[];
  yLabel?: string;
  height?: number;
  compact?: boolean;
  emptyText?: string;
  showSmoothing?: boolean;
  valueFormatter?: (v: number) => string;
}

function niceBounds(minVal: number, maxVal: number): { min: number; max: number; ticks: number[] } {
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
    return { min: 0, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1] };
  }
  const span = maxVal - minVal || Math.max(Math.abs(maxVal) * 0.2, 1e-5);
  const rawStep = span / 4;
  const pow = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / pow;
  const niceStep = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10) * pow;
  const lo = Math.max(0, Math.floor((minVal - span * 0.08) / niceStep) * niceStep);
  const hi = Math.ceil((maxVal + span * 0.08) / niceStep) * niceStep;
  const ticks: number[] = [];
  for (let v = lo; v <= hi + niceStep * 0.001; v += niceStep) {
    ticks.push(Number(v.toPrecision(6)));
    if (ticks.length >= 6) break;
  }
  return { min: lo, max: Math.max(hi, lo + niceStep), ticks };
}

function defaultFormatTick(v: number): string {
  if (v === 0) return "0";
  const abs = Math.abs(v);
  if (abs < 0.001) return v.toExponential(1);
  if (abs >= 1000) return v.toFixed(0);
  if (abs >= 10) return v.toFixed(1);
  if (abs >= 1) return v.toFixed(2);
  return v.toFixed(3);
}

function smoothEma(points: ChartPoint[], weight: number): ChartPoint[] {
  if (weight <= 0 || points.length <= 2) return points;
  let acc = points[0].value;
  return points.map((p, idx) => {
    acc = idx === 0 ? p.value : weight * acc + (1 - weight) * p.value;
    return { ...p, value: acc };
  });
}

export function LossChart({
  series,
  yLabel = "Loss",
  height = 220,
  compact = false,
  emptyText = "Waiting for training metrics…",
  showSmoothing = true,
  valueFormatter,
}: LossChartProps) {
  const [hoverStep, setHoverStep] = useState<number | null>(null);
  const [smoothing, setSmoothing] = useState<number>(0);

  // Match viewBox width to half-width compact cards so SVG text stays >= 10.5px and plot height >= 115px
  const width = compact ? 340 : 680;
  const effectiveHeight = compact ? Math.max(height, 165) : Math.max(height, 215);
  const padLeft = compact ? 52 : 58;
  const padRight = 14;
  const padTop = 12;
  const padBottom = 28;
  const plotW = width - padLeft - padRight;
  const plotH = effectiveHeight - padTop - padBottom;

  const nonEmpty = useMemo(() => series.filter((s) => s.points.length > 0), [series]);
  const smoothedSeries = useMemo(
    () =>
      nonEmpty.map((s) => ({
        ...s,
        smoothed: smoothEma(s.points, smoothing),
      })),
    [nonEmpty, smoothing],
  );

  const stats = useMemo(() => {
    const all = nonEmpty.flatMap((s) => s.points);
    if (all.length === 0) return null;
    const minStep = Math.min(...all.map((p) => p.step));
    const maxStep = Math.max(...all.map((p) => p.step), minStep + 1);
    const minVal = Math.min(...all.map((p) => p.value));
    const maxVal = Math.max(...all.map((p) => p.value));
    const y = niceBounds(minVal, maxVal);
    const xTicks: number[] = [];
    const xCount = Math.min(compact ? 4 : 5, Math.max(2, maxStep - minStep + 1));
    for (let i = 0; i < xCount; i++) {
      xTicks.push(Math.round(minStep + ((maxStep - minStep) * i) / (xCount - 1)));
    }
    return { minStep, maxStep, y, xTicks: Array.from(new Set(xTicks)) };
  }, [nonEmpty, compact]);

  const fmt = valueFormatter || defaultFormatTick;

  if (!stats) {
    return (
      <div className="chart-empty" style={{ height: effectiveHeight }}>
        <span>{emptyText}</span>
      </div>
    );
  }

  const xPos = (step: number) =>
    padLeft + ((step - stats.minStep) / Math.max(1, stats.maxStep - stats.minStep)) * plotW;
  const yPos = (val: number) =>
    padTop + plotH - ((val - stats.y.min) / Math.max(1e-12, stats.y.max - stats.y.min)) * plotH;

  const hoverInfo =
    hoverStep === null
      ? null
      : smoothedSeries.map((s) => {
          let best = s.smoothed[0];
          let dist = Math.abs(best.step - hoverStep);
          for (const pt of s.smoothed) {
            const d = Math.abs(pt.step - hoverStep);
            if (d < dist) {
              best = pt;
              dist = d;
            }
          }
          return { series: s, point: best };
        });

  return (
    <div className="chart-wrap">
      <div className="chart-header">
        <div className="chart-header-left">
          <span className="chart-title">{yLabel}</span>
          {nonEmpty.length > 1 && (
            <div className="chart-legend">
              {nonEmpty.map((s) => (
                <span key={s.id} className="chart-legend-item">
                  <span
                    className={`chart-swatch ${s.dashed ? "chart-swatch-dashed" : ""}`}
                    style={{ background: s.color }}
                  />
                  {s.label}
                </span>
              ))}
            </div>
          )}
        </div>
        <div className="chart-header-right">
          {hoverInfo ? (
            <div className="chart-readout">
              <span>Step {hoverInfo[0].point.step}</span>
              {hoverInfo.map((h) => (
                <span key={h.series.id} style={{ color: h.series.color }}>
                  {nonEmpty.length > 1 ? `${h.series.label}: ` : ""}
                  {fmt(h.point.value)}
                </span>
              ))}
            </div>
          ) : (
            showSmoothing &&
            nonEmpty.some((s) => s.points.length >= 6) && (
              <div className="chart-smooth-group" role="group" aria-label="Curve smoothing">
                {(
                  [
                    [0, "Raw"],
                    [0.6, "Smooth"],
                    [0.85, "Heavy"],
                  ] as const
                ).map(([w, label]) => (
                  <button
                    key={label}
                    type="button"
                    className={`chart-pill ${smoothing === w ? "is-active" : ""}`}
                    onClick={() => setSmoothing(w)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            )
          )}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${effectiveHeight}`}
        className="chart-svg"
        style={{ minHeight: compact ? 150 : 200 }}
        role="img"
        aria-label={`${yLabel} over training steps`}
        onMouseLeave={() => setHoverStep(null)}
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const relX = ((e.clientX - rect.left) / rect.width) * width;
          const clamped = Math.max(padLeft, Math.min(width - padRight, relX));
          const ratio = (clamped - padLeft) / plotW;
          setHoverStep(stats.minStep + ratio * (stats.maxStep - stats.minStep));
        }}
      >
        {stats.y.ticks.map((tick) => {
          const y = yPos(tick);
          return (
            <g key={tick}>
              <line x1={padLeft} x2={width - padRight} y1={y} y2={y} className="chart-grid" />
              <text x={padLeft - 7} y={y + 4} textAnchor="end" className="chart-tick">
                {fmt(tick)}
              </text>
            </g>
          );
        })}

        <line
          x1={padLeft}
          x2={width - padRight}
          y1={padTop + plotH}
          y2={padTop + plotH}
          className="chart-baseline"
        />

        {stats.xTicks.map((tick) => (
          <text
            key={tick}
            x={xPos(tick)}
            y={effectiveHeight - 7}
            textAnchor="middle"
            className="chart-tick"
          >
            {tick}
          </text>
        ))}

        {smoothedSeries.map((s) => {
          const rawPath = s.points
            .map((p, idx) => `${idx === 0 ? "M" : "L"}${xPos(p.step).toFixed(1)},${yPos(p.value).toFixed(1)}`)
            .join(" ");
          const smoothPath = s.smoothed
            .map((p, idx) => `${idx === 0 ? "M" : "L"}${xPos(p.step).toFixed(1)},${yPos(p.value).toFixed(1)}`)
            .join(" ");
          const last = s.smoothed[s.smoothed.length - 1];
          return (
            <g key={s.id}>
              {smoothing > 0 && (
                <path
                  d={rawPath}
                  fill="none"
                  stroke={s.color}
                  strokeOpacity={0.22}
                  strokeWidth={1.25}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
              )}
              <path
                d={smoothPath}
                fill="none"
                stroke={s.color}
                strokeWidth={1.9}
                strokeDasharray={s.dashed ? "5 4" : undefined}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
              <circle cx={xPos(last.step)} cy={yPos(last.value)} r={3} fill={s.color} />
            </g>
          );
        })}

        {hoverInfo && (
          <g>
            <line
              x1={xPos(hoverInfo[0].point.step)}
              x2={xPos(hoverInfo[0].point.step)}
              y1={padTop}
              y2={padTop + plotH}
              className="chart-crosshair"
            />
            {hoverInfo.map((h) => (
              <circle
                key={h.series.id}
                cx={xPos(h.point.step)}
                cy={yPos(h.point.value)}
                r={4}
                fill={h.series.color}
                stroke="var(--surface)"
                strokeWidth={1.5}
              />
            ))}
          </g>
        )}
      </svg>
    </div>
  );
}
