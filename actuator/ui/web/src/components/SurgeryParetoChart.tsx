// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useMemo, useRef, useState } from "react";
import { formatNumber, formatPct } from "../strings";
import type { SurgeryTrialEvent } from "../types";

interface SurgeryParetoChartProps {
  trials: SurgeryTrialEvent[];
  height?: number;
}

const PAD = { left: 48, right: 16, top: 14, bottom: 28 };

export function SurgeryParetoChart({ trials, height = 220 }: SurgeryParetoChartProps) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(0);
  const [hovered, setHovered] = useState<SurgeryTrialEvent | null>(null);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => setWidth(Math.floor(entries[0].contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const latest = trials[trials.length - 1] ?? null;

  const { paretoIds, frontier, maxKl, maxRate } = useMemo(() => {
    const front = latest && Array.isArray(latest.pareto_front) ? [...latest.pareto_front] : [];
    front.sort((a, b) => a.harmless_kl - b.harmless_kl);
    const ids = new Set(front.map((p) => p.trial));
    const allKl = [...trials.map((t) => t.harmless_kl), ...front.map((p) => p.harmless_kl)].filter(Number.isFinite);
    const allRate = [...trials.map((t) => t.behavior_rate), ...front.map((p) => p.behavior_rate)].filter(Number.isFinite);
    const hiKl = Math.max(0.05, ...allKl) * 1.1;
    const hiRate = Math.max(1.0, ...allRate);
    return { paretoIds: ids, frontier: front, maxKl: hiKl, maxRate: hiRate };
  }, [trials, latest]);

  if (trials.length === 0 || !latest) return null;

  const plotW = Math.max(40, width - PAD.left - PAD.right);
  const plotH = height - PAD.top - PAD.bottom;
  const xPos = (kl: number) => PAD.left + (Math.max(0, kl) / maxKl) * plotW;
  const yPos = (rate: number) => PAD.top + plotH - (Math.max(0, Math.min(maxRate, rate)) / maxRate) * plotH;

  const focus = hovered ?? latest;
  const yTicks = [0, 0.25, 0.5, 0.75, 1.0].map((f) => f * maxRate);
  const xTicks = [0, 0.5, 1.0].map((f) => f * maxKl);

  return (
    <figure className="chart-card chart" aria-label="Pareto surgery search">
      <figcaption className="chart-head">
        <span className="chart-title">
          Pareto Search · Trial {latest.trial}
          {typeof latest.total_trials === "number" && latest.total_trials > 0 ? ` of ${latest.total_trials}` : ""}
        </span>
        <span className="chart-legend">
          <span className="chart-legend-item">
            <span className="chart-swatch" style={{ color: "var(--accent)" }} />
            <span>Trial {focus.trial}</span>
            <strong>{formatPct(focus.behavior_rate)}</strong>
            <span className="muted">behavior</span>
          </span>
          <span className="chart-legend-item">
            <strong>{formatNumber(focus.harmless_kl)}</strong>
            <span className="muted">harmless KL</span>
          </span>
          {paretoIds.has(focus.trial) && <span className="badge v3-badge-good">Pareto</span>}
        </span>
      </figcaption>
      <div ref={wrapRef} className="chart-plot" style={{ height }}>
        {width > 0 && (
          <svg
            width={width}
            height={height}
            role="img"
            aria-label="Behavior rate versus harmless KL divergence across surgery trials"
            onMouseLeave={() => setHovered(null)}
          >
            {yTicks.map((t) => (
              <g key={t}>
                <line className="chart-grid" x1={PAD.left} x2={PAD.left + plotW} y1={yPos(t)} y2={yPos(t)} />
                <text className="chart-tick" x={PAD.left - 8} y={yPos(t)} dy="0.35em" textAnchor="end">
                  {Math.round((t / maxRate) * 100)}%
                </text>
              </g>
            ))}
            {xTicks.map((t) => (
              <text key={t} className="chart-tick" x={xPos(t)} y={height - 8} textAnchor="middle">
                {formatNumber(t)}
              </text>
            ))}
            {frontier.length >= 2 && (
              <polyline
                fill="none"
                style={{ stroke: "var(--accent)" }}
                strokeWidth={1.75}
                strokeDasharray="4 3"
                points={frontier.map((p) => `${xPos(p.harmless_kl).toFixed(1)},${yPos(p.behavior_rate).toFixed(1)}`).join(" ")}
              />
            )}
            {trials.map((t) => {
              const onFront = paretoIds.has(t.trial);
              const isLatest = t.trial === latest.trial;
              const isHover = hovered?.trial === t.trial;
              return (
                <circle
                  key={t.trial}
                  cx={xPos(t.harmless_kl)}
                  cy={yPos(t.behavior_rate)}
                  r={isHover ? 6 : onFront ? 4.5 : 3.2}
                  style={{
                    fill: onFront ? "var(--accent)" : "var(--ink-faint)",
                    stroke: isLatest || isHover ? "var(--surface)" : "none",
                    strokeWidth: isLatest || isHover ? 1.5 : 0,
                  }}
                  onMouseEnter={() => setHovered(t)}
                />
              );
            })}
          </svg>
        )}
      </div>
    </figure>
  );
}
