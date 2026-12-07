// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useMemo, useRef, useState } from "react";
import { Chart, measurementName, measurements } from "../components/Chart";
import { useApp } from "../context";
import { countsSentence, fitWord, projectRuns, readRun, runName } from "../run";
import { examplesName } from "../draft";
import { optionLabel, optionMap, showValue } from "../settings";
import { errorText, took } from "../strings";
import type { HeldOutcome, JobSummary } from "../types";
import { SERIES_COLORS } from "./TrainingView";

interface CompareViewProps {
  project: string;
  ids: string[];
  onChangeIds: (ids: string[]) => void;
}

interface Loaded {
  rows: Record<string, unknown>[];
  outcomes: HeldOutcome[] | null;
  unverified: boolean;
  error: string | null;
}

/** Every request field, one level of nesting flattened ("overrides.lora.r"). */
function flatRequest(job: JobSummary): Map<string, string> {
  const out = new Map<string, string>();
  const walk = (prefix: string, value: unknown) => {
    if (value && typeof value === "object" && !Array.isArray(value)) {
      for (const [k, v] of Object.entries(value as Record<string, unknown>)) walk(prefix ? `${prefix}.${k}` : k, v);
    } else if (value !== undefined && value !== null) out.set(prefix, typeof value === "string" ? value : JSON.stringify(value));
  };
  walk("", job.request || {});
  out.delete("project");
  return out;
}

/** Runs side by side: every logged measurement overlaid, the settings that differ, and the examples whose outcomes differ. */
export function CompareView({ project, ids, onChangeIds }: CompareViewProps) {
  const { client, jobs, options, openRun } = useApp();
  const runs = useMemo(() => projectRuns(jobs, project), [jobs, project]);
  const chosen = useMemo(() => runs.filter((r) => ids.includes(r.id)), [runs, ids]);
  const [loaded, setLoaded] = useState<Record<string, Loaded>>({});
  const requested = useRef(new Set<string>());
  const mounted = useRef(true);
  useEffect(
    () => () => {
      mounted.current = false;
    },
    [],
  );

  useEffect(() => {
    for (const job of chosen) {
      if (requested.current.has(job.id)) continue;
      requested.current.add(job.id);
      void Promise.allSettled([client.jobMetrics(job.id), client.jobDocuments(job.id)]).then(([m, d]) => {
        if (!mounted.current) return;
        const receipt = d.status === "fulfilled" ? d.value.receipt : null;
        const problems = (receipt?.integrity_problems as unknown[] | undefined) ?? [];
        const unverified = readRun(job).unverified || problems.length > 0;
        const held = receipt?.heldout as Record<string, unknown> | undefined;
        setLoaded((prev) => ({
          ...prev,
          [job.id]: {
            rows: m.status === "fulfilled" ? m.value.rows : [],
            outcomes: !unverified && Array.isArray(held?.outcomes) ? (held!.outcomes as HeldOutcome[]) : null,
            unverified,
            error: m.status === "rejected" ? errorText(m.reason) : d.status === "rejected" ? errorText(d.reason) : null,
          },
        }));
      });
    }
  }, [client, chosen]);

  const color = (i: number) => SERIES_COLORS[i % SERIES_COLORS.length];

  const charts = useMemo(() => {
    const byKey = new Map<string, { id: string; label: string; color: string; points: { step: number; value: number }[] }[]>();
    chosen.forEach((job, i) => {
      const l = loaded[job.id];
      if (!l) return;
      for (const [key, pts] of measurements(l.rows)) {
        byKey.set(key, [...(byKey.get(key) || []), { id: job.id, label: runName(job), color: color(i), points: pts }]);
      }
    });
    return Array.from(byKey.entries());
  }, [chosen, loaded, jobs]);

  const differing = useMemo(() => {
    const flats = chosen.map(flatRequest);
    const keys = Array.from(new Set(flats.flatMap((f) => Array.from(f.keys())))).sort();
    return keys.filter((k) => new Set(flats.map((f) => f.get(k) ?? "")).size > 1).map((k) => ({ key: k, values: flats.map((f) => f.get(k)) }));
  }, [chosen]);

  const exampleDiffs = useMemo(() => {
    const per = chosen.map((j) => loaded[j.id]?.outcomes ?? null);
    if (per.some((o) => o === null)) return null;
    const prompts = Array.from(new Set(per.flatMap((o) => o!.map((x) => x.prompt))));
    return prompts
      .map((prompt) => ({ prompt, outcomes: per.map((o) => o!.find((x) => x.prompt === prompt)?.outcome ?? null) }))
      .filter((row) => new Set(row.outcomes).size > 1);
  }, [chosen, loaded]);

  const listed = optionMap(options);
  const toggle = (id: string) => onChangeIds(ids.includes(id) ? ids.filter((x) => x !== id) : [...ids, id]);

  return (
    <div className="view">
      <header className="view-head">
        <div>
          <h1>Compare Runs</h1>
          <p className="subline">{project}</p>
        </div>
      </header>

      <div className="chips" role="group" aria-label="Runs compared">
        {runs.map((r) => {
          const on = ids.includes(r.id);
          const i = chosen.findIndex((c) => c.id === r.id);
          return (
            <button key={r.id} type="button" className={`chip ${on ? "is-on" : ""}`} aria-pressed={on} onClick={() => toggle(r.id)}>
              {on && <span className="chip-swatch" style={{ background: color(i) }} />}
              {runName(r)}
            </button>
          );
        })}
      </div>

      {chosen.length < 2 ? (
        <div className="empty-card">Choose two or more runs above to compare them.</div>
      ) : (
        <>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th />
                  {chosen.map((j, i) => (
                    <th key={j.id}>
                      <button type="button" className="th-sort" onClick={() => openRun(j)}>
                        <span className="chip-swatch" style={{ background: color(i) }} />
                        {runName(j)}
                      </button>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td className="cell-label">Result</td>
                  {chosen.map((j) => {
                    const r = readRun(j);
                    return (
                      <td key={j.id} className={`tone-${r.tone}`}>
                        {r.word}
                      </td>
                    );
                  })}
                </tr>
                <tr>
                  <td className="cell-label">Held-back examples</td>
                  {chosen.map((j) => {
                    const r = readRun(j);
                    return <td key={j.id}>{r.counts ? `${countsSentence(r.counts, r.outcome)} of ${r.counts.n}` : ""}</td>;
                  })}
                </tr>
                <tr>
                  <td className="cell-label">Took</td>
                  {chosen.map((j) => (
                    <td key={j.id}>{took(j.started_at, j.finished_at)}</td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>

          <section className="panel">
            <div className="panel-head">
              <h2>Settings That Differ</h2>
            </div>
            {differing.length === 0 ? (
              <p className="muted">Every field of their requests is the same.</p>
            ) : (
              <div className="table-wrap">
                <table className="table">
                  <tbody>
                    {differing.map((d) => {
                      const opt = listed.get(d.key);
                      return (
                        <tr key={d.key}>
                          <td className="cell-label">{opt ? optionLabel(opt) : d.key.replace(/_/g, " ")}</td>
                          {d.values.map((v, i) => (
                            <td key={i} className="mono">
                              {v === undefined ? "Default" : d.key === "source_hub" && typeof v === "string" ? examplesName(v) : showValue(v)}
                            </td>
                          ))}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {charts.length > 0 && (
            <section className="panel">
              <div className="panel-head">
                <h2>How Training Went</h2>
              </div>
              <div className="chart-grid">
                {charts.map(([key, series]) => (
                  <div key={key} className="chart-card">
                    <Chart title={measurementName(key)} series={series} height={150} />
                  </div>
                ))}
              </div>
            </section>
          )}

          <section className="panel">
            <div className="panel-head">
              <h2>Examples That Came Out Differently</h2>
            </div>
            {chosen.some((j) => loaded[j.id]?.unverified) && (
              <p className="muted">
                {chosen
                  .filter((j) => loaded[j.id]?.unverified)
                  .map((j) => runName(j))
                  .join(", ")}
                : record does not verify, so its examples are left out.
              </p>
            )}
            {exampleDiffs === null ? (
              <p className="muted">
                {chosen.every((j) => loaded[j.id]) ? "Not every run's record lists each held-back example's outcome." : "Reading the records…"}
              </p>
            ) : exampleDiffs.length === 0 ? (
              <p className="muted">Every held-back example came out the same way in each run.</p>
            ) : (
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th>Example</th>
                      {chosen.map((j) => (
                        <th key={j.id}>{runName(j)}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {exampleDiffs.map((row) => (
                      <tr key={row.prompt}>
                        <td className="cell-text">{row.prompt}</td>
                        {row.outcomes.map((o, i) => {
                          // A run whose answers failed their check is never called better here either.
                          const outcome = readRun(chosen[i]).outcome;
                          const tone = outcome === "generation_warning" ? "neutral" : o === "better" ? "good" : o === "worse" ? "bad" : "neutral";
                          return <td key={i}>{o ? <span className={`badge badge-${tone}`}>{fitWord(o, outcome)}</span> : ""}</td>;
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
}
