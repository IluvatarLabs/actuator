import { useEffect, useMemo, useState } from "react";
import type { ActuatorClient } from "../api";
import { IconAlert, IconChat, IconCheck, IconExport, IconPlay } from "../components/Icons";
import { OUTCOME_META, describeRefusal } from "../strings";
import {
  computePairedPValue,
  extractGenerationSanity,
  extractHeldoutCounts,
  formatMeanDelta,
  isReceiptTampered,
  resolveEffectiveOutcome,
} from "../utils/verdict";
import type { ExplainResponse, HeldoutExample, JobDocuments, JobSummary } from "../types";

interface ResultsViewProps {
  client: ActuatorClient;
  job: JobSummary | null;
  runNumber: number | null;
  projectRuns?: JobSummary[];
  onSamplesLoaded?: (prompts: string[]) => void;
  onAskBoth: (prompt: string) => void;
  onGoChat: () => void;
  onGoExport: () => void;
  onTrainAgain: (job: JobSummary) => void;
}

type ExampleFilter = "all" | "better" | "same" | "worse";

function extractExamples(receipt: Record<string, unknown> | null): HeldoutExample[] {
  if (!receipt) return [];
  const heldout = receipt.heldout as Record<string, unknown> | undefined;
  if (!heldout) return [];
  const list =
    (heldout.rows as HeldoutExample[] | undefined) ||
    (heldout.examples as HeldoutExample[] | undefined) ||
    (heldout.samples as HeldoutExample[] | undefined) ||
    (heldout.generations as HeldoutExample[] | undefined) ||
    [];
  return Array.isArray(list) ? list : [];
}

function normalizeOutcome(raw?: string): "better" | "same" | "worse" | null {
  if (!raw) return null;
  const v = raw.toLowerCase();
  if (v === "better" || v === "win" || v === "improved") return "better";
  if (v === "worse" || v === "loss" || v === "regressed") return "worse";
  if (v === "same" || v === "tie") return "same";
  return null;
}

export function ResultsView({
  client,
  job,
  runNumber,
  projectRuns = [],
  onSamplesLoaded,
  onAskBoth,
  onGoChat,
  onGoExport,
  onTrainAgain,
}: ResultsViewProps) {
  const [docs, setDocs] = useState<JobDocuments | null>(null);
  const [explain, setExplain] = useState<ExplainResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [filter, setFilter] = useState<ExampleFilter>("all");
  const [evidenceTab, setEvidenceTab] = useState<"examples" | "compare">("examples");
  const [runDocsById, setRunDocsById] = useState<Record<string, JobDocuments>>({});

  useEffect(() => {
    if (!job) {
      setDocs(null);
      setExplain(null);
      return;
    }
    let active = true;
    setLoading(true);
    setError(null);
    setFilter("all");
    Promise.all([client.jobDocuments(job.id), client.jobExplain(job.id)])
      .then(([d, e]) => {
        if (!active) return;
        setDocs(d);
        setExplain(e);
        if (onSamplesLoaded) {
          const ex = extractExamples(d?.receipt || null);
          const prompts = ex
            .map((item) => item.prompt || item.question || "")
            .filter(Boolean)
            .slice(0, 3);
          if (prompts.length > 0) onSamplesLoaded(prompts);
        }
      })
      .catch((err) => {
        if (active) setError((err as Error).message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [client, job?.id, job?.status, onSamplesLoaded]);

  useEffect(() => {
    if (evidenceTab !== "compare" || projectRuns.length < 2) return;
    let active = true;
    Promise.all(
      projectRuns.slice(0, 4).map(async (r) => {
        try {
          const d = await client.jobDocuments(r.id);
          return [r.id, d] as const;
        } catch {
          return null;
        }
      }),
    ).then((pairs) => {
      if (!active) return;
      const next: Record<string, JobDocuments> = {};
      for (const p of pairs) if (p) next[p[0]] = p[1];
      setRunDocsById(next);
    });
    return () => {
      active = false;
    };
  }, [evidenceTab, client, projectRuns]);

  const receipt = docs?.receipt || null;
  const heldout =
    (receipt?.heldout as Record<string, unknown> | undefined) ||
    (job?.heldout as Record<string, unknown> | undefined) ||
    null;
  const shipGate = (receipt?.ship_gate as Record<string, unknown> | undefined) || null;
  const integrityProblems =
    (receipt?.integrity_problems as string[] | undefined) ||
    (Array.isArray(job?.integrity_problems) ? job.integrity_problems : []);
  const integrityFailed = isReceiptTampered(receipt, job, docs);
  const examples = useMemo(() => extractExamples(receipt), [receipt]);
  const counts = useMemo(() => extractHeldoutCounts(heldout), [heldout]);
  const sanity = useMemo(() => extractGenerationSanity(heldout, job), [heldout, job]);

  const hasPerExampleOutcomes = useMemo(
    () => examples.some((ex) => normalizeOutcome(ex.outcome) !== null),
    [examples],
  );

  const visibleExamples = useMemo(() => {
    if (filter === "all" || !hasPerExampleOutcomes) return examples;
    return examples.filter((ex) => normalizeOutcome(ex.outcome) === filter);
  }, [examples, filter, hasPerExampleOutcomes]);

  // Build up to 80 crisp discrete ticks representing the real held-out distribution
  const ticks = useMemo(() => {
    if (!counts || counts.total <= 0) return [];
    const targetCount = Math.min(80, Math.max(20, counts.total));
    const g = Math.round((counts.better / counts.total) * targetCount);
    const b = Math.round((counts.worse / counts.total) * targetCount);
    const s = Math.max(0, targetCount - g - b);
    const items: ("good" | "same" | "bad" | "gap")[] = [];
    for (let i = 0; i < g; i++) items.push("good");
    if (g > 0 && (s > 0 || b > 0)) items.push("gap");
    for (let i = 0; i < s; i++) items.push("same");
    if (s > 0 && b > 0) items.push("gap");
    for (let i = 0; i < b; i++) items.push("bad");
    return items;
  }, [counts]);

  if (!job) {
    return (
      <div className="workspace-page">
        <div className="empty-state">
          <h2>No verdict yet</h2>
          <p className="muted">Complete a training run to inspect its paired Verdict and examples.</p>
        </div>
      </div>
    );
  }

  const effectiveOutcome = resolveEffectiveOutcome(job, receipt, docs);
  const isFailedNoReceipt = !receipt && job.status === "finished" && job.exit_code !== 0;
  const outcomeMeta = (effectiveOutcome && OUTCOME_META[effectiveOutcome]) || {
    label: job.exit_code === 0 ? "Run completed" : "Run ended without a verdict",
    short: job.exit_code === 0 ? "Complete" : "Failed",
    tone: job.exit_code === 0 ? ("neutral" as const) : ("bad" as const),
  };

  const qualificationSchema =
    typeof docs?.qualification?.schema === "string" ? docs.qualification.schema : null;
  const receiptSchema = typeof receipt?.schema === "string" ? receipt.schema : null;
  const unsupportedSchema =
    qualificationSchema &&
    !qualificationSchema.startsWith("actuator.workflow/v1") &&
    !qualificationSchema.startsWith("actuator.qualification/")
      ? qualificationSchema
      : receiptSchema && !receiptSchema.startsWith("actuator.receipt/")
        ? receiptSchema
        : null;

  const hasGenWarning = !integrityFailed && sanity.hasWarning;
  const effectiveTone = integrityFailed
    ? "bad"
    : hasGenWarning
      ? "warn"
      : !effectiveOutcome && shipGate?.status === "certified"
        ? "good"
        : outcomeMeta.tone;

  const headlineText = integrityFailed
    ? "Record does not verify"
    : hasGenWarning
      ? OUTCOME_META.generation_warning.label
      : isFailedNoReceipt
        ? job.cancelled
          ? "Run stopped before a verdict"
          : "Run failed — no verdict"
        : !effectiveOutcome && shipGate?.status === "certified"
          ? "Certified on declared invariants"
          : outcomeMeta.label;

  const shipGateLabel = integrityFailed
    ? "Unverified"
    : isFailedNoReceipt
      ? "None"
      : shipGate?.blocks_export
        ? "Held"
        : hasGenWarning || shipGate?.status === "generation_warning"
          ? "Warning"
          : typeof shipGate?.status === "string" && shipGate.status.trim()
            ? shipGate.status === "not_applicable"
              ? "Advisory"
              : shipGate.status[0].toUpperCase() + shipGate.status.slice(1).replace(/_/g, " ")
            : receipt
              ? "Advisory"
              : "None";

  const meanDelta = !integrityFailed ? formatMeanDelta(heldout) : null;
  const pairedP = !integrityFailed ? computePairedPValue(heldout, effectiveOutcome) : null;

  const eosStatDisplay = (() => {
    if (integrityFailed) return { main: "—", sub: "Suppressed (unverified)", tone: "" };
    if (!sanity.checked && !sanity.hasWarning) return { main: "—", sub: "Not checked", tone: "" };
    const parts: string[] = [];
    if (sanity.loopCountTrained > 0) {
      parts.push(`${sanity.loopCountTrained}/${sanity.nExamples || "?"} loops`);
    }
    if (sanity.emptyCountTrained > 0) {
      parts.push(`${sanity.emptyCountTrained} empty`);
    }
    if (sanity.garbageCountTrained > 0) {
      parts.push(`${sanity.garbageCountTrained} corrupted`);
    }
    if (sanity.eosRateTrained !== null) {
      const pctStr = `${Math.round(sanity.eosRateTrained * 100)}% EOS`;
      const baseNote =
        sanity.eosRateBase !== null ? `base ${Math.round(sanity.eosRateBase * 100)}%` : "";
      const sub =
        parts.length > 0
          ? parts.join(" · ")
          : [baseNote, sanity.nExamples ? `${sanity.nExamples} checked` : ""]
              .filter(Boolean)
              .join(" · ");
      return {
        main: pctStr,
        sub,
        tone: sanity.hasWarning ? "tone-warn" : "tone-good",
      };
    }
    if (sanity.hasWarning) {
      return {
        main: "Warning",
        sub: parts.join(" · ") || "Sanity check failed",
        tone: "tone-warn",
      };
    }
    return {
      main: sanity.passed ? "Clean" : "—",
      sub: sanity.nExamples > 0 ? `0 loops · ${sanity.nExamples} checked` : "",
      tone: sanity.passed ? "tone-good" : "",
    };
  })();

  const plainLines = (
    (explain?.document?.plain as string[] | undefined) ||
    explain?.lines ||
    []
  ).filter(Boolean);

  const modelName = String((job.request as Record<string, unknown> | null)?.model || "Base Model");
  const comparedRuns = projectRuns.slice(0, 3);
  const canUseModelActions = !isFailedNoReceipt && !integrityFailed;

  return (
    <div className="workspace-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">
            {job.project || "Verdict"}
            {runNumber ? ` — Run ${runNumber}` : ""}
          </h1>
          <p className="page-sub">
            {modelName}
            {job.source ? ` · ${job.source.split("/").pop()}` : ""}
          </p>
        </div>
        <div className="header-actions">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => onTrainAgain(job)}
          >
            <IconPlay size={13} />
            Train Again
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={isFailedNoReceipt}
            onClick={onGoExport}
          >
            <IconExport size={13} />
            Export
          </button>
          <button
            type="button"
            className="btn btn-primary btn-sm"
            disabled={!canUseModelActions}
            onClick={onGoChat}
          >
            <IconChat size={13} />
            Compare in Chat
          </button>
        </div>
      </div>

      {loading && <div className="skeleton-box">Loading receipt and paired verdict…</div>}
      {error && <div className="banner banner-bad">{error}</div>}

      {docs?.refusal && (
        <div className="refusal-panel" role="alert">
          <div className="refusal-head">
            <IconAlert size={16} />
            <strong>{describeRefusal(docs.refusal).title}</strong>
          </div>
          <p className="refusal-body">{describeRefusal(docs.refusal).body}</p>
        </div>
      )}

      {hasGenWarning && (
        <div className="banner banner-warn" role="alert">
          <IconAlert size={15} />
          <span>
            <strong>Generation warning:</strong>{" "}
            {sanity.warnings.length > 0
              ? sanity.warnings.join("; ")
              : "Greedy replies showed broken EOS termination, repetition loops, or empty/corrupted output. Inspect outputs below before shipping."}
          </span>
        </div>
      )}
      {integrityProblems.length > 0 && (
        <div className="banner banner-bad" role="alert">
          <IconAlert size={15} />
          <span>Integrity mismatch: {integrityProblems.join("; ")}</span>
        </div>
      )}

      {unsupportedSchema ? (
        <div className="refusal-panel" role="alert">
          <div className="refusal-head">
            <IconAlert size={16} />
            <strong>This report type is not supported by this version of the app</strong>
          </div>
          <p className="refusal-body">
            Found unrecognized document schema <code>{unsupportedSchema}</code>. No verdict summary
            was generated.
          </p>
        </div>
      ) : (
        <div className="stack-sm">
          <div className="verdict-lead">
            <span className={`verdict-mark verdict-mark-${effectiveTone}`}>
              {effectiveTone === "good" ? <IconCheck size={15} /> : <IconAlert size={15} />}
            </span>
            <h2 className="verdict-headline">{headlineText}</h2>
          </div>

          <p className="verdict-prose">
            {integrityFailed
              ? "One or more evidence artifacts no longer match the digest recorded in the receipt. Do not trust the numbers or ship this artifact."
              : isFailedNoReceipt
                ? docs?.refusal?.message ||
                  `This run ended with exit code ${job.exit_code ?? "unknown"} before a receipt or weights were produced.`
                : plainLines[0] ||
                  (shipGate?.blocks_export
                    ? "Strict Ship-Gate held automatic export — inspect the examples below before overriding."
                    : hasGenWarning
                      ? "Greedy decoding sanity checks failed; inspect generated examples before shipping."
                      : "Run completed. Inspect held-out comparisons or open Compare in Chat below.")}
          </p>

          {ticks.length > 0 && counts && !integrityFailed && (
            <div className="ticks-wrap">
              <div
                className="ticks-row"
                role="img"
                aria-label={`${counts.better} better, ${counts.ties} same, ${counts.worse} worse of ${counts.n} held-out examples`}
              >
                {ticks.map((cls, i) => (
                  <span key={i} className={`tick ${cls}`} />
                ))}
              </div>
              <div className="ticks-meta">
                <span>
                  <strong>{counts.better}</strong> better
                </span>
                <span>
                  <strong>{counts.ties}</strong> same
                </span>
                <span>
                  <strong>{counts.worse}</strong> worse
                </span>
                <span>of {counts.n} unseen examples</span>
              </div>
            </div>
          )}

          <div className="verdict-stats" style={{ marginTop: 10 }}>
            <div>
              <div className="bk-k">Mean delta</div>
              <div className="bk-v" style={{ fontSize: 21 }}>
                {meanDelta ? meanDelta.text : "—"}
              </div>
              {meanDelta && <div className="bk-sub">{meanDelta.direction}</div>}
            </div>
            <div>
              <div className="bk-k">Paired p-value</div>
              <div className="bk-v" style={{ fontSize: 21 }}>
                {pairedP ? pairedP.text : "—"}
              </div>
              {pairedP && <div className="bk-sub">{pairedP.label}</div>}
            </div>
            <div>
              <div className="bk-k">Generation health</div>
              <div className={`bk-v ${eosStatDisplay.tone}`} style={{ fontSize: 21 }}>
                {eosStatDisplay.main}
              </div>
              {eosStatDisplay.sub && <div className="bk-sub">{eosStatDisplay.sub}</div>}
            </div>
            <div>
              <div className="bk-k">Ship-Gate</div>
              <div
                className={`bk-v ${
                  integrityFailed || shipGate?.blocks_export || effectiveOutcome === "worse"
                    ? "tone-bad"
                    : hasGenWarning
                      ? "tone-warn"
                      : effectiveTone === "good"
                        ? "tone-good"
                        : ""
                }`}
                style={{ fontSize: 21 }}
              >
                {shipGateLabel}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Evidence Switcher: Held-Out Examples | Compare Runs */}
      <div className="row-between" style={{ marginTop: 10 }}>
        <div className="segmented segmented-sm" role="tablist" aria-label="Verdict evidence">
          <button
            type="button"
            role="tab"
            aria-selected={evidenceTab === "examples"}
            className={`seg-btn ${evidenceTab === "examples" ? "is-active" : ""}`}
            onClick={() => setEvidenceTab("examples")}
          >
            Held-Out Examples ({examples.length})
          </button>
          {projectRuns.length >= 2 && (
            <button
              type="button"
              role="tab"
              aria-selected={evidenceTab === "compare"}
              className={`seg-btn ${evidenceTab === "compare" ? "is-active" : ""}`}
              onClick={() => setEvidenceTab("compare")}
            >
              Compare Runs ({projectRuns.length})
            </button>
          )}
        </div>

        {evidenceTab === "examples" && hasPerExampleOutcomes && (
          <div className="segmented segmented-sm" role="tablist" aria-label="Filter examples">
            {(
              [
                ["all", "All"],
                ["better", "Better"],
                ["same", "Same"],
                ["worse", "Worse"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={filter === id}
                className={`seg-btn ${filter === id ? "is-active" : ""}`}
                onClick={() => setFilter(id)}
              >
                {label}
              </button>
            ))}
          </div>
        )}
      </div>

      {evidenceTab === "examples" ? (
        <div className="compare-box-table">
          <div className="cb-head">
            <span>Original {modelName.split("/").pop()}</span>
            <span>Your trained model {runNumber ? `(Run ${runNumber})` : ""}</span>
          </div>
          {visibleExamples.length === 0 ? (
            <div className="panel-empty-pad muted">
              {examples.length === 0
                ? "No held-out generations were saved for this run."
                : `No examples marked "${filter}".`}
            </div>
          ) : (
            visibleExamples.slice(0, 12).map((ex, idx) => {
              const prompt = ex.prompt || ex.question || `Example ${idx + 1}`;
              const before = ex.before || ex.original || ex.baseline;
              const after = ex.after || ex.trained;
              const outcome = normalizeOutcome(ex.outcome);
              return (
                <div key={idx} className="cb-item">
                  <div className="cb-q">
                    <span className="cb-q-title">
                      {outcome && !integrityFailed && (
                        <span
                          className={`pill ${
                            outcome === "better"
                              ? "pill-good"
                              : outcome === "worse"
                                ? "pill-bad"
                                : "pill-neutral"
                          }`}
                        >
                          {outcome === "better"
                            ? "Better"
                            : outcome === "worse"
                              ? "Worse"
                              : "Same"}
                        </span>
                      )}
                      <span>{prompt}</span>
                    </span>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      disabled={!canUseModelActions}
                      onClick={() => onAskBoth(prompt)}
                    >
                      Ask Both →
                    </button>
                  </div>
                  {(before || after) && (
                    <div className="cb-cols">
                      <div className="cb-base">{before || "—"}</div>
                      <div>{after || "—"}</div>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>
      ) : (
        <div className="compare-box-table">
          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Metric / Setting</th>
                  <th>Baseline</th>
                  {comparedRuns.map((r, idx) => {
                    const num = projectRuns.length - idx;
                    return (
                      <th
                        key={r.id}
                        style={r.id === job.id ? { color: "var(--accent-text)" } : undefined}
                      >
                        Run {num} ({String((r.request as Record<string, unknown> | null)?.mode || r.kind)})
                      </th>
                    );
                  })}
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>
                    <strong>Held-out better</strong>
                  </td>
                  <td className="muted">Reference</td>
                  {comparedRuns.map((r) => {
                    const rDocs = runDocsById[r.id] || null;
                    const rReceipt = rDocs?.receipt || null;
                    if (isReceiptTampered(rReceipt, r, rDocs)) {
                      return (
                        <td key={r.id} className="tone-bad">
                          Unverified
                        </td>
                      );
                    }
                    const h =
                      (rReceipt?.heldout as Record<string, unknown> | undefined) ||
                      (r.heldout as Record<string, unknown> | undefined) ||
                      null;
                    const c = extractHeldoutCounts(h);
                    const eff = resolveEffectiveOutcome(r, rReceipt, rDocs);
                    return (
                      <td key={r.id}>
                        <strong>
                          {c ? `${c.better} / ${c.n}` : (eff && OUTCOME_META[eff]?.short) || "—"}
                        </strong>
                      </td>
                    );
                  })}
                </tr>
                <tr>
                  <td>
                    <strong>Mean delta</strong>
                  </td>
                  <td className="muted">—</td>
                  {comparedRuns.map((r) => {
                    const rDocs = runDocsById[r.id] || null;
                    const rReceipt = rDocs?.receipt || null;
                    if (isReceiptTampered(rReceipt, r, rDocs)) return <td key={r.id}>—</td>;
                    const h =
                      (rReceipt?.heldout as Record<string, unknown> | undefined) ||
                      (r.heldout as Record<string, unknown> | undefined) ||
                      null;
                    const d = formatMeanDelta(h);
                    return <td key={r.id}>{d ? d.text : "—"}</td>;
                  })}
                </tr>
                <tr>
                  <td>
                    <strong>Model</strong>
                  </td>
                  <td className="muted">{modelName.split("/").pop()}</td>
                  {comparedRuns.map((r) => (
                    <td key={r.id}>
                      {String((r.request as Record<string, unknown> | null)?.model || "—").split("/").pop()}
                    </td>
                  ))}
                </tr>
                <tr>
                  <td>
                    <strong>Overrides</strong>
                  </td>
                  <td className="muted">—</td>
                  {comparedRuns.map((r) => {
                    const ov = (r.request as { overrides?: Record<string, unknown> } | null)?.overrides || {};
                    const pairs = Object.entries(ov).map(([k, v]) => `${k.split(".").pop()}=${String(v)}`);
                    return <td key={r.id}>{pairs.length > 0 ? pairs.join(", ") : "Defaults"}</td>;
                  })}
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}

      {plainLines.length > 1 && !integrityFailed && (
        <details className="panel">
          <summary style={{ cursor: "pointer", fontWeight: 600, fontSize: 13 }}>
            Full paired explanation ({plainLines.length} notes)
          </summary>
          <div className="stack-xs" style={{ marginTop: 10 }}>
            {plainLines.slice(0, 14).map((line, i) => (
              <p key={i} className="muted">
                {line}
              </p>
            ))}
          </div>
        </details>
      )}
    </div>
  );
}
