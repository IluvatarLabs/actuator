import { useEffect, useState } from "react";
import type { ActuatorClient } from "../api";
import { IconAlert, IconChat, IconCheck, IconExport, IconPlay } from "../components/Icons";
import { OUTCOME_META, describeRefusal } from "../strings";
import type { ExplainResponse, HeldoutExample, JobDocuments, JobSummary } from "../types";

interface ResultsViewProps {
  client: ActuatorClient;
  job: JobSummary | null;
  onAskBoth: (prompt: string) => void;
  onGoChat: () => void;
  onGoExport: () => void;
  onTrainAgain: (job: JobSummary) => void;
}

function extractExamples(receipt: Record<string, unknown> | null): HeldoutExample[] {
  if (!receipt) return [];
  const heldout = receipt.heldout as Record<string, unknown> | undefined;
  if (!heldout) return [];
  const list =
    (heldout.examples as HeldoutExample[] | undefined) ||
    (heldout.samples as HeldoutExample[] | undefined) ||
    (heldout.generations as HeldoutExample[] | undefined) ||
    [];
  return Array.isArray(list) ? list : [];
}

export function ResultsView({
  client,
  job,
  onAskBoth,
  onGoChat,
  onGoExport,
  onTrainAgain,
}: ResultsViewProps) {
  const [docs, setDocs] = useState<JobDocuments | null>(null);
  const [explain, setExplain] = useState<ExplainResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!job) {
      setDocs(null);
      setExplain(null);
      return;
    }
    let active = true;
    setLoading(true);
    setError(null);
    Promise.all([client.jobDocuments(job.id), client.jobExplain(job.id)])
      .then(([d, e]) => {
        if (!active) return;
        setDocs(d);
        setExplain(e);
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
  }, [client, job?.id, job?.status]);

  if (!job) {
    return (
      <div className="workspace-page">
        <div className="empty-state">
          <h2>No results yet</h2>
          <p className="muted">Complete a training run to inspect its paired Verdict and examples.</p>
        </div>
      </div>
    );
  }

  const receipt = docs?.receipt || null;
  const heldout = (receipt?.heldout as Record<string, unknown> | undefined) || null;
  const shipGate = (receipt?.ship_gate as Record<string, unknown> | undefined) || null;
  const genSanity = (heldout?.generation_sanity as Record<string, unknown> | undefined) || null;
  const integrityProblems = (receipt?.integrity_problems as string[] | undefined) || [];
  const examples = extractExamples(receipt);

  const outcomeKey = job.outcome || (heldout?.outcome as string | undefined) || "";
  const outcomeMeta = OUTCOME_META[outcomeKey] || {
    label: job.exit_code === 0 ? "Run completed" : "Run ended without a verdict",
    short: job.exit_code === 0 ? "Complete" : "Stopped",
    tone: job.exit_code === 0 ? "neutral" : "bad",
  };

  const hasGenWarning = Boolean(
    genSanity?.generation_warning ||
      genSanity?.repetition_loops ||
      heldout?.generation_warning,
  );
  const effectiveTone =
    integrityProblems.length > 0 || hasGenWarning
      ? "warn"
      : outcomeMeta.tone;

  const plainLines =
    ((explain?.document?.plain as string[] | undefined) || explain?.lines || []).filter(Boolean);

  return (
    <div className="workspace-page">
      <div className="page-header">
        <div>
          <h1 className="page-title">Results & Verdict</h1>
          <p className="page-sub">
            Honest paired statistical fit, greedy generation checks, and side-by-side outputs.
          </p>
        </div>
        <div className="header-actions">
          <button type="button" className="btn btn-secondary" onClick={() => onTrainAgain(job)}>
            <IconPlay size={14} />
            Train Again
          </button>
          <button type="button" className="btn btn-secondary" onClick={onGoChat}>
            <IconChat size={14} />
            Chat & Compare
          </button>
          <button type="button" className="btn btn-primary" onClick={onGoExport}>
            <IconExport size={14} />
            Export Model
          </button>
        </div>
      </div>

      {loading && <div className="skeleton-box">Loading receipt and paired explanation...</div>}
      {error && <div className="banner banner-bad">{error}</div>}

      {docs?.refusal && (
        <div className="refusal-panel">
          <div className="refusal-head">
            <IconAlert size={17} />
            <strong>{describeRefusal(docs.refusal).title}</strong>
          </div>
          <p className="refusal-body">{describeRefusal(docs.refusal).body}</p>
        </div>
      )}

      {/* Verdict Banner */}
      <section className={`verdict-banner verdict-${effectiveTone}`}>
        <div className="verdict-main">
          <div className="verdict-title-row">
            {effectiveTone === "good" ? <IconCheck size={18} /> : <IconAlert size={18} />}
            <h2>{outcomeMeta.label}</h2>
          </div>
          <p className="muted">
            {shipGate?.blocks_export
              ? "Strict Ship-Gate blocked automatic export — you can still inspect and Compare Chat with the saved checkpoint."
              : "Advisory Ship-Gate: trained weights are saved and ready for instant Compare Chat or export."}
          </p>
        </div>
        {hasGenWarning && (
          <div className="banner banner-warn">
            Generation Warning: greedy samples showed missing EOS termination or repetition loops.
            Inspect outputs below before shipping.
          </div>
        )}
        {integrityProblems.length > 0 && (
          <div className="banner banner-bad">
            Integrity mismatch: {integrityProblems.join("; ")}
          </div>
        )}
      </section>

      {/* Separated Quantitative Axes: Statistical Fit vs Greedy Generation Sanity */}
      <div className="grid-2">
        <section className="panel">
          <h2>Statistical Fit (NLL / Task Score)</h2>
          <div className="kv-list">
            <div className="kv-row">
              <span className="muted">Outcome</span>
              <strong>{outcomeMeta.short}</strong>
            </div>
            <div className="kv-row">
              <span className="muted">Held-out items</span>
              <strong>{String(heldout?.n ?? heldout?.count ?? "—")}</strong>
            </div>
            <div className="kv-row">
              <span className="muted">Wins / Losses / Ties</span>
              <strong>
                {heldout?.wins !== undefined
                  ? `${String(heldout.wins)} / ${String(heldout.losses ?? 0)} / ${String(heldout.ties ?? 0)}`
                  : "—"}
              </strong>
            </div>
            <div className="kv-row">
              <span className="muted">Mean delta / p-value</span>
              <strong>
                {typeof heldout?.mean_delta === "number"
                  ? `${heldout.mean_delta >= 0 ? "+" : ""}${heldout.mean_delta.toFixed(4)}`
                  : "—"}
                {typeof heldout?.p_value === "number" ? ` (p=${heldout.p_value.toFixed(4)})` : ""}
              </strong>
            </div>
          </div>
        </section>

        <section className="panel">
          <h2>Greedy Generation Sanity</h2>
          <div className="kv-list">
            <div className="kv-row">
              <span className="muted">EOS termination rate</span>
              <strong>
                {typeof genSanity?.eos_rate === "number"
                  ? `${Math.round(genSanity.eos_rate * 100)}%`
                  : examples.length > 0
                    ? "Checked"
                    : "—"}
              </strong>
            </div>
            <div className="kv-row">
              <span className="muted">Repetition loop check</span>
              <strong>
                {hasGenWarning ? "Warning flagged" : examples.length > 0 ? "Clean" : "—"}
              </strong>
            </div>
            <div className="kv-row">
              <span className="muted">Ship-Gate mode</span>
              <strong>{shipGate?.blocks_export ? "Strict (blocked)" : "Advisory (saved)"}</strong>
            </div>
            <div className="kv-row">
              <span className="muted">Evidence integrity</span>
              <strong>
                {integrityProblems.length === 0 ? "Verified" : `${integrityProblems.length} issue(s)`}
              </strong>
            </div>
          </div>
        </section>
      </div>

      {/* Side-by-Side Before / After Examples with Ask Both */}
      <section className="panel">
        <div className="panel-head">
          <h2>Side-by-Side Before / After Greedy Examples</h2>
          <span className="muted">{examples.length} examples</span>
        </div>
        {examples.length === 0 ? (
          <p className="muted">
            No held-out greedy generations were saved for this run. Use Chat & Compare to test
            prompts side by side directly.
          </p>
        ) : (
          <div className="stack-md">
            {examples.slice(0, 10).map((ex, idx) => {
              const prompt = ex.prompt || ex.question || `Example ${idx + 1}`;
              const before = ex.before || ex.original || ex.baseline || "—";
              const after = ex.after || ex.trained || "—";
              return (
                <div key={idx} className="example-compare">
                  <div className="row-between">
                    <strong className="example-prompt">{prompt}</strong>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => onAskBoth(prompt)}
                    >
                      Ask Both
                    </button>
                  </div>
                  <div className="compare-cols">
                    <div className="compare-box">
                      <span className="compare-label">Original Base</span>
                      <p>{before}</p>
                    </div>
                    <div className="compare-box compare-box-trained">
                      <span className="compare-label">Trained Model</span>
                      <p>{after}</p>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </section>

      {/* Plain-English Explanation */}
      {plainLines.length > 0 && (
        <section className="panel">
          <h2>Run Summary</h2>
          <div className="stack-sm">
            {plainLines.slice(0, 14).map((line, i) => (
              <p key={i} className="prose-line">
                {line}
              </p>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
