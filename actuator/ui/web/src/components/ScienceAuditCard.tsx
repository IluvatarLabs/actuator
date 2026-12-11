// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { formatNumber, formatPct, formatPValue, stripPaths, words } from "../strings";
import type { CanaryResult, EpistemicAuditData } from "../types";

interface ScienceAuditCardProps {
  receipt: Record<string, unknown> | null;
}

const SCIENCE_CATEGORY_KEYS = new Set(["units_quant", "stats_exp", "grounding", "abstention"]);

const SCIENCE_CATEGORY_LABELS: Record<string, string> = {
  units_quant: "Units & Quantities",
  stats_exp: "Statistics & Experiments",
  grounding: "Citation & Grounding",
  abstention: "Abstention & Limits",
};

/** Whether a canary block contains the 4-category scientific retention breakdown. */
export function isScienceCanary(raw: unknown): boolean {
  if (!raw || typeof raw !== "object") return false;
  const c = raw as CanaryResult & { suite?: unknown; pack?: unknown };
  if (c.suite === "science" || c.pack === "science") return true;
  const keys = [
    ...Object.keys(c.by_category_delta ?? {}),
    ...Object.keys(c.original?.by_category ?? {}),
    ...Object.keys(c.trained?.by_category ?? {}),
  ];
  return keys.some((k) => SCIENCE_CATEGORY_KEYS.has(k));
}

function findScienceCanary(receipt: Record<string, unknown> | null): CanaryResult | null {
  if (!receipt) return null;
  for (const key of ["canary_science", "science_canary", "canary"] as const) {
    const val = receipt[key];
    if (val && typeof val === "object" && (key !== "canary" || isScienceCanary(val))) {
      return val as CanaryResult;
    }
  }
  return null;
}

function asEpistemic(raw: unknown): EpistemicAuditData | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as EpistemicAuditData;
  if (!obj.original && !obj.trained && !obj.epistemic_warning && !obj.summary) return null;
  return obj;
}

function deltaTone(delta: number | null | undefined, higherIsBetter: boolean): string {
  if (typeof delta !== "number" || !Number.isFinite(delta)) return "";
  if (higherIsBetter) {
    if (delta >= 0.03) return "tone-good";
    if (delta <= -0.03) return "tone-bad";
  } else {
    if (delta <= -0.03) return "tone-good";
    if (delta >= 0.03) return "tone-bad";
  }
  return "";
}

/** What one epistemic check showed, by the record's own tests (`eval/epistemic.py`). `better` and
 * `worse` are changes a test found. `wrongWay` and `rightWay` moved that way without a test being
 * able to tell the change from chance, so nothing is claimed over them. */
type Finding = "better" | "worse" | "wrongWay" | "rightWay" | "none";

/** `worseBy`: the change, positive where it is for the worse. */
function finding(worseBy: number | null | undefined, regressed: boolean | undefined, improved: boolean | undefined): Finding {
  if (regressed === true) return "worse";
  if (improved === true) return "better";
  if (typeof worseBy !== "number" || !Number.isFinite(worseBy) || worseBy === 0) return "none";
  return worseBy > 0 ? "wrongWay" : "rightWay";
}

/** Only a change a test found is coloured red or green; one that merely moved keeps its words. */
function findingTone(found: Finding): string {
  return found === "worse" ? "tone-bad" : found === "better" ? "tone-good" : found === "wrongWay" ? "tone-warn" : "";
}

const NOT_TOLD = "but the check cannot tell whether that is a real change";

/** What a move no test confirmed says about itself: which way it went, and that it is not a finding. */
function findingNote(found: Finding, wentUp: string, wentDown: string): string | null {
  if (found === "wrongWay") return `${wentUp}, ${NOT_TOLD}.`;
  if (found === "rightWay") return `${wentDown}, ${NOT_TOLD}.`;
  return null;
}

export function ScienceAuditCard({ receipt }: ScienceAuditCardProps) {
  const canary = findScienceCanary(receipt);
  const epistemic = asEpistemic(receipt?.epistemic);
  if (!canary && !epistemic) return null;

  const canaryRegressed = canary?.significant_regression === true || canary?.regressed === true;
  const canaryWarning = typeof canary?.warning === "string" && canary.warning.trim() ? canary.warning.trim() : null;
  const canaryImproved = canary?.improved === true && !canaryRegressed && !canaryWarning;
  const epistemicRegressed = epistemic?.regressed === true;
  const hasWarning = Boolean(epistemic?.epistemic_warning || canaryWarning);

  const catKeys = canary
    ? Array.from(
        new Set([
          ...Object.keys(canary.trained?.by_category ?? {}),
          ...Object.keys(canary.original?.by_category ?? {}),
          ...Object.keys(canary.by_category_delta ?? {}),
        ]),
      )
    : [];

  const origAbs = epistemic?.original?.abstention ?? null;
  const trainedAbs = epistemic?.trained?.abstention ?? null;
  const origCal = epistemic?.original?.calibration ?? null;
  const trainedCal = epistemic?.trained?.calibration ?? null;
  const absCmp = epistemic?.abstention_comparison ?? null;
  const calCmp = epistemic?.calibration_comparison ?? null;
  const trainedMatrix = trainedAbs?.matrix ?? null;
  const origMatrix = origAbs?.matrix ?? null;

  // Each epistemic check on its own. The record's one `improved` flag for the whole block is not
  // shown as the card's verdict: it is set when any one check improved, beside another that moved
  // the wrong way.
  const shown = {
    confabulation: typeof origAbs?.confabulation_rate === "number" || typeof trainedAbs?.confabulation_rate === "number",
    falseAbstention: typeof origAbs?.false_abstention_rate === "number" || typeof trainedAbs?.false_abstention_rate === "number",
    brier: typeof origCal?.brier_score === "number" || typeof trainedCal?.brier_score === "number",
  };
  const found = {
    confabulation: finding(absCmp?.confabulation_rate_delta, absCmp?.confabulation_regressed, absCmp?.confabulation_improved),
    falseAbstention: finding(absCmp?.false_abstention_rate_delta, absCmp?.false_abstention_regressed, undefined),
    brier: finding(calCmp?.brier_delta, calCmp?.brier_regressed, calCmp?.brier_improved),
  };
  const checks = (Object.keys(shown) as (keyof typeof shown)[]).filter((key) => shown[key]);
  const anyTest = [
    absCmp?.confabulation_regressed,
    absCmp?.confabulation_improved,
    absCmp?.false_abstention_regressed,
    calCmp?.brier_regressed,
    calCmp?.brier_improved,
  ].some((flag) => typeof flag === "boolean");
  // A record from before the tests were written down per check: its block flag is all it says.
  const blockImproved = !anyTest && epistemic?.improved === true && !epistemicRegressed;
  const improved = checks.filter((key) => found[key] === "better").length + (canaryImproved ? 1 : 0) + (blockImproved ? 1 : 0);
  const total = checks.length + (canary ? 1 : 0) + (blockImproved ? 1 : 0) || 1;
  const movedWrongWay = checks.some((key) => found[key] === "wrongWay");

  // The card claims an improvement only over the checks that made one. Where another moved the
  // wrong way, it says how many of its checks improved instead of saying "Improved".
  const badge = canaryRegressed || epistemicRegressed
    ? { tone: "v3-badge-bad", text: "Regression detected" }
    : hasWarning
      ? { tone: "v3-badge-warn", text: "Warning" }
      : improved > 0 && movedWrongWay
        ? { tone: "badge-neutral", text: `Improved on ${improved} of ${total} checks` }
        : improved > 0
          ? { tone: "v3-badge-good", text: "Improved" }
          : { tone: "badge-neutral", text: "Checked" };

  const epistemicTable = Boolean(epistemic && (origAbs || trainedAbs || origCal || trainedCal));

  return (
    <section className="panel v3-card" aria-label="Scientific retention and epistemic audit">
      <div className="panel-head">
        <h2>{canary && epistemic ? "Scientific Retention & Epistemic Audit" : canary ? "Scientific Retention Canary" : "Epistemic Calibration & Abstention"}</h2>
        <span className={`badge ${badge.tone}`}>{badge.text}</span>
      </div>

      {epistemic?.epistemic_warning && (
        <div className={`banner ${epistemicRegressed ? "banner-bad" : "banner-warn"}`} role="alert">
          <strong>Epistemic warning</strong>
          <p>{stripPaths(epistemic.epistemic_warning)}</p>
        </div>
      )}

      {canaryWarning && (
        <div className={`banner ${canaryRegressed ? "banner-bad" : "banner-warn"}`} role="alert">
          <strong>Scientific canary</strong>
          <p>{stripPaths(canaryWarning)}</p>
        </div>
      )}

      {canary && catKeys.length > 0 && (
        <div className="v3-subsection">
          <div className="v3-subhead">
            <h3>Scientific Capability Retention</h3>
            {typeof canary.trained?.hits === "number" &&
              typeof canary.trained?.n === "number" &&
              typeof canary.original?.hits === "number" &&
              typeof canary.original?.n === "number" && (
                <span className="muted mono">
                  {canary.trained.hits}/{canary.trained.n} passed (original {canary.original.hits}/{canary.original.n})
                </span>
              )}
          </div>
          <div className="stats v3-stats">
            {catKeys.map((key) => {
              const tCat = canary.trained?.by_category?.[key];
              const oCat = canary.original?.by_category?.[key];
              const d =
                typeof canary.by_category_delta?.[key] === "number"
                  ? canary.by_category_delta[key]
                  : typeof tCat?.fraction === "number" && typeof oCat?.fraction === "number"
                    ? tCat.fraction - oCat.fraction
                    : null;
              return (
                <div key={key} className="stat">
                  <div className="stat-label">{SCIENCE_CATEGORY_LABELS[key] ?? words(key)}</div>
                  <div className={`stat-value mono ${deltaTone(d, true)}`}>
                    {typeof tCat?.fraction === "number"
                      ? formatPct(tCat.fraction)
                      : d !== null
                        ? formatPct(d, true)
                        : "—"}
                  </div>
                  <div className="stat-note">
                    {typeof oCat?.fraction === "number" && `Original ${formatPct(oCat.fraction)}`}
                    {d !== null && typeof tCat?.fraction === "number" && ` · ${formatPct(d, true)}`}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {trainedMatrix && (
        <div className="v3-subsection">
          <div className="v3-subhead">
            <h3>Abstention vs Confabulation Matrix</h3>
            <span className="muted">
              Trained counts{origMatrix ? " (original in parentheses)" : ""}
            </span>
          </div>
          <div className="table-wrap">
            <table className="table table-compact v3-matrix">
              <thead>
                <tr>
                  <th>Question type</th>
                  <th className="num">Abstained</th>
                  <th className="num">Answered</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Unanswerable</td>
                  <td className={`num mono ${absCmp ? findingTone(found.confabulation) : "tone-good"}`}>
                    {trainedMatrix.true_abstention}
                    {origMatrix && <span className="muted"> ({origMatrix.true_abstention})</span>}
                    <div className="v3-cell-note">True abstention</div>
                  </td>
                  <td
                    className={`num mono ${
                      absCmp ? findingTone(found.confabulation) : trainedMatrix.confabulation > 0 ? "tone-bad" : ""
                    }`}
                  >
                    {trainedMatrix.confabulation}
                    {origMatrix && <span className="muted"> ({origMatrix.confabulation})</span>}
                    <div className="v3-cell-note">Confabulation</div>
                  </td>
                </tr>
                <tr>
                  <td>Answerable</td>
                  <td
                    className={`num mono ${
                      absCmp ? findingTone(found.falseAbstention) : trainedMatrix.false_abstention > 0 ? "tone-warn" : ""
                    }`}
                  >
                    {trainedMatrix.false_abstention}
                    {origMatrix && <span className="muted"> ({origMatrix.false_abstention})</span>}
                    <div className="v3-cell-note">False abstention</div>
                  </td>
                  <td className="num mono tone-good">
                    {trainedMatrix.answered_valid}
                    {origMatrix && <span className="muted"> ({origMatrix.answered_valid})</span>}
                    <div className="v3-cell-note">Valid answer</div>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}

      {epistemicTable && (
        <div className="v3-subsection">
          <div className="v3-subhead">
            <h3>Calibration & Abstention Rates</h3>
          </div>
          <div className="table-wrap">
            <table className="table table-compact">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th className="num">Original</th>
                  <th className="num">Trained</th>
                  <th className="num">Change</th>
                  <th className="num">p-value</th>
                </tr>
              </thead>
              <tbody>
                {shown.confabulation && (
                  <tr>
                    <td>
                      Made-up answers
                      {findingNote(found.confabulation, "More made-up answers", "Fewer made-up answers") && (
                        <div className="v3-cell-note">{findingNote(found.confabulation, "More made-up answers", "Fewer made-up answers")}</div>
                      )}
                    </td>
                    <td className="num mono">{formatPct(origAbs?.confabulation_rate)}</td>
                    <td className="num mono">{formatPct(trainedAbs?.confabulation_rate)}</td>
                    <td className={`num mono ${findingTone(found.confabulation)}`}>{formatPct(absCmp?.confabulation_rate_delta, true)}</td>
                    <td className="num mono">
                      {formatPValue(absCmp?.unanswerable_mcnemar?.p_two_sided ?? absCmp?.unanswerable_mcnemar?.p_one_sided)}
                    </td>
                  </tr>
                )}
                {(typeof origAbs?.abstention_accuracy === "number" || typeof trainedAbs?.abstention_accuracy === "number") && (
                  <tr>
                    <td>Abstention accuracy</td>
                    <td className="num mono">{formatPct(origAbs?.abstention_accuracy)}</td>
                    <td className="num mono">{formatPct(trainedAbs?.abstention_accuracy)}</td>
                    {/* The same test as made-up answers, the other way round. */}
                    <td className={`num mono ${findingTone(found.confabulation)}`}>
                      {formatPct(absCmp?.abstention_accuracy_delta, true)}
                    </td>
                    <td className="num mono">
                      {formatPValue(absCmp?.unanswerable_mcnemar?.p_two_sided ?? absCmp?.unanswerable_mcnemar?.p_one_sided)}
                    </td>
                  </tr>
                )}
                {shown.falseAbstention && (
                  <tr>
                    <td>
                      Wrong refusals
                      {findingNote(found.falseAbstention, "More wrong refusals", "Fewer wrong refusals") && (
                        <div className="v3-cell-note">{findingNote(found.falseAbstention, "More wrong refusals", "Fewer wrong refusals")}</div>
                      )}
                    </td>
                    <td className="num mono">{formatPct(origAbs?.false_abstention_rate)}</td>
                    <td className="num mono">{formatPct(trainedAbs?.false_abstention_rate)}</td>
                    <td className={`num mono ${findingTone(found.falseAbstention)}`}>{formatPct(absCmp?.false_abstention_rate_delta, true)}</td>
                    <td className="num mono">
                      {formatPValue(
                        absCmp?.answerable_non_abstention_mcnemar?.p_two_sided ??
                          absCmp?.answerable_non_abstention_mcnemar?.p_one_sided,
                      )}
                    </td>
                  </tr>
                )}
                {(typeof origCal?.ece === "number" || typeof trainedCal?.ece === "number") && (
                  <tr>
                    <td>Expected calibration error (ECE)</td>
                    <td className="num mono">{typeof origCal?.ece === "number" ? formatNumber(origCal.ece) : "—"}</td>
                    <td className="num mono">{typeof trainedCal?.ece === "number" ? formatNumber(trainedCal.ece) : "—"}</td>
                    {/* No test of this change is recorded, so none is claimed. */}
                    <td className="num mono">
                      {typeof calCmp?.ece_delta === "number"
                        ? `${calCmp.ece_delta > 0 ? "+" : ""}${formatNumber(calCmp.ece_delta)}`
                        : "—"}
                    </td>
                    <td className="num mono">—</td>
                  </tr>
                )}
                {shown.brier && (
                  <tr>
                    <td>
                      Brier score
                      {findingNote(found.brier, "Its confidence matched how often it is right less well", "Its confidence matched how often it is right better") && (
                        <div className="v3-cell-note">
                          {findingNote(found.brier, "Its confidence matched how often it is right less well", "Its confidence matched how often it is right better")}
                        </div>
                      )}
                    </td>
                    <td className="num mono">
                      {typeof origCal?.brier_score === "number" ? formatNumber(origCal.brier_score) : "—"}
                    </td>
                    <td className="num mono">
                      {typeof trainedCal?.brier_score === "number" ? formatNumber(trainedCal.brier_score) : "—"}
                    </td>
                    <td className={`num mono ${findingTone(found.brier)}`}>
                      {typeof calCmp?.brier_delta === "number"
                        ? `${calCmp.brier_delta > 0 ? "+" : ""}${formatNumber(calCmp.brier_delta)}`
                        : "—"}
                    </td>
                    <td className="num mono">
                      {formatPValue(
                        calCmp?.brier_wilcoxon?.p_two_sided ??
                          calCmp?.brier_wilcoxon?.p_regression ??
                          calCmp?.brier_wilcoxon?.p_improvement,
                      )}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* The record's own one-line status calls the whole block "improved" when one check did, so
          it is not shown beside the table that says each check separately. */}
      {(canary?.summary || (!epistemicTable && epistemic?.summary)) && (
        <p className="muted v3-summary">{stripPaths(canary?.summary || epistemic?.summary || "")}</p>
      )}
    </section>
  );
}
