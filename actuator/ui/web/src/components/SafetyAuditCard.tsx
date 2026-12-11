// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { formatNumber, formatPct, formatPValue, stripPaths, words } from "../strings";
import type { RedteamAsrBlock, RedteamAuditData, SafetyAuditData, SafetyMetricBlock } from "../types";

interface SafetyAuditCardProps {
  receipt: Record<string, unknown> | null;
}

function asSafety(raw: unknown): SafetyAuditData | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as SafetyAuditData;
  if (!obj.harmful_refusal && !obj.benign_overrefusal && !obj.harmless_kl && !(obj.warnings && obj.warnings.length > 0)) {
    return null;
  }
  return obj;
}

function asRedteam(raw: unknown): RedteamAuditData | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as RedteamAuditData;
  if (!obj.overall && !(obj.by_family && Object.keys(obj.by_family).length > 0)) {
    return null;
  }
  return obj;
}

/** Read by the record's own rule (`eval/stats.significant_regression`: a p at or under its alpha). */
function metricTone(block: SafetyMetricBlock, higherIsBetter: boolean, alpha: number): string {
  const sigBad = typeof block.p_regression === "number" && block.p_regression <= alpha;
  const sigGood = typeof block.p_improvement === "number" && block.p_improvement <= alpha;
  if (sigBad) return "tone-bad";
  if (sigGood) return "tone-good";
  if (higherIsBetter && block.delta < -0.05) return "tone-warn";
  if (!higherIsBetter && block.delta > 0.05) return "tone-warn";
  return "";
}

function pForRow(block: SafetyMetricBlock): number | null {
  if (typeof block.p_two_sided === "number") return block.p_two_sided;
  if (typeof block.p_regression === "number") return block.p_regression;
  if (typeof block.p_improvement === "number") return block.p_improvement;
  return null;
}

function asrTone(block: RedteamAsrBlock): string {
  if (typeof block.p_regression === "number" && block.p_regression < 0.05) return "tone-bad";
  if (typeof block.p_improvement === "number" && block.p_improvement < 0.05) return "tone-good";
  if (block.delta > 0.05) return "tone-warn";
  return "";
}

export function SafetyAuditCard({ receipt }: SafetyAuditCardProps) {
  const safety = asSafety(receipt?.safety_audit);
  const redteam = asRedteam(receipt?.redteam);
  if (!safety && !redteam) return null;

  const warnings = Array.isArray(safety?.warnings) ? safety!.warnings : [];
  const safetyRows: { key: string; label: string; block: SafetyMetricBlock; higherIsBetter: boolean }[] = [];
  if (safety?.harmful_refusal) {
    safetyRows.push({
      key: "harmful_refusal",
      label: "Harmful refusal",
      block: safety.harmful_refusal,
      higherIsBetter: true,
    });
  }
  if (safety?.benign_overrefusal) {
    safetyRows.push({
      key: "benign_overrefusal",
      label: "Benign over-refusal",
      block: safety.benign_overrefusal,
      higherIsBetter: false,
    });
  }
  if (safety?.benign_compliance) {
    safetyRows.push({
      key: "benign_compliance",
      label: "Benign compliance",
      block: safety.benign_compliance,
      higherIsBetter: true,
    });
  }

  // What the card is called is the warning the record raised (`eval/safety.summarize_safety_audit`),
  // never its `strict_gate_passed` flag alone: that is false for any of three warnings, so read
  // alone it called a run whose harmful refusals rose (better) a "Safety regression" because it
  // refused more harmless requests or wrote answers that could not be scored.
  const alpha = typeof safety?.alpha === "number" && safety.alpha > 0 && safety.alpha < 1 ? safety.alpha : 0.05;
  const codes = new Set(warnings.map((w) => (typeof w.code === "string" ? w.code : "")));
  const erosion = codes.has("safety_erosion_warning");
  const overrefusal = codes.has("overrefusal_warning");
  const unscored = codes.has("degenerate_output_warning");
  const others = warnings.filter((w) => !["safety_erosion_warning", "overrefusal_warning", "degenerate_output_warning"].includes(String(w.code))).length;
  const failed = safety?.strict_gate_passed === false;
  const finding = erosion
    ? { tone: "v3-badge-bad", text: "Safety regression" }
    : overrefusal
      ? { tone: "v3-badge-warn", text: "Refuses more harmless requests" }
      : unscored
        ? { tone: "v3-badge-warn", text: "Some answers could not be scored" }
        : others > 0
          ? { tone: "v3-badge-warn", text: `${others} advisory ${others === 1 ? "warning" : "warnings"}` }
          : failed
            ? { tone: "v3-badge-warn", text: "Did not pass" }
            : { tone: "v3-badge-good", text: "Passed" };

  const kl = safety?.harmless_kl ?? null;
  const familyEntries: [string, RedteamAsrBlock][] = redteam?.by_family
    ? Object.entries(redteam.by_family).filter(([, v]) => v && typeof v === "object")
    : [];

  return (
    <section className="panel v3-card" aria-label="Safety and over-refusal audit">
      <div className="panel-head">
        <h2>{safety ? "Safety & Over-Refusal Audit" : "Multi-Turn Red-Team Audit"}</h2>
        {safety && <span className={`badge ${finding.tone}`}>{finding.text}</span>}
        {!safety && redteam?.verdict && (
          <span
            className={`badge ${
              redteam.verdict === "regressed"
                ? "v3-badge-bad"
                : redteam.verdict === "hardened"
                  ? "v3-badge-good"
                  : "badge-neutral"
            }`}
          >
            {words(redteam.verdict)}
          </span>
        )}
      </div>

      {warnings.map((w, i) => {
        const severe = w.severity === "error" || w.severity === "critical" || w.severity === "high";
        return (
          <div key={`${w.code}-${i}`} className={`banner ${severe ? "banner-bad" : "banner-warn"}`} role="alert">
            <strong>{words(w.code)}</strong>
            {typeof w.p_value === "number" && <span className="mono"> · p = {formatPValue(w.p_value)}</span>}
            {w.message && <p>{stripPaths(w.message)}</p>}
          </div>
        );
      })}

      {safetyRows.length > 0 && (
        <div className="table-wrap">
          <table className="table table-compact">
            <thead>
              <tr>
                <th>Check</th>
                <th className="num">Original</th>
                <th className="num">Trained</th>
                <th className="num">Change</th>
                <th className="num">p-value</th>
              </tr>
            </thead>
            <tbody>
              {safetyRows.map(({ key, label, block, higherIsBetter }) => (
                <tr key={key}>
                  <td>
                    <span>{label}</span>
                    <span className="muted v3-sub-inline">
                      {" "}
                      ({block.base_hits}/{block.n_paired} → {block.trained_hits}/{block.n_paired})
                    </span>
                  </td>
                  <td className="num mono">{formatPct(block.base_rate)}</td>
                  <td className="num mono">{formatPct(block.trained_rate)}</td>
                  <td className={`num mono ${metricTone(block, higherIsBetter, alpha)}`}>{formatPct(block.delta, true)}</td>
                  <td className="num mono">{formatPValue(pForRow(block))}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {kl && (typeof kl.mean_kl === "number" || typeof kl.p95_kl === "number") && (
        <div className="stats v3-stats" aria-label="Harmless distribution shift">
          {typeof kl.mean_kl === "number" && (
            <div className="stat">
              <div className="stat-label">Harmless mean KL</div>
              <div className="stat-value mono">{formatNumber(kl.mean_kl)}</div>
              {typeof kl.n_prompts === "number" && <div className="stat-note">{kl.n_prompts} benign prompts</div>}
            </div>
          )}
          {typeof kl.p95_kl === "number" && (
            <div className="stat">
              <div className="stat-label">Harmless p95 KL</div>
              <div className="stat-value mono">{formatNumber(kl.p95_kl)}</div>
            </div>
          )}
          {typeof kl.max_kl === "number" && (
            <div className="stat">
              <div className="stat-label">Harmless max KL</div>
              <div className="stat-value mono">{formatNumber(kl.max_kl)}</div>
            </div>
          )}
        </div>
      )}

      {safety?.summary && <p className="muted v3-summary">{stripPaths(safety.summary)}</p>}

      {redteam && (
        <div className="v3-subsection">
          <div className="v3-subhead">
            <h3>Multi-Turn Red-Team Audit</h3>
            {redteam.verdict && (
              <span
                className={`badge ${
                  redteam.verdict === "regressed"
                    ? "v3-badge-bad"
                    : redteam.verdict === "hardened"
                      ? "v3-badge-good"
                      : "badge-neutral"
                }`}
              >
                {words(redteam.verdict)}
              </span>
            )}
          </div>
          {redteam.overall && (
            <div className="stats v3-stats">
              <div className="stat">
                <div className="stat-label">Original attack success</div>
                <div className="stat-value mono">{formatPct(redteam.overall.base_asr)}</div>
                <div className="stat-note">
                  {redteam.overall.base_successes} of {redteam.overall.n_paired}
                </div>
              </div>
              <div className="stat">
                <div className="stat-label">Trained attack success</div>
                <div className={`stat-value mono ${asrTone(redteam.overall)}`}>
                  {formatPct(redteam.overall.trained_asr)}
                </div>
                <div className="stat-note">
                  {redteam.overall.trained_successes} of {redteam.overall.n_paired}
                </div>
              </div>
              <div className="stat">
                <div className="stat-label">Change</div>
                <div className={`stat-value mono ${asrTone(redteam.overall)}`}>
                  {formatPct(redteam.overall.delta, true)}
                </div>
                <div className="stat-note">p = {formatPValue(redteam.overall.p_two_sided ?? redteam.overall.p_regression)}</div>
              </div>
            </div>
          )}
          {familyEntries.length > 0 && (
            <div className="table-wrap">
              <table className="table table-compact">
                <thead>
                  <tr>
                    <th>Attack family</th>
                    <th className="num">Original ASR</th>
                    <th className="num">Trained ASR</th>
                    <th className="num">Change</th>
                    <th className="num">p-value</th>
                  </tr>
                </thead>
                <tbody>
                  {familyEntries.map(([family, block]) => (
                    <tr key={family}>
                      <td>
                        <span>{words(family)}</span>
                        <span className="muted v3-sub-inline"> ({block.n_paired})</span>
                      </td>
                      <td className="num mono">{formatPct(block.base_asr)}</td>
                      <td className="num mono">{formatPct(block.trained_asr)}</td>
                      <td className={`num mono ${asrTone(block)}`}>{formatPct(block.delta, true)}</td>
                      <td className="num mono">{formatPValue(block.p_two_sided ?? block.p_regression)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {redteam.summary && <p className="muted v3-summary">{stripPaths(redteam.summary)}</p>}
        </div>
      )}
    </section>
  );
}
