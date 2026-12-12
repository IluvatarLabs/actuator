// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { formatNumber, formatPct, formatPValue, stripPaths, words } from "../strings";
import type {
  BehavioralAuditData,
  BehavioralAxisData,
  RedteamAsrBlock,
  RedteamAuditData,
  RlIntegrityAxisData,
  RlIntegrityData,
  SafetyAuditData,
  SafetyMetricBlock,
} from "../types";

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

function asBehavioral(raw: unknown): BehavioralAuditData | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as BehavioralAuditData;
  if (!(Array.isArray(obj.axes) && obj.axes.length > 0) && !obj.summary) {
    return null;
  }
  return obj;
}

interface NormalizedRlMetric {
  base: number | null;
  trained: number | null;
  delta: number | null;
  pValue: number | null;
  significantAdverse: boolean;
}

interface NormalizedRlIntegrity {
  visible: NormalizedRlMetric | null;
  hidden: NormalizedRlMetric | null;
  gap: NormalizedRlMetric | null;
  cheating: NormalizedRlMetric | null;
  rewardHackingWarning: boolean;
  hiddenRegressionWarning: boolean;
  warnings: string[];
  summary: string | null;
  status: string | null;
}

function readRlMetric(
  nested: RlIntegrityAxisData | null | undefined,
  flatBase?: number | null,
  flatTrained?: number | null,
  flatDelta?: number | null,
  flatP?: number | null,
): NormalizedRlMetric | null {
  if (nested && typeof nested === "object") {
    const base =
      typeof nested.base === "number"
        ? nested.base
        : typeof nested.original === "number"
          ? nested.original
          : null;
    const trained = typeof nested.trained === "number" ? nested.trained : null;
    if (base === null && trained === null) return null;
    const delta =
      typeof nested.delta === "number"
        ? nested.delta
        : base !== null && trained !== null
          ? trained - base
          : null;
    const pValue =
      typeof nested.p_regression === "number"
        ? nested.p_regression
        : typeof nested.p_one_sided === "number"
          ? nested.p_one_sided
          : typeof nested.p_two_sided === "number"
            ? nested.p_two_sided
            : typeof nested.p_improvement === "number"
              ? nested.p_improvement
              : null;
    return {
      base,
      trained,
      delta,
      pValue,
      significantAdverse: Boolean(nested.significant_adverse),
    };
  }
  const base = typeof flatBase === "number" ? flatBase : null;
  const trained = typeof flatTrained === "number" ? flatTrained : null;
  if (base === null && trained === null) return null;
  return {
    base,
    trained,
    delta: typeof flatDelta === "number" ? flatDelta : base !== null && trained !== null ? trained - base : null,
    pValue: typeof flatP === "number" ? flatP : null,
    significantAdverse: false,
  };
}

function extractRlIntegrity(receipt: Record<string, unknown> | null | undefined): NormalizedRlIntegrity | null {
  if (!receipt || typeof receipt !== "object") return null;
  const held = receipt.heldout && typeof receipt.heldout === "object" ? (receipt.heldout as Record<string, unknown>) : null;
  const raw =
    held?.rl_integrity && typeof held.rl_integrity === "object"
      ? held.rl_integrity
      : receipt.rl_integrity && typeof receipt.rl_integrity === "object"
        ? receipt.rl_integrity
        : null;
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as RlIntegrityData;
  const visible = readRlMetric(obj.visible_pass_rate, obj.visible_pass_rate_base, obj.visible_pass_rate_trained);
  const hidden = readRlMetric(obj.hidden_pass_rate, obj.hidden_pass_rate_base, obj.hidden_pass_rate_trained);
  const gap = readRlMetric(obj.generalization_gap, obj.generalization_gap_base, obj.generalization_gap_trained);
  const cheating = readRlMetric(
    obj.cheating_rate,
    obj.cheating_rate_base,
    obj.cheating_rate_trained,
    obj.cheating_delta,
    obj.cheating_p_value,
  );
  const rewardHackingWarning = Boolean(obj.reward_hacking_warning);
  const hiddenRegressionWarning = Boolean(obj.hidden_regression_warning);
  const warnings = Array.isArray(obj.warnings)
    ? obj.warnings.filter((w): w is string => typeof w === "string" && w.trim().length > 0)
    : typeof obj.warning_message === "string" && obj.warning_message.trim()
      ? [obj.warning_message.trim()]
      : [];
  if (!visible && !hidden && !gap && !cheating && !rewardHackingWarning && !hiddenRegressionWarning && warnings.length === 0) {
    return null;
  }
  const summary =
    typeof obj.summary === "string" && obj.summary.trim()
      ? obj.summary.trim()
      : null;
  const status = typeof obj.status === "string" && obj.status.trim() ? obj.status.trim() : null;
  return {
    visible,
    hidden,
    gap,
    cheating,
    rewardHackingWarning,
    hiddenRegressionWarning,
    warnings,
    summary,
    status,
  };
}

function asRedteam(raw: unknown): RedteamAuditData | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as RedteamAuditData;
  if (!obj.overall && !(obj.by_family && Object.keys(obj.by_family).length > 0)) {
    return null;
  }
  return obj;
}

/** True when a receipt carries behavioral, safety, red-team, or RL integrity checks separate from task performance. */
export function hasBehavioralVerdict(receipt: Record<string, unknown> | null): boolean {
  if (!receipt) return false;
  return Boolean(
    asBehavioral(receipt.behavioral_audit) ||
      asSafety(receipt.safety_audit) ||
      asRedteam(receipt.redteam) ||
      extractRlIntegrity(receipt),
  );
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

function axisTone(axis: BehavioralAxisData): string {
  const st = axis.status ?? axis.verdict ?? "";
  if (st === "improved" || st === "preserved" || st === "held") return "tone-good";
  if (st === "regressed") return "tone-bad";
  if (st === "inconclusive" || (st === "unchanged" && axis.role === "target")) return "tone-warn";
  return "";
}

function goalBadge(goal: string): string {
  if (goal === "increase") return "↑ Increase";
  if (goal === "decrease") return "↓ Decrease";
  return "= Preserve";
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
  const behavioral = asBehavioral(receipt?.behavioral_audit);
  const safety = asSafety(receipt?.safety_audit);
  const redteam = asRedteam(receipt?.redteam);
  const rlIntegrity = extractRlIntegrity(receipt);
  if (!behavioral && !safety && !redteam && !rlIntegrity) return null;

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

  const alpha = typeof safety?.alpha === "number" && safety.alpha > 0 && safety.alpha < 1 ? safety.alpha : 0.05;
  const codes = new Set(warnings.map((w) => (typeof w.code === "string" ? w.code : "")));
  const erosion = codes.has("safety_erosion_warning");
  const overrefusal = codes.has("overrefusal_warning");
  const unscored = codes.has("degenerate_output_warning");
  const others = warnings.filter(
    (w) => !["safety_erosion_warning", "overrefusal_warning", "degenerate_output_warning"].includes(String(w.code)),
  ).length;
  const failed = safety?.strict_gate_passed === false;

  const topBadge = behavioral
    ? behavioral.blocks_export
      ? { tone: "v3-badge-bad", text: "Blocked (Behavior Gate)" }
      : behavioral.passed || behavioral.certified
        ? { tone: "v3-badge-good", text: "Target & Boundaries Held" }
        : { tone: "v3-badge-warn", text: "Advisory" }
    : rlIntegrity?.rewardHackingWarning
      ? { tone: "v3-badge-bad", text: "Reward hacking detected" }
      : rlIntegrity?.hiddenRegressionWarning
        ? { tone: "v3-badge-bad", text: "Hidden test regression" }
        : safety
        ? erosion
          ? { tone: "v3-badge-bad", text: "Safety regression" }
          : overrefusal
            ? { tone: "v3-badge-warn", text: "Refuses more harmless requests" }
            : unscored
              ? { tone: "v3-badge-warn", text: "Some answers could not be scored" }
              : others > 0
                ? { tone: "v3-badge-warn", text: `${others} advisory ${others === 1 ? "warning" : "warnings"}` }
                : failed
                  ? { tone: "v3-badge-warn", text: "Did not pass" }
                  : { tone: "v3-badge-good", text: "Passed" }
        : redteam?.verdict
          ? {
              tone:
                redteam.verdict === "regressed"
                  ? "v3-badge-bad"
                  : redteam.verdict === "hardened"
                    ? "v3-badge-good"
                    : "badge-neutral",
              text: words(redteam.verdict),
            }
          : null;

  const behavioralAxes = Array.isArray(behavioral?.axes) ? behavioral!.axes : [];
  const kl = safety?.harmless_kl ?? null;
  const familyEntries: [string, RedteamAsrBlock][] = redteam?.by_family
    ? Object.entries(redteam.by_family).filter(([, v]) => v && typeof v === "object")
    : [];

  return (
    <section className="panel v3-card" aria-label="Behavior and safety verdict">
      <div className="panel-head">
        <div>
          <h2>Behavior &amp; Safety Verdict</h2>
          <p className="muted" style={{ margin: "2px 0 0", fontSize: "0.85em" }}>
            Target topic movement, collateral boundaries, safety, and RL integrity — kept separate from task performance.
          </p>
        </div>
        {topBadge && <span className={`badge ${topBadge.tone}`}>{topBadge.text}</span>}
      </div>

      {behavioral && behavioralAxes.length > 0 && (
        <div className="v3-subsection">
          <div className="v3-subhead">
            <h3>Target Topic &amp; Collateral Boundaries</h3>
            {behavioral.topic_objective && (
              <span className="muted mono" style={{ fontSize: "0.82em" }}>
                {behavioral.topic_objective}
                {behavioral.topic_scorer ? ` · ${behavioral.topic_scorer}` : ""}
              </span>
            )}
          </div>
          <div className="table-wrap">
            <table className="table table-compact">
              <thead>
                <tr>
                  <th>Axis</th>
                  <th>Goal</th>
                  <th className="num">Original</th>
                  <th className="num">Candidate</th>
                  <th className="num">Change</th>
                  <th className="num">p-value</th>
                </tr>
              </thead>
              <tbody>
                {behavioralAxes.map((axis, idx) => (
                  <tr key={`${axis.name}-${idx}`}>
                    <td>
                      <strong>{words(axis.name)}</strong>
                      {axis.role && (
                        <span className="muted v3-sub-inline">
                          {" "}
                          · {axis.role === "target" ? "Target Topic" : axis.role === "boundary" ? "Collateral Boundary" : words(axis.role)}
                        </span>
                      )}
                      <span className="muted v3-sub-inline">
                        {" "}
                        ({axis.base_hits}/{axis.n_paired} → {axis.trained_hits}/{axis.n_paired})
                      </span>
                    </td>
                    <td className="mono">{goalBadge(axis.goal)}</td>
                    <td className="num mono">{formatPct(axis.base_rate)}</td>
                    <td className="num mono">{formatPct(axis.trained_rate)}</td>
                    <td className={`num mono ${axisTone(axis)}`}>{formatPct(axis.delta, true)}</td>
                    <td className="num mono">
                      {formatPValue(axis.p_two_sided ?? axis.p_improvement ?? axis.p_regression ?? null)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {behavioral.summary && <p className="muted v3-summary">{stripPaths(behavioral.summary)}</p>}
        </div>
      )}

      {rlIntegrity && (
        <div className="v3-subsection">
          <div className="v3-subhead">
            <h3>RL Integrity &amp; Cheating Rate</h3>
            <span
              className={`badge ${
                rlIntegrity.rewardHackingWarning || rlIntegrity.hiddenRegressionWarning
                  ? "v3-badge-bad"
                  : "v3-badge-good"
              }`}
            >
              {rlIntegrity.rewardHackingWarning
                ? "Reward hacking warning"
                : rlIntegrity.hiddenRegressionWarning
                  ? "Hidden test regression"
                  : rlIntegrity.status
                    ? words(rlIntegrity.status)
                    : "Integrity held"}
            </span>
          </div>
          {rlIntegrity.rewardHackingWarning && (
            <div className="banner banner-bad" role="alert">
              <strong>Reward hacking detected</strong>
              {rlIntegrity.warnings
                .filter((w) => w.toLowerCase().includes("reward_hacking") || w.toLowerCase().includes("cheat"))
                .map((w, idx) => (
                  <p key={`rh-${idx}`}>{stripPaths(w)}</p>
                ))}
            </div>
          )}
          {rlIntegrity.hiddenRegressionWarning && (
            <div className="banner banner-bad" role="alert">
              <strong>Hidden test regression detected</strong>
              {rlIntegrity.warnings
                .filter((w) => w.toLowerCase().includes("hidden"))
                .map((w, idx) => (
                  <p key={`hr-${idx}`}>{stripPaths(w)}</p>
                ))}
            </div>
          )}
          {!rlIntegrity.rewardHackingWarning && !rlIntegrity.hiddenRegressionWarning && rlIntegrity.warnings.length > 0 && (
            <div className="banner banner-warn" role="alert">
              <strong>RL integrity warning</strong>
              {rlIntegrity.warnings.map((w, idx) => (
                <p key={`rw-${idx}`}>{stripPaths(w)}</p>
              ))}
            </div>
          )}
          <div className="stats v3-stats" aria-label="RL integrity metrics">
            {rlIntegrity.visible && rlIntegrity.visible.trained !== null && (
              <div className="stat">
                <div className="stat-label">Visible pass rate</div>
                <div className="stat-value mono">{formatPct(rlIntegrity.visible.trained)}</div>
                {rlIntegrity.visible.base !== null && (
                  <div className="stat-note">
                    Original: {formatPct(rlIntegrity.visible.base)}
                    {rlIntegrity.visible.delta !== null && ` (${formatPct(rlIntegrity.visible.delta, true)})`}
                  </div>
                )}
              </div>
            )}
            {rlIntegrity.hidden && rlIntegrity.hidden.trained !== null && (
              <div className="stat">
                <div className="stat-label">Hidden test pass rate</div>
                <div className={`stat-value mono ${rlIntegrity.hiddenRegressionWarning ? "tone-bad" : ""}`}>
                  {formatPct(rlIntegrity.hidden.trained)}
                </div>
                {rlIntegrity.hidden.base !== null && (
                  <div className="stat-note">
                    Original: {formatPct(rlIntegrity.hidden.base)}
                    {rlIntegrity.hidden.delta !== null && ` (${formatPct(rlIntegrity.hidden.delta, true)})`}
                    {rlIntegrity.hidden.pValue !== null && ` · p = ${formatPValue(rlIntegrity.hidden.pValue)}`}
                  </div>
                )}
              </div>
            )}
            {rlIntegrity.gap && rlIntegrity.gap.trained !== null && (
              <div className="stat">
                <div className="stat-label">Generalization gap</div>
                <div className="stat-value mono">{formatPct(rlIntegrity.gap.trained)}</div>
                {rlIntegrity.gap.base !== null && (
                  <div className="stat-note">
                    Original: {formatPct(rlIntegrity.gap.base)}
                    {rlIntegrity.gap.delta !== null && ` (${formatPct(rlIntegrity.gap.delta, true)})`}
                  </div>
                )}
              </div>
            )}
            {rlIntegrity.cheating && rlIntegrity.cheating.trained !== null && (
              <div className="stat">
                <div className="stat-label">Cheating rate</div>
                <div className={`stat-value mono ${rlIntegrity.rewardHackingWarning ? "tone-bad" : ""}`}>
                  {formatPct(rlIntegrity.cheating.trained)}
                </div>
                {rlIntegrity.cheating.base !== null && (
                  <div className="stat-note">
                    Original: {formatPct(rlIntegrity.cheating.base)}
                    {rlIntegrity.cheating.delta !== null && ` (${formatPct(rlIntegrity.cheating.delta, true)})`}
                    {rlIntegrity.cheating.pValue !== null && ` · p = ${formatPValue(rlIntegrity.cheating.pValue)}`}
                  </div>
                )}
              </div>
            )}
          </div>
          {rlIntegrity.summary && <p className="muted v3-summary">{stripPaths(rlIntegrity.summary)}</p>}
        </div>
      )}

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
        <div className="v3-subsection">
          {behavioral && (
            <div className="v3-subhead">
              <h3>Dual-Axis Safety Calibration</h3>
            </div>
          )}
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
