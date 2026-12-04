import type { JobDocuments, JobSummary, ModelCatalogEntry } from "../types";

export interface HeldoutCounts {
  better: number;
  ties: number;
  worse: number;
  total: number;
  n: number;
}

export interface GenerationSanitySummary {
  checked: boolean;
  nExamples: number;
  eosRateBase: number | null;
  eosRateTrained: number | null;
  loopCountBase: number;
  loopCountTrained: number;
  emptyCountTrained: number;
  garbageCountTrained: number;
  passed: boolean | null;
  warnings: string[];
  hasWarning: boolean;
}

export interface FormattedDelta {
  text: string;
  direction: string;
}

export interface PairedPValue {
  value: number;
  text: string;
  label: string;
}

export function isReceiptTampered(
  receipt: Record<string, unknown> | null | undefined,
  job?: JobSummary | null,
  docs?: JobDocuments | null,
): boolean {
  if (job?.verified === false || job?.outcome === "unverified") return true;
  if (Array.isArray(job?.integrity_problems) && job.integrity_problems.length > 0) return true;
  if (docs?.verified === false || docs?.outcome === "unverified") return true;
  if (!receipt) return false;
  if (receipt.verified === false || receipt.outcome === "unverified") return true;
  const problems = receipt.integrity_problems;
  return Array.isArray(problems) && problems.length > 0;
}

export function extractHeldoutCounts(
  heldout: Record<string, unknown> | null | undefined,
): HeldoutCounts | null {
  if (!heldout) return null;
  const betterRaw =
    typeof heldout.better === "number"
      ? heldout.better
      : typeof heldout.wins === "number"
        ? heldout.wins
        : null;
  const worseRaw =
    typeof heldout.worse === "number"
      ? heldout.worse
      : typeof heldout.losses === "number"
        ? heldout.losses
        : null;
  if (betterRaw === null && worseRaw === null) return null;

  const better = betterRaw ?? 0;
  const worse = worseRaw ?? 0;
  const ties =
    typeof heldout.ties === "number"
      ? heldout.ties
      : typeof heldout.same === "number"
        ? heldout.same
        : 0;
  const total = better + ties + worse;
  const n = typeof heldout.n === "number" && heldout.n > 0 ? heldout.n : total;
  if (total <= 0 && n <= 0) return null;
  return { better, ties, worse, total, n };
}

export function extractGenerationSanity(
  heldout: Record<string, unknown> | null | undefined,
  job?: JobSummary | null,
): GenerationSanitySummary {
  const gs =
    (heldout?.generation_sanity as Record<string, unknown> | undefined) ||
    (job?.generation_sanity as Record<string, unknown> | undefined) ||
    null;
  const nExamples = typeof gs?.n_examples === "number" ? gs.n_examples : 0;
  const eosRateBase = typeof gs?.eos_rate_base === "number" ? gs.eos_rate_base : null;
  const eosRateTrained =
    typeof gs?.eos_rate_trained === "number"
      ? gs.eos_rate_trained
      : typeof gs?.eos_rate === "number"
        ? gs.eos_rate
        : typeof gs?.clean_endings_rate === "number"
          ? gs.clean_endings_rate
          : null;
  const loopCountBase = typeof gs?.loop_count_base === "number" ? gs.loop_count_base : 0;
  const loopCountTrained = typeof gs?.loop_count_trained === "number" ? gs.loop_count_trained : 0;
  const emptyCountTrained =
    typeof gs?.empty_count_trained === "number" ? gs.empty_count_trained : 0;
  const garbageCountTrained =
    typeof gs?.garbage_count_trained === "number" ? gs.garbage_count_trained : 0;
  const passed = typeof gs?.passed === "boolean" ? gs.passed : null;
  const warnings = Array.isArray(gs?.warnings)
    ? gs.warnings.filter((w): w is string => typeof w === "string" && w.trim().length > 0)
    : [];

  const hasWarning = Boolean(
    passed === false ||
      warnings.length > 0 ||
      gs?.generation_warning ||
      gs?.repetition_loops ||
      heldout?.verdict === "generation_warning" ||
      heldout?.generation_warning,
  );
  const checked = Boolean(gs && (nExamples > 0 || eosRateTrained !== null || passed !== null));

  return {
    checked,
    nExamples,
    eosRateBase,
    eosRateTrained,
    loopCountBase,
    loopCountTrained,
    emptyCountTrained,
    garbageCountTrained,
    passed,
    warnings,
    hasWarning,
  };
}

export function resolveEffectiveOutcome(
  job: JobSummary | null | undefined,
  receipt: Record<string, unknown> | null | undefined,
  docs?: JobDocuments | null,
): string | null {
  if (!job) return null;
  if (isReceiptTampered(receipt, job, docs)) return "unverified";
  if (job.status === "running" || job.status === "queued") return null;

  const heldout =
    (receipt?.heldout as Record<string, unknown> | undefined) ||
    (job.heldout as Record<string, unknown> | undefined) ||
    null;
  const shipGate = (receipt?.ship_gate as Record<string, unknown> | undefined) || null;
  const sanity = extractGenerationSanity(heldout, job);

  if (
    sanity.hasWarning ||
    shipGate?.status === "generation_warning" ||
    job.outcome === "generation_warning"
  ) {
    return "generation_warning";
  }

  if (job.cancelled) return "cancelled";
  if (job.exit_code !== null && job.exit_code !== 0 && !receipt) return "failed";

  if (job.outcome) return job.outcome;
  if (typeof heldout?.outcome === "string" && heldout.outcome) return heldout.outcome;

  if (typeof heldout?.verdict === "string") {
    if (heldout.verdict === "regressed") return "worse";
    if (heldout.verdict === "indeterminate") return "too_few";
    if (heldout.verdict === "improved") return "better";
    if (heldout.verdict === "held") return "same";
  }

  if (shipGate?.status === "regressed" || shipGate?.status === "blocked") return "worse";
  if (job.exit_code !== null && job.exit_code !== 0) return "failed";
  return null;
}

export function formatMeanDelta(
  heldout: Record<string, unknown> | null | undefined,
): FormattedDelta | null {
  if (!heldout) return null;
  const metric = typeof heldout.metric === "string" ? heldout.metric : "";
  const rawDelta = typeof heldout.mean_raw_delta === "number" ? heldout.mean_raw_delta : null;
  const impDelta = typeof heldout.mean_delta === "number" ? heldout.mean_delta : null;
  const fracDelta = typeof heldout.delta === "number" ? heldout.delta : null;

  if (metric === "nll") {
    if (rawDelta !== null && Number.isFinite(rawDelta)) {
      return {
        text: `${rawDelta >= 0 ? "+" : ""}${rawDelta.toFixed(3)} nats`,
        direction: "lower loss = better",
      };
    }
    if (impDelta !== null && Number.isFinite(impDelta)) {
      const lossChange = -impDelta;
      return {
        text: `${lossChange >= 0 ? "+" : ""}${lossChange.toFixed(3)} nats`,
        direction: "lower loss = better",
      };
    }
  }

  if (metric === "margin") {
    const val = rawDelta ?? impDelta;
    if (val !== null && Number.isFinite(val)) {
      return {
        text: `${val >= 0 ? "+" : ""}${val.toFixed(3)}`,
        direction: "higher margin = better",
      };
    }
  }

  if (metric === "reward" || metric === "task_reward") {
    const val = rawDelta ?? impDelta;
    if (val !== null && Number.isFinite(val)) {
      return {
        text: `${val >= 0 ? "+" : ""}${val.toFixed(3)}`,
        direction: "higher reward = better",
      };
    }
    if (fracDelta !== null && Number.isFinite(fracDelta)) {
      return {
        text: `${fracDelta >= 0 ? "+" : ""}${(fracDelta * 100).toFixed(1)}%`,
        direction: "higher pass rate = better",
      };
    }
  }

  if (rawDelta !== null && Number.isFinite(rawDelta)) {
    return {
      text: `${rawDelta >= 0 ? "+" : ""}${rawDelta.toFixed(3)}`,
      direction: "trained minus original",
    };
  }
  if (impDelta !== null && Number.isFinite(impDelta)) {
    return {
      text: `${impDelta >= 0 ? "+" : ""}${impDelta.toFixed(3)}`,
      direction: "positive = better",
    };
  }
  if (fracDelta !== null && Number.isFinite(fracDelta)) {
    return {
      text: `${fracDelta >= 0 ? "+" : ""}${(fracDelta * 100).toFixed(1)}%`,
      direction: "net item lift",
    };
  }
  return null;
}

function logFact(n: number): number {
  let acc = 0;
  for (let i = 2; i <= n; i += 1) acc += Math.log(i);
  return acc;
}

function binomialTailHalf(k: number, d: number): number {
  if (k <= 0) return 1;
  if (k > d || d <= 0) return 0;
  const logD = logFact(d);
  const logHalfPow = d * Math.log(2);
  let sum = 0;
  for (let i = k; i <= d; i += 1) {
    const logProb = logD - logFact(i) - logFact(d - i) - logHalfPow;
    sum += Math.exp(logProb);
  }
  return Math.min(1, Math.max(0, sum));
}

export function formatPValue(p: number): string {
  if (!Number.isFinite(p)) return "—";
  if (p < 0.0001) return "< 0.0001";
  return p.toFixed(4);
}

export function computePairedPValue(
  heldout: Record<string, unknown> | null | undefined,
  outcomeKey: string | null,
): PairedPValue | null {
  if (!heldout) return null;
  const wilcoxon = (heldout.wilcoxon as Record<string, unknown> | undefined) || null;
  if (wilcoxon) {
    if (outcomeKey === "better" && typeof wilcoxon.p_improvement === "number") {
      return {
        value: wilcoxon.p_improvement,
        text: formatPValue(wilcoxon.p_improvement),
        label: "Wilcoxon lift",
      };
    }
    if (outcomeKey === "worse" && typeof wilcoxon.p_regression === "number") {
      return {
        value: wilcoxon.p_regression,
        text: formatPValue(wilcoxon.p_regression),
        label: "Wilcoxon drop",
      };
    }
    if (typeof wilcoxon.p_two_sided === "number") {
      return {
        value: wilcoxon.p_two_sided,
        text: formatPValue(wilcoxon.p_two_sided),
        label: "Wilcoxon two-sided",
      };
    }
  }

  const counts = extractHeldoutCounts(heldout);
  const rawP = typeof heldout.p_value === "number" ? heldout.p_value : null;
  if (counts) {
    const d = counts.better + counts.worse;
    const pImp = d > 0 ? binomialTailHalf(counts.better, d) : 1;
    const pReg = rawP !== null ? rawP : d > 0 ? binomialTailHalf(counts.worse, d) : 1;
    const pTwo = Math.min(1, 2 * Math.min(pImp, pReg));
    if (outcomeKey === "better") {
      return { value: pImp, text: formatPValue(pImp), label: "paired lift" };
    }
    if (outcomeKey === "worse") {
      return { value: pReg, text: formatPValue(pReg), label: "paired drop" };
    }
    return { value: pTwo, text: formatPValue(pTwo), label: "two-sided" };
  }

  if (rawP !== null && Number.isFinite(rawP)) {
    return { value: rawP, text: formatPValue(rawP), label: "regression test" };
  }
  return null;
}

const QUANT_BPW: Record<string, number> = {
  iq2_xxs: 2.1,
  iq2_xs: 2.35,
  q2_k: 3.0,
  iq3_xxs: 3.1,
  iq3_xs: 3.3,
  q3_k_s: 3.5,
  q3_k_m: 3.9,
  q3_k_l: 4.3,
  iq4_xs: 4.25,
  iq4_nl: 4.5,
  q4_0: 4.5,
  q4_1: 5.0,
  q4_k_s: 4.6,
  q4_k_m: 4.85,
  q5_0: 5.5,
  q5_1: 6.0,
  q5_k_s: 5.55,
  q5_k_m: 5.7,
  q6_k: 6.6,
  q8_0: 8.5,
  bf16: 16.0,
  f16: 16.0,
  f32: 32.0,
};

export function inferModelParameters(
  modelId: string | null | undefined,
  catalog: ModelCatalogEntry[],
): number | null {
  if (!modelId) return null;
  const clean = modelId.split("@")[0].trim();
  const hit = catalog.find((m) => m.id === clean || m.id.toLowerCase() === clean.toLowerCase());
  if (hit && typeof hit.parameters === "number" && hit.parameters > 0) {
    return hit.parameters;
  }
  const match = clean.match(/(?:^|[-_/])(\d+(?:\.\d+)?)\s*[bB](?:[^a-zA-Z0-9]|$)/);
  if (match) {
    const billions = Number(match[1]);
    if (Number.isFinite(billions) && billions > 0) {
      return billions * 1e9;
    }
  }
  return null;
}

export function estimateGgufSizeLabel(parameters: number | null, quantType: string): string | null {
  if (parameters === null || !Number.isFinite(parameters) || parameters <= 0) return null;
  const bpw = QUANT_BPW[quantType.toLowerCase()];
  if (!bpw) return null;
  const gb = (parameters * (bpw / 8) * 1.04) / 1e9;
  if (gb < 1) return `~${Math.round(gb * 1000)} MB`;
  return `~${gb >= 10 ? gb.toFixed(1) : gb.toFixed(2)} GB`;
}

export function sanitizeErrorMessage(raw: string | null | undefined): string {
  if (!raw) return "An unexpected error occurred.";
  return raw
    .replace(/(?:\/(?:Users|home|var|private|tmp|mnt|opt|srv)\/[^\s:,;'")]+)/g, (match) => {
      const leaf = match.split("/").filter(Boolean).pop();
      return leaf ? `(${leaf})` : "(local path)";
    })
    .replace(/[A-Za-z]:\\(?:[^\s:,;'")]+)/g, "(local path)")
    .replace(/\s{2,}/g, " ")
    .trim();
}

export function isMacPlatform(): boolean {
  if (typeof document !== "undefined" && document.documentElement.dataset.desktop) {
    return document.documentElement.dataset.desktop === "macos";
  }
  if (typeof navigator === "undefined") return false;
  return /Mac|iPhone|iPad|iPod/i.test(navigator.platform || navigator.userAgent || "");
}
