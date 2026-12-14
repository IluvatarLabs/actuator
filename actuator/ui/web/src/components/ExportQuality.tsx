// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useState } from "react";
import { useApp } from "../context";
import { formatBytes, plural, stripPaths } from "../strings";
import type { AgentEnvScore, AgentVerdict, ExportQuality, FitRecord, JobSummary, LongContextLengthEntry, LongContextRecall, PairedBinaryVerdict } from "../types";
import { PathAction } from "./PathAction";

/** Each finished job's last answer, shown at once when its screen opens again while the server is
 * asked afresh (a file changed since says so then; the server reads a file it has read before only
 * where it changed). */
const known = new Map<string, ExportQuality>();

/** How the GGUF files a finished job made compare with the full-size model
 * (`GET /v0/jobs/{id}/quality`); null until known, and for a job not finished or that made none. */
export function useQuality(job: JobSummary | null): ExportQuality | null {
  const { client } = useApp();
  const done = job !== null && job.status === "finished" && (job.ended === "completed" || job.ended === "stopped");
  const key = done && job ? `${job.id}:${job.finished_at}` : null;
  const [quality, setQuality] = useState<ExportQuality | null>(key ? known.get(key) ?? null : null);
  useEffect(() => {
    if (!key || !job) {
      setQuality(null);
      return;
    }
    setQuality(known.get(key) ?? null);
    let live = true;
    client.exportQuality(job.id).then(
      (q) => {
        known.set(key, q);
        if (live) setQuality(q);
      },
      () => {
        // Not answered now: nothing is said rather than an answer that may be out of date.
        known.delete(key);
        if (live) setQuality(null);
      },
    );
    return () => {
      live = false;
    };
  }, [client, key]); // eslint-disable-line react-hooks/exhaustive-deps
  return quality;
}

function percent(fraction: number): string {
  return `${Number((fraction * 100).toFixed(1))}%`;
}

/** What the memory a file sized to fit takes comes to: the file, its conversations and
 * llama.cpp's working memory, as worked out before it was written (the conversation's length is
 * in the file's name above it). Beside the memory it was sized to (`sizedTo`), said only where it
 * reads differently: a file that fills what it was given says nothing its name does not, and one
 * that needs less tells the person a smaller card runs it. Without a memory asked (a quality floor
 * alone), what it needs. */
export function fitWords(fit: FitRecord | null, sizedTo: boolean): string | null {
  if (!fit?.total_bytes) return null;
  const need = formatBytes(fit.total_bytes);
  if (!sizedTo || !fit.target_bytes) return `needs about ${need}`;
  const of = formatBytes(fit.target_bytes);
  if (need === of) return null;
  return fit.total_bytes < fit.target_bytes ? `needs only about ${need} of the ${of}` : `needs about ${need} of the ${of}`;
}

function compactContext(tokens: number): string {
  if (tokens >= 1024 && tokens % 1024 === 0) return `${tokens / 1024}K`;
  if (tokens >= 1000 && tokens % 1000 === 0) return `${tokens / 1000}K`;
  return tokens.toLocaleString();
}

function wholeOrOnePercent(fraction: number): string {
  const p = fraction * 100;
  return `${Math.abs(p - Math.round(p)) < 0.05 ? Math.round(p) : Number(p.toFixed(1))}%`;
}

function finitePositive(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) && v > 0 ? v : null;
}

function parseLongContextEntry(
  item: LongContextLengthEntry | null | undefined,
  fallbackLen: number | null,
): { len: number; recall: number | null; tps: number | null } | null {
  if (!item || typeof item !== "object") return null;
  const len =
    typeof item.context === "number"
      ? item.context
      : typeof item.length === "number"
        ? item.length
        : fallbackLen;
  if (len === null || !Number.isFinite(len) || len <= 0) return null;
  const countPassed = typeof item.passed === "number" ? item.passed : typeof item.hits === "number" ? item.hits : null;
  const recall =
    typeof item.recall === "number" && Number.isFinite(item.recall)
      ? item.recall
      : countPassed !== null && typeof item.total === "number" && item.total > 0
        ? countPassed / item.total
        : null;
  const tps =
    finitePositive(item.gen_tok_s) ??
    finitePositive(item.end_to_end_tok_s) ??
    finitePositive(item.generated_tokens_per_second) ??
    finitePositive(item.tokens_per_second);
  return { len, recall, tps };
}

/** Compact plain-English line for KV-matched long-context recall, e.g.
 * `"Long-context recall: 100% up to 32K"`; null when absent. */
export function longContextSummary(lc: LongContextRecall | null | undefined, showSpeed = false): string | null {
  if (!lc) return null;
  const rows: { len: number; recall: number | null; tps: number | null }[] = [];
  const raw = lc.by_length ?? lc.lengths ?? null;
  if (Array.isArray(raw)) {
    for (const item of raw) {
      if (typeof item === "number") {
        if (Number.isFinite(item) && item > 0) rows.push({ len: item, recall: null, tps: null });
        continue;
      }
      const parsed = parseLongContextEntry(item, null);
      if (parsed) rows.push(parsed);
    }
  } else if (raw && typeof raw === "object") {
    for (const [k, item] of Object.entries(raw as Record<string, LongContextLengthEntry>)) {
      const parsed = parseLongContextEntry(item, Number(k));
      if (parsed) rows.push(parsed);
    }
  }
  rows.sort((a, b) => a.len - b.len);
  const measured = rows.filter((r) => typeof r.recall === "number");
  const recall =
    typeof lc.overall_recall === "number" && Number.isFinite(lc.overall_recall)
      ? lc.overall_recall
      : typeof lc.recall === "number" && Number.isFinite(lc.recall)
        ? lc.recall
        : typeof lc.overall_passed === "number" && typeof lc.overall_total === "number" && lc.overall_total > 0
          ? lc.overall_passed / lc.overall_total
          : measured.length > 0
            ? measured.reduce((acc, r) => acc + (r.recall ?? 0), 0) / measured.length
            : null;
  const maxLen =
    finitePositive(lc.max_context) ??
    finitePositive(lc.max_length) ??
    (measured.length > 0
      ? measured[measured.length - 1].len
      : rows.length > 0
        ? rows[rows.length - 1].len
        : null);
  const lastRowTps = [...rows].reverse().find((r) => typeof r.tps === "number")?.tps ?? null;
  const tps =
    finitePositive(lc.generated_tokens_per_second) ??
    finitePositive(lc.tokens_per_second) ??
    lastRowTps;
  if (recall !== null) {
    const upTo = maxLen !== null ? ` up to ${compactContext(maxLen)}` : "";
    const speed = showSpeed && tps !== null ? ` (${Math.round(tps)} tok/s)` : "";
    return `Long-context recall: ${wholeOrOnePercent(recall)}${upTo}${speed}`;
  }
  return typeof lc.summary === "string" && lc.summary.trim() ? stripPaths(lc.summary.trim()) : null;
}

function blockOneSidedP(b: PairedBinaryVerdict | null | undefined): number | null {
  if (!b) return null;
  if (typeof b.p_one_sided === "number" && Number.isFinite(b.p_one_sided)) return b.p_one_sided;
  if (typeof b.p_regression === "number" && Number.isFinite(b.p_regression)) return b.p_regression;
  return null;
}

function blockRegressed(b: PairedBinaryVerdict | null | undefined): boolean {
  if (!b) return false;
  if (b.regressed === true) return true;
  if (
    typeof b.quant_passed === "number" &&
    typeof b.ref_passed === "number" &&
    b.quant_passed < b.ref_passed
  ) {
    const pOne = blockOneSidedP(b);
    if (pOne !== null && pOne <= 0.05) return true;
  }
  return false;
}

function blockDisplayP(b: PairedBinaryVerdict | null | undefined): number | null {
  if (!b) return null;
  for (const candidate of [b.p_one_sided, b.p_regression, b.p_value, b.p_two_sided]) {
    if (typeof candidate === "number" && Number.isFinite(candidate)) return candidate;
  }
  return null;
}

/** Compact plain-English line for paired multi-turn agent-loop and tool-call JSON validity, e.g.
 * `"Agent tasks: 12/12 passed (no regression vs. original)"`; null when absent. */
export function agentVerdictSummary(
  av: AgentVerdict | null | undefined,
  showPValue = false,
): { text: string; warn: boolean } | null {
  if (!av) return null;
  const envList: AgentEnvScore[] = Array.isArray(av.envs)
    ? av.envs
    : av.envs && typeof av.envs === "object"
      ? Object.values(av.envs)
      : [];
  const overall = av.overall ?? null;
  const tc = av.tool_call_json ?? null;
  let passed =
    typeof overall?.quant_passed === "number"
      ? overall.quant_passed
      : typeof overall?.passed === "number"
        ? overall.passed
        : typeof av.quant_passed === "number"
          ? av.quant_passed
          : typeof av.passed === "number"
            ? av.passed
            : null;
  let total =
    typeof overall?.total === "number"
      ? overall.total
      : typeof av.total === "number"
        ? av.total
        : null;
  if ((passed === null || total === null) && envList.length > 0) {
    let sumP = 0;
    let sumT = 0;
    let counted = 0;
    for (const e of envList) {
      const ep = typeof e.quant_passed === "number" ? e.quant_passed : typeof e.passed === "number" ? e.passed : null;
      const et = typeof e.total === "number" ? e.total : typeof e.n_paired === "number" ? e.n_paired : null;
      if (ep !== null && et !== null && et > 0) {
        sumP += ep;
        sumT += et;
        counted += 1;
      }
    }
    if (counted > 0) {
      if (passed === null) passed = sumP;
      if (total === null) total = sumT;
    }
  }
  const topBlock: PairedBinaryVerdict = {
    quant_passed: typeof av.quant_passed === "number" ? av.quant_passed : undefined,
    ref_passed: typeof av.ref_passed === "number" ? av.ref_passed : undefined,
    p_one_sided: av.p_one_sided,
    p_regression: av.p_regression,
    p_value: av.p_value,
    p_two_sided: av.p_two_sided,
    regressed: av.regressed === true,
  };
  const checkedBlocks: (PairedBinaryVerdict | null | undefined)[] = [
    overall,
    ...envList,
    tc?.schema_adherence,
    topBlock,
  ];
  const regressedBlocks = checkedBlocks.filter((b): b is PairedBinaryVerdict => blockRegressed(b));
  const regressed = av.regressed === true || regressedBlocks.length > 0;
  const regressedPs = regressedBlocks
    .map((b) => blockDisplayP(b))
    .filter((p): p is number => p !== null);
  const pVal =
    regressedPs.length > 0
      ? Math.min(...regressedPs)
      : (blockDisplayP(overall) ??
        (typeof av.p_one_sided === "number"
          ? av.p_one_sided
          : typeof av.p_regression === "number"
            ? av.p_regression
            : typeof av.mcnemar_p === "number"
              ? av.mcnemar_p
              : typeof av.p_value === "number"
                ? av.p_value
                : typeof av.p_two_sided === "number"
                  ? av.p_two_sided
                  : (envList.map((e) => blockDisplayP(e)).find((p): p is number => p !== null) ??
                    blockDisplayP(tc?.schema_adherence))));
  const validRate =
    typeof tc?.quant_valid_json_rate === "number"
      ? tc.quant_valid_json_rate
      : typeof tc?.valid_json?.quant_pass_rate === "number"
        ? tc.valid_json.quant_pass_rate
        : typeof av.tool_call_json_valid_rate === "number"
          ? av.tool_call_json_valid_rate
          : typeof av.tool_call_validity === "number"
            ? av.tool_call_validity
            : typeof av.json_validity_rate === "number"
              ? av.json_validity_rate
              : null;
  const schemaRate =
    typeof tc?.quant_schema_adherence_rate === "number"
      ? tc.quant_schema_adherence_rate
      : typeof tc?.schema_adherence?.quant_pass_rate === "number"
        ? tc.schema_adherence.quant_pass_rate
        : null;
  const parts: string[] = [];
  if (passed !== null && total !== null && total > 0) {
    const verdictNote = regressed ? "regression vs. original" : "no regression vs. original";
    const pNote = showPValue && typeof pVal === "number" ? `, p=${pVal.toFixed(3)}` : "";
    parts.push(`Agent tasks: ${passed}/${total} passed (${verdictNote}${pNote})`);
  }
  if (validRate !== null) {
    if (schemaRate !== null && Math.abs(schemaRate - validRate) >= 0.0005) {
      parts.push(`Tool-call JSON: ${wholeOrOnePercent(validRate)} valid (${wholeOrOnePercent(schemaRate)} schema)`);
    } else {
      parts.push(`Tool-call JSON: ${wholeOrOnePercent(validRate)} valid`);
    }
  } else if (schemaRate !== null) {
    parts.push(`Tool-call schema: ${wholeOrOnePercent(schemaRate)} valid`);
  }
  if (parts.length > 0) {
    return { text: parts.join(" · "), warn: regressed };
  }
  if (typeof av.summary === "string" && av.summary.trim()) {
    return { text: stripPaths(av.summary.trim()), warn: regressed };
  }
  return null;
}

/** The comparison in a line: how often it picks the same next token as the full-size model, and
 * for a file sized to fit, the memory it needs; with Show Every Setting, the comparison's own
 * measures and the tools' timing too. Vocabulary-trimmed exports are flagged plainly so the
 * comparison is never mistaken for covering dropped words. Nothing for a job that made no GGUF file. */
export function QualityText({ quality, sizedTo = true }: { quality: ExportQuality | null; sizedTo?: boolean }) {
  const { everySetting } = useApp();
  if (!quality || quality.state === "none") return null;
  const trimmed = quality.vocab_trimmed === true;
  if (quality.state === "unverified") {
    return (
      <span className="tone-bad quality-line">
        {trimmed ? "Vocabulary trimmed · " : ""}
        {stripPaths(quality.reason || "Its comparison with the full-size model does not verify.")}
      </span>
    );
  }
  const needs = fitWords(quality.fit, sizedTo);
  const longCtxLine = longContextSummary(quality.long_context_recall, everySetting);
  const agentLine = agentVerdictSummary(quality.agent_verdict, everySetting);
  const judged = quality.files.filter((f) => typeof f.top_token_agreement === "number");
  if (judged.length === 0) {
    const said = ["Not compared with the full-size model", needs, longCtxLine, agentLine?.text].filter(Boolean).join(" · ");
    if (trimmed) {
      return (
        <span className="quality-line">
          <span className="tone-warn">Vocabulary trimmed (removed words cannot be generated on other topics)</span>
          <span className="muted"> · {said}</span>
        </span>
      );
    }
    return <span className="muted quality-line">{said}</span>;
  }
  const several = judged.length > 1;
  return (
    <>
      {judged.map((f, i) => {
        const agreement = trimmed
          ? `${several && f.type ? `${f.type.toUpperCase()}: ` : ""}On kept words only, picks the same next token as the trimmed full-size model ${percent(f.top_token_agreement!)} of the time`
          : `${several && f.type ? `${f.type.toUpperCase()}: ` : ""}Picks the same next token as the full-size model ${percent(f.top_token_agreement!)} of the time`;
        const fileLongCtx = longContextSummary(f.long_context_recall ?? (i === 0 ? quality.long_context_recall : null), everySetting);
        const fileAgent = agentVerdictSummary(f.agent_verdict ?? (i === 0 ? quality.agent_verdict : null), everySetting);
        const parts = [
          agreement,
          i === 0 ? needs : null,
          fileLongCtx,
          // Timed by the export tools on this computer, often on its processor alone: not the
          // speed it runs at on the graphics card it was sized for.
          everySetting && typeof f.generated_tokens_per_second === "number"
            ? `llama.cpp's own timing here: ${Math.round(f.generated_tokens_per_second)} tokens a second written`
            : null,
          everySetting && typeof f.kld_mean === "number" ? `mean KL divergence ${f.kld_mean.toFixed(4)}` : null,
          everySetting && typeof f.delta_ppl === "number" ? `perplexity ${f.delta_ppl >= 0 ? "+" : ""}${f.delta_ppl.toFixed(3)}` : null,
        ].filter(Boolean);
        const on = f.rows ?? quality.rows;
        return (
          <span
            key={f.file}
            className="muted quality-line"
            title={on ? `Compared on ${plural(on, "example")} the run held back${trimmed ? " (among kept vocabulary only — dropped words are not scored)" : ""}` : undefined}
          >
            {trimmed && i === 0 && (
              <>
                <span className="tone-warn">Vocabulary trimmed (removed words cannot be generated on other topics)</span>
                {" · "}
              </>
            )}
            {parts.join(" · ")}
            {fileAgent && (
              <>
                {" · "}
                <span className={fileAgent.warn ? "tone-warn" : undefined}>{fileAgent.text}</span>
              </>
            )}
          </span>
        );
      })}
    </>
  );
}

/** The GGUF file a recipe's run exported itself (`export.format: gguf`), as a row of its
 * exports: what it is, how it compares, its size, and where it is. */
export function RunFileRow({ quality, onError }: { quality: ExportQuality; onError: (text: string) => void }) {
  const file = quality.files[0];
  if (!file) return null;
  const target = quality.fit?.target_bytes;
  const room = quality.fit?.context ? ` with room for ${plural(quality.fit.context, "token")}` : "";
  const trimmed = quality.vocab_trimmed ? ", vocabulary trimmed" : "";
  return (
    <div className="list-row">
      <span className="list-main">
        <span>{target ? `Sized to fit ${formatBytes(target)}${room}${trimmed}, made by its recipe` : `GGUF${trimmed}, made by its recipe`}</span>
        <QualityText quality={quality} />
      </span>
      <span className="muted">{formatBytes(file.size_bytes)}</span>
      <PathAction path={file.path} onError={onError} />
    </div>
  );
}
