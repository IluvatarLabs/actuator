// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import { useEffect, useState } from "react";
import { useApp } from "../context";
import { formatBytes, plural, stripPaths } from "../strings";
import type { ExportQuality, FitRecord, JobSummary } from "../types";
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
  const judged = quality.files.filter((f) => typeof f.top_token_agreement === "number");
  if (judged.length === 0) {
    const said = ["Not compared with the full-size model", needs].filter(Boolean).join(" · ");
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
        const parts = [
          agreement,
          i === 0 ? needs : null,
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
