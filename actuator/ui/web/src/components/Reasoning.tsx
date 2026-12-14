// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// The reasoning setting a harness adapter was trained at and the one its verdict was judged at
// (`trained_reasoning`, `evaluated_reasoning`, `reasoning_warning` on the harness verdict and the
// bundle manifest), in plain words, as `harness.contracts.describe_reasoning` says them.

import type { TrainedReasoning } from "../types";

type Pair = { effort: string | null; thinking: boolean | null };

function pairWords(p: Pair): string | null {
  const parts: string[] = [];
  if (p.effort) parts.push(`${p.effort} reasoning effort`);
  if (p.thinking !== null && p.thinking !== undefined) parts.push(p.thinking ? "thinking on" : "thinking off");
  return parts.length > 0 ? parts.join(", ") : null;
}

/** A setting in plain words ("high reasoning effort", "thinking off", or each part of a combined
 * adapter), or null where it records none. */
export function reasoningWords(setting: TrainedReasoning | null | undefined): string | null {
  if (!setting) return null;
  if (Array.isArray(setting.mixed) && setting.mixed.length > 1) {
    const parts = setting.mixed.map((m) => pairWords(m) ?? "the model server's default");
    return `a mix: ${parts.join(" and ")}`;
  }
  return pairWords(setting);
}

/** The setting it was trained at and the one it was judged at, as fact rows; none where neither
 * was recorded. */
export function reasoningRows(trained: TrainedReasoning | null | undefined, judged?: TrainedReasoning | null): [string, string][] {
  const rows: [string, string][] = [];
  const t = reasoningWords(trained);
  const j = reasoningWords(judged);
  if (t) rows.push(["Trained with", capital(t)]);
  if (j) rows.push(["Judged with", capital(j)]);
  return rows;
}

function capital(text: string): string {
  return text ? text[0].toUpperCase() + text.slice(1) : text;
}

/** The warning, said where it cannot be missed: an adapter used at another reasoning setting than
 * it was trained at can do worse than the original model. */
export function ReasoningWarning({ warning, trained }: { warning: string | null | undefined; trained?: TrainedReasoning | null }) {
  if (!warning || !warning.trim()) return null;
  const t = reasoningWords(trained);
  return (
    <div className="banner banner-warn" role="alert">
      <strong>Judged at a different reasoning setting than it was trained at</strong>
      <p>{warning}</p>
      {t && !trained?.mixed && <p>Use it with {t}.</p>}
    </div>
  );
}
