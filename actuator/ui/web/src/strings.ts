// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

/** A server name (low-memory, generation_warning) as words: spaces, first letter capital. */
export function words(name: string): string {
  const t = name.replace(/[._-]+/g, " ").trim();
  return t ? t[0].toUpperCase() + t.slice(1) : name;
}

/** Engines and tools as the product writes them (`--engine actuator | unsloth | trl | mlx`,
 * the README's "Apple Silicon MLX", "vLLM"); a name not here is shown as the server gives it. */
const PRODUCT_NAMES: Record<string, string> = {
  actuator: "Actuator",
  trl: "TRL",
  unsloth: "Unsloth",
  mlx: "MLX",
  vllm: "vLLM",
  ollama: "Ollama",
  heretic: "Heretic",
  gguf: "GGUF",
};

export function productName(name: string): string {
  return PRODUCT_NAMES[name] ?? name;
}

/** A sentence shown to a person names files, not the server's folders. */
export function stripPaths(text: string): string {
  return text.replace(/(?:[A-Za-z]:)?(?:[\\/][\w.@~ -]+){2,}[\\/]([\w.@ -]+)/g, "$1");
}

export function errorText(err: unknown): string {
  const message = err instanceof Error ? err.message : String(err);
  return stripPaths(message) || "Something went wrong.";
}

/** A figure in one binary unit, as the core states memory and disk (KiB, MiB, GiB, TiB), to the
 * one place the core rounds its own GiB figures to (a trailing ".0" dropped), and never rounded
 * further: a size the page works out from bytes then reads the same as the server's figure for
 * the same disk or model. */
function sized(value: number, unit: string): string {
  return `${Number(value.toFixed(1))} ${unit}`;
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return "";
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KiB", "MiB", "GiB", "TiB"];
  let value = bytes / 1024;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  return sized(value, units[idx]);
}

/** A figure the server gives in GiB (`*_gib`). */
export function formatGib(gib: number | null | undefined): string {
  if (gib == null || !Number.isFinite(gib)) return "";
  return sized(gib, "GiB");
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return "";
  const total = Math.round(seconds);
  if (total < 60) return `${total} s`;
  const mins = Math.floor(total / 60);
  if (mins < 60) return `${mins} min`;
  const hours = Math.floor(mins / 60);
  return `${hours} h ${mins % 60} min`;
}

export function timeLeft(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds <= 0) return "";
  if (seconds < 60) return "under a minute left";
  return `${formatDuration(seconds)} left`;
}

export function took(start: string | null, end: string | null): string {
  if (!start || !end) return "";
  const s = Date.parse(start);
  const e = Date.parse(end);
  if (Number.isNaN(s) || Number.isNaN(e) || e < s) return "";
  return formatDuration((e - s) / 1000);
}

export function formatWhen(iso: string | null | undefined): string {
  if (!iso) return "";
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return "";
  const date = new Date(ts);
  const now = new Date();
  const sameDay = date.toDateString() === now.toDateString();
  const time = date.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  if (sameDay) return `today ${time}`;
  const yesterday = new Date(now.getTime() - 86_400_000);
  if (date.toDateString() === yesterday.toDateString()) return `yesterday ${time}`;
  return date.toLocaleDateString([], { month: "short", day: "numeric", year: date.getFullYear() === now.getFullYear() ? undefined : "numeric" });
}

/** Items as a sentence lists them: "a", "a or b", "a, b or c" (`word` the last joiner). */
export function wordList(items: string[], word = "or"): string {
  return items.length <= 1 ? items.join("") : `${items.slice(0, -1).join(", ")} ${word} ${items[items.length - 1]}`;
}

export function formatNumber(value: number): string {
  if (value === 0) return "0";
  const abs = Math.abs(value);
  if (abs < 0.001 || abs >= 1e6) return value.toExponential(2);
  if (abs >= 1000) return Math.round(value).toLocaleString();
  if (abs >= 10) return value.toFixed(1);
  if (abs >= 1) return value.toFixed(2);
  return value.toFixed(3);
}

/** A proportion in [0, 1] (or signed difference) as a percentage. */
export function formatPct(rate: number | null | undefined, signed = false): string {
  if (rate == null || !Number.isFinite(rate)) return "";
  const pct = rate * 100;
  const sign = signed && pct > 0 ? "+" : "";
  return `${sign}${pct.toFixed(1)}%`;
}

/** A p-value formatted cleanly for audit tables. */
export function formatPValue(p: number | null | undefined): string {
  if (p == null || !Number.isFinite(p)) return "—";
  if (p < 0.001) return "< 0.001";
  return p.toFixed(3);
}

export function lastPart(path: string): string {
  return path.split(/[\\/]/).filter(Boolean).pop() || path;
}

/** A ratio as a person reads it: "4×", "1.9×", "1.25×" (two decimals at most, no trailing zeros). */
export function formatFactor(value: number): string {
  return `${Number(value.toFixed(2))}×`;
}

/** "Qwen/Qwen3-4B@abc" -> "Qwen3-4B" */
export function modelShort(id: string): string {
  return lastPart(id.split("@")[0]);
}

export function plural(n: number, one: string, many = `${one}s`): string {
  return `${n.toLocaleString()} ${n === 1 ? one : many}`;
}

/** A count of tokens in words: "600 million", "1.2 billion", "64 thousand". */
export function tokenWords(n: number): string {
  for (const [size, unit] of [[1e9, "billion"], [1e6, "million"], [1e3, "thousand"]] as const) {
    if (n >= size) {
      const v = n / size;
      return `${v >= 10 ? Math.round(v) : Number(v.toFixed(1))} ${unit}`;
    }
  }
  return formatNumber(n);
}
