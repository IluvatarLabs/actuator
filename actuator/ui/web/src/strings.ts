import type { RefusalRecord } from "./types";

export const REFUSAL_COPY: Record<string, { title: string; body: string }> = {
  out_of_memory: {
    title: "Not enough memory for this configuration",
    body: "Training this model with the current settings needs more GPU or unified memory than this machine reports. Switch to Low Memory (4-bit QLoRA) or pick a smaller starting model.",
  },
  gated_model: {
    title: "This model requires Hugging Face access",
    body: "The model repository is gated on Hugging Face. Request access on its model card, sign in under Hardware & Remote, and try again.",
  },
  hub_denied: {
    title: "Hugging Face declined access",
    body: "The repository is private, gated, or misspelled. Confirm the model or dataset ID and sign in to Hugging Face if needed.",
  },
  hub_unreachable: {
    title: "Could not reach Hugging Face",
    body: "The network request did not complete. Check your connection, or select a model that is already downloaded on this machine.",
  },
  offline_missing: {
    title: "Not downloaded locally",
    body: "This resource is not present in the local cache while offline mode is active.",
  },
  disk_full: {
    title: "Not enough free disk space",
    body: "Free space on the jobs or model cache disk before starting training.",
  },
  columns_unknown: {
    title: "Map columns to continue",
    body: "Actuator could not infer which column holds prompts and answers. Assign each column below and preview again.",
  },
  reward_needed: {
    title: "Prompt-only examples need a reward",
    body: "These rows contain prompts without answers. Select a reward verifier or built-in RL environment below, or generate answers first.",
  },
  no_chat_template: {
    title: "Base model has no chat template",
    body: "This checkpoint has no conversation chat template. Pick an instruction-tuned starting model instead.",
  },
  export_tools_missing: {
    title: "Export add-on not installed",
    body: "Install the required export tool from Add-ons to build this format.",
  },
  ollama_missing: {
    title: "Ollama was not detected",
    body: "Install Ollama from ollama.com/download to register models directly, or export a standalone GGUF file.",
  },
  refused: {
    title: "Configuration needs adjustment",
    body: "",
  },
};

export const OUTCOME_META: Record<
  string,
  { label: string; short: string; tone: "good" | "warn" | "bad" | "neutral" }
> = {
  better: { label: "Improved on held-out examples", short: "Improved", tone: "good" },
  same: { label: "About the same as baseline", short: "No clear lift", tone: "warn" },
  worse: { label: "Regressed compared to baseline", short: "Regressed", tone: "bad" },
  generation_warning: {
    label: "Generation warning — looping or broken endings",
    short: "Gen warning",
    tone: "warn",
  },
  unverified: { label: "Record does not verify", short: "Unverified", tone: "bad" },
  failed: { label: "Run failed", short: "Failed", tone: "bad" },
  cancelled: { label: "Run stopped", short: "Stopped", tone: "neutral" },
  too_few: { label: "Too few held-out examples to call", short: "Too few rows", tone: "warn" },
  no_change: { label: "No measurable change", short: "Unchanged", tone: "neutral" },
  nothing_compared: { label: "No held-out examples scored", short: "Not scored", tone: "neutral" },
};

export const PHASE_LABELS: Record<string, string> = {
  download: "Prepare model",
  measure_original: "Baseline check",
  train: "Train",
  save: "Save weights",
  measure_trained: "Trained check",
  export: "Verdict & export",
};

export const FIT_META: Record<string, { label: string; tone: "good" | "warn" | "bad" | "neutral" }> = {
  fits: { label: "Fits", tone: "good" },
  fits_low_memory: { label: "Fits (4-bit)", tone: "warn" },
  too_big: { label: "Exceeds VRAM", tone: "bad" },
  not_checked: { label: "Estimate pending", tone: "neutral" },
};

export const SHAPE_LABELS: Record<string, string> = {
  text: "Plain text",
  messages: "Multi-turn conversations",
  "prompt-completion": "Prompt + answer pairs",
  preference: "Chosen / rejected preference pairs",
  "unpaired-preference": "Binary labeled responses",
  "prompt-only": "Prompts for RL / verification",
  tasks: "Executable agentic tasks",
};

export const TARGET_LABELS: Record<string, string> = {
  prompt: "Prompt / question",
  completion: "Target answer",
  input: "Extra input context",
  messages: "Conversation messages",
  conversations: "ShareGPT conversations",
  chosen: "Preferred answer",
  rejected: "Rejected answer",
  label: "Good / bad label",
  text: "Raw text",
  instruction: "Instruction",
  output: "Output",
  system: "System prompt",
  context: "Context",
  response: "Response",
  answer: "Expected answer",
  solution: "Reference solution",
  image: "Image",
  images: "Images list",
};

export const GOAL_OPTIONS = [
  { id: "auto", label: "Auto-detect", detail: "Match method to your dataset shape" },
  { id: "sft", label: "Learn answers (SFT)", detail: "Supervised fine-tuning on examples" },
  { id: "preference", label: "Prefer better answers (DPO)", detail: "Preference alignment on chosen/rejected pairs" },
  { id: "grpo", label: "RL / Verifier (GRPO)", detail: "Reinforcement learning with an environment or reward" },
  { id: "distill", label: "Distill from teacher", detail: "Transfer behavior from a larger teacher model" },
  { id: "reward", label: "Reward model", detail: "Train a preference scorer on chosen/rejected pairs" },
] as const;

export const BUILTIN_RL_ENVIRONMENTS = [
  { spec: "env:math-verify", label: "Math Verify (env:math-verify)", detail: "Exact symbolic & numeric math equivalence" },
  { spec: "env:python-exec", label: "Python Exec (env:python-exec)", detail: "Sandboxed Python execution & unit tests" },
  { spec: "env:tool-call", label: "Tool Call (env:tool-call)", detail: "Multi-turn calculator, search & KV tool use" },
  { spec: "env:sql-exec", label: "SQL Exec (env:sql-exec)", detail: "In-memory SQLite query equivalence" },
  { spec: "env:json-schema", label: "JSON Schema (env:json-schema)", detail: "Strict JSON & schema conformance" },
  { spec: "env:format-follow", label: "Format Follow (env:format-follow)", detail: "Verifiable instruction-following constraints" },
] as const;

export const BUILTIN_RL_REWARDS = [
  { spec: "trl:accuracy_reward", label: "TRL Accuracy Reward", detail: "Checks final answer against reference solution" },
  { spec: "format-invariants", label: "Format Invariants", detail: "Verifies structured output constraints" },
  { spec: "judge:openai/gpt-4o-mini", label: "LLM Judge (gpt-4o-mini)", detail: "Rubric-based model grading" },
] as const;

export const PRESET_OPTIONS = [
  { id: "fast", label: "Fast", detail: "Quick 20-step sanity pass" },
  { id: "balanced", label: "Balanced", detail: "1 epoch with coherent quality defaults (recommended)" },
  { id: "best", label: "Best", detail: "Multi-epoch schedule + best dev checkpoint selection" },
  { id: "low-memory", label: "Low Memory", detail: "4-bit QLoRA + paged optimizer for smaller GPUs" },
] as const;

export function describeRefusal(refusal: RefusalRecord): { title: string; body: string } {
  const entry = REFUSAL_COPY[refusal.code] ?? REFUSAL_COPY.refused;
  const rawMessage = refusal.message || refusal.reason || "";
  const body = entry.body || rawMessage || "Adjust the settings below and preview again.";
  const facts = refusal.facts;
  if (
    refusal.code === "out_of_memory" &&
    facts &&
    typeof facts.need_gib === "number" &&
    typeof facts.gpu_gib === "number"
  ) {
    return {
      title: entry.title,
      body: `${body} Estimated requirement: ${facts.need_gib} GiB vs ${facts.gpu_gib} GiB available.`,
    };
  }
  return { title: entry.title, body: rawMessage && entry.body ? `${entry.body}` : body };
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes)) return "—";
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB", "TB"];
  let value = bytes / 1024;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  return `${value.toFixed(value >= 10 ? 1 : 2)} ${units[idx]}`;
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return "—";
  const total = Math.round(seconds);
  if (total < 60) return `${total}s`;
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  if (mins < 60) return `${mins}m ${secs}s`;
  const hours = Math.floor(mins / 60);
  return `${hours}h ${mins % 60}m`;
}

export function formatRelativeTime(iso: string | null | undefined): string {
  if (!iso) return "—";
  const ts = Date.parse(iso);
  if (Number.isNaN(ts)) return iso;
  const diff = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diff < 10) return "just now";
  if (diff < 60) return `${diff}s ago`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return new Date(ts).toLocaleDateString();
}
