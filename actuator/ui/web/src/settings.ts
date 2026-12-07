// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// Every `actuator train` setting comes from `GET /v0/train/options`. The screens send
// only names that list holds. The simple path binds a handful of those names to its own
// controls below; each control shows only when the server lists its name.

import type { DoctorReport, ModelsResponse, TrainOption } from "./types";

/** Names the simple path's controls bind to (each shown only when the server lists it). */
export const BIND = {
  model: "model",
  goal: "goal",
  reward: "reward",
  teacher: "teacher",
  unseen: "unseen",
  noEval: "no_eval",
  strict: "verify_export",
  quantization: "quant",
  fullFinetuning: "full_finetuning",
  gpus: "gpus",
  engine: "engine",
} as const;

/** The Advanced grid: the settings people change most, in the order the approved layout draws. */
export const ADVANCED_NAMES = [
  "learning_rate",
  "lora_r",
  "lora_alpha",
  "per_device_train_batch_size",
  "max_length",
  "engine",
  "preserve_kl",
  "adaptive_kl",
  "early_stop",
];

/** Plain names for settings people meet often; any other shows its own name in words. */
const WORDS: Record<string, string> = {
  model: "Starting model",
  goal: "What it learns",
  reward: "How answers are scored",
  teacher: "Teacher model",
  unseen: "Held back for the verdict",
  dev: "Held back to watch training",
  eval: "How it is judged",
  no_eval: "Skip the verdict",
  verify_export: "Judge the saved file",
  strict_gate: "Hold back a worse model",
  engine: "Training engine",
  learning_rate: "Learning rate",
  lora_r: "LoRA rank",
  lora_alpha: "LoRA alpha",
  lora_dropout: "LoRA dropout",
  per_device_train_batch_size: "Batch size",
  gradient_accumulation_steps: "Gradient accumulation",
  max_length: "Longest example (tokens)",
  steps: "Steps",
  epochs: "Passes over the examples",
  quant: "Model weights",
  full_finetuning: "Train every weight",
  preserve_kl: "Keep what it already knew",
  replay_mix: "Mix in general examples",
  adaptive_kl: "Adapt how much it keeps",
  early_stop: "Stop early when it plateaus",
  save_steps: "Save a checkpoint every",
  system_prompt: "Instructions",
  gpus: "Graphics cards to use",
  canary: "Check general skills too",
  judge: "Judge model",
  export: "What to save",
  low_memory: "Low memory",
};

export function optionLabel(opt: TrainOption): string {
  const word = WORDS[opt.name];
  if (word) return word;
  const text = opt.name.replace(/_/g, " ");
  return text[0].toUpperCase() + text.slice(1);
}

/** What a setting does for the person, for the settings people meet on the setup screen and in
 * Every Setting, where the command line's own help is written for programmers (library names,
 * flags). Any other setting shows the command line's help. */
const HELP: Record<string, string> = {
  model: "The model training starts from: a name on Hugging Face (owner/name) or a folder on this computer. Left empty, one that fits this computer is picked.",
  goal: "What it learns to do. Auto works it out from your examples: questions with answers are learned directly, pairs of better and worse answers teach which is better, answers marked good or bad teach from the marks, and prompts alone are practised with a score.",
  reward: "How its answers are scored when it learns by trying: a built-in scorer, a judge model, or your own function (file.py:function). Several can be given, separated by commas.",
  teacher: "The larger model it learns to imitate, when what it learns is to copy a teacher.",
  unseen: "The share of your examples kept out of training to judge the result on. Default 0.1, a tenth.",
  dev: "The share of your examples held back to watch training as it goes. Default 0.1 when the best point is kept, else none.",
  recipe: "A named setup: balanced (the default), best, fast or low-memory. A length and low-memory can be combined.",
  balanced: "The default length: one pass over your examples, three when it learns by trying, or 50 steps on a set of tasks.",
  best: "Trains longer for the best result: three passes over your examples (two for pairs of better and worse answers), keeping the best point reached.",
  fast: "A short 20-step run, to try things out quickly.",
  low_memory: "Uses less graphics memory: the model in 4-bit and memory-saving training. Combines with any length.",
  full_finetuning: "Trains every weight of the model instead of a small adapter. Needs far more memory.",
  eval: "How the trained model is judged against the original: fast (the default: scores the held-back examples and checks its answers), strict (also checks the saved file, in a separate step), none (no judging, and training uses every example), or judge:MODEL (another model compares their answers).",
  no_eval: "Skips judging it against the original, and trains on every example.",
  verify_export: "After training, also checks the saved model on its own, in a separate step. Takes longer.",
  strict_gate: "Holds the model back from export when it came out worse or its answers failed their check. Without it the model is always saved, with its verdict.",
  export: "What training saves: the adapter alone (the default, small and quick to save) or one whole model with the adapter merged in.",
  canary: "Also asks it 48 general questions, to see whether it forgot general skills.",
  judge: "Another model that compares the original's answers and the trained model's without knowing which is which.",
  preserve_kl: "Keeps its answers close to the original's while it learns, so it forgets less of what it already knew. A number such as 0.1: higher keeps it closer.",
  replay_mix: "Mixes general examples from a file of yours into training, so it keeps its general skills: the file, then the share, such as general.jsonl:0.1.",
  adaptive_kl: "How far it may drift from the original's answers: training adjusts its hold by itself to stay near that amount. A small number such as 0.05: smaller keeps it closer.",
  early_stop: "Holds back some examples to watch training, stops once its score on them has not improved for 3 checks in a row, and keeps the best point it reached.",
  steps: "How many times it updates the model. Give steps or passes over the examples, not both.",
  epochs: "How many times it goes through all your examples.",
  quant: "Loads the starting model in 4-bit to use less memory: nf4 on an NVIDIA graphics card, affine4 on a Mac.",
  learning_rate: "How big a change it makes each time it learns from a batch of examples. Higher learns faster but can break what the model already does well. Left empty, it is chosen for the kind of training.",
  lora_r: "The size of the adapter training adds to the model: larger can learn more and uses more memory. Default 16.",
  lora_alpha: "How strongly the adapter's changes count. Usually the same as LoRA rank. Default 16.",
  per_device_train_batch_size: "How many examples it learns from at once on each graphics card. Lower it if training runs out of memory.",
  gradient_accumulation_steps: "How many batches it adds together before each change: the effect of a larger batch without more memory.",
  max_length: "The longest example it reads, in tokens (a token is about three quarters of a word); longer ones are cut. When it learns by trying, the longest answer it writes.",
  engine: "The program that does the training. The default is chosen for this computer; the others are there to compare, or to work around a problem.",
  select_best: "Watches a held-back share of your examples during training and keeps the best point reached instead of the last.",
  early_stopping_patience: "With the best point kept: stops training once the score on the held-back share has not improved for this many checks.",
  save_steps: "Saves a point to resume from every this many steps, so a stopped run can go on. 0 saves none.",
  system_prompt: "Instructions added to every example that has none of its own.",
  enable_thinking: "For models that think before they answer: whether that thinking is on while it trains (off by default when it learns by trying).",
  gpus: "How many graphics cards to train on.",
  fsdp_offload: "With two or more graphics cards: keeps part of the model in the computer's memory, to fit a larger one.",
  verbose: "Prints every detail of the run in its console, instead of the short account.",
};

export function optionHelp(opt: TrainOption): string {
  return HELP[opt.name] ?? opt.help;
}

/** Request fields that are not settings: the source, the project, the run's lineage. */
const NOT_SETTINGS = new Set(["data", "columns", "out", "dry_run", "json", "overwrite", "mix_weights"]);

export function isSetting(opt: TrainOption): boolean {
  return !NOT_SETTINGS.has(opt.name);
}

export function optionMap(options: TrainOption[] | null): Map<string, TrainOption> {
  return new Map((options || []).map((o) => [o.name, o]));
}

/** The option whose flag is `--<name>`: how a named recipe (fast, best, low-memory) is sent. */
export function optionForFlag(options: TrainOption[] | null, flag: string): TrainOption | null {
  return (options || []).find((o) => o.flag === flag) ?? null;
}

/** Narrow an option's choices to what the server's computer can run (`mlx` only on Apple Silicon
 * Macs, `unsloth` only on Linux with CUDA). A value already chosen stays visible. */
export function optionForMachine(
  opt: TrainOption,
  doctor: DoctorReport | null,
  catalog: ModelsResponse | null,
  current?: unknown,
): TrainOption {
  if (opt.name !== BIND.engine || !opt.choices) return opt;
  const plat = (doctor?.platform ?? "").toLowerCase();
  const device = (doctor?.device ?? catalog?.device ?? "").toLowerCase();
  if (!plat && !device) return opt;
  const onMac = plat ? plat.includes("macos") || plat.includes("darwin") : device === "mps";
  const onAppleSilicon =
    device === "mps" || (onMac && !device && (plat.includes("arm64") || plat.includes("aarch64")));
  const onLinux = plat ? plat.includes("linux") : false;
  const hasCuda = device === "cuda";
  const kept = opt.choices.filter((c) => {
    if (current !== undefined && String(current) === c) return true;
    if (c === "mlx") return onAppleSilicon;
    if (c === "unsloth") return (onLinux && hasCuda) || (!plat && hasCuda);
    return true;
  });
  return kept.length === opt.choices.length ? opt : { ...opt, choices: kept };
}

/** A typed value in the option's own type; undefined means "back to its default". */
export function parseValue(opt: TrainOption, raw: string | boolean): unknown {
  if (opt.type === "switch") {
    // `--x/--no-x` takes false as well as true; the default itself is not sent.
    const on = raw === true;
    return on === (opt.default === true) ? undefined : on;
  }
  const text = String(raw).trim();
  if (!text) return undefined;
  if (opt.type === "number") {
    const n = Number(text);
    return Number.isFinite(n) ? n : text;
  }
  return text;
}

export function showValue(value: unknown): string {
  if (value === undefined || value === null) return "";
  if (typeof value === "boolean") return value ? "On" : "Off";
  if (Array.isArray(value)) return value.map(showValue).join(", ");
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

/** Only the names the server lists go into a request. */
export function listedValues(
  values: Record<string, unknown>,
  options: TrainOption[] | null,
): Record<string, unknown> {
  const listed = optionMap(options);
  const out: Record<string, unknown> = {};
  for (const [name, value] of Object.entries(values)) {
    if (value !== undefined && listed.has(name)) out[name] = value;
  }
  return out;
}

export function groupOptions(options: TrainOption[]): [string, TrainOption[]][] {
  const groups = new Map<string, TrainOption[]>();
  for (const opt of options) {
    if (!isSetting(opt)) continue;
    const key = opt.group || "Other";
    groups.set(key, [...(groups.get(key) || []), opt]);
  }
  return Array.from(groups.entries());
}

/** The command line's sections of `actuator train --help`, in the words the screens use. */
const GROUP_WORDS: Record<string, string> = {
  options: "The run",
  "evaluation & export": "Judging and saving",
  "optional ML-native control (omitted when not passed; zero calibration passes)": "Steering training",
  "recipe keys": "Training details",
};

export function groupTitle(group: string): string {
  if (GROUP_WORDS[group]) return GROUP_WORDS[group];
  const text = group.replace(/[_-]+/g, " ").trim();
  return text ? text[0].toUpperCase() + text.slice(1) : "Other";
}
