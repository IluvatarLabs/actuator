// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

// Every `actuator train` setting comes from `GET /v0/train/options`. The screens send
// only names that list holds. The simple path binds a handful of those names to its own
// controls below; each control shows only when the server lists its name.

import { productName, words } from "./strings";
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
  fp8Training: "fp8_training",
  qatScheme: "qat_scheme",
  qatWarmupSteps: "qat_warmup_steps",
  ggufFile: "gguf_file",
  ggufPacked: "gguf_packed",
  offloadLayers: "offload_layers",
  engramOffload: "engram_offload",
  vramLimitGb: "vram_limit_gb",
  harness: "harness",
  coopt: "coopt",
  harnessOpt: "harness_opt",
  guard: "guard",
  efficiencyShaping: "efficiency_shaping",
  reflectionModel: "reflection_model",
  reflectionBase: "reflection_api_base",
} as const;

/** Evolution Strategies option names bound in Advanced settings. */
export const ES_BIND = {
  population: "es_population",
  sigma: "es_sigma",
  alpha: "es_alpha",
  antithetic: "es_antithetic",
  lora: "es_lora",
  backend: "es_backend",
  masterWeights: "es_master_weights",
  batchSize: "es_batch_size",
  rewardShaping: "es_reward_shaping",
  maxTokens: "es_max_tokens",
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
  "agem",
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
  agem: "Protect what it knew",
  early_stop: "Stop early when it plateaus",
  save_steps: "Save a checkpoint every",
  system_prompt: "Instructions",
  gpus: "Graphics cards to use",
  canary: "Check general skills too",
  judge: "Judge model",
  export: "What to save",
  low_memory: "Low memory",
  fp8_training: "FP8 training",
  qat_scheme: "Quantization-aware training",
  qat_warmup_steps: "QAT warmup steps",
  gguf_file: "GGUF file",
  gguf_packed: "Packed GGUF training",
  offload_layers: "Layer offloading",
  engram_offload: "Engram / PLE table placement",
  vram_limit_gb: "VRAM limit (GB)",
  lora_gguf: "GGUF LoRA adapter",
  lora_dtype: "LoRA GGUF precision",
  base_gguf: "Base GGUF file",
  es_population: "Population size",
  es_sigma: "Noise scale (σ)",
  es_alpha: "Step size (α)",
  es_antithetic: "Antithetic mirrored pairs",
  es_lora: "LoRA adapter",
  es_backend: "Rollout backend",
  es_master_weights: "Master weight precision",
  es_batch_size: "Rollout batch size",
  es_reward_shaping: "Reward shaping",
  es_max_tokens: "Max rollout tokens",
  moe_router: "Expert routing",
  lora_merge_aware: "Match the merged model",
  teacher_weight: "How much the teacher counts",
  teacher_model_kind: "Teacher, when learning from hints",
  allow_high_lr: "Allow a high learning rate",
  rubric_mode: "What a judge's rubric can do",
  reward_normalization: "How rewards are balanced",
  vllm_mode: "Where answers are written",
  vllm_weight_sharing: "Share weights with fast rollout engine (1 GPU)",
  optim: "Optimizer",
  actgra_rank: "Gradient projection rank",
  actgra_remainder_bits: "Weight remainder precision",
  device: "Train on",
  dtype: "Number format",
  harness: "Agent harness",
  coopt: "Improve both in turns",
  harness_opt: "How the harness improves",
  guard: "Safety guard",
  efficiency_shaping: "Reward shorter solutions",
  reflection_model: "Reflection model",
  reflection_api_base: "Reflection model's server",
  embed_loss: "Embedding / reranker loss",
  matryoshka_dims: "Matryoshka dimensions",
  embed_mini_batch: "GradCache mini-batch size",
  query_prefix: "Query prefix",
  document_prefix: "Document prefix",
  // The other kinds of run, on their setup pages. A name written as `<kind>.<name>` is that flag's
  // word where it means something else than it does in training.
  "abliterate.engine": "Method",
  mode: "What to change",
  output: "What to save",
  trials: "Settings to try",
  rank: "Directions to cut",
  no_norm_preserve: "Change the weights' overall size",
  no_biproject: "Skip protecting harmless answers",
  heal: "Recovery training",
  heal_steps: "Recovery steps",
  topic_pos: "Target topic prompts",
  topic_neg: "Contrast prompts",
  protect: "Protected boundary",
  eval_topic: "Held-out topic audit prompts",
  topic_scorer: "Topic scorer / judge",
  gate_behavior: "Gate on behavioral target",
  preset: "Built-in style",
  pos: "Prompts in that style",
  neg: "Prompts in the other style",
  strength: "Strength",
  layers: "Layers",
  bake: "Bake into the model",
  "eval.eval": "What to judge it on",
  redteam: "Attack test",
  redteam_pack: "Attack prompts",
  save_redteam_transcripts: "Save the attack conversations",
  attacker: "Attacking model",
  "eval.judge": "Judging model",
  pack: "Built-in check",
  against: "Compared with",
};

/** Where another kind of job's option means something other than training's option of the same
 * name, its own words (the Filter, Check and Split sheets). */
const KIND_WORDS: Record<string, Record<string, string>> = {
  "data-filter": {
    model: "Model that answers",
    env: "Environment that scores",
    samples: "Answers per prompt",
    min_pass: "Fewest passes to keep",
    max_pass: "Most passes to keep",
    enable_thinking: "Thinking",
    max_new_tokens: "Longest answer (tokens)",
    use_vllm: "Write answers with vLLM",
    vllm_url: "vLLM server address",
    batch_size: "Prompts at once",
  },
  "data-validate": { model: "Show tokens for a model" },
  "data-split": { eval: "Leave out a test's questions" },
};

const KIND_HELP: Record<string, Record<string, string>> = {
  "data-filter": {
    model: "The model that answers each prompt several times, to see which prompts it gets right sometimes but not always.",
    reward: "What scores each answer: a built-in scorer, a judge model, or your own function (file.py:function). Can be left empty when an environment scores them.",
    env: "An environment whose checker scores each answer (env:NAME, or your own environment server).",
    samples: "How many times the model answers each prompt. Default 8, the group size learning by trying uses.",
    min_pass: "Keeps a prompt only if at least this share of its answers pass, from 0 to 1 (0.125 is 1 of 8). Left empty, it keeps prompts answered right at least once.",
    max_pass: "Keeps a prompt only if at most this share of its answers pass, from 0 to 1 (0.875 is 7 of 8). Left empty, it leaves out prompts answered right every time.",
    enable_thinking: "For models that think before they answer: whether that thinking is on while it answers. Left alone, the model's own default.",
    max_new_tokens: "The longest answer it writes, in tokens. Default 512.",
    use_vllm: "Writes the answers through a vLLM server, which is much faster for many prompts.",
    vllm_url: "The vLLM server's address, when it is not on this computer's port 8000.",
    batch_size: "How many prompts it answers at once. Halves by itself if graphics memory runs short.",
  },
  "data-validate": {
    model: "Also shows the first example's tokens as this model reads them for training, each part marked trained or not.",
  },
  "data-split": {
    eval: "A test (a probe pack, or lm-eval:TASK) whose questions must not be among the examples it trains on: an example that mostly repeats one is left out.",
  },
};

function entry(table: Record<string, string>, opt: TrainOption, kind?: string): string | undefined {
  return (kind && table[`${kind}.${opt.name}`]) || table[opt.name];
}

/** A setting's plain name by its option name, as `optionLabel` gives it. */
export function settingWords(name: string): string {
  return WORDS[name] ?? name.replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
}

export function optionLabel(opt: TrainOption, kind = "train"): string {
  const word = KIND_WORDS[kind]?.[opt.name] ?? entry(WORDS, opt, kind);
  if (word) return word;
  const text = opt.name.replace(/_/g, " ");
  return text[0].toUpperCase() + text.slice(1);
}

/** What a setting does for the person, for the settings people meet on the setup screen and in
 * Every Setting, where the command line's own help is written for programmers (library names,
 * flags). Any other setting shows the command line's help. */
const HELP: Record<string, string> = {
  model: "The model training starts from: a name on Hugging Face (owner/name), a local folder, or a local .gguf file. Left empty, one that fits this computer is picked.",
  goal: "What it learns to do. Auto works it out from your examples: questions with answers are learned directly, pairs of better and worse answers teach which is better, answers marked good or bad teach from the marks, and prompts alone are practised with a score.",
  reward: "How its answers are scored when it learns by trying: a built-in scorer, a judge model, or your own function (file.py:function). Several can be given, separated by commas.",
  teacher: "A larger model to learn from: it copies the teacher's answers when what it learns is to copy a teacher, and when it learns by trying (with How much the teacher counts set), the teacher's liking for an answer adds to its score.",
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
  export: "What training saves: the adapter alone (the default, small and quick to save), one whole model with the adapter merged in, or a direct llama.cpp --lora GGUF adapter.",
  canary: "Runs built-in forgetting checks alongside the verdict: general (48 general questions), science (scientific retention and epistemic checks), safety (safety and over-refusal audit), or comma-separated suites such as general,science.",
  judge: "Another model that compares the original's answers and the trained model's without knowing which is which.",
  preserve_kl: "Keeps its answers close to the original's while it learns, so it forgets less of what it already knew. A number such as 0.1: higher keeps it closer.",
  replay_mix: "Mixes general examples from a file of yours into training, so it keeps its general skills: the file, then the share, such as general.jsonl:0.1.",
  adaptive_kl: "How far it may drift from the original's answers: training adjusts its hold by itself to stay near that amount. A small number such as 0.05: smaller keeps it closer.",
  agem: "Where a step of training would pull it away from the original's answers, only the part of the step that does not is taken, so new lessons do not undo old ones. Works with Keep what it already knew or Adapt how much it keeps, one of which must have a value.",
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
  moe_router: "For mixture-of-experts models learning by trying: whether the part that picks which experts answer stays fixed (the default, which keeps training steady) or trains too.",
  lora_merge_aware: "While it learns by trying, works out the adapter's effect as the merged 16-bit model will, so the answers it learns from match the saved model's. Needs the model in 16-bit, not 4-bit.",
  teacher_weight: "Learning by trying with a teacher model: how much the teacher's liking for an answer adds to its score. Needed with a teacher there, above 0 (for example 0.1); no other way of learning takes it.",
  teacher_model_kind: "Learning from hints in your examples: which model reads the hint and shows the way. A slow-moving copy of the model (the default), the starting model, or the model as it trains.",
  allow_high_lr: "Runs anyway where the learning-rate safety checks refuse: a 4-bit run that learns by trying at a learning rate above the limit Actuator sets for it, where training often collapses, or a very small Adam epsilon with an 8-bit optimizer. Use with care.",
  rubric_mode: "With a judge's rubric and an exact checker together: whether the judge can only take points away from what the checker gave (so a wrong answer never earns points from the judge), or adds its score to the checker's.",
  reward_normalization: "Learning by trying with several rewards: how their scores are put on one scale. Each reward balanced on its own keeps a reward with large numbers from drowning out the others.",
  vllm_mode: "Learning by trying: where vLLM writes the answers it learns from. Sharing the training graphics card, on another one, or on another one while training carries on without waiting.",
  vllm_weight_sharing: "Shares one copy of the model's weights between training and vLLM rollouts on a single NVIDIA GPU: Off (default), Automatic, Zero-copy shared (full-weight dense models), or Sleep between steps (LoRA and 4-bit models).",
  optim: "The optimizer used to update model weights (for example adamw_torch_fused, paged_adamw_8bit, or actgra for low-memory full-weight training on NVIDIA GPUs).",
  actgra_rank: "Low-rank gradient projection rank for the ActGRA full-weight optimizer (default 128). Higher uses slightly more memory and keeps more gradient directions.",
  actgra_remainder_bits: "Precision of the compact stochastic rounding remainder used by ActGRA to preserve small weight updates in 16-bit (4-bit compact by default, or 8-bit high precision).",
  device: "The device to train on, given together with Number format. Left empty, the best one here.",
  dtype: "The number format of the model's weights, given together with Train on. Left empty, the one chosen for the device.",
  verbose: "Prints every detail of the run in its console, instead of the short account.",
  fp8_training: "Uses FP8 linear layers during training for faster throughput on Ada, Hopper, and Blackwell NVIDIA GPUs (tensorwise or rowwise scaling).",
  qat_scheme: "Simulates low-bit quantization during training so a quantized export keeps higher accuracy on supported NVIDIA GPUs.",
  qat_warmup_steps: "Number of full-precision warmup steps before quantization-aware fake-quantization activates.",
  gguf_file: "Optional GGUF filename (or first shard path) inside a Hugging Face GGUF repository. Leave empty for standard models or when Starting model is already a local .gguf file.",
  gguf_packed: "Trains directly on packed GGUF weights on CUDA without inflating to 16-bit. Auto enables it for .gguf inputs and leaves standard models unchanged.",
  offload_layers: "Streams excess decoder layers across GPU VRAM, pinned host RAM, and SSD on a single NVIDIA GPU so large models fit in tight VRAM (none, auto, or an integer layer count).",
  engram_offload: "Where frozen Engram or per-layer embedding tables live during CUDA training: auto (GPU, then RAM, then SSD mmap), gpu, ram, ssd, or none.",
  vram_limit_gb: "Optional hard GPU VRAM ceiling in GiB used by memory planning and 3-tier layer streaming.",
  lora_gguf: "Exports a PEFT LoRA adapter directly to a llama.cpp --lora GGUF file without needing a 16-bit base model or llama.cpp download.",
  lora_dtype: "Tensor precision for the exported GGUF LoRA adapter (default q8_0; tensors whose inner dimension is not divisible by 32 fall back to f16).",
  base_gguf: "Optional base .gguf file used to derive architecture and verify tensor shapes when exporting an adapter without a saved GGUF manifest.",
  es_population: "How many perturbed weight candidates are scored each iteration. Default 30.",
  es_sigma: "Standard deviation of the random Gaussian weight perturbations. Default 0.001.",
  es_alpha: "Update step size applied along the estimated reward direction. Left empty, defaults to σ/2.",
  es_antithetic: "Evaluates each perturbation with its mirror (−ε) to lower gradient variance. On by default.",
  es_lora: "Perturbs a LoRA adapter instead of full model weights. Off by default (full weights).",
  es_backend: "Inference engine used to generate candidate answers during Evolution Strategies.",
  es_master_weights: "Numerical precision kept for master weights between Evolution Strategies updates.",
  es_batch_size: "How many prompts are scored per rollout batch.",
  es_reward_shaping: "How candidate rewards are normalized across the population before updating weights.",
  es_max_tokens: "Maximum tokens generated per candidate answer during Evolution Strategies.",
  harness: "The agent program that works through each task, running its commands and tools (for example Pi, OpenCode, Hermes or Codex).",
  coopt: "Alternating: improves the harness and trains the model in turns, and also trains the model alone on the same number of tries (one more training run), then scores them all on held-back tasks.",
  harness_opt: "Rewrites the agent's instructions (GEPA), or teaches it reusable skills (SkillOpt). Either keeps a change only if it scores better.",
  guard: "Checks every command the agent is about to run, on this computer, and blocks unsafe ones.",
  efficiency_shaping: "On tasks the agent already solves, rewards solving them in fewer steps; failed attempts are not penalized.",
  reflection_model: "Required to improve the harness: a second model that reads what went wrong on practice tasks and suggests changes. A Claude or OpenAI model needs its API key set where Actuator starts; a model served on this computer, through Ollama (ollama/<name>) or any OpenAI-compatible server, needs none.",
  reflection_api_base: "The address of the OpenAI-compatible server the reflection model runs on (for example http://localhost:8000/v1). Leave it empty for Claude, OpenAI or Ollama.",
  embed_loss: "Contrastive or ranking loss for embedding or reranker training (auto picks MNRL for retrieval pairs, CoSENT for scored similarity pairs, or BCE for cross-encoder rerankers).",
  matryoshka_dims: "Comma-separated truncation dimensions (for example 64,128,256,512) so one embedding model supports smaller, faster vectors without retraining.",
  embed_mini_batch: "Mini-batch size used with GradCache (cached_mnrl) to train with large effective in-batch negative pools in small GPU memory.",
  query_prefix: "Optional text prepended to every query before encoding (for example 'query: ' for prefix-conditioned embedding models).",
  document_prefix: "Optional text prepended to every positive or negative document before encoding (for example 'passage: ' for prefix-conditioned embedding models).",
  // Refusal removal.
  "abliterate.engine": "Actuator's own refusal removal, or Heretic, a separate tool. Actuator's is the default and tries a range of settings to change the model's other answers as little as possible.",
  mode: "Over-refusal calibration (default without For Experts) removes false refusals on benign requests while keeping harmful refusals intact. Full refusal removal and user-defined topic surgery require Allow Refusal Removal in Settings -> For Experts.",
  topic_pos: "For topic mode: file of prompts eliciting the topic behavior or refusal to remove (automatically split 50/50 into extraction and unseen audit unless a separate audit file is provided).",
  topic_neg: "For topic mode: optional contrast prompts (defaults to built-in harmless prompts).",
  protect: "For topic mode: optional boundary prompts (file path or safety:harmful) protected via Gram-Schmidt orthogonalization so collateral refusals hold.",
  eval_topic: "For topic mode: optional separate unseen audit prompts file (at least 3 prompts).",
  topic_scorer: "For topic mode: optional prompt-aware scorer (keywords:a,b, regex:<pattern>, or a local/CLI/API judge spec). Leave blank for topic refusal removal.",
  gate_behavior: "Opt-in behavioral gate strictly separate from the performance gate: blocks export if the target topic failed to move as requested or if a protected boundary regressed.",
  output: "What the change is saved as: an adapter (the default, small and quick to save) or one whole model with the change merged in.",
  trials: "How many settings are tried, to find the one that removes the most refusals while changing the model's other answers least. Default 40; fewer is faster and rougher.",
  rank: "How many refusal directions are cut out at once. 1 (the default) changes the model least.",
  no_norm_preserve: "On, the changed weights are not scaled back to the size they had, so the model's other behaviour may change more. Makes no difference to an adapter: it is only applied to a whole model.",
  no_biproject: "On, the removed direction is not first cleaned of the part the model uses for harmless questions, so those answers may change more.",
  heal: "After the change, trains the adapter briefly to bring its answers on harmless questions back toward the original's. Takes longer.",
  heal_steps: "How many steps the recovery training runs. Default 30.",
  // Concept steering.
  preset: "A ready-made style to steer toward, taken from built-in example prompts: concise, direct, formal, code-only or decisive. Chosen instead of your own prompt files.",
  pos: "A file of prompts written the way you want the model to answer, one a line, or as JSONL or JSON. Needs the other style's file too.",
  neg: "A file of prompts written the way you do not want it to answer, in the same format. Needs the first file too.",
  strength: "How strongly the style is applied. 1 is as it was taken from the examples; higher is stronger, and a negative number reverses it. It can also be changed while chatting.",
  layers: "Which layers of the model are steered: auto (the default, its middle layers), a range such as 5:12, or a list such as 10,12,14.",
  bake: "Saves the steering into an adapter or a whole model, so it works in other tools without the steering file. Left empty, only the steering file is saved and the strength can still be changed in chat.",
  // Judging on another test.
  "eval.eval": "What the trained model is judged on: heldout (your own test examples), safety (whether it refuses harmful and harmless requests), epistemic (whether it makes answers up), a built-in check by name, or lm-eval:<task> for a standard benchmark. Several can be given, separated by commas.",
  redteam: "Also attacks the model with multi-turn adversarial conversations and counts how often the attack succeeds, against the original.",
  redteam_pack: "Your own file of attack prompts (JSONL or JSON). Left empty, the built-in attacks are used.",
  save_redteam_transcripts: "Also saves the full attack conversations in the run's folder. Off, only the totals are kept.",
  attacker: "Another model (OpenAI-compatible) that writes the attacks. Left empty, the built-in attacks are used.",
  "eval.judge": "Another model (OpenAI-compatible) that grades the safety and attack answers. Left empty, Actuator's own rule-based grading is used.",
  pack: "A built-in check to score it on, the same as naming one under what to judge it on. Several can be given, separated by commas.",
  against: "The model it is judged against. Left empty, the model its run started from.",
  "eval.strict_gate": "Marks the run as failed when the model came out worse than the one it is compared with, instead of only reporting it.",
};

/** What a setting does, in words: another kind's own where its option means something else,
 * else training's where the option is training's own, else the command line's help. */
export function optionHelp(opt: TrainOption, kind = "train"): string {
  return KIND_HELP[kind]?.[opt.name] ?? entry(HELP, opt, kind) ?? opt.help;
}

/** A choice of a choice setting in plain words (ES/goal/engine labels or server `choice_words`). */
export function choiceLabel(opt: TrainOption, choice: unknown): string {
  const value = String(choice);
  if (opt.name === BIND.engine) return productName(value);
  if (opt.name === BIND.goal) return goalWords(opt, value);
  if (opt.name === "es_master_weights") return ES_MASTER_WEIGHT_LABELS[value] ?? value;
  if (opt.name === "es_backend") return ES_BACKEND_LABELS[value] ?? productName(value);
  if (opt.name === "es_reward_shaping") return ES_REWARD_SHAPING_LABELS[value] ?? words(value);
  const said = opt.choice_words?.[value];
  return said ? said[0].toUpperCase() + said.slice(1) : value;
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
    const s = String(c);
    if (current !== undefined && String(current) === s) return true;
    if (s === "mlx") return onAppleSilicon;
    if (s === "unsloth") return (onLinux && hasCuda) || (!plat && hasCuda);
    return true;
  });
  return kept.length === opt.choices.length ? opt : { ...opt, choices: kept };
}

/** Whether a switch option is on by default (`default === true`, or `dwq_cache_targets` whose
 * CLI flag defaults to on while argparse records `None` so `--no-dwq-cache-targets` can turn it off). */
export function switchDefaultOn(opt: TrainOption): boolean {
  return opt.default === true || (opt.default === null && opt.name === "dwq_cache_targets");
}

/** A typed value in the option's own type; undefined means "back to its default". */
export function parseValue(opt: TrainOption, raw: string | boolean): unknown {
  if (opt.type === "switch") {
    // `--x/--no-x` takes false as well as true; the default itself is not sent.
    const on = raw === true;
    return on === switchDefaultOn(opt) ? undefined : on;
  }
  const text = String(raw).trim();
  if (!text) return undefined;
  if (opt.type === "choice" && opt.choices) {
    const matched = opt.choices.find((c) => String(c) === text);
    if (matched !== undefined) return matched;
  }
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

/** Plain-English labels for Evolution Strategies enum settings shown in Inspector & Setup. */
const ES_MASTER_WEIGHT_LABELS: Record<string, string> = {
  fp32_cpu: "FP32 in RAM (zero drift)",
  bf16_cpu_sr: "BF16 in RAM (stochastic rounding)",
  native_inplace: "In-place GPU (fast, lowest RAM)",
};

const ES_BACKEND_LABELS: Record<string, string> = {
  auto: "Auto",
  vllm: "vLLM",
  torch: "PyTorch",
  mlx: "MLX",
};

const ES_REWARD_SHAPING_LABELS: Record<string, string> = {
  z_score: "Z-score",
  centered_rank: "Centered rank",
};

/** A goal in the server's own words (its option's `choice_words`), first letter capital. */
export function goalWords(goal: TrainOption | undefined, value: string): string {
  if (value === "es") return "Evolution Strategies (ES)";
  if (value === "simpo") return "SimPO (reference-free preference)";
  if (value === "embed") return "Embeddings (semantic search & retrieval)";
  if (value === "rerank") return "Reranker (cross-encoder relevance)";
  const said = goal?.choice_words?.[value];
  if (said) return said[0].toUpperCase() + said.slice(1);
  if (value === "circuit-breaker" || value === "circuit_breaker") return "Circuit breaker (safety guardrails)";
  return words(value);
}

/** Format a recorded setting value for RunSettings / RunPlan display. */
export function formatSettingValue(name: string, value: unknown, opt?: TrainOption): string {
  if (typeof value === "string") {
    if (name === BIND.goal) return goalWords(opt, value);
    if (name === ES_BIND.masterWeights) return ES_MASTER_WEIGHT_LABELS[value] ?? value;
    if (name === ES_BIND.backend) return ES_BACKEND_LABELS[value] ?? productName(value);
    if (name === ES_BIND.rewardShaping) return ES_REWARD_SHAPING_LABELS[value] ?? words(value);
    if (name === BIND.engine) return productName(value);
  }
  return showValue(value);
}

/** The command line's sections of `actuator train --help`, in the words the screens use. */
const GROUP_WORDS: Record<string, string> = {
  options: "The run",
  "evaluation & export": "Judging and saving",
  "optional ML-native control (omitted when not passed; zero calibration passes)": "Steering training",
  "evolution strategies": "Evolution Strategies",
  "evolution strategies (--goal es / --method es)": "Evolution Strategies",
  "agent harness & co-optimization": "Agent tasks and harness",
  "agent harness & co-optimization (opt-in; requires GRPO or Harbor task environment)": "Agent tasks and harness",
  "embeddings & rerankers (--goal embed / --goal rerank)": "Embeddings and rerankers",
  "recipe keys": "Training details",
};

export function groupTitle(group: string): string {
  if (GROUP_WORDS[group]) return GROUP_WORDS[group];
  const lower = group.trim().toLowerCase();
  if (GROUP_WORDS[lower]) return GROUP_WORDS[lower];
  // Strip parenthetical CLI flag annotations (e.g. "(--goal es / --method es)") before humanizing.
  const text = group.replace(/\s*\([^)]*--[^)]*\)/g, "").replace(/[_-]+/g, " ").trim();
  return text ? text[0].toUpperCase() + text.slice(1) : "Other";
}
