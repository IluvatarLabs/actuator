// The words the page shows for the core's own codes and words: a refusal's code and remedies
// (actuator/errors.py), the held-out check's outcome (the brief `actuator explain --json` prints),
// a run's phases (<run>/phases.jsonl), each listed model's fit (actuator/recipes/hardware.py
// `fits`), the data step's shapes and fields (actuator/data/rows.py), train's goals and named
// recipes, and the recipe keys (GET /v0/recipes). Each table is keyed by the core's word and
// decides nothing: a word the core sends that is not here is shown as the core wrote it.
"use strict";

const STRINGS = {
  // A refusal record's code (actuator.refusal/v1): the headline, the short phrase a run's status
  // ends with ("Stopped: not enough memory"), and the plain sentence shown in place of the
  // command line's message: what happened, why and what to do, in the page's words. {model} and
  // {examples} are the model and the examples the person chose (the record's repo_id or model
  // fact first); written {Model} or {Examples}, the words used when the page knows no name start
  // the sentence. `refused` names no cause, so it has no sentence: the command line's message,
  // the one reason known, is shown instead.
  refusal: {
    out_of_memory: ["Not enough memory", "not enough memory",
      "Training {model} with these settings needs more memory than this computer has. Choose a smaller model or " +
      "a setting that uses less memory, then try again."],
    gated_model: ["This model needs permission", "the model needs permission",
      "{Model} is gated on Hugging Face: its owner gives access to each account that asks for it. Ask for access " +
      "on its page, then sign in here with that account and try again."],
    hub_denied: ["Hugging Face did not allow it", "not allowed by Hugging Face",
      "Hugging Face would not give access to {model}: it is private or gated, or its name is wrong. Check the name; " +
      "if it is private or gated, ask for access on its page, then sign in here and try again."],
    hub_unreachable: ["Hugging Face could not be reached", "Hugging Face unreachable",
      "Actuator could not reach Hugging Face, or the download was cut off before it finished. Check the internet " +
      "connection, then try again. If everything it needs is already downloaded, Work offline in Settings runs " +
      "without a connection."],
    offline_missing: ["Not downloaded, and Actuator is offline", "offline and not downloaded",
      "Actuator is working offline, and something this needs is not downloaded on this computer. Connect to the " +
      "internet, turn off Work offline in Settings, then try again."],
    disk_full: ["Not enough disk space", "not enough disk space",
      "The disk is full. Free some space, for example by removing a downloaded model under Models, then try again."],
    columns_unknown: ["Which column is which?", "columns not recognised",
      "Actuator cannot tell which column of {examples} holds what. Say which column is which, then check them again."],
    reward_needed: ["These examples need a way to score answers", "needs a way to score answers",
      "{Examples} holds questions without answers, and training on them needs a way to score the answers your " +
      "model writes. Choose how answers are scored, or have a model on this computer write the answers first."],
    no_chat_template: ["This model has no chat format", "no chat format",
      "{Model} has no chat format to lay a conversation out with: it is a base model, not a chat one. Choose a " +
      "chat model instead."],
    export_tools_missing: ["The export tools are missing", "export tools missing",
      "The tools that make files for Ollama and LM Studio are not installed beside Actuator. Actuator's installer " +
      "adds them: from the folder you cloned, run sh scripts/install.sh --source ., giving it a new folder with " +
      "--dir or deleting actuator-env first."],
    ollama_missing: ["Ollama is not installed", "Ollama not installed",
      "Ollama is not installed on this computer. Install it from ollama.com/download, then try again."],
    refused: ["It could not go ahead", "refused"],
  },
  refusalFallback: ["It could not go ahead", "refused"],
  // The words a sentence uses when the page knows no name for what the person chose.
  unnamed: { model: "this model", examples: "your examples" },
  // A sentence of a code's numbers, shown after its plain sentence only when the record's facts
  // hold every number it names (actuator/cli/launch.py's memory refusal writes these two).
  refusalFacts: {
    out_of_memory: "By Actuator's estimate it needs at least {need_gib} GB before it holds a single example, and " +
      "the graphics card has {gpu_gib} GB.",
  },
  // A command remedy the page does itself, by the record's code: the button in place of the
  // command (signing in is what `hf auth login` does; a model writing the answers is what
  // `actuator data generate` does). Any other command is under Details.
  pageAction: {
    gated_model: "Sign In to Hugging Face",
    hub_denied: "Sign In to Hugging Face",
    reward_needed: "Have a Model Write Them",
  },
  unknownReason: "The reason isn't known.",
  // The chat's control that starts over, in the words of the refusal that tells a person to.
  newConversation: "Start a New Conversation",

  // A remedy's verb button, by its kind; `choose` by what it names.
  choose: {
    model: "Choose Another Model",
    data: "Choose Other Examples",
    reward: "Choose How Answers Are Scored",
  },

  // The held-out check's outcome (a job's `outcome`, the brief's heldout.outcome): the headline
  // on its run, its tone, and the word in the list of runs. `{unit}` is what the check held back,
  // in the core's word (audit/narrate.py _unit): "tasks" for a container task set, else
  // "examples". The list word names no unit: a job in the list does not carry its check's
  // measure. nothing_compared says "examples" as the core's sentence does; a task set never
  // reaches it (every task has a reward, or the measurement is refused).
  outcome: {
    better: ["Better at your {unit}", "good", "Better"],
    same: ["About the same", "open", "About the same"],
    worse: ["Worse at your {unit}", "bad", "Worse"],
    too_few: ["Too few {unit} to tell", "open", "Too few to tell"],
    no_change: ["No change", "open", "No change"],
    nothing_compared: ["Nothing to compare: none of the examples could be scored", "open", "Nothing to compare"],
  },

  // <run>/phases.jsonl's phase words: while it runs, and once done; for the download, a third:
  // done with no bytes to fetch, since everything it needed was in the Hugging Face cache.
  phase: {
    download: ["Downloading", "Downloaded", "Already downloaded"],
    measure_original: ["Checking the original model", "Checked the original model"],
    train: ["Training", "Trained"],
    measure_trained: ["Checking the trained model", "Checked the trained model"],
    save: ["Saving it", "Saved it"],
    // The gate's decision and the export it allows: what came of it is in the run's receipt.
    export: ["Checking whether it can be exported", "Checked whether it can be exported"],
  },

  // What the export phase came to, as the run's receipt says (its `export.performed`).
  exported: "Exported it",
  notExported: "Checked, not exported",

  // hardware.fits' fit words.
  fit: {
    fits: "Fits",
    fits_low_memory: "Fits with Use less memory",
    too_big: "Too big for this computer",
    not_checked: "Not checked",
  },

  // The data step's shapes (rows.SHAPES), in plain words.
  shape: {
    text: "plain text",
    messages: "conversations",
    "prompt-completion": "questions or instructions with their answers",
    preference: "questions, each with a better and a worse answer",
    "unpaired-preference": "answers, each marked good or bad",
    "prompt-only": "questions without answers, which train with a way to score answers",
    tasks: "tasks, each scored by its own check",
  },

  // The fields a column can be read as (rows.TARGETS), in plain words.
  target: {
    prompt: "The question or instruction",
    completion: "The answer it should learn",
    input: "Extra context for it",
    messages: "A whole conversation",
    conversations: "A whole conversation, in ShareGPT's form",
    chosen: "A better answer",
    rejected: "A worse answer",
    label: "Good or bad",
    text: "Plain text",
    instruction: "An instruction, in Alpaca's form",
    output: "Its answer, in Alpaca's form",
    system: "Instructions for the model",
    history: "Earlier turns, in Alpaca's form",
    context: "Context, in Dolly's form",
    response: "Its answer, in Dolly's form",
    tools: "The tools it may call",
    answer: "The answer a check compares with",
    check: "A check for the answer",
    solution: "The solution a check compares with",
    image: "An image",
    images: "A list of images",
  },

  // GET /v0/models' and the machine report's device class.
  device: {
    cuda: "a computer with an NVIDIA graphics card",
    mps: "a Mac with Apple silicon",
    cpu: "a computer that trains on its processor",
  },

  // train's named recipes: the plain title, and a word on what each is for; the length and
  // whether it keeps the best checkpoint are read from what the recipe sets. A named recipe not
  // listed here is shown by its own name and its `about` line.
  recipe: {
    fast: ["Quick try", "a first look"],
    balanced: ["Balanced", ""],
    best: ["Thorough", ""],
    "low-memory": ["Use less memory", "fits a bigger model on one NVIDIA graphics card"],
  },

  // train --goal's choices (the goals `actuator train --help` lists).
  goal: {
    auto: "Read from the examples",
    sft: "Learn the answers",
    preference: "Prefer the better answer",
    distill: "Learn from a teacher model",
    reward: "Learn to score answers",
  },

  // The recipe keys at depth 1: a plain label, and the group the field sits in. A key not
  // listed here sits under "Other settings" by its own name.
  keyGroups: [
    ["length", "Length"],
    ["memory", "Memory"],
    ["speed", "Speed"],
    ["quality", "Quality"],
    ["adapter", "Adapter"],
    ["method", "Method"],
    ["saving", "Saving"],
    ["passthrough", "Settings passed straight to the libraries"],
    ["other", "Other settings"],
  ],
  key: {
    "budget.epochs": ["length", "Passes over the examples"],
    "budget.steps": ["length", "Steps"],
    quantization: ["memory", "Hold the model in 4 bits"],
    "training.gradient_checkpointing": ["memory", "Recompute to save memory"],
    "training.activation_offloading": ["memory", "Keep saved activations in the computer's memory"],
    "training.max_length": ["memory", "Longest example, in tokens"],
    "training.per_device_train_batch_size": ["memory", "Examples per step"],
    "training.gradient_accumulation_steps": ["memory", "Steps added up before each update"],
    "training.expandable_segments": ["memory", "Let the graphics memory grow in place"],
    "evaluation.batch_size": ["memory", "Examples checked at a time"],
    "training.engine": ["speed", "Engine"],
    "training.padding_free": ["speed", "Join examples without padding"],
    "training.packing": ["speed", "Pack examples together"],
    "training.use_liger_kernel": ["speed", "Liger's kernels"],
    "training.use_vllm": ["speed", "Write answers with vLLM"],
    "training.vllm_mode": ["speed", "Where vLLM runs"],
    "training.device": ["speed", "Device"],
    "training.dtype": ["speed", "Precision"],
    "training.optim": ["speed", "Optimizer"],
    "training.learning_rate": ["quality", "Learning rate"],
    "training.warmup_ratio": ["quality", "Warm-up"],
    "training.lr_scheduler_type": ["quality", "Schedule"],
    "training.weight_decay": ["quality", "Weight decay"],
    "training.assistant_only_loss": ["quality", "Learn only the answers"],
    "training.select_best": ["quality", "Keep the best checkpoint"],
    "training.early_stopping_patience": ["quality", "Stop when it stops improving"],
    "training.beta": ["quality", "The method's own strength"],
    "training.distill_weight": ["quality", "Weight of the teacher"],
    "training.distill_on_policy": ["quality", "Learn from the teacher on its own answers"],
    "training.qat_scheme": ["quality", "Train for a quantized format"],
    "training.chat_template": ["quality", "Chat format to copy"],
    "training.enable_thinking": ["quality", "Thinking"],
    "transform.system_prompt": ["quality", "Instructions written into every example"],
    "evaluation.samples": ["quality", "Answers sampled per checked example"],
    "lora.r": ["adapter", "Adapter size (rank)"],
    "lora.alpha": ["adapter", "Adapter scale"],
    "lora.dropout": ["adapter", "Adapter dropout"],
    "lora.targets": ["adapter", "Layers with an adapter"],
    "training.save_steps": ["saving", "Save a checkpoint every this many steps"],
    "training.save_total_limit": ["saving", "Checkpoints to keep"],
    "training.resume_from_checkpoint": ["saving", "Continue from a checkpoint"],
    "training.report_to": ["saving", "Also send its numbers to"],
    trainer_args: ["passthrough", "TRL's training settings"],
    lora_args: ["passthrough", "PEFT's adapter settings"],
    model_args: ["passthrough", "transformers' model loading"],
    engine_args: ["passthrough", "The engine's own switches"],
  },
};
