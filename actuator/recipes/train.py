"""``actuator train``: a model, data and a goal in; an ordinary recipe out.

The flags compile into the existing recipe grammar. Every value the user did not
type is written with the reason it was chosen as a comment, and the CLI runs the
written file through the same ``run_recipe`` path as ``actuator run``, so a
``train`` run and an ``actuator run`` of its recipe are one run. The rows go
through the data step first (:mod:`actuator.data`): a Hub dataset is read at its
pinned revision; the columns are read through ``--columns`` (exactly the columns it names)
when it is given; every row is mapped to one TRL format, which decides the method under
``--goal auto`` (prompts alone train GRPO, scored by ``--reward`` or by the reward the columns
name, ``probes.reward.default_for``); ``--system-prompt`` written into the rows; split into
train, unseen and (for ``training.select_best``, or ``--dev``) development rows by a recorded
seed, each dataset on its own when several are given and then mixed (``--mix-weights``),
written before the recipe is checked, so the check reads the split the run trains on;
checked against the gate's prompts; the run trains on the training split. With no
``--model``, the model is the one :mod:`actuator.recipes.hardware` picks for this
machine from ``actuator/ui/models.json``. A per-device batch ``train`` chose is fitted to this
machine's GPUs by the memory estimate, with the accumulation raised to keep the rows per step,
and where no batch fits in 16 bits ``--low-memory``'s levers are written (:func:`_fit_memory`);
a value the user typed is written as typed. Base tier (stdlib, pyyaml, the
schema): the machine is asked through :mod:`actuator.recipes.hardware` and injected callables,
never by importing torch here.
"""

from __future__ import annotations

import math
import re
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from actuator.data.cli import SPLIT_DEFAULTS
from actuator.data.rows import (
    GOAL_KINDS,
    Validated,
    hub_parts,
    hub_validated,
    mix,
    parse_columns,
    split,
    validate,
    with_system_prompt,
    write_split,
)
from actuator.errors import ActuatorRefusal
from actuator.eval.spec import HELDOUT
from actuator.recipes import hardware, named
from actuator.recipes.flows import local_dataset_path, looks_like_local_dataset_path
from actuator.recipes.schema import (
    ASYNC_IMPORTANCE_SAMPLING_MODE,
    DENSE_UNSCALED_MODEL_TYPES,
    ENGINE_KINDS,
    FAST_PATH_PARTS,
    MLX_REFUSED,
    TOGGLE_KINDS,
    TrainingSettings,
    hub_source,
    parse_recipe,
    steps_for_epochs,
    training_defaults,
)

__all__ = [
    "DEFAULT_EVAL",
    "EXAMPLE",
    "FULL_FINETUNING_WHY",
    "GOALS",
    "RECIPE_FILENAME",
    "compile_train",
    "render_recipe",
    "settings",
]

GOALS = ("auto", *GOAL_KINDS)  # --goal: auto, or a goal the data step's one table names
_AUTO = {"preference": "dpo", "unpaired-preference": "kto", "prompt-only": "grpo", "tasks": "grpo"}
"""--goal auto: the data step's shape -> the method; every other shape trains SFT."""
_RULE = (
    "a reward -> RL (GRPO), preference pairs -> DPO, unpaired labels -> "
    "KTO, otherwise SFT; when in doubt, SFT"
)
DEFAULT_EVAL = HELDOUT
"""The gate ``train`` writes when ``--eval`` is not given: the user's own unseen rows; a pack
and ``lm-eval:<task>`` stay available by name."""
RECIPE_FILENAME = "recipe.yaml"
EXAMPLE = "example:"
"""``--data example:<name>``: a dataset shipped in the wheel (``actuator/examples``)."""

# Written into every recipe: key -> (value, why it was chosen).
_ALWAYS: dict[str, tuple[Any, str]] = {
    "run.seed": (0, "the schema's documented default"),
    "transform.backend": (
        "trl",
        (
            "training runs here, on this machine; trl is the only value this key takes, and "
            "training.engine chooses the engine"
        ),
    ),
    "guardrails": (
        ["nan_halt"],
        "halts the run on a non-finite gradient (a NaN or an infinity) instead of training on",
    ),
    "compute": ("local", "this machine"),
}
_DISTILL_TEMPERATURE = 2.0
_DISTILL_WEIGHT = 0.25
_ON_POLICY_TEMPERATURE = 1.0
"""TRL 1.14.2's ``DistillationConfig.temperature`` default (``distillation_config.py:245-246``):
on-policy distillation samples the student's answers at it."""
_ON_POLICY_SHAPES = ("prompt-only", "prompt-completion")
"""The rows on-policy distillation trains on: TRL 1.14.2's ``DistillationTrainer`` reads a
``prompt`` column (``distillation_trainer.py:339``, ``:868``) and samples the answers itself."""
_ACTUATOR_WHY = (
    "Actuator's own engine, which train writes on an NVIDIA GPU for every method: TRL's "
    "trainer for the method with Actuator's fast path on ("
    + ", ".join(FAST_PATH_PARTS)
    + "), each part running where it applies and the receipt saying which ran; "
    "--engine-args '{\"fused_lora\": false}' switches one off, --engine trl trains on TRL "
    "alone and --engine unsloth on Unsloth where it is installed"
)
_PADDING_FREE_WHY = (
    "the actuator engine's default for SFT: each micro-batch's rows joined into one sequence, "
    "each row attending only to its own tokens, so no padded position is computed, and every "
    "row still truncated to training.max_length where one is set; --no-padding-free pads each "
    "batch to its longest row instead"
)
_SFT_LIGER_WHY = (
    "the actuator engine's default for SFT where Liger runs: Liger's rotary kernel, and its "
    "RMSNorm where the engine's own (engine_args.fused_norm) is not active; "
    "--no-use-liger-kernel switches them off"
)
_VISION_REFUSED = {
    "training.packing": "packing",
    "training.padding_free": "padding-free batching",
    "training.assistant_only_loss": "assistant-only loss",
}
"""The recipe keys TRL 1.14.2's vision path refuses on rows with images
(``sft_trainer.py:1060-1082``; the fourth it refuses, truncation that keeps the end, has no recipe
key and ``train`` writes it for no run): ``train`` writes none of them for such rows, whatever its
engine or a named recipe would otherwise write."""
_VISION_WHY = (
    "TRL's vision path refuses {} on rows with images (TRL 1.14.2 sft_trainer.py:1060-1082)"
)
_GRPO_MEDIAN_RUNS = "three runs"
_VLLM_SPEED = (
    "GRPO without vLLM generates several times slower: on an RTX 3090, a "
    "Qwen/Qwen2.5-0.5B-Instruct GRPO step (gsm8k, 8 generations of up to 512 tokens) took a median "
    "12.5154 s in TRL 1.9.2's own GRPOTrainer, generating with transformers' generate, and "
    f"1.7824 s in Actuator on TRL 1.14.2 with vLLM colocated ({_GRPO_MEDIAN_RUNS} each), two "
    "measurements on different TRL versions, so the ratio is indicative"
)
_GRPO_VLLM_WHY = (
    f"picked with vLLM generating beside training, so its training and vLLM's copy of it both "
    f"fit, because {_VLLM_SPEED}; --no-use-vllm picks the largest model "
    f"that fits without it"
)
"""Why ``train``'s default model for GRPO is picked with vLLM on where vLLM runs here."""
_ASYNC_WHY = (
    "--gpus 2 on GRPO: one training process on the first GPU while vLLM's server on the second "
    "generates the next batch (TRL's importance-sampling correction weighs the answers sampled "
    "by weights one step behind), the fastest of the three ways two GPUs train it, as measured "
    "on LoRA GRPO of Qwen/Qwen2.5-0.5B-Instruct on GSM8K on two RTX PRO 6000 GPUs: at 8 rows per "
    "optimizer step, a median step of 0.9183 s, against 1.1445 s with the server alone "
    "(vllm_mode: server) and 1.1799 s for TRL's default, vLLM colocated in each of two training "
    "processes (three runs each, the held-out reward apart in no pair); at 16 rows per optimizer "
    "step, what train writes for it with nothing typed, a median step of 1.078 s against "
    "colocate's 1.269 s, and about 291 s against 307 s from launch to the end of three passes "
    "(one 60-step run each: the steady step times 171 plus the run's start-up); Axolotl "
    "trains the same overlap when asked (async_prefetch), and "
    "Prime Intellect's trainer is built around it; vLLM's server takes most of the second GPU "
    "(its own default share, 0.92); actuator run runs this recipe again with no --gpus, and "
    "--vllm-mode colocate trains on both GPUs as TRL does"
)
"""Why ``train`` writes ``training.vllm_mode: async`` under ``--gpus 2`` on GRPO
(:func:`_fit_two_gpus`)."""
_CHUNKED_LOGPS_WHY = {
    "dpo": (
        "TRL 1.14.2's chunked DPO log-probabilities (dpo_trainer.py:812-818, :1283, selected by "
        "use_liger_kernel), which never build the policy's or the reference's full-vocabulary "
        "logits; Axolotl exposes the same switch as an opt-in (dpo_use_liger_kernel, default "
        "off), and TRL 1.15 arranges it the same way; on the unsloth engine Liger's own layer "
        "kernels stay off, so Unsloth's keep the layers"
    ),
    "grpo": (
        "TRL 1.14.2's chunked GRPO log-probabilities (grpo_trainer.py:1382, :3008, selected by "
        "use_liger_kernel): it swaps only how the log-probabilities are computed, never "
        "building the completions' full-vocabulary logits, and the loss, the vLLM "
        "importance-sampling correction and vLLM colocate are unchanged; Axolotl maps its GRPO "
        "use_liger_loss to this switch"
    ),
}
"""Why ``train`` writes ``training.use_liger_kernel: true`` for DPO and GRPO on the actuator and
trl engines, and for DPO on a typed unsloth engine."""
_TRL_PASSES = {"dpo": 3, "grpo": 3}
"""The passes the default named recipe (``named.DEFAULT``, one pass for every other method)
trains DPO and GRPO for: TRL's own default (:data:`_TRL_PASSES_WHY`)."""
_TRL_PASSES_WHY = (
    "three passes for {kind}, TRL's own default for its trainers (num_train_epochs 3.0, "
    "transformers 5.15.1 training_args.py:768, which TRL 1.14.2's DPOConfig and GRPOConfig "
    "keep, and Unsloth's trainers too)"
)
_TASK_SET_STEPS = 50
"""The steps the default named recipe trains a container task set for (``transform.environment``)
in place of GRPO's passes: TRL's own Harbor recipe's (:data:`_TASK_SET_STEPS_WHY`)."""
_TASK_SET_STEPS_WHY = (
    "on a container task set, TRL's own recipe for this route, 50 steps (TRL 1.14.2 "
    "trl/experimental/harbor/_spec.py:22-31: HarborSpec(\"AdithyaSK/data_agent_rl_environment_"
    "train\", agent=\"bash\", num_tasks=64) with GRPOConfig(num_generations=8, max_steps=50, "
    "max_tool_calling_iterations=25) on Qwen/Qwen3.5-4B), where GRPO's three passes over a "
    "set's training tasks would be thousands of steps of eight container episodes each"
)
_MLX_WHY = (
    "this Mac's own training library (mlx-lm, the route Unsloth takes on Apple Silicon; "
    "mlx-lm-lora for DPO, ORPO and GRPO); a LoRA adapter, fused back to ordinary weights for "
    "the gate"
)
FULL_FINETUNING_WHY = (
    "--full-finetuning: every weight of the model trains, at the method's full-parameter "
    "defaults, and no lora: or quantization: is written (a recipe says it by declaring no lora:); "
    "Unsloth's full_finetuning = True and Unsloth Studio's Full Fine-tuning; without the switch a "
    "LoRA adapter trains"
)
"""Why a ``train --full-finetuning`` run trains its full weights: the recipe's comment, and the
preview's ``settings`` entry ``full_finetuning`` (``cli/_main._cmd_train``)."""
_FULL_LORA_ENGINES = ("unsloth", "mlx")
"""The engines that train a LoRA adapter only (the schema's ``_engine_is_meaningful``)."""
_OFF_MLX = "it trains with TRL instead of mlx-lm, this Mac's own training library, because "
"""The start of the short account's note where ``train`` writes TRL on an Apple Silicon Mac in
place of the mlx engine (``compile_train``'s ``notices``); the reason and what to do follow."""
# The refusals a non-technical user can reach through `actuator train`, in plain words.
_PLAIN_SHAPE = {
    "text": "plain text",
    "messages": "conversations",
    "prompt-completion": "prompts with answers",
    "preference": "preference pairs (a prompt with a better and a worse answer)",
    "unpaired-preference": "answers labelled good or bad",
    "prompt-only": "prompts without answers",
    "tasks": "tasks played in containers (a container task set)",
}
_PLAIN_GOAL = {
    "sft": "learning from examples",
    "preference": "learning from preference pairs",
    "distill": "learning from a teacher model",
    "reward": "learning to score answers (a reward model)",
}
_REWARD_FORMS = (
    "a probe pack that scores them (--reward PACK), one of TRL's reward functions (--reward "
    "trl:accuracy_reward), or your own function (--reward file.py:function)"
)


def compile_train(
    args: Any,
    *,
    mps_available: Callable[[], bool | None],
    cuda_levers_unavailable: Callable[..., str | None],
    vllm_unavailable: Callable[[], str | None],
    notices: list[str] | None = None,
) -> tuple[dict[str, Any], list[str], Path]:
    """``(recipe document, one comment per default, the training split as written)``.

    Every refusal of the flags and the rows comes first; then the data step's split is
    written (train, unseen and, beside ``training.select_best``, development rows, with
    ``split.json``) into ``OUT/data``, where the document's ``transform.dataset`` names it, on
    ``--dry-run`` too, so the recipe a dry run prints runs as printed; nothing else is written
    here. The returned ``train.jsonl`` is that split's, the document's own dataset, which the
    caller checks the recipe with. The training rows are then checked against the gate's prompts
    (an overlap is refused, naming the rows). A refusal after the split is written leaves
    ``OUT/data``; the caller removes the run directory it created. For a container task set
    (the data step's shape ``tasks``) ``transform.environment`` is the task set as the split's
    record names it, resolved by the data step.

    The machine is :func:`actuator.recipes.hardware.detect`'s answer, and the rest is asked
    through the callables, never by importing torch here: ``mps_available()`` whether torch
    can use this Mac's GPU (``None``: torch is not installed, so it cannot be asked);
    ``cuda_levers_unavailable(liger=..., bitsandbytes=..., padding_free=..., model=...,
    engine=...)`` why Liger (for this model, its config read with a typed ``model_args``'
    ``trust_remote_code``), the 4-bit base and the 8-bit optimizer, or padding-free batching on
    the engine the document names (for this model, read the same way) fails here, or ``None``;
    ``vllm_unavailable()`` why this
    machine cannot run vLLM, or ``None``. ``train`` never chooses the unsloth engine: a typed
    ``--engine unsloth`` is written as typed and checked with every other lever by the
    appliance's ``refuse_unavailable``. Where ``train`` chooses the
    mlx engine, the engine is then asked about the document itself (``mlx_unavailable(recipe)``)
    and, where it would refuse it, ``training.engine: trl`` is written with its reason. Every
    lever the document holds is checked again by the appliance's own ``refuse_unavailable``,
    which ``actuator train`` calls before it runs the recipe.

    ``args.gpus`` is left as the training processes the written recipe runs in, which the caller
    validates the recipe for and launches (``cli/_main._cmd_train``): ``--gpus``, but 1 where it
    writes ``training.vllm_mode: async`` under ``--gpus 2`` on GRPO (:func:`_fit_two_gpus`),
    which trains in one process beside vLLM's server on the second GPU (a typed
    ``--vllm-mode async`` takes ``--gpus 1``).

    ``notices``, when given, receives one plain sentence for each warning the short account
    says before training (``cli/_main._cmd_train``), where the recipe's comments give the full
    reason: the data, the model or the teacher not pinned to a revision; the base held in 4 bits,
    or the batch lowered, to fit the GPU; rows not cut to a length; on an Apple Silicon Mac, TRL
    written in place of the mlx engine because of keys the user typed, mlx-lm not installed, or
    the engine's refusal of the document (:func:`_engine`). The data step's own facts
    (columns not trained on, a revision it could not verify) are in ``split.json``, where the
    account reads them.
    """
    if (args.goal == "distill") != bool(args.teacher):
        raise ActuatorRefusal(
            f"--goal {args.goal} with{'' if args.teacher else 'out'} --teacher: --teacher is "
            f"required by --goal distill and used by nothing else. Distillation trains toward "
            f"a frozen teacher, and a flag accepted and then ignored is a setting its author "
            f"believes is on. Nothing was written."
        )
    head: list[str] = []
    typed = named.typed(args)  # the recipe keys the user typed: they replace what follows
    gpus = int(getattr(args, "gpus", 1) or 1)
    machine = hardware.detect()
    apple = machine.kind == "mps"
    mps = mps_available() if apple else False
    no_cuda = (
        None
        if machine.kind == "cuda"
        else "this is an Apple Silicon Mac, which has no CUDA"
        if apple
        else "no NVIDIA GPU here (nvidia-smi lists none)"
    )

    names = named.compose(args.recipes or [])
    composed: dict[str, tuple[Any, str]] = {}  # key -> (value, the named recipe that set it)
    for name in names:
        composed.update({key: (value, name) for key, value in named.read(name).items()})

    def chosen(key: str, default: Any = None) -> Any:
        """A key's value as typed, else as the named recipes compose it."""
        return typed[key] if key in typed else composed.get(key, (default,))[0]

    data = [_example(spec) for spec in args.data]  # the CLI's parser: a non-empty list
    shown = " and ".join(args.data)
    weights = _mix_weights(getattr(args, "mix_weights", None), len(data))
    columns = parse_columns(args.columns) if getattr(args, "columns", None) else None
    goal = GOAL_KINDS.get(args.goal)  # a chosen goal's fields win where a file holds several
    locals_ = [local_dataset_path(spec) for spec in data]  # flows' one rule; a missing path refuses
    sources = [
        validate(local, columns=columns, prefer=goal)
        if local is not None
        else hub_validated(spec, columns=columns, prefer=goal)
        for spec, local in zip(data, locals_, strict=True)
    ]
    shapes = {rows.shape for rows in sources}
    if len(shapes) > 1:
        held = "; ".join(
            f"{spec} holds {_PLAIN_SHAPE[rows.shape]}" for spec, rows in zip(args.data, sources)
        )
        raise ActuatorRefusal(
            f"Your datasets hold different kinds of rows ({held}), and one run trains one method "
            f"on one kind. Mix datasets of one kind. Nothing was written."
        )
    system_prompt = chosen("transform.system_prompt")
    if system_prompt:  # written into the rows the split holds
        sources = [with_system_prompt(rows, system_prompt) for rows in sources]
    rows = sources[0]  # the shape, the methods and the columns every source shares
    tasks = rows.shape == "tasks"  # a container task set (harbor:): its tasks are the rows
    if tasks and len(sources) > 1:
        raise ActuatorRefusal(
            f"A container task set trains alone, and you named {shown}: one recipe plays one task "
            f"set (transform.environment), so name it and no other data. Nothing was written."
        )
    images = any(source.images for source in sources)  # rows that carry images
    # Why these rows train on TRL's own trainer and never on the mlx engine, or None.
    trl_rows = (
        "a container task set is played in an environment (TRL's environment_factory), and "
        "mlx-lm-lora's GRPO answers each prompt with no tools or environment"
        if tasks
        else "rows with images train through TRL's own vision path, and mlx-lm trains text rows"
        if images
        else None
    )
    unused = tuple(dict.fromkeys(c for source in sources for c in source.unused_columns))
    kind = goal or _AUTO.get(rows.shape, "sft")
    on_policy = kind == "distill" and bool(chosen("training.distill_on_policy", False))
    unread = ", ".join(unused)
    mapping = (
        f" It does not train on {unread}: if one holds the answers, name the columns to read "
        f"with --columns, for example --columns "
        f"YOUR_PROMPT_COLUMN=prompt,YOUR_ANSWER_COLUMN=completion."
        if unread
        else ""
    )
    if on_policy and rows.shape not in _ON_POLICY_SHAPES:
        raise ActuatorRefusal(
            f"Your data ({shown}) holds {_PLAIN_SHAPE[rows.shape]}, and distillation on the "
            f"student's own answers (--distill-on-policy) samples them from prompts: it trains on "
            f"rows with a prompt (TRL's DistillationTrainer reads the prompt column), prompts "
            f"alone or prompts with answers.{mapping} Nothing was written."
        )
    if kind not in rows.methods and not (on_policy and rows.shape in _ON_POLICY_SHAPES):
        raise ActuatorRefusal(  # only an explicit --goal reaches this
            f"Your data ({shown}) holds {_PLAIN_SHAPE[rows.shape]}, which the goal you chose "
            f"({_PLAIN_GOAL[args.goal]}, --goal {args.goal}) cannot train on.{mapping} Let "
            f"Actuator choose the method from your data (--goal auto), or bring data of the other "
            f"kind. Nothing was written."
        )
    # Rows with images train through TRL's own vision path, SFT only, on a model that reads them.
    if images and kind != "sft":
        chose = "" if args.goal in ("auto", "sft") else f", not --goal {args.goal}"
        raise ActuatorRefusal(
            f"Your data ({shown}) holds {_PLAIN_SHAPE[rows.shape]} with images, and Actuator "
            f"trains rows with images by learning from examples (SFT) only: give them as "
            f"conversations or as prompts with answers{chose}. Nothing was written."
        )
    if images and not args.model:
        raise ActuatorRefusal(
            f"Your rows ({shown}) have images, and Actuator does not choose a model for them: name "
            f"a model that reads images with --model (owner/repo@revision, or a local model "
            f"directory). Nothing was written."
        )
    reward, picked = args.reward, None
    if tasks and args.reward:
        raise ActuatorRefusal(
            f"Your data ({shown}) is a container task set, whose tasks' own tests reward the "
            f"model, so it takes no --reward. Leave out --reward. Nothing was written."
        )
    # The rows a reward scores: GRPO's, and on-policy distillation's prompts without answers,
    # whose held-out check scores the student's answers with it (the trainer reads none there).
    # Not a container task set's, whose tests are its reward.
    scored = (kind == "grpo" and not tasks) or (on_policy and rows.shape == "prompt-only")
    if scored and not reward and (kind == "grpo" or args.eval == DEFAULT_EVAL):
        from actuator.probes.reward import default_for  # the reward the columns name

        found = tuple(dict.fromkeys(key for source in sources for r in source.rows for key in r))
        picked = default_for(found)
        if picked is None and kind == "grpo":
            raise ActuatorRefusal(
                f"Your data ({shown}) holds prompts without answers. Training on those needs a "
                f"way to score the answers the model writes, and its columns ({', '.join(found)}) "
                f"name none Actuator knows (a solution column, or an answer column): name "
                f"{_REWARD_FORMS}, or have a model write the answers first (the web app's Write "
                f"examples; `actuator data generate`).{mapping} Nothing was written.",
                code="reward_needed",
                facts={"data": list(args.data), "columns": list(found)},
                remedies=({"choose": "reward"}, {"command": "actuator data generate"}),
            )
        # Distillation with neither: the recipe's check refuses it before anything is spent
        # (compile._refuse_unscored_prompts), naming both ways out.
        reward = picked[0] if picked is not None else None
    if args.reward and not scored:
        raise ActuatorRefusal(
            f"A reward (--reward {args.reward}) scores answers the model writes, so it is used "
            f"only for data that holds prompts without answers; your data holds "
            f"{_PLAIN_SHAPE[rows.shape]}. Leave out --reward. Nothing was written."
        )
    rewards = [entry.split("=", 1)[0].strip() for entry in (reward or "").split(",")]
    if args.eval in rewards:
        raise ActuatorRefusal(
            f"The pack that scores the training (--reward {reward}) cannot also be the "
            f"test the result is judged on (--eval {args.eval}): the model would be judged by "
            f"the scorer it was trained to satisfy. Choose another for one of them (the "
            f"default test, heldout, is your own unseen rows). Nothing was written."
        )

    full = bool(getattr(args, "full_finetuning", False))
    if full:
        # What cannot combine with full weights, refused before anything is written, naming the
        # switch: a 4-bit base or a LoRA setting, typed or composed by a named recipe (the
        # low-memory recipe's quantization: nf4), and an engine that trains LoRA alone; a model
        # stored in 4 bits once --model is read (below).
        lora_typed = sorted(
            named.flag(key) for key in typed if key.startswith("lora.") or key == "lora_args"
        )
        quantized = chosen("quantization")
        engine_typed = typed.get("training.engine")
        if quantized is not None:
            source = (
                f"{named.flag('quantization')} {quantized}" if "quantization" in typed
                else f"the named recipe {composed['quantization'][1]}'s quantization: {quantized}"
            )
            raise ActuatorRefusal(
                f"--full-finetuning trains every weight of the model, and {source} holds the base "
                f"in 4 bits, where only a LoRA adapter trains. Leave out one of them. Nothing was "
                f"written."
            )
        if lora_typed:
            raise ActuatorRefusal(
                f"--full-finetuning trains every weight of the model, with no LoRA adapter, and "
                f"you typed {', '.join(lora_typed)}, which set one up. Leave out one of them. "
                f"Nothing was written."
            )
        if engine_typed in _FULL_LORA_ENGINES:
            raise ActuatorRefusal(
                f"--full-finetuning trains every weight of the model, and the {engine_typed} "
                f"engine (--engine {engine_typed}) trains a LoRA adapter only. Leave out "
                f"--engine {engine_typed}, or --full-finetuning. Nothing was written."
            )
    if typed.get("training.vllm_mode") == "async" and gpus > 1:
        raise ActuatorRefusal(
            f"--vllm-mode async trains in one process, with vLLM's server on a GPU of its own "
            f"(two GPUs in all), and --gpus {gpus} asks for {gpus} training processes. Use "
            f"--gpus 1 with it, or --vllm-mode server. Nothing was written."
        )
    lengths = [key for key in named.LENGTHS if key in typed]
    if len(lengths) > 1:
        raise ActuatorRefusal(
            "--steps and --epochs both say how long to train: give one. Nothing was written."
        )
    if lengths:  # one length at a time: the typed one replaces the named recipe's
        for key in named.LENGTHS:
            composed.pop(key, None)
    if kind in _TRL_PASSES and composed.get(named.EPOCHS, (None, None))[1] == named.DEFAULT:
        composed[named.EPOCHS] = (_TRL_PASSES[kind], named.DEFAULT)  # the default's, by method
    by_epochs = named.EPOCHS in typed or named.EPOCHS in composed
    packed = typed.get("training.packing") or composed.get("training.packing", (False,))[0]
    if kind == "sft" and by_epochs and packed:  # the schema refuses packing on other methods
        raise ActuatorRefusal(
            "--packing joins several examples into one sequence, so how many steps one pass over "
            "your data takes depends on their token lengths, which only the model's tokenizer "
            "counts, and a run's length is fixed before it starts. Give the length in steps "
            "(--steps N) with --packing. Nothing was written."
        )

    out = Path(args.out)
    train_rows = out / "data" / "train.jsonl"  # where the recipe finds its training split
    unpinned: list[str] = []  # the short account's sentence for each model given without a pin
    teacher = _model("teacher", args.teacher, head, unpinned) if kind == "distill" else None

    seed = SPLIT_DEFAULTS["seed"]
    # --dev and --unseen (default None): None keeps the rule, development
    # rows only for training.select_best, the one reader of them.
    typed_dev, typed_unseen = getattr(args, "dev", None), getattr(args, "unseen", None)
    if not (
        (typed_dev is None or 0 <= typed_dev < 1)
        and (typed_unseen is None or 0 < typed_unseen < 1)
        and (typed_dev or 0) + (typed_unseen or 0) < 1
    ):
        raise ActuatorRefusal(
            f"--dev {typed_dev} --unseen {typed_unseen}: give each as a share of your examples, "
            f"--unseen above 0 and --dev 0 or more, together below 1 (for example --unseen 0.2). "
            f"Nothing was written."
        )

    def cut(select_best: bool) -> tuple[Validated, dict[str, list[int]], dict | None, dict]:
        """``(the rows, the split's parts, the mix record, the fractions)``: each source split
        by the seed, then the sources mixed (:func:`actuator.data.rows.mix`) when there are
        several."""
        if typed_dev is not None:
            dev = typed_dev
        else:
            dev = SPLIT_DEFAULTS["dev"] if select_best else 0.0
        unseen = typed_unseen if typed_unseen is not None else SPLIT_DEFAULTS["unseen"]
        each = [split(src.rows, shape=src.shape, seed=seed, dev=dev, unseen=unseen)
                for src in sources]
        fractions = {"dev": dev, "unseen": unseen}
        if len(sources) == 1:
            return sources[0], each[0], None, fractions
        mixed, parts, record = mix(sources, each, weights=weights, seed=seed)
        return mixed, parts, record, fractions

    def assemble(
        model: str, refused: tuple[str, str] | None, *, fit: bool = True
    ) -> tuple[dict, list[str], tuple, list[str]]:
        """The document for ``model`` (``refused``: the engine train chose and why it refuses
        this document, so ``trl`` is written instead), its comments, the split (``cut``) and the
        short account's sentences for the warnings among them (``notices``).
        ``fit``: the batch train chose is fitted to this machine (:func:`_fit_memory`); off for
        the document the default model is picked by, at the batch train writes by default."""
        comments: list[str] = []
        warned: list[str] = []
        document: dict[str, Any] = {
            "run": {},
            "model": model,
            "transform": {"kind": kind, "dataset": str(train_rows.resolve())},
            "budget": {},  # the named recipes' length, or --steps or --epochs
            "preserve": [{"probe": args.eval, "setpoint": "no-regression"}],
        }
        if tasks:  # as typed until the split is written; then as its record names it (below)
            document["transform"]["environment"] = data[0]
        if reward:  # always on GRPO but a task set's; on on-policy distillation of prompts
            document["transform"]["reward"] = _reward(reward)
            if picked is not None:
                comments.append(
                    f"transform.reward={picked[0]}: no --reward given; {picked[1]}"
                    + (
                        "; distillation trains toward the teacher, so only the held-out check "
                        "reads it, scoring the answers to your unseen prompts"
                        if kind == "distill"
                        else ""
                    )
                )
        if kind == "distill":
            document["transform"]["teacher_model"] = teacher
            temperature = _ON_POLICY_TEMPERATURE if on_policy else _DISTILL_TEMPERATURE
            document["transform"]["temperature"] = temperature
            comments.append(
                f"transform.temperature={temperature}: TRL 1.14.2's DistillationConfig default "
                f"(distillation_config.py:245-246), the temperature the student samples at"
                if on_policy
                else f"transform.temperature={temperature}: softens the teacher's and the "
                f"student's outputs before they are compared; a starting value, not tuned"
            )
        engine = typed.get("training.engine")
        if "training.engine" not in typed:
            if refused is not None:
                engine = "trl"
                comments.append(f"training.engine=trl: not {refused[0]}: {refused[1]}")
                warned.append(f"{_OFF_MLX}mlx-lm cannot train this run: {refused[1]}")
            else:
                engine = _engine(
                    kind, typed, composed, comments, warned, apple=apple, no_cuda=no_cuda,
                    trl_rows=trl_rows or (
                        "--full-finetuning trains every weight, and the mlx engine trains a LoRA "
                        "adapter" if full else None
                    ),
                )
            if engine is not None:
                _put(document, "training.engine", engine)

        for key, (value, why) in _ALWAYS.items():
            if key == "guardrails" and engine == "mlx":
                value, why = [], "the mlx engine trains outside TRL, where no guardrail attaches"
            _put(document, key, value)
            comments.append(f"{key}={value}: {why}")
        defaults = training_defaults(kind, lora=not full, on_policy=on_policy)
        for key, (value, why) in defaults.items():
            if key not in typed:
                _put(document, key, value)
                comments.append(f"{key}={value}: default chosen because {why}")
        if full:
            comments.append(f"lora: not written: {FULL_FINETUNING_WHY}")
        # On-policy distillation's loss is the divergence alone: no weight.
        if kind == "distill" and not on_policy and "training.distill_weight" not in typed:
            _put(document, "training.distill_weight", _DISTILL_WEIGHT)
            comments.append(
                f"training.distill_weight={_DISTILL_WEIGHT}: the teacher-fidelity weight, fixed "
                f"(no controller); a starting point with no published source"
            )
        # The model's config read takes a typed model_args' trust_remote_code, as the run's does.
        shared = {
            k: v for k, v in (typed.get("model_args") or {}).items() if k == "trust_remote_code"
        }
        # Each asked on the engine the document names (`engine=`): padding-free batching is asked
        # of Actuator's attention function on the actuator engine and of the Hub's FlashAttention
        # kernel on the others. A typed device other than cuda keeps out every lever the run takes
        # on CUDA only (the schema's expandable_segments rule, the appliance's refuse_unavailable).
        device = typed.get("training.device")
        off_cuda = (
            f"you typed --device {device}, and the run takes it on CUDA only"
            if device not in (None, "cuda")
            else None
        )
        available = {
            "training.use_liger_kernel": lambda: off_cuda or (
                "--fsdp-offload keeps the output head's weight in CPU memory until the head's "
                "forward runs, and Liger reads that weight without calling the head"
                if getattr(args, "fsdp_offload", False)
                else cuda_levers_unavailable(
                    liger=True, bitsandbytes=False, padding_free=False, model=model,
                    engine=engine, **shared,
                )
            ),
            "training.padding_free": lambda: off_cuda or cuda_levers_unavailable(
                liger=False, bitsandbytes=False, padding_free=True, model=model, engine=engine,
                **shared,
            ),
            "training.expandable_segments": lambda: off_cuda or no_cuda,
            "training.use_vllm": vllm_unavailable,
        }
        # The 4-bit base and the 8-bit optimizer need bitsandbytes on a CUDA device
        # (`_fit_memory`'s 4-bit step writes them only where they run).
        bitsandbytes = lambda: off_cuda or cuda_levers_unavailable(
            liger=False, bitsandbytes=True, padding_free=False, model=model, engine=engine
        )
        available["quantization"] = available["training.optim"] = bitsandbytes
        if on_policy:  # first, so the levers below are asked of on-policy distillation
            _put(document, "training.distill_on_policy", True)
        mine = dict(composed)
        _put_named(
            document, comments, mine, names, typed, kind, engine, available, warned, images=images
        )
        if picked is not None:  # the receipt copies named_recipes
            document["named_recipes"]["chosen"] = {
                "transform.reward": f"{picked[0]}: {picked[1]}"
            }
        _fit_vllm(document, comments, typed, machine, gpus)
        offload = bool(getattr(args, "fsdp_offload", False))
        if fit:  # the picked model's document (the first pick's is colocated, as it is fitted)
            _fit_two_gpus(
                document, comments, typed, machine, gpus, kind=kind, engine=engine,
                offload=offload, out=out,
            )
        mode = "vllm_importance_sampling_mode"
        if document.get("training", {}).get("vllm_mode") == "async" and mode not in (
            document.get("trainer_args") or {}
        ):  # what the recipe's async mode trains with, applied as the recipe is read
            comments.append(
                f"trainer_args.{mode}: undeclared: {ASYNC_IMPORTANCE_SAMPLING_MODE} under "
                f"training.vllm_mode: async, each token's importance ratio clipped, as Axolotl's "
                f"asynchronous GRPO trainer defaults; TRL's own default, sequence_mask, drops a "
                f"whole completion past its bound, which weights one step behind make more frequent"
            )
        processes = _processes(document, gpus)
        if fit:
            _fit_memory(
                document, comments, typed, machine, processes, kind=kind, engine=engine,
                offload=offload, available=available, out=out, warned=warned,
            )
        split_ = cut(bool(document.get("training", {}).get("select_best")))
        _compile_epochs(
            document, comments, typed, mine, kind, rows, len(split_[1]["train"]), processes
        )
        if apple and engine != "mlx" and mps is not False:
            for key, value in (("training.device", "mps"), ("training.dtype", "float32")):
                if key not in typed:
                    _put(document, key, value)
            comments.append(
                "training.device=mps, training.dtype=float32: this Mac's GPU"
                + ("" if mps else ", if it is available (torch is not installed here to ask)")
                + "; float32 without autocast is the precision MPS reproduces at a fixed "
                "seed"
            )
        elif engine != "mlx":
            comments.append(
                "the device: CUDA when present, else the CPU, unless training.device declares "
                "one (with training.dtype)"
                + ("; torch cannot use this Mac's GPU here" if apple else "")
            )
        if kind == "sft" and "training.assistant_only_loss" not in typed:
            comments.append(
                "training.assistant_only_loss: undeclared: off, since "
                + _VISION_WHY.format("assistant-only loss")
                + "; the receipt records it"
                if images
                else "training.assistant_only_loss: undeclared: the mlx engine trains on the "
                "answer only (mlx-lm's mask_prompt, the last turn of a conversation); the receipt "
                "records it"
                if engine == "mlx"
                else "training.assistant_only_loss: undeclared: trains on the assistant's turns "
                "only wherever TRL can, as Axolotl and Unsloth do; the receipt records it"
            )
        if "training" in document:  # the schema's order, whatever order the keys arrived in
            order = list(TrainingSettings.model_fields)
            document["training"] = dict(
                sorted(document["training"].items(), key=lambda item: order.index(item[0]))
            )
        document["report"] = str(out)
        return document, comments, split_, warned

    model_notes: list[str] = []
    if args.model:
        model = _model("model", args.model, model_notes, unpinned)
        if full and _stored_in_4bit(model):  # before the run's own check, in the switch's words
            raise ActuatorRefusal(
                f"--full-finetuning trains every weight of the model, and {args.model} is stored "
                f"in 4 bits, where only a LoRA adapter trains. Leave out --full-finetuning to "
                f"train an adapter on it, or train the model's 16-bit original. Nothing was "
                f"written."
            )
    else:
        entry, why = hardware.default_model(machine, None, processes=gpus)  # for the levers
        if entry is None:
            raise ActuatorRefusal(f"No --model given, and {why}. Nothing was written.")
        model = _spec(entry)
    # The default model is picked at the batch train writes by default, so that
    # document is not fitted; the model's own is, once it is picked.
    document, comments, split_, warned = assemble(model, None, fit=bool(args.model))
    if not args.model:
        # GRPO keeps vLLM: where the named recipes' vLLM was left out only
        # because its copy of the first pick did not fit vLLM's share (_fit_vllm), the model is
        # picked with vLLM on, the largest whose training and vLLM's copy both fit (hardware.fits).
        training = document.get("training", {})
        keep = (
            kind == "grpo"
            and bool(composed.get("training.use_vllm", (False,))[0])
            and not {"training.use_vllm", "training.vllm_mode"} & set(typed)
            and not training.get("use_vllm")
            and vllm_unavailable() is None
        )
        picking = {**document, "training": {**training, "use_vllm": True}} if keep else document
        entry, why = hardware.default_model(machine, picking, processes=gpus)
        assert entry is not None  # the first pick found the class listed
        model = _spec(entry)
        document, comments, split_, warned = assemble(model, None)  # now fitted (`_fit_memory`)
        if keep and document.get("training", {}).get("use_vllm"):
            why = f"{why}; {_GRPO_VLLM_WHY}"
        model_notes.append(f"model={model}: no --model given; {why}")

    # Where the recipe names it, on a dry run too, so the recipe a dry run prints runs as printed.
    folder = train_rows.parent
    source = " + ".join(
        str(local.resolve()) if local is not None else spec
        for spec, local in zip(data, locals_, strict=True)
    )

    def written(split_: tuple, evals: list[str]) -> dict[str, Any]:
        mixed, parts, record, fractions = split_
        return write_split(mixed, parts, folder, source=source, seed=seed, fractions=fractions,
                           evals=evals, columns=columns, mix=record, system_prompt=system_prompt)

    if document.get("training", {}).get("engine") == "mlx" and "training.engine" not in typed:
        written(split_, [])  # the engine's own check reads the split as the run will
        why = _mlx_refusal(document, folder / "train.jsonl", out / RECIPE_FILENAME)
        if why:
            document, comments, split_, warned = assemble(model, ("mlx", why))
    record = written(split_, [args.eval])  # a kept split is checked against the gate, as a run's
    _refuse_overlap(record, split_, sources, args.data, args.eval)
    if tasks:  # the task set as the data step resolved it (a Hub id at its commit, or a folder)
        document["transform"]["environment"] = record["source"]["path"]

    if args.goal == "auto":
        head.append(f"transform.kind={kind}: --goal auto: the rows are {rows.shape} ({_RULE})")
    if tasks:
        head.append(
            f"transform.environment={document['transform']['environment']}: the container task "
            f"set as the data step resolved it (split.json's source); its tasks are the data "
            f"(transform.dataset holds the training tasks), its containers the environment and its "
            f"tests the reward, played by TRL's built-in agent in Docker (HarborSpec's own "
            f"defaults, trl/experimental/harbor/_spec.py:138-147); the GRPO settings below are "
            f"those train writes for every GRPO run but the length (budget.steps, TRL's own "
            f"recipe for this route), each with its source, and the tool-calling "
            f"loop keeps TRL's own defaults: a rollout's turns unlimited (max_tool_calling_"
            f"iterations, TRL 1.14.2 grpo_config.py:912-919) and its whole length bounded by "
            f"training.max_length (max_completion_length, :493-496)"
        )
    head.append(_gate_comment(args.eval, tasks=tasks))
    data_unpinned: list[str] = []
    head += _data_comments(
        data, locals_, sources, unused, args, train_rows.parent, split_, data_unpinned,
        tasks=record["source"]["path"] if tasks else None,
    )
    if notices is not None:
        notices += [*data_unpinned, *unpinned, *warned]
    args.gpus = _processes(document, gpus)  # what the caller launches: async trains in one
    return document, model_notes + head + comments, folder / "train.jsonl"


_KEY = re.compile(r"[A-Za-z_][\w.]*")


def settings(document: Mapping[str, Any], lines: Sequence[str]) -> list[dict[str, Any]]:
    """Every recipe key ``document`` holds, in its order, with the reason ``train`` wrote for it,
    ``[{"key", "value", "why"}]``: read from the comment lines :func:`render_recipe` writes
    (``compile_train``'s), so the field and the comment cannot differ. A line gives a key its
    reason in either of the two forms ``train`` writes: ``KEY=VALUE: why``, or several such pairs
    before the reason (``training.device=mps, training.dtype=float32: ...``), each VALUE as the
    document holds it; or ``KEY: why`` (``transform.dataset: ...``) for a key no such pair
    explains. A line about a key the document does not hold (``not written``, ``undeclared``)
    gives none, and of two pairs naming one key the later stands, as in ``train``'s own edits.
    A key is a top-level one, or a section's (``training.optim``), or a whole section where a
    line names it (``named_recipes``); ``why`` is ``None`` for one no line gives a reason
    (``report``, the run directory)."""
    flat: dict[str, Any] = {}
    for top, value in document.items():
        flat[top] = value
        if isinstance(value, Mapping):
            flat.update({f"{top}.{key}": item for key, item in value.items()})
    reasons: dict[str, tuple[str, bool]] = {}  # key -> (why, given as KEY=VALUE), first named first
    for line in lines:
        keys, at = [], 0
        while (found := _KEY.match(line, at)) and found.group() in flat:
            key = found.group()
            given = f"{key}={flat[key]}"
            if not line.startswith(given, at):
                break
            keys.append(key)
            at += len(given)
            if not line.startswith(", ", at):
                break
            at += 2
        if keys and line.startswith(": ", at):
            reasons.update(dict.fromkeys(keys, (line[at + 2 :], True)))
        elif (found := _KEY.match(line)) and found.group() in flat:
            key = found.group()
            if line.startswith(f"{key}: ") and not reasons.get(key, ("", False))[1]:
                reasons[key] = (line[len(key) + 2 :], False)
    listed: list[str] = []
    for top, value in document.items():
        whole = top in reasons or not isinstance(value, Mapping)
        listed += [top] if whole else [f"{top}.{key}" for key in value]
    return [
        {"key": key, "value": flat[key], "why": reasons.get(key, (None, False))[0]}
        for key in listed
    ]


def render_recipe(
    document: dict[str, Any],
    lines: list[str],
    *,
    path: Path,
    written: bool = True,
    split: bool = False,
) -> str:
    """The recipe as YAML after a header and one comment per default. ``split``: the data
    step split and checked the rows before the recipe was written (``compile_train`` does, on a
    dry run too, into the folder the recipe names)."""
    gate = str(document.get("preserve", [{}])[0].get("probe", ""))
    check = (
        "the unseen part held back as the test"
        if gate == DEFAULT_EVAL
        else f"its training rows checked against {gate}'s test items (a pack's prompts; an "
        f"lm-eval task's text it declares for decontamination, else its prompt), an item more "
        f"than half covered by runs of 8 words from one training prompt stopping the run (Tulu "
        f"3's check)"
    )
    dry = (
        f"the data was split into {path.parent / 'data'}, {check}, and nothing else was written "
        f"or trained. Saved to a file, this recipe trains on that split with `actuator run "
        f"<the file>`; `actuator train` again needs another --out, since {path.parent} now holds "
        f"the split"
        if split
        else f"nothing was written or trained. Without --dry-run, this recipe is written to "
        f"{path} and run"
    )
    intro = (
        f"Written by `actuator train`. `actuator run {path} --out <a new directory>` runs "
        f"exactly this recipe again."
        if written
        else f"A dry run of `actuator train`: {dry}."
    )
    wrap = {"break_long_words": False, "break_on_hyphens": False}
    head = [
        *textwrap.wrap(intro, 88, initial_indent="# ", subsequent_indent="# ", **wrap),
        "#",
        "# Every value train chose or you typed, and why. Each is an ordinary recipe key: edit",
        "# it, or delete a toggle's line to switch it off, and run this file again.",
    ]
    for line in lines:
        head += textwrap.wrap(line, 88, initial_indent="#   ", subsequent_indent="#     ", **wrap)
    return "\n".join(head) + "\n\n" + yaml.safe_dump(document, sort_keys=False)


def _engine(
    kind: str,
    typed: dict[str, Any],
    composed: dict[str, tuple[Any, str]],
    comments: list[str],
    warned: list[str],
    *,
    apple: bool,
    no_cuda: str | None,
    trl_rows: str | None = None,
) -> str | None:
    """The ``training.engine`` train writes for this machine and method, with its reason:
    ``mlx`` on Apple Silicon for the methods it trains (:data:`ENGINE_KINDS`), where it runs,
    the rows are ones it reads (``trl_rows``: why they are not, a container task set's or rows
    with images) and the typed keys ask for nothing it lacks; ``actuator`` on an NVIDIA GPU for
    every method
    (:data:`_ACTUATOR_WHY`), on one GPU or several, whether the launch holds the whole model on
    each GPU (DDP) or shares it (FSDP2, where the fast path's parts stand aside and say so);
    otherwise none, which is TRL, the reference. ``unsloth`` is never train's choice: it is
    written only where the user typed it. The mlx engine's own check of the document follows in
    :func:`compile_train`.

    ``warned`` receives the short account's sentence (``compile_train``'s ``notices``) where TRL
    is written on Apple Silicon in place of the mlx engine because of keys the user typed or
    mlx-lm not installed. A method the mlx engine does not train has no sentence (TRL is this
    Mac's engine for it), nor ``quantization: nf4``, which nothing trains on a Mac: the
    appliance's ``refuse_unavailable`` refuses it (CUDA only) before ``actuator train`` prints its
    account."""
    key = "training.engine"
    quantized = typed.get("quantization", composed.get("quantization", (None,))[0])
    if apple:
        if kind not in ENGINE_KINDS["mlx"][0]:
            return None
        if trl_rows:
            comments.append(f"{key}: not mlx: {trl_rows}")
            return None
        if quantized == "nf4":
            comments.append(
                f"{key}: not mlx: quantization: nf4 holds the base in bitsandbytes' 4 bits, and "
                f"the mlx engine holds it in mlx-lm's (quantization: affine4)"
            )
            return None
        # What the schema refuses beside engine: mlx (ApplianceRecipe._engine_is_meaningful), as
        # typed: so train's own pick builds on TRL instead, as it does where the mlx engine
        # refuses the written document; a typed --engine mlx never reaches here and is refused
        # as written.
        trl_only = [
            named.flag(name)
            for name, value in typed.items()
            if (name.removeprefix("training.") in MLX_REFUSED and value not in (False, None))
            or (name in ("trainer_args", "lora_args", "model_args") and value)
            or (name == "lora.targets" and value not in (None, "all-linear"))
        ]
        if trl_only:
            comments.append(
                f"{key}: not mlx: you typed {', '.join(trl_only)}, which the mlx engine (mlx-lm's "
                f"own loop) has no counterpart for"
            )
            warned.append(
                f"{_OFF_MLX}you typed {', '.join(trl_only)}, which mlx-lm has no counterpart for; "
                f"leave {'them' if len(trl_only) > 1 else 'it'} out to train with mlx-lm"
            )
            return None
        from actuator.adapters.mlx import mlx_unavailable

        why = mlx_unavailable()
        if why:  # on Apple Silicon (`apple`), the one reason it gives is mlx-lm not installed
            comments.append(f"{key}: not mlx: {why}")
            warned.append(
                f"{_OFF_MLX}mlx-lm is not installed here; pip install 'actuator[mlx]' installs it"
            )
            return None
        comments.append(f"{key}=mlx: {_MLX_WHY}")
        return "mlx"
    if no_cuda is not None:
        return None
    comments.append(f"{key}=actuator: {_ACTUATOR_WHY}")
    return "actuator"


def _mlx_refusal(document: dict[str, Any], split: Path, source: Path) -> str | None:
    """Why the mlx engine ``train`` chose refuses the document it is about to write, asked of the
    engine itself (``mlx_unavailable(recipe)``) with the written split as its dataset; ``None``
    when it takes it. The machine was asked first, so the engine's module imports here."""
    checked = {**document, "transform": {**document["transform"], "dataset": str(split)}}
    recipe = parse_recipe(checked, source=str(source))
    from actuator.adapters.mlx import mlx_unavailable

    return mlx_unavailable(recipe)


def _put_named(
    document: dict[str, Any],
    comments: list[str],
    composed: dict[str, tuple[Any, str]],
    names: list[str],
    typed: dict[str, Any],
    kind: str,
    engine: str | None,
    available: dict[str, Callable[[], str | None]],
    warned: list[str],
    *,
    images: bool = False,
) -> None:
    """The named recipes (``--recipe NAME``, or ``--NAME``; one length, then the others, a
    later one's key replacing an earlier one's), then the keys the user typed, each written as
    an ordinary recipe key with its comment; the composition is recorded as ``named_recipes``.
    A named recipe's key is written only where the method takes it, and its levers only
    where they run here, each asked through ``available`` on the document's engine (Liger for
    this model, padding-free batching where its attention runs, the CUDA allocator setting where
    there is CUDA, vLLM where it imports; no CUDA-only lever beside a typed ``--device`` other
    than cuda): each dropped alone, and the comment says why. A typed
    ``--vllm-mode`` asks for vLLM, so the composed
    ``use_vllm`` is kept beside it whatever the machine (vLLM's own check then names what is
    missing). Beside the unsloth engine Liger is not written (the engine patches the same layers
    with its own kernels); on the mlx engine ``select_best`` is not (mlx-lm's loop keeps its
    last adapter). A typed key is written as typed, except an explicit off for a key the method
    does not take, which is what happens anyway (a comment), and a typed null, which leaves the
    key out so its default applies (a written null is a value the schema may refuse). Where
    padding-free batching is written without packing on an engine other than actuator, train's
    default ``training.max_length`` is not (TRL's route applies none and the schema refuses a
    declared one), and its comment says why; a typed ``--max-length`` is written, and refused
    there. Whether the written levers can run here is the appliance's ``refuse_unavailable``,
    which ``actuator train`` calls before it runs the recipe. For DPO and GRPO on every engine
    but unsloth, and DPO on unsloth, Liger is the method's own default
    (:data:`_CHUNKED_LOGPS_WHY`), written where it runs here unless typed, in place of a named
    recipe's, and only for a dense family on :data:`DENSE_UNSCALED_MODEL_TYPES`
    (:func:`_not_dense_unscaled`; TRL's default, off, for every other). For SFT on the actuator
    engine, padding-free batching (:data:`_PADDING_FREE_WHY`, the length kept) and Liger
    (:data:`_SFT_LIGER_WHY`) are the engine's own defaults, written the same way; there a typed
    ``model_args.attn_implementation`` writes ``engine_args.fast_attention: false`` unless that
    part is typed, so the model loads with the attention typed. On rows with ``images``, none of
    :data:`_VISION_REFUSED` is written by the engine's defaults or a named recipe, each with its
    comment; a typed one is written as typed, and the run refuses it before the model loads.
    ``warned`` receives the short account's sentence where rows are left uncut
    (``compile_train``'s ``notices``)."""
    liger = "training.use_liger_kernel"
    why = _CHUNKED_LOGPS_WHY.get(kind) if kind == "dpo" or engine != "unsloth" else None
    if why and liger not in typed:
        composed.pop(liger, None)  # the method's own rule, which a named recipe's repeats
        why_not = available[liger]()
        why_not = f"Liger cannot run here: {why_not}" if why_not else _not_dense_unscaled(
            str(document["model"])
        )
        if why_not:
            comments.append(f"{liger}: not written: {why_not}")
        else:
            _put(document, liger, True)
            comments.append(f"{liger}=True: {why}")
    if engine == "actuator" and kind == "sft":  # the engine's own defaults for SFT
        for key, lever, why_on in (
            ("training.padding_free", "padding-free batching", _PADDING_FREE_WHY),
            (liger, "Liger", _SFT_LIGER_WHY),
        ):
            if key in typed:
                continue
            composed.pop(key, None)  # the engine's own rule, which a named recipe's repeats
            if images and key in _VISION_REFUSED:
                comments.append(
                    f"{key}: not written: the actuator engine's default for SFT, but "
                    f"{_VISION_WHY.format(lever)}"
                )
                continue
            why_not = available[key]()
            if why_not:
                comments.append(f"{key}: not written: {lever} cannot run here: {why_not}")
            else:
                _put(document, key, True)
                comments.append(f"{key}=True: {why_on}")
    if images:  # what a named recipe sets that rows with images cannot train with
        for key, lever in _VISION_REFUSED.items():
            if key not in typed and composed.get(key, (False,))[0]:
                comments.append(
                    f"{key}: not written: named recipe {composed.pop(key)[1]} sets it, but "
                    f"{_VISION_WHY.format(lever)}"
                )
    if engine == "unsloth" and composed.pop("training.use_liger_kernel", None):
        comments.append(
            "training.use_liger_kernel: not written: the unsloth engine patches the same layers "
            "with its own kernels"
        )
    if engine == "mlx" and composed.pop("training.select_best", None):
        comments.append(
            "training.select_best: not written: the mlx engine trains with mlx-lm's own loop, "
            "which keeps its last adapter rather than the best on the development rows"
        )
    for key, lever in (
        ("training.use_liger_kernel", "Liger"),
        ("training.padding_free", "padding-free batching"),
        ("training.expandable_segments", "the CUDA allocator's expandable segments"),
        ("training.use_vllm", "vLLM generation"),
    ):
        taken = _not_taken_by(document, kind, engine, key) is None
        asked = key == "training.use_vllm" and "training.vllm_mode" in typed
        if composed.get(key, (False,))[0] and key not in typed and taken and not asked:
            why_not = available[key]()
            if why_not:
                composed.pop(key)
                comments.append(f"{key}: not written: {lever} cannot run here: {why_not}")
    for key, (value, name) in composed.items():
        if key in typed:
            continue
        refuser = _not_taken_by(document, kind, engine, key, value)
        if refuser:
            comments.append(
                f"{key}: not written: named recipe {name} sets it where the method takes it; "
                f"{refuser} does not"
            )
            continue
        _put(document, key, value)
        comments.append(f"{key}={value}: named recipe {name}: {named.summary(key)}")
    for key, value in typed.items():
        if value is None:  # null: the key is left out, so its default applies (never a null value)
            comments.append(f"{key}: not written: {_as_typed(key, value)} leaves it out")
            continue
        off = value is False
        refuser = _not_taken_by(document, kind, engine, key, value)
        if off and refuser:
            comments.append(
                f"{key}: not written: {_as_typed(key, value)} switches off what {refuser} does "
                f"not take"
            )
            continue
        _put(document, key, value)
        reason = "switched off" if off else named.summary(key)
        comments.append(f"{key}={value}: {_as_typed(key, value)}: {reason}")
    engine_args = document.get("engine_args", {})
    if (
        engine == "actuator"
        and "attn_implementation" in document.get("model_args", {})
        and "fast_attention" not in engine_args
    ):  # a new mapping: the typed one is also the record of what was typed
        document["engine_args"] = {**engine_args, "fast_attention": False}
        comments.append(
            "engine_args.fast_attention=False: you typed model_args.attn_implementation, the "
            "attention the model loads with, and this engine takes a typed attention only with "
            "Actuator's attention function switched off, so the model loads with the one you typed"
        )
    training, length = document.get("training", {}), "training.max_length"
    if (
        engine != "actuator"  # which truncates every row to the length first, so keeps it
        and training.get("padding_free")
        and not training.get("packing")
        and length not in typed
    ):
        default = training.pop("max_length", None)  # the schema refuses it beside the route
        comments[:] = [c for c in comments if not c.startswith(f"{length}={default}: default")]
        comments.append(
            f"{length}: not written: training.padding_free without packing runs TRL's own "
            f"route, which applies no length (TRL 1.14.2 sft_trainer.py:1669-1684), and a "
            f"declared one is refused beside it; rows longer than the model's context are yours "
            f"to truncate (--packing keeps a length; --no-padding-free writes the default)"
        )
        warned.append(
            f"rows are not cut to a length (padding-free batching without packing on the "
            f"{engine or 'trl'} engine), so shorten any row longer than the model can read; "
            f"--packing or --no-padding-free keeps a length"
        )
    document["named_recipes"] = {"names": names, "overrides": typed}
    overrides = ", ".join(f"{key}={value}" for key, value in typed.items()) or "none"
    comments.append(
        f"named_recipes: {', '.join(names)}, applied in this order (`actuator recipes` lists "
        f"them), then the keys you typed ({overrides}). "
        + " ".join(f"{name}: {named.about(name)}" for name in names)
    )


def _not_dense_unscaled(model: str) -> str | None:
    """Why ``train`` keeps TRL's default (Liger off) for DPO and GRPO on ``model``: its family's
    key, the model type of its text decoder, is not one of :data:`DENSE_UNSCALED_MODEL_TYPES`, or
    its ``config.json`` cannot be read; ``None`` for a listed type. The key is the one the readers
    holding a loaded model use (``fastpath.families.family``: ``get_text_config().model_type``),
    read here from ``config.json`` as its ``text_config`` section's type, else the config's own;
    the two agree for every family on the list and in the engine's table. transformers also
    looks for a ``decoder``, ``generator`` or ``text_encoder`` section (5.15
    ``configuration_utils.py:1322-1325``); a config with one reads here as its own top-level
    type, which is on no list, so ``train`` keeps TRL's default for it."""
    from actuator.recipes import memory

    try:
        config = memory.read_config(model)
    except memory.Unavailable as why:
        return f"TRL's default (off): {model}'s config.json could not be read ({why})"
    text = config.get("text_config", config)
    family = text.get("model_type") if isinstance(text, dict) else None
    if family in DENSE_UNSCALED_MODEL_TYPES:
        return None
    return (
        f"TRL's default (off): {model}'s text model type is {family!r}, which is not "
        f"on the list of dense families whose chunked log-probabilities are the model's own "
        f"logits ({', '.join(sorted(DENSE_UNSCALED_MODEL_TYPES))}; a Mixture-of-Experts model "
        f"or one that scales its logits after the head is not)"
    )


def _fit_vllm(
    document: dict[str, Any], comments: list[str], typed: dict[str, Any], machine: Any, gpus: int
) -> None:
    """A named recipe's ``training.use_vllm`` kept only where vLLM's copy of the model fits the
    share of the GPU its engine gives vLLM (:func:`actuator.recipes.hardware.vllm_fits`);
    typed, or asked for by a typed ``--vllm-mode``, it is written as typed."""
    training = document.get("training", {})
    if not training.get("use_vllm") or {"training.use_vllm", "training.vllm_mode"} & set(typed):
        return
    why_not = hardware.vllm_fits(machine, document, processes=gpus)
    if why_not:
        training.pop("use_vllm")
        comments[:] = [c for c in comments if not c.startswith("training.use_vllm=")]
        comments.append(f"training.use_vllm: not written: {why_not}")


def _fit_two_gpus(
    document: dict[str, Any],
    comments: list[str],
    typed: dict[str, Any],
    machine: Any,
    gpus: int,
    *,
    kind: str,
    engine: str | None,
    offload: bool,
    out: Path,
) -> None:
    """Under ``--gpus 2`` on GRPO with vLLM and no ``--vllm-mode`` typed,
    ``training.vllm_mode: async`` (:data:`_ASYNC_WHY`), the fastest of the three ways two GPUs
    train it as measured, where the run takes it: one training process on the first GPU,
    vLLM's server on the second. That one process trains the rows per optimizer step the two
    would (per-device batch × accumulation × processes, accelerate's effective batch, the rows the
    modes were measured at), by ``gpus`` times the accumulation: the per-device batch, and with it
    the memory per GPU, stays, and so do the steps a pass and the learning rate's meaning.
    Not on the unsloth engine (it generates inside its training process), beside a container task
    set or with ``trainer_args.vllm_importance_sampling_correction`` off (the schema refuses
    both), under ``--fsdp-offload``, beside a typed ``--gradient-accumulation-steps`` (kept as
    typed, it is the two processes' rows), nor where one process cannot train what the two would
    (:func:`_one_process`). There TRL's default (colocate on both) stays, and a comment says
    why. It reads the document as :func:`_fit_memory` does, before the batch is fitted; vLLM's
    copy of the model, which :func:`_fit_vllm` found fits the colocated share of a training GPU,
    fits the server's larger share of the second."""
    training = document.get("training", {})
    if kind != "grpo" or gpus != 2 or not training.get("use_vllm") or "training.vllm_mode" in typed:
        return
    correction = (document.get("trainer_args") or {}).get("vllm_importance_sampling_correction")
    steps_key = "training.gradient_accumulation_steps"
    accumulation = int(training.get("gradient_accumulation_steps") or 1) * gpus
    why_not = (
        "the unsloth engine generates with vLLM inside its training process"
        if engine == "unsloth"
        else "a container task set's episodes are played as each batch is generated"
        if document["transform"].get("environment") is not None
        else "trainer_args.vllm_importance_sampling_correction is off, which async needs"
        if correction is not None and not correction
        else "--fsdp-offload shares the model between the GPUs"
        if offload
        else f"--gradient-accumulation-steps {typed[steps_key]} sets the rows per optimizer step "
        f"of {gpus} training processes, which one would train only by changing it"
        if steps_key in typed
        else _one_process(document, machine, gpus, out, accumulation)
    )
    if why_not:
        comments.append(
            f"training.vllm_mode: not written: TRL's default, colocate, with vLLM in each of "
            f"the two training processes, since async trains in one and {why_not}"
        )
        return
    training["vllm_mode"] = "async"
    before, training["gradient_accumulation_steps"] = accumulation // gpus, accumulation
    comments[:] = [c for c in comments if not c.startswith(f"{steps_key}=")]
    comments.append(f"training.vllm_mode=async: {_ASYNC_WHY}")
    comments.append(
        f"{steps_key}={accumulation}: {gpus} times {before}, so the one training process trains "
        f"the rows per optimizer step the {gpus} would (per-device batch × accumulation × "
        f"processes), and with them the steps a pass and the learning rate's meaning"
    )


def _one_process(
    document: dict[str, Any], machine: Any, gpus: int, out: Path, accumulation: int
) -> str | None:
    """Why one training process cannot train what ``gpus`` would, or ``None``: one of these GPUs
    does not hold the training by the memory estimate, so a launch on ``gpus`` processes shares
    the model (``memory.share``'s FSDP2 route), or, at ``accumulation`` (the rows per optimizer
    step kept), GRPO's own rule for whole groups of answers refuses it on one process (TRL's,
    ``group_size_problem``, which the launch asks too: an evaluation batch or a typed
    ``steps_per_generation`` sized for two). The estimate is :func:`_fit_memory`'s, on a copy of
    the document as it would be written."""
    from actuator.adapters.trl.methods import group_size_problem
    from actuator.recipes import memory

    cards = hardware.training_cards(machine, gpus)
    if not cards or None in cards:
        return "this machine reports no memory for its GPUs (nvidia-smi), so no GPU is known to hold the training"
    training = {**document["training"], "vllm_mode": "async"}
    training["gradient_accumulation_steps"] = accumulation
    recipe = parse_recipe(
        {**document, "training": training, "report": str(out), "budget": {"steps": 1}},
        source=str(out / RECIPE_FILENAME),
    )
    try:
        config = memory.read_config(str(document["model"]))
        e = memory.estimate(config, memory.as_loaded(config, memory.settings_of(recipe)))
    except memory.Unavailable as why:
        return f"the memory estimate cannot say one GPU holds the training ({why})"
    if memory.share(e, gpus, int(min(cards) * memory.GIB)).route != "ddp":
        return "by the memory estimate one GPU does not hold the training, so the two share the model"
    problem = group_size_problem(recipe, 1)
    return None if problem is None else f"on one TRL would refuse it: {problem.removesuffix(' Nothing was run.')}"


def _processes(document: Mapping[str, Any], gpus: int) -> int:
    """The training processes the run starts: one under ``training.vllm_mode: async``, which
    trains in one process beside vLLM's server on a GPU of its own (two GPUs in all: typed under
    ``--gpus 1``, or written by :func:`_fit_two_gpus` under ``--gpus 2``), else ``--gpus``."""
    return 1 if (document.get("training") or {}).get("vllm_mode") == "async" else gpus


def _fit_memory(
    document: dict[str, Any],
    comments: list[str],
    typed: dict[str, Any],
    machine: Any,
    gpus: int,
    *,
    kind: str,
    engine: str | None,
    offload: bool,
    available: dict[str, Callable[[], str | None]],
    out: Path,
    warned: list[str],
) -> None:
    """What Actuator chose, Actuator fits: where the memory estimate says each GPU's
    share of the training at the per-device batch train wrote (``memory.share``, on the route the
    launch takes at that batch: DDP when the whole term fits the smallest card, FSDP2 otherwise)
    exceeds the smallest card less a colocated vLLM's share, the largest of that batch's
    divisors, down to the method's least (``memory.fit_batch``, ``memory.least_batch``), that fits,
    with ``gradient_accumulation_steps`` multiplied by the same factor, so per-device batch ×
    accumulation × processes, and with it the learning rate's meaning and the step count, are
    unchanged; the comment gives both figures, as :func:`_fit_vllm` does for vLLM (none under
    ``--fsdp-offload``, whose estimate can fall below the process's peak, cause unknown: it
    states the fit). GRPO only where
    TRL's generation batch provably stays whole (``memory.refittable``). Then, where no batch fits
    in 16 bits and the user typed no ``--quant`` (``--quant null`` is typed), the 4-bit step:
    ``--low-memory``'s levers (the named recipe ``low-memory``, ``memory.low_keys``), each only
    where the method and the engine take it and it runs here (``available``), the batch refitted
    from the default with them, written only where that fits and the measurements' 16-bit load
    fits what their placement may fill (``hardware.placement_memory``, on the GPUs the run trains
    on; the launch's own bound, ``cli/launch._refuse_whole_loads``): the method Unsloth Studio
    documents for a choice the user has left open, QLoRA where LoRA does not fit the GPU, applied
    after the batch, so a run that fits in 16 bits keeps them. Never on a checkpoint stored in
    4 bits (``memory.stored_quantization``), whose own config already holds its base in 4 bits,
    nor under full fine-tuning, where a 4-bit base cannot train. Otherwise nothing new is written
    and the launch names the remedies (``cli/launch._check_fit``). A value the user typed (the
    batch, the accumulation, a lever) is never changed; CUDA only, where the estimate and the
    levers run.

    Where the estimate has no activation term (a model whose layer it does not inventory, the
    count route) and its floor fits (``memory.Share.floor``, the training with no activations, the
    one figure such an estimate has), no batch can be fitted by it, so the ladder's bottom rung is
    written (:func:`_floor_batch`): the method's least per-device batch, the accumulation raised to
    keep the rows per optimizer step; the 4-bit step there is taken on the floor. A typed
    ``trainer_args.auto_find_batch_size`` runs as typed, the batch with it.

    It reads the document before ``train`` has finished it: the run directory (``report``,
    under ``out``) and the length (``budget``, compiled from the split's rows after the fit,
    :func:`_compile_epochs`; the split is not written yet) come later, and the estimate reads
    neither (``memory.settings_of``),
    so it validates a copy that carries ``out`` and one step in their place. That copy fails
    only as the finished document would, and its refusal is raised here, never passed over: the
    user's own combination of keys refused as the final parse refuses it (``_main._cmd_train``),
    and anything else ``train``'s defect, not hidden. Where the estimate cannot be made
    (:class:`memory.Unavailable`: a config or a checkpoint's header it cannot read, padding-free
    batching without packing where no length applies: on every engine but actuator, and there
    with none declared) nothing is fitted or written and the run's estimate line says why
    (``memory.describe``). ``warned`` receives the short account's sentence for each change
    (``compile_train``'s ``notices``)."""
    from actuator.recipes import memory

    batch_key = "training.per_device_train_batch_size"
    steps_key = "training.gradient_accumulation_steps"
    if machine.kind != "cuda" or engine == "mlx" or {batch_key, steps_key} & set(typed):
        return
    if (typed.get("trainer_args") or {}).get("auto_find_batch_size"):
        return  # the user's own batch search, which starts from the batch as it is
    cards = hardware.training_cards(machine, gpus)
    if not cards or None in cards:
        return
    card = int(min(cards) * memory.GIB)
    vllm, whose = hardware.colocated_share(document)
    room = int(card * (1 - vllm))
    recipe = parse_recipe(
        {**document, "report": str(out), "budget": {"steps": 1}},
        source=str(out / RECIPE_FILENAME),
    )
    refit = memory.refittable(kind, document.get("trainer_args"))
    try:
        config = memory.read_config(str(document["model"]))
        # A checkpoint stored in 4 bits reads its own quantization (no second one is written).
        s = memory.as_loaded(config, memory.settings_of(recipe))
        # The estimate raises Unavailable only from the model's config and its count, which this
        # first call reads; the later calls, on the same config, cannot.
        first = memory.share(memory.estimate(config, s), gpus, card, offload=offload)
    except memory.Unavailable:
        return  # the run's estimate line says why (`memory.describe`)
    if first.need is not None and first.need <= room:
        return
    if first.need is None and first.floor <= room:
        if refit:
            _floor_batch(document, comments, warned, s, kind, gpus)
        return
    if not refit:
        return
    gib = memory.GIB
    against = f"{'the GPU' if gpus == 1 else 'the smallest GPU'}'s {min(cards):.1f} GiB" + (
        f" less the {vllm:g} of it {whose}" if vllm else ""
    )
    found = memory.fit_batch(config, s, gpus, card, room, offload=offload)
    levers: dict[str, Any] = {}
    skipped: list[str] = []
    spill = ""
    if found is None:  # the 4-bit step
        if "quantization" in typed or s.quantization is not None:
            return  # typed, written, or a checkpoint stored in 4 bits: never a second one
        for key, value in memory.low_keys(s).items():
            if key in typed or _not_taken_by(document, kind, engine, key, value):
                continue
            if engine == "unsloth" and key == "training.use_liger_kernel":
                continue  # the engine patches the same layers with its own kernels
            why_not = available[key]()
            if why_not:
                skipped.append(f"{key} ({why_not})")
                continue
            levers[key] = value
        if "quantization" not in levers:
            return
        low = replace(s, **{key.removeprefix("training."): value for key, value in levers.items()})
        if first.need is None:  # no activation term: the levers on the floor, at the batch as is
            low_estimate = memory.estimate(config, low)
            each_low = memory.share(low_estimate, gpus, card, offload=offload)
            found = (low, low_estimate, each_low) if each_low.floor <= room else None
        else:
            found = memory.fit_batch(config, low, gpus, card, room, offload=offload)
        if found is None:
            return
        if found[1].scoring > int(hardware.spill_bound(cards) * gib):
            placed = hardware.placement_memory(machine.gpu_ids[:gpus])
            if placed is None or found[1].scoring > sum(placed):
                return  # unread, or past what the placement may fill: the launch names remedies
            spill = ", part of it in this computer's memory, so they run slower"
    fitted, _, each = found
    factor = s.batch // fitted.batch
    training = document["training"]
    steps = int(training.get("gradient_accumulation_steps", 1)) * factor
    rows = fitted.batch * steps * gpus
    default = next((c for c in comments if c.startswith(f"{batch_key}=")), "")
    reason = default.partition(": default chosen because ")[2]
    batch = ""
    if factor > 1:
        training["per_device_train_batch_size"] = fitted.batch
        training["gradient_accumulation_steps"] = steps
        comments[:] = [c for c in comments if not c.startswith((f"{batch_key}=", f"{steps_key}="))]
        batch = (
            f"{batch_key}={fitted.batch}, {steps_key}={steps}: the default is {s.batch} per device"
            + (f" ({reason})" if reason else "")
        )
    for key, value in levers.items():
        _put(document, key, value)
    where = "this GPU" if gpus == 1 else "these GPUs"
    if levers:
        warned.append(
            f"training does not fit {where} in 16 bits, so the model's weights are held in 4 "
            f"bits while it trains (QLoRA); --quant null keeps 16 bits"
        )
    if factor > 1:
        warned.append(
            f"to fit {where}, it trains on {fitted.batch} examples at a time"
            f"{' on each GPU' if gpus > 1 else ''} instead of {s.batch}, {steps} times for each "
            f"step, so each step still learns from {rows} examples"
        )

    # Under --fsdp-offload every share here is the offload figure, which can fall below the
    # process's peak (cause unknown): the comments then state the fit, not how much it takes.
    def about(share: int | None) -> str:
        return "" if offload or share is None else f" about {share / gib:.1f} GiB"

    if not levers:
        comments.append(
            f"{batch}; by the memory estimate {s.batch} at a time needs{about(first.need)} "
            f"{first.where}, more than {against}, and {fitted.batch} "
            f"at a time with {steps} accumulation steps{about(each.need)} "
            f"{each.where}, which fits: the same {rows} rows per optimizer step, so the learning "
            f"rate and the step count are unchanged (--per-device-train-batch-size and "
            f"--gradient-accumulation-steps set them yourself)"
        )
        return
    written = ", ".join(f"{key}={value}" for key, value in levers.items())
    if first.need is None:  # the floor decided it; the batch at the ladder's bottom rung
        comments.append(
            f"{written}: --low-memory's levers (the named recipe low-memory; the base held in 4 "
            f"bits, QLoRA), written because before any batch is counted 16-bit training needs"
            f"{about(first.floor)} {first.where}, more than {against}, and with them"
            f"{about(each.floor)} {each.where} ({memory.basis(fitted)}), which fits; the "
            f"measurements before and after training still score the 16-bit model{spill}; --quant "
            f"null keeps 16 bits, and the launch then names what fits"
            + (f"; not written: {', '.join(skipped)}" if skipped else "")
        )
        _floor_batch(document, comments, warned, fitted, kind, gpus)
        return
    least = memory.least_batch(kind)
    at_least = memory.share(
        memory.estimate(config, replace(s, batch=least)), gpus, card, offload=offload
    )
    comments.append(
        f"{written}: --low-memory's levers (the named recipe low-memory; the base held in 4 bits, "
        f"QLoRA), written because no per-device batch down to {least} fits in 16 bits: at "
        f"{least} 16-bit training needs{about(at_least.need)} {at_least.where}, more "
        f"than {against}, and with them {fitted.batch} at a time needs{about(each.need)} "
        f"{each.where} ({memory.basis(fitted)}), which fits; the "
        f"measurements before and after training still score the 16-bit model{spill}; --quant "
        f"null keeps 16 bits, and the launch then names what fits"
        + (f"; not written: {', '.join(skipped)}" if skipped else "")
    )
    if batch:
        comments.append(
            f"{batch}; with the 4-bit levers {fitted.batch} at a time and {steps} accumulation "
            f"steps fit, the same {rows} rows per optimizer step, so the learning rate and the "
            f"step count are unchanged"
        )


def _floor_batch(
    document: dict[str, Any], comments: list[str], warned: list[str], s: Any, kind: str, gpus: int
) -> None:
    """The ladder's bottom rung (:func:`_fit_memory`), where the memory estimate counts no
    activations for the model's layers and its floor fits: the method's least per-device batch
    that divides the default's (``memory.least_batch``), with ``gradient_accumulation_steps``
    multiplied by the same factor, so the rows per optimizer step, the learning rate's meaning and
    the step count are the default's. No batch above it can be shown to fit before training.
    transformers' ``auto_find_batch_size`` finds one only after the spend. On each out-of-memory
    error it lowers the per-device batch alone (5.15.1 ``trainer.py:2481-2500``), so the rows per
    step shrink, and it runs the whole loop again on a new ``TrainerState`` (``:1443-1444``,
    ``:1553``), so the steps already trained are spent again and the step stream restarts. Actuator
    writes it nowhere; Axolotl offers it only as a key the user sets. The cost: such a model trains
    at a small per-device batch on a card that could hold more."""
    from actuator.recipes import memory

    least = memory.least_batch(kind)
    batch = next((b for b in range(least, s.batch + 1) if s.batch % b == 0), None)
    if batch is None or batch == s.batch:
        return
    batch_key = "training.per_device_train_batch_size"
    steps_key = "training.gradient_accumulation_steps"
    training = document["training"]
    steps = int(training.get("gradient_accumulation_steps", 1)) * (s.batch // batch)
    rows = batch * steps * gpus
    default = next((c for c in comments if c.startswith(f"{batch_key}=")), "")
    reason = default.partition(": default chosen because ")[2]
    training["per_device_train_batch_size"] = batch
    training["gradient_accumulation_steps"] = steps
    comments[:] = [c for c in comments if not c.startswith((f"{batch_key}=", f"{steps_key}="))]
    comments.append(
        f"{batch_key}={batch}, {steps_key}={steps}: the default is {s.batch} per device"
        + (f" ({reason})" if reason else "")
        + f"; the memory estimate counts no activations for this model's layers, so no larger "
        f"batch can be shown to fit before training, and the method's least is written, with the "
        f"accumulation raised to keep the same {rows} rows per optimizer step, so the learning "
        f"rate and the step count are unchanged (--per-device-train-batch-size and "
        f"--gradient-accumulation-steps set them yourself)"
    )
    warned.append(
        f"how much memory this model's activations take is not estimated, so it trains on "
        f"{batch} example{'' if batch == 1 else 's'} at a time"
        f"{' on each GPU' if gpus > 1 else ''} instead of {s.batch}, {steps} times for each "
        f"step, so each step still learns from {rows} examples"
    )


def _compile_epochs(
    document: dict[str, Any],
    comments: list[str],
    typed: dict[str, Any],
    composed: dict[str, tuple[Any, str]],
    kind: str,
    rows: Validated,
    train_rows: int,
    gpus: int,
) -> None:
    """``budget.epochs`` written as the fixed ``budget.steps`` it compiles to, with the
    arithmetic (:func:`steps_for_epochs`, over the training split's rows); the processes are
    ``--gpus``. A recipe states one length, so the epochs are recorded in the comment and in
    ``named_recipes``. On a container task set (the data step's shape ``tasks``) whose length
    the default named recipe gives, no length typed, the steps of TRL's own recipe for that
    route are written in place of the passes (:data:`_TASK_SET_STEPS`). Then a one-step run gets
    no warmup: transformers warms up over ``ceil(ratio × steps)`` steps
    (``training_args.py:2112-2114``) at a learning rate rising from 0
    (``optimization.py:101-104``), so its one step would train at 0."""
    budget, training = document["budget"], document.get("training", {})
    name = composed.get(named.EPOCHS, (None, None))[1]
    if (
        rows.shape == "tasks"
        and "epochs" in budget
        and named.EPOCHS not in typed
        and name == named.DEFAULT
    ):
        budget.pop("epochs")
        budget["steps"] = _TASK_SET_STEPS
        comments[:] = [c for c in comments if not c.startswith(f"{named.EPOCHS}=")]
        comments.append(
            f"budget.steps={_TASK_SET_STEPS}: named recipe {name}, {_TASK_SET_STEPS_WHY}"
        )
    if "epochs" in budget:
        epochs = budget.pop("epochs")
        try:
            steps, arithmetic = steps_for_epochs(
                train_rows,
                epochs,
                kind=kind,
                batch=training.get("per_device_train_batch_size", 1),
                accumulation=training.get("gradient_accumulation_steps", 1),
                processes=gpus,
                shape=rows.shape,
                trainer_args=document.get("trainer_args"),
            )
        except ActuatorRefusal as exc:
            raise ActuatorRefusal(
                f"{exc} Nothing was written.", code=exc.code, facts=exc.facts, remedies=exc.remedies
            ) from None
        budget["steps"] = steps
        source = (
            f"--epochs {epochs}"
            if named.EPOCHS in typed
            else f"named recipe {name}, {_TRL_PASSES_WHY.format(kind=kind.upper())}"
            if name == named.DEFAULT and kind in _TRL_PASSES
            else f"named recipe {name}"
        )
        comments[:] = [c for c in comments if not c.startswith(f"{named.EPOCHS}=")]
        comments.append(f"budget.steps={steps}: {source}, compiled to a fixed count: {arithmetic}")
    warmup = "training.warmup_ratio"
    if budget.get("steps") == 1 and training.get("warmup_ratio") and warmup not in typed:
        training["warmup_ratio"] = 0.0
        comments[:] = [c for c in comments if not c.startswith(f"{warmup}=")]
        comments.append(
            f"{warmup}=0.0: the run is one step, and a warmup over ceil(ratio × 1) = 1 step would "
            f"train it at a learning rate of 0 (transformers' get_warmup_steps and linear "
            f"schedule); more examples, or --epochs, give it more steps"
        )


def _refuse_overlap(
    record: dict[str, Any],
    split_: tuple,
    sources: list[Validated],
    names: list[str],
    spec: str,
) -> None:
    """The gate's contamination check of the written training rows (Tulu 3's criterion,
    ``data.rows.contamination``), refused when a test item is more than half covered by runs of
    eight words from one training prompt, naming every such row (the record's own
    ``overlapping_rows``, as ``actuator data split`` and the search print them; in a mix, by its
    dataset) and up to ten items with their share (the run directory, with ``split.json``, is
    removed with the refusal)."""
    parts = split_[1]
    starts = [sum(len(source.rows) for source in sources[:n]) for n in range(len(sources))]

    def row(i: int) -> str:
        if len(sources) == 1:
            return str(i + 1)
        n = max(n for n, start in enumerate(starts) if start <= i)
        return f"{i - starts[n] + 1} of {names[n]}"

    for check in record["contamination"].values():
        if check["status"] == "overlap":
            found = ", ".join(row(parts["train"][i]) for i in check["overlapping_rows"])
            found += " of your data" if len(sources) == 1 else ""
            shown = "; ".join(
                f"test question {match['item'] + 1} ({match['prompt'][:60]!r}), "
                f"{match['score']:.0%} covered"
                for match in check["matches"][:10]
            )
            more = len(check["matches"]) - 10
            shown += f"; and {more} more test questions" if more > 0 else ""
            raise ActuatorRefusal(
                f"Some of your training examples repeat questions from the test your model is "
                f"judged on ({spec}): rows {found} hold more than half of a test "
                f"question's words in runs of 8 words, Tulu 3's line for a copied question "
                f"({shown}), so a score on that test could be remembered rather than learned. "
                f"Remove those rows, or judge with another test (--eval heldout, your own "
                f"unseen rows, is the default). Nothing was trained."
            )
        if check["status"] != "clean":
            raise ActuatorRefusal(
                f"Your training examples could not be checked against the test your model is "
                f"judged on ({spec}): {check['reason']}. Judge with another test (--eval "
                f"heldout, your own unseen rows), or fix what the reason names. Nothing was "
                f"trained."
            )


def _gate_comment(spec: str, *, tasks: bool = False) -> str:
    """``preserve[0]``'s comment: what the gate compares, in plain words (``tasks``: for a
    container task set, whose unseen rows are tasks)."""
    head = f"preserve: probe {spec} with setpoint no-regression is the gate"
    if spec == DEFAULT_EVAL and tasks:
        return (
            f"{head}: the original and the trained model each play the unseen tasks held back "
            f"from the task set, scored by the tasks' own tests, and the export is blocked if the "
            f"trained one does worse"
        )
    if spec == DEFAULT_EVAL:
        return (
            f"{head}: the original and the trained model both answer the unseen rows held back "
            f"from your own data, and the export is blocked if the trained one does worse; "
            f"--eval also takes a probe pack (format-invariants) or lm-eval:<task>"
        )
    if spec.startswith("lm-eval:"):
        return (
            f"{head}: the benchmark task {spec.removeprefix('lm-eval:')} from "
            f"lm-evaluation-harness, run on the original and the trained model; the export is "
            f"blocked if the trained one does worse"
        )
    return (
        f"{head}: the export is blocked if the trained model scores lower on it than the "
        f"original"
    )


def _data_comments(
    data: list[str],
    locals_: list[Path | None],
    sources: list[Validated],
    unused: tuple[str, ...],
    args: Any,
    folder: Path,
    split_: tuple,
    warned: list[str],
    *,
    tasks: str | None = None,
) -> list[str]:
    """``transform.dataset``'s comments: where the rows came from, how they were mapped,
    split and mixed, and what they were checked against. ``warned`` receives the short
    account's sentence for each Hub dataset not pinned to a revision (``compile_train``'s
    ``notices``). ``tasks``: a container task set's source as its split's record names it, the
    data step having resolved a Hub id to its commit, so no note of an unpinned one applies."""
    described, notes = [], []
    for spec, local, rows in zip(data, locals_, sources, strict=True):
        if tasks is not None:
            described.append(f"the container task set {tasks}")
            continue
        if local is not None:
            described.append(f"{local.resolve()} ({rows.sha256})")
            continue
        repo, config, part, revision = hub_parts(spec)
        configured = f" (configuration {config})" if config else ""
        described.append(
            f"the Hugging Face Hub dataset {repo}'s {part} split{configured} ({rows.sha256} of "
            f"its rows)"
        )
        if revision is None:
            notes.append(
                f"NOTE --data {spec} is not pinned: it reads whatever the Hub's main is on the "
                f"day, so this run may not reproduce; pin it as {spec}@<revision>"
            )
            warned.append(
                f"{spec} is not pinned to a revision, so a later run may read different rows: "
                f"give it as {spec}@<revision>"
            )
        if not rows.revision_verified:  # pinned, and read from the copy datasets already held
            notes.append(
                f"NOTE --data {spec}: the Hugging Face Hub could not be asked, or the datasets "
                f"library is in offline mode, so the copy of this dataset already on this "
                f"computer was read, and it may not be revision {revision}; split.json records "
                f"revision_verified: false"
            )
    mixed, parts, mixing, fractions = split_
    typed = getattr(args, "columns", None)
    renamed = f", read through --columns {typed}" if typed else ""
    held = (
        f"{fractions['unseen']:.0%} unseen and {fractions['dev']:.0%} development rows held out"
        if "dev" in parts
        else f"{fractions['unseen']:.0%} unseen rows held out and every other row trained on "
        f"(development rows are held out only for training.select_best, or with --dev)"
    )
    check = (
        "the unseen rows are the test, so there is nothing to check them against: they are split "
        "from the same rows and never trained on"
        if args.eval == DEFAULT_EVAL
        else f"the training rows are checked against {args.eval}'s test items (a pack's "
        f"prompts; an lm-eval task's text it declares for decontamination, else its prompt): "
        f"an item more than half covered by runs of 8 words from one training prompt is "
        f"refused (Tulu 3's check)"
    )
    if mixing is None:
        counted = f"{len(mixed.rows)} tasks" if tasks else f"{len(mixed.rows)} {mixed.shape} rows"
        what = f"the training split of {described[0]}{renamed}: {counted}"
    else:
        how = (
            "drawn by the weights "
            + ", ".join(f"{entry['weight']:g}" for entry in mixing["sources"])
            + " (--mix-weights; datasets' interleave_datasets, stopping when one runs out, as "
            "LLaMA-Factory's interleave_probs does)"
            if mixing["strategy"] != "concat"
            else "one after another (no --mix-weights; LLaMA-Factory's concat)"
        )
        counts = ", ".join(
            f"{entry['mixed']} of {entry['train']} training rows from {name}"
            for name, entry in zip(data, mixing["sources"], strict=True)
        )
        what = (
            f"one mixed training split of {' and '.join(described)}{renamed}: each split on its "
            f"own, then the training rows mixed {how}: {counts}; split.json records the mix"
        )
    out = [
        (
            f"transform.dataset: {what}, which the data step (seed {SPLIT_DEFAULTS['seed']}, "
            f"{held}) writes to {folder} with split.json; {check}"
        )
    ]
    if unused:
        rides = (
            "--columns reads only the columns it names, so one it does not name is not read at "
            "all, and one it names that is not one of TRL's own fields rides beside each row, "
            "where a reward can read it"
            if typed
            else "one that is not one of TRL's own fields still rides beside each row, where a "
            "reward can read it; --columns names the columns to read"
        )
        out.append(f"not trained on: the column(s) {', '.join(unused)} of your data ({rides})")
    return out + notes


def _mix_weights(text: str | None, sources: int) -> list[float] | None:
    """``--mix-weights W1,W2,...`` (the flag's raw string) as one positive weight per dataset, the
    probabilities ``datasets.interleave_datasets`` draws by once normalized; ``None`` without
    the flag. Refused in a sentence otherwise, as ``--columns`` is."""
    if text is None:
        return None
    if sources < 2:
        raise ActuatorRefusal(
            f"--mix-weights {text} says how to mix several datasets, and you gave one. Give "
            f"several (actuator train A.jsonl B.jsonl --mix-weights 0.7,0.3), or leave out "
            f"--mix-weights. Nothing was written."
        )
    try:
        weights = [float(part) for part in text.split(",")]
    except ValueError:
        weights = []
    if len(weights) != sources or not all(math.isfinite(w) and w > 0 for w in weights):
        raise ActuatorRefusal(
            f"--mix-weights {text}: give one positive number per dataset, in the order the "
            f"datasets are named, separated by commas ({sources} datasets, so for example "
            f"--mix-weights {','.join(['1'] * sources)}). Nothing was written."
        )
    return weights


def _spec(entry: dict[str, Any]) -> str:
    return f"{entry['id']}@{entry['revision']}"


def _reward(spec: str | None) -> str | None:
    """``--reward`` as the recipe holds it: each reward file's path, and each reward model's
    directory (``rm:<directory>`` that exists here), made absolute, so ``actuator run`` and
    ``actuator resume`` of the written recipe find it from any directory, as ``--model`` and the
    dataset are; a Hub id (``rm:owner/repo@revision``) stays as written. The grammar is
    ``transform.reward``'s: comma-separated entries, each with an optional
    ``=weight``, a file entry ``path.py:function``."""
    if not spec:
        return spec
    entries = []
    for item in spec.split(","):
        head, equals, weight = item.rpartition("=")
        entry = (head if equals else item).strip()
        path, colon, function = entry.rpartition(":")
        if colon and function and path.endswith(".py"):
            entry = f"{Path(path).expanduser().resolve()}:{function}"
        elif entry.startswith("rm:") and entry.removeprefix("rm:").strip():
            local = Path(entry.removeprefix("rm:").strip()).expanduser()
            if local.exists():
                entry = f"rm:{local.resolve()}"
        entries.append(f"{entry}={weight.strip()}" if equals else entry)
    return ",".join(entries)


def _as_typed(key: str, value: Any) -> str:
    """The flag as the user typed it: ``--x``, ``--no-x``, or ``--x VALUE``."""
    if isinstance(value, bool):
        return named.flag(key) if value else "--no-" + named.flag(key)[2:]
    return f"{named.flag(key)} {named.as_yaml(value)}"


def _not_taken_by(
    document: dict[str, Any], kind: str, engine: str | None, key: str, value: Any = None
) -> str | None:
    """Who does not take a key at ``value`` (the method, or the engine), or ``None`` where it
    is taken: ``quantization`` where a ``lora:`` adapter trains, ``affine4`` on the mlx engine
    only and ``nf4`` on the others, and never on a checkpoint stored in bitsandbytes 4-bit, whose
    own config already holds its base in 4 bits (:func:`_stored_in_4bit`), ``packing`` on SFT only
    (the schema's rules), a toggle where
    its trainer takes it (``TOGGLE_KINDS``; on distillation vLLM only on-policy and activation
    offloading only off it), on the mlx engine none of :data:`MLX_REFUSED` (the schema's
    refusals), any other key always."""
    field = key.removeprefix("training.")
    if engine == "mlx" and ((key == "quantization" and value != "affine4")
                            or field in MLX_REFUSED):
        return "the mlx engine"
    if key == "quantization":
        if engine != "mlx" and value == "affine4":
            return "an engine other than mlx"
        if _stored_in_4bit(str(document.get("model", ""))):
            return "a checkpoint stored in 4 bits, which holds its base in 4 bits already,"
        return None if "lora" in document else kind
    if key == "training.packing":
        return None if kind == "sft" else kind
    on_policy = document.get("training", {}).get("distill_on_policy")
    if kind == "distill" and field in ("use_vllm", "vllm_mode") and not on_policy:
        return "distillation without training.distill_on_policy"
    if kind == "distill" and field == "activation_offloading" and on_policy:
        return "on-policy distillation (DistillationConfig has no activation_offloading)"
    kinds = TOGGLE_KINDS.get(field)
    return None if kinds is None or kind in kinds[0] else kind


def _stored_in_4bit(model: str) -> bool:
    """Whether ``model``'s checkpoint is stored in bitsandbytes 4-bit
    (``memory.stored_quantization``, from its config), so ``train`` writes no second
    quantization beside it; ``False`` where its config cannot be read."""
    from actuator.recipes import memory

    try:
        return memory.stored_quantization(memory.read_config(model)) is not None
    except memory.Unavailable:
        return False


def _put(document: dict[str, Any], key: str, value: Any) -> None:
    *parents, leaf = key.split(".")
    node = document
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = value


def _example(spec: str) -> str:
    """``example:<name>``: the dataset of that name shipped in the wheel, as a path, so a
    first run needs no clone; any other ``--data`` is returned as typed."""
    if not spec.startswith(EXAMPLE):
        return spec
    shipped = resources.files("actuator.examples")
    names = sorted(p.name.removesuffix(".jsonl") for p in shipped.iterdir() if p.name.endswith(".jsonl"))
    name = spec.removeprefix(EXAMPLE)
    if name not in names:
        raise ActuatorRefusal(
            f"--data {spec}: no shipped example is named {name!r}; shipped: "
            f"{', '.join(EXAMPLE + n for n in names)}. Nothing was written."
        )
    return str(shipped / f"{name}.jsonl")


def _model(flag: str, spec: str, comments: list[str], warned: list[str]) -> str:
    """``--model``/``--teacher`` as the recipe holds it: an existing local path written
    absolute, a missing path-shaped one refused, anything else a Hub id. ``warned`` receives the
    short account's sentence for a Hub id not pinned to a revision (``compile_train``'s
    ``notices``)."""
    path = Path(spec).expanduser()
    if path.exists():
        return str(path.resolve())
    # flows' one path-shape rule (a /, ./, ../ or ~ prefix, or a data-file suffix):
    # written as-is, a missing path would be loaded as a Hub id after the recipe is written.
    if looks_like_local_dataset_path(spec):
        raise ActuatorRefusal(
            f"--{flag} {spec}: {path.resolve()} does not exist, and a path is never looked "
            f"up on the Hub. Point --{flag} at a model directory, or give a Hub id as "
            f"owner/repo@revision. Nothing was written."
        )
    if hub_source(spec)[1] is None:
        comments.append(
            f"NOTE --{flag} {spec} is not pinned: the run's receipt records the exact revision "
            f"it used, but a later run may resolve a changed main; pin it as "
            f"owner/repo@<revision> to keep runs on one revision"
        )
        warned.append(
            f"{'the teacher ' if flag == 'teacher' else ''}{spec} is not pinned to a revision, so "
            f"a later run may get a changed model: give it as {spec}@<revision>"
        )
    return spec
