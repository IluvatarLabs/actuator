"""The Mac engine (``training.engine: mlx``): mlx-lm's own LoRA trainer and fuser, and
mlx-lm-lora's preference and GRPO trainers, as child processes.

On Apple Silicon a recipe trains with MLX (Apple's machine-learning library) rather than
PyTorch on MPS: SFT with mlx-lm, and DPO, ORPO and GRPO with mlx-lm-lora, the trainers built
on mlx-lm. Nothing here trains, adapts
or fuses: :func:`train_to_artifact` writes the data step's split where the trainer reads it,
writes one config file holding every value, runs ``python -m mlx_lm lora`` (SFT) or mlx-lm-lora's
``mlx_lm_lora.train`` (the others) and then ``python -m mlx_lm fuse --dequantize``, and returns a
Hugging Face checkpoint that transformers loads unchanged, so the gate scores the exact artifact
in its torch measurement process. With ``quantization: affine4`` (QLoRA) the adapter trains on a
4-bit copy of the base that ``python -m mlx_lm convert --quantize`` makes, and is fused onto the
16-bit base, so the gate, chat and export get 16-bit weights. Each loss report the trainer
prints becomes a row of ``<run>/metrics.jsonl``. The trainer's rows, config, 4-bit copy and
adapter live in a temporary directory removed when the fuse is done, as the TRL engine's
checkpoints do: only the fused model is written under the run, where the gate exports or
removes it.

Nothing imports ``mlx``, ``mlx_lm`` or ``mlx_lm_lora`` in this process: ``actuator train`` asks
:func:`mlx_unavailable` on every machine, and the trainer's GPU state belongs to its child.

Where mlx-lm 0.32.2 differs from the TRL engine, and nothing in its CLI
changes it:

* loss on a chat row's **last** message only (``tuner/datasets.py:67-77``), where TRL's
  assistant-only loss covers every assistant turn; the same on one-answer conversations;
* every row but plain text framed by the model's chat template (``tuner/datasets.py:58-129``),
  unless most prompts already hold that template's chat markup (``appliance._kept_as_written``),
  where SFT writes raw ``text`` rows (``TextDataset``) so the markup is not wrapped a second time
  and DPO/ORPO/GRPO are refused in favour of the TRL engine; a model with no template is refused
  here (:func:`mlx_unavailable`): its text-prompt rows train on the TRL engine, and its
  conversation rows on none. The gate scores this engine's held-out rows framed as it trains
  them (``eval.heldout.plan``);
* no gradient clipping (``tuner/trainer.py:247-261``; transformers clips at 1.0);
* whole batches only: each epoch leaves out its ``rows % batch`` longest rows
  (``tuner/trainer.py:112-139``).

Where mlx-lm-lora 5.10.2 differs from the TRL engine, and nothing in its CLI
changes it:

* DPO and GRPO hold a second copy of the base as the reference model, GRPO even at ``beta`` 0
  (``train.py:1397-1403``), where TRL's LoRA run switches the adapter off instead;
* each example is one user message after an optional system message, with one reply per
  answer and no tools (``trainer/datasets.py:17-49``, ``:184-245``, ``:299-414``); other rows
  are refused here (:func:`mlx_unavailable`);
* DPO and ORPO draw a random whole batch at every iteration (``trainer/dpo_trainer.py:524-532``,
  ``trainer/orpo_trainer.py:522-530``), where TRL passes over every row once per epoch;
* a GRPO prompt always has a system message, an empty one where the row has none, since
  mlx-lm-lora otherwise adds its own instruction to answer in ``<think>`` and ``<answer>`` tags
  (``trainer/datasets.py:33-35``); it samples with top-p 0.95 and top-k 20
  (``trainer/grpo_trainer.py:63-67``) and also stops at ``</answer>`` (``:843``), where TRL
  samples from the whole distribution; a reward receives no ``completion_ids``;
* no gradient clipping, as mlx-lm.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from actuator.adapters.mlx.eval import evaluate_heldout, evaluate_pair
from actuator.errors import ActuatorDefect, ActuatorRefusal, install_command

if TYPE_CHECKING:
    from actuator.data.rows import Validated
    from actuator.recipes.schema import ApplianceRecipe

__all__ = [
    "MLX_CANNOT",
    "MLX_HARD_UNSUPPORTED",
    "MLX_IGNORED_KEYS",
    "evaluate_heldout",
    "evaluate_pair",
    "grpo_rewards",
    "joined",
    "mlx_cannot_check",
    "mlx_key_notes",
    "mlx_missing",
    "mlx_refusal",
    "mlx_unavailable",
    "parts_refusal",
    "train_to_artifact",
]

MLX_IGNORED_KEYS: dict[str, str] = {
    "use_liger_kernel": "CUDA-only Triton kernels; ignored on Apple Silicon MLX",
    "expandable_segments": "CUDA memory allocator setting; ignored on Apple Silicon unified memory",
    "activation_offloading": "CUDA host-offload setting; Apple Silicon uses unified memory",
    "packing": "ignored on mlx-lm (trains un-packed sequences natively)",
    "padding_free": "CUDA FlashAttention varlen setting; ignored on mlx-lm",
    "save_total_limit": "checkpoint rotation is not enforced by mlx-lm; ignored",
    "report_to": "external logger integrations are ignored by mlx-lm (metrics.jsonl is still written)",
    "enable_thinking": "template thinking toggle is left to the model's chat template on mlx-lm",
    "chat_template": "custom chat template cloning is left to the tokenizer on mlx-lm",
    "experts_in_4bit": "CUDA bitsandbytes MoE expert quantization; ignored on Apple Silicon MLX",
    "moe_chunk_size": "CUDA MoE MLP sequence chunking; ignored on Apple Silicon MLX",
    "ple_cpu_offload": "CUDA host-offload setting; Apple Silicon uses unified memory",
}
"""Recipe ``training:`` keys safely ignored on MLX with a transparent note in the receipt."""

MLX_HARD_UNSUPPORTED: tuple[str, ...] = ("use_vllm", "vllm_mode", "qat_scheme")
"""Keys that genuinely cannot execute on Apple Silicon MLX (CUDA-only vLLM / torchao QAT)."""

MLX_CANNOT: dict[str, str] = {
    "canary": "run the general-skills check",
    "safety": "guard training against broken or spiking gradients",
    "preserve": "keep the model close to what it already knew",
    "preserve_kl": "keep the model close to what it already knew",
    "replay_mix": "mix general examples into training",
    "adaptive_kl": "adjust how closely the model keeps to what it already knew",
    "control": "run the training controls",
    "probe_scores": "score the checks while training runs",
    "select_best": "keep the best checkpoint",
    "early_stopping_patience": "stop training early when the model stops improving",
    "early_stop": "stop training early when the model stops improving",
}
"""What a run may ask that the general engine makes and the Mac engine cannot, each said as what
it does (the app shows it as is): mlx-lm's own loop has no canary pass, no hook for the training
controls or for scoring while it trains, keeps its last adapter and trains to its end. A run
that asks for one trains on the general engine where the engine is chosen for it
(``recipes/train._engine``) and is refused where the Mac engine is named, before anything is
downloaded (:func:`mlx_refusal`): a requested check is made or refused, never dropped. Only what
the general engine makes in the run's own check counts: the canary in the one-process check
alone (``pipeline._run_fast_pipeline``; beside any other check it is refused on every engine,
``pipeline.unmade_check``), and of the checks named beside the held-back examples only a probe
pack (:func:`mlx_cannot_check`)."""


def mlx_cannot_check(pack: str) -> str:
    """What the Mac engine cannot make of a probe pack named beside the held-back examples
    (``preserve``, ``eval.checks``, ``actuator train --eval``) in its one-process check, which
    judges the held-back examples alone (``pipeline._run_fast_mlx``) where the general engine's
    scores the pack too. A run judged on the saved file (``eval_mode: strict``) scores packs in
    its measurement process, on any engine; an lm-eval task, which that check alone makes, and
    ``canary`` named as a check, which no check scores, are refused in the one-process check on
    every engine (``pipeline.unmade_check``), so neither is a reason to change engines."""
    return f"run the {pack} check"


def joined(items: list[str], last: str) -> str:
    """``a``, ``a or b``, ``a, b or c`` (``last`` the word before the last item)."""
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {last} {items[-1]}"


def mlx_refusal(asked: list[tuple[str, str, str, str]], *, engine: str, ends: str) -> str:
    """The refusal of a run that names the Mac engine and asks for what it cannot do: ``asked``
    holds ``(what it does, the flag or key as written, how it is left out, the flag or key)``,
    a flag left out of the command (``leave out``) and a key removed from the recipe
    (``remove``). The first sentence names each by what it does, with every form it was asked in
    (the app shows it as is); the second gives both ways on: ``engine`` without the Mac engine,
    or each flag left out and each key removed to keep it."""
    shown: dict[str, list[str]] = {}
    ways: dict[str, list[str]] = {}
    for what, written, verb, name in asked:
        shown.setdefault(what, [])
        ways.setdefault(verb, [])
        shown[what] += [] if written in shown[what] else [written]
        ways[verb] += [] if name in ways[verb] else [name]
    cannot = joined([f"{what} ({', '.join(forms)})" for what, forms in shown.items()], "or")
    keep = " and ".join(f"{verb} {joined(names, 'and')}" for verb, names in ways.items())
    return (
        f"The Mac engine cannot {cannot}. {engine} to train with the general engine, or {keep} "
        f"to keep the Mac engine. {ends}"
    )

_OPTIM_MAP: dict[str, str] = {
    "adamw": "adamw",
    "adamw_torch": "adamw",
    "adamw_torch_fused": "adamw",
    "adamw_hf": "adamw",
    "paged_adamw_8bit": "adamw",
    "adamw_bnb_8bit": "adamw",
    "paged_adamw_32bit": "adamw",
    "sgd": "sgd",
    "adafactor": "adafactor",
}


def mlx_key_notes(recipe: ApplianceRecipe) -> list[str]:
    """Plain-English notes for any mapped or safely ignored ``training:`` keys on ``recipe``."""
    settings = recipe.trainer_settings
    notes: list[str] = []
    optim = getattr(settings, "optim", None)
    if optim and optim not in ("adamw",):
        mapped = _OPTIM_MAP.get(optim, "adamw")
        notes.append(
            f"training.optim={optim!r} mapped to MLX native optimizer {mapped!r} on unified memory"
        )
    if getattr(settings, "lr_scheduler_type", None) == "cosine_with_restarts":
        notes.append("training.lr_scheduler_type='cosine_with_restarts' mapped to MLX 'cosine'")
    for key, note in MLX_IGNORED_KEYS.items():
        val = getattr(settings, key, None)
        if val not in (None, False, "", "none"):
            notes.append(f"training.{key}: {note}")
    return notes

REPORT_EVERY = 10
"""Optimizer steps per progress row: TRL's ``logging_steps`` default and mlx-lm's
``steps_per_report`` default (``lora.py:64``; mlx-lm-lora's too, ``train.py:103``)."""

EVAL_EVERY = 200
"""Optimizer steps between validation losses: mlx-lm's ``steps_per_eval`` default
(``lora.py:65``; mlx-lm-lora's too, ``train.py:104``)."""

VAL_BATCHES = 25
"""Batches of the dev rows each validation reads: mlx-lm's ``val_batches`` default
(``lora.py:62``; mlx-lm-lora's too, ``train.py:101``)."""

LORA_KINDS = ("dpo", "orpo", "grpo")
"""The methods mlx-lm-lora trains here (its ``--train-mode`` names, ``train.py:272-291``); SFT
stays on mlx-lm's own trainer."""

QUANTIZE = ("--quantize", "--q-bits", "4", "--q-mode", "affine")
"""``quantization: affine4``: mlx-lm's 4-bit affine quantization of the base, its default
group size of 64 (mlx-lm 0.32.2 ``convert.py:85-100``, ``:199-220``; ``utils.py:1034-1047``)."""

SCHEDULES = ("linear", "cosine", "cosine_with_restarts", "constant", "constant_with_warmup")
"""The transformers learning-rate schedules mlx's own schedules reproduce."""

MLX_WEIGHTS = ("model*.safetensors",)
"""The weights mlx-lm loads: safetensors only (mlx-lm 0.32.2 ``utils.py:449``), so the pinned
snapshot fetches no other form (``methods.pinned_snapshot``; mlx-lm's trainer takes no
revision, ``lora.py:347-351``)."""

_CHILD = """\
import importlib
import json
import sys

try:
    importlib.import_module(sys.argv.pop(1)).main()
except Exception as exc:
    from actuator.errors import plain_error, refusal_record

    sentence = plain_error(exc)
    if sentence is None:
        raise
    print(json.dumps({"refused": sentence, "refusal": refusal_record(exc)}), file=sys.stderr)
    sys.exit(2)
"""
"""The program each child runs (``python -c``, then the module whose ``main`` it runs, then that
command's own arguments): mlx-lm's CLI entry, ``mlx_lm.cli``, as ``python -m mlx_lm`` runs it
(``__main__.py``, ``cli.py:7-45``), or mlx-lm-lora's trainer, ``mlx_lm_lora.train``, as its
``mlx_lm_lora.train`` command runs it (mlx-lm-lora 5.10.2 ``entry_points.txt``,
``train.py:1478-1525``). A failure the user can fix (out of memory, a full disk) is told in the
one plain sentence every Actuator process uses (``actuator.errors.plain_error``), on its last
stderr line, exit 2: the channel the measurement process uses."""

_REWARDS = """\
from mlx_lm_lora.trainer.grpo_reward_functions import register_reward_function

from actuator.adapters.mlx import grpo_rewards

for name, reward in grpo_rewards({spec!r}):
    register_reward_function(name)(reward)
"""
"""The reward file a GRPO run hands mlx-lm-lora (``reward_functions_file``, which it runs before
it looks up ``reward_functions`` by name, ``train.py:163-177``, ``:908-923``): the recipe's
``transform.reward`` registered under mlx-lm-lora's documented decorator
(``trainer/grpo_reward_functions.py:12-35``), in mlx-lm-lora's own process."""

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")  # mlx-lm's own pattern (cli_ui.py:17)
# mlx-lm 0.32.2's report lines (cli_ui.py:211-216 and :237-242):
#   "  {iteration:>4}    {train_loss:>5.3f} {▼|▲}    {tokens_per_second:>5,.0f}    {tokens}k"
#   "  {iteration:>4}    val {val_loss:>5.3f}    {seconds:.2f}s"
_TRAIN = re.compile(r"^\s*(\d+)\s+(\d+\.\d+)\s*[▼▲]\s+([\d,]+)\s+\d+\.\d+k\s*$")
_VAL = re.compile(r"^\s*(\d+)\s+val\s+(\d+\.\d+)\s+\d+\.\d+s\s*$")
# mlx-lm-lora 5.10.2's: every method's validation line (trainer/dpo_trainer.py:554-562,
# orpo_trainer.py:548-556, grpo_trainer.py:1001-1005); DPO's and ORPO's report line
# (dpo_trainer.py:636-647, orpo_trainer.py:633-644); GRPO's report block, one value a line
# from "Iter {it}:" to "Memory: {peak:.3f}GB" (grpo_trainer.py:1104-1131):
#   "Iter {it}: Val loss {val_loss:.3f}, ... Val took {seconds:.3f}s"
#   "Iter {it}: loss {loss:.3f}, ..., lr {lr:.3e}, it/s ..., tok/s ..., peak_mem {peak:.3f}GB"
_NUMBER = r"(-?\d+\.\d+(?:e[-+]\d+)?)"
_LORA_VAL = re.compile(rf"^Iter (\d+): Val loss {_NUMBER},")
_LORA_TRAIN = re.compile(
    rf"^Iter (\d+): loss {_NUMBER}, .*\blr {_NUMBER}, .*\bpeak_mem {_NUMBER}GB$"
)
_GRPO_ITER = re.compile(r"^Iter (\d+):$")
_GRPO_LINES = {
    "loss": re.compile(rf"^Loss: {_NUMBER}$"),
    "reward": re.compile(rf"^Total Rewards:\s+μ={_NUMBER},"),
    "learning_rate": re.compile(rf"^Learning Rate: {_NUMBER}$"),
    "memory": re.compile(rf"^Memory: {_NUMBER}GB$"),
}
GIB = 1024**3

_ROW = dict.fromkeys(
    (
        "step",
        "max_steps",
        "epoch",
        "loss",
        "learning_rate",
        "grad_norm",
        "tokens_per_second",
        "elapsed_s",
        "eta_s",
        "memory_gib",
        "eval_loss",
        "reward",
    )
)
"""One ``metrics.jsonl`` row, every key ``null`` until the trainer reports it (mlx-lm's 0.32 lines
carry no learning rate, gradient norm or memory; mlx-lm-lora's no gradient norm)."""


_EXPERT_KEYS = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")
"""The config keys that count a mixture-of-experts model's experts: each of mlx-lm 0.32.2's 48
models that stack experts into one tensor (``SwitchGLU``/``SwitchLinear``) takes its count from
one of them, at the top of ``config.json`` or, for ``qwen3_5_moe`` and ``qwen3_vl_moe``, in its
``text_config`` (``models/qwen3_5_moe.py:14-18``, ``models/qwen3_vl_moe.py:24-27``). The
stacking itself: ``models/mixtral.py:208-222``, ``models/qwen3_moe.py:270-276``. A dense model
may declare 0 (``models/qwen3_5.py:48``), so only a positive count is experts."""


def mlx_missing(recipe: ApplianceRecipe | None = None) -> ActuatorRefusal | None:
    """Where :func:`mlx_unavailable` refuses a Mac engine run, the refusal of it for want of
    what the engine add-on installs, coded, else ``None`` (its reason stands): off an Apple
    Silicon Mac, the engine that runs everywhere instead (``engine.unrunnable``); mlx-lm not
    installed, the engine add-on (``engine.refusal``); and, for DPO, ORPO and GRPO, mlx-lm-lora,
    a part of it."""
    from actuator import engine

    refused = engine.unavailable("mlx")
    if refused is not None:
        return refused
    if recipe is not None and recipe.transform.kind in LORA_KINDS and (
        importlib.util.find_spec("mlx_lm_lora") is None
    ):
        return ActuatorRefusal(
            "The Mac engine (training.engine: mlx) trains DPO, ORPO and GRPO with mlx-lm-lora, "
            f"which is not installed. Install it with: {install_command('mlx')}. "
            "Nothing was run.",
            code="engine_missing",
            facts={"engine": "mlx", "for": engine.for_words(), "part": True},
            remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
        )
    return None


def mlx_unavailable(
    recipe: ApplianceRecipe | None = None, *, read_hub: bool = True
) -> str | None:
    """Why the Mac engine cannot train here, in plain words, or ``None``: the engine's own
    check, which ``actuator train`` asks of the document it is about to write before it
    chooses this engine (on any refusal here it writes the TRL engine with this reason, and the
    TRL engine's own check then takes the rows or refuses them before anything is spent), and
    the run asks before anything is spent.

    Without a recipe, this machine's reasons. With one, also what the run's files show, read
    before anything is spent: DPO, ORPO or GRPO without mlx-lm-lora installed; rows that carry
    images (``Validated.images``), which mlx-lm, a text trainer, cannot train; a
    mixture-of-experts model (the pinned ``config.json`` alone): mlx-lm saves its experts
    stacked in one tensor, which transformers does not load, so the trained model could not be
    checked or exported (the post-fuse name check is the backstop for any other layout); a
    training part smaller than one batch (mlx-lm and mlx-lm-lora train whole batches only,
    ``tuner/trainer.py:112-139``, mlx-lm-lora ``trainer/dpo_trainer.py:119-122``,
    ``grpo_trainer.py:575-579``); a learning-rate schedule mlx has no counterpart for; on DPO,
    ORPO and GRPO, a row mlx-lm-lora's data format cannot hold (:func:`_lora_row`); and, for any
    rows but plain text, a model with no chat template, which mlx-lm and mlx-lm-lora apply to
    every chat, prompt/completion, preference and prompt row (``tuner/datasets.py:58-129``;
    mlx-lm-lora ``trainer/datasets.py:17-49``, ``:184-245``, ``:299-414``), asked as the TRL
    engine asks it (``appliance.has_chat_template``).
    A model with vision or audio parts is no reason but a refusal, raised (:func:`parts_refusal`),
    so that no caller writes another engine in this one's place: asked after this machine's
    reasons and mlx-lm-lora's, before the model's others.
    The document's own refusals beside this engine are refused before this is asked: a method
    other than SFT, DPO, ORPO and GRPO, a setting the engine has no counterpart for or anything
    attached (the schema's ``ApplianceRecipe._engine_is_meaningful``), a dataset that is not a
    data-step split (``flows._refuse_unrunnable_document``), and GRPO's answers to a step that
    are not whole groups (``methods.group_size_problem``, asked there).
    """
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return (
            f"The Mac engine (training.engine: mlx) runs on Apple Silicon Macs only, and this "
            f"machine is {platform.system()} on {platform.machine()}. Train with "
            f"training.engine: actuator or trl."
        )
    if importlib.util.find_spec("mlx_lm") is None:
        return (
            "The Mac engine (training.engine: mlx) needs mlx-lm, which is not installed. "
            f"Install it with: {install_command('mlx')}"
        )
    if recipe is None:
        return None
    kind = recipe.transform.kind
    if kind in LORA_KINDS and importlib.util.find_spec("mlx_lm_lora") is None:
        return (
            "The Mac engine (training.engine: mlx) trains DPO, ORPO and GRPO with mlx-lm-lora, "
            f"which is not installed. Install it with: {install_command('mlx')}"
        )
    refused = parts_refusal(recipe.model, read_hub=read_hub)
    if refused is not None:
        raise refused
    experts = _experts(recipe.model, read_hub=read_hub)
    if experts is not None:
        return (
            f"The Mac engine (training.engine: mlx) cannot train {recipe.model}: it is a "
            f"mixture-of-experts model ({experts} in its config.json), which mlx-lm saves in a "
            f"layout transformers cannot load, so the trained model could not be checked or "
            f"exported. Train it with training.engine: trl."
        )
    from actuator.data.rows import split_parts, validate

    parts = split_parts(recipe.transform.dataset)
    if parts is None:  # the document's own refusal (flows._refuse_unrunnable_document)
        return None
    settings = recipe.trainer_settings
    train, (batch, _accumulate) = validate(parts["train"]), _batches(recipe)
    if train.images:  # the data step's count of the rows that carry images
        return (
            "The Mac engine (training.engine: mlx) trains text with mlx-lm, and these rows "
            "carry images. Train them with training.engine: actuator or trl, which train an "
            "image-text model on them."
        )
    if len(train.rows) < batch:
        from actuator.recipes.schema import GRPO_NUM_GENERATIONS

        what = (
            f"{batch} prompts: training.per_device_train_batch_size × "
            f"training.gradient_accumulation_steps answers, {GRPO_NUM_GENERATIONS} to each prompt"
            if kind == "grpo"
            else f"training.per_device_train_batch_size: {batch}"
        )
        return (
            f"Your training part has {len(train.rows)} examples, fewer than one batch "
            f"({what}), and the Mac engine trains on whole batches only. Add examples, lower "
            f"the batch size, or train with training.engine: trl."
        )
    schedule = settings.lr_scheduler_type or "linear"
    if schedule not in SCHEDULES:
        return (
            f"training.lr_scheduler_type: {schedule} has no counterpart in mlx-lm, so the Mac "
            f"engine cannot train with it. Use {', '.join(SCHEDULES)}, or train with "
            f"training.engine: trl."
        )
    if kind in LORA_KINDS:
        reads = [("training", train)]
        if "dev" in parts:
            reads.append(("development", validate(parts["dev"])))
        for part, read in reads:
            for number, row in enumerate(read.rows, start=1):
                if _lora_row(row, read.shape) is None:
                    answers = ", and each answer as one reply" if kind != "grpo" else ""
                    return (
                        f"The Mac engine (training.engine: mlx) trains {kind.upper()} with "
                        f"mlx-lm-lora, which reads each example as one user message after an "
                        f"optional system message{answers}, without tools. Example {number} "
                        f"of your {part} part is not one of those. Train it with "
                        f"training.engine: trl."
                    )
    if train.shape == "text":
        return None
    from actuator.adapters.trl.appliance import _kept_as_written, has_chat_template

    try:
        templated = has_chat_template(recipe, read_hub=read_hub)
    except OSError:
        if not read_hub:
            return None
        raise
    if templated:
        if kind in LORA_KINDS and (
            _kept_as_written(recipe) if read_hub else _kept_as_written(recipe, read_hub=False)
        ):
            return (
                f"The prompts in your examples are already written with {recipe.model}'s chat "
                f"markup, and the Mac engine's {kind.upper()} trainer (mlx-lm-lora) always wraps "
                f"prompts in the chat template a second time. Train them as written with "
                f"training.engine: trl."
            )
        return None
    # The TRL engine keeps prompt and completion rows as text on such a model; conversation
    # rows have no text form on any engine (appliance._refuse_untemplated_conversations).
    other = (
        ", or train on the TRL engine (training.engine: trl), which trains prompt and "
        "completion rows as plain text"
        if train.shape == "prompt-completion"
        else ""
    )
    return (
        f"The Mac engine (training.engine: mlx) lays each example out with the model's chat "
        f"template, and {recipe.model} has none (a base model rather than a chat one). Choose "
        f"a chat (instruct) model{other}."
    )


def _config(model: str, *, read_hub: bool = True) -> dict[str, Any] | None:
    """The model's ``config.json``, read directly (local path, the Hugging Face cache, else the
    Hub, as ``recipes/memory.read_config`` reads it) without importing PyTorch or TRL.
    With ``read_hub=False``, returns ``None`` when a Hub model's config is not already cached."""
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(model)
    local = Path(source).expanduser()
    if local.exists():
        path = local / "config.json"
    else:
        from huggingface_hub import hf_hub_download, try_to_load_from_cache

        cached = try_to_load_from_cache(source, "config.json", revision=revision)
        if isinstance(cached, str):
            path = Path(cached)
        elif not read_hub:
            return None
        else:
            path = Path(hf_hub_download(source, "config.json", revision=revision))
    return json.loads(path.read_text(encoding="utf-8"))


_PARTS = {"vision_config": "vision", "audio_config": "audio"}
"""The ``config.json`` keys that declare a part beside the language model (a model of pictures
or sound and text: ``google/gemma-4-E2B-it`` declares both, ``Qwen/Qwen3.5-4B`` the first, and
``Qwen/Qwen2.5-Omni-7B`` both inside its ``thinker_config``), each with its part's name in
:func:`parts_refusal`'s facts."""


def parts_refusal(model: str, *, read_hub: bool = True) -> ActuatorRefusal | None:
    """The refusal (``model_parts_unsupported``, facts ``{"model", "parts"}``) of a model whose
    ``config.json`` declares a vision or audio part (:data:`_PARTS`, at any depth; read by
    :func:`_config`, nothing else fetched), else ``None``. mlx-lm trains and saves the language
    model alone, under its own weight names, so the result could be neither scored nor exported
    (the post-fuse name check, :func:`_foreign_layout`, is the backstop for any other layout). No
    other engine is chosen for such a model by itself, and none is offered as a remedy: the
    general engine loads the model in 32-bit float on a Mac and needs substantially more memory
    than the Mac engine; the message names it for someone who chooses it."""
    config = _config(model, read_hub=read_hub)
    if config is None:
        return None
    found: list[tuple[str, str]] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in _PARTS and value is not None:
                    found.append((path + key, _PARTS[key]))
                walk(value, f"{path}{key}.")
        elif isinstance(node, list):
            for value in node:
                walk(value, path)

    walk(config, "")
    if not found:
        return None
    parts = [part for part in _PARTS.values() if any(part == seen for _key, seen in found)]
    keys = " and ".join(key for key, _part in found)
    return ActuatorRefusal(
        f"{model} has {' and '.join(parts)} parts beside its language model ({keys} in its "
        f"config.json), and the Mac engine (training.engine: mlx) trains the language model "
        f"alone, so the trained model could not be scored or exported. Choose a text model, "
        f"train this one on a computer with an NVIDIA GPU, or train it on this Mac with "
        f"--engine trl (training.engine: trl), which loads the model in 32-bit float on this Mac "
        f"and needs substantially more memory than the Mac engine. The model was not downloaded.",
        code="model_parts_unsupported",
        facts={"model": model, "parts": parts},
        remedies=({"choose": "model"},),
    )


def _experts(model: str, *, read_hub: bool = True) -> str | None:
    """``key: count`` for the first expert count the model's ``config.json`` declares
    (:func:`_config`), or ``None``."""
    config = _config(model, read_hub=read_hub)
    if config is None:
        return None
    for block in (config, config.get("text_config") or {}):
        for key in _EXPERT_KEYS:
            if isinstance(block.get(key), int) and block[key] > 0:
                return f"{key}: {block[key]}"
    return None


def train_to_artifact(
    recipe: ApplianceRecipe, out_dir: Path
) -> tuple[Path, dict[str, Any]]:
    """Train ``recipe`` with mlx-lm (SFT) or mlx-lm-lora (DPO, ORPO, GRPO), fuse the adapter,
    and return ``(artifact_dir, readback)``.

    ``out_dir`` is the run directory: ``metrics.jsonl`` is appended there, and the fused model
    is written to its ``export-native.scoring`` (``flows.SCORED_EXPORT``, where the TRL
    engine's scored bytes go, which the gate renames to the export or removes). The trainer's
    rows, config, adapter and, under ``quantization: affine4``, the 4-bit copy of the base live
    in a temporary directory removed once the fuse is done, so a run the gate blocks leaves no
    adapter and no copy of the rows; a run that fails leaves no fused model either. The adapter
    is fused onto the 16-bit base whichever base it trained on, so the artifact is de-quantized
    safetensors with the model's ``config.json``, tokenizer and generation config, under the
    original checkpoint's tensor names (checked after the fuse). ``readback`` is the receipt's
    ``training`` block, in the shape the TRL engine's has. Every refusal but running out of
    memory or disk and the layout check, which only training and the fuse reveal, is
    :func:`mlx_unavailable`'s, made before anything is written.
    """
    from actuator.adapters.trl.methods import pinned_snapshot
    from actuator.data.rows import split_parts, validate
    from actuator.recipes.pipeline import SCORED_EXPORT
    from actuator.recipes.schema import GRPO_NUM_GENERATIONS, training_defaults

    reason = mlx_unavailable(recipe)
    if reason is not None:
        raise ActuatorRefusal(f"{reason} Nothing was trained.")
    parts = split_parts(recipe.transform.dataset)
    if parts is None:  # pragma: no cover - refused before spending, by the document's check
        raise ActuatorDefect(
            f"the mlx engine was started on {recipe.transform.dataset}, which is not a data-step "
            f"split; pipeline.refuse_before_spending refuses that before anything is spent"
        )
    kind, settings = recipe.transform.kind, recipe.trainer_settings
    batch, accumulate = _batches(recipe)
    train = validate(parts["train"], kind)
    # The development part is held out only for training.select_best, which this engine does
    # not run, so it is usually absent; one a hand-made split holds gives the trainer's
    # validation loss.
    dev = validate(parts["dev"], kind) if "dev" in parts else None
    schedule, warmup = _schedule(recipe)
    model = pinned_snapshot(recipe.model, MLX_WEIGHTS)  # mlx-lm takes no revision
    trainer = "mlx-lm" if kind == "sft" else "mlx-lm-lora"

    kept_as_written = False
    as_written_fn = None
    if kind == "sft" and train.shape == "prompt-completion":
        from actuator.adapters.trl.appliance import (
            _kept_as_written,
            _say_templated,
            as_written,
        )

        _say_templated(recipe)
        if _kept_as_written(recipe):
            kept_as_written = True
            as_written_fn = lambda prompt: as_written(recipe, prompt)  # noqa: E731

    artifact = Path(out_dir) / SCORED_EXPORT
    try:
        with tempfile.TemporaryDirectory(prefix=f"actuator-{recipe.run.id}-mlx-") as scratch:
            work = Path(scratch)
            data = work / "data"
            data.mkdir()
            _write_rows(data / "train.jsonl", train, kind, as_written=as_written_fn)
            # mlx-lm stops on a validation set smaller than one batch
            # (tuner/trainer.py:118-122) and trains without one when valid.jsonl is absent
            # (tuner/datasets.py:327-330); mlx-lm-lora reads the same files
            # (trainer/datasets.py:724-738) and validates only a non-empty set.
            if dev is not None and len(dev.rows) >= batch:
                _write_rows(data / "valid.jsonl", dev, kind, as_written=as_written_fn)
            base, quantization = model, None
            if recipe.quantization == "affine4":
                # QLoRA: the adapter trains on mlx-lm's own 4-bit copy of the base (LoRA wraps
                # its quantized layers as they are, tuner/utils.py:75-76) and is fused onto the
                # 16-bit base below.
                base = work / "base-4bit"
                convert = ["mlx_lm.cli", "convert", "--hf-path", str(model)]
                _run("mlx-lm's convert", [*convert, "--mlx-path", str(base), *QUANTIZE])
                # As mlx-lm resolved it (convert.py:150-173, utils.py:1047-1055).
                written = json.loads((base / "config.json").read_text(encoding="utf-8"))
                quantization = written["quantization"]
            adapters, lora = work / "adapters", recipe.lora
            # One iteration is one batch, and the update every `accumulate` of them (mlx-lm
            # tuner/trainer.py:322-326; mlx-lm-lora trainer/dpo_trainer.py:360-366, :579-590),
            # so each of the recipe's optimizer steps is that many.
            iters = recipe.budget.steps * accumulate
            weight_decay = settings.weight_decay or 0.0  # transformers' default
            checkpointing = bool(settings.gradient_checkpointing)  # undeclared: mlx-lm's, off
            optim_name = _OPTIM_MAP.get(settings.optim or "adamw", "adamw")
            save_steps = getattr(settings, "save_steps", None)
            save_every = (
                int(save_steps) * accumulate
                if isinstance(save_steps, int) and save_steps > 0
                else iters + 1
            )
            resume_file = _resolve_resume_adapter(getattr(settings, "resume_from_checkpoint", None))
            optim_cfg: dict[str, Any] = {}
            if optim_name == "adamw":
                optim_cfg = {
                    "adamw": {
                        "betas": [0.9, 0.999],
                        "eps": 1e-8,
                        "weight_decay": weight_decay,
                        "bias_correction": True,
                    }
                }
            elif optim_name == "sgd":
                optim_cfg = {"sgd": {"weight_decay": weight_decay}}
            config: dict[str, Any] = {
                "model": str(base),
                "train": True,
                "test": False,
                "data": str(data),
                "num_layers": -1,
                "lora_parameters": {
                    "rank": lora.r,
                    "scale": lora.alpha / lora.r,
                    "dropout": lora.dropout,
                },
                "batch_size": batch,
                "iters": iters,
                "learning_rate": settings.learning_rate,
                "lr_schedule": schedule,
                "optimizer": optim_name,
                "optimizer_config": optim_cfg,
                "grad_checkpoint": checkpointing,
                "seed": recipe.run.seed,
                "adapter_path": str(adapters),
                "save_every": save_every,
                "steps_per_report": REPORT_EVERY * accumulate,
                "steps_per_eval": EVAL_EVERY * accumulate,
                "val_batches": VAL_BATCHES,
                "resume_adapter_file": resume_file,
            }
            config_path = work / "lora_config.yaml"
            mask_prompt = beta = None
            if kind == "sft":
                # Loss on the answer only, TRL's rule: a completion always (TRL's
                # completion-only default on prompt-completion rows), a conversation's reply
                # unless training.assistant_only_loss is false, and every token of plain text,
                # which has no prompt (mlx-lm refuses to mask one, tuner/datasets.py:197-199).
                mask_prompt = (not kept_as_written) and (
                    train.shape == "prompt-completion"
                    or (train.shape == "messages" and settings.assistant_only_loss is not False)
                )
                config.update(
                    fine_tune_type="lora",
                    mask_prompt=mask_prompt,
                    max_seq_length=settings.max_length,
                    grad_accumulation_steps=accumulate,
                    report_to=None,
                    project_name=None,
                )
                command = ["mlx_lm.cli", "lora", "--config", str(config_path)]
            else:
                # Undeclared, TRL's default for the method (the schema's table of them), so
                # one recipe trains with one coefficient on either engine.
                beta = settings.beta
                if beta is None:
                    beta = training_defaults(kind, lora=True)["training.beta"][0]
                # The fuse below is mlx-lm's, onto the 16-bit base; mlx-lm-lora's own would
                # write a fused model into the adapter directory (train.py:1448-1475).
                config.update(train_type="lora", train_mode=kind, beta=beta, fuse=False)
                # A flag, not a config key: mlx-lm-lora fills from its config file only the
                # options its parser leaves at None, and these have defaults there
                # (train.py:1494-1503, :324-329, :468-476, :515-521).
                command = ["mlx_lm_lora.train", "--config", str(config_path)]
                command += ["--gradient-accumulation-steps", str(accumulate)]
                if kind == "grpo":
                    rewards = work / "rewards.py"
                    spec = str(recipe.transform.reward)
                    rewards.write_text(_REWARDS.format(spec=spec), encoding="utf-8")
                    config.update(
                        reward_functions=",".join(_reward_names(spec)),
                        reward_functions_file=str(rewards),
                    )
                    # TRL's: num_generations answers to each prompt, max_length the longest
                    # (methods.build_method_trainer), its sampling temperature (1.0,
                    # grpo_config.py:527-528, where mlx-lm-lora's README says 0.8 and its parser
                    # 1.0, train.py:483-484), and its default loss, "dapo", taken over every
                    # answer token of the step, which mlx-lm-lora's "bnpo" is over one batch
                    # (grpo_trainer.py:437-438, :746-768) and a step is one batch here
                    # (_batches). Its prompts keep mlx-lm-lora's own bound, as TRL 1.14.2
                    # truncates no GRPO prompt.
                    command += ["--group-size", str(GRPO_NUM_GENERATIONS), "--temperature", "1.0"]
                    command += ["--max-completion-length", str(settings.max_length)]
                    command += ["--grpo-loss-type", "bnpo"]
                else:
                    config["max_seq_length"] = settings.max_length
            # JSON is YAML: mlx-lm and mlx-lm-lora read the file with PyYAML's safe loader
            # (lora.py:379-386; train.py:1494-1496).
            config_path.write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")

            last, runtime = _train(
                command,
                Path(out_dir) / "metrics.jsonl",
                trainer=trainer,
                iters=iters,
                accumulate=accumulate,
                # the trainer's whole batches per pass (tuner/trainer.py:136-139)
                per_epoch=len(train.rows) // batch,
            )
            fuse = ["mlx_lm.cli", "fuse", "--model", str(model), "--adapter-path", str(adapters)]
            _run("mlx-lm's fuse", [*fuse, "--save-path", str(artifact), "--dequantize"])
        foreign = _foreign_layout(model, artifact, recipe.model)
        if foreign is not None:
            raise ActuatorRefusal(foreign)
    except BaseException:
        shutil.rmtree(artifact, ignore_errors=True)  # a fused model nothing checked
        raise

    unmeasured = {
        "tokens_seen": (
            "mlx-lm counts only the tokens its loss is taken on, and prints them rounded to "
            "hundreds (cli_ui.py:215)"
            if kind == "sft"
            else "mlx-lm-lora prints no running count of the tokens it trained on"
        )
    }
    if last is None:
        unmeasured["steps"] = f"no line of {trainer}'s output matched its loss report"
    versions = {"mlx": version("mlx"), "mlx-lm": version("mlx-lm")}
    if kind != "sft":
        versions["mlx-lm-lora"] = version("mlx-lm-lora")
    readback = {
        # The TRL engines' key (readback.read_back); `distributed_type` is accelerate's launch type.
        "training_engine": "mlx",
        "versions": versions,
        "method": kind,
        "learning_rate": settings.learning_rate,
        "lr_scheduler_type": settings.lr_scheduler_type or "linear",
        "warmup_ratio": settings.warmup_ratio or 0.0,
        "warmup_steps": warmup,
        "weight_decay": weight_decay,
        # GRPO's longest answer, as on the TRL engine.
        "max_length": settings.max_length,
        "per_device_train_batch_size": settings.per_device_train_batch_size,
        "gradient_accumulation_steps": settings.gradient_accumulation_steps,
        "steps": None if last is None else last // accumulate,
        "max_steps": recipe.budget.steps,
        "iters": iters,
        "seed": recipe.run.seed,
        "optim": optim_name,
        "optimizer_class": f"mlx.optimizers.{optim_name.upper() if optim_name == 'sgd' else optim_name.title()}",
        "gradient_checkpointing": checkpointing,
        "quantization": quantization,
        "notes": mlx_key_notes(recipe),
        # The Apple GPU, in PyTorch's name for it: MLX trains there through Metal, and a
        # consumer that scores the artifact in torch uses the same chip.
        "device": "mps",
        "lora": {
            "r": lora.r,
            "alpha": lora.alpha,
            "dropout": lora.dropout,
            "targets": lora.targets,
            "scale": lora.alpha / lora.r,
            "num_layers": -1,
        },
        "tokens_seen": None,
        # The trainer child's wall time, its model load and validations included.
        "train_runtime_s": round(runtime, 3),
        "unmeasured": unmeasured,
    }
    if kind == "sft":
        readback["mask_prompt"] = mask_prompt
    else:
        readback["beta"] = beta
    if kind == "grpo":
        readback["num_generations"] = GRPO_NUM_GENERATIONS
    return artifact, readback


def _batches(recipe: ApplianceRecipe) -> tuple[int, int]:
    """The trainer's batch and gradient accumulation for the recipe's.

    mlx-lm and mlx-lm-lora's DPO and ORPO take TRL's as they are: a batch of examples (of pairs),
    an update every ``gradient_accumulation_steps`` batches. GRPO's differ: TRL's batch counts
    answers, one step sampling ``per_device_train_batch_size × gradient_accumulation_steps`` of
    them, ``num_generations`` to each prompt (TRL 1.14.2 ``grpo_config.py:1083-1128``), where
    mlx-lm-lora's counts prompts, each sampled ``group_size`` times
    (``trainer/grpo_trainer.py:189-233``). So one step's prompts are one mlx-lm-lora batch, with
    no accumulation. That the answers are whole groups is TRL's rule, refused before anything is
    spent (``methods.group_size_problem``)."""
    settings = recipe.trainer_settings
    batch, accumulate = settings.per_device_train_batch_size, settings.gradient_accumulation_steps
    if recipe.transform.kind == "grpo":
        from actuator.recipes.schema import GRPO_NUM_GENERATIONS

        return batch * accumulate // GRPO_NUM_GENERATIONS, 1
    return batch, accumulate


def _resolve_resume_adapter(resume: Any) -> str | None:
    """Resolve ``training.resume_from_checkpoint`` to an MLX adapter ``.safetensors`` file."""
    if not resume or resume is True:
        return None
    path = Path(str(resume)).expanduser()
    if path.is_file():
        return str(path)
    if path.is_dir():
        candidate = path / "adapters.safetensors"
        if candidate.is_file():
            return str(candidate)
    return str(path)


def _schedule(recipe: ApplianceRecipe) -> tuple[dict[str, Any] | None, int]:
    """mlx-lm's ``lr_schedule`` for the recipe's transformers schedule."""
    settings, steps = recipe.trainer_settings, recipe.budget.steps
    name = settings.lr_scheduler_type or "linear"
    if name == "cosine_with_restarts":
        name = "cosine"
    warmup = math.ceil(steps * (settings.warmup_ratio or 0.0))
    lr = settings.learning_rate
    if name == "constant" or (name == "constant_with_warmup" and not warmup):
        return None, 0
    decay = max(1, steps - warmup - 1) if warmup else steps
    function, arguments = {
        "linear": ("linear_schedule", [lr, 0.0, decay]),
        "cosine": ("cosine_decay", [lr, decay, 0.0]),
        "constant_with_warmup": ("linear_schedule", [lr, lr, 1]),
    }[name]
    schedule: dict[str, Any] = {"name": function, "arguments": arguments}
    if warmup:
        schedule.update(warmup=warmup, warmup_init=0.0)
    return schedule, warmup


def _write_rows(
    path: Path,
    read: Validated,
    kind: str,
    *,
    as_written: Any = None,
) -> None:
    """JSON Lines in the trainer's formats: mlx-lm's for SFT (``chat``, ``completions``,
    ``text``; LORA.md:193-289), mlx-lm-lora's for DPO, ORPO and GRPO (:func:`_lora_row`).

    An SFT row is first put in TRL's conversational form (``actuator.data.rows.conversational``),
    the form mlx-lm trains every prompt and completion in (``tuner/datasets.py:87-131``), on the
    chat template :func:`mlx_unavailable` made sure of for every shape but text — except when
    ``as_written`` is given (the prompts already hold the model's chat markup), where each
    prompt-completion row is written as raw ``text`` (``TextDataset``) so mlx-lm encodes it as
    written without wrapping it in the chat template a second time. One mapping: a conversational
    prompt-completion row (``prompt`` and ``completion`` lists of turns) is one chat, its
    completion last, since mlx-lm frames a ``prompt`` as one user turn's text; with
    ``mask_prompt`` mlx-lm then masks all but that last message (``tuner/datasets.py:67-77``),
    the tokens it would mask on the row as a completion (``:109-129``)."""
    from actuator.data.rows import conversational

    with path.open("w", encoding="utf-8") as stream:
        for row in read.rows:
            if kind != "sft":
                row = _lora_row(row, read.shape)  # every row fits: mlx_unavailable asked
            elif (
                as_written is not None
                and isinstance(row.get("prompt"), str)
                and isinstance(row.get("completion"), str)
            ):
                row = {"text": as_written(row["prompt"]) + row["completion"]}
            else:
                row = conversational(row, read.shape)
                if isinstance(row.get("prompt"), list) and isinstance(row.get("completion"), list):
                    rest = {k: v for k, v in row.items() if k not in ("prompt", "completion")}
                    row = {**rest, "messages": [*row["prompt"], *row["completion"]]}
            stream.write(json.dumps(row) + "\n")


def _lora_row(row: dict[str, Any], shape: str) -> dict[str, Any] | None:
    """A preference or prompt row as mlx-lm-lora's DPO, ORPO or GRPO dataset reads it, or ``None``
    where that form cannot hold it.

    mlx-lm-lora frames each example as an optional system message, one user message and, for a
    preference pair, one reply on each side, with no tools (mlx-lm-lora 5.10.2
    ``trainer/datasets.py``: GRPO ``:17-49``, DPO ``:184-245``, ORPO ``:299-414``). The row is
    read in TRL's conversational form (``actuator.data.rows.conversational``), where a text
    prompt is one user turn: a prompt of one user turn after at most one system turn, and
    answers of one assistant turn each, all text, fit; any other row is ``None``. DPO and ORPO
    add a system message only where the row has one (``:203-207``, ``:322``), as TRL frames it.
    GRPO always adds one, its own instruction to answer in ``<think>`` and ``<answer>`` tags
    where the row has none (``:33-35``), so an empty one is written there. GRPO's required
    ``answer`` (``:31``) is empty: the rewards read the row itself, carried whole in its per-row
    ``type`` (``:32``), which mlx-lm-lora hands to every reward
    (``trainer/grpo_trainer.py:381-389``; :func:`grpo_rewards`)."""
    from actuator.data.rows import conversational

    row = conversational(row, shape)
    turns = list(row.get("prompt") or ())
    system = turns.pop(0).get("content") if turns and turns[0].get("role") == "system" else None
    if (
        row.get("tools")
        or len(turns) != 1
        or turns[0].get("role") != "user"
        or not isinstance(turns[0].get("content"), str)
        or not isinstance(system, (str, type(None)))
    ):
        return None
    prompt = turns[0]["content"]
    if shape == "prompt-only":
        return {"prompt": prompt, "system": system or "", "answer": "", "type": row}
    replies = []
    for key in ("chosen", "rejected"):
        answer = row.get(key)
        if not (
            isinstance(answer, list)
            and len(answer) == 1
            and answer[0].get("role") == "assistant"
            and isinstance(answer[0].get("content"), str)
        ):
            return None
        replies.append(answer[0]["content"])
    pair = {"prompt": prompt, "chosen": replies[0], "rejected": replies[1]}
    return pair if system is None else {**pair, "system": system}


def grpo_rewards(spec: str) -> list[tuple[str, Any]]:
    """``transform.reward`` as mlx-lm-lora's GRPO rewards: ``(name, function)`` pairs, which the
    run's reward file (:data:`_REWARDS`) registers in mlx-lm-lora's own process.

    mlx-lm-lora calls each with the completions' text, the prompts' text, ``answer`` and
    ``types`` (``trainer/grpo_trainer.py:317-323``). Each calls the recipe's reward as TRL calls
    one (TRL 1.14.2 ``grpo_trainer.py:1679-1689``, ``:1721-1722``): the row's prompt and each
    completion as chat turns, the form TRL passes for a prompt in turns, which mlx-lm-lora frames
    every prompt in (:func:`_lora_row`), and every other column of the row by name,
    ``None`` where a row lacks it, as a ``datasets`` column holds it. The row arrives in
    ``types`` (:func:`_lora_row`). TRL's ``completion_ids`` and its trainer hooks
    (``trainer_state``, ``log_extra``, ``log_metric``) have no counterpart here. An entry's
    ``=weight`` is applied here, so mlx-lm-lora weighs each 1.0, its default (``:306-313``).

    The recipe's rewards are built at the first call, inside the trainer, so a reward file
    that fails stops the run with its own error: mlx-lm-lora prints and drops an error raised
    while it loads the reward file, and then trains nothing (``train.py:163-177``,
    ``:913-923``). The rows were checked against the rewards before anything was spent
    (``flows._refuse_ungradable_rows``); these are the first batch's."""
    built: list[tuple[Any, float]] = []

    def entry(number: int, name: str) -> Any:
        def reward(completions: list[str], types: list[dict[str, Any]], **_: Any) -> list[Any]:
            rows = list(types)
            if not built:
                from actuator.probes.reward import reward_functions

                # called every step, as the GRPO builder's are: a reward model stays resident
                funcs, weights = reward_functions(spec, rows, training=True)
                built.extend(zip(funcs, weights or [1.0] * len(funcs), strict=True))
            func, weight = built[number]
            keys = dict.fromkeys(key for row in rows for key in row)
            columns = {
                key: [row.get(key) for row in rows]
                for key in keys
                if key not in ("prompt", "completion", "completion_ids")
            }
            values = func(
                prompts=[row["prompt"] for row in rows],
                completions=[[{"role": "assistant", "content": text}] for text in completions],
                **columns,
            )
            return [None if value is None else value * weight for value in values]

        reward.__name__ = name  # mlx-lm-lora reports each reward under it
        return reward

    return [(name, entry(number, name)) for number, name in enumerate(_reward_names(spec))]


def _reward_names(spec: str) -> list[str]:
    """The names ``transform.reward``'s entries are registered under in mlx-lm-lora, one per
    entry: its grammar splits the entries at every comma (``actuator.probes.reward``)."""
    return [f"actuator_reward_{number}" for number in range(spec.count(",") + 1)]


def _train(
    command: list[str],
    metrics: Path,
    *,
    trainer: str,
    iters: int,
    accumulate: int,
    per_epoch: int,
) -> tuple[int | None, float]:
    """Run the trainer (``command``: the module :data:`_CHILD` runs, then its arguments),
    appending a ``metrics.jsonl`` row per loss report (:func:`_report`); return the last
    reported iteration and the child's wall time.

    ``tokens_per_second`` stays ``null``: mlx-lm's rate counts only the tokens its loss is taken
    on (``tuner/trainer.py:87-99``, ``:341-344``), and so does mlx-lm-lora's (the answer tokens,
    ``trainer/dpo_trainer.py:90-92``, ``grpo_trainer.py:429-432``, ``:513``), where the TRL rows count
    every input token, so the one key would mean two things; the receipt leaves ``tokens_seen``
    out for the same reason."""
    from actuator.adapters._time_left import TimeLeft

    command = [sys.executable, "-c", _CHILD, *command]
    # Unbuffered, so each report reaches the progress file as it is printed.
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    started, last, block = time.monotonic(), None, {}
    # The time left as the TRL engines show it (tqdm's), sampled at each report line; the
    # trainer starts at iteration 0 (no resume here, `resume_adapter_file` is None).
    left = TimeLeft(0, started)
    with (
        tempfile.TemporaryFile() as stderr,
        metrics.open("a", encoding="utf-8", buffering=1) as out,
        subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=stderr,
            encoding="utf-8",
            errors="replace",
            env=env,
        ) as process,
    ):
        try:
            for line in process.stdout:
                report = _report(line, block)
                if report is None:
                    continue
                done, values = report
                if values.get("loss") is not None:
                    last = done
                now = time.monotonic()
                left.update(done, now)
                elapsed = now - started
                row = {
                    **_ROW,
                    "step": done // accumulate,
                    "max_steps": iters // accumulate,
                    "epoch": round(done / per_epoch, 4),
                    "elapsed_s": round(elapsed, 1),
                    "eta_s": left.eta(done, iters, now),
                    **values,
                }
                out.write(json.dumps(row) + "\n")
        except BaseException:
            process.kill()  # left early: the trainer stops with this process
            raise
        if process.wait() != 0:
            stderr.seek(0)
            raise _child_failure(
                f"{trainer}'s training",
                process.returncode,
                stderr.read().decode("utf-8", "replace"),
            )
    return last, time.monotonic() - started


def _report(line: str, block: dict[str, float]) -> tuple[int, dict[str, Any]] | None:
    """``(iterations done, the row's values)`` for a line of the trainer's output that ends a
    loss report, else ``None``. ``block`` collects GRPO's report, a value a line, until its last
    line (:data:`_GRPO_LINES`). A validation runs before its iteration's update (mlx-lm
    ``tuner/trainer.py:285-322``; mlx-lm-lora ``trainer/dpo_trainer.py:534-577``,
    ``grpo_trainer.py:968-1016``), so it counts the iterations before it. Peak memory is
    mlx-lm-lora's ``mx.get_peak_memory() / 1e9`` (``dpo_trainer.py:627``, ``grpo_trainer.py:1078``), written in GiB as
    the TRL rows are."""
    line = _ANSI.sub("", line).strip()
    if match := _TRAIN.match(line):
        return int(match[1]), {"loss": float(match[2])}
    if match := _VAL.match(line) or _LORA_VAL.match(line):
        return int(match[1]) - 1, {"eval_loss": float(match[2])}
    if match := _LORA_TRAIN.match(line):
        loss, rate, peak = (float(value) for value in match.groups()[1:])
        return int(match[1]), {
            "loss": loss,
            "learning_rate": rate,
            "memory_gib": round(peak * 1e9 / GIB, 2),
        }
    if match := _GRPO_ITER.match(line):
        block.clear()
        block["iteration"] = int(match[1])
        return None
    for key, pattern in _GRPO_LINES.items():
        if "iteration" in block and (match := pattern.match(line)):
            block[key] = float(match[1])
            if key != "memory":
                return None
            values = {
                "loss": block.get("loss"),
                "learning_rate": block.get("learning_rate"),
                "memory_gib": round(block["memory"] * 1e9 / GIB, 2),
                "reward": block.get("reward"),
            }
            iteration = int(block["iteration"])
            block.clear()
            return iteration, values
    return None


def _run(what: str, arguments: list[str]) -> None:
    """Run one mlx-lm command to its end (``arguments``: the module :data:`_CHILD` runs, then
    the command's own), raising :func:`_child_failure`'s exception if it fails."""
    done = subprocess.run(
        [sys.executable, "-c", _CHILD, *arguments], capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        raise _child_failure(what, done.returncode, done.stderr)


def _child_failure(what: str, code: int, text: str) -> Exception:
    """What a child that exited ``code`` raises here: the plain sentence it gave
    (:data:`_CHILD`'s last stderr line), or the one ``actuator.errors.plain_error`` gives for
    its stderr where mlx ended the child out of Python's reach (an out-of-memory command buffer
    fails in Metal's completion handler and aborts, mlx 0.32.4
    ``backend/metal/device.cpp:566``); else a defect with the tail of its stderr. ``what`` names
    the command (``mlx-lm's fuse``). The refusal keeps the code, facts and remedies of the
    child's record (``errors.refusal_record``, sent beside its sentence), or of the mapping that
    named its stderr."""
    from actuator.errors import plain_error, refusal_record

    lines = text.strip().splitlines()
    try:
        sent = json.loads(lines[-1]) if lines else {}
        sentence, record = sent["refused"], sent.get("refusal") or {}
    except (ValueError, TypeError, KeyError, AttributeError):
        sentence, record = None, {}
    if sentence is None:
        failure = RuntimeError(text)
        sentence = plain_error(failure)
        record = refusal_record(failure) if sentence is not None else {}
    if sentence is not None:
        return ActuatorRefusal(
            f"{sentence} Nothing was exported.",
            code=record.get("code"),
            facts=record.get("facts"),
            remedies=record.get("remedies", ()),
        )
    return ActuatorDefect(f"{what} exited {code}; its stderr ends: {text[-2000:]}")


def _tensor_names(directory: Path) -> set[str]:
    """Every tensor name in a directory's ``model*.safetensors`` files, read from their headers
    (an 8-byte little-endian length, then a JSON header)."""
    names: set[str] = set()
    for file in directory.glob("model*.safetensors"):
        with file.open("rb") as stream:
            (size,) = struct.unpack("<Q", stream.read(8))
            names.update(json.loads(stream.read(size)))
    names.discard("__metadata__")
    return names


def _foreign_layout(model: Path, artifact: Path, spec: str) -> str | None:
    """Why transformers would not find the artifact's tensors, or ``None``.

    mlx-lm saves its own module tree (``utils.py:939-990``). For the dense families that tree
    is the checkpoint's own, less a tied head and the rotary buffers mlx-lm drops; for others
    it is not (mixture-of-experts layers stacked into one tensor, for one), and transformers
    leaves a weight it does not find at its random initial value (transformers 5.15
    ``utils/loading_report.py:190-191``). A name the original checkpoint lacks is that case."""
    foreign = sorted(_tensor_names(artifact) - _tensor_names(model))
    if not foreign:
        return None
    more = f" and {len(foreign) - 1} more" if len(foreign) > 1 else ""
    return (
        f"mlx-lm saved the trained {spec} under weight names transformers does not load "
        f"({foreign[0]}{more}), so the trained model cannot be scored or exported as it "
        f"trained. Train this model with training.engine: trl. Nothing was exported."
    )
