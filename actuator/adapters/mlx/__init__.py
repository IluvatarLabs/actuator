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
working adapter live in a temporary directory removed when the fuse is done; when
``training.save_steps`` is enabled (the default), rolling adapter checkpoints are persisted
atomically under ``<run>/checkpoints/checkpoint-<step>/`` (with ``adapters.safetensors``,
``adapter_config.json``, ``trainer_state.json``, and for SFT ``optimizer.safetensors``) and
rotated by ``training.save_total_limit``, so ``actuator resume`` can resume an interrupted Mac
run with exact batch-order (SFT) and learning-rate continuation (restoring optimizer state on SFT,
or recording ``optimizer_state: "restarted"`` and ``batch_order: "reseeded"`` on DPO/ORPO/GRPO). On SFT (``mlx-lm``), the child trainer checks ``<run>/stop`` on every optimizer-step boundary
via ``mlx_lm.tuner.trainer.train``'s public ``iterate_batches`` parameter, breaking cleanly,
saving the checkpoint, and fusing/judging it as a stopped-and-kept run (DPO, ORPO and GRPO run
``mlx-lm-lora`` to completion without checking ``<run>/stop``). Only
the fused model is written under the run as ``export-native.scoring``, where the gate exports or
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

import ast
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
    "CHECKPOINTS_DIR",
    "MLX_CANNOT",
    "MLX_HARD_UNSUPPORTED",
    "MLX_IGNORED_KEYS",
    "STOP_FILE",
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

CHECKPOINTS_DIR = "checkpoints"
"""Where an MLX run with ``training.save_steps`` persists rolling adapter checkpoints."""

STOP_FILE = "stop"
"""The file ``<run>/stop`` checked on every optimizer-step boundary by MLX SFT for Stop-and-Keep."""

_CHECKPOINT_DIR = re.compile(r"^checkpoint-(\d+)$")
_MLX_CKPT_FILE = re.compile(r"^(\d+)_adapters\.safetensors$")

MLX_IGNORED_KEYS: dict[str, str] = {
    "use_liger_kernel": "CUDA-only Triton kernels; ignored on Apple Silicon MLX",
    "expandable_segments": "CUDA memory allocator setting; ignored on Apple Silicon unified memory",
    "activation_offloading": "CUDA host-offload setting; Apple Silicon uses unified memory",
    "packing": "ignored on mlx-lm (trains un-packed sequences natively)",
    "padding_free": "CUDA FlashAttention varlen setting; ignored on mlx-lm",
    "report_to": "external logger integrations are ignored by mlx-lm (metrics.jsonl is still written)",
    "enable_thinking": "template thinking toggle is left to the model's chat template on mlx-lm",
    "chat_template": "custom chat template cloning is left to the tokenizer on mlx-lm",
    "experts_in_4bit": "CUDA bitsandbytes MoE expert quantization; ignored on Apple Silicon MLX",
    "moe_chunk_size": "CUDA MoE MLP sequence chunking; ignored on Apple Silicon MLX",
    "ple_cpu_offload": "CUDA host-offload setting; Apple Silicon uses unified memory",
}
"""Recipe ``training:`` keys safely ignored on MLX with a transparent note in the receipt."""

MLX_HARD_UNSUPPORTED: tuple[str, ...] = (
    "use_vllm",
    "vllm_mode",
    "qat_scheme",
    "moe_router",
    "lora_merge_aware",
)
"""Keys that genuinely cannot execute on Apple Silicon MLX (CUDA-only vLLM / QAT / MoE RL stability)."""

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
        if val in (None, False, "", "none", (), []):
            continue
        if key == "report_to" and isinstance(val, (tuple, list)) and all(
            str(item).strip().lower() in ("", "none") for item in val
        ):
            continue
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
import os
import sys

try:
    mod = importlib.import_module(sys.argv.pop(1))
    step_offset = int(os.environ.get("ACTUATOR_MLX_STEP_OFFSET") or "0")
    if step_offset > 0 and hasattr(mod, "build_schedule"):
        import mlx.core as mx

        _orig_build = mod.build_schedule
        _off = mx.array(step_offset, dtype=mx.uint64)

        def _shifted_build(schedule_config, _orig=_orig_build, _offset=_off):
            base = _orig(schedule_config)
            return lambda step, _f=base, _o=_offset: _f(step + _o)

        mod.build_schedule = _shifted_build
    mod.main()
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
``train.py:1478-1525``). When ``ACTUATOR_MLX_STEP_OFFSET`` is positive on a resumed
``mlx_lm_lora.train`` run, ``build_schedule`` evaluates the full-run schedule at global step
``step + step_offset``. A failure the user can fix (out of memory, a full disk) is told in the
one plain sentence every Actuator process uses (``actuator.errors.plain_error``), on its last
stderr line, exit 2: the channel the measurement process uses."""

_SFT_CHILD = """\
import json
import os
import sys
import types
from pathlib import Path


def _main() -> None:
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    spec = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    raw_cfg = json.loads(Path(spec["config_path"]).read_text(encoding="utf-8"))

    import mlx.core as mx
    import mlx.optimizers as optim
    import numpy as np
    from mlx.utils import tree_flatten, tree_unflatten
    from mlx_lm.cli_ui import make_console, print_lora_run_header, rprint
    from mlx_lm.lora import CONFIG_DEFAULTS
    from mlx_lm.tuner.datasets import CacheDataset, load_dataset
    from mlx_lm.tuner.trainer import (
        TrainingArgs,
        TrainingCallback,
        iterate_batches as base_iterate_batches,
        train,
    )
    from mlx_lm.tuner.utils import (
        build_schedule,
        linear_to_lora_layers,
        print_trainable_parameters,
    )
    from mlx_lm.utils import load, save_config

    from actuator.adapters.mlx import _collect_scratch_checkpoints, _promote_checkpoint
    from actuator.errors import ActuatorRefusal

    merged = dict(CONFIG_DEFAULTS)
    for k, v in raw_cfg.items():
        if v is not None or k not in merged:
            merged[k] = v
    args = types.SimpleNamespace(**merged)

    np.random.seed(args.seed)
    mx.random.seed(args.seed)

    rprint("Loading pretrained model")
    model, tokenizer = load(
        args.model,
        tokenizer_config={"trust_remote_code": args.trust_remote_code},
        trust_remote_code=args.trust_remote_code,
    )

    rprint("Loading datasets")
    train_set, valid_set, _test_set = load_dataset(args, tokenizer)

    rprint("Training")
    model.freeze()
    if args.num_layers > len(model.layers):
        raise ValueError(
            f"Requested to train {args.num_layers} layers "
            f"but the model only has {len(model.layers)} layers."
        )
    linear_to_lora_layers(
        model,
        args.num_layers,
        args.lora_parameters,
        use_dora=(args.fine_tune_type == "dora"),
    )
    if args.resume_adapter_file is not None:
        rprint(f"Loading fine-tuned weights from {args.resume_adapter_file}")
        expected = dict(tree_flatten(model.trainable_parameters()))
        loaded = mx.load(str(args.resume_adapter_file))
        mismatches = []
        for name, weight in loaded.items():
            if name not in expected:
                mismatches.append(f"{name} (not a trainable LoRA parameter in this model)")
            elif weight.shape != expected[name].shape:
                mismatches.append(
                    f"{name} (shape {tuple(weight.shape)} != expected {tuple(expected[name].shape)})"
                )
        missing = sorted(set(expected) - set(loaded))
        if missing:
            mismatches.append(
                f"missing {len(missing)} expected adapter tensor(s), e.g. {missing[0]}"
            )
        if mismatches:
            shown = "; ".join(mismatches[:4])
            raise ActuatorRefusal(
                f"training.resume_from_checkpoint adapter {args.resume_adapter_file} does not "
                f"match the recipe's model/LoRA parameters ({shown})."
            )
        model.load_weights(list(loaded.items()), strict=False)

    if mx.distributed.init().rank() == 0:
        print_lora_run_header(make_console(), args)
    print_trainable_parameters(model)

    adapter_path = Path(args.adapter_path)
    adapter_path.mkdir(parents=True, exist_ok=True)
    adapter_file = adapter_path / "adapters.safetensors"
    save_config(vars(args), adapter_path / "adapter_config.json")

    training_args = TrainingArgs(
        batch_size=args.batch_size,
        iters=args.iters,
        val_batches=args.val_batches,
        steps_per_report=args.steps_per_report,
        steps_per_eval=args.steps_per_eval,
        steps_per_save=args.save_every,
        adapter_file=adapter_file,
        max_seq_length=args.max_seq_length,
        grad_checkpoint=args.grad_checkpoint,
        grad_accumulation_steps=args.grad_accumulation_steps,
    )

    step_offset = int(spec.get("step_offset") or 0)
    iter_offset = int(spec.get("iter_offset") or 0)
    model_spec = spec.get("model_spec")
    base_lr = build_schedule(args.lr_schedule) if args.lr_schedule else args.learning_rate
    optimizer_name = args.optimizer.lower()
    optimizer_config = (args.optimizer_config or {}).get(optimizer_name, {})
    opt_classes = {
        "adam": optim.Adam,
        "adamw": optim.AdamW,
        "muon": getattr(optim, "Muon", None),
        "sgd": optim.SGD,
        "adafactor": optim.Adafactor,
    }
    opt_class = opt_classes.get(optimizer_name)
    if opt_class is None:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    opt_state_path = (
        Path(spec["optimizer_state_path"]) if spec.get("optimizer_state_path") else None
    )
    restored_tree = None
    restored_opt_step = None
    if opt_state_path is not None and opt_state_path.is_file():
        try:
            probe_opt = opt_class(learning_rate=base_lr, **optimizer_config)
            probe_opt.init(model.trainable_parameters())
            expected_opt = dict(tree_flatten(probe_opt.state))
            loaded_opt = mx.load(str(opt_state_path))
            if (
                set(loaded_opt.keys()) == set(expected_opt.keys())
                and all(loaded_opt[k].shape == expected_opt[k].shape for k in expected_opt)
                and "step" in loaded_opt
            ):
                restored_tree = tree_unflatten(list(loaded_opt.items()))
                restored_opt_step = int(loaded_opt["step"].item())
        except Exception:
            restored_tree = None
            restored_opt_step = None

    if restored_tree is not None and restored_opt_step is not None:
        lr_offset = max(0, step_offset - restored_opt_step)
        optimizer_state_status = "restored"
    else:
        lr_offset = step_offset
        optimizer_state_status = "restarted" if args.resume_adapter_file is not None else None

    if callable(base_lr) and lr_offset > 0:
        offset_arr = mx.array(lr_offset, dtype=mx.uint64)
        lr = lambda step, _f=base_lr, _off=offset_arr: _f(step + _off)
    else:
        lr = base_lr

    opt = opt_class(learning_rate=lr, **optimizer_config)
    if restored_tree is not None:
        opt.state = restored_tree
        opt.init(model.trainable_parameters())

    stop_path = Path(spec["stop_file"]) if spec.get("stop_file") else None
    ckpt_dir = Path(spec["checkpoints_dir"]) if spec.get("checkpoints_dir") else None
    save_total_limit = spec.get("save_total_limit")
    accumulate = max(1, int(spec.get("accumulate") or 1))
    max_steps = int(spec.get("max_steps") or 0)
    status_path = Path(spec["status_path"])
    promoted: set[int] = set()
    state = {
        "completed_iters": 0,
        "stopped_early": False,
        "last_reported_iter": None,
        "last_train_loss": None,
    }

    def _stop_requested() -> bool:
        if stop_path is None:
            return False
        try:
            return stop_path.exists()
        except OSError:
            return False

    class _ActuatorCallback(TrainingCallback):
        def on_train_loss_report(self, train_info: dict) -> None:
            it = train_info.get("iteration")
            if isinstance(it, int):
                state["last_reported_iter"] = it
            loss = train_info.get("train_loss")
            if isinstance(loss, (int, float)):
                state["last_train_loss"] = float(loss)

    def _save_opt_scratch(it: int) -> None:
        if ckpt_dir is None or not opt.state:
            return
        mx.eval(opt.state)
        flat = dict(tree_flatten(opt.state))
        if flat:
            mx.save_safetensors(str(adapter_path / f"{it:07d}_optimizer.safetensors"), flat)

    def _promote_pending() -> None:
        if ckpt_dir is None:
            return
        _collect_scratch_checkpoints(
            adapter_path,
            ckpt_dir,
            accumulate=accumulate,
            step_offset=step_offset,
            iter_offset=iter_offset,
            max_steps=max_steps,
            kind="sft",
            model_spec=model_spec,
            optimizer_name=optimizer_name,
            save_total_limit=save_total_limit,
            promoted=promoted,
        )

    def _stopping_iterate_batches(
        dataset,
        batch_size,
        max_seq_length,
        loop=False,
        seed=None,
        comm_group=None,
    ):
        if not loop:
            yield from base_iterate_batches(
                dataset=dataset,
                batch_size=batch_size,
                max_seq_length=max_seq_length,
                loop=False,
                seed=seed,
                comm_group=comm_group,
            )
            return
        if isinstance(dataset, CacheDataset):
            len_fn = lambda idx: dataset.itemlen(idx)
        else:
            len_fn = lambda idx: len(dataset[idx][0])
        idx = sorted(range(len(dataset)), key=len_fn)
        if len(dataset) < batch_size:
            raise ValueError(
                f"Dataset must have at least batch_size={batch_size} examples "
                f"but only has {len(dataset)}."
            )
        if comm_group is not None:
            offset = comm_group.rank()
            step = comm_group.size()
        else:
            offset = 0
            step = 1
        if batch_size % step != 0:
            raise ValueError("The batch size must be divisible by the number of workers")
        batch_idx = [
            idx[i + offset : i + offset + batch_size : step]
            for i in range(0, len(idx) - batch_size + 1, batch_size)
        ]
        # Dedicated local RNG isolated from global np.random (which mlx_lm's evaluate() mutates
        # when a validation split is present), keeping resumed batch order bit-for-bit identical.
        rng = np.random.RandomState(args.seed if seed is None else seed)
        epoch_batches = len(batch_idx)
        if iter_offset > 0 and epoch_batches > 0:
            full_epochs, rem = divmod(iter_offset, epoch_batches)
            for _ in range(full_epochs):
                rng.permutation(epoch_batches)
        else:
            rem = 0
        completed = 0
        while True:
            indices = rng.permutation(epoch_batches)
            if rem > 0:
                indices = indices[rem:]
                rem = 0
            for i in indices:
                if completed > 0:
                    state["completed_iters"] = completed
                    if ckpt_dir is not None and args.save_every and completed % args.save_every == 0:
                        _save_opt_scratch(completed)
                        _promote_pending()
                    if completed % accumulate == 0 and _stop_requested():
                        state["stopped_early"] = True
                        return
                batch = [dataset[j] for j in batch_idx[i]]
                if len(batch[0]) == 2:
                    batch, offsets = zip(*batch)
                else:
                    offsets = [0] * len(batch)
                lengths = [len(x) for x in batch]
                if max(lengths) > max_seq_length:
                    rprint(
                        f"[WARNING] Some sequences are longer than {max_seq_length} tokens. "
                        f"The longest sentence {max(lengths)} will be truncated to "
                        f"{max_seq_length}. Consider pre-splitting your data to save memory."
                    )
                pad_to = 32
                max_length_in_batch = 1 + pad_to * ((max(lengths) + pad_to - 1) // pad_to)
                max_length_in_batch = min(max_length_in_batch, max_seq_length)
                batch_arr = np.zeros((batch_size // step, max_length_in_batch), np.int32)
                for j in range(batch_size // step):
                    truncated_length = min(lengths[j], max_seq_length)
                    batch_arr[j, :truncated_length] = batch[j][:truncated_length]
                    lengths[j] = truncated_length
                yield mx.array(batch_arr), mx.array(list(zip(offsets, lengths)))
                completed += 1

    train(
        model=model,
        args=training_args,
        optimizer=opt,
        train_dataset=CacheDataset(train_set),
        val_dataset=CacheDataset(valid_set),
        iterate_batches=_stopping_iterate_batches,
        training_callback=_ActuatorCallback(),
    )

    if not state["stopped_early"]:
        state["completed_iters"] = int(args.iters)
        if ckpt_dir is not None and args.save_every and state["completed_iters"] % args.save_every == 0:
            _save_opt_scratch(state["completed_iters"])
    _promote_pending()
    stopped_step = (
        step_offset + state["completed_iters"] // accumulate if state["stopped_early"] else None
    )
    if state["stopped_early"] and ckpt_dir is not None and stopped_step is not None:
        if adapter_file.is_file() and not (ckpt_dir / f"checkpoint-{stopped_step}").is_dir():
            opt_final = None
            if opt.state:
                mx.eval(opt.state)
                flat = dict(tree_flatten(opt.state))
                if flat:
                    opt_final = adapter_path / "optimizer.safetensors"
                    mx.save_safetensors(str(opt_final), flat)
            _promote_checkpoint(
                adapter_file,
                adapter_path / "adapter_config.json",
                ckpt_dir,
                step=stopped_step,
                max_steps=max_steps,
                iteration=iter_offset + state["completed_iters"],
                kind="sft",
                model_spec=model_spec,
                optimizer_name=optimizer_name,
                optimizer_state=opt_final,
                save_total_limit=save_total_limit,
            )
    status_path.write_text(
        json.dumps(
            {
                "completed_iters": state["completed_iters"],
                "stopped_early": state["stopped_early"],
                "stopped_at_step": stopped_step,
                "last_reported_iter": state["last_reported_iter"],
                "last_train_loss": state["last_train_loss"],
                "optimizer_state": optimizer_state_status,
            }
        ),
        encoding="utf-8",
    )


try:
    _main()
except Exception as exc:
    from actuator.errors import plain_error, refusal_record

    sentence = plain_error(exc)
    if sentence is None:
        raise
    print(json.dumps({"refused": sentence, "refusal": refusal_record(exc)}), file=sys.stderr)
    sys.exit(2)
"""
"""The SFT child program for ``mlx-lm``: drives ``mlx_lm.tuner.trainer.train`` through its
public ``iterate_batches`` and ``training_callback`` parameters so rolling checkpoints (including
optimizer state) are promoted atomically under ``<run>/checkpoints/checkpoint-<step>/``, resumed
runs replay prior epoch permutations and skip already-trained batches with exact LR-schedule
continuation, and ``<run>/stop`` breaks cleanly at an optimizer-step boundary before ``train()``
writes the final adapter."""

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
    resume_spec = getattr(recipe.trainer_settings, "resume_from_checkpoint", None)
    if resume_spec is not None:
        _, accumulate = _batches(recipe)
        _resolve_resume_checkpoint(resume_spec, recipe=recipe, accumulate=accumulate)
    experts = _experts(recipe.model, read_hub=read_hub)
    if experts is not None:
        return (
            f"The Mac engine (training.engine: mlx) cannot train {recipe.model}: it is a "
            f"mixture-of-experts model ({experts} in its config.json), which mlx-lm saves in a "
            f"layout transformers cannot load, so the trained model could not be checked or "
            f"exported. Train it with training.engine: trl."
        )
    bad_type = _unsupported_model_type(recipe.model, read_hub=read_hub)
    if bad_type is not None:
        return (
            f"The Mac engine (training.engine: mlx) does not support model_type {bad_type!r} "
            f"in {recipe.model}. Train it with training.engine: trl."
        )
    from actuator.data.rows import clean_chat_template_kwargs, split_parts, validate

    parts = split_parts(recipe.transform.dataset)
    if parts is None:  # the document's own refusal (flows._refuse_unrunnable_document)
        return None
    settings = recipe.trainer_settings
    train, (batch, _accumulate) = validate(parts["train"]), _batches(recipe)
    if any(clean_chat_template_kwargs(r.get("chat_template_kwargs")) for r in train.rows):
        return (
            "The Mac engine (training.engine: mlx) does not consume per-row "
            "chat_template_kwargs during training, so training and held-out evaluation would "
            "disagree. Remove the chat_template_kwargs column from your dataset or train with "
            "training.engine: actuator or trl."
        )
    if "dev" in parts:
        dev_check = validate(parts["dev"])
        if any(clean_chat_template_kwargs(r.get("chat_template_kwargs")) for r in dev_check.rows):
            return (
                "The Mac engine (training.engine: mlx) does not consume per-row "
                "chat_template_kwargs during training, so training and held-out evaluation would "
                "disagree. Remove the chat_template_kwargs column from your dataset or train with "
                "training.engine: actuator or trl."
            )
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


def _mlx_lm_remapping(roots: list[str]) -> dict[str, str]:
    """Read ``MODEL_REMAPPING`` from ``mlx_lm/utils.py`` statically without importing ``mlx_lm``,
    ``mlx`` or ``transformers`` in this process."""
    for loc in roots:
        utils_path = Path(loc) / "utils.py"
        if not utils_path.is_file():
            continue
        try:
            tree = ast.parse(utils_path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        for node in tree.body:
            value = None
            if isinstance(node, ast.Assign):
                if any(isinstance(t, ast.Name) and t.id == "MODEL_REMAPPING" for t in node.targets):
                    value = node.value
            elif (
                isinstance(node, ast.AnnAssign)
                and isinstance(node.target, ast.Name)
                and node.target.id == "MODEL_REMAPPING"
            ):
                value = node.value
            if value is not None:
                try:
                    parsed = ast.literal_eval(value)
                except (ValueError, TypeError):
                    parsed = None
                if isinstance(parsed, dict):
                    return {
                        k: v for k, v in parsed.items() if isinstance(k, str) and isinstance(v, str)
                    }
                break
    return {}


def _mlx_lm_has_module(roots: list[str], name: str) -> bool:
    if not name.isidentifier():
        return False
    for loc in roots:
        models = Path(loc) / "models"
        if (models / f"{name}.py").is_file() or (models / name / "__init__.py").is_file():
            return True
    return False


def _unsupported_model_type(model: str, *, read_hub: bool = True) -> str | None:
    """Return ``model_type`` from ``config.json`` when installed ``mlx_lm`` has no module for it,
    checked from ``mlx_lm``'s package files alone without importing ``mlx`` or ``mlx_lm``."""
    config = _config(model, read_hub=read_hub)
    if config is None:
        return None
    mtype = config.get("model_type")
    if not isinstance(mtype, str) or not mtype:
        return None
    spec = importlib.util.find_spec("mlx_lm")
    if spec is None or not spec.submodule_search_locations:
        return None
    roots = list(spec.submodule_search_locations)
    if _mlx_lm_has_module(roots, mtype):
        return None
    mapped = _mlx_lm_remapping(roots).get(mtype, mtype)
    if _mlx_lm_has_module(roots, mapped):
        return None
    return mtype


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

    ``out_dir`` is the run directory: ``metrics.jsonl`` is appended there, rolling adapter
    checkpoints are persisted atomically under ``<out_dir>/checkpoints/checkpoint-<step>/`` when
    ``training.save_steps`` is enabled (rotated by ``training.save_total_limit``), and the fused
    model is written to its ``export-native.scoring`` (``flows.SCORED_EXPORT``, where the TRL
    engine's scored bytes go, which the gate renames to the export or removes). When
    ``training.resume_from_checkpoint`` is set, the checkpoint's ``trainer_state.json``,
    ``adapter_config.json``, and ``adapters.safetensors`` are validated against ``recipe`` and
    training continues for the remaining steps with exact batch-order (SFT) and learning-rate
    schedule continuation (restoring ``optimizer.safetensors`` on SFT when compatible, or
    recording ``optimizer_state: "restarted"`` on DPO/ORPO/GRPO or when the optimizer changed).
    On SFT, ``<out_dir>/stop`` is checked at every optimizer-step boundary and breaks cleanly
    before saving and fusing the adapter. The trainer's rows, config,
    working adapter and, under ``quantization: affine4``, the 4-bit copy of the base live in a
    temporary directory removed once the fuse is done; a run that fails leaves no fused model
    (while preserving any rolling checkpoints already written under ``checkpoints/`` for
    ``actuator resume``). The adapter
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
    from actuator.recipes.plan import resolve_auto_lr_recipe
    from actuator.recipes.schema import GRPO_NUM_GENERATIONS, training_defaults

    recipe = resolve_auto_lr_recipe(recipe, gpus=1)
    reason = mlx_unavailable(recipe)
    if reason is not None:
        raise ActuatorRefusal(f"{reason} Nothing was trained.")
    parts = split_parts(recipe.transform.dataset)
    if parts is None:  # pragma: no cover - refused before spending, by the document's check
        raise ActuatorDefect(
            f"the mlx engine was started on {recipe.transform.dataset}, which is not a data-step "
            f"split; pipeline.refuse_before_spending refuses that before anything is spent"
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kind, settings = recipe.transform.kind, recipe.trainer_settings
    batch, accumulate = _batches(recipe)
    train = validate(parts["train"], kind)
    # The development part is held out only for training.select_best, which this engine does
    # not run, so it is usually absent; one a hand-made split holds gives the trainer's
    # validation loss.
    dev = validate(parts["dev"], kind) if "dev" in parts else None
    schedule, warmup = _schedule(recipe)
    model = pinned_snapshot(recipe.model, MLX_WEIGHTS)  # mlx-lm takes no revision
    resume_spec = getattr(settings, "resume_from_checkpoint", None)
    resume_file, resumed_step, resumed_iter, resume_opt_file = _resolve_resume_checkpoint(
        resume_spec,
        recipe=recipe,
        accumulate=accumulate,
        model_snapshot=model,
    )
    total_steps = recipe.budget.steps
    total_iters = total_steps * accumulate
    remaining_steps = max(0, total_steps - resumed_step)
    remaining_iters = remaining_steps * accumulate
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

    save_steps = getattr(settings, "save_steps", None)
    has_checkpoints = isinstance(save_steps, int) and save_steps > 0
    checkpoints_dir = out_dir / CHECKPOINTS_DIR if has_checkpoints else None
    save_total_limit = getattr(settings, "save_total_limit", None) if has_checkpoints else None
    stopped_at: int | None = None
    optimizer_state: str | None = None
    batch_order: str | None = None

    artifact = out_dir / SCORED_EXPORT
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
            if recipe.quantization == "affine4" and remaining_steps > 0:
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
            weight_decay = settings.weight_decay or 0.0  # transformers' default
            checkpointing = bool(settings.gradient_checkpointing)  # undeclared: mlx-lm's, off
            optim_name = _OPTIM_MAP.get(settings.optim or "adamw", "adamw")
            save_every = (
                int(save_steps) * accumulate if has_checkpoints else remaining_iters + 1
            )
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
                "iters": remaining_iters,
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
            else:
                # Undeclared, TRL's default for the method (the schema's table of them), so
                # one recipe trains with one coefficient on either engine.
                beta = settings.beta
                if beta is None:
                    beta = training_defaults(kind, lora=True)["training.beta"][0]
                # The fuse below is mlx-lm's, onto the 16-bit base; mlx-lm-lora's own would
                # write a fused model into the adapter directory (train.py:1448-1475).
                config.update(train_type="lora", train_mode=kind, beta=beta, fuse=False)
                if resume_spec is not None and resumed_step > 0:
                    # mlx-lm-lora does not skip already-seen batches on resume; offset the seed so
                    # resumed DPO/ORPO/GRPO draws fresh batches instead of replaying epoch 1's prefix.
                    config["seed"] = recipe.run.seed + resumed_step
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

            if remaining_steps == 0 and resume_file is not None:
                # Resumed from a checkpoint that already reached budget.steps: skip training and
                # fuse the validated checkpoint adapter directly (matching TRL's 0-step resume).
                adapters.mkdir(parents=True, exist_ok=True)
                resume_path = Path(resume_file)
                shutil.copy2(resume_path, adapters / "adapters.safetensors")
                shutil.copy2(resume_path.parent / "adapter_config.json", adapters / "adapter_config.json")
                last, runtime, stopped_at, optimizer_state = 0, 0.0, None, "not_used"
            elif kind == "sft":
                status_path = work / "train_status.json"
                sft_spec_path = work / "sft_spec.json"
                sft_spec_path.write_text(
                    json.dumps(
                        {
                            "config_path": str(config_path),
                            "stop_file": str(out_dir / STOP_FILE),
                            "checkpoints_dir": (
                                str(checkpoints_dir) if checkpoints_dir is not None else None
                            ),
                            "save_total_limit": save_total_limit,
                            "accumulate": accumulate,
                            "step_offset": resumed_step,
                            "iter_offset": resumed_iter,
                            "max_steps": total_steps,
                            "model_spec": recipe.model,
                            "optimizer_state_path": (
                                str(resume_opt_file) if resume_opt_file is not None else None
                            ),
                            "status_path": str(status_path),
                        },
                        indent=1,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                last, runtime, stopped_at, optimizer_state = _train(
                    [str(sft_spec_path)],
                    out_dir / "metrics.jsonl",
                    trainer=trainer,
                    iters=remaining_iters,
                    accumulate=accumulate,
                    # the trainer's whole batches per pass (tuner/trainer.py:136-139)
                    per_epoch=len(train.rows) // batch,
                    script=_SFT_CHILD,
                    step_offset=resumed_step,
                    iter_offset=resumed_iter,
                    total_iters=total_iters,
                    status_path=status_path,
                )
            else:
                last, runtime, stopped_at, _ = _train(
                    command,
                    out_dir / "metrics.jsonl",
                    trainer=trainer,
                    iters=remaining_iters,
                    accumulate=accumulate,
                    per_epoch=len(train.rows) // batch,
                    step_offset=resumed_step,
                    iter_offset=resumed_iter,
                    total_iters=total_iters,
                    adapters_dir=adapters,
                    checkpoints_dir=checkpoints_dir,
                    save_total_limit=save_total_limit,
                    kind=kind,
                    model_spec=recipe.model,
                    optimizer_name=optim_name,
                )
                if resume_spec is not None:
                    optimizer_state = "restarted"
                    if resumed_step > 0:
                        batch_order = "reseeded"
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
        "steps": None if last is None else resumed_step + last // accumulate,
        "max_steps": total_steps,
        "iters": total_iters,
        "seed": recipe.run.seed,
        "optim": optim_name,
        "optimizer_class": f"mlx.optimizers.{optim_name.upper() if optim_name == 'sgd' else optim_name.title()}",
        "gradient_checkpointing": checkpointing,
        "quantization": quantization,
        "save_steps": save_steps if has_checkpoints else None,
        "save_total_limit": save_total_limit,
        "resume_from_checkpoint": resume_spec,
        "stopped": {"by": "stop_request", "step": stopped_at} if stopped_at is not None else None,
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
    if resume_spec is not None and optimizer_state is not None:
        readback["optimizer_state"] = optimizer_state
    if resume_spec is not None and batch_order is not None:
        readback["batch_order"] = batch_order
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


def _valid_safetensors(path: Path) -> bool:
    """Return True when ``path`` is a complete, readable safetensors file holding at least one
    tensor, its byte size ``8 + header_len + max(data_offsets_end)`` across all tensor entries:
    the one check of a safetensors file (``recipes/pipeline.safetensors_tensors``), with no
    limit on the header's length."""
    from actuator.recipes.pipeline import safetensors_tensors

    return bool(safetensors_tensors(path, longest_header=None))


def _prune_checkpoints(checkpoints_dir: Path, limit: int | None) -> None:
    """Keep at most ``limit`` newest ``checkpoint-<step>`` folders in ``checkpoints_dir``."""
    if not isinstance(limit, int) or limit < 1 or not checkpoints_dir.is_dir():
        return
    found = [
        (int(match.group(1)), child)
        for child in checkpoints_dir.iterdir()
        if child.is_dir() and (match := _CHECKPOINT_DIR.match(child.name))
    ]
    found.sort(key=lambda item: item[0])
    for _step, stale in found[:-limit]:
        shutil.rmtree(stale, ignore_errors=True)


def _promote_checkpoint(
    adapter_file: Path,
    adapter_config: Path | None,
    checkpoints_dir: Path,
    *,
    step: int,
    max_steps: int,
    iteration: int,
    kind: str,
    model_spec: str | None = None,
    optimizer_name: str | None = None,
    optimizer_state: Path | None = None,
    save_total_limit: int | None = None,
) -> Path:
    """Atomically materialize ``<checkpoints_dir>/checkpoint-<step>/`` with
    ``adapters.safetensors``, ``adapter_config.json``, ``trainer_state.json``, and (when
    supplied) ``optimizer.safetensors``."""
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    target = checkpoints_dir / f"checkpoint-{step}"
    staging = checkpoints_dir / f".checkpoint-{step}.tmp.{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(adapter_file, staging / "adapters.safetensors")
        if adapter_config is not None and adapter_config.is_file():
            try:
                cfg_data = json.loads(adapter_config.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cfg_data = None
            if isinstance(cfg_data, dict):
                if model_spec:
                    cfg_data["model"] = model_spec
                (staging / "adapter_config.json").write_text(
                    json.dumps(cfg_data, indent=2) + "\n", encoding="utf-8"
                )
            else:
                shutil.copy2(adapter_config, staging / "adapter_config.json")
        opt_file_name: str | None = None
        if (
            optimizer_state is not None
            and optimizer_state.is_file()
            and _valid_safetensors(optimizer_state)
        ):
            shutil.copy2(optimizer_state, staging / "optimizer.safetensors")
            opt_file_name = "optimizer.safetensors"
        state: dict[str, Any] = {
            "global_step": step,
            "max_steps": max_steps,
            "iteration": iteration,
            "engine": "mlx",
            "method": kind,
            "adapter_file": "adapters.safetensors",
        }
        if model_spec:
            state["model"] = model_spec
        if optimizer_name:
            state["optimizer"] = optimizer_name
        if opt_file_name is not None:
            state["optimizer_state_file"] = opt_file_name
        (staging / "trainer_state.json").write_text(
            json.dumps(state, indent=2) + "\n", encoding="utf-8"
        )
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        staging.rename(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    _prune_checkpoints(checkpoints_dir, save_total_limit)
    return target


def _collect_scratch_checkpoints(
    adapters_dir: Path,
    checkpoints_dir: Path,
    *,
    accumulate: int,
    step_offset: int,
    max_steps: int,
    kind: str,
    save_total_limit: int | None,
    promoted: set[int],
    iter_offset: int | None = None,
    model_spec: str | None = None,
    optimizer_name: str | None = None,
    max_ready_iter: int | None = None,
) -> list[Path]:
    """Promote completed ``{iter:07d}_adapters.safetensors`` files in ``adapters_dir`` into
    ``checkpoints_dir/checkpoint-<step>/`` and remove the scratch duplicates.

    When ``max_ready_iter`` is given (parent-process collection while the trainer is still
    running), only iterations strictly earlier than ``max_ready_iter`` are copied so an in-flight
    write is never promoted half-written."""
    if not adapters_dir.is_dir():
        return []
    candidates: list[tuple[int, Path]] = []
    for child in adapters_dir.iterdir():
        if child.is_file() and (match := _MLX_CKPT_FILE.match(child.name)):
            it = int(match.group(1))
            if it not in promoted and (max_ready_iter is None or it < max_ready_iter):
                candidates.append((it, child))
    candidates.sort(key=lambda item: item[0])
    written: list[Path] = []
    adapter_cfg = adapters_dir / "adapter_config.json"
    base_iter = step_offset * max(1, accumulate) if iter_offset is None else iter_offset
    for it, file_path in candidates:
        if not _valid_safetensors(file_path):
            continue
        opt_scratch = adapters_dir / f"{it:07d}_optimizer.safetensors"
        step = step_offset + max(1, it // max(1, accumulate))
        written.append(
            _promote_checkpoint(
                file_path,
                adapter_cfg if adapter_cfg.is_file() else None,
                checkpoints_dir,
                step=step,
                max_steps=max_steps,
                iteration=base_iter + it,
                kind=kind,
                model_spec=model_spec,
                optimizer_name=optimizer_name,
                optimizer_state=opt_scratch if opt_scratch.is_file() else None,
                save_total_limit=save_total_limit,
            )
        )
        promoted.add(it)
        for scratch_file in (file_path, opt_scratch):
            try:
                scratch_file.unlink()
            except OSError:
                pass
    return written


def _models_compatible(
    saved: str, recipe_model: str, *, model_snapshot: Path | None = None
) -> bool:
    """Return True when checkpoint base-model identifier ``saved`` matches ``recipe_model``."""
    from actuator.recipes.schema import hub_source

    saved_text = str(saved).strip()
    recipe_text = str(recipe_model).strip()
    if not saved_text or not recipe_text:
        return False
    if saved_text == recipe_text:
        return True

    def _safe_hub(spec: str) -> tuple[str, str | None]:
        try:
            return hub_source(spec)
        except Exception:
            return spec, None

    s_src, s_rev = _safe_hub(saved_text)
    r_src, r_rev = _safe_hub(recipe_text)
    if s_src == r_src and (s_rev is None or r_rev is None or s_rev == r_rev):
        return True

    s_path = Path(s_src).expanduser()
    r_path = Path(r_src).expanduser()
    if s_path.exists() and r_path.exists():
        try:
            if s_path.resolve() == r_path.resolve():
                return True
        except OSError:
            pass
    if model_snapshot is not None:
        try:
            if s_path.resolve() == model_snapshot.resolve():
                return True
        except OSError:
            pass

    if "/" in r_src and not r_path.exists():
        cache_tag = f"models--{r_src.replace('/', '--')}"
        parts = s_path.parts
        for idx, part in enumerate(parts):
            if part == cache_tag and idx + 2 < len(parts) and parts[idx + 1] == "snapshots":
                snap_rev = parts[idx + 2]
                if r_rev is None or r_rev == snap_rev:
                    return True
    return False


def _resolve_resume_checkpoint(
    resume: Any,
    *,
    recipe: ApplianceRecipe,
    accumulate: int,
    model_snapshot: Path | None = None,
) -> tuple[str | None, int, int, Path | None]:
    """Validate and resolve ``training.resume_from_checkpoint`` to
    ``(adapter_file, step, iteration, optimizer_state_file)``.

    Requires a complete MLX ``checkpoint-<step>/`` directory holding ``trainer_state.json``,
    ``adapter_config.json``, and a complete ``adapters.safetensors``, and refuses bare
    ``.safetensors`` files, non-MLX checkpoints, or any LoRA / base-model mismatch loudly."""
    if not resume or resume is True:
        return None, 0, 0, None
    path = Path(str(resume)).expanduser()
    if path.is_file():
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} is a bare file, not an MLX checkpoint "
            f"directory. Name a complete checkpoint-<step> folder containing trainer_state.json, "
            f"adapter_config.json, and adapters.safetensors, or remove the key to start fresh. "
            f"Nothing was trained."
        )
    if not path.is_dir():
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} does not exist or is not a checkpoint "
            f"directory. Name a complete checkpoint-<step> folder or remove the key to start "
            f"fresh. Nothing was trained."
        )
    resolved_dir = path.resolve()
    state_path = resolved_dir / "trainer_state.json"
    if not state_path.is_file():
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} is incomplete (missing trainer_state.json). "
            f"Name a complete checkpoint-<step> folder or remove the key to start fresh. "
            f"Nothing was trained."
        )
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} has an unreadable trainer_state.json "
            f"({exc}). Nothing was trained."
        ) from None
    if not isinstance(state, dict):
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} has a malformed trainer_state.json. "
            f"Nothing was trained."
        )
    if state.get("engine") != "mlx":
        found_engine = state.get("engine") or "trl/peft"
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} was saved by engine {found_engine!r}, not "
            f"the Mac engine ('mlx'), so it cannot be resumed with training.engine: mlx. "
            f"Nothing was trained."
        )

    adapter_name = str(state.get("adapter_file") or "adapters.safetensors")
    candidate = (resolved_dir / adapter_name).resolve()
    if not candidate.is_relative_to(resolved_dir) or not candidate.is_file():
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} is missing {adapter_name}. "
            f"Nothing was trained."
        )
    if not _valid_safetensors(candidate):
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {candidate} is truncated or not a valid "
            f"safetensors file. Nothing was trained."
        )

    cfg_path = resolved_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} is missing adapter_config.json, so "
            f"LoRA and base-model compatibility cannot be verified. Nothing was trained."
        )
    try:
        adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {cfg_path} is unreadable ({exc}). "
            f"Nothing was trained."
        ) from None
    if not isinstance(adapter_cfg, dict) or "peft_type" in adapter_cfg:
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {cfg_path} is not an MLX adapter_config.json "
            f"(PEFT adapters cannot be resumed on training.engine: mlx). Nothing was trained."
        )

    lora_params = adapter_cfg.get("lora_parameters")
    if not isinstance(lora_params, dict):
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {cfg_path} is missing lora_parameters. "
            f"Nothing was trained."
        )
    lora = recipe.lora
    if lora is None:
        raise ActuatorRefusal(
            "training.resume_from_checkpoint: the Mac engine requires a lora: block matching the "
            "saved checkpoint. Nothing was trained."
        )

    ckpt_rank = lora_params.get("rank")
    if isinstance(ckpt_rank, bool) or ckpt_rank != lora.r:
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} was trained with lora.r={ckpt_rank!r}, "
            f"which does not match this recipe's lora.r={lora.r}. Match lora.r or start a fresh "
            f"run. Nothing was trained."
        )
    expected_scale = lora.alpha / lora.r
    ckpt_scale = lora_params.get("scale")
    if (
        isinstance(ckpt_scale, bool)
        or not isinstance(ckpt_scale, (int, float))
        or not math.isclose(float(ckpt_scale), expected_scale, rel_tol=1e-6, abs_tol=1e-9)
    ):
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} was trained with LoRA scale "
            f"{ckpt_scale!r} (alpha/r), which does not match this recipe's {expected_scale:g} "
            f"(lora.alpha={lora.alpha}, lora.r={lora.r}). Match lora.alpha/r or start a fresh "
            f"run. Nothing was trained."
        )
    ckpt_keys = lora_params.get("keys")
    if ckpt_keys is not None:
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} targeted explicit MLX LoRA keys "
            f"({ckpt_keys!r}), which does not match this recipe's all-linear LoRA targets. "
            f"Nothing was trained."
        )
    ckpt_layers = adapter_cfg.get("num_layers")
    if ckpt_layers is not None and (isinstance(ckpt_layers, bool) or ckpt_layers != -1):
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} adapted num_layers={ckpt_layers!r}, "
            f"which does not match this recipe's all-layer LoRA (num_layers=-1). "
            f"Nothing was trained."
        )
    fine_tune_type = adapter_cfg.get("fine_tune_type")
    if fine_tune_type is not None and fine_tune_type != "lora":
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} has fine_tune_type={fine_tune_type!r}, "
            f"not 'lora'. Nothing was trained."
        )

    saved_model = state.get("model") or adapter_cfg.get("model")
    if not isinstance(saved_model, str) or not saved_model.strip():
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} records no base model in trainer_state.json "
            f"or adapter_config.json, so base-model compatibility cannot be verified. "
            f"Nothing was trained."
        )
    if not _models_compatible(saved_model, recipe.model, model_snapshot=model_snapshot):
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} was trained on base model {saved_model!r}, "
            f"which does not match this recipe's model {recipe.model!r}. Resume with the same "
            f"base model or remove resume_from_checkpoint to start fresh. Nothing was trained."
        )

    raw_step = state.get("global_step")
    if isinstance(raw_step, bool) or not isinstance(raw_step, int) or raw_step < 0:
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} has an invalid global_step ({raw_step!r}) "
            f"in trainer_state.json. Nothing was trained."
        )
    raw_iter = state.get("iteration")
    if raw_iter is None:
        iteration = raw_step * max(1, accumulate)
    elif isinstance(raw_iter, bool) or not isinstance(raw_iter, int) or raw_iter < 0:
        raise ActuatorRefusal(
            f"training.resume_from_checkpoint: {path} has an invalid iteration ({raw_iter!r}) "
            f"in trainer_state.json. Nothing was trained."
        )
    else:
        iteration = raw_iter

    opt_path: Path | None = None
    opt_name = state.get("optimizer_state_file")
    expected_optim = _OPTIM_MAP.get(recipe.trainer_settings.optim or "adamw", "adamw")
    if (
        isinstance(opt_name, str)
        and opt_name
        and (state.get("optimizer") in (None, expected_optim))
    ):
        opt_candidate = (resolved_dir / opt_name).resolve()
        if (
            opt_candidate.is_relative_to(resolved_dir)
            and opt_candidate.is_file()
            and _valid_safetensors(opt_candidate)
        ):
            opt_path = opt_candidate

    return str(candidate), raw_step, iteration, opt_path


def _schedule(recipe: ApplianceRecipe) -> tuple[dict[str, Any] | None, int]:
    """mlx-lm's ``lr_schedule`` for the recipe's transformers schedule."""
    from actuator.recipes.plan import resolve_auto_lr_recipe

    recipe = resolve_auto_lr_recipe(recipe, gpus=1)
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
    script: str = _CHILD,
    step_offset: int = 0,
    iter_offset: int = 0,
    total_iters: int | None = None,
    adapters_dir: Path | None = None,
    checkpoints_dir: Path | None = None,
    save_total_limit: int | None = None,
    kind: str = "sft",
    model_spec: str | None = None,
    optimizer_name: str | None = None,
    status_path: Path | None = None,
) -> tuple[int | None, float, int | None, str | None]:
    """Run the trainer (``command``: arguments passed to ``script``, defaulting to :data:`_CHILD`),
    appending a ``metrics.jsonl`` row per loss report (:func:`_report`); return
    ``(last_iter_in_this_segment, wall_time_s, stopped_at_step, optimizer_state)``.

    ``tokens_per_second`` stays ``null``: mlx-lm's rate counts only the tokens its loss is taken
    on (``tuner/trainer.py:87-99``, ``:341-344``), and so does mlx-lm-lora's (the answer tokens,
    ``trainer/dpo_trainer.py:90-92``, ``grpo_trainer.py:429-432``, ``:513``), where the TRL rows count
    every input token, so the one key would mean two things; the receipt leaves ``tokens_seen``
    out for the same reason."""
    from actuator.adapters._time_left import TimeLeft

    full_command = [sys.executable, "-c", script, *command]
    # Unbuffered, so each report reaches the progress file as it is printed.
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    if script is _CHILD and step_offset > 0:
        env["ACTUATOR_MLX_STEP_OFFSET"] = str(step_offset)
    started, last, block = time.monotonic(), None, {}
    total = iters if total_iters is None else total_iters
    max_steps = total // accumulate
    left = TimeLeft(iter_offset, started)
    promoted: set[int] = set()
    reported_iter: int | None = None
    parent_collect = (
        script is _CHILD and adapters_dir is not None and checkpoints_dir is not None
    )
    with (
        tempfile.TemporaryFile() as stderr,
        metrics.open("a", encoding="utf-8", buffering=1) as out,
        subprocess.Popen(
            full_command,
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
                    reported_iter = done if reported_iter is None else max(reported_iter, done)
                    if parent_collect:
                        _collect_scratch_checkpoints(
                            adapters_dir,
                            checkpoints_dir,
                            accumulate=accumulate,
                            step_offset=step_offset,
                            iter_offset=iter_offset,
                            max_steps=max_steps,
                            kind=kind,
                            model_spec=model_spec,
                            optimizer_name=optimizer_name,
                            save_total_limit=save_total_limit,
                            promoted=promoted,
                            max_ready_iter=reported_iter,
                        )
                total_done = iter_offset + done
                now = time.monotonic()
                left.update(total_done, now)
                elapsed = now - started
                row = {
                    **_ROW,
                    "step": step_offset + done // accumulate,
                    "max_steps": max_steps,
                    "epoch": round(total_done / per_epoch, 4),
                    "elapsed_s": round(elapsed, 1),
                    "eta_s": left.eta(total_done, total, now),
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
        if parent_collect:
            _collect_scratch_checkpoints(
                adapters_dir,
                checkpoints_dir,
                accumulate=accumulate,
                step_offset=step_offset,
                iter_offset=iter_offset,
                max_steps=max_steps,
                kind=kind,
                model_spec=model_spec,
                optimizer_name=optimizer_name,
                save_total_limit=save_total_limit,
                promoted=promoted,
                max_ready_iter=None,
            )
        runtime = time.monotonic() - started
        stopped_at: int | None = None
        optimizer_state: str | None = None
        if status_path is not None and status_path.is_file():
            try:
                status = json.loads(status_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                status = {}
            opt_status = status.get("optimizer_state")
            if isinstance(opt_status, str):
                optimizer_state = opt_status
            completed = status.get("completed_iters")
            if status.get("stopped_early") and isinstance(completed, int):
                stopped_at = int(
                    status.get("stopped_at_step") or (step_offset + completed // accumulate)
                )
                if last != completed:
                    total_done = iter_offset + completed
                    row = {
                        **_ROW,
                        "step": stopped_at,
                        "max_steps": max_steps,
                        "epoch": round(total_done / per_epoch, 4),
                        "elapsed_s": round(runtime, 1),
                        "eta_s": None,
                    }
                    out.write(json.dumps(row) + "\n")
                last = completed
            elif last is None and isinstance(completed, int) and completed > 0:
                last = completed
    return last, runtime, stopped_at, optimizer_state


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
