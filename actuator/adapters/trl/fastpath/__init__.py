"""Actuator's own engine (``training.engine: actuator``): the fast path, installed on a TRL trainer.

The engine trains as the TRL engine does (transformers loads the model, PEFT holds the adapter, the
method's TRL trainer trains it) with these parts added, each a switch of ``engine_args`` that is on
unless the recipe switches it off (``engine_args: {fused_lora: false}``):

- ``fused_lora`` (:mod:`.lora`): one hand-written forward and backward for the LoRA MLP and for each
  LoRA attention projection;
- ``fast_attention`` (:mod:`.attention`): Actuator's attention function, registered with
  transformers' ``AttentionInterface`` and loaded as the model's ``attn_implementation`` for the
  families it is built for (:func:`attention_implementation`);
- ``fused_nf4`` (:mod:`.nf4`): a 4-bit base weight decoded in one kernel launch into a reused buffer
  outside a compiled region (inside one, bitsandbytes decodes it);
- ``fused_norm`` (:mod:`.norm`): the engine's own RMSNorm in training mode, for the families it
  is built for (``norm.MODEL_TYPES``), in place of Liger's (:func:`install`) or transformers' own;
- ``fused_loss`` (:mod:`.loss`): the engine's own loss for SFT, the output head and the
  cross-entropy computed chunk by chunk with the hidden states' gradient in the forward, and the
  same kernel's per-token log-probabilities for DPO;
- ``compile_layers`` (:mod:`.compile`): one compiled region per decoder layer;
- ``lean_step`` (:mod:`.step`): no metric work, host synchronisation or module walk inside a
  micro-batch, and Python's garbage collector kept off every object alive when the training loop
  takes its first step until ``train()`` ends, beside the trainer argument
  ``logging_nan_inf_filter=False`` on the methods whose trainers it covers
  (:func:`lean_step_arguments`).

The parts bound to a model's classes find them through one table, ``families.FAMILIES``, keyed by
the model type of the model's text decoder (``families.family``), and every guard that reads a
field of the model's configuration about the decoder reads it from ``get_text_config()``.

Each part's ``install`` returns what it did, ``{"active": bool, "modules": int, "why_not": str |
None}`` and keys of its own. A part that does not apply to this model, method or machine reports
``active: false`` with its reason and the run goes on; a part that raises stops the run, since that is
a defect and not a reason to train without it. The parts are installed where each process holds the
whole model (one process, or DDP); under a launch that shards it (FSDP, DeepSpeed) none is, and each
part's report says so. Each part module is imported inside the function that calls it, so this
package imports on a machine with no CUDA, triton or bitsandbytes.
"""

from __future__ import annotations

import json
from typing import Any

from actuator.errors import ActuatorDefect

__all__ = ["attention_implementation", "attention_model_problem", "install", "lean_step_arguments"]

_ORDER = (
    "fused_lora",
    "fused_nf4",
    "fast_attention",
    "fused_norm",
    "compile_layers",
    "lean_step",
    "fused_loss",
)
"""The order :func:`install` installs the parts in. ``fused_lora`` reads the model as PEFT built it,
to tell a plain or a 4-bit base layer from the rest; ``fused_nf4`` then switches the one-launch decode
on, which the fused functions call for a 4-bit base and the 4-bit layers they leave alone use in their
own forward; ``fast_attention`` attaches what the attention function reads per forward;
``fused_norm`` replaces the norms; ``compile_layers`` comes after every change the fast path makes
to the model, so each compiled region traces the forward that will run (the fused functions, the
decode, the attention function, the norm), not one replaced after it; ``lean_step`` works on the
trainer, not the model; ``fused_loss`` replaces the forward TRL's chunked loss put on the causal
LM and needs nothing ``lean_step`` changed; it is installed last. Liger's kernels, where
``training.use_liger_kernel`` switches them on, change the model too, before the first forward: on
SFT at the end of this install, on the other methods when training starts (transformers 5.15.1
``trainer.py:1391-1392``). Which of them run beside the parts is decided at the end of
:func:`install`; ``compile_layers`` is told at its install whether their rotary kernel will be
there (:func:`_liger_rotary`), since no region compiles beside it, and on a DPO trainer, unless
its layers are checkpointed and ``fused_lora`` replaced their MLPs, it is told the kernel will not
be, since :func:`install` then takes it off wherever the regions install (:func:`_preference`)."""

REPORT_KEYS = ("active", "modules", "why_not")
"""The keys every part's report carries."""


def _why_not(recipe: Any, part: str) -> str | None:
    """Why ``part`` is not installed for ``recipe`` in this process, or ``None``: switched off in
    ``engine_args``; a launch that shards the model (``appliance.launch_engine``); for
    ``fast_attention`` and ``fused_norm``, the part's own reason it cannot run on this machine
    (``attention.unavailable``, ``norm.unavailable``), or a model of a family it is not built for
    (its module's ``MODEL_TYPES``, :func:`_model_type_problem`)."""
    from actuator.adapters.trl.appliance import launch_engine

    if not recipe.engine_args.get(part, True):
        return f"switched off (engine_args.{part}: false)"
    sharded = launch_engine()
    if sharded is not None:
        return (
            f"not installed: this launch shards the model across its GPUs ({sharded}), and the "
            f"fast path is installed only where each process holds the whole model (one GPU, or "
            f"DDP)"
        )
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    if part == "fast_attention":
        from actuator.adapters.trl.fastpath import attention

        why_not = attention.unavailable()
        if why_not is not None:
            return why_not
        problem = attention_model_problem(recipe.model, **shared)
        if problem is not None:
            return (
                f"Actuator's attention function is not this model's attention: {problem}; the "
                f"model loads with transformers' own attention, as on the trl engine"
            )
    if part == "fused_norm":
        from actuator.adapters.trl.fastpath import norm

        why_not = norm.unavailable()
        if why_not is not None:
            return why_not
        problem = _model_type_problem(recipe.model, norm.MODEL_TYPES, "norm", **shared)
        if problem is not None:
            return (
                f"the engine's own RMSNorm is not built for this model: {problem}; its norms stay "
                f"transformers' own, or Liger's where training.use_liger_kernel is on"
            )
    return None


def _model_type_problem(model: str, types: Any, column: str, **shared: Any) -> str | None:
    """Why ``model`` (a recipe's ``model:``) is not of one of ``types`` (the families a part's
    ``column`` of ``families.FAMILIES`` covers, its module's ``MODEL_TYPES``), in one clause, or
    ``None``. The family is the text decoder's model type (``families.family``), read from the
    model's config at its pinned revision, never its weights, as ``appliance.liger_unavailable``
    reads the config (``shared`` is ``model_args``' ``trust_remote_code``), so the checkpoint's
    configuration gives the key the loaded model's parts read; a config that cannot be read here
    is a reason too. A family of the table that the part does not cover is given the clause
    ``families.ASIDE`` holds for it."""
    from transformers import AutoConfig

    from actuator.adapters.trl.fastpath.families import ASIDE, family
    from actuator.recipes.schema import hub_source

    source, revision = hub_source(model)
    try:
        key = family(AutoConfig.from_pretrained(source, revision=revision, **shared))
    except (OSError, ValueError) as exc:
        return f"the model's config cannot be read here ({' '.join(str(exc).split())})"
    if key in types:
        return None
    aside = ASIDE.get(key, {}).get(column)
    if aside is not None:
        return f"this model is of the family {key!r}, and {aside}"
    return (
        f"it is built for the families {', '.join(sorted(types))}, and this model's family is "
        f"{key!r}"
    )


def attention_model_problem(model: str, **shared: Any) -> str | None:
    """Why Actuator's attention function is not the attention of ``model`` (a recipe's ``model:``),
    in one clause, or ``None`` (:func:`_model_type_problem` against ``attention.MODEL_TYPES``, the
    families with a decoder stack in ``families.FAMILIES``). transformers runs none of its own
    support checks for a model loaded with a registered attention name (transformers 5.15.1
    ``modeling_utils.py:1927-1963``), so the function is loaded only for the families it was built
    and checked against. The one answer for the load (:func:`attention_implementation`), the
    part's report (:func:`install`) and padding-free batching on this engine
    (``appliance.padding_free_unavailable``), so ``None`` is also a statement about packed rows:
    every layer of such a family that mixes positions is an attention layer that sees the
    examples' boundaries on the packed route and computes, example by example, what transformers
    computes for the same examples padded (the attention module's documentation). A family whose
    layers mix positions some other way, or attend in a way the routes do not compute, has no
    decoder stack in the table, and its clause (``families.ASIDE``) is the answer: padding-free
    batching is not offered for it on this engine."""
    from actuator.adapters.trl.fastpath.attention import MODEL_TYPES

    return _model_type_problem(model, MODEL_TYPES, "stack", **shared)


def attention_implementation(recipe: Any) -> str | None:
    """The ``attn_implementation`` the actuator engine loads the model with: the name Actuator's
    attention function is registered under in transformers' ``AttentionInterface``
    (``attention.register``) when ``fast_attention`` is installed here (:func:`_why_not`, the
    model's type included); else ``None``, transformers' own default, as on the trl engine. A
    padded or packed batch of a model the function is built for is exact either way: without the
    function, transformers' SDPA attention masks a padded batch and builds a block-diagonal mask
    from the restarting position ids of a padding-free one (transformers 5.15.1
    ``masking_utils.py:851-861``, ``:973-975``). Padding-free batching on a model it is not built
    for is not run on this engine (``appliance.padding_free_unavailable``). The Hub's
    FlashAttention kernel is never loaded on this engine."""
    if _why_not(recipe, "fast_attention") is not None:
        return None
    from actuator.adapters.trl.fastpath import attention

    return attention.register()


def lean_step_arguments(recipe: Any) -> dict[str, Any]:
    """The trainer argument that goes with ``lean_step``: ``logging_nan_inf_filter`` off, on SFT
    and DPO only, the methods whose trainers the part covers (``appliance._sft`` builds TRL's
    ``SFTTrainer`` or ``ActuatorSFTTrainer``, ``appliance._dpo`` TRL's ``DPOTrainer`` or
    ``ActuatorDPOTrainer``; ``step.install``), so a method whose trainer ``lean_step`` leaves
    alone keeps transformers'
    default. That default tests each micro-batch's loss for NaN and infinity as a Python boolean
    (transformers 5.15.1 ``trainer.py:1761-1767``), a device-to-host synchronisation every
    micro-batch, and adds in place of a non-finite loss the average of the losses accumulated
    since the last log row. Off, every micro-batch's loss is added as it is, and one non-finite
    loss stays in the running total for the rest of the run: transformers empties the total at
    each log row with ``tr_loss -= tr_loss`` (``:2094-2095``), which leaves NaN where it was not
    finite, so the logged ``loss`` of that interval and of every later one, and the final
    ``train_loss`` (``:1848-1850``), are not finite (live progress, ``progress.py``'s
    ``ProgressCallback``, records them as null). The gradients and the update never read this
    sum, and Actuator's guardrail for a non-finite step reads the gradients, not the logged loss
    (``ActuatorCallback``)."""
    if recipe.transform.kind not in ("sft", "dpo") or _why_not(recipe, "lean_step") is not None:
        return {}
    return {"logging_nan_inf_filter": False}


def _liger_rotary(trainer: Any) -> bool:
    """Whether Liger's rotary embedding will run in ``trainer``'s decoder layers: Liger's kernels
    applied at the end of :func:`install` (``actuator_liger_kernel_config``, which
    ``appliance._sft`` stamps with the kernels SFT takes), or by transformers when training
    starts where the arguments switch Liger on (5.15.1 ``trainer.py:1391-1392``, with the
    arguments' ``liger_kernel_config``), either with ``rope`` on, which the patch of each model
    type ``compile_layers`` covers applies unless told not to (liger-kernel 0.8.4
    ``transformers/monkey_patch.py:259``, ``:726``, ``:1753``, ``:1820``)."""
    configs = [getattr(trainer, "actuator_liger_kernel_config", None)]
    if trainer.args.use_liger_kernel:
        configs.append(trainer.args.liger_kernel_config or {})
    return any(config.get("rope", True) for config in configs if config is not None)


def _preference(trainer: Any, reports: dict[str, dict[str, Any]]) -> bool:
    """Whether :func:`install` takes Liger's rotary kernel off on ``trainer`` where the compiled
    regions then install: on a DPO trainer (TRL's ``DPOTrainer`` or a subclass of it), unless its
    layers are checkpointed (its arguments' ``gradient_checkpointing``) and ``fused_lora`` replaced
    their MLPs (its report in ``reports``, the parts installed so far, has ``mlp`` above zero).
    There, a layer's recomputation outside a region stops once the fused MLP's body has saved its
    tensors, before the MLP's down product (:mod:`.lora`; torch 2.13.0
    ``torch/utils/checkpoint.py:1128-1131``), while a region's recomputation runs the whole layer
    again, the down product included: the product a checkpoint's replay leaves out where it can,
    as Unsloth's fused MLP does inside its own checkpoint. On DPO the rotary kernel stays and the
    regions stand aside, as on every other method whose arguments switch Liger on; GRPO keeps it
    too."""
    from trl import DPOTrainer

    if not isinstance(trainer, DPOTrainer):
        return False
    return not (trainer.args.gradient_checkpointing and reports["fused_lora"].get("mlp", 0) > 0)


def _install_part(
    part: str, trainer: Any, recipe: Any, reports: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """One part's own ``install`` on the trainer's model (the PEFT model once TRL has applied the
    adapter, or the base model of a full-weight run), or on the trainer for ``lean_step`` and
    ``fused_loss``. ``fast_attention`` is given the trainer's arguments, from which it reads the
    precision the run computes in. ``compile_layers`` is also told what of the run can leave
    nothing for it to compile: whether the trainer's collator joins every batch into one row
    (TRL 1.14.2's ``DataCollatorForLanguageModeling`` with ``padding_free``, the one TRL collator
    that has the flag, ``trl/trainer/sft_trainer.py:472``, ``:496-516``), the per-device batch and
    the method, and whether Liger's rotary embedding will be in every decoder layer
    (:func:`_liger_rotary`; never on a DPO trainer of :func:`_preference`, whose rotary kernel
    :func:`install` takes off wherever the regions install). ``reports`` holds the reports of the
    parts installed before this one."""
    model = trainer.model
    if part == "fused_lora":
        from actuator.adapters.trl.fastpath import lora

        return lora.install(model)
    if part == "fused_nf4":
        from actuator.adapters.trl.fastpath import nf4

        return nf4.install(model)
    if part == "fast_attention":
        from actuator.adapters.trl.fastpath import attention

        return attention.install(model, trainer.args)
    if part == "fused_norm":
        from actuator.adapters.trl.fastpath import norm

        return norm.install(model)
    if part == "compile_layers":
        from actuator.adapters.trl.fastpath import compile as compiling

        return compiling.install(
            model,
            packed_rows=bool(getattr(trainer.data_collator, "padding_free", False)),
            batch_size=trainer.args.per_device_train_batch_size,
            method=recipe.transform.kind,
            liger_rotary=_liger_rotary(trainer) and not _preference(trainer, reports),
        )
    if part == "fused_loss":
        from actuator.adapters.trl.fastpath import loss

        return loss.install(trainer)
    from actuator.adapters.trl.fastpath import step

    return step.install(trainer)


def _checked(part: str, report: Any) -> dict[str, Any]:
    """``report`` as a part returned it, refused when it is not the report the read-back and the
    receipt are written from: a mapping with :data:`REPORT_KEYS`, a reason when it is not active,
    and values the receipt can write as JSON. Checked here, before training, rather than found
    when the receipt is written after it."""
    if not isinstance(report, dict) or not set(REPORT_KEYS) <= set(report):
        raise ActuatorDefect(
            f"the fast path's {part} install returned {report!r}, not a report with the keys "
            f"{', '.join(REPORT_KEYS)}"
        )
    if not report["active"] and not report["why_not"]:
        raise ActuatorDefect(f"the fast path's {part} install reported itself inactive with no reason")
    try:
        json.dumps(report)
    except (TypeError, ValueError) as exc:
        raise ActuatorDefect(
            f"the fast path's {part} install returned a report the receipt cannot write: {exc}"
        ) from None
    return dict(report)


def install(trainer: Any, recipe: Any) -> dict[str, dict[str, Any]]:
    """Install the fast path on ``trainer`` (built by the method's TRL trainer for ``recipe`` on the
    actuator engine) and return each part's report, which is also stamped on the trainer as
    ``actuator_fast_path``, keyed in ``FAST_PATH_PARTS``' order, for the receipt
    (``readback.read_back``). The parts are installed in :data:`_ORDER`; one that is switched off,
    or that cannot be installed here (:func:`_why_not`), reports why and is not called.

    Two things follow a part's outcome. Where ``fast_attention``, ``fused_lora`` or ``fused_nf4``
    is installed, the part's counts at this point (``attention.counts``, ``lora.counts``,
    ``nf4.counts``) are stamped as ``actuator_attention_counts``, ``actuator_lora_counts`` or
    ``actuator_nf4_counts``, so the read-back counts this trainer's alone (one process may build
    several trainers), where the part reports itself active. And Liger's kernels, where the run
    has them (``training.use_liger_kernel``), are kept off what a part replaced. Liger's MLP
    kernel of the activation a fused MLP computes is switched off where ``fused_lora`` replaced
    an MLP's forward (its report's ``mlp`` above zero; ``lora.liger_switches``): SwiGLU for a SiLU
    MLP, GeGLU for a GELU one, each rebinding the forward of every decoder layer's MLP
    (liger-kernel 0.8.4 ``monkey_patch.py:1798-1813``, ``_patch_swiglu_module``; ``:1529``,
    ``_patch_geglu_module``, for Gemma 4). Liger's RMSNorm is switched off where ``fused_norm``
    reports itself active: it rebinds the forward of the final norm and of each decoder layer's
    norms (``_patch_rms_norm_module``, ``:71-109``; called at ``:314-322``, ``:778-786``,
    ``:1808-1816`` and ``:1866-1873`` for Llama, Mistral, Qwen2 and Qwen3, and in the patches of
    the families added after them). Either would replace the part's forward. On the methods whose
    arguments switch Liger on, transformers applies it when training starts (5.15.1
    ``trainer.py:1391-1392``), after this install, so they are switched off in the arguments'
    ``liger_kernel_config``. On SFT ``appliance._sft`` takes the switch out of the arguments and
    stamps the kernels the run takes (``appliance.SFT_LIGER_KERNELS``) as
    ``actuator_liger_kernel_config``; they are applied here, after every part, with those
    switched off, by the function transformers itself applies them with
    (``integrations/liger.py:28-53``), and the stamp is rewritten to what was applied, for the
    receipt. A patch takes only the switches its signature names (``:3895-3901``), so a switch
    for a kernel a family has not is passed and ignored. Where no part replaced anything, Liger's
    kernels are left as the run sets them.

    Liger's rotary kernel replaces a function of the model's module, which no part replaces, and
    stays wherever the run has it, but on a DPO trainer of :func:`_preference` (which says why a
    checkpointed layer with a fused MLP keeps it): there the regions are told it will not be there, and where ``compile_layers`` then reports itself active, the
    kernel is switched off in the arguments' ``liger_kernel_config`` too, so transformers' own
    rotary embedding runs inside each compiled layer, as the regions need. This is the
    arrangement the product already runs DPO's chunked log-probabilities in on the unsloth
    engine, with every Liger kernel off (``appliance.LIGER_KERNELS_OFF``): TRL's switch
    (``use_liger_kernel``) still selects its chunked route at construction
    (``dpo_trainer.py:812-857``), which needs none of Liger's model kernels. Where
    ``compile_layers`` stands aside for any other reason, Liger's rotary kernel stays as the run
    sets it."""
    from actuator.recipes.schema import FAST_PATH_PARTS

    if sorted(_ORDER) != sorted(FAST_PATH_PARTS):
        raise ActuatorDefect(
            f"the fast path installs {_ORDER} and the recipe's switches are {FAST_PATH_PARTS}"
        )
    reports: dict[str, dict[str, Any]] = {}
    for part in _ORDER:
        why_not = _why_not(recipe, part)
        if why_not is not None:
            reports[part] = {"active": False, "modules": 0, "why_not": why_not}
            continue
        if part == "fast_attention":
            from actuator.adapters.trl.fastpath import attention

            trainer.actuator_attention_counts = dict(attention.counts())
        elif part == "fused_lora":
            from actuator.adapters.trl.fastpath import lora

            trainer.actuator_lora_counts = dict(lora.counts())
        elif part == "fused_nf4":
            from actuator.adapters.trl.fastpath import nf4

            trainer.actuator_nf4_counts = dict(nf4.counts())
        reports[part] = _checked(part, _install_part(part, trainer, recipe, reports))
    off = {}
    if reports["fused_lora"].get("mlp", 0) > 0:
        from actuator.adapters.trl.fastpath import lora

        off.update(lora.liger_switches(trainer.model))
    if reports["fused_norm"]["active"]:
        off["rms_norm"] = False
    if (
        reports["compile_layers"]["active"]
        and _preference(trainer, reports)
        and _liger_rotary(trainer)
    ):
        off["rope"] = False
    if off and getattr(trainer.args, "use_liger_kernel", False):
        trainer.args.liger_kernel_config = {**(trainer.args.liger_kernel_config or {}), **off}
    kernels = getattr(trainer, "actuator_liger_kernel_config", None)
    if kernels is not None:
        from transformers.integrations.liger import apply_liger_kernel

        trainer.actuator_liger_kernel_config = {**kernels, **off}
        apply_liger_kernel(trainer.model, dict(trainer.actuator_liger_kernel_config))
    trainer.actuator_fast_path = {part: reports[part] for part in FAST_PATH_PARTS}
    return trainer.actuator_fast_path
