"""Actuator's own engine (``training.engine: actuator``): the fast path, installed on a TRL trainer.

The engine trains as the TRL engine does (transformers loads the model, PEFT holds the adapter, the
method's TRL trainer trains it) with these parts added, each a switch of ``engine_args`` that is on
unless the recipe switches it off (``engine_args: {fused_lora: false}``):

- ``fused_lora`` (:mod:`.lora`): one hand-written forward and backward for the LoRA MLP and for each
  LoRA attention projection;
- ``fast_attention`` (:mod:`.attention`): Actuator's attention function, registered with
  transformers' ``AttentionInterface`` and loaded as the model's ``attn_implementation`` for the
  families it is built for (:func:`attention_implementation`);
- ``fast_qsa`` (:mod:`.qwen4_qsa`): exact, memory-bounded chunked QSA indexer and indexed sparse
  attention for models exposing QSA sparse-attention modules (gracefully inactive on non-QSA
  architectures);
- ``fused_nf4`` (:mod:`.nf4`, :mod:`.mxfp4`): a 4-bit base weight decoded in one kernel launch
  (into a reused buffer outside a compiled region, into a new tensor inside one); and a
  mixture-of-experts block whose expert stacks a checkpoint stored in MXFP4 keeps packed
  (:func:`packs_experts`) computed by a grouped product that decodes them inside its main loop;
- ``fused_norm`` (:mod:`.norm`): the engine's own RMSNorm in training mode, on every RMSNorm
  module it finds by its traits (``norm.install``), in place of Liger's (:func:`install`) or
  transformers' own;
- ``fused_loss`` (:mod:`.loss`): the engine's own loss for SFT, the output head and the
  cross-entropy computed chunk by chunk with the hidden states' gradient in the forward, and the
  same kernel's per-token log-probabilities for DPO;
- ``compile_layers`` (:mod:`.compile`): one compiled region per decoder layer, checkpointed by the
  engine's own offloaded checkpoint (:mod:`.checkpoint`);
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
import math
import os
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorDefect

_HERE = Path(__file__).resolve().parent

__all__ = [
    "attention_implementation",
    "attention_model_problem",
    "install",
    "lean_step_arguments",
    "packs_experts",
    "patch_chunked_moe_mlp",
    "unpatch_chunked_moe_mlp",
]
if (_HERE / "sparse_attn.py").is_file():
    __all__.extend(("OpenDBSAConfig", "disable_open_dbsa", "enable_open_dbsa"))
if (_HERE / "qwen4_qsa.py").is_file():
    __all__.extend(
        (
            "chunked_qsa_indexer_forward",
            "patch_qwen4_qsa_fastpath",
            "qsa_sparse_attention",
            "unpatch_qwen4_qsa_fastpath",
        )
    )
if (_HERE / "ste_qat.py").is_file():
    __all__.extend(
        (
            "STE_QAT_SCHEMES",
            "STEFakeQuantLinear",
            "convert_ste_qat",
            "prepare_ste_qat",
            "toggle_ste_qat",
        )
    )
if (_HERE / "actgra.py").is_file():
    __all__.extend(
        (
            "ActGRAConfig",
            "ActGRAOptimizer",
            "RoundingRemainder",
            "make_actgra_trainer_class",
            "prepare_actgra_model",
            "uninstall_actgra",
            "unwrap_actgra_optimizer",
        )
    )
__all__.sort()

_ORDER = (
    "fused_lora",
    "fused_nf4",
    "fast_attention",
    "fast_qsa",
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
there (:func:`_liger_rotary`), since no region compiles beside it, and on an SFT or a DPO
trainer it is told the kernel will not be, since :func:`install` then takes it off wherever the
regions install (:func:`_preference`)."""

REPORT_KEYS = ("active", "modules", "why_not")
"""The keys every part's report carries."""

FSDP2_ACTIVE_PARTS = frozenset(
    {"fused_lora", "fused_loss", "fused_norm", "fast_attention", "fast_qsa", "lean_step"}
)
"""Per-module fastpath parts that remain active under FSDP2 sharding.

Whole-layer wrappers (``compile_layers`` and its reentrant offloaded checkpoint) and packed
buffers (``fused_nf4``) stand aside under FSDP2 while per-module parts stay active."""


def _needs_preservation_logits(recipe: Any) -> bool:
    """Whether ML-native preservation KL control requires full-vocabulary logits from forward().

    When ``control.preserve.fused`` is true (default), :mod:`.loss` computes chunked logitless
    ``CE + beta * KL`` directly from policy and reference hidden states, so ``fused_loss`` stays
    active. Only when preservation KL is active and ``control.preserve.fused`` is explicitly false
    does ``fused_loss`` stand aside for the eager full-logits path.
    """
    if not hasattr(recipe, "control_config"):
        return False
    ctrl = recipe.control_config()
    if not ctrl.enabled or ctrl.preserve is None:
        return False
    kl_active = ctrl.preserve.kl_coef > 0.0 or ctrl.adaptive_kl is not None
    return (kl_active and not bool(getattr(ctrl.preserve, "fused", True))) or bool(
        getattr(ctrl.preserve, "project_conflicts", False)
    )


def _uses_agem_projection(recipe: Any) -> bool:
    """Whether A-GEM orthogonal gradient projection requires two backward passes per microbatch."""
    if not hasattr(recipe, "control_config"):
        return False
    ctrl = recipe.control_config()
    return bool(ctrl.enabled and ctrl.preserve is not None and ctrl.preserve.project_conflicts)


def _uses_graft_routing(recipe: Any) -> bool:
    """Whether GRAFT gradient routing wraps decoder MLPs and runs split-moment backward."""
    settings = getattr(recipe, "trainer_settings", None)
    return bool(settings is not None and getattr(settings, "route_flagged", None))


def _hub_kernels_active(model: Any) -> bool:
    """Whether ``model`` (unwrapping PEFT) currently has transformers Hub kernels active."""
    if model is None:
        return False
    get_base = getattr(model, "get_base_model", None)
    base = get_base() if callable(get_base) else model
    return bool(getattr(base, "use_kernels", False) or getattr(model, "use_kernels", False))


def _is_packed_gguf(recipe: Any, model: Any = None) -> bool:
    """Whether ``recipe`` / ``model`` uses packed GGUF linear weights."""
    from actuator.recipes.schema import is_gguf_source

    settings = getattr(recipe, "trainer_settings", None)
    if getattr(settings, "gguf_packed", "auto") is False:
        return False
    if is_gguf_source(getattr(recipe, "model", None), getattr(recipe, "gguf_file", None)):
        return True
    if model is not None:
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        if getattr(base, "_actuator_gguf_manifest", None) is not None:
            return True
    return False


def _is_streamed(recipe: Any, model: Any = None) -> bool:
    """Whether 3-tier layer streaming is active on ``recipe`` or ``model``."""
    from actuator.recipes.schema import offload_layers_active

    settings = getattr(recipe, "trainer_settings", None)
    if offload_layers_active(getattr(settings, "offload_layers", None)):
        return True
    if model is not None:
        try:
            from actuator.adapters.trl.fastpath.layer_stream import is_layer_streamed

            if is_layer_streamed(model):
                return True
        except ImportError:
            pass
    return False


_TREE_ATTN_IMPLEMENTATIONS: frozenset[str] = frozenset({"tree_fa3"})
_HUB_FLASH_ATTN_PREFIXES: tuple[str, ...] = (
    "kernels-community/flash-attn",
    "kernels-community/aiter-flash-attn",
)


def _is_hub_flash_attn(loaded_attn: str | None) -> bool:
    return bool(loaded_attn and loaded_attn.startswith(_HUB_FLASH_ATTN_PREFIXES))


def _loaded_attn_implementation(model: Any) -> str | None:
    if model is None:
        return None
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    config = getattr(base, "config", None)
    loaded = getattr(config, "_attn_implementation", None)
    return str(loaded) if loaded is not None else None


def _why_not(recipe: Any, part: str, *, model: Any = None) -> str | None:
    """Why ``part`` is not installed for ``recipe`` in this process, or ``None``.

    - Switched off in ``engine_args``;
    - ``fused_loss`` disabled when preservation KL anchor computes logits;
    - Under FSDP1 / DeepSpeed: all parts stand aside;
    - Under FSDP2: per-module parts (:data:`FSDP2_ACTIVE_PARTS`) stay active, disabling only
      whole-layer / shard-conflicting parts (``compile_layers``, ``fused_nf4``);
    - For ``fast_attention``: checks CUDA availability (allowing Turing / compute capability 7.5
      to fall back cleanly to PyTorch ``sdpa``) and trait-based config eligibility;
    - For ``fused_norm``: stands aside where Hugging Face Hub kernels are active on the loaded
      model (:func:`_hub_kernels_active`; or requested in ``model_args`` when called without a
      model), since transformers then puts the Hub's norm kernel on every RMSNorm (marked
      ``use_kernel_forward_from_hub``) at each switch between training and evaluation (5.26.0
      ``modeling_utils.py:4839-4854``, ``:5092-5099``; ``kernels`` ``_replace_forward``), over
      this part's forward, so the receipt would name a norm that did not run. No other part
      replaces the forward of a module transformers 5.26.0 marks for Hub kernels (norms, gated
      and zero-centred norms, rotary embeddings, activations, Mamba and convolution scans,
      Qwen3.5's gated delta net, MoE routers, and models' own layers outside text decoders).
      Otherwise checks CUDA + Triton availability (module traits decide per-norm)."""
    from actuator.adapters.trl.appliance import launch_engine

    if not recipe.engine_args.get(part, True):
        return f"switched off (engine_args.{part}: false)"
    if part == "fused_loss" and _needs_preservation_logits(recipe):
        if _uses_agem_projection(recipe):
            return "disabled while A-GEM gradient conflict projection computes separable task/retain losses"
        return (
            "disabled while preservation KL anchor computes eager logits "
            "(control.preserve.fused: false)"
        )
    if part in ("compile_layers", "fused_lora") and _uses_agem_projection(recipe):
        return "disabled while A-GEM gradient conflict projection runs two backward passes"
    if part in ("compile_layers", "fused_lora", "fused_loss") and _uses_graft_routing(recipe):
        return "disabled while GRAFT gradient routing wraps MLPs with split-moment backward"
    if part == "compile_layers" and _is_streamed(recipe, model):
        return "disabled while training.offload_layers streams decoder layers across memory tiers"
    from actuator.adapters.trl.vllm_placement import is_sequential_vllm

    if part == "compile_layers" and is_sequential_vllm(
        getattr(getattr(recipe, "trainer_settings", None), "vllm_mode", None),
        use_vllm=getattr(getattr(recipe, "trainer_settings", None), "use_vllm", False),
    ):
        return "disabled while training.vllm_mode: sequential offloads policy weights between CPU and GPU"
    if part == "fused_lora" and _is_packed_gguf(recipe, model):
        return "disabled on packed GGUF base linears (ActuatorGGUFLinear runs Triton packed kernels)"
    if part == "fused_nf4" and _is_packed_gguf(recipe, model):
        return "disabled on packed GGUF base linears (native GGUF Triton kernels own dequant/GEMM)"
    if part == "compile_layers" and getattr(
        getattr(recipe, "trainer_settings", None), "moe_chunk_size", 0
    ):
        return "disabled while training.moe_chunk_size chunked MoE MLP is active"
    settings = getattr(recipe, "trainer_settings", None)
    if part == "compile_layers" and settings is not None and bool(
        getattr(settings, "cpu_offload_activations", False)
    ):
        return (
            "disabled while training.cpu_offload_activations is active "
            "(saved_tensors_hooks does not trace cleanly under torch.compile)"
        )
    if settings is not None and part in ("fused_lora", "compile_layers", "fused_nf4"):
        from actuator.recipes.optimizers import get_custom_optimizer

        custom_opt = get_custom_optimizer(getattr(settings, "optim", None))
        if custom_opt is not None and custom_opt.uses_linear_hooks:
            return f"disabled for custom linear-hook optimizer ({custom_opt.name})"
    # ``fused_loss`` stays active under QAT / FP8 training because ``_qat_prepare``,
    # ``prepare_ste_qat``, ``_fp8_training_prepare``, and ``quantize.torchao`` all keep
    # the output head (``lm_head`` / ``get_output_embeddings()``) in 16 bits.
    if part == "fused_lora" and settings is not None:
        if getattr(settings, "qat_scheme", None):
            return (
                f"disabled while training.qat_scheme ({settings.qat_scheme}) fake-quantizes "
                "base linear forwards"
            )
        if getattr(settings, "fp8_training", None):
            return (
                f"disabled while training.fp8_training ({settings.fp8_training}) runs FP8 "
                "linear forwards"
            )
    if (
        part == "compile_layers"
        and settings is not None
        and getattr(settings, "qat_scheme", None)
        and int(getattr(settings, "qat_warmup_steps", 0) or 0) > 0
    ):
        return "disabled while training.qat_warmup_steps swaps linear modules mid-training"
    if (
        part == "compile_layers"
        and settings is not None
        and getattr(settings, "fp8_training", None)
    ):
        return (
            f"disabled while training.fp8_training ({settings.fp8_training}) requires "
            "16-aligned token dimensions in torch._scaled_mm"
        )
    loaded_attn = _loaded_attn_implementation(model)
    if loaded_attn in _TREE_ATTN_IMPLEMENTATIONS:
        if part == "fast_attention":
            return (
                f"the model is loaded with TRL's prefix-trie tree attention ({loaded_attn!r}); "
                "keeping TRL's tree attention instead of Actuator's attention hook"
            )
        if part == "compile_layers":
            return (
                f"disabled while TRL's prefix-trie tree attention ({loaded_attn!r}) is active "
                "(tree attention kernels do not trace cleanly under torch.compile)"
            )
    transform_kind = getattr(getattr(recipe, "transform", None), "kind", None)
    if transform_kind == "mopd" or _is_hub_flash_attn(loaded_attn):
        if part == "fast_attention":
            if _is_hub_flash_attn(loaded_attn):
                return (
                    f"the model is loaded with Hub FlashAttention ({loaded_attn!r}); "
                    "keeping Hub FlashAttention instead of Actuator's attention hook"
                )
            return (
                "TRL's AsyncDistillationTrainer (mopd) requires Hub FlashAttention for packed "
                "rows; keeping Hub FlashAttention instead of Actuator's attention hook"
            )
        if part == "compile_layers":
            return (
                "disabled while TRL's AsyncDistillationTrainer / Hub FlashAttention packed rows "
                "are active (Hub FlashAttention kernels do not trace cleanly under torch.compile)"
            )
    sharded = launch_engine()
    if sharded == "FSDP2":
        if part not in FSDP2_ACTIVE_PARTS:
            return (
                f"not installed under FSDP2: {part} wraps whole decoder layers or packed buffers "
                f"that conflict with FSDP2 sharding (per-module fastpath parts stay active)"
            )
    elif sharded is not None:
        return (
            f"not installed: this launch shards the model across its GPUs ({sharded}), and the "
            f"fast path is installed on single-GPU, DDP, or per-module under FSDP2"
        )
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    if part == "fast_attention":
        from actuator.adapters.trl.fastpath import attention

        why_not = attention.sdpa_unavailable()
        if why_not is not None:
            return why_not
        problem = attention_model_problem(
            recipe.model,
            include_sink=True,
            gguf_file=getattr(recipe, "gguf_file", None),
            **shared,
        )
        if problem is not None:
            return (
                f"Actuator's attention function is not this model's attention: {problem}; the "
                f"model loads with transformers' own attention, as on the trl engine"
            )
    if part == "fused_norm":
        from actuator.adapters.trl.fastpath import norm

        if model is not None:
            hub_kernels = _hub_kernels_active(model)
        else:
            use_k = recipe.model_args.get("use_kernels")
            hub_kernels = bool(use_k) or (
                use_k is None and recipe.model_args.get("kernel_config") is not None
            )
        if hub_kernels:
            return (
                "Hub kernels are active on the loaded model; their norm kernel is used, which "
                "transformers puts on every norm each time the model switches between training "
                "and evaluation"
            )
        why_not = norm.unavailable()
        if why_not is not None:
            return why_not
    return None


def attention_model_problem(
    model: str,
    *,
    include_sink: bool = False,
    read_hub: bool = True,
    gguf_file: str | None = None,
    **shared: Any,
) -> str | None:
    """Trait-based check of whether ``model``'s attention takes Actuator's attention function,
    in one clause, or ``None``."""
    from transformers import AutoConfig

    from actuator.adapters.trl.fastpath import attention
    from actuator.adapters.trl.fastpath.families import family
    from actuator.recipes.schema import hub_source, is_gguf_source

    source, revision = hub_source(model)
    local_only = {"local_files_only": True} if not read_hub else {}
    try:
        if is_gguf_source(model, gguf_file):
            try:
                from actuator.adapters.trl.models.deepseek_v41 import register_deepseek_v41

                register_deepseek_v41()
            except ImportError:
                pass
            from actuator.adapters.trl.fastpath.gguf_packed import load_gguf_model_config

            # Preflight attention check never triggers multi-GB GGUF shard downloads: inspect
            # local or already-cached GGUF headers only, preserving @revision on Hub repos.
            local_src = Path(source).expanduser()
            gguf_src = str(local_src) if local_src.exists() else model
            config = load_gguf_model_config(
                gguf_src,
                gguf_file=gguf_file,
                trust_remote_code=bool(shared.get("trust_remote_code", False)),
                local_files_only=True,
            )
        else:
            config = AutoConfig.from_pretrained(source, revision=revision, **local_only, **shared)
    except (OSError, ValueError, ImportError) as exc:
        if isinstance(exc, OSError) and (
            not read_hub
            or (
                is_gguf_source(model, gguf_file)
                and gguf_file is not None
                and not Path(source).expanduser().exists()
            )
        ):
            return None
        from actuator.errors import ActuatorRefusal, _diagnosis

        found = _diagnosis(exc, f"the model {model}")
        if found is not None:
            code, msg, facts, remedies = found
            raise ActuatorRefusal(msg, code=code, facts=facts, remedies=remedies) from exc
        return f"the model's config cannot be read here ({' '.join(str(exc).split())})"
    if include_sink and family(config) in attention.SINK_MODEL_TYPES:
        return None
    return attention.config_problem(config)


def attention_implementation(recipe: Any) -> str | None:
    """The ``attn_implementation`` the actuator engine loads the model with: the name Actuator's
    attention function is registered under in transformers' ``AttentionInterface``
    (``attention.register``) when ``fast_attention`` is installed here (:func:`_why_not`) and the
    model's family takes the registered function (:func:`attention_model_problem`); else ``None``,
    transformers' own default, as on the trl engine. A
    padded or packed batch of a model the function is built for is exact either way: without the
    function, transformers' SDPA attention masks a padded batch and builds a block-diagonal mask
    from the restarting position ids of a padding-free one (transformers 5.15.1
    ``masking_utils.py:851-861``, ``:973-975``). Padding-free batching on a model it is not built
    for is not run on this engine (``appliance.padding_free_unavailable``). The Hub's
    FlashAttention kernel is never loaded on this engine."""
    if _why_not(recipe, "fast_attention") is not None:
        return None
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    if (
        attention_model_problem(
            recipe.model, gguf_file=getattr(recipe, "gguf_file", None), **shared
        )
        is not None
    ):
        return None
    from actuator.adapters.trl.fastpath import attention

    return attention.register()


def packs_experts(recipe: Any) -> bool:
    """Whether this run's model may load with its MXFP4 expert stacks kept packed: ``fused_nf4``
    is installed for ``recipe`` in this process (:func:`_why_not`), and Triton and a CUDA device
    are here for the grouped product (:mod:`.mxfp4`). The load asks it for a LoRA run in 4 bits of
    a checkpoint stored in MXFP4 on this engine (``appliance._load_model``); where it is false the
    load unpacks them as before. Once loaded packed, :mod:`.mxfp4`'s ``install`` gives every packed
    experts module a forward that computes it: the grouped product where its proof passes, the stack
    unpacked per call otherwise."""
    import importlib.util

    if _why_not(recipe, "fused_nf4") is not None or importlib.util.find_spec("triton") is None:
        return False
    import torch

    return torch.cuda.is_available()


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


def _preference(trainer: Any) -> bool:
    """Whether :func:`install` disables Liger's rotary kernel on ``trainer`` when ``compile_layers``
    installs, so each compiled decoder region includes the model's own rotary embedding (including
    packed rows). Active on SFT/distillation and DPO trainers; the regions run under the engine's
    activation checkpointing, whose replay omits the MLP down projection (:mod:`.checkpoint`).
    Where this is false, Liger's rotary kernel stays and ``compile_layers`` stands aside (e.g.
    GRPO)."""
    from trl import DPOTrainer, SFTTrainer

    return isinstance(trainer, (SFTTrainer, DPOTrainer))


def _checkpoint_skip_context(trainer: Any, recipe: Any) -> dict[str, Any]:
    """Derive safe checkpoint-skip settings and opt-out guards from ``trainer`` and ``recipe``."""
    engine_args = getattr(recipe, "engine_args", None) or {}
    skip_setting = engine_args.get("checkpoint_skip_layers", "auto")

    env_ws = 1
    try:
        env_ws = max(1, int(os.environ.get("WORLD_SIZE", "1") or "1"))
    except ValueError:
        env_ws = 1
    acc_ws = int(getattr(getattr(trainer, "accelerator", None), "num_processes", 1) or 1)
    world_size = max(1, env_ws, acc_ws)

    settings = getattr(recipe, "trainer_settings", None)
    args = getattr(trainer, "args", None)
    qat_scheme = getattr(settings, "qat_scheme", None)
    qat_warmup_steps = int(getattr(settings, "qat_warmup_steps", 0) or 0)
    if qat_scheme and qat_warmup_steps > 0:
        skip_setting = 0
    use_vllm = bool(getattr(settings, "use_vllm", False) or getattr(args, "use_vllm", False))
    vllm_mode = getattr(settings, "vllm_mode", None) or getattr(args, "vllm_mode", None)
    raw_sharing = getattr(settings, "vllm_weight_sharing", None)
    sharing_active = (
        raw_sharing is not None
        and raw_sharing is not False
        and str(raw_sharing).strip().lower() not in ("", "none", "false", "off")
    )
    shared_handle_active = False
    model = getattr(trainer, "model", None)
    if model is not None:
        try:
            from actuator.adapters.trl.vllm_shared import get_shared_vllm_handle

            shared_handle_active = get_shared_vllm_handle(model) is not None
        except Exception:  # noqa: BLE001
            shared_handle_active = False
    from actuator.adapters.trl.vllm_placement import is_colocated_vllm

    vllm_colocate = (
        is_colocated_vllm(use_vllm, vllm_mode)
        or sharing_active
        or shared_handle_active
    )
    max_seq_len = (
        getattr(settings, "max_length", None)
        or getattr(args, "max_length", None)
        or getattr(args, "max_seq_length", None)
    )
    return {
        "checkpoint_skip_layers": skip_setting,
        "world_size": world_size,
        "vllm_colocate": vllm_colocate,
        "max_seq_len": max_seq_len,
    }


def _planned_microbatches(trainer: Any) -> int | None:
    """Estimate planned training micro-batches for cold-compile break-even checks, or ``None``
    when the training length cannot be determined upfront."""
    args = getattr(trainer, "args", None)
    if args is None:
        return None
    grad_accum = max(1, int(getattr(args, "gradient_accumulation_steps", 1) or 1))
    max_steps = getattr(args, "max_steps", None)
    if isinstance(max_steps, int) and max_steps > 0:
        return max_steps * grad_accum
    dataset = getattr(trainer, "train_dataset", None)
    epochs = getattr(args, "num_train_epochs", None)
    if dataset is None or epochs is None or float(epochs) <= 0:
        return None
    try:
        num_rows = len(dataset)
    except TypeError:
        return None
    if num_rows <= 0:
        return None
    per_dev_bs = max(1, int(getattr(args, "per_device_train_batch_size", 1) or 1))
    world_size = max(
        1,
        int(getattr(getattr(trainer, "accelerator", None), "num_processes", 1) or 1),
    )
    global_micro = per_dev_bs * world_size
    micro_per_epoch = math.ceil(num_rows / global_micro)
    return max(1, int(math.ceil(micro_per_epoch * float(epochs))))


def _install_checkpoint(trainer: Any, recipe: Any) -> dict[str, Any]:
    """Install Actuator's host-offloaded activation checkpointing and adaptive ``checkpoint_skip``
    planner independently of ``compile_layers`` so OOM protection and replay skipping stay active
    even when layer compilation is disabled or skipped."""
    from actuator.adapters.trl.appliance import launch_engine

    model = trainer.model
    sharded = launch_engine()
    if sharded is not None:
        return {
            "active": False,
            "modules": 0,
            "why_not": (
                f"not installed under {sharded}: reentrant offloaded checkpointing conflicts "
                f"with sharded launches"
            ),
        }
    if _is_streamed(recipe, model):
        return {
            "active": False,
            "modules": 0,
            "why_not": "disabled while training.offload_layers owns layer streaming checkpointing",
        }
    if _uses_agem_projection(recipe):
        return {
            "active": False,
            "modules": 0,
            "why_not": "disabled while A-GEM gradient conflict projection runs two backward passes",
        }
    if _uses_graft_routing(recipe):
        return {
            "active": False,
            "modules": 0,
            "why_not": "disabled while GRAFT gradient routing wraps MLPs with split-moment backward",
        }
    settings = getattr(recipe, "trainer_settings", None)
    if settings is not None:
        from actuator.recipes.optimizers import get_custom_optimizer

        custom_opt = get_custom_optimizer(getattr(settings, "optim", None))
        if custom_opt is not None and custom_opt.uses_linear_hooks:
            return {
                "active": False,
                "modules": 0,
                "why_not": f"disabled for custom linear-hook optimizer ({custom_opt.name})",
            }
    args = getattr(trainer, "args", None)
    if args is not None and not bool(getattr(args, "gradient_checkpointing", True)):
        return {
            "active": False,
            "modules": 0,
            "why_not": "gradient checkpointing is off",
        }

    from actuator.adapters.trl.fastpath import checkpoint
    from actuator.adapters.trl.fastpath import compile as compiling

    gc_kwargs = getattr(args, "gradient_checkpointing_kwargs", None) if args is not None else None
    cpu_offload_on = bool(settings is not None and getattr(settings, "cpu_offload_activations", False))
    if cpu_offload_on or (
        isinstance(gc_kwargs, dict)
        and ((checkpoint._TORCH_ONLY & set(gc_kwargs)) or gc_kwargs.get("use_reentrant") is False)
    ):
        prior_layers = [
            layer for layer_list in compiling._find_layer_lists(model) for layer in layer_list
        ]
        if prior_layers:
            checkpoint.unregister(prior_layers)
        return {
            "active": False,
            "modules": 0,
            "why_not": (
                "disabled while training.cpu_offload_activations owns non-reentrant activation offload"
                if cpu_offload_on
                else "non-reentrant gradient_checkpointing_kwargs are active"
            ),
        }

    layer_lists = compiling._find_layer_lists(model)
    seen: set[int] = set()
    layers: list[Any] = []
    for layer_list in layer_lists:
        for layer in layer_list:
            if id(layer) not in seen:
                seen.add(id(layer))
                layers.append(layer)
    if not layers:
        return {
            "active": False,
            "modules": 0,
            "why_not": "no decoder layer stack was found for offloaded checkpointing",
        }
    first_param = next(layers[0].parameters(), None)
    if first_param is None or first_param.device.type != "cuda":
        return {
            "active": False,
            "modules": 0,
            "why_not": "the model is not on a CUDA device",
        }
    if checkpoint.uses_kv_sharing(model) or checkpoint.uses_kv_sharing(layers):
        return {
            "active": False,
            "modules": 0,
            "why_not": "cross-layer KV sharing",
            "checkpoint_skip": {
                "kept_layers": 0,
                "total_layers": len(layers),
                "skipped_replays": 0,
                "budget_mib": 0.0,
                "why_off": "cross-layer KV sharing",
                "mode": "off",
                "dynamic_fallbacks": 0,
            },
        }

    skip_ctx = _checkpoint_skip_context(trainer, recipe)
    trainer.actuator_checkpoint_counts = dict(checkpoint.counts())
    planner = checkpoint.register(
        layers,
        model=model,
        skip_layers=skip_ctx["checkpoint_skip_layers"],
        world_size=skip_ctx["world_size"],
        vllm_colocate=skip_ctx["vllm_colocate"],
        max_seq_len=skip_ctx["max_seq_len"],
    )
    checkpoint.install(layers, model=model)
    live_skip = (
        planner.live_summary()
        if planner is not None
        else {
            "kept_layers": 0,
            "total_layers": len(layers),
            "skipped_replays": 0,
            "budget_mib": 0.0,
            "why_off": "cross-layer KV sharing",
            "mode": "off",
            "dynamic_fallbacks": 0,
        }
    )
    return {
        "active": True,
        "modules": len(layers),
        "why_not": None,
        "checkpoint_skip": live_skip,
    }


def _install_part(
    part: str,
    trainer: Any,
    reports: dict[str, dict[str, Any]],
    recipe: Any = None,
    *,
    checkpoint_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One part's own ``install`` on the trainer's model (the PEFT model once TRL has applied the
    adapter, or the base model of a full-weight run), or on the trainer for ``lean_step`` and
    ``fused_loss``. ``fast_attention`` is given the trainer's arguments, from which it reads the
    precision the run computes in. ``compile_layers`` is also told what of the run can leave
    nothing for it to compile: whether the trainer's collator joins every batch into one row
    (TRL 1.14.2's ``DataCollatorForLanguageModeling`` with ``padding_free``, the one TRL collator
    that has the flag, ``trl/trainer/sft_trainer.py:472``, ``:496-516``), whether such rows reach
    the layers with the examples' lengths (``fast_attention``'s report in ``reports``: active, with
    no ``varlen_why_not``), and whether Liger's rotary embedding will be in every decoder layer
    (:func:`_liger_rotary`; never on a trainer of :func:`_preference`, whose rotary kernel
    :func:`install` takes off wherever the regions install). ``reports`` holds the reports of the
    parts installed before this one."""
    model = trainer.model
    if part == "fused_lora":
        from actuator.adapters.trl.fastpath import lora

        return lora.install(model)
    if part == "fused_nf4":
        from actuator.adapters.trl.fastpath import mxfp4, nf4

        report = nf4.install(model)
        experts = mxfp4.install(model)
        if experts["active"] or experts["dense"]:
            report = {
                **report,
                "active": True,
                "modules": report["modules"] + experts["modules"] + experts["dense"],
                "why_not": None,
                "packed_experts": experts,
            }
        return report
    if part == "fast_attention":
        from actuator.adapters.trl.fastpath import attention

        return attention.install(model, trainer.args)
    if part == "fast_qsa":
        try:
            from actuator.adapters.trl.fastpath import qwen4_qsa
        except ImportError:
            return {
                "active": False,
                "modules": 0,
                "why_not": "fast_qsa module is not present in this installation",
            }

        engine_args = getattr(recipe, "engine_args", None) or {}
        raw_chunk = engine_args.get("qsa_attn_q_chunk", "auto")
        if raw_chunk is False or raw_chunk == 0 or raw_chunk is None:
            eff_attn_q_chunk: Any = None
        elif isinstance(raw_chunk, str) and raw_chunk.strip().lower() == "auto":
            eff_attn_q_chunk = "auto"
        else:
            eff_attn_q_chunk = int(raw_chunk)
        return qwen4_qsa.patch_qwen4_qsa_fastpath(model, attn_q_chunk=eff_attn_q_chunk)
    if part == "fused_norm":
        from actuator.adapters.trl.fastpath import norm

        return norm.install(model)
    if part == "compile_layers":
        if reports.get("fast_qsa", {}).get("active"):
            return {
                "active": False,
                "modules": 0,
                "why_not": "disabled while fast_qsa Triton sparse attention is active",
            }
        from actuator.adapters.trl.fastpath import compile as compiling

        attending = reports["fast_attention"]
        live_skip = (
            checkpoint_report.get("checkpoint_skip")
            if isinstance(checkpoint_report, dict)
            else None
        )
        compile_context = {
            "fused_lora": bool(reports.get("fused_lora", {}).get("active")),
            "fused_nf4": bool(reports.get("fused_nf4", {}).get("active")),
            "fast_attention": bool(attending.get("active")),
            "fused_norm": bool(reports.get("fused_norm", {}).get("active")),
        }
        engine_args = getattr(recipe, "engine_args", None) or {}
        force_compile = engine_args.get("compile_layers") is True
        return compiling.install(
            model,
            packed_rows=bool(getattr(trainer.data_collator, "padding_free", False)),
            packed_lengths=attending["active"] and attending.get("varlen_why_not") is None,
            liger_rotary=_liger_rotary(trainer) and not _preference(trainer),
            checkpoint_skip=live_skip,
            compile_context=compile_context,
            planned_microbatches=_planned_microbatches(trainer),
            force_compile=force_compile,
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
    ``actuator_fast_path``, keyed in ``FAST_PATH_PARTS``' order (plus ``"checkpoint"`` for
    decoupled host-offloaded activation checkpointing), for the receipt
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
    stays wherever the run has it, but on a trainer of :func:`_preference`: there the regions are
    told it will not be
    there, and where ``compile_layers`` then reports itself active, the kernel is switched off
    with the others above (in the arguments' ``liger_kernel_config``, and on SFT in the kernels
    applied here), so transformers' own rotary embedding runs inside each compiled layer, as the
    regions need. On DPO this is the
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
    ckpt_report: dict[str, Any] | None = None
    for part in _ORDER:
        if part == "compile_layers" and ckpt_report is None:
            ckpt_report = _checked("checkpoint", _install_checkpoint(trainer, recipe))
        why_not = _why_not(recipe, part, model=trainer.model)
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
        reports[part] = _checked(
            part,
            _install_part(part, trainer, reports, recipe, checkpoint_report=ckpt_report),
        )
    if ckpt_report is None:
        ckpt_report = _checked("checkpoint", _install_checkpoint(trainer, recipe))
    off = {}
    if reports["fused_lora"].get("mlp", 0) > 0:
        from actuator.adapters.trl.fastpath import lora

        off.update(lora.liger_switches(trainer.model))
    if reports["fused_norm"]["active"]:
        off["rms_norm"] = False
    if (
        reports["compile_layers"]["active"]
        and _preference(trainer)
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
    trainer.actuator_fast_path = {
        **{part: reports[part] for part in FAST_PATH_PARTS},
        "checkpoint": ckpt_report,
    }
    return trainer.actuator_fast_path


def __getattr__(name: str) -> Any:
    """Lazy exports for opt-in sparse attention utilities without eager ML imports."""
    if name in ("OpenDBSAConfig", "enable_open_dbsa", "disable_open_dbsa"):
        try:
            from actuator.adapters.trl.fastpath import sparse_attn
        except ImportError as exc:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

        return getattr(sparse_attn, name)
    if name in (
        "chunked_qsa_indexer_forward",
        "patch_qwen4_qsa_fastpath",
        "qsa_sparse_attention",
        "unpatch_qwen4_qsa_fastpath",
    ):
        try:
            from actuator.adapters.trl.fastpath import qwen4_qsa
        except ImportError as exc:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

        return getattr(qwen4_qsa, name)
    if name in ("patch_chunked_moe_mlp", "unpatch_chunked_moe_mlp"):
        from actuator.adapters.trl.fastpath import moe

        return getattr(moe, name)
    if name in (
        "STE_QAT_SCHEMES",
        "STEFakeQuantLinear",
        "convert_ste_qat",
        "prepare_ste_qat",
        "toggle_ste_qat",
    ):
        from actuator.adapters.trl.fastpath import ste_qat

        return getattr(ste_qat, name)
    if name in (
        "ActGRAConfig",
        "ActGRAOptimizer",
        "RoundingRemainder",
        "make_actgra_trainer_class",
        "prepare_actgra_model",
        "uninstall_actgra",
        "unwrap_actgra_optimizer",
    ):
        from actuator.adapters.trl.fastpath import actgra

        return getattr(actgra, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
