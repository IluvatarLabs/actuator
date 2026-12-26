"""The run's LoRA adapter: what it covers, what it cannot train here, and continuing a saved one."""

from __future__ import annotations

import copy
import dataclasses
import difflib
import functools
import inspect
import itertools
import logging
import re
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from actuator.adapters.loading import experts_held
from actuator.adapters.trl._appliance_data import template_source
from actuator.adapters.trl._appliance_load import _is_remote_gguf, _tokenizer
from actuator.recipes.memory import (
    _is_linear_like_module,
    all_linear,
    experts_adapted,
    freezes_moe_router,
    is_excluded_lora_target_name,
    is_shared_backbone_targets,
    resolve_shared_backbone_modules,
    check_earlier_adapter,
    refuse_other,
)
from actuator.recipes.memory.lora_targets import MLP_NAMES
from actuator.recipes.pipeline import FlowError
from actuator.recipes.schema import ApplianceRecipe

logger = logging.getLogger(__name__)
_PARAMETRIZED = r".*\.parametrizations\..*"
_OWN_SETUP = ("modules_to_save", "trainable_token_indices", "target_parameters")
_EVERY_WEIGHT = "train every weight (--full-finetuning, or a recipe without lora:)"


# --- The settings ---


def lora_kwargs(recipe: ApplianceRecipe) -> dict[str, Any]:
    """Keyword arguments for PEFT ``LoraConfig`` (or Unsloth ``get_peft_model``)."""
    lora = recipe.lora
    if lora is None:
        return {}
    return {
        "r": lora.r,
        "lora_alpha": lora.alpha,
        "lora_dropout": lora.dropout,
        "target_modules": lora.targets if isinstance(lora.targets, str) else list(lora.targets),
        **recipe.lora_args,
    }


def _lora_config(recipe: ApplianceRecipe) -> Any:
    from peft import LoraConfig

    task = "SEQ_CLS" if recipe.transform.kind == "reward" else "CAUSAL_LM"
    return LoraConfig(**lora_kwargs(recipe), task_type=task)


def lora_args_problem(recipe: ApplianceRecipe) -> str | None:
    """Validate ``lora_args`` against installed PEFT ``LoraConfig``."""
    if not recipe.lora_args or recipe.lora is None:
        return None
    from peft import LoraConfig

    known = sorted(field.name for field in dataclasses.fields(LoraConfig))
    problems = []
    for name in recipe.lora_args:
        if name not in known:
            close = " or ".join(difflib.get_close_matches(name, known, n=3))
            hint = f"; did you mean {close}?" if close else ""
            problems.append(f"lora_args.{name}: unknown LoraConfig setting{hint}")
    if problems:
        return "; ".join(problems)
    try:
        _lora_config(recipe)
    except (TypeError, ValueError) as exc:
        return f"lora_args: PEFT refuses these settings: {exc}"
    return None


# --- What it covers ---


def _expert_parameters(model: Any, targets: Any, *, packed: bool) -> set[str]:
    """The stacked expert weights ``targets`` name, which PEFT adapts as parameters."""
    from actuator.compress._gguf_contracts import is_packed_expert_param

    wanted = MLP_NAMES if targets == "all-linear" else MLP_NAMES & set(targets)
    names: set[str] = set()
    for path, module in model.named_modules():
        excluded = is_excluded_lora_target_name(path, freeze_moe_router=False)
        if path.rpartition(".")[2] != "experts" or excluded:
            continue
        own = {
            name
            for name, value in module.named_parameters(recurse=False)
            if value.ndim == 3 or (packed and is_packed_expert_param(value))
        }
        if "gate_up_proj" in own:
            found = {"gate_up_proj"} if wanted - {"down_proj"} else set()
        elif "gate_up_proj" in wanted:
            found = own & {"gate_proj", "up_proj"}
        else:
            found = own & wanted & {"gate_proj", "up_proj"}
        names |= {f"{path}.{name}" for name in found | (own & wanted & {"down_proj"})}
    return names


def _skipping_parametrized(excluded: Any) -> str:
    """``exclude_modules`` that also skips the pieces of expert stacks held in 4 bits."""
    if not excluded:
        return _PARAMETRIZED
    if not isinstance(excluded, str):
        excluded = rf"(?:^|.*\.)(?:{'|'.join(re.escape(str(name)) for name in excluded)})"
    return f"(?:{excluded})|(?:{_PARAMETRIZED})"


def _ready_for_adapter(model: Any) -> bool:
    """Teach PEFT this model's packed layers; whether its experts are held in 4 bits."""
    if hasattr(model, "_actuator_gguf_manifest"):
        from actuator.adapters.trl.fastpath.gguf_packed import register_peft_gguf_dispatch

        register_peft_gguf_dispatch()
    parametrized = any(getattr(module, "parametrizations", None) for module in model.modules())
    return parametrized and experts_held(model)[0] > 0


def peft_config_for(recipe: ApplianceRecipe, model: Any) -> Any:
    """Build PEFT ``LoraConfig`` for ``recipe`` on the loaded ``model``."""
    lora = recipe.lora
    if lora is None or recipe.trainer_settings.engine == "unsloth":
        return None
    config = _lora_config(recipe)
    if _ready_for_adapter(model):
        config.exclude_modules = _skipping_parametrized(config.exclude_modules)
    if is_shared_backbone_targets(lora.targets):
        found = resolve_shared_backbone_modules(model, exclude_modules=config.exclude_modules)
        if not found:
            raise FlowError(
                f"shared-backbone matched zero modules on {recipe.model}. Nothing was trained."
            )
        config.target_modules = sorted(found)
    elif lora.targets == "all-linear":
        from peft.tuners.tuners_utils import _maybe_include_all_linear_layers

        every = set(_maybe_include_all_linear_layers(copy.copy(config), model).target_modules or ())
        if hasattr(model, "_actuator_gguf_manifest"):
            head = model.get_output_embeddings()
            every |= {
                n
                for n, m in model.named_modules()
                if n
                and m is not head
                and n.rpartition(".")[2] != "lm_head"
                and _is_linear_like_module(m)
            }
        built = " ".join(model.config.architectures or ())
        config.target_modules = all_linear(
            every, model.config.model_type, built, exclude_moe_router=freezes_moe_router(recipe)
        )
    else:
        gemma = sys.modules.get("transformers.models.gemma4.modeling_gemma4")
        wrap = getattr(gemma, "Gemma4ClippableLinear", None)
        if wrap is not None:
            from peft.tuners.tuners_utils import check_target_module_exists

            named = [
                (n, m)
                for n, m in model.named_modules()
                if n and check_target_module_exists(config, n)
            ]
            if any(isinstance(m, wrap) for _, m in named):
                config.target_modules = {
                    f"{n}.linear" if isinstance(m, wrap) else n for n, m in named
                }
    if experts_adapted(lora.targets, lora.dropout, recipe.lora_args):
        found = _expert_parameters(model, lora.targets, packed=not recipe.trainer_settings.use_vllm)
        config.target_parameters = sorted(found) or None
        if found:
            _adapt_packed_experts()
    if recipe.vocab_adapt is not None:
        config.modules_to_save = list(
            dict.fromkeys([*(config.modules_to_save or ()), *_layer_names(model)])
        )
        config.trainable_token_indices = None
    return config


@functools.cache
def _adapt_packed_experts() -> None:
    """Let PEFT adapt expert stacks held packed (MXFP4, GGUF), whose kernels add the LoRA."""
    import torch
    from peft.tuners.lora.layer import ParamWrapper

    from actuator.compress import _gguf_contracts as contracts

    own = "_move_adapter_to_device_of_base_layer"
    plain = {
        name: getattr(ParamWrapper, name)
        for name in ("get_param", "forward", "merge", "unmerge", own)
    }

    def packed_of(self: Any) -> Any:
        held = plain["get_param"](self)
        return held if contracts.is_packed_expert_param(held) else None

    def get_param(self: Any) -> Any:
        packed = packed_of(self)
        if packed is None:
            return plain["get_param"](self)
        return types.SimpleNamespace(
            shape=contracts.packed_expert_logical_shape(packed),
            dtype=contracts.packed_expert_compute_dtype(packed, torch.bfloat16),
            device=packed.device,
        )

    def forward(self: Any, x: Any, *args: Any, **kw: Any) -> Any:
        if packed_of(self) is None:
            return plain["forward"](self, x, *args, **kw)
        from actuator.adapters.trl.fastpath.experts import forward_with_lora_slot

        kw.pop("adapter_names", None)
        active = [name for name in self.active_adapters if name in self.lora_A]
        if len(active) > 1:
            raise ValueError("a packed expert stack takes one active adapter")
        chosen = active[0] if active and not self.disable_adapters else None
        return forward_with_lora_slot(self, chosen, x, *args, **kw)

    def merge(self: Any, safe_merge: bool = False, adapter_names: Any = None) -> None:
        packed = packed_of(self)
        if packed is not None:
            vars(self)["packed_stack"] = packed
            full = torch.nn.Parameter(packed.dequantize(), requires_grad=False)
            setattr(self.get_base_layer(), self.parameter_name, full)
        plain["merge"](self, safe_merge=safe_merge, adapter_names=adapter_names)

    def unmerge(self: Any) -> None:
        packed = vars(self).pop("packed_stack", None)
        if packed is None:
            return plain["unmerge"](self)
        setattr(self.get_base_layer(), self.parameter_name, packed)
        return self.merged_adapters.clear()

    def move(self: Any, adapter_name: str, device: Any = None) -> None:
        packed = packed_of(self)
        if packed is None:
            return plain[own](self, adapter_name, device)
        target = packed.device
        if target.type == "meta":  # a stack streamed from the computer's memory
            target = getattr(self.get_base_layer(), "target_device", None)
        dtype = contracts.packed_expert_compute_dtype(packed, torch.bfloat16)
        dtype = torch.float32 if dtype == torch.float16 else dtype
        for held in (self.lora_A, self.lora_B):
            if adapter_name in held and not any(p.is_meta for p in held.parameters()):
                held[adapter_name].to(device=target, dtype=dtype)
        return None

    for name, taught in zip(plain, (get_param, forward, merge, unmerge, move), strict=True):
        setattr(ParamWrapper, name, taught)


# --- Embedding layers and new tokens ---


def _embeddings(model: Any) -> list[Any]:
    layers = (model.get_input_embeddings(), model.get_output_embeddings())
    return [layer for layer in layers if layer is not None]


def _layer_names(model: Any) -> list[str]:
    names = {id(module): name for name, module in model.named_modules()}
    return [names[id(layer)].rpartition(".")[2] for layer in _embeddings(model)]


def names_embeddings(model: Any, recipe: ApplianceRecipe) -> bool:
    """Whether the recipe's adapter configuration explicitly trains embedding layers."""
    from peft.tuners.tuners_utils import check_target_module_exists

    if recipe.vocab_adapt is not None or any(name in recipe.lora_args for name in _OWN_SETUP):
        return True
    if is_shared_backbone_targets(recipe.lora.targets):
        return False
    config = _lora_config(recipe)
    layers = {id(layer) for layer in _embeddings(model)}
    return any(
        id(module) in layers and check_target_module_exists(config, name)
        for name, module in model.named_modules()
    )


def template_tokens(recipe: ApplianceRecipe, *, read_hub: bool = True) -> tuple[list[str], int]:
    """The tokens ``training.chat_template`` adds, and the embedding rows the model then has."""
    from transformers import AutoTokenizer
    from trl import clone_chat_template

    source = template_source(recipe, read_hub=read_hub)
    if source is None:
        return [], 0
    vocab = _tokenizer(recipe, images=False, read_hub=read_hub).get_vocab()
    other = AutoTokenizer.from_pretrained(source, local_files_only=not read_hub)
    new = [t.content for t in other.added_tokens_decoder.values() if t.content not in vocab]
    rows = len(vocab) + len(new)
    block = inspect.signature(clone_chat_template).parameters["resize_to_multiple_of"].default
    return new, -(-rows // block) * block if block else rows


def template_tokens_problem(
    recipe: ApplianceRecipe, model: Any = None, *, read_hub: bool = True
) -> str | None:
    """Refuse new template tokens on LoRA runs unless embeddings are trained."""
    s = recipe.trainer_settings
    if recipe.lora is None or s.chat_template is None:
        return None
    if any(name in recipe.lora_args for name in _OWN_SETUP):
        return None
    if model is not None and names_embeddings(model, recipe):
        return None
    if model is None and recipe.lora.targets not in ("all-linear", "shared-backbone"):
        return None  # the loaded model tells whether these targets reach its embeddings
    try:
        new, _ = template_tokens(recipe, read_hub=read_hub)
    except OSError:
        if read_hub and not _is_remote_gguf(recipe):
            raise
        return None
    if not new:
        return None
    layers = ["embed_tokens"] if recipe.transform.kind == "reward" else ["embed_tokens", "lm_head"]
    layers = layers if model is None else _layer_names(model)
    whole = recipe.quantization is None and s.engine != "unsloth"
    return (
        f"training.chat_template adds {len(new)} token(s) ({new[0]!r}); train embeddings via "
        f"lora_args.modules_to_save: [{', '.join(layers)}],"
        f"{f' {_EVERY_WEIGHT},' if whole else ''} or use chat model."
    )


def refuse_new_tokens(recipe: ApplianceRecipe, model: Any) -> None:
    problem = template_tokens_problem(recipe, model)
    if problem:
        raise FlowError(f"{problem} Nothing was trained.")


def embedding_layers_problem(recipe: ApplianceRecipe, trainer: Any) -> str | None:
    """Why this trainer cannot train the embedding layers the way the adapter wraps them."""
    from peft.tuners.tuners_utils import BaseTunerLayer
    from peft.utils import (
        AuxiliaryTrainingWrapper,
        ModulesToSaveWrapper,
        TrainableTokensWrapper,
    )
    from transformers.integrations import is_fsdp_enabled

    model = trainer.model.get_base_model()
    wraps: list[list[Any]] = []
    under: list[Any] = []
    for layer in _embeddings(model):
        found = []
        while isinstance(layer, (BaseTunerLayer, AuxiliaryTrainingWrapper)):
            found.append(layer)
            layer = (
                layer.original_module
                if isinstance(layer, AuxiliaryTrainingWrapper)
                else layer.base_layer
            )
        wraps.append(found)
        under.append(layer)
    if not any(wraps):
        return None
    if under[0] is not under[-1] and under[0].weight is under[-1].weight:
        s = recipe.trainer_settings
        names = _layer_names(model)
        shared = f"{' and '.join(names)} share one weight, and"
        split = is_fsdp_enabled()
        served = s.engine != "unsloth" and s.use_vllm

        def trained(found: list[Any]) -> set[int]:
            parts = [getattr(wrap, "token_adapter", wrap) for wrap in found]
            return {id(getattr(part, "tied_adapter", None) or part) for part in parts}

        copies = any(isinstance(w, ModulesToSaveWrapper) for w in itertools.chain(*wraps))
        if not copies and trained(wraps[0]) != trained(wraps[1]):
            both = f"train both via lora_args.modules_to_save: [{', '.join(names)}]"
            way = _EVERY_WEIGHT if split or served else both
            return f"lora: {shared} adapter does not train both alike; leave both out or {way}."
        first, last = _embeddings(model)
        refused = {"FSDP2": "train on 1 GPU"} if split else {}
        if served and first.weight is not last.weight:
            refused["vLLM"] = "switch use_vllm off"
        if refused:
            return (
                f"lora_args: {shared} {' and '.join(refused)} cannot hold two weights. Use untied "
                f"model, {_EVERY_WEIGHT}, or {' and '.join(refused.values())}."
            )
    out = wraps[1] if len(wraps) > 1 else []
    args = trainer.args
    code = getattr(getattr(model.forward, "__func__", model.forward), "__code__", None)
    fused = code is not None and "fused_lm_head" in code.co_varnames
    fused = fused or args.use_liger_kernel or getattr(args, "cast_lm_head_to_fp32", False)
    reads_head = recipe.trainer_settings.engine != "unsloth" and fused
    rows = any(isinstance(wrap, TrainableTokensWrapper) for wrap in out)
    if any(isinstance(w, TrainableTokensWrapper) for found in wraps for w in found[:-1]):
        why = "runs over no layer the adapter trains another way"
    elif rows and (reads_head or getattr(under[-1], "bias", None) is not None):
        why = "leaves out the output layer's bias"
    else:
        return None
    return (
        f"lora_args.trainable_token_indices: PEFT's token-row layer {why}; remove it and use "
        f"lora_args.modules_to_save: [{', '.join(_layer_names(model))}]."
    )


# --- Continuing a saved adapter ---


class AdapterReference:
    """The run's own model answering as it did when it started, through a frozen adapter."""

    def __init__(self, model: Any) -> None:
        self.model = model

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        import torch

        peft_model = getattr(self.model, "module", self.model)
        training = peft_model.active_adapter
        peft_model.set_adapter("reference")
        try:
            with torch.no_grad():
                return self.model(*args, **kwargs)
        finally:
            peft_model.set_adapter(training)

    def modules(self) -> Iterator[Any]:
        return self.model.modules()

    def eval(self) -> AdapterReference:
        self.model.eval()
        return self

    def __getattr__(self, name: str) -> Any:
        return getattr(self.model, name)


def load_init_adapter(
    model: Any, recipe: ApplianceRecipe, *, reference: bool = False
) -> tuple[Any, dict[str, Any]]:
    """Continue ``transform.init_adapter_path`` on ``model``; return the PEFT model and a record."""
    from peft import LoraConfig, PeftModel

    packed = _ready_for_adapter(model)
    path = str(Path(recipe.transform.init_adapter_path).expanduser().resolve())
    held_in = (
        "gguf_packed"
        if hasattr(model, "_actuator_gguf_manifest")
        else (
            "nf4" if getattr(model, "is_loaded_in_4bit", False) else recipe.quantization or "none"
        )
    )
    wrong = check_earlier_adapter(recipe, held_in=held_in)
    config = LoraConfig.from_pretrained(path)
    if config.target_parameters:
        _adapt_packed_experts()
    due = None
    if is_shared_backbone_targets(recipe.lora.targets):
        due = set(peft_config_for(recipe, model).target_modules)
    if packed:
        config.exclude_modules = _skipping_parametrized(config.exclude_modules)
    peft_model = PeftModel.from_pretrained(model, path, is_trainable=True, config=config)
    taken = {*peft_model.base_model.targeted_module_names}
    if due is not None and taken != due:
        differs = ("target_modules", sorted(due - taken)[:5], sorted(taken - due)[:5])
        wrong += refuse_other(recipe, differs)
    if wrong:
        logger.warning("Continuing init_adapter_path=%s (%d mismatch).", path, len(wrong))
    if reference:
        peft_model.load_adapter(path, adapter_name="reference", is_trainable=False)
        peft_model.set_adapter("default")
    return peft_model, {
        "init_adapter_path": path,
        "envelope_overridden": bool(wrong),
        "envelope_mismatches": wrong,
        "reference_adapter_attached": reference,
        "ref_adapter_name": "reference" if reference else None,
    }
