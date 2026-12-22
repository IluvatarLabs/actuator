"""PEFT/LoRA config resolution, embedding/template validation, init-adapter continuation, and packed 3D MoE ParamWrapper."""

from __future__ import annotations

import copy
import dataclasses
import difflib
import inspect
import itertools
import logging
import re
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorDefect, ActuatorRefusal, install_command
from actuator.recipes.memory import (
    _is_linear_like_module,
    _matches_exclude_modules,
    is_shared_backbone_targets,
    resolve_shared_backbone_modules,
    validate_init_adapter_envelope,
)
from actuator.recipes.schema import ApplianceRecipe, hub_source

logger = logging.getLogger(__name__)

_LORA_OWNED = {
    "r": "lora.r",
    "lora_alpha": "lora.alpha",
    "lora_dropout": "lora.dropout",
    "target_modules": "lora.targets",
    "task_type": "transform.kind (the method decides what the adapter's model predicts)",
}
PARAMETRIZED = r".*\.parametrizations\..*"
_OWN_SETUP = ("modules_to_save", "trainable_token_indices", "target_parameters")
_EVERY_WEIGHT = "train every weight (--full-finetuning, or a recipe without lora:)"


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
    try:
        from peft import LoraConfig
    except ImportError:
        from actuator.recipes.pipeline import FlowError

        raise FlowError(
            "lora: training an adapter needs PEFT, which is not installed; it comes with "
            f"the trl extra: {install_command('trl')}. Nothing was trained."
        ) from None
    task = "SEQ_CLS" if recipe.transform.kind == "reward" else "CAUSAL_LM"
    return LoraConfig(**lora_kwargs(recipe), task_type=task)


def lora_args_problem(recipe: ApplianceRecipe) -> str | None:
    """Validate ``lora_args`` against installed PEFT ``LoraConfig`` without loading a model."""
    if not recipe.lora_args:
        return None
    if recipe.lora is None:
        return (
            "lora_args configures a LoRA adapter, and this recipe trains none (it has no "
            "lora:). Add lora: {} to train one, or remove lora_args"
        )
    from peft import LoraConfig

    known = {field.name for field in dataclasses.fields(LoraConfig)}
    problems = []
    for key in recipe.lora_args:
        if key in _LORA_OWNED:
            problems.append(
                (
                    f"lora_args.{key}: set by {_LORA_OWNED[key]}; set it there (each setting "
                    "has one home in a recipe)"
                )
            )
        elif key not in known:
            close = difflib.get_close_matches(key, sorted(known), n=3)
            hint = f"; did you mean {' or '.join(close)}?" if close else ""
            problems.append(f"lora_args.{key}: PEFT's LoraConfig has no setting of that name{hint}")
    if problems:
        return "; ".join(problems)
    try:
        _lora_config(recipe)
    except (TypeError, ValueError) as exc:
        return f"lora_args: PEFT refuses these settings: {exc}"
    return None


def _all_linear(model: Any, config: Any, *, exclude_moe_router: bool = False) -> set[str]:
    from peft.tuners.tuners_utils import _maybe_include_all_linear_layers

    from actuator.recipes.memory import all_linear

    every = set(_maybe_include_all_linear_layers(copy.copy(config), model).target_modules or ())
    try:
        from actuator.adapters.trl.fastpath.gguf_packed import is_gguf_linear, is_gguf_output_head
    except ImportError:
        is_gguf_linear = is_gguf_output_head = None

    if is_gguf_linear is not None:
        out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        for name, module in model.named_modules():
            if not name or module is out_emb:
                continue
            if is_gguf_output_head is not None and is_gguf_output_head(module):
                continue
            if is_gguf_linear(module) and name.rsplit(".", 1)[-1] != "lm_head":
                every.add(name)
    settings = getattr(model, "config", None)
    kind = str(getattr(settings, "model_type", "") or "")
    built = " ".join(getattr(settings, "architectures", None) or [])
    return all_linear(every, kind, built, exclude_moe_router=exclude_moe_router)


def _inner_linear(model: Any, config: Any) -> set[str] | None:
    clippable = getattr(
        sys.modules.get("transformers.models.gemma4.modeling_gemma4"), "Gemma4ClippableLinear", None
    )
    if clippable is None:
        return None
    from peft.tuners.tuners_utils import check_target_module_exists

    names = set()
    clipped = False
    for name, module in model.named_modules():
        if name and check_target_module_exists(config, name):
            if isinstance(module, clippable):
                name = f"{name}.linear"
                clipped = True
            names.add(name)
    return names if clipped else None


def _expert_parameters(model: Any, targets: Any, *, packed: bool = True) -> set[str]:
    from actuator.compress._gguf_contracts import is_packed_expert_param
    from actuator.recipes.memory import MLP_NAMES, is_excluded_lora_target_name

    if is_shared_backbone_targets(targets):
        return set()
    wanted = set(MLP_NAMES) if targets == "all-linear" else MLP_NAMES & set(targets)
    names = set()
    for path, module in model.named_modules():
        if path.rpartition(".")[2] != "experts" or is_excluded_lora_target_name(
            path, freeze_moe_router=False
        ):
            continue
        own = {
            name
            for name, value in module.named_parameters(recurse=False)
            if value.ndim == 3 or (packed and is_packed_expert_param(value))
        }
        if wanted - {"down_proj"}:
            if "gate_up_proj" in own:
                names.add(f"{path}.gate_up_proj")
            else:
                names.update(
                    f"{path}.{leaf}"
                    for leaf in ("gate_proj", "up_proj")
                    if leaf in own and wanted & {leaf, "gate_up_proj"}
                )
        if "down_proj" in wanted and "down_proj" in own:
            names.add(f"{path}.down_proj")
    return names


def names_embeddings(model: Any, recipe: ApplianceRecipe) -> bool:
    """Whether the recipe's adapter configuration explicitly trains embedding layers."""
    if getattr(recipe, "vocab_adapt", None) is not None or any(
        k in recipe.lora_args for k in _OWN_SETUP
    ):
        return True
    if recipe.lora is not None and is_shared_backbone_targets(recipe.lora.targets):
        return False
    from peft.tuners.tuners_utils import check_target_module_exists

    config = _lora_config(recipe)
    layers = (model.get_input_embeddings(), model.get_output_embeddings())
    names = [name for name, module in model.named_modules() if any(module is x for x in layers)]
    return any(check_target_module_exists(config, name) for name in names)


def _template_tokens(recipe: ApplianceRecipe, *, read_hub: bool = True) -> tuple[list[str], int]:
    from transformers import AutoTokenizer
    from trl import clone_chat_template

    from actuator.adapters.trl.appliance import _tokenizer, template_source

    source = template_source(recipe) if read_hub else template_source(recipe, read_hub=False)
    if source is None:
        return [], 0
    local_only = {"local_files_only": True} if not read_hub else {}
    vocabulary = _tokenizer(recipe, images=False, read_hub=read_hub).vocab
    new = [
        token.content
        for token in AutoTokenizer.from_pretrained(
            source, **local_only
        ).added_tokens_decoder.values()
        if token.content not in vocabulary
    ]
    rows = len(vocabulary) + len(new)
    multiple = inspect.signature(clone_chat_template).parameters["resize_to_multiple_of"].default
    return new, rows if multiple is None else -(-rows // multiple) * multiple


def _layer_names(model: Any) -> list[str]:
    names = {id(module): name for name, module in model.named_modules()}
    layers = (model.get_input_embeddings(), model.get_output_embeddings())
    return [names[id(layer)].rpartition(".")[2] for layer in layers if layer is not None]


def template_tokens_problem(
    recipe: ApplianceRecipe, model: Any = None, *, read_hub: bool = True
) -> str | None:
    """Return refusal reason when a LoRA run clones new template tokens without training embeddings."""
    if recipe.lora is None or recipe.trainer_settings.chat_template is None:
        return None
    if any(key in recipe.lora_args for key in _OWN_SETUP):
        return None
    if model is None and recipe.lora.targets not in ("all-linear", "shared-backbone"):
        return None
    if model is not None and names_embeddings(model, recipe):
        return None
    try:
        new, _ = _template_tokens(recipe, read_hub=read_hub)
    except OSError:
        from actuator.adapters.trl.appliance import _is_packed_gguf_recipe

        if not read_hub or (
            _is_packed_gguf_recipe(recipe)
            and recipe.gguf_file
            and not Path(hub_source(recipe.model)[0]).expanduser().exists()
        ):
            return None
        raise
    if not new:
        return None
    if model is not None:
        layers = f"lora_args.modules_to_save: [{', '.join(_layer_names(model))}]"
    elif recipe.transform.kind == "reward":
        layers = (
            "the input embedding layer in lora_args.modules_to_save ([embed_tokens] on most models)"
        )
    else:
        layers = (
            "the input and output embedding layers in lora_args.modules_to_save "
            "([embed_tokens, lm_head] on most models)"
        )
    settings = recipe.trainer_settings
    every = (
        f" {_EVERY_WEIGHT},"
        if (recipe.quantization is None and settings.engine != "unsloth")
        else ""
    )
    return (
        f"training.chat_template: the template of {settings.chat_template} brings "
        f"{len(new)} token{'' if len(new) == 1 else 's'} that {recipe.model} does not have "
        f"({new[0]!r}{', for one' if len(new) > 1 else ''}), and a LoRA adapter does not train "
        f"them. Train the model's embeddings whole beside the adapter, with {layers},{every} or "
        "use the chat (instruct) version of the model."
    )


def refuse_new_tokens(recipe: ApplianceRecipe, model: Any) -> None:
    """Refuse new template tokens before cloning onto ``model``."""
    problem = template_tokens_problem(recipe, model)
    if problem:
        from actuator.recipes.pipeline import FlowError

        raise FlowError(f"{problem} Nothing was trained.")


def _liger_loss(model: Any, args: Any) -> bool:
    if not args.use_liger_kernel:
        return False
    from liger_kernel.transformers.monkey_patch import MODEL_TYPE_TO_APPLY_LIGER_FN

    return (
        inspect.signature(MODEL_TYPE_TO_APPLY_LIGER_FN[model.config.model_type])
        .parameters["fused_linear_cross_entropy"]
        .default
    )


def embedding_layers_problem(recipe: ApplianceRecipe, trainer: Any) -> str | None:
    """Inspect PEFT wrappers on input/output embeddings and refuse incompatible tie/Liger/token setups."""
    from peft.tuners.tuners_utils import BaseTunerLayer
    from peft.utils import AuxiliaryTrainingWrapper, ModulesToSaveWrapper, TrainableTokensWrapper
    from transformers.integrations import is_fsdp_enabled

    from actuator.errors import OUTPUT_LAYER

    model = trainer.model.get_base_model()
    layers = [
        layer
        for layer in (model.get_input_embeddings(), model.get_output_embeddings())
        if layer is not None
    ]
    parts: list[list[Any]] = []
    under = []
    for layer in layers:
        found = []
        while isinstance(layer, (BaseTunerLayer, AuxiliaryTrainingWrapper)):
            found.append(layer)
            layer = (
                layer.original_module
                if isinstance(layer, AuxiliaryTrainingWrapper)
                else layer.base_layer
            )
        parts.append(found)
        under.append(layer)
    if not any(parts):
        return None

    def _has(found: Iterable[Any], kind: type) -> bool:
        return any(isinstance(part, kind) for part in found)

    def _adds(found: list[Any]) -> set[int]:
        rows = [getattr(part, "token_adapter", part) for part in found]
        return {id(getattr(row, "tied_adapter", None) or row) for row in rows}

    names = _layer_names(model)
    settings = recipe.trainer_settings
    args = trainer.args
    out = list(itertools.chain(*parts[1:]))
    own = settings.engine != "unsloth"
    whole = f"lora_args.modules_to_save: [{', '.join(names)}]"
    shared = " and ".join(names) + " share one weight in this model, and"
    if under[0] is not under[-1] and under[0].weight is under[-1].weight:
        fsdp = is_fsdp_enabled()
        vllm = own and settings.use_vllm
        if not _has(itertools.chain(*parts), ModulesToSaveWrapper) and _adds(parts[0]) != _adds(
            parts[1]
        ):
            return (
                f"lora: {shared} the adapter does not train both alike, so merging it would change "
                "both, and the export would not be the model that trained. Leave both out of "
                f"lora.targets and lora_args, or {_EVERY_WEIGHT if fsdp or vllm else f'train both whole with {whole}'}."
            )
        apart = vllm and layers[0].weight is not layers[1].weight
        here = [
            (who, way)
            for who, way, holds in (
                ("a run that splits the model across its GPUs (FSDP2)", "train on one GPU", fsdp),
                ("vLLM's copy of the model", "switch training.use_vllm off (--no-use-vllm)", apart),
            )
            if holds
        ]
        if here:
            who, way = (" and ".join(col) for col in zip(*here, strict=True))
            return (
                f"lora_args: {shared} {who} cannot hold two weights, so they cannot train apart here. "
                f"Use a model whose two layers do not share one, {_EVERY_WEIGHT}, or {way}."
            )
    if recipe.transform.kind == "sft" and _has(out, BaseTunerLayer) and _liger_loss(model, args):
        return OUTPUT_LAYER.format(
            beside="SFT's `use_liger_kernel`, whose loss never calls it",
            way="switch that off (`--no-use-liger-kernel`, or `training.use_liger_kernel: false` "
            "in the recipe) and choose `loss_type: nll` (`--trainer-args`, or `trainer_args`)",
        )
    base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    fwd = getattr(base_model, "forward", None)
    fwd_code = getattr(getattr(fwd, "__func__", fwd), "__code__", None)
    fwd_params = (
        fwd_code.co_varnames[: fwd_code.co_argcount + fwd_code.co_kwonlyargcount]
        if fwd_code is not None
        else ()
    )
    chunked = getattr(args, "loss_type", None) == "chunked_nll" or "fused_lm_head" in fwd_params
    takes_bias = own and (
        chunked
        or getattr(trainer, "use_liger_kernel", False)
        or getattr(args, "cast_lm_head_to_fp32", False)
    )
    has_bias = getattr(under[-1], "bias", None) is not None
    if any(_has(found[:-1], TrainableTokensWrapper) for found in parts):
        why = "runs over no layer the adapter trains another way too"
    elif _has(out, TrainableTokensWrapper) and (has_bias or takes_bias):
        why = "leaves out the output layer's bias, which the model or this run's loss takes"
    else:
        return None
    return (
        f"lora_args.trainable_token_indices: PEFT's layer for token rows, which it puts on both "
        f"layers where they share one weight, {why}. Remove it; {whole} trains whole layers instead."
    )


def _merge_exclude_modules(existing: Any, pattern: str) -> str:
    if existing is None:
        return pattern
    if isinstance(existing, str):
        return (
            pattern
            if not existing
            else (existing if pattern in existing else f"(?:{existing})|(?:{pattern})")
        )
    names = [str(item) for item in existing if str(item)]
    if not names:
        return pattern
    suffix_re = rf"(?:^|.*\.)(?:{'|'.join(re.escape(n) for n in names)})"
    return f"(?:{suffix_re})|(?:{pattern})"


def peft_config_for(recipe: ApplianceRecipe, model: Any = None) -> Any:
    """Build PEFT ``LoraConfig`` for ``recipe`` (and loaded ``model`` when given)."""
    if recipe.trainer_settings.engine == "unsloth":
        if recipe.transform.init_adapter_path is not None:
            raise ActuatorRefusal(
                "transform.init_adapter_path is not supported on training.engine: unsloth; "
                "use training.engine: actuator or trl.",
                code="compat_conflict",
            )
        if recipe.lora is not None and is_shared_backbone_targets(recipe.lora.targets):
            raise ActuatorRefusal(
                "lora.targets: 'shared-backbone' is not supported on training.engine: unsloth "
                "(Unsloth adapts routed MoE experts via leaf matching); use training.engine: actuator or trl.",
                code="compat_conflict",
            )
        return None
    if recipe.lora is None:
        return None
    config = _lora_config(recipe)
    if model is None:
        return config
    from actuator.adapters.trl.appliance import experts_held
    from actuator.recipes.memory import experts_adapted, freezes_moe_router

    try:
        from actuator.adapters.trl.fastpath.gguf_packed import (
            is_gguf_linear,
            register_peft_gguf_dispatch,
        )

        if any(is_gguf_linear(m) for m in model.modules()):
            register_peft_gguf_dispatch()
    except ImportError:
        pass
    if experts_held(model)[0] and any(
        getattr(m, "parametrizations", None) for m in model.modules()
    ):
        config.exclude_modules = _merge_exclude_modules(config.exclude_modules, PARAMETRIZED)
    if is_shared_backbone_targets(recipe.lora.targets):
        resolved = resolve_shared_backbone_modules(model, exclude_modules=config.exclude_modules)
        if not resolved:
            from actuator.recipes.pipeline import FlowError

            raise FlowError(
                f"lora.targets: 'shared-backbone' matched zero non-routed linear modules on "
                f"{recipe.model}. Nothing was trained."
            )
        config.target_modules = sorted(resolved)
        if "target_parameters" not in recipe.lora_args:
            config.target_parameters = None
    elif recipe.lora.targets == "all-linear":
        config.target_modules = _all_linear(
            model, config, exclude_moe_router=freezes_moe_router(recipe)
        )
    else:
        config.target_modules = _inner_linear(model, config) or config.target_modules
    if experts_adapted(recipe.lora.targets, recipe.lora.dropout, recipe.lora_args):
        found = _expert_parameters(
            model, recipe.lora.targets, packed=not bool(recipe.trainer_settings.use_vllm)
        )
        config.target_parameters = sorted(found) or None
        if found:
            _packed_param_wrapper()
    if getattr(recipe, "vocab_adapt", None) is not None:
        embed_names = _layer_names(model)
        if embed_names:
            existing_mts = list(getattr(config, "modules_to_save", None) or ())
            config.modules_to_save = list(dict.fromkeys([*existing_mts, *embed_names]))
        if hasattr(config, "trainable_token_indices"):
            config.trainable_token_indices = None
    return config


class InitAdapterRefModelProxy:
    """Zero-duplication reference-model proxy backed by a frozen PEFT adapter on ``model``."""

    def __init__(
        self,
        model: Any,
        *,
        ref_adapter_name: str = "reference",
        active_adapter_name: str = "default",
    ) -> None:
        self._model = model
        self._ref_adapter_name = ref_adapter_name
        self._active_adapter_name = active_adapter_name

    def _peft_target(self) -> Any:
        return getattr(self._model, "module", self._model)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        peft_mod = self._peft_target()
        prev = getattr(peft_mod, "active_adapter", self._active_adapter_name)
        peft_mod.set_adapter(self._ref_adapter_name)
        try:
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None:
                with torch_mod.no_grad():
                    return self._model(*args, **kwargs)
            return self._model(*args, **kwargs)
        finally:
            peft_mod.set_adapter(
                prev if isinstance(prev, str) and prev else self._active_adapter_name
            )

    def modules(self) -> Any:
        return self._model.modules()

    def eval(self) -> InitAdapterRefModelProxy:
        if hasattr(self._model, "eval"):
            self._model.eval()
        return self

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)


def _freeze_named_adapter_parameters(peft_model: Any, adapter_name: str) -> int:
    """Force ``requires_grad = False`` on every parameter belonging to ``adapter_name``."""
    token = f".{adapter_name}."
    suffix = f".{adapter_name}"
    frozen = 0
    for pname, param in peft_model.named_parameters():
        if token in pname or pname.endswith(suffix):
            if getattr(param, "requires_grad", False):
                param.requires_grad = False
            frozen += 1
    return frozen


def _collect_init_adapter_meta(
    model: Any, recipe: ApplianceRecipe, tokenizer: Any, has_4bit_param_experts: bool
) -> dict[str, Any]:
    cfg = getattr(model, "config", None)
    quant = (
        "gguf_packed"
        if hasattr(model, "_actuator_gguf_manifest")
        else "nf4"
        if getattr(model, "is_loaded_in_4bit", False)
        else (recipe.quantization if recipe.quantization is not None else "none")
    )
    meta: dict[str, Any] = {
        "model_id": recipe.model,
        "revision": hub_source(recipe.model)[1],
        "quantization": quant,
    }
    vocab_size = getattr(cfg, "vocab_size", None)
    if isinstance(vocab_size, int) and not isinstance(vocab_size, bool) and vocab_size > 0:
        meta["vocab_size"] = vocab_size
    elif tokenizer is not None:
        try:
            tok_len = len(tokenizer)
            if isinstance(tok_len, int) and tok_len > 0:
                meta["vocab_size"] = tok_len
        except TypeError:
            pass
    for key in ("enable_thinking", "chat_template", "assistant_only_loss"):
        val = getattr(recipe.trainer_settings, key, None)
        if val is not None:
            meta[key] = val
    exclude_modules: Any = (
        recipe.lora_args.get("exclude_modules") if isinstance(recipe.lora_args, Mapping) else None
    )
    if has_4bit_param_experts:
        exclude_modules = _merge_exclude_modules(exclude_modules, PARAMETRIZED)
    if recipe.lora is not None and is_shared_backbone_targets(recipe.lora.targets):
        meta["resolved_targets"] = sorted(
            resolve_shared_backbone_modules(model, exclude_modules=exclude_modules)
        )
        meta["resolved_target_parameters"] = []
        out_emb = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        meta["model_module_names"] = sorted(
            name
            for name, mod in model.named_modules()
            if name
            and mod is not out_emb
            and not _matches_exclude_modules(exclude_modules, name)
            and _is_linear_like_module(mod)
        )
    return meta


def load_init_adapter(
    model: Any,
    recipe: ApplianceRecipe,
    *,
    tokenizer: Any = None,
    attach_reference: bool = False,
    ref_adapter_name: str = "reference",
) -> tuple[Any, dict[str, Any]]:
    """Load ``recipe.transform.init_adapter_path`` onto ``model`` for zero-merge continuation."""
    init_raw = getattr(recipe.transform, "init_adapter_path", None)
    if not init_raw:
        raise ActuatorDefect("load_init_adapter called without transform.init_adapter_path")
    if recipe.trainer_settings.engine == "unsloth":
        raise ActuatorRefusal(
            "transform.init_adapter_path is not supported on training.engine: unsloth; "
            "use training.engine: actuator or trl.",
            code="compat_conflict",
        )
    from actuator.adapters.trl.appliance import experts_held

    has_4bit_param = bool(
        experts_held(model)[0]
        and any(getattr(m, "parametrizations", None) for m in model.modules())
    )
    envelope = validate_init_adapter_envelope(
        init_raw,
        recipe,
        model_meta=_collect_init_adapter_meta(model, recipe, tokenizer, has_4bit_param),
    )
    if envelope.get("overridden"):
        logger.warning(
            (
                "Continuing from init_adapter_path=%s with allow_init_adapter_mismatch=True "
                "(%d mismatch(es))."
            ),
            envelope["path"],
            len(envelope.get("mismatches") or ()),
        )
    init_path = Path(envelope["path"])
    adapter_cfg = envelope["adapter_config"]
    try:
        from actuator.adapters.trl.fastpath.gguf_packed import (
            is_gguf_linear,
            register_peft_gguf_dispatch,
        )

        if any(is_gguf_linear(m) for m in model.modules()):
            register_peft_gguf_dispatch()
    except ImportError:
        pass
    if adapter_cfg.get("target_parameters"):
        _packed_param_wrapper()

    from peft import LoraConfig, PeftModel

    from_kwargs: dict[str, Any] = {"is_trainable": True}
    if has_4bit_param:
        loaded_cfg = LoraConfig.from_pretrained(str(init_path))
        loaded_cfg.exclude_modules = _merge_exclude_modules(
            getattr(loaded_cfg, "exclude_modules", None), PARAMETRIZED
        )
        from_kwargs["config"] = loaded_cfg
    peft_model = PeftModel.from_pretrained(model, str(init_path), **from_kwargs)

    from actuator.adapters.trl.vllm_shared import (
        check_shared_vllm_alias,
        get_shared_vllm_handle,
        validate_shared_vllm_peft_model,
    )

    if get_shared_vllm_handle(peft_model) is not None:
        check_shared_vllm_alias(peft_model)
        validate_shared_vllm_peft_model(peft_model)

    frozen_ref_params = 0
    if attach_reference:
        peft_model.load_adapter(str(init_path), adapter_name=ref_adapter_name, is_trainable=False)
        peft_model.set_adapter("default")
        frozen_ref_params = _freeze_named_adapter_parameters(peft_model, ref_adapter_name)

    return peft_model, {
        "init_adapter_path": str(init_path),
        "envelope_overridden": bool(envelope.get("overridden")),
        "envelope_mismatches": list(envelope.get("mismatches") or ()),
        "reference_adapter_attached": bool(attach_reference),
        "ref_adapter_name": ref_adapter_name if attach_reference else None,
        "frozen_ref_params": frozen_ref_params,
    }


class _LogicalPackedParam:
    """View of a packed 3D expert stack exposing its logical shape and compute dtype to PEFT."""

    def __init__(self, param: Any, logical_shape: tuple[int, ...], compute_dtype: Any) -> None:
        import torch

        self._param = param
        self.shape = torch.Size(logical_shape)
        self.ndim = len(self.shape)
        self.dtype = compute_dtype

    def size(self, dim: int | None = None) -> Any:
        return self.shape if dim is None else self.shape[dim]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._param, name)


def _packed_param_wrapper() -> None:
    """Patch PEFT ``ParamWrapper`` once to support packed 3D MoE expert stacks (MXFP4/GGUF)."""
    import torch
    from peft.tuners.lora.layer import ParamWrapper, check_adapters_to_merge

    from actuator.compress._gguf_contracts import (
        is_packed_expert_param,
        packed_expert_compute_dtype,
        packed_expert_logical_shape,
    )

    if getattr(ParamWrapper, "_actuator_packed", False):
        return
    get_param = ParamWrapper.get_param
    forward = ParamWrapper.forward
    merge = ParamWrapper.merge
    unmerge = ParamWrapper.unmerge
    move_adapter = ParamWrapper._move_adapter_to_device_of_base_layer
    try:
        from peft.tuners._buffer_dict import BufferDict

        adapter_dict_types: tuple[type, ...] = (
            torch.nn.ModuleDict,
            torch.nn.ParameterDict,
            BufferDict,
        )
    except ImportError:
        adapter_dict_types = (torch.nn.ModuleDict, torch.nn.ParameterDict)

    def packed_get_param(self: Any) -> Any:
        param = get_param(self)
        if not is_packed_expert_param(param):
            return param
        logical = packed_expert_logical_shape(param) or tuple(int(x) for x in param.logical_shape)
        return _LogicalPackedParam(
            param, logical, packed_expert_compute_dtype(param, torch.bfloat16)
        )

    def packed_forward(self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
        experts = self.get_base_layer()
        if not is_packed_expert_param(getattr(experts, self.parameter_name, None)):
            return forward(self, x, *args, **kwargs)
        self._check_forward_args(x, *args, **kwargs)
        kwargs.pop("adapter_names", None)
        if self.disable_adapters and self.merged:
            self.unmerge()
        active = [a for a in self.active_adapters if a in self.lora_A]
        if len(active) > 1:
            raise ValueError("a packed expert stack takes one active adapter")
        on = active and not self.disable_adapters and not self.merged
        slot = f"{self.parameter_name}_lora"
        setattr(experts, slot, self.get_delta_factors(active[0]) if on else None)
        try:
            return self.base_layer(x, *args, **kwargs)
        finally:
            setattr(experts, slot, None)

    def packed_merge(self: Any, safe_merge: bool = False, adapter_names: Any = None) -> None:
        base = self.get_base_layer()
        param = getattr(base, self.parameter_name, None)
        if not is_packed_expert_param(param):
            return merge(self, safe_merge=safe_merge, adapter_names=adapter_names)
        names = [a for a in check_adapters_to_merge(self, adapter_names) if a in self.lora_A]
        if not names:
            return None
        merged = param.dequantize()
        for name in names:
            merged = merged + self.get_delta_weight(name).to(merged.device, merged.dtype)
        if safe_merge and not torch.isfinite(merged).all():
            raise ValueError(
                f"NaNs detected in the merged weights. The adapters {names} seem to be broken"
            )
        self.__dict__.setdefault("_actuator_packed_stacks", {})[self.parameter_name] = param
        setattr(base, self.parameter_name, torch.nn.Parameter(merged, requires_grad=False))
        self.merged_adapters.extend(names)
        return None

    def packed_unmerge(self: Any) -> None:
        param = self.__dict__.get("_actuator_packed_stacks", {}).pop(self.parameter_name, None)
        if param is None:
            return unmerge(self)
        setattr(self.get_base_layer(), self.parameter_name, param)
        self.merged_adapters.clear()
        return None

    def packed_move_adapter(self: Any, adapter_name: str, device: Any = None) -> None:
        raw = get_param(self)
        if not is_packed_expert_param(raw):
            return move_adapter(self, adapter_name, device=device)
        target_dev = torch.device(device) if device is not None else raw.device
        if target_dev.type == "meta":
            base_dev = getattr(self.get_base_layer(), "target_device", None)
            target_dev = (
                torch.device(base_dev)
                if (base_dev is not None and torch.device(base_dev).type != "meta")
                else None
            )
        compute_dtype = packed_expert_compute_dtype(raw, torch.bfloat16)
        target_dtype = torch.float32 if compute_dtype == torch.float16 else compute_dtype
        for layer_name in self.adapter_layer_names + self.other_param_names:
            adapter_layer = getattr(self, layer_name, None)
            if (
                not isinstance(adapter_layer, adapter_dict_types)
                or adapter_name not in adapter_layer
            ):
                continue
            if any(p.device.type == "meta" for p in adapter_layer.parameters()):
                continue
            dev = target_dev
            if dev is None:
                entry = adapter_layer[adapter_name]
                first_p = (
                    next(iter(entry.parameters()), None) if hasattr(entry, "parameters") else entry
                )
                first_dev = getattr(first_p, "device", None)
                dev = (
                    first_dev
                    if (first_dev is not None and first_dev.type != "meta")
                    else torch.device("cpu")
                )
            if target_dtype.is_floating_point or target_dtype.is_complex:
                adapter_layer[adapter_name] = adapter_layer[adapter_name].to(
                    device=dev, dtype=target_dtype
                )
            else:
                adapter_layer[adapter_name] = adapter_layer[adapter_name].to(device=dev)

    ParamWrapper.get_param = packed_get_param
    ParamWrapper.forward = packed_forward
    ParamWrapper.merge = packed_merge
    ParamWrapper.unmerge = packed_unmerge
    ParamWrapper._move_adapter_to_device_of_base_layer = packed_move_adapter
    ParamWrapper._actuator_packed = True
