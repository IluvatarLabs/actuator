"""What is refused before a run loads anything: settings, model, rows and teachers on this machine."""

from __future__ import annotations

import dataclasses
import difflib
import importlib.util
import os
import shutil
from collections.abc import Mapping
from contextlib import suppress
from typing import Any

from actuator.adapters.loading import MXFP4, loaders, nf4_config, stored_in_4bit
from actuator.adapters.trl._appliance_data import (
    VLM_SUPPORTED_KINDS,
    _classes,
    _framed,
    _images,
    coerce_dataclass_scalars,
    frames_as_chat,
    has_chat_template,
    load_dataset_for,
)
from actuator.adapters.trl._appliance_load import (
    _is_packed_gguf_recipe,
    _is_remote_gguf,
    _tokenizer,
    model_config,
    read_config,
    trust,
)
from actuator.adapters.trl._appliance_runtime import (
    PADDING_FREE_ATTENTION,
    _config_class,
    _qat_fp8_problem,
    _set_expandable_segments,
    appliance_device,
    launched_processes,
    min_cuda_sm,
    offload_checkpoint_args,
    resolve_vllm_weight_sharing,
)
from actuator.data.rows import DataRefusal, iter_rows, load_hub, rows_as_trained
from actuator.errors import ActuatorRefusal, install_command, plain_error
from actuator.eval.spec import lm_eval_task
from actuator.probes.reward import _entries
from actuator.recipes.memory import check_earlier_adapter
from actuator.recipes.optimizers import get_custom_optimizer, is_actgra_optimizer
from actuator.recipes.compat import check
from actuator.recipes.pipeline import FlowError, local_dataset_path
from actuator.recipes.traits import stored_as
from actuator.recipes.schema import (
    ApplianceRecipe,
    hub_source,
    is_gguf_source,
    offload_layers_active,
)

_NO_CARD = "torch sees no CUDA device here"


def _published(model: str, *, read_hub: bool, **trusts: Any) -> Any:
    """``model``'s config, read on this machine first; ``None`` when it is not reachable."""
    with suppress(OSError):
        return read_config(model, read_hub=False, **trusts)
    if not read_hub:
        return None
    try:
        return read_config(model, **trusts)
    except OSError as exc:
        if plain_error(exc) or isinstance(exc.__cause__ or exc.__context__, ValueError):
            raise
        return None


# --- CUDA levers ---


def liger_unavailable(
    model: str, *, read_hub: bool = True, gguf_file: str | None = None, **trusts: Any
) -> str | None:
    """Why Liger's kernels cannot run under ``model`` here, else ``None``."""
    import torch
    from trl.import_utils import is_liger_kernel_available

    if not torch.cuda.is_available():
        return _NO_CARD
    if is_gguf_source(model, gguf_file):
        return "Liger kernels do not operate on packed GGUF weights"
    if not is_liger_kernel_available():
        return f"liger-kernel >= 0.8.2 unavailable: {install_command('cuda')}"
    from liger_kernel.transformers.monkey_patch import MODEL_TYPE_TO_APPLY_LIGER_FN

    config = _published(model, read_hub=read_hub, **trusts)
    if config is None:
        return "config unreadable" if read_hub else None
    kind = config.model_type
    return None if kind in MODEL_TYPE_TO_APPLY_LIGER_FN else f"Liger has no kernels for {kind!r}"


def padding_free_unavailable(
    model: str,
    *,
    engine: str | None = None,
    read_hub: bool = True,
    gguf_file: str | None = None,
    **trusts: Any,
) -> str | None:
    """Why batches cannot train without padding here, else ``None``."""
    if engine == "actuator":
        from actuator.adapters.trl.fastpath import attention, attention_model_problem

        why = attention.unavailable()
        if why:
            return f"Actuator attention unavailable: {why.rstrip('.')}."
        why = attention_model_problem(model, read_hub=read_hub, gguf_file=gguf_file, **trusts)
        return f"Actuator attention unsupported for this model: {why}." if why else None
    import torch
    from huggingface_hub import constants
    from huggingface_hub.utils import httpx
    from transformers.integrations.hub_kernels import load_and_register_attn_kernel

    if not torch.cuda.is_available():
        return _NO_CARD
    if not read_hub:
        return None
    try:
        load_and_register_attn_kernel(PADDING_FREE_ATTENTION)
    except (ImportError, ValueError) as exc:
        blocked = isinstance(exc.__context__, httpx.LocalProtocolError)
        if constants.HF_HUB_DISABLE_TELEMETRY and blocked:
            return (
                "FlashAttention Hub kernel blocked by DO_NOT_TRACK=1 (kernels #926); "
                "set DO_NOT_TRACK=0."
            )
        return f"FlashAttention ({PADDING_FREE_ATTENTION}) unavailable: {exc}"
    return None


def cuda_lever_unavailable(
    part: str, *, model: str, engine: str | None = None, **shared: Any
) -> str | None:
    """Why this machine lacks a CUDA speed or memory setting the command line would turn on."""
    import torch
    from transformers.utils import is_bitsandbytes_available

    if part == "liger":
        return liger_unavailable(model, **shared)
    if part == "padding_free":
        return padding_free_unavailable(model, engine=engine, **shared)
    if not torch.cuda.is_available():
        return _NO_CARD
    missing = f"bitsandbytes unavailable: {install_command('cuda')}"
    return None if is_bitsandbytes_available() else missing


# --- Settings ---


def passthrough_problem(recipe: ApplianceRecipe) -> str | None:
    """Name ``model_args`` and ``engine_args`` that a field of the recipe already sets."""
    from actuator.adapters.trl.unsloth import _arguments, engine_args_problem

    s = recipe.trainer_settings
    owned = dict.fromkeys(("dtype", "torch_dtype"), "training.dtype")
    owned.update(revision="model:", quantization_config="quantization:", device_map="Actuator")
    if recipe.transform.kind == "reward":
        owned["num_labels"] = "transform.kind: reward"
    if s.engine == "unsloth":
        owned = {**dict.fromkeys(_arguments(recipe)[0], "unsloth loader"), **owned}
    problems = [f"model_args.{k}: set by {owned[k]}" for k in recipe.model_args if k in owned]
    return "; ".join([*problems, *filter(None, [engine_args_problem(recipe)])]) or None


def _trainer_args_problem(recipe: ApplianceRecipe) -> str | None:
    """The options of ``trainer_args`` that this method's trainer does not have."""
    from actuator.adapters.trl.environments import trains_on_harness

    config = _config_class(recipe)
    allowed = {field.name for field in dataclasses.fields(config)}
    label = config.__name__
    if recipe.transform.kind == "grpo" and trains_on_harness(recipe):
        from trl.trainer.async_grpo_config import AsyncGRPOConfig

        allowed |= {field.name for field in dataclasses.fields(AsyncGRPOConfig)}
        label = f"{label}/AsyncGRPOConfig"
    elif recipe.transform.kind == "mopd":
        allowed |= {"vllm_max_model_length", "vllm_gpu_memory_utilization"}
    problems = []
    for name in recipe.trainer_args.keys() - allowed:
        close = " or ".join(difflib.get_close_matches(name, sorted(allowed), n=3))
        hint = f"; did you mean {close}?" if close else ""
        problems.append(f"trainer_args.{name}: {label} has no field of that name{hint}")
    return "; ".join(sorted(problems)) or None


def _cuda_only(recipe: ApplianceRecipe) -> list[str]:
    """The settings of this recipe that only an NVIDIA card runs."""
    s = recipe.trainer_settings
    settings = {
        "quantization: nf4": recipe.quantization == "nf4",
        "training.experts_in_4bit": s.experts_in_4bit,
        "training.ple_cpu_offload": s.ple_cpu_offload,
        "training.cpu_offload_activations": s.cpu_offload_activations,
        "training.offload_layers": offload_layers_active(s.offload_layers),
        "training.engram_offload": s.engram_offload in ("gpu", "ram", "ssd"),
        "training.gguf_packed": _is_packed_gguf_recipe(recipe),
        "training.use_liger_kernel": s.use_liger_kernel,
        "training.padding_free": s.padding_free,
        "training.activation_offloading": s.activation_offloading,
        "training.expandable_segments": s.expandable_segments,
        "transform.kind: mopd": recipe.transform.kind == "mopd",
    }
    return [name for name, on in settings.items() if on]


def _nf4_problem() -> str | None:
    import torch
    from transformers.quantizers import AutoHfQuantizer

    try:
        AutoHfQuantizer.from_config(nf4_config(torch.bfloat16)).validate_environment(
            device_map=None
        )
    except (ImportError, RuntimeError, ValueError) as exc:
        return f"{str(exc).rstrip('.')}. Install: {install_command('cuda')}"
    return None


def _refuse_unsloth(recipe: ApplianceRecipe, *, read_hub: bool) -> None:
    from actuator import engine
    from actuator.adapters.trl.unsloth import REMEDIES, environment_problem, unsloth_unavailable

    why = unsloth_unavailable(recipe, read_hub=read_hub)
    if why is None:
        return
    if engine.machine() != "cuda":
        raise engine.unrunnable("unsloth")
    if environment_problem() is None:
        raise FlowError(f"training.engine: unsloth: {why}")
    broken = {"again": True} if importlib.util.find_spec("unsloth") is not None else {}
    raise FlowError(
        f"training.engine: unsloth: {why}",
        code="addon_missing",
        facts={"addon": "unsloth", **broken},
        remedies=REMEDIES,
    )


def _refuse_settings(recipe: ApplianceRecipe, *, read_hub: bool) -> None:
    from peft import LoraConfig
    from transformers import SchedulerType, Trainer, TrainingArguments

    from actuator.adapters.trl._methods_lora import lora_args_problem
    from actuator.adapters.trl._methods_trainers import vllm_unavailable

    s = recipe.trainer_settings
    if s.engine == "unsloth":
        _refuse_unsloth(recipe, read_hub=read_hub)
    if s.use_vllm:
        why = vllm_unavailable()
        if why:
            raise FlowError(f"training.use_vllm: {why}")
    if recipe.transform.merge_back is not None and importlib.util.find_spec("mergekit") is None:
        raise FlowError(
            f"transform.merge_back needs mergekit: {install_command('merge')}.",
            code="addon_missing",
            facts={"addon": "merge"},
            remedies=({"addon": "merge"}, {"command": install_command("merge")}),
        )
    lora = coerce_dataclass_scalars(recipe.lora_args, LoraConfig)
    needs_card = _cuda_only(recipe)
    why = (
        (_trainer_args_problem(recipe) if recipe.trainer_args else None)
        or lora_args_problem(recipe.model_copy(update={"lora_args": lora}))
        or passthrough_problem(recipe)
        or _qat_fp8_problem(recipe)
    )
    if why:
        raise FlowError(f"{why.rstrip('.')}.")
    if recipe.transform.init_adapter_path is not None:
        check_earlier_adapter(recipe)
    if needs_card and appliance_device(recipe) != "cuda":
        raise FlowError(
            f"{', '.join(needs_card)}: CUDA only, target is {appliance_device(recipe)!r}."
        )
    if s.cpu_offload_activations:
        try:
            offload_checkpoint_args(recipe.trainer_args)
        except ActuatorRefusal as exc:
            raise FlowError(str(exc)) from None
    if recipe.quantization == "nf4" or s.experts_in_4bit:
        why = _nf4_problem()
        if why:
            asked = "quantization: nf4" if recipe.quantization else "training.experts_in_4bit"
            raise FlowError(f"{asked}: {why.rstrip('.')}.")
    told = {"read_hub": read_hub, "gguf_file": recipe.gguf_file, **trust(recipe)}
    if s.use_liger_kernel and not is_actgra_optimizer(s.optim):
        why = liger_unavailable(recipe.model, **told)
        if why:
            raise FlowError(f"training.use_liger_kernel: {why.rstrip('.')}.")
    if s.padding_free and s.engine != "unsloth":
        why = padding_free_unavailable(recipe.model, engine=s.engine, **told)
        if why:
            raise FlowError(f"training.padding_free: {why.rstrip('.')}.")
    if s.optim is not None and get_custom_optimizer(s.optim) is None:
        try:
            Trainer.get_optimizer_cls_and_kwargs(TrainingArguments(optim=s.optim, report_to=[]))
        except (ImportError, ValueError) as exc:
            raise FlowError(f"training.optim: {exc}") from None
    schedules = [schedule.value for schedule in SchedulerType]
    if s.lr_scheduler_type is not None and s.lr_scheduler_type not in schedules:
        raise FlowError(
            f"training.lr_scheduler_type: {s.lr_scheduler_type!r} not in {', '.join(schedules)}."
        )


def _refuse_model(recipe: ApplianceRecipe, *, read_hub: bool) -> None:
    """Refuse a model this kind of run cannot train, or stored in weights it cannot use."""
    if _is_packed_gguf_recipe(recipe):
        return
    config = _published(recipe.model, read_hub=read_hub, **trust(recipe))
    if config is None:
        return
    if not _images(recipe, read_hub=read_hub):
        _refuse_architecture(recipe.transform.kind, recipe.model, config, read_hub=read_hub)
    stored = getattr(config, "quantization_config", None)
    if not stored:
        return
    engine = recipe.trainer_settings.engine
    method = stored.get("quant_method") if isinstance(stored, dict) else None
    in_4bit = stored_in_4bit(config)
    named = f"model: {recipe.model}"
    if engine == "mlx":
        if method == MXFP4 or in_4bit:
            raise FlowError(f"{named} is quantized ({method or '4-bit'}), unsupported on mlx.")
        if stored_as(config.to_dict()).method == "mlx":
            return
    if not in_4bit and method != MXFP4:
        told = method or "quantization_config"
        raise FlowError(f"{named} is pre-quantized ({told}); train unquantized weights.")
    if recipe.eval.vllm and any(lm_eval_task(entry.probe) for entry in recipe.eval.checks):
        kind = "MXFP4" if method == MXFP4 else "bitsandbytes 4-bit"
        raise FlowError(f"eval.vllm unsupported on {kind} model {recipe.model}.")
    if method == MXFP4:
        if engine == "unsloth" and recipe.quantization is None:
            raise FlowError(
                f"{named} is MXFP4; add quantization: nf4 for unsloth or use actuator/trl."
            )
        return
    kind = (stored if isinstance(stored, Mapping) else vars(stored)).get(
        "bnb_4bit_quant_type", "fp4"
    )
    elsewhere = ", ".join(sorted({appliance_device(recipe), recipe.eval.device} - {None, "cuda"}))
    if recipe.quantization not in (None, kind):
        why: str | None = f"quantization: {recipe.quantization} conflicts with {kind}"
    elif elsewhere:
        why = f"4-bit layers require CUDA, not {elsewhere}"
    else:
        why = _nf4_problem()
    if why:
        raise FlowError(f"{why}; {recipe.model} is stored in bitsandbytes 4-bit.")


def _refuse_architecture(kind: str, model: str, config: Any, *, read_hub: bool = True) -> None:
    """Let transformers say so when it has no class for this architecture and task."""
    loader = loaders(kind, config)[0]
    if type(config) in loader._model_mapping or loader.__name__ in getattr(config, "auto_map", {}):
        return
    if not read_hub and kind == "sft":
        from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING

        if type(config) in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING or (
            "AutoModelForImageTextToText" in getattr(config, "auto_map", {})
        ):
            return
    loader.from_pretrained(hub_source(model)[0], config=config)


# --- Rows and teachers ---


def _assistant_only_loss(
    recipe: ApplianceRecipe, tok: Any, first: Mapping[str, Any], *, said: str = "Nothing was run."
) -> bool:
    """Whether the loss covers only the assistant's turns, for a run whose first row is ``first``."""
    from trl.chat_template_utils import get_training_chat_template, has_generation_markers
    from trl.data_utils import is_conversational

    asked = recipe.trainer_settings.assistant_only_loss
    if asked is False or (asked is None and {"prompt", "completion"} <= first.keys()):
        return False
    why = None
    if not is_conversational(first):
        why = "the rows are not conversations (messages)"
    elif not isinstance(tok.chat_template, str):
        why = "the tokenizer has no chat template"
    elif not has_generation_markers(tok.chat_template):
        try:
            get_training_chat_template(tok)
        except ValueError:
            why = "TRL has no training template to mark assistant turns"
    if asked and why:
        raise FlowError(f"training.assistant_only_loss: true, but {why}. {said}")
    return why is None


def _refuse_rows(recipe: ApplianceRecipe, *, read_hub: bool) -> None:
    from trl.data_utils import is_conversational, is_conversational_from_value

    s = recipe.trainer_settings
    kind = recipe.transform.kind
    if _images(recipe, read_hub=read_hub):
        try:
            _classes(recipe, images=True, read_hub=read_hub)
        except OSError:
            if read_hub:
                raise
            if kind not in VLM_SUPPORTED_KINDS:
                raise FlowError(f"transform.kind: {kind} unsupported on image rows.") from None
        if s.chat_template is not None:
            raise FlowError("training.chat_template cannot clone onto a VLM processor.")
        keeps_end = recipe.trainer_args.get("truncation_mode") == "keep_end"
        text_only = {
            "packing": s.packing,
            "padding_free": s.padding_free,
            "assistant_only_loss": s.assistant_only_loss,
            "truncation_mode: keep_end": keeps_end and s.max_length is not None,
        }
        asked = [name for name, on in text_only.items() if on]
        if asked:
            raise FlowError(f"{', '.join(asked)}: unsupported on image rows.")
    name = recipe.transform.dataset
    path = local_dataset_path(name) if name else None
    will_split = False
    if path is not None and path.is_file() and path.suffix.lower() == ".parquet":
        from actuator.recipes.pipeline.heldout import plan_held_out

        planned = plan_held_out(recipe, read_hub=False)
        will_split = planned is not None and planned.write and planned.rows is not None
    rows = (
        (rows_as_trained(path, kind, allow_embedded_images=will_split)[0] if path.is_file() else ())
        if path is not None
        else (load_hub(name) if name and read_hub else ())
    )
    first = rows[0] if len(rows) else None
    if not isinstance(first, dict):
        return
    if is_conversational(first) or is_conversational_from_value(first):
        reads = recipe.tokenizer or recipe.model
        templated = True
        with suppress(OSError):
            templated = has_chat_template(recipe, read_hub=read_hub)
        if not templated:
            raise FlowError(
                f"transform.dataset: conversational rows require a chat template on {reads}.",
                code="no_chat_template",
                facts={"model": reads},
                remedies=({"choose": "model"}, {"choose": "data"}),
            )
    if s.assistant_only_loss:
        try:
            tok = _tokenizer(recipe, images=False, read_hub=read_hub)
        except OSError:
            if read_hub and not _is_remote_gguf(recipe):
                raise
            return
        framed = _framed(first) if frames_as_chat(recipe, read_hub=read_hub) else first
        _assistant_only_loss(recipe, tok, load_dataset_for(recipe)[0] if read_hub else framed)


def _refuse_teachers(recipe: ApplianceRecipe, *, read_hub: bool) -> None:
    """Refuse teachers whose vocabulary differs from the student's, and rows naming none."""
    tf = recipe.transform
    if tf.kind not in ("distill", "mopd", "grpo"):
        return
    many = tf.teacher_models or {}
    path = local_dataset_path(tf.dataset) if tf.dataset else None
    if len(many) >= 2 and path is not None and path.is_file():
        first = None
        with suppress(DataRefusal, OSError):
            first = next(iter_rows(path), None)
        if isinstance(first, Mapping) and "teacher_id" not in first:
            raise FlowError(
                f"Multi-teacher {tf.kind} requires 'teacher_id' column in {path}; found {sorted(first)}."
            )
    named = {f"transform.teacher_models.{k}": str(v) for k, v in many.items()}
    if not named and tf.teacher_model is not None:
        named = {"transform.teacher_model": tf.teacher_model}
    own = recipe.model if recipe.tokenizer in (None, recipe.model) else None
    taught = {label: name for label, name in named.items() if name and name != own}
    if not taught:
        return

    def vocab_of(label: str, model: str | None) -> tuple[dict[str, int], int] | None:
        try:
            if model is None:
                tok = _tokenizer(recipe, images=False, read_hub=read_hub)
                cfg = model_config(recipe, read_hub=read_hub)
            else:
                src, rev = hub_source(model)
                tok = loaders("distill", None)[1].from_pretrained(
                    src, revision=rev, local_files_only=not read_hub, **trust(recipe)
                )
                cfg = read_config(model, read_hub=read_hub, **trust(recipe))
            return tok.get_vocab(), cfg.get_text_config().vocab_size
        except (OSError, ValueError) as exc:
            if not read_hub or (model is None and _is_remote_gguf(recipe)):
                return None
            target = recipe.model if model is None else model
            raise FlowError(
                f"{label}: {target!r} unreadable ({' '.join(str(exc).split())})."
            ) from None

    knows = vocab_of("model", None)
    if knows is None:
        return
    for label, model in taught.items():
        teaches = vocab_of(label, model)
        if teaches is not None and teaches != knows:
            raise FlowError(f"{label}: {model!r} vocabulary differs from student {recipe.model!r}.")


# --- The whole check ---


def _refuse_devices(recipe: ApplianceRecipe) -> None:
    import torch

    asked = {
        "training.device": recipe.trainer_settings.device,
        "eval.device": recipe.eval.device,
    }
    here = {"mps": torch.backends.mps.is_available(), "cuda": torch.cuda.is_available()}
    for label, device in asked.items():
        if device is not None and not here.get(device, True):
            raise FlowError(f"{label}: {device!r} is unavailable on this machine.")
    compiler = "CC" in os.environ or shutil.which("gcc") or shutil.which("clang")
    uses_card = "cuda" in {appliance_device(recipe), asked["eval.device"]}
    if uses_card and not compiler and importlib.util.find_spec("triton") is not None:
        from triton.backends.nvidia.driver import CudaUtils

        CudaUtils()  # triton's own refusal names the compiler it needs


def refuse_unavailable(
    recipe: ApplianceRecipe, *, runs: bool = True, read_hub: bool = True
) -> None:
    """Refuse, before anything loads, what this machine, model or data cannot train.

    ``read_hub=False`` checks only what is already on this machine."""
    if not all(map(importlib.util.find_spec, ("torch", "transformers"))):
        from actuator import engine

        raise engine.refusal("trl")
    from actuator.adapters.trl._methods_lora import template_tokens_problem
    from actuator.adapters.trl._methods_trainers import vllm_weights_unavailable
    from actuator.adapters.trl.environments import (
        task_set_unavailable,
        tools_unavailable,
        trains_on_harness,
    )

    s = recipe.trainer_settings
    if s.engine == "unsloth":
        from actuator.adapters.trl.unsloth import checked_elsewhere

        if checked_elsewhere(recipe, read_hub=read_hub):
            return
    check(recipe, looks_up=False, read_hub=read_hub).raise_if_incompatible(FlowError)
    if read_hub:
        if resolve_vllm_weight_sharing(recipe) == "sleep":
            _set_expandable_segments(False)
        elif s.expandable_segments is not None:
            _set_expandable_segments(s.expandable_segments)
    launched_processes(recipe)
    if s.route_flagged is not None:
        from actuator.adapters.trl.graft import validate_graft_runtime

        validate_graft_runtime(recipe)
    _refuse_devices(recipe)
    _refuse_settings(recipe, read_hub=read_hub)
    if recipe.transform.kind == "mopd":
        oldest = min_cuda_sm()
        if oldest is not None and oldest < (8, 0):
            raise FlowError(
                f"transform.kind: mopd requires CUDA SM >= 8.0, got SM {oldest[0]}.{oldest[1]}."
            )
        needed = [("aiohttp", "rl"), ("vllm", "vllm")]
        if oldest is None or oldest >= (9, 0):
            needed.append(("kernels", "cuda"))
        for package, extra in needed:
            if importlib.util.find_spec(package) is None:
                raise FlowError(
                    f"transform.kind: mopd requires {package} ({install_command(extra)})."
                )
    _refuse_model(recipe, read_hub=read_hub)
    for entry, _ in _entries(recipe.transform.reward) if recipe.transform.reward else ():
        judge = entry.removeprefix("rm:").strip() if entry.startswith("rm:") else None
        config = _published(judge, read_hub=read_hub) if judge else None
        if config is not None:
            _refuse_architecture("reward", judge, config)
    _refuse_rows(recipe, read_hub=read_hub)
    _refuse_teachers(recipe, read_hub=read_hub)
    why = (
        task_set_unavailable(recipe, runs=runs)
        or tools_unavailable(recipe, read_hub=read_hub)
        or template_tokens_problem(recipe, read_hub=read_hub)
        or vllm_weights_unavailable(recipe, read_hub=read_hub)
    )
    if why:
        if why.endswith("Training was not started."):
            raise FlowError(why)
        raise FlowError(f"{why} Nothing was run.")
    cards = (recipe.transform.skald_skill_cards_dir or "").strip()
    if cards and not cards.startswith("$") and cards != "__company_brain_skills__":
        from actuator.harness.skald import load_and_validate_skill_cards

        load_and_validate_skill_cards(cards, target_acl_scope=recipe.transform.acl_scope)
    apart = s.vllm_mode == "async" or recipe.transform.kind == "mopd" or trains_on_harness(recipe)
    if read_hub and apart:
        oldest = min_cuda_sm()
        if recipe.transform.kind == "mopd" and oldest is not None and oldest < (9, 0):
            why = padding_free_unavailable(
                recipe.model,
                engine="actuator",
                read_hub=read_hub,
                gguf_file=recipe.gguf_file,
                **trust(recipe),
            )
            if why is not None and importlib.util.find_spec("flash_attn") is None:
                raise FlowError(f"transform.kind: mopd on SM 8.x: {why} Nothing was run.")
            return
        from trl.trainer.async_grpo_trainer import _flash_attn

        try:
            _flash_attn()  # TRL asks for it only at the first training step
        except (ImportError, OSError, ValueError) as exc:
            raise FlowError(
                f"This run trains with an attention kernel from the Hugging Face Hub: {exc} "
                "Start it once while online so it stays cached. Nothing was run."
            ) from None
