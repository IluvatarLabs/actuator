"""Preflight refusal gates for hardware, engines, quantized bases, datasets, and levers."""

from __future__ import annotations

import importlib.util
import logging
import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.adapters.trl._appliance_chat import (
    _text_prompt_shape,
    frames_as_chat,
    has_chat_template,
)
from actuator.adapters.trl._appliance_data import (
    VLM_SUPPORTED_KINDS,
    _classes,
    _images,
    _read_file,
    coerce_dataclass_scalars,
    load_dataset_for,
)
from actuator.adapters.trl._appliance_qat import _fp8_training_problem, _qat_problem
from actuator.adapters.trl._appliance_runtime import (
    _config_class,
    _normalize_cpu_offload_checkpoint_args,
    appliance_device,
    launched_processes,
    liger_unavailable,
    padding_free_unavailable,
    passthrough_problem,
    resolve_vllm_weight_sharing,
)
from actuator.errors import ActuatorRefusal, install_command, plain_error
from actuator.recipes.schema import ApplianceRecipe

logger = logging.getLogger(__name__)


def _refuse_distill_and_rl_modes(recipe: ApplianceRecipe, torch_mod: Any) -> None:
    """Validate SDPO, self-distill, MOPD, SKALD skill cards, and Uni-MOPD init adapters."""
    from actuator.adapters.trl.distill import validate_uni_mopd_adapters
    from actuator.recipes.pipeline import FlowError

    kind = recipe.transform.kind
    settings = recipe.trainer_settings
    transform = recipe.transform

    if kind == "sdpo":
        if transform.reward is None and transform.environment is None:
            dw_raw = recipe.trainer_args.get("distillation_weight")
            dw_val = 1.0 if dw_raw is None else float(dw_raw)
            if abs(dw_val - 1.0) > 1e-9:
                raise FlowError(
                    "Feedback-only SDPO (without transform.reward or transform.environment) "
                    f"requires distillation_weight=1.0, got {dw_val:g}. "
                    "Set trainer_args.distillation_weight: 1.0 or add transform.reward / "
                    "transform.environment. Nothing was run."
                )
        sdpo_mode = (
            str(recipe.trainer_args.get("distillation_mode") or "sampled_token").strip().lower()
        )
        sdpo_topk = recipe.trainer_args.get("distillation_topk")
        if sdpo_mode == "topk_logits" and (
            sdpo_topk is None
            or isinstance(sdpo_topk, bool)
            or not isinstance(sdpo_topk, int)
            or sdpo_topk <= 0
        ):
            raise FlowError(
                "transform.kind: sdpo with distillation_mode='topk_logits' requires a positive "
                "integer trainer_args.distillation_topk (for example 100 or 16). Nothing was run."
            )

    if kind in ("sdpo", "self_distill"):
        eff_mode = (
            str(
                recipe.trainer_args.get("distillation_mode")
                or getattr(transform, "distillation_mode", None)
                or ("sampled_token" if kind == "sdpo" else "topk_logits")
            )
            .strip()
            .lower()
        )
        if (
            float(getattr(transform, "skald_tilt_init", 0.0) or 0.0) > 0.0
            and eff_mode == "sampled_token"
        ):
            raise FlowError(
                f"transform.skald_tilt_init > 0.0 is not supported with {kind} "
                "distillation_mode='sampled_token' (tilting requires distribution logits); "
                "set trainer_args.distillation_mode to 'topk_logits' or 'full_logits', or set "
                "transform.skald_tilt_init: 0.0. Nothing was run."
            )

    if kind == "mopd":
        for pkg, msg in (
            (
                "aiohttp",
                "transform.kind: mopd requires aiohttp>=3.9 for TRL's async rollout worker, "
                f"which is not installed here. Install with {install_command('rl')}. Nothing was run.",
            ),
            (
                "vllm",
                "transform.kind: mopd requires vLLM for asynchronous student and teacher serving, "
                f"which is not installed here. Install with {install_command('vllm')}. Nothing was run.",
            ),
            (
                "kernels",
                "transform.kind: mopd requires the Hugging Face `kernels` package "
                "(TRL's AsyncDistillationTrainer loads Hub flash-attn3/flash-attn4 kernels "
                "for padding-free packed distillation; bare `flash_attn` is not sufficient). "
                f"Install with `uv pip install kernels` or {install_command('cuda')}. Nothing was run.",
            ),
        ):
            if importlib.util.find_spec(pkg) is None:
                raise FlowError(msg)
        if settings.use_liger_kernel or bool(recipe.trainer_args.get("use_liger_kernel", False)):
            raise FlowError(
                "transform.kind: mopd requires training.use_liger_kernel: false "
                "(TRL's AsyncDistillationTrainer does not support Liger kernels). Nothing was run."
            )
        if (
            torch_mod.cuda.is_available()
            and not getattr(torch_mod.version, "hip", None)
            and torch_mod.cuda.device_count() > 0
        ):
            oldest = min(
                torch_mod.cuda.get_device_capability(i)
                for i in range(torch_mod.cuda.device_count())
            )
            if oldest < (9, 0):
                raise FlowError(
                    "transform.kind: mopd uses TRL AsyncDistillationTrainer's Hub "
                    "flash-attn3/flash-attn4 kernels, which require Hopper or newer NVIDIA GPUs "
                    f"(CUDA compute capability >= 9.0), and this GPU is SM {oldest[0]}.{oldest[1]}. "
                    "Use local on-policy distillation (transform.kind: distill with "
                    "training.distill_on_policy: true) on older GPUs. Nothing was run."
                )

    skald_cards_dir = getattr(transform, "skald_skill_cards_dir", None)
    skald_dir_clean = skald_cards_dir.strip() if isinstance(skald_cards_dir, str) else ""
    if (
        (bool(getattr(transform, "skald_enabled", False)) or bool(skald_dir_clean))
        and skald_dir_clean
        and not skald_dir_clean.startswith("$")
        and skald_dir_clean != "__company_brain_skills__"
    ):
        from actuator.harness.skald import load_and_validate_skill_cards

        load_and_validate_skill_cards(
            skald_dir_clean, target_acl_scope=getattr(transform, "acl_scope", None)
        )

    uni_mopd_adapters = getattr(transform, "uni_mopd_init_adapters", ()) or ()
    if uni_mopd_adapters:
        uni_method = (
            str(getattr(transform, "uni_mopd_merge_method", "svd") or "svd").strip().lower()
        )
        uni_rank = getattr(transform, "uni_mopd_target_rank", None)
        if uni_rank is None and recipe.lora is not None:
            uni_rank = int(recipe.lora.r)
        validate_uni_mopd_adapters(
            uni_mopd_adapters,
            expected_base_model=str(recipe.model),
            target_acl_scope=getattr(transform, "acl_scope", None),
            method=uni_method,
            svd_rank=uni_rank if uni_method == "svd" else None,
        )


def _refuse_multi_teacher_columns(recipe: ApplianceRecipe) -> None:
    """Refuse local multi-teacher distill/MOPD datasets lacking a ``teacher_id`` column."""
    from actuator.data.rows import DataRefusal, _iter_raw
    from actuator.recipes.pipeline import FlowError, local_dataset_path

    kind = recipe.transform.kind
    transform = recipe.transform
    mt_map = getattr(transform, "teacher_models", None)
    if not (
        kind in ("distill", "mopd")
        and isinstance(mt_map, Mapping)
        and len(mt_map) >= 2
        and isinstance(transform.dataset, str)
        and transform.dataset.strip()
        and not transform.dataset.strip().startswith("$")
    ):
        return
    try:
        local_ds = local_dataset_path(transform.dataset)
    except FlowError:
        local_ds = None
    if not (
        local_ds is not None
        and local_ds.is_file()
        and local_ds.suffix.lower() in (".jsonl", ".json", ".parquet", ".csv")
    ):
        return
    inspected_cols: set[str] | None = None
    if local_ds.suffix.lower() == ".parquet":
        try:
            import pyarrow.parquet as pq

            inspected_cols = set(pq.ParquetFile(local_ds).schema_arrow.names)
        except (ImportError, OSError, ValueError):
            inspected_cols = None
    if inspected_cols is None:
        try:
            first_row = next(_iter_raw(local_ds), None)
        except (DataRefusal, OSError):
            first_row = None
        if isinstance(first_row, Mapping):
            inspected_cols = {str(k) for k in first_row}
    if inspected_cols is not None and "teacher_id" not in inspected_cols:
        raise FlowError(
            f"Multi-teacher {kind} (transform.teacher_models with {len(mt_map)} "
            f"teachers) requires a 'teacher_id' column in local dataset {local_ds} "
            f"matching keys {list(mt_map)}; found columns {sorted(inspected_cols)}. "
            "Add a 'teacher_id' column or switch to single transform.teacher_model. "
            "Nothing was run."
        )


def _refuse_teacher_vocab_mismatch(
    recipe: ApplianceRecipe, auto_config_cls: Any, *, read_hub: bool
) -> None:
    """Refuse distillation teachers whose vocabulary or ``vocab_size`` differs from the student."""
    from actuator.adapters.loading import loaders
    from actuator.adapters.trl._appliance_load import (
        _is_packed_gguf_recipe,
        _load_model_config,
        _tokenizer,
    )
    from actuator.recipes.pipeline import FlowError
    from actuator.recipes.schema import hub_source, resolve_distill_teacher

    kind = recipe.transform.kind
    transform = recipe.transform
    teachers_to_check: list[tuple[str, str]] = []
    if kind in ("distill", "mopd"):
        teacher_models_map = getattr(transform, "teacher_models", None)
        if isinstance(teacher_models_map, Mapping) and teacher_models_map:
            for tid, raw_teacher in teacher_models_map.items():
                resolved_teacher = resolve_distill_teacher(str(raw_teacher), recipe.model)
                if resolved_teacher is not None:
                    teachers_to_check.append((f"transform.teacher_models.{tid}", resolved_teacher))
        elif transform.teacher_model is not None:
            resolved_teacher = resolve_distill_teacher(transform.teacher_model, recipe.model)
            if resolved_teacher is not None:
                teachers_to_check.append(("transform.teacher_model", resolved_teacher))

    teachers_to_check = [
        (label, t_id)
        for label, t_id in teachers_to_check
        if not (
            t_id == recipe.model and (recipe.tokenizer is None or recipe.tokenizer == recipe.model)
        )
    ]
    if not teachers_to_check:
        return

    def vocabulary(
        key: str,
        tokenizer_id: str,
        model_id: str,
        *,
        is_student: bool = False,
        **shared: Any,
    ) -> tuple[dict[str, int], int] | None:
        (tok, tok_rev), (cfg, cfg_rev) = hub_source(tokenizer_id), hub_source(model_id)
        tokenizers = loaders("distill", None)[1]
        local_only = {"local_files_only": True} if not read_hub else {}
        try:
            if is_student:
                config = _load_model_config(recipe, read_hub=read_hub).get_text_config()
                vocab = _tokenizer(recipe, images=False, read_hub=read_hub).get_vocab()
            else:
                config = auto_config_cls.from_pretrained(
                    cfg, revision=cfg_rev, **local_only, **shared
                ).get_text_config()
                vocab = tokenizers.from_pretrained(
                    tok, revision=tok_rev, **local_only, **shared
                ).get_vocab()
        except OSError as exc:
            if not read_hub or (
                is_student
                and _is_packed_gguf_recipe(recipe)
                and recipe.gguf_file
                and not Path(cfg).expanduser().exists()
            ):
                return None
            reason = " ".join(str(exc).split())
            raise FlowError(
                f"{key}: {model_id!r} cannot be read here ({reason}). Nothing was run."
            ) from None
        return vocab, config.vocab_size

    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    student = vocabulary(
        "model", recipe.tokenizer or recipe.model, recipe.model, is_student=True, **shared
    )
    if student is None:
        return
    for label, teacher_id in teachers_to_check:
        taught = vocabulary(label, teacher_id, teacher_id)
        if taught is not None and student != taught:
            raise FlowError(
                f"{label}: {teacher_id!r} has a different tokenizer vocabulary or "
                f"vocab_size from the student {recipe.model!r}. Distillation here is token-level "
                f"KL and does not implement cross-tokenizer distillation. Nothing was run."
            )


def refuse_unavailable(recipe: ApplianceRecipe, *, read_hub: bool = True) -> None:
    """Refuse hardware, engine, model, dataset, and lever incompatibilities before spending."""
    try:
        import torch
        from transformers import AutoConfig
    except ModuleNotFoundError:
        from actuator import engine

        raise engine.refusal("trl") from None
    if recipe.trainer_settings.engine == "unsloth":
        from actuator.adapters.trl.unsloth import checked_elsewhere

        if checked_elsewhere(recipe, read_hub=read_hub):
            return

    from actuator.adapters.inference.transformers import model_config
    from actuator.adapters.loading import loaders
    from actuator.adapters.trl._appliance_load import _set_expandable_segments
    from actuator.adapters.trl.environments import task_set_unavailable, tools_unavailable
    from actuator.adapters.trl.methods import template_tokens_problem, vllm_weights_unavailable
    from actuator.probes.reward import _entries
    from actuator.recipes.pipeline import FlowError, refuse_incompatible
    from actuator.recipes.schema import hub_source

    refuse_incompatible(recipe)
    resolved_vllm_sharing = resolve_vllm_weight_sharing(recipe, read_hub=read_hub)
    if read_hub:
        if resolved_vllm_sharing == "sleep":
            _set_expandable_segments(False)
        elif recipe.trainer_settings.expandable_segments is not None:
            _set_expandable_segments(recipe.trainer_settings.expandable_segments)
    launched_processes(recipe)
    if recipe.trainer_settings.route_flagged is not None:
        from actuator.adapters.trl.graft import validate_graft_runtime

        validate_graft_runtime(recipe)
    present = {
        "cpu": True,
        "mps": torch.backends.mps.is_available(),
        "cuda": torch.cuda.is_available(),
    }
    for key, device in (
        ("training.device", recipe.trainer_settings.device),
        ("evaluation.device", getattr(recipe.evaluation, "device", None)),
    ):
        if device is not None and not present[device]:
            raise FlowError(
                f"{key}: {device!r} is not available on this machine; declare a device it "
                f"has. Nothing was run."
            )
    devices = {appliance_device(recipe), getattr(recipe.evaluation, "device", None)}
    compiler = "CC" in os.environ or shutil.which("gcc") or shutil.which("clang")
    if "cuda" in devices and not compiler and importlib.util.find_spec("triton") is not None:
        from triton.backends.nvidia.driver import CudaUtils

        CudaUtils()
    _refuse_unavailable_levers(recipe, read_hub=read_hub)
    _refuse_image_rows(recipe, read_hub=read_hub)
    _refuse_quantized_base(recipe, read_hub=read_hub)
    for entry, _ in _entries(recipe.transform.reward) if recipe.transform.reward else ():
        if entry.startswith("rm:"):
            source, revision = hub_source(entry.removeprefix("rm:").strip())
            try:
                config = model_config(source, revision=revision, local_files_only=not read_hub)[0]
            except OSError as exc:
                if isinstance(exc.__cause__ or exc.__context__, ValueError):
                    raise
                continue
            cls = loaders("reward", config)[0]
            if type(config) not in cls._model_mapping:
                cls.from_pretrained(source, config=config)
    _refuse_untemplated_conversations(recipe, read_hub=read_hub)
    _refuse_assistant_only_loss(recipe, read_hub=read_hub)
    problem = (
        task_set_unavailable(recipe)
        or tools_unavailable(recipe, read_hub=read_hub)
        or template_tokens_problem(recipe, read_hub=read_hub)
        or vllm_weights_unavailable(recipe, read_hub=read_hub)
    )
    if problem:
        raise FlowError(f"{problem} Nothing was run.")
    _refuse_distill_and_rl_modes(recipe, torch)
    _refuse_multi_teacher_columns(recipe)
    _refuse_teacher_vocab_mismatch(recipe, AutoConfig, read_hub=read_hub)


def _refuse_image_rows(recipe: ApplianceRecipe, *, read_hub: bool = True) -> None:
    """Refuse image-carrying rows before spending compute when an unsupported setting is declared."""
    if not _images(recipe, read_hub=read_hub):
        return
    from actuator.recipes.pipeline import FlowError

    try:
        _classes(recipe, images=True, read_hub=read_hub)
    except OSError:
        if read_hub:
            raise
        if recipe.transform.kind not in VLM_SUPPORTED_KINDS:
            supported = ", ".join(sorted(VLM_SUPPORTED_KINDS))
            raise FlowError(
                f"transform.kind: {recipe.transform.kind}: rows with images train with "
                f"{supported} through TRL's vision path, and {recipe.model} was asked to train "
                f"on them by {recipe.transform.kind}. Switch transform.kind to one of "
                f"{supported}, or train {recipe.transform.kind} on rows without images. Nothing "
                f"was run."
            ) from None
    settings = recipe.trainer_settings
    if settings.chat_template is not None:
        raise FlowError(
            f"training.chat_template: {settings.chat_template} is cloned onto the model's "
            f"tokenizer, and rows with images are encoded by the model's processor, which TRL "
            f"does not clone a template onto. Remove training.chat_template and train on the "
            f"model's own template. Nothing was run."
        )
    declared = [
        key
        for key, on in (
            ("training.packing", settings.packing),
            ("training.padding_free", settings.padding_free),
            ("training.assistant_only_loss: true", settings.assistant_only_loss is True),
            (
                "trainer_args.truncation_mode: keep_end",
                recipe.trainer_args.get("truncation_mode") == "keep_end"
                and settings.max_length is not None,
            ),
        )
        if on
    ]
    if declared:
        raise FlowError(
            f"{', '.join(declared)}: these rows carry images, and TRL's vision path, which trains "
            f"them, does not take {'this setting' if len(declared) == 1 else 'these settings'}. "
            f"Remove {'it' if len(declared) == 1 else 'them'} from the recipe, or train on rows "
            f"without images. Nothing was run."
        )


def _refuse_stored_4bit_base(recipe: ApplianceRecipe, quantized: Any) -> None:
    """Validate constraints specific to pre-quantized bitsandbytes 4-bit checkpoints."""
    from actuator.adapters.trl._appliance_load import _nf4
    from actuator.recipes.pipeline import FlowError

    stored_type = (
        quantized.get("bnb_4bit_quant_type", "fp4")
        if isinstance(quantized, dict)
        else getattr(quantized, "bnb_4bit_quant_type", "fp4")
    )
    scheme = recipe.trainer_settings.qat_scheme
    fp8_mode = recipe.trainer_settings.fp8_training
    problem: str | None = None
    if recipe.lora is None:
        problem = (
            "lora: a model stored in 4 bits trains a LoRA adapter on its 4-bit layers, and "
            "this recipe trains no adapter. Add lora: {}"
        )
    elif recipe.quantization is not None and recipe.quantization != stored_type:
        problem = (
            f"quantization: {recipe.quantization}: the checkpoint's own 4-bit quantization "
            f"is {stored_type}, and it governs. Remove quantization: {recipe.quantization}"
        )
    elif scheme is not None:
        problem = (
            f"training.qat_scheme: {scheme} trains full-precision weights against a "
            f"quantization, and this checkpoint is stored in 4 bits. Train the original, "
            f"unquantized model, or remove the QAT scheme"
        )
    elif fp8_mode is not None:
        problem = (
            f"training.fp8_training: {fp8_mode} requires 16-bit weights, and this checkpoint "
            f"is stored in 4 bits. Train the original, unquantized model, or remove "
            f"training.fp8_training"
        )
    elif recipe.trainer_settings.lora_merge_aware == "bf16":
        problem = (
            "training.lora_merge_aware: bf16 requires 16-bit base weights, and this "
            "checkpoint is stored in 4-bit; disable lora_merge_aware or use a 16-bit base "
            "model"
        )
    else:
        devices = {appliance_device(recipe), getattr(recipe.evaluation, "device", None)}
        elsewhere = sorted(device for device in devices - {None, "cuda"})
        if elsewhere:
            problem = (
                f"bitsandbytes' 4-bit layers load on CUDA only, and this run trains or "
                f"measures on {' and '.join(map(repr, elsewhere))}. Run on a CUDA machine, "
                f"or train the original, unquantized model"
            )
        else:
            from transformers.quantizers import AutoHfQuantizer

            try:
                AutoHfQuantizer.from_config(_nf4(recipe)).validate_environment(device_map=None)
            except (ImportError, RuntimeError, ValueError) as exc:
                problem = (
                    f"{str(exc).rstrip('.')}. The cuda extra installs bitsandbytes on "
                    f"Linux: {install_command('cuda')}"
                )
    if problem:
        raise FlowError(
            f"{problem}; model: {recipe.model} is stored in bitsandbytes 4-bit. Nothing was run."
        )


def _refuse_quantized_base(recipe: ApplianceRecipe, *, read_hub: bool = True) -> None:
    """Validate pre-quantized base checkpoints (MXFP4, bitsandbytes 4-bit, MLX 4-bit) before spend."""
    from transformers import AutoConfig

    from actuator.adapters.loading import MXFP4, loaders, stored_in_4bit
    from actuator.adapters.trl._appliance_load import (
        _is_packed_gguf_recipe,
        _register_custom_models,
    )
    from actuator.eval.spec import lm_eval_task
    from actuator.recipes.pipeline import FlowError
    from actuator.recipes.schema import hub_source

    if _is_packed_gguf_recipe(recipe):
        return
    _register_custom_models()
    source, revision = hub_source(recipe.model)
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    try:
        try:
            config = AutoConfig.from_pretrained(
                source, revision=revision, local_files_only=True, **shared
            )
        except OSError:
            if not read_hub:
                return
            config = AutoConfig.from_pretrained(source, revision=revision, **shared)
    except OSError as exc:
        if isinstance(exc.__cause__ or exc.__context__, ValueError):
            raise
        return
    cls = loaders(recipe.transform.kind, config)[0]
    if not (
        type(config) in cls._model_mapping
        or cls.__name__ in getattr(config, "auto_map", {})
        or _images(recipe, read_hub=read_hub)
    ):
        cls.from_pretrained(source, config=config)
    quantized = getattr(config, "quantization_config", None)
    if not quantized:
        return
    method = quantized.get("quant_method") if isinstance(quantized, dict) else None
    engine = recipe.trainer_settings.engine
    if engine == "mlx" and (method == MXFP4 or stored_in_4bit(config)):
        raise FlowError(
            f"model: {recipe.model} is stored quantized ({method or 'bitsandbytes 4-bit'}), "
            f"which training.engine: mlx does not load. Train it with training.engine: actuator, "
            f"trl or unsloth, on a CUDA machine. Nothing was run."
        )
    if engine == "mlx":
        from actuator.adapters.mlx import effective_mlx_export_mode, is_prequantized_mlx_config

        cfg_dict = config.to_dict() if hasattr(config, "to_dict") else {}
        if is_prequantized_mlx_config(cfg_dict):
            effective_mlx_export_mode(recipe, read_hub=read_hub)
            return
    stored = (
        "MXFP4" if method == MXFP4 else "bitsandbytes 4-bit" if stored_in_4bit(config) else None
    )
    if (
        stored is not None
        and recipe.evaluation is not None
        and recipe.evaluation.vllm
        and any(lm_eval_task(entry.probe) is not None for entry in recipe.preserve)
    ):
        raise FlowError(
            f"evaluation.vllm: model: {recipe.model} is stored in {stored}, and lm-eval's vLLM "
            f"backend loads it as it is stored, so the original would be scored in 4 bits "
            f"against a full-precision trained model. Switch evaluation.vllm off: the "
            f"transformers measurement scores it in full precision. Nothing was run."
        )
    if method == MXFP4:
        if engine == "unsloth" and recipe.quantization is None:
            raise FlowError(
                f"model: {recipe.model} is stored in MXFP4, which training.engine: unsloth trains "
                f"in 4 bits, as Unsloth's own notebook loads it. Add quantization: nf4, or train "
                f"it in 16 bits with training.engine: actuator or trl. Nothing was run."
            )
        return
    if stored_in_4bit(config):
        _refuse_stored_4bit_base(recipe, quantized)
        return
    how = f"{method} quantization" if method else "a quantization_config in its config.json"
    raise FlowError(
        f"model: {recipe.model} is stored already quantized ({how}), and Actuator merges the "
        f"trained adapter into full-precision weights for the model it checks and exports, "
        f"which a quantized checkpoint cannot give. Train the original, unquantized model, and "
        f"add quantization: nf4 to hold it in 4 bits while it trains. Nothing was run."
    )


def _refuse_untemplated_conversations(recipe: ApplianceRecipe, *, read_hub: bool = True) -> None:
    """Refuse conversational datasets on models whose tokenizer has no chat template."""
    if not recipe.transform.dataset:
        return
    from trl.data_utils import is_conversational, is_conversational_from_value

    from actuator.recipes.pipeline import FlowError, local_dataset_path

    path = local_dataset_path(recipe.transform.dataset)
    if path is None:
        if not read_hub:
            return
        from actuator.data.rows import load_hub

        hub = load_hub(recipe.transform.dataset)
        first = hub[0] if len(hub) else None
    elif path.is_file():
        rows = _read_file(recipe, path)[0]
        first = rows[0] if rows else None
    else:
        return
    if not isinstance(first, dict) or not (
        is_conversational(first) or is_conversational_from_value(first)
    ):
        return
    try:
        if has_chat_template(recipe, read_hub=read_hub):
            return
    except (OSError, ValueError):
        return
    raise FlowError(
        f"transform.dataset: the rows are conversations (the turns of a chat), and "
        f"{recipe.tokenizer or recipe.model} has no chat template to lay their turns out with "
        f"(a base model rather than a chat one). Choose an instruct (chat) model, or give the "
        f"rows as prompt and completion or as plain text. Nothing was run.",
        code="no_chat_template",
        facts={"model": recipe.tokenizer or recipe.model},
        remedies=({"choose": "model"}, {"choose": "data"}),
    )


def _refuse_assistant_only_loss(recipe: ApplianceRecipe, *, read_hub: bool = True) -> None:
    """Refuse ``training.assistant_only_loss: true`` where TRL cannot mask assistant turns."""
    if not recipe.trainer_settings.assistant_only_loss:
        return
    from actuator.adapters.trl._appliance_build import _assistant_only_loss
    from actuator.adapters.trl._appliance_load import _is_packed_gguf_recipe, _tokenizer

    if read_hub:
        try:
            tokenizer = _tokenizer(recipe, images=False)
        except OSError:
            from actuator.recipes.schema import hub_source

            if (
                _is_packed_gguf_recipe(recipe)
                and recipe.gguf_file
                and not Path(hub_source(recipe.model)[0]).expanduser().exists()
            ):
                return
            raise
        dataset = load_dataset_for(recipe)
        _assistant_only_loss(recipe, tokenizer, dataset, refusal="Nothing was run.")
        return
    if not recipe.transform.dataset:
        return
    from actuator.recipes.pipeline import local_dataset_path

    path = local_dataset_path(recipe.transform.dataset)
    if path is None or not path.is_file():
        return
    rows = _read_file(recipe, path)[0]
    if not rows:
        return
    try:
        tokenizer = _tokenizer(recipe, images=False, read_hub=False)
    except OSError:
        return
    first = rows[0]
    if isinstance(first, Mapping):
        shape = _text_prompt_shape(first)
        if shape is not None and frames_as_chat(recipe, read_hub=False):
            from actuator.data.rows import conversational

            first = conversational(dict(first), shape)
    _assistant_only_loss(recipe, tokenizer, [first], refusal="Nothing was run.")


def _refuse_engine_and_passthrough_levers(recipe: ApplianceRecipe, *, read_hub: bool) -> None:
    """Validate engine availability, vLLM, mergekit, passthrough args, QAT/FP8, and init_adapter."""
    from actuator.adapters.trl.methods import lora_args_problem
    from actuator.recipes.pipeline import FlowError

    settings = recipe.trainer_settings
    if settings.engine == "unsloth":
        from actuator.adapters.trl.unsloth import (
            REMEDIES,
            environment_problem,
            unsloth_unavailable,
        )

        why_not = (
            unsloth_unavailable(recipe) if read_hub else unsloth_unavailable(recipe, read_hub=False)
        )
        if why_not:
            from actuator import engine

            if engine.machine() != "cuda":
                raise engine.unrunnable("unsloth")
            missing = environment_problem() is not None
            again = missing and importlib.util.find_spec("unsloth") is not None
            raise FlowError(
                f"training.engine: unsloth: {why_not} Nothing was run.",
                code="addon_missing" if missing else None,
                facts=(
                    {"addon": "unsloth", **({"again": True} if again else {})} if missing else {}
                ),
                remedies=REMEDIES if missing else (),
            )
    if settings.use_vllm:
        from actuator.adapters.trl.methods import vllm_unavailable

        why_not = vllm_unavailable()
        if why_not:
            raise FlowError(f"training.use_vllm: {why_not} Nothing was run.")
    if recipe.transform.merge_back is not None and importlib.util.find_spec("mergekit") is None:
        raise FlowError(
            "transform.merge_back: merging needs the [merge] extra (mergekit is not installed): "
            f"install Model Merging from the app, or run {install_command('merge')}. "
            "Nothing was run.",
            code="addon_missing",
            facts={"addon": "merge"},
            remedies=({"addon": "merge"}, {"command": install_command("merge")}),
        )
    if recipe.trainer_args:
        from dataclasses import fields

        from actuator.recipes.schema import trainer_args_problem

        config = _config_class(recipe)
        coerced_trainer = coerce_dataclass_scalars(recipe.trainer_args, config)
        checked_trainer = (
            recipe.model_copy(update={"trainer_args": coerced_trainer})
            if coerced_trainer != recipe.trainer_args
            else recipe
        )
        allowed_fields = {f.name for f in fields(config)}
        config_label = config.__name__
        if recipe.transform.kind == "grpo":
            from actuator.adapters.trl.environments import trains_on_harness

            if trains_on_harness(recipe):
                from trl.experimental.async_grpo import AsyncGRPOConfig

                allowed_fields |= {f.name for f in fields(AsyncGRPOConfig)}
                config_label = f"{config.__name__}/AsyncGRPOConfig"
        elif recipe.transform.kind == "mopd":
            allowed_fields |= {"vllm_max_model_length", "vllm_gpu_memory_utilization"}
        problem = trainer_args_problem(checked_trainer, allowed_fields, config=config_label)
        if problem:
            raise FlowError(f"{problem}. Nothing was run.")
    checked_lora = recipe
    if recipe.lora_args:
        from peft import LoraConfig

        coerced_lora = coerce_dataclass_scalars(recipe.lora_args, LoraConfig)
        if coerced_lora != recipe.lora_args:
            checked_lora = recipe.model_copy(update={"lora_args": coerced_lora})
    for problem in (
        lora_args_problem(checked_lora),
        passthrough_problem(recipe),
        _qat_problem(recipe),
        _fp8_training_problem(recipe),
    ):
        if problem:
            raise FlowError(f"{problem.rstrip('.')}. Nothing was run.")
    if recipe.transform.init_adapter_path is not None:
        from actuator.recipes.memory import validate_init_adapter_envelope

        validate_init_adapter_envelope(recipe.transform.init_adapter_path, recipe)


def _refuse_cuda_and_optim_levers(recipe: ApplianceRecipe, *, read_hub: bool) -> None:
    """Validate CUDA-only levers, bitsandbytes, Liger, padding-free, optimizer, and LR schedule."""
    from actuator.adapters.trl._appliance_load import _is_packed_gguf_recipe, _nf4
    from actuator.adapters.trl.vllm_placement import is_sequential_vllm
    from actuator.recipes.optimizers import is_actgra_optimizer, is_custom_optimizer
    from actuator.recipes.pipeline import FlowError
    from actuator.recipes.schema import offload_layers_active

    settings = recipe.trainer_settings
    nf4 = recipe.quantization == "nf4"
    cuda_only = [
        name
        for name, on in (
            ("quantization: nf4", nf4),
            ("training.fp8_training", settings.fp8_training is not None),
            ("training.experts_in_4bit", settings.experts_in_4bit is True),
            ("training.ple_cpu_offload", settings.ple_cpu_offload is True),
            ("training.cpu_offload_activations", settings.cpu_offload_activations is True),
            ("training.offload_layers", offload_layers_active(settings.offload_layers)),
            ("training.engram_offload", settings.engram_offload in ("gpu", "ram", "ssd")),
            ("training.gguf_packed", _is_packed_gguf_recipe(recipe)),
            ("training.use_liger_kernel", settings.use_liger_kernel),
            ("training.padding_free", settings.padding_free),
            ("training.activation_offloading", settings.activation_offloading),
            ("training.expandable_segments", settings.expandable_segments),
            ("transform.kind: mopd", recipe.transform.kind == "mopd"),
        )
        if on
    ]
    device = appliance_device(recipe)
    if cuda_only and device != "cuda":
        raise FlowError(
            f"{', '.join(cuda_only)}: CUDA only (bitsandbytes' 4-bit layers, Liger's Triton "
            f"kernels, FlashAttention, TRL's offloading streams, the CUDA allocator's "
            f"expandable segments), and this run trains on {device!r}. Switch it off, or run "
            f"on a CUDA machine. Nothing was run."
        )
    if settings.cpu_offload_activations:
        if offload_layers_active(settings.offload_layers):
            raise FlowError(
                "training.cpu_offload_activations cannot combine with training.offload_layers "
                "because 3-tier layer streaming manages its own layer-boundary checkpointing. "
                "Disable one of the two. Nothing was run."
            )
        try:
            _normalize_cpu_offload_checkpoint_args(recipe.trainer_args or {})
        except ActuatorRefusal as exc:
            raise FlowError(f"{exc} Nothing was run.") from None
    if is_sequential_vllm(settings.vllm_mode, use_vllm=settings.use_vllm) and (
        settings.select_best
        or settings.early_stopping_patience is not None
        or (recipe.trainer_args or {}).get("load_best_model_at_end") is True
    ):
        raise FlowError(
            "training.vllm_mode: sequential does not support training.select_best, "
            "training.early_stopping_patience, or trainer_args.load_best_model_at_end. "
            "Remove them or switch to training.vllm_mode: colocate or server. Nothing was run."
        )
    if nf4 or settings.experts_in_4bit is True:
        from transformers.quantizers import AutoHfQuantizer

        try:
            AutoHfQuantizer.from_config(_nf4(recipe)).validate_environment(device_map=None)
        except (ImportError, RuntimeError, ValueError) as exc:
            label = (
                "quantization: nf4"
                if recipe.quantization is not None
                else "training.experts_in_4bit"
            )
            raise FlowError(
                (
                    f"{label}: {exc} The cuda extra installs it on Linux: "
                    f"{install_command('cuda')}. Nothing was run."
                )
            ) from None
    shared = {k: v for k, v in recipe.model_args.items() if k == "trust_remote_code"}
    if (
        read_hub
        and not _is_packed_gguf_recipe(recipe)
        and (settings.use_liger_kernel or (settings.padding_free and settings.engine == "actuator"))
    ):
        from transformers import AutoConfig

        from actuator.recipes.schema import hub_source

        source, revision = hub_source(recipe.model)
        try:
            AutoConfig.from_pretrained(source, revision=revision, **shared)
        except Exception as exc:
            if plain_error(exc) is not None:
                raise
            logger.debug("Config pre-check deferred for %s: %s", recipe.model, exc)
    if settings.use_liger_kernel and not is_actgra_optimizer(settings.optim):
        why_not = liger_unavailable(
            recipe.model, read_hub=read_hub, gguf_file=recipe.gguf_file, **shared
        )
        if why_not:
            raise FlowError(
                f"training.use_liger_kernel: {why_not}. Switch it off, or run where it can. "
                f"Nothing was run."
            )
    if settings.padding_free and settings.engine != "unsloth":
        why_not = padding_free_unavailable(
            engine=settings.engine,
            model=recipe.model,
            read_hub=read_hub,
            gguf_file=recipe.gguf_file,
            **shared,
        )
        if why_not:
            raise FlowError(f"training.padding_free: {why_not} Nothing was run.")
    if settings.optim is not None and not is_custom_optimizer(settings.optim):
        from transformers import Trainer, TrainingArguments

        try:
            Trainer.get_optimizer_cls_and_kwargs(
                TrainingArguments(optim=settings.optim, report_to=[])
            )
        except (ImportError, ValueError) as exc:
            raise FlowError(f"training.optim: {exc} Nothing was run.") from None
    if settings.lr_scheduler_type is not None:
        from transformers import SchedulerType

        names = [schedule.value for schedule in SchedulerType]
        if settings.lr_scheduler_type not in names:
            raise FlowError(
                f"training.lr_scheduler_type: {settings.lr_scheduler_type!r} is not a schedule "
                f"transformers has; it has {', '.join(names)}. Nothing was run."
            )


def _refuse_unavailable_levers(recipe: ApplianceRecipe, *, read_hub: bool = True) -> None:
    """Validate engine, passthrough, CUDA, kernel, optimizer, and schedule levers."""
    _refuse_engine_and_passthrough_levers(recipe, read_hub=read_hub)
    _refuse_cuda_and_optim_levers(recipe, read_hub=read_hub)
