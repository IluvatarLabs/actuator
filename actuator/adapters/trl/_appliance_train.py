"""Assembling a run's trainer: TRL's arguments, the model and rows, callbacks, hooks, teardown."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import os
import tempfile
import time
import traceback
import types
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from transformers import EarlyStoppingCallback, PrinterCallback, set_seed
from transformers.integrations import is_fsdp_enabled
from transformers.trainer_pt_utils import AcceleratorConfig
from trl import SFTConfig
from trl.trainer import utils as trl_utils

from actuator.adapters import sparse_attn as sa
from actuator.adapters.trl import environments, progress
from actuator.adapters.trl._appliance_data import (
    _classes,
    _images,
    coerce_dataclass_scalars,
    dev_dataset_for,
    load_dataset_for,
)
from actuator.adapters.trl._appliance_load import (
    _apply_vocab_adapt,
    _install_device_move_guard,
    _is_streamed_gguf_grpo,
    _load_model,
    _model_options,
    _output_dir,
    _preflight_vocab_adapt_tokenizer,
    _tokenizer,
)
from actuator.adapters.trl._appliance_runtime import (
    _config_class,
    _config_fields,
    _fp8_restore_callback,
    _qat_callback,
    appliance_device,
    appliance_dtype,
    offload_checkpoint_args,
)
from actuator.adapters.trl._methods_lora import embedding_layers_problem
from actuator.adapters.trl._methods_trainers import Build, build
from actuator.adapters.trl.antidoom import without_doom_loops
from actuator.adapters.trl.fastpath import compile as _compile_mod
from actuator.adapters.trl.fastpath import install
from actuator.adapters.trl.fastpath._patch import base_of
from actuator.adapters.trl.fastpath.actgra import (
    ActGRAConfig,
    prepare_actgra_model,
    uninstall_actgra,
)
from actuator.adapters.trl.fastpath.checkpoint import install_cpu_offload_activations
from actuator.adapters.trl.fastpath.gguf_packed import is_gguf_output_head
from actuator.adapters.trl.fastpath.layer_stream import install_layer_stream, uninstall_layer_stream
from actuator.adapters.trl.fastpath.loss import packed_chunked_fused_outputs
from actuator.adapters.trl.fastpath.moe import patch_chunked_moe_mlp, unpatch_chunked_moe_mlp
from actuator.adapters.trl.methods import name_as_recipe
from actuator.adapters.trl.progress import ROWS, RouterConfigCallback
from actuator.adapters.trl.unsloth import load
from actuator.adapters.trl.vllm_shared import (
    check_shared_vllm_alias,
    close_shared_vllm,
    get_shared_vllm_handle,
)
from actuator.audit.spend import active_spend_ledger
from actuator.errors import ActuatorRefusal, plain_error
from actuator.recipes.optimizers import get_custom_optimizer, is_actgra_optimizer
from actuator.recipes.pipeline import FlowError
from actuator.recipes.schema import ApplianceRecipe, offload_layers_active

logger = logging.getLogger(__name__)
_CHUNK = 256


def score_through_packed_head(trainer: Any, kind: str) -> None:
    """Have TRL's per-token log-probability kernel read ``trainer``'s packed output layers.

    TRL hands that kernel the layer's weight, which for packed GGUF is raw blocks only our own
    kernels multiply. Models with a plain output layer keep TRL's kernel."""
    heads = []
    for m in (trainer.model, getattr(trainer, "ref_model", None)):
        h = m.get_output_embeddings() if hasattr(m, "get_output_embeddings") else None
        if h is not None and is_gguf_output_head(h):
            heads.append(weakref.ref(h))
    if not heads:
        return
    plain = trl_utils._ChunkedLogProbFunction

    def apply(hidden: Any, weight: Any, bias: Any, labels: Any, *told: Any) -> Any:
        head = None
        for ref in heads:
            candidate = ref()
            if candidate and candidate.weight is weight:
                head = candidate
                break
        if head is None:
            return plain.apply(hidden, weight, bias, labels, *told)
        temp, _, softcap, scale, outputs, support_ids, score_ids = told
        if support_ids is not None or score_ids is not None or "log_sum_sq_probs" in outputs:
            raise ActuatorRefusal(
                "Packed GGUF weights cannot score top-k/top-p supports, chosen token ids or "
                "squared probabilities.",
                code="compat_conflict",
            )
        if not len(hidden):
            none = hidden.float().sum(-1)
            return none, none.detach(), None, none.detach(), none.detach().bool(), None
        grads = torch.is_grad_enabled()
        wanted = () if (kind in ("dpo", "kto") and head.training and not grads) else outputs
        log_probs, entropy, top1, mean = packed_chunked_fused_outputs(
            head,
            hidden,
            labels,
            softcap=softcap,
            temperature=temp,
            logit_scale=scale,
            chunk_size=_CHUNK,
            compute_entropy="entropy" in wanted,
            compute_top1="is_top1" in wanted,
            compute_mean_logits="mean_logits" in wanted,
            differentiable_entropy=kind == "grpo" and grads,
        )
        return log_probs, entropy, None, mean, top1, None

    trl_utils._ChunkedLogProbFunction = types.SimpleNamespace(apply=apply)


_LIGER_KERNELS = (
    "rope",
    "cross_entropy",
    "fused_linear_cross_entropy",
    "rms_norm",
    "swiglu",
    "geglu",
    "layer_norm",
    "relu_squared",
)
_STOCK = ("optim", "weight_decay", "warmup_steps", "lr_scheduler_type", "logging_steps")


# --- TRL's arguments ---


def trainer_arguments(recipe: ApplianceRecipe, output_dir: str, budget: int) -> dict[str, Any]:
    """Assemble shared TRL training arguments for ``recipe``."""
    s = recipe.trainer_settings
    device = appliance_device(recipe)
    told = coerce_dataclass_scalars(recipe.trainer_args, _config_class(recipe))
    if is_actgra_optimizer(s.optim) or recipe.vocab_adapt is not None:
        liger = False
        told.pop("use_liger_kernel", None)
    else:
        liger = bool(s.use_liger_kernel)
    samples = recipe.transform.kind == "grpo"
    optional = {
        "gradient_checkpointing": s.gradient_checkpointing,
        "padding_free": (s.padding_free and s.fp8_training is None) or None,
        "activation_offloading": s.activation_offloading or None,
        "optim": "adamw_torch" if get_custom_optimizer(s.optim) else s.optim,
        "weight_decay": s.weight_decay,
        "warmup_steps": s.warmup_ratio,
        "lr_scheduler_type": s.lr_scheduler_type,
        "loss_type": list(s.loss_type) if isinstance(s.loss_type, tuple) else s.loss_type,
        "temperature": recipe.transform.temperature if samples else None,
    }
    saving: dict[str, Any] = {"save_strategy": "no"}
    if s.select_best or s.save_steps:
        every = "steps" if s.save_steps else "epoch"
        saving = {"save_strategy": every, **({"save_steps": s.save_steps} if s.save_steps else {})}
        if s.select_best:
            saving.update(
                eval_strategy=every,
                load_best_model_at_end=True,
                metric_for_best_model="eval_reward" if samples else "eval_loss",
                save_total_limit=1,
                **({"eval_steps": s.save_steps} if s.save_steps else {}),
            )
        if s.save_total_limit is not None:
            saving["save_total_limit"] = s.save_total_limit
    args: dict[str, Any] = {
        **{f.name: f.default for f in dataclasses.fields(SFTConfig) if f.name in _STOCK},
        **{name: value for name, value in optional.items() if value is not None},
        "output_dir": output_dir,
        "per_device_train_batch_size": s.per_device_train_batch_size,
        "gradient_accumulation_steps": s.gradient_accumulation_steps,
        "max_steps": budget,
        "learning_rate": s.learning_rate,
        "use_liger_kernel": liger,
        "disable_tqdm": True,
        "report_to": list(s.report_to),
        "use_cpu": device == "cpu",
        "seed": recipe.run.seed,
        **saving,
    }
    if liger and s.engine == "unsloth":
        args["liger_kernel_config"] = dict.fromkeys(_LIGER_KERNELS, False)
    if s.report_to:
        args["run_name"] = recipe.run.id
    if device == "mps":
        args["dataloader_pin_memory"] = False
    if appliance_dtype(recipe) is not None:
        args.update(bf16=False, fp16=False)
    if s.enable_thinking is not None and "chat_template_kwargs" in _config_fields(recipe):
        args["chat_template_kwargs"] = {"enable_thinking": s.enable_thinking}
    if recipe.lora is not None and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        args["ddp_find_unused_parameters"] = False
    if "logging_nan_inf_filter" in _config_fields(recipe):
        args["logging_nan_inf_filter"] = False
    args.update(told)
    if device == "cuda":
        accelerator = told.get("accelerator_config") or {}
        if isinstance(accelerator, str):
            accelerator = AcceleratorConfig.from_json_file(accelerator).to_dict()
        args["accelerator_config"] = {**accelerator, "non_blocking": True}
    return offload_checkpoint_args(args) if s.cpu_offload_activations else args


# --- The trainer ---


def _check_vision_image_tokens(recipe: ApplianceRecipe, processor: Any, rows: Any) -> None:
    """Refuse images that still exceed ``max_length`` after bounded resizing."""
    from actuator.data.rows.images import fit_row_images, row_image_values

    limit = recipe.trainer_settings.max_length
    if limit is None or rows is None or not len(rows):
        return
    sized = []
    for idx in range(min(len(rows), 512)):
        row = rows[idx]
        if not isinstance(row, dict):
            continue
        fitted = fit_row_images(row, max_length=limit, processor=processor)
        for img in row_image_values(fitted):
            sz = getattr(img, "size", None)
            if isinstance(sz, tuple) and len(sz) == 2:
                sized.append((int(sz[0]) * int(sz[1]), idx, int(sz[0]), int(sz[1]), img))
    ip = getattr(processor, "image_processor", None)
    tok = getattr(processor, "image_token", None)
    for _, idx, w, h, img in sorted(sized, key=lambda x: x[0], reverse=True)[:3]:
        tokens = None
        if ip is not None:
            with contextlib.suppress(Exception):
                grid = ip(images=[img], return_tensors="pt").get("image_grid_thw")
                if grid is not None:
                    tokens = int(
                        (grid.prod(dim=-1) // (int(getattr(ip, "merge_size", 2) or 2) ** 2)).sum()
                    )
        if tokens is None and isinstance(tok, str) and tok:
            with contextlib.suppress(Exception):
                tokens = int(
                    processor(text=tok, images=[img], return_tensors="pt")["input_ids"].shape[-1]
                )
        if tokens is not None and tokens >= limit:
            raise ActuatorRefusal(
                f"Image in row {idx} ({w}x{h}) encodes to {tokens:,} tokens, exceeding "
                f"training.max_length={limit:,}. Resize large images or raise training.max_length.",
                code="image_exceeds_max_length",
                facts={
                    "row": idx,
                    "width": w,
                    "height": h,
                    "image_tokens": tokens,
                    "max_length": limit,
                },
            )


def _wrap_vision_collator(trainer: Any, processor: Any, max_length: int) -> None:
    """Downscale oversized images per batch before the VLM processor encodes them."""
    from actuator.data.rows.images import fit_row_images

    collator = getattr(trainer, "data_collator", None)
    if collator is None or getattr(collator, "_actuator_resizes_images", False):
        return

    def resized(examples: Any) -> Any:
        if isinstance(examples, list):
            examples = [
                fit_row_images(ex, max_length=max_length, processor=processor) for ex in examples
            ]
        return collator(examples)

    resized._actuator_resizes_images = True
    trainer.data_collator = resized


@contextlib.contextmanager
def _peft_failures_named(model: str) -> Any:
    """Say which model it was when PEFT itself cannot attach the adapter."""
    try:
        yield
    except Exception as exc:
        ran = {frame.f_code for frame, _ in traceback.walk_tb(exc.__traceback__)}
        peft = {get_peft_model.__code__, PeftModel.from_pretrained.__func__.__code__}
        if not ran & peft or plain_error(exc) is not None:
            raise
        told = " ".join(str(exc).split())
        raise FlowError(
            f"PEFT cannot attach LoRA on {model}: {told}. Nothing was trained."
        ) from exc


def build_trainer(
    recipe: ApplianceRecipe,
    *,
    run_dir: Path | None = None,
    before_change: Callable[[Any, Any], None] = lambda model, tokenizer: None,
) -> tuple[Any, Any]:
    """Return ``(trainer, tokenizer)`` configured for ``recipe``'s transform and engine.

    ``before_change`` sees the original model and its tokenizer, before anything is added to it."""

    set_seed(recipe.run.seed)
    lora_args = coerce_dataclass_scalars(recipe.lora_args, LoraConfig)
    recipe = recipe.model_copy(update={"lora_args": lora_args})
    images = _images(recipe)
    tokenizer = _tokenizer(recipe, images=images, allow_gguf_download=True)
    if recipe.vocab_adapt is not None:
        _preflight_vocab_adapt_tokenizer(recipe, tokenizer)
    harness = recipe.transform.kind == "grpo" and environments.trains_on_harness(recipe)
    tasks = environments.trains_on_tasks(recipe)
    rows = None
    if not tasks and recipe.transform.dataset is not None:
        rows = load_dataset_for(recipe)
    if images:
        _check_vision_image_tokens(recipe, tokenizer, rows)
    s = recipe.trainer_settings
    if s.engine == "unsloth":
        model = load(recipe, tokenizer, before_change, images=images)
    else:
        model = _load_model(recipe, tokenizer, images=images, rows=rows)
        _compile_mod.snapshot_rotary(model)
        if getattr(model, "_actuator_prevent_device_move", False):
            _install_device_move_guard()
        if is_actgra_optimizer(s.optim):
            prepare_actgra_model(model, ActGRAConfig.from_recipe(recipe, seed=recipe.run.seed))
        before_change(model, tokenizer)
    record: dict[str, Any] = {}
    if recipe.vocab_adapt is not None:
        tokenizer, record["vocab_adapt"] = _apply_vocab_adapt(
            recipe, model, tokenizer, dataset=rows
        )
    if recipe.budget.steps is not None:
        budget = recipe.budget.steps
    else:
        world = max(1, int(os.environ.get("WORLD_SIZE", "1")))
        batch = max(1, s.per_device_train_batch_size * s.gradient_accumulation_steps * world)
        budget = max(
            1,
            round(
                (recipe.budget.epochs or 1.0) * max(1, (1 if rows is None else len(rows)) / batch)
            ),
        )
    rows = without_doom_loops(recipe, rows)
    dev = None
    if s.select_best and not (tasks or harness):
        dev = dev_dataset_for(recipe)
    scratch = tempfile.TemporaryDirectory(
        prefix=f"actuator-{recipe.run.id}-", ignore_cleanup_errors=True
    )
    try:
        folder = _output_dir(recipe, run_dir, scratch.name)
        args = trainer_arguments(recipe, folder, budget)
        router = RouterConfigCallback(model)
        with _peft_failures_named(recipe.model):
            trainer = build(
                Build(recipe, model, tokenizer, rows, dev, args, images=images, record=record)
            )
        limit = s.max_length or getattr(args, "max_length", None)
        if images and limit is not None:
            _wrap_vision_collator(trainer, tokenizer, limit)
        trainer.actuator_recipe = recipe
        trainer.actuator_record = record
        trainer.actuator_scratch = scratch.name
        router.settle()
        trainer.add_callback(router)
        _add_callbacks(recipe, trainer, run_dir)
        _install_hooks(recipe, trainer)
    except BaseException:
        scratch.cleanup()
        raise
    trainer.actuator_scratch_finalizer = weakref.finalize(trainer, scratch.cleanup)
    return trainer, tokenizer


def _add_callbacks(recipe: ApplianceRecipe, trainer: Any, run_dir: Path | None) -> None:

    s = recipe.trainer_settings
    model = trainer.model
    accelerator = trainer.accelerator
    name_as_recipe(recipe, model)
    if isinstance(model, PeftModel):  # the trained adapter alone, without references or teachers
        model.save_pretrained = functools.partial(
            model.save_pretrained,
            save_embedding_layers=False,
            selected_adapters=[model.active_adapter],
        )
        problem = embedding_layers_problem(recipe, trainer)
        if problem:
            raise FlowError(f"{problem} Nothing was trained.")
        cfg = getattr(model, "active_peft_config", None)
        rslora_pat = getattr(cfg, "use_rslora", False) and (
            getattr(cfg, "rank_pattern", None) or getattr(cfg, "alpha_pattern", None)
        )
        if recipe.rewrites_base and accelerator.is_main_process and not rslora_pat:
            init_dir = Path(trainer.actuator_scratch) / "actuator_initial_adapter"
            model.save_pretrained(str(init_dir))
            trainer.actuator_initial_adapter_dir = init_dir
    if getattr(trainer, "_peft_has_been_casted_to_bf16", False):  # TRL's SimPO, CPO and ORPO
        model._actuator_autocast = True
    trainer.remove_callback(PrinterCallback)
    if s.early_stopping_patience is not None:
        trainer.add_callback(EarlyStoppingCallback(s.early_stopping_patience))
    if run_dir is not None or accelerator.num_processes > 1:
        stop = None if run_dir is None else Path(run_dir) / progress.STOP_FILE
        trainer.add_callback(progress.StopFileCallback(stop, accelerator))
    if run_dir is not None:
        written = Path(run_dir) / progress.COMPLETIONS_FILE
        trainer.add_callback(progress.CompletionsCallback(trainer, written))
        if hasattr(trainer, "run_dir"):
            trainer.run_dir = Path(run_dir)
    if recipe.transform.kind == "grpo" and getattr(trainer, "actuator_shortcuts", None) is None:
        trainer.add_callback(progress.ShortcutsCallback(trainer))
    ledger = active_spend_ledger()
    if ledger is not None and None not in (ledger.max_cost_usd, ledger.gpu_hourly_usd):
        began = time.time() if run_dir is None else progress.run_began(Path(run_dir))
        trainer.add_callback(progress.SpendLimitCallback(ledger, accelerator, began))
    if s.qat_scheme is not None:
        warmup = int(s.qat_warmup_steps or 0)
        qat = {
            "scheme": s.qat_scheme,
            "warmup_steps": warmup,
            "prepared": not warmup,
            "prepared_at_step": None if warmup else 0,
            "converted": False,
        }
        trainer.actuator_record["qat"] = qat
        trainer.add_callback(_qat_callback(recipe, qat))
    if s.fp8_training is not None:
        trainer.add_callback(_fp8_restore_callback())


# --- What is changed on the built trainer's model ---


def _install_hooks(recipe: ApplianceRecipe, trainer: Any) -> None:
    s = recipe.trainer_settings
    model = trainer.model
    if s.moe_chunk_size:
        trainer.actuator_record["moe_chunk"] = patch_chunked_moe_mlp(
            model, chunk_size=int(s.moe_chunk_size)
        )
    if s.sparse_attention is not None:
        rec = trainer.actuator_record
        rec["sparse_attention"] = sa.enable_sparse_attention(model, s.sparse_attention)
    if s.engine == "actuator":
        told = recipe
        if recipe.vocab_adapt is not None:  # its added rows train outside the fused loss
            told = recipe.model_copy(
                update={"engine_args": {**recipe.engine_args, "fused_loss": False}}
            )
        install(trainer, told)
    if get_shared_vllm_handle(model) is not None:
        check_shared_vllm_alias(model)
    manifest = getattr(base_of(model), "_actuator_gguf_manifest", None)
    if manifest is not None:
        score_through_packed_head(trainer, recipe.transform.kind)
        trainer.actuator_record["gguf_quant_summary"] = manifest.quant_summary
    if s.engine == "unsloth" or appliance_device(recipe) != "cuda":
        return
    streams = offload_layers_active(s.offload_layers)
    if streams and s.cpu_offload_activations:
        raise FlowError(
            "training.cpu_offload_activations cannot combine with training.offload_layers."
        )
    if streams and not is_fsdp_enabled():
        base = base_of(model)
        install_layer_stream(
            model,
            offload_layers=s.offload_layers,
            device=getattr(
                base, "_actuator_execution_device", f"cuda:{torch.cuda.current_device()}"
            ),
            vram_limit_bytes=getattr(base, "_actuator_vram_limit_bytes", None),
            tier_specs=getattr(base, "_actuator_tier_specs", None),
            seq_len=int(s.max_length or 2048),
            batch_size=int(s.per_device_train_batch_size or 1),
            lora_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
            refuse_generate=_is_streamed_gguf_grpo(recipe),
        )
    if s.cpu_offload_activations:
        kwargs = getattr(trainer.args, "activation_checkpointing_kwargs", None)
        kwargs = trainer.args.gradient_checkpointing_kwargs if kwargs is None else kwargs
        install_cpu_offload_activations(model, gradient_checkpointing_kwargs=kwargs)


# --- Training, saving, teardown ---


def train_kwargs(recipe: ApplianceRecipe) -> dict[str, Any]:
    """Return ``resume_from_checkpoint`` kwargs for ``trainer.train()`` when resuming."""
    path = recipe.trainer_settings.resume_from_checkpoint
    return {"resume_from_checkpoint": str(path)} if path else {}


def saved_dir(trainer: Any) -> Path:
    """Return the scratch folder where :func:`gather_sharded` and :func:`gather_adapter` write."""
    return Path(trainer.actuator_scratch)


def unhook_actgra(trainer: Any) -> None:
    """Give the model back its plain backward pass and attention backend for exports and merges."""
    if getattr(trainer, "actuator_custom_optim", None) == "actgra":
        uninstall_actgra(trainer.model)
    if "sparse_attention" in getattr(trainer, "actuator_record", ()):
        sa.disable_sparse_attention(trainer.model)


def discard_scratch(trainer: Any) -> None:
    """Tear down runtime hooks/workers, remove scratch directory, and flush progress rows."""

    steps: list[Callable[[], Any]] = [
        lambda: uninstall_layer_stream(trainer.model, restore=False),
        lambda: close_shared_vllm(trainer),
        lambda: unhook_actgra(trainer),
    ]
    if torch.cuda.is_available():
        steps.append(lambda: _compile_mod.reset_compile_state(trainer.model))
    if "moe_chunk" in trainer.actuator_record:
        steps.append(lambda: unpatch_chunked_moe_mlp(trainer.model))
    for owner, name in ((getattr(trainer, "rollout_worker", None), "stop"), (trainer, "close")):
        if hasattr(owner, name):
            steps.append(getattr(owner, name))
    for step in steps:
        try:
            step()
        except Exception as exc:  # one failure must not keep the others from running
            logger.warning("A cleanup step of the run failed: %s", exc)
    trainer.actuator_scratch_finalizer()
    ROWS.flush()


def gather_sharded(trainer: Any, recipe: ApplianceRecipe, *, writer: bool) -> Any:
    """Gather an FSDP full fine-tune onto rank-0 CPU via ``trainer.save_model`` and reload."""
    saved = str(saved_dir(trainer))
    trainer.save_model(saved)
    if not writer:
        return None
    loader = _classes(recipe, images=_images(recipe))[0]
    return loader.from_pretrained(saved, **_model_options(recipe))


def gather_adapter(trainer: Any, *, writer: bool) -> None:
    """Gather only trainable FSDP LoRA parameters onto rank-0 CPU and save the adapter."""
    options = StateDictOptions(full_state_dict=True, cpu_offload=True, ignore_frozen_params=True)
    state = get_model_state_dict(trainer.model, options=options)
    if writer:
        trainer.model.save_pretrained(str(saved_dir(trainer)), state_dict=state)


def quiet_backend_logging() -> None:
    """Silence transformers' own narration while leaving Actuator's warnings untouched."""
    transformers.utils.logging.set_verbosity_error()
