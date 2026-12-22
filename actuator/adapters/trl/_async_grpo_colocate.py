"""1-GPU colocated fast path (``ActuatorGRPOTrainer``), chunked LoRA folding, GRAFT routing,
compressed rollout KV cache, and PocketRL aliased-weight vLLM reload hooks."""

from __future__ import annotations

import copy
import inspect
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from typing import Any

import torch
from trl import GRPOTrainer
from trl.generation.vllm_generation import VLLMGeneration
from trl.trainer.utils import nanmax, nanmin

from actuator.adapters.trl._async_grpo_colocate_fold import (
    _ADAPTER as _ADAPTER,
    _FOLD_CHUNK_BYTES as _FOLD_CHUNK_BYTES,
    _FoldingGeneration,
    _fold_layers,
    _folded,
    _keeps_whole_weights,
    _positive,
    _positive_count,
    _random,
    _routed,
    _unfoldable,
)
from actuator.adapters.trl._async_grpo_colocate_rollout import (
    _active_token_mask,
    _decode_eos_trimmed_completions as _decode_eos_trimmed_completions,
    _finalize_graft_mixed_entropy,
    _init_graft_mixed_entropy_state,
    _run_compressed_kv_subbatches,
    _trl_single_turn_returns_sampling_mask,
    _validate_rollout_kv_inputs,
)
from actuator.adapters.trl.rl_stability import compute_rollout_drift_and_veto
from actuator.errors import ActuatorDefect, ActuatorRefusal

logger = logging.getLogger(__name__)

_ROW_LOSSES = ("grpo", "bnpo", "dr_grpo", "dapo")
_IMAGE_KEYS = ("pixel_values", "token_type_ids", "mm_token_type_ids", "num_images")

__all__ = [
    "ActuatorGRPOTrainer",
    "_FoldingGeneration",
    "_fold_layers",
    "_folded",
    "_keeps_whole_weights",
    "_positive",
    "_positive_count",
    "_random",
    "_routed",
    "_trl_single_turn_returns_sampling_mask",
    "_unfoldable",
]


class ActuatorGRPOTrainer(GRPOTrainer):
    """TRL's ``GRPOTrainer`` with single-GPU GRPO optimizations (chunked fp32 LoRA fold,
    skipped redundant old-policy forward, zero-advantage row drop with exact rescaling),
    PocketRL aliased-weight vLLM reload hooks, and optional GRAFT gradient routing."""

    def __init__(
        self,
        *args: Any,
        graft_config: Any = None,
        graft_checker: Callable[..., list[bool]] | None = None,
        graft_anchor_batches: Sequence[Mapping[str, Any]] | None = None,
        rollout_kv_cache: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._weigh: dict[str, Any] | None = None
        self._random: bool | None = None
        self._routed: bool | None = None
        self._graft_config = graft_config
        self._graft_checker = graft_checker
        self._graft_anchor_batches = list(graft_anchor_batches or ())
        self._graft_anchor_cursor = 0
        self._rollout_kv_cache: str | None = None
        if rollout_kv_cache is not None:
            from actuator.adapters.inference.kv_cache import normalize_kv_cache_mode

            self._rollout_kv_cache = normalize_kv_cache_mode(rollout_kv_cache)
        self._rollout_kv_cache_stats: dict[str, int] = {
            "prefill_sdpa_calls": 0,
            "fused_decode_calls": 0,
            "deq_sdpa_calls": 0,
            "passthrough_calls": 0,
            "sub_batches": 0,
        }
        from actuator.adapters.trl.vllm_shared import (
            get_shared_vllm_handle,
            intercept_shared_vllm_generation,
            is_shared_vllm_generation,
        )

        model_arg = kwargs.get("model") if "model" in kwargs else (args[0] if args else None)
        shared_handle = get_shared_vllm_handle(model_arg)
        with intercept_shared_vllm_generation(shared_handle):
            super().__init__(*args, **kwargs)
        self._init_graft_anchors()
        if self._rollout_kv_cache is not None:
            _validate_rollout_kv_inputs(self, None, None, False)
        generation = getattr(self, "vllm_generation", None)
        if (
            type(generation) is VLLMGeneration
            and not is_shared_vllm_generation(generation)
            and get_shared_vllm_handle(self.model) is None
            and _keeps_whole_weights(generation)
        ):
            generation.__class__ = _FoldingGeneration

    def _init_graft_anchors(self) -> None:
        if (
            self._graft_config is None
            or float(self._graft_config.anchor_weight) <= 0.0
            or self._graft_anchor_batches
        ):
            return
        anchor_spec = getattr(self._graft_config, "anchor_dataset", None)
        if anchor_spec and getattr(self, "processing_class", None) is not None:
            from actuator.adapters.trl.graft import load_graft_anchor_batches

            self._graft_anchor_batches = load_graft_anchor_batches(
                anchor_spec,
                self.processing_class,
                batch_size=max(1, int(getattr(self.args, "per_device_train_batch_size", 1) or 1)),
                max_length=int(getattr(self.args, "max_completion_length", 512) or 512),
            )
            return
        raise ActuatorRefusal(
            (
                "GRAFT graft_anchor_weight > 0 requires non-empty graft_anchor_batches or "
                "training.graft_anchor_dataset."
            ),
            code="missing_anchor_data",
        )

    def create_optimizer(self) -> Any:
        if self._graft_config is None:
            return super().create_optimizer()
        if self.optimizer is None:
            from actuator.adapters.trl.graft import SplitMomentAdamW, graft_branch_parameters

            retain_params, forget_params = graft_branch_parameters(self.model)
            self.optimizer = SplitMomentAdamW(
                retain_params + forget_params,
                lr=float(self.args.learning_rate),
                betas=(float(self.args.adam_beta1), float(self.args.adam_beta2)),
                eps=float(self.args.adam_epsilon),
                weight_decay=float(self.args.weight_decay),
            )
        return self.optimizer

    def _graft_flag_completions(self, inputs: Any, out: dict[str, Any]) -> torch.Tensor:
        completion_ids = out["completion_ids"]
        batch_size = int(completion_ids.shape[0])
        if self._graft_checker is None:
            return torch.zeros(batch_size, dtype=torch.bool, device=completion_ids.device)
        decoded = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        prompts: list[Any] | None = None
        columns: dict[str, list[Any]] = {}
        if (
            isinstance(inputs, Sequence)
            and len(inputs) == batch_size
            and inputs
            and isinstance(inputs[0], Mapping)
        ):
            prompts = [row.get("prompt") for row in inputs]
            for key in dict.fromkeys(k for row in inputs for k in row if k != "prompt"):
                columns[key] = [row.get(key) for row in inputs]
        raw_flags = self._graft_checker(decoded, prompts=prompts, **columns)
        if len(raw_flags) != batch_size:
            raise ActuatorRefusal(
                (
                    f"GRAFT route_flagged checker returned {len(raw_flags)} flag(s) for a "
                    f"batch of {batch_size} completion(s)."
                )
            )
        return torch.tensor(
            [bool(f) for f in raw_flags], dtype=torch.bool, device=completion_ids.device
        )

    def _generate_and_score_completions(self, inputs: Any) -> dict[str, Any]:
        if self._graft_config is not None:
            from actuator.adapters.trl.graft import graft_mode

            with graft_mode(self.model, "both" if self.model.training else "retain_only"):
                out = super()._generate_and_score_completions(inputs)
            if self.model.training and isinstance(out, dict) and "completion_ids" in out:
                out["graft_flagged"] = self._graft_flag_completions(inputs, out)
            return out
        if not self._old_is_scored():
            return super()._generate_and_score_completions(inputs)
        self.vllm_importance_sampling_correction = False
        try:
            return super()._generate_and_score_completions(inputs)
        finally:
            self.vllm_importance_sampling_correction = True

    def _compute_loss(self, model: Any, inputs: dict[str, Any]) -> Any:
        inputs = dict(inputs)
        inputs.pop("graft_flagged", None)
        scale = self._leave_out_zero_rows(inputs)
        if (
            self.use_vllm
            and self.vllm_importance_sampling_correction
            and "importance_sampling_ratio" not in inputs
        ):
            self._weigh = inputs
        try:
            loss = super()._compute_loss(model, inputs)
        finally:
            self._weigh = None
        return loss if scale is None else loss * scale

    def _next_graft_anchor_loss_fn(self, model: Any) -> Callable[[], torch.Tensor] | None:
        if self._graft_config is None or float(self._graft_config.anchor_weight) <= 0.0:
            return None
        if not self._graft_anchor_batches:
            raise ActuatorRefusal(
                "GRAFT graft_anchor_weight > 0 but no anchor batches are loaded.",
                code="missing_anchor_data",
            )
        batch = self._graft_anchor_batches[
            self._graft_anchor_cursor % len(self._graft_anchor_batches)
        ]
        self._graft_anchor_cursor += 1
        device = next(model.parameters()).device

        def _anchor_loss() -> torch.Tensor:
            moved = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in batch.items()
                if k != "graft_flagged"
            }
            outputs = model(**moved)
            if getattr(outputs, "loss", None) is not None:
                return outputs.loss
            raise ActuatorRefusal("GRAFT anchor batch produced no scalar loss.")

        return _anchor_loss

    def _compute_graft_masked_loss(
        self, model: Any, inputs: Mapping[str, Any], row_mask: torch.Tensor
    ) -> torch.Tensor:
        from actuator.adapters.trl.graft import _slice_batch

        clean = {k: v for k, v in inputs.items() if k != "graft_flagged"}
        if bool(row_mask.all()):
            return self._compute_loss(model, clean)
        batch_size = int(row_mask.numel())
        active_idx = row_mask.nonzero(as_tuple=False).squeeze(1)
        loss_type = str(getattr(self, "loss_type", "dapo")).lower()
        entropy_enabled = bool(getattr(self, "_entropy_bonus_enabled", False))
        top_q = float(getattr(self, "top_entropy_quantile", 1.0))

        if not entropy_enabled and top_q == 1.0 and not getattr(self, "aux_loss_enabled", False):
            sub = _slice_batch(clean, active_idx, batch_size)
            sub_loss = self._compute_loss(model, sub)
            if loss_type in ("dapo", "cispo", "vespo"):
                return sub_loss
            if loss_type == "bnpo":
                return sub_loss * (
                    _active_token_mask(sub).sum().float()
                    / _active_token_mask(clean).sum().float().clamp(min=1.0)
                )
            return sub_loss * (float(active_idx.numel()) / float(batch_size))

        masked = dict(clean)
        cm = clean["completion_mask"]
        masked["completion_mask"] = cm * row_mask.to(device=cm.device, dtype=cm.dtype).unsqueeze(1)
        if not entropy_enabled and top_q >= 1.0:
            masked_loss = self._compute_loss(model, masked)
            if loss_type == "bnpo":
                return masked_loss * (
                    _active_token_mask(masked).sum().float()
                    / _active_token_mask(clean).sum().float().clamp(min=1.0)
                )
            return masked_loss

        state = _init_graft_mixed_entropy_state(
            self, model, clean, row_mask.detach().bool().cpu(), top_q
        )
        is_final_subset = bool(state["seen_mask"].all())
        full_entropy_mask = state["full_entropy_mask"]
        captured: dict[str, torch.Tensor | None] = {"entropies": None}
        orig_logps_fn = self._get_per_token_logps_and_entropies
        orig_high_ent_fn = getattr(self, "get_high_entropy_mask", None)

        def _capture_logps(*fn_args: Any, **fn_kwargs: Any) -> Any:
            logps, entropies, aux_loss = orig_logps_fn(*fn_args, **fn_kwargs)
            captured["entropies"] = entropies
            if entropy_enabled:
                self._entropy_bonus_enabled = False
            return logps, entropies, aux_loss

        def _override_high_ent(
            ent: torch.Tensor, sub_m: torch.Tensor, thresh: float
        ) -> torch.Tensor:
            del ent, thresh
            assert full_entropy_mask is not None
            return full_entropy_mask.to(device=sub_m.device) & sub_m.bool()

        setattr(self, "_get_per_token_logps_and_entropies", _capture_logps)
        if full_entropy_mask is not None and orig_high_ent_fn is not None:
            setattr(self, "get_high_entropy_mask", _override_high_ent)
        try:
            policy_loss = self._compute_loss(model, masked)
        finally:
            setattr(self, "_get_per_token_logps_and_entropies", orig_logps_fn)
            if full_entropy_mask is not None and orig_high_ent_fn is not None:
                setattr(self, "get_high_entropy_mask", orig_high_ent_fn)
            if entropy_enabled:
                self._entropy_bonus_enabled = True

        if loss_type == "bnpo":
            policy_loss = policy_loss * (
                _active_token_mask(masked).sum().float()
                / _active_token_mask(clean).sum().float().clamp(min=1.0)
            )
        if not entropy_enabled or captured["entropies"] is None:
            if is_final_subset:
                self._graft_mixed_entropy_state = None
            return policy_loss
        return _finalize_graft_mixed_entropy(
            self,
            model,
            masked,
            policy_loss,
            captured["entropies"],
            state,
            is_final_subset=is_final_subset,
        )

    def _clip_grad_norm(self, model: Any) -> Any:
        if self._graft_config is None:
            return super()._clip_grad_norm(model)
        from actuator.adapters.trl.graft import clip_graft_gradients

        return clip_graft_gradients(
            model, self.args.max_grad_norm, accelerator=self.accelerator, optimizer=self.optimizer
        )

    def _get_grad_norm(self, model: Any, grad_norm: Any = None) -> Any:
        if self._graft_config is not None and grad_norm is None:
            from actuator.adapters.trl.graft import unscale_graft_pre_grads

            unscale_graft_pre_grads(
                model, scaler=getattr(self.accelerator, "scaler", None), optimizer=self.optimizer
            )
        return super()._get_grad_norm(model, grad_norm=grad_norm)

    def evaluate(self, *eval_args: Any, **eval_kwargs: Any) -> dict[str, float]:
        if self._graft_config is None:
            return super().evaluate(*eval_args, **eval_kwargs)
        from actuator.adapters.trl.graft import graft_mode

        with graft_mode(self.model, "retain_only"):
            return super().evaluate(*eval_args, **eval_kwargs)

    def prediction_step(
        self,
        model: Any,
        inputs: dict[str, Any],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ) -> Any:
        if self._graft_config is None:
            return super().prediction_step(
                model, inputs, prediction_loss_only, ignore_keys=ignore_keys
            )
        from actuator.adapters.trl.graft import graft_mode

        with graft_mode(self.model, "retain_only"):
            return super().prediction_step(
                model, inputs, prediction_loss_only, ignore_keys=ignore_keys
            )

    def training_step(
        self, model: Any, inputs: dict[str, Any], num_items_in_batch: Any = None
    ) -> torch.Tensor:
        if self._graft_config is None:
            return super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
        from actuator.adapters.trl.graft import graft_routed_backward

        model.train()
        prepared = self._prepare_inputs(inputs)
        flagged = prepared.get("graft_flagged")
        if flagged is None:
            raise ActuatorRefusal(
                "GRAFT GRPO training_step received a batch without 'graft_flagged' flags; "
                "refusing to default missing flags to False."
            )
        comp_ids = prepared.get("completion_ids")
        if isinstance(comp_ids, torch.Tensor) and int(flagged.numel()) != int(comp_ids.shape[0]):
            raise ActuatorRefusal(
                (
                    f"GRAFT GRPO training_step flag mismatch: {int(flagged.numel())} flag(s) "
                    f"for {int(comp_ids.shape[0])} completion(s)."
                )
            )
        current_gas = float(
            max(
                1,
                int(
                    getattr(self, "current_gradient_accumulation_steps", None)
                    or self.args.gradient_accumulation_steps
                    or 1
                ),
            )
        )
        anchor_fn = self._next_graft_anchor_loss_fn(model)
        anchor_weight = float(self._graft_config.anchor_weight) / current_gas
        self._graft_mixed_entropy_state = None
        try:
            with self.compute_loss_context_manager():
                loss = graft_routed_backward(
                    model,
                    None,
                    prepared,
                    flagged,
                    backward_fn=self.accelerator.backward,
                    grad_scaler=getattr(self.accelerator, "scaler", None),
                    compute_masked_loss_fn=lambda full_in, rmask: self._compute_graft_masked_loss(
                        model, full_in, rmask
                    ),
                    anchor_loss_fn=anchor_fn,
                    anchor_weight=anchor_weight,
                )
        finally:
            self._graft_mixed_entropy_state = None
        self._step = int(getattr(self, "_step", 0)) + 1
        return loss.detach()

    def _save(self, output_dir: str | None = None, state_dict: Any = None) -> None:
        from actuator.adapters.trl.vllm_shared import (
            get_shared_vllm_handle,
            save_shared_checkpoint_model,
        )

        if get_shared_vllm_handle(self.model) is not None:
            save_shared_checkpoint_model(self, output_dir=output_dir, state_dict=state_dict)
            return
        super()._save(output_dir=output_dir, state_dict=state_dict)

    def _load_from_checkpoint(self, resume_from_checkpoint: str, model: Any = None) -> None:
        from actuator.adapters.trl.vllm_shared import (
            get_shared_vllm_handle,
            load_shared_weights_inplace,
        )

        target = self.model if model is None else model
        if get_shared_vllm_handle(target) is not None:
            load_shared_weights_inplace(target, resume_from_checkpoint)
            return
        super()._load_from_checkpoint(resume_from_checkpoint, model=model)

    def _load_best_model(self) -> None:
        from actuator.adapters.trl.vllm_shared import (
            get_shared_vllm_handle,
            load_shared_weights_inplace,
        )

        best_ckpt = getattr(self.state, "best_model_checkpoint", None)
        if get_shared_vllm_handle(self.model) is not None and best_ckpt:
            load_shared_weights_inplace(self.model, best_ckpt)
            return
        super()._load_best_model()

    def _save_checkpoint(self, model: Any, trial: Any, metrics: Any = None) -> None:
        super()._save_checkpoint(model, trial)
        if self._graft_config is not None:
            from pathlib import Path

            from actuator.adapters.trl.graft import save_graft_checkpoint

            ckpt_dir = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
            if ckpt_dir.is_dir():
                save_graft_checkpoint(self.model, self.optimizer, ckpt_dir)

    def train(self, resume_from_checkpoint: Any = None, *args: Any, **kwargs: Any) -> Any:
        if self._graft_config is not None and isinstance(resume_from_checkpoint, str):
            from pathlib import Path

            from actuator.adapters.trl.graft import GRAFT_BRANCHES_FILE, load_graft_checkpoint

            ckpt = Path(resume_from_checkpoint)
            if (ckpt / GRAFT_BRANCHES_FILE).is_file():
                self.create_optimizer()
                load_graft_checkpoint(self.model, self.optimizer, ckpt)
        return super().train(*args, resume_from_checkpoint=resume_from_checkpoint, **kwargs)

    def _rollout_kv_has_multiturn(self) -> bool:
        return bool(
            getattr(self, "tools", None)
            or getattr(self, "environment_factories", None)
            or getattr(self, "environment_factory", None)
        )

    def _rollout_kv_needs_synced_gpus(self, world_size: int, model: Any = None) -> bool:
        if world_size <= 1:
            return False
        if getattr(getattr(self, "generation_config", None), "synced_gpus", None) is True:
            return True
        dist_obj = getattr(self, "_dist", None)
        ds_plugin = getattr(
            getattr(getattr(self, "accelerator", None), "state", None), "deepspeed_plugin", None
        )
        if (
            getattr(self, "is_fsdp_enabled", False)
            or getattr(dist_obj, "is_fsdp", False)
            or getattr(dist_obj, "is_zero3", False)
            or (ds_plugin is not None and getattr(ds_plugin, "zero_stage", None) == 3)
        ):
            return True
        try:
            from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
            from transformers.integrations.fsdp import is_fsdp_managed_module

            if is_deepspeed_zero3_enabled():
                return True
            for candidate in (
                model,
                getattr(self, "model_wrapped", None),
                getattr(self, "model", None),
            ):
                if candidate is not None and is_fsdp_managed_module(candidate):
                    return True
        except (ImportError, RuntimeError, AttributeError) as exc:
            logger.debug("FSDP/ZeRO3 detection probe skipped: %s", exc)
        return False

    def _generate_single_turn(
        self,
        prompt_ids: Any,
        images: Any,
        multimodal_fields: Any,
        num_generations: int,
        has_tool_images: bool = False,
    ) -> tuple[Any, ...]:
        if not self.use_vllm:
            from actuator.adapters.trl.fastpath.layer_stream import is_layer_streamed

            if is_layer_streamed(self.model):
                raise ActuatorRefusal(
                    "Naive token-by-token Hugging Face generate() through layer_stream is refused "
                    "during streamed GRPO. Use SequentialGRPOTrainer with LlamaServerRolloutBackend.",
                    code="compat_conflict",
                )
        if self._rollout_kv_cache is None:
            acc = getattr(self, "accelerator", None)
            use_ac = (
                acc is not None
                and hasattr(acc, "autocast")
                and not self.use_vllm
                and not getattr(self, "use_transformers_continuous_batching", False)
            )
            with acc.autocast() if use_ac else nullcontext():
                return super()._generate_single_turn(
                    prompt_ids,
                    images,
                    multimodal_fields,
                    num_generations,
                    has_tool_images=has_tool_images,
                )

        wants_sampling_mask, need_synced = _validate_rollout_kv_inputs(
            self, images, multimodal_fields, has_tool_images
        )
        if not prompt_ids and not need_synced:
            return ([], None, None) if wants_sampling_mask else ([], None)

        from trl.extras.profiling import profiling_context
        from trl.models import unwrap_model_for_generation

        from actuator.adapters.inference.kv_cache import partition_equal_length_groups

        device = self.accelerator.device
        groups = (
            partition_equal_length_groups(
                prompt_ids, max_group_size=max(1, int(num_generations or 1)), by_identity=True
            )
            if prompt_ids
            else []
        )
        max_groups = len(groups)
        if need_synced:
            mg_t = torch.tensor([len(groups)], dtype=torch.long, device=device)
            torch.distributed.all_reduce(mg_t, op=torch.distributed.ReduceOp.MAX)
            max_groups = int(mg_t.item())

        gen_cfg = copy.deepcopy(self.generation_config)
        gen_cfg.cache_implementation = None
        if hasattr(gen_cfg, "cache_config"):
            gen_cfg.cache_config = None
        gen_cfg.use_cache = True

        unwrap_kwargs: dict[str, Any] = {
            "gather_deepspeed3_params": getattr(self.args, "ds3_gather_for_generation", False),
        }
        unwrap_params = inspect.signature(unwrap_model_for_generation).parameters
        if "generation_kwargs" in unwrap_params and hasattr(self, "generation_kwargs"):
            unwrap_kwargs["generation_kwargs"] = self.generation_kwargs
        if "gradient_checkpointing_kwargs" in unwrap_params:
            unwrap_kwargs["gradient_checkpointing_kwargs"] = getattr(
                self.args, "gradient_checkpointing_kwargs", None
            )

        dist_obj = getattr(self, "_dist", None)
        dist_ctx = (
            dist_obj.summon_full_params(self.model_wrapped, recurse=False)
            if dist_obj is not None and hasattr(dist_obj, "summon_full_params")
            else nullcontext()
        )
        eos_ids = getattr(self, "eos_token_ids", None)
        if not eos_ids:
            tok = getattr(self, "_tokenizer", None) or getattr(self, "processing_class", None)
            tok_eos = getattr(tok, "eos_token_id", None)
            eos_ids = (
                list(tok_eos)
                if isinstance(tok_eos, (list, tuple))
                else ([tok_eos] if tok_eos is not None else [])
            )
        eos_tensor = (
            torch.tensor(list(eos_ids), device=device, dtype=torch.long) if eos_ids else None
        )
        acc = getattr(self, "accelerator", None)
        ac_ctx = acc.autocast() if (acc is not None and hasattr(acc, "autocast")) else nullcontext()

        with (
            profiling_context(self, "transformers.generate"),
            unwrap_model_for_generation(
                self.model_wrapped, self.accelerator, **unwrap_kwargs
            ) as unwrapped_model,
            torch.no_grad(),
            dist_ctx,
            ac_ctx,
        ):
            completion_ids = _run_compressed_kv_subbatches(
                self,
                unwrapped_model,
                prompt_ids,
                groups,
                gen_cfg=gen_cfg,
                need_synced_gpus=need_synced,
                max_groups=max_groups,
                eos_ids=eos_ids,
                eos_tensor=eos_tensor,
                device=device,
            )
        return (completion_ids, None, None) if wants_sampling_mask else (completion_ids, None)

    def _get_per_token_logps_and_entropies(self, *args: Any, **kwargs: Any) -> Any:
        packed_fn = getattr(self, "_actuator_packed_gguf_logps_fn", None)
        result = (
            packed_fn(*args, **kwargs)
            if packed_fn is not None
            else super()._get_per_token_logps_and_entropies(*args, **kwargs)
        )
        batch = self._weigh
        self._weigh = None
        if batch is not None:
            batch["importance_sampling_ratio"] = self._sampling_weights(result[0].detach(), batch)
        return result

    def _old_is_scored(self) -> bool:
        every = self.args.steps_per_generation * self.num_iterations
        return (
            self.use_vllm
            and self.vllm_importance_sampling_correction
            and self.args.gradient_accumulation_steps % every == 0
            and not self._random_forward()
        )

    def _random_forward(self) -> bool:
        if self._random is None:
            self._random = _random(self.model)
        return self._random

    def _sampling_weights(self, logps: torch.Tensor, batch: dict[str, Any]) -> torch.Tensor:
        mask = _active_token_mask(batch)
        sampled = batch["sampling_per_token_logps"]
        gap = torch.nan_to_num((logps - sampled) * mask, nan=0.0)
        mode = self.vllm_importance_sampling_mode
        whole = mode in ("sequence_mask", "sequence_truncate")
        weights = torch.exp(gap.sum(dim=-1, keepdim=True) if whole else gap)
        low = self.vllm_importance_sampling_clip_min
        high = self.vllm_importance_sampling_clip_max
        if mode in ("sequence_truncate", "token_truncate"):
            weights = torch.clamp(weights, min=low, max=high)
        elif mode in ("sequence_mask", "token_mask"):
            low = -math.inf if low is None else low
            high = math.inf if high is None else high
            weights = weights.masked_fill((weights < low) | (weights > high), 0.0)
        else:
            raise ActuatorDefect(f"TRL's vllm_importance_sampling_mode {mode!r} is not one of four")
        held = mask.bool()
        nothing = torch.tensor(0.0, device=logps.device)
        gaps = torch.abs(logps - sampled)
        gaps = gaps[held & ~torch.isnan(gaps)]
        each = weights.flatten() if whole else weights[held]
        metrics = self._metrics["train" if self.model.training else "eval"]
        gather = self.accelerator.gather
        metrics["sampling/sampling_logp_difference/mean"].append(
            gather(gaps.mean() if gaps.numel() else nothing).mean().item()
        )
        metrics["sampling/sampling_logp_difference/max"].append(
            gather(gaps.max() if gaps.numel() else nothing).max().item()
        )
        metrics["sampling/importance_sampling_ratio/min"].append(
            nanmin(gather(each.min() if each.numel() else nothing)).item()
        )
        metrics["sampling/importance_sampling_ratio/mean"].append(
            gather(each.mean() if each.numel() else nothing).nanmean().item()
        )
        metrics["sampling/importance_sampling_ratio/max"].append(
            nanmax(gather(each.max() if each.numel() else nothing)).item()
        )
        _, drift = compute_rollout_drift_and_veto(logps, sampled, mask, veto_threshold=0.0)
        metrics["sampling/kl_sample_train"].append(
            gather(torch.tensor(drift["kl_sample_train"], device=logps.device, dtype=torch.float32))
            .mean()
            .item()
        )
        metrics["sampling/pre_rs_token_count"].append(
            gather(
                torch.tensor(drift["pre_rs_token_count"], device=logps.device, dtype=torch.float32)
            )
            .sum()
            .item()
        )
        return weights

    def _leave_out_zero_rows(self, inputs: dict[str, Any]) -> Any:
        if self._graft_config is not None or not (
            self.beta == 0.0
            and self.loss_type in _ROW_LOSSES
            and self.top_entropy_quantile == 1.0
            and not self._entropy_bonus_enabled
            and not self.aux_loss_enabled
            and not (self.is_deepspeed_enabled or self.is_fsdp_enabled)
            and not any(key in inputs for key in _IMAGE_KEYS)
            and not self._random_forward()
        ):
            return None
        if self._routed is None:
            self._routed = _routed(self.model)
        if self._routed:
            return None
        advantages = inputs["advantages"]
        rows = advantages.shape[0]
        kept = (advantages.reshape(rows, -1) != 0).any(dim=1).nonzero().squeeze(1)
        if kept.numel() == rows:
            return None
        if kept.numel() == 0:
            kept = kept.new_zeros(1)
        mask = _active_token_mask(inputs)
        for key, value in list(inputs.items()):
            if isinstance(value, torch.Tensor) and value.dim() > 0 and value.shape[0] == rows:
                inputs[key] = value.index_select(0, kept)
        if self.loss_type == "dapo":
            return None
        if self.loss_type == "bnpo":
            return mask.index_select(0, kept).sum().clamp(min=1.0) / mask.sum().clamp(min=1.0)
        return kept.numel() / rows
