"""GRPO on TRL's own trainer (1-GPU colocated fast path) and decoupled async agentic RL.

This module provides two complementary GRPO trainers:

1. :class:`ActuatorGRPOTrainer` — 1-GPU colocated fast path on TRL 1.14.2's ``GRPOTrainer``
   preserving three proven single-GPU optimizations:
   * chunked float32 LoRA fold directly into colocated vLLM's weights (no full merge/unmerge
     rounding drift on frozen base weights);
   * skipped redundant old-policy forward passes when generation is aligned to the optimizer step;
   * zero-advantage row dropping with exact loss-normalizer rescaling (``grpo``, ``bnpo``,
     ``dr_grpo``, ``dapo``).

2. :class:`AsyncAgenticGRPOTrainer` — 3-component decoupled asynchronous agentic RL pipeline
   for multi-GPU (DDP / FSDP2) and multi-turn environments:
   * **Inference client** (:class:`AsyncVLLMInferenceClient`): concurrent HTTP calls to a vLLM
     OpenAI-compatible server requesting exact ``token_ids`` and per-token ``logprobs``;
   * **Async rollout orchestrator** (:class:`AsyncRolloutOrchestrator`): background ``asyncio``
     worker pool driving single-turn prompts, Python tools, built-in starter environments,
     Prime Intellect ``verifiers`` environments, Harbor Docker containers, and custom
     ``rollout_func`` callables — with **token-level trajectory stitching** (zero re-tokenization
     drift, ``loss_mask = 0`` on tool/environment observations), **bounded off-policy staleness**
     (``max_off_policy_steps`` hard sweep), and **:class:`AdvRangeGate` dynamic zero-variance
     oversampling** (dropping all-zero / all-identical groups and oversampling until a full
     signal-bearing training batch forms);
   * **Trainer** (:class:`AsyncAgenticGRPOTrainer`): works across 1..M DDP/FSDP2 GPUs (rank 0
     owns the orchestrator and shards ready batches across ranks on the main thread), applies
     off-policy clipped importance-sampling / IPO / IcePop / CISPO losses cleanly
     (:func:`compute_off_policy_loss`), and triggers coordinated/non-blocking weight sync to vLLM.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import json
import logging
import math
import queue
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from dataclasses import replace as dataclass_replace
from typing import Any, Literal, Self

import torch
from accelerate.utils import broadcast_object_list, is_peft_model
from transformers import TrainerCallback
from trl import GRPOTrainer
from trl.generation.vllm_generation import VLLMGeneration
from trl.trainer.utils import nanmax, nanmin

from actuator.errors import ActuatorDefect, ActuatorRefusal
from actuator.probes.envs.base import RolloutEnvironment, ToolCall
from actuator.probes.envs.tool_call import parse_tool_calls

logger = logging.getLogger(__name__)

__all__ = [
    "ActuatorGRPOTrainer",
    "AdvRangeGate",
    "AsyncAgenticGRPOTrainer",
    "AsyncOrchestratorConfig",
    "AsyncRolloutOrchestrator",
    "AsyncVLLMInferenceClient",
    "GenerationOutput",
    "OffPolicyLossConfig",
    "OrchestratorMetrics",
    "PolicyVersionTracker",
    "RolloutBatch",
    "Trajectory",
    "TurnSegment",
    "assign_segment_token_weights",
    "compute_group_advantages",
    "compute_off_policy_loss",
    "min_fresh_version",
]

# ---------------------------------------------------------------------------
# 1-GPU Colocated Fast Path: ActuatorGRPOTrainer (preserved intact)
# ---------------------------------------------------------------------------

_ADAPTER = "default"
"""The one adapter a fold takes: PEFT's name for the adapter the appliance builds."""
_FOLD_CHUNK_BYTES = 64 << 20
"""The float32 rows of a weight a fold computes at once."""
_ROW_LOSSES = ("grpo", "bnpo", "dr_grpo", "dapo")
"""The objectives trained without zero-advantage rows when safe."""
_IMAGE_KEYS = ("pixel_values", "token_type_ids", "mm_token_type_ids", "num_images")
"""Keys TRL's scoring puts in a batch with images; every row of such a batch is kept."""


class ActuatorGRPOTrainer(GRPOTrainer):
    """TRL's ``GRPOTrainer`` with single-GPU GRPO optimizations (chunked fp32 LoRA fold into
    colocated vLLM, skipped redundant old-policy forward, zero-advantage row drop with exact
    rescaling) and optional opt-in GRAFT gradient routing (``graft_config`` + ``graft_checker``).
    """

    def __init__(
        self,
        *args: Any,
        graft_config: Any = None,
        graft_checker: Callable[..., list[bool]] | None = None,
        graft_anchor_batches: Sequence[Mapping[str, Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        self._weigh: dict[str, Any] | None = None
        self._random: bool | None = None
        self._routed: bool | None = None
        self._graft_config = graft_config
        self._graft_checker = graft_checker
        self._graft_anchor_batches = list(graft_anchor_batches or ())
        self._graft_anchor_cursor = 0
        super().__init__(*args, **kwargs)
        if self._graft_config is not None and float(self._graft_config.anchor_weight) > 0.0:
            if not self._graft_anchor_batches:
                anchor_spec = getattr(self._graft_config, "anchor_dataset", None)
                if anchor_spec and getattr(self, "processing_class", None) is not None:
                    from actuator.adapters.trl.graft import load_graft_anchor_batches

                    self._graft_anchor_batches = load_graft_anchor_batches(
                        anchor_spec,
                        self.processing_class,
                        batch_size=max(1, int(getattr(self.args, "per_device_train_batch_size", 1) or 1)),
                        max_length=int(getattr(self.args, "max_completion_length", 512) or 512),
                    )
                else:
                    raise ActuatorRefusal(
                        "GRAFT graft_anchor_weight > 0 requires non-empty graft_anchor_batches "
                        "or training.graft_anchor_dataset.",
                        code="missing_anchor_data",
                    )
        generation = getattr(self, "vllm_generation", None)
        if type(generation) is VLLMGeneration and _keeps_whole_weights(generation):
            generation.__class__ = _FoldingGeneration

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

    def _graft_flag_completions(
        self, inputs: Any, out: dict[str, Any]
    ) -> torch.Tensor:
        """Run ``self._graft_checker`` on generated completions and return bool mask tensor."""
        completion_ids = out["completion_ids"]
        batch_size = int(completion_ids.shape[0])
        if self._graft_checker is None:
            return torch.zeros(batch_size, dtype=torch.bool, device=completion_ids.device)
        decoded = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        prompts: list[Any] | None = None
        columns: dict[str, list[Any]] = {}
        if isinstance(inputs, Sequence) and len(inputs) == batch_size and inputs and isinstance(inputs[0], Mapping):
            prompts = [row.get("prompt") for row in inputs]
            keys = dict.fromkeys(k for row in inputs for k in row if k != "prompt")
            for key in keys:
                columns[key] = [row.get(key) for row in inputs]
        raw_flags = self._graft_checker(decoded, prompts=prompts, **columns)
        if len(raw_flags) != batch_size:
            raise ActuatorRefusal(
                f"GRAFT route_flagged checker returned {len(raw_flags)} flag(s) for a batch of "
                f"{batch_size} completion(s)."
            )
        return torch.tensor(
            [bool(f) for f in raw_flags], dtype=torch.bool, device=completion_ids.device
        )

    def _generate_and_score_completions(self, inputs: Any) -> dict[str, Any]:
        if self._graft_config is not None:
            from actuator.adapters.trl.graft import graft_mode

            # Rollout policy: retain + forget both active during training rollouts so flagged
            # trajectories localize into forget_branch; retain_only during eval.
            mode = "both" if self.model.training else "retain_only"
            with graft_mode(self.model, mode):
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
        batch = self._graft_anchor_batches[self._graft_anchor_cursor % len(self._graft_anchor_batches)]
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
        self,
        model: Any,
        inputs: Mapping[str, Any],
        row_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact per-subset GRPO loss normalized against the full batch denominator.

        Preserves exact token denominators for ``dapo``/``cispo``/``vespo`` (via full-batch
        ``num_items_in_batch``) and ``bnpo`` (via full-batch active token count), and exact
        sequence counts for ``grpo``/``sapo``/``dr_grpo``/``luspo``. Never double-divides by
        ``gradient_accumulation_steps`` because TRL's ``GRPOTrainer._compute_loss`` already
        applies accumulation scaling.
        """
        from actuator.adapters.trl.graft import _slice_batch

        clean = {k: v for k, v in inputs.items() if k != "graft_flagged"}
        if bool(row_mask.all()):
            return self._compute_loss(model, clean)

        batch_size = int(row_mask.numel())
        active_idx = row_mask.nonzero(as_tuple=False).squeeze(1)
        loss_type = str(getattr(self, "loss_type", "dapo")).lower()

        def _active_mask(batch_dict: Mapping[str, Any]) -> torch.Tensor:
            m = batch_dict["completion_mask"]
            if "tool_mask" in batch_dict:
                m = m * batch_dict["tool_mask"]
            return m

        # Fast & exact sliced path when no batch-global quantile/entropy/aux cross-row coupling exists.
        if (
            not getattr(self, "_entropy_bonus_enabled", False)
            and getattr(self, "top_entropy_quantile", 1.0) == 1.0
            and not getattr(self, "aux_loss_enabled", False)
        ):
            sub = _slice_batch(clean, active_idx, batch_size)
            sub_loss = self._compute_loss(model, sub)
            if loss_type in ("dapo", "cispo", "vespo"):
                # TRL already divides by the full generation batch's `num_items_in_batch`.
                return sub_loss
            if loss_type == "bnpo":
                full_tokens = _active_mask(clean).sum().float().clamp(min=1.0)
                sub_tokens = _active_mask(sub).sum().float()
                return sub_loss * (sub_tokens / full_tokens)
            return sub_loss * (float(active_idx.numel()) / float(batch_size))

        # Full-batch masked path preserving exact cross-row denominators when entropy/aux is enabled.
        masked = dict(clean)
        cm = clean["completion_mask"]
        row_mask_2d = row_mask.to(device=cm.device, dtype=cm.dtype).unsqueeze(1)
        masked["completion_mask"] = cm * row_mask_2d

        entropy_enabled = bool(getattr(self, "_entropy_bonus_enabled", False))
        top_q = float(getattr(self, "top_entropy_quantile", 1.0))

        if not entropy_enabled and top_q >= 1.0:
            masked_loss = self._compute_loss(model, masked)
            if loss_type == "bnpo":
                full_tokens = _active_mask(clean).sum().float().clamp(min=1.0)
                sub_tokens = _active_mask(masked).sum().float()
                return masked_loss * (sub_tokens / full_tokens)
            return masked_loss

        # Coordinate mixed-batch entropy normalization and adaptive controller updates across the
        # disjoint subset passes so:
        #   1. Entropy loss uses the EXACT full-batch active token denominator (never summed subset means).
        #   2. Both subsets apply the SAME frozen `apply_coef` from the end of the previous optimizer step.
        #   3. The adaptive entropy controller accumulates both subsets and updates/resets STRICTLY ONCE
        #      at the optimizer-step boundary (when all rows of the mixed batch have been processed).
        row_mask_bool = row_mask.detach().bool().cpu()
        state: dict[str, Any] | None = getattr(self, "_graft_mixed_entropy_state", None)
        if (
            state is None
            or state["seen_mask"].shape != row_mask_bool.shape
            or bool((state["seen_mask"] & row_mask_bool).any())
        ):
            if getattr(self, "use_adaptive_entropy", False):
                apply_coef = (
                    float(getattr(self, "entropy_coef", 0.0))
                    if float(getattr(self, "_last_world_entropy", 0.0))
                    <= float(getattr(self.args, "entropy_target", 0.0))
                    else 0.0
                )
            else:
                apply_coef = float(getattr(self, "entropy_coef", 0.0))

            full_mask = _active_mask(clean)
            full_entropy_mask: torch.Tensor | None = None
            if top_q < 1.0:
                prompt_ids, prompt_mask = clean["prompt_ids"], clean["prompt_mask"]
                comp_ids = clean["completion_ids"]
                full_input_ids = torch.cat([prompt_ids, comp_ids], dim=1)
                full_attn_mask = torch.cat([prompt_mask, cm], dim=1)
                with torch.no_grad():
                    _, full_entropies, _ = self._get_per_token_logps_and_entropies(
                        model,
                        full_input_ids,
                        full_attn_mask,
                        comp_ids.size(1),
                        compute_entropy=True,
                        compute_aux_loss=False,
                        pixel_values=clean.get("pixel_values"),
                        image_grid_thw=clean.get("image_grid_thw"),
                        num_images=clean.get("num_images"),
                        pixel_attention_mask=clean.get("pixel_attention_mask"),
                        spatial_shapes=clean.get("spatial_shapes"),
                        num_tiles=clean.get("num_tiles"),
                        image_sizes=clean.get("image_sizes"),
                        token_type_ids=clean.get("token_type_ids"),
                        mm_token_type_ids=clean.get("mm_token_type_ids"),
                        image_position_ids=clean.get("image_position_ids"),
                    )
                    full_entropy_mask = self.get_high_entropy_mask(
                        full_entropies, full_mask, 1.0 - top_q
                    )
                full_effective_tokens = (full_mask * full_entropy_mask).sum().float().clamp(min=1.0)
            else:
                full_effective_tokens = full_mask.sum().float().clamp(min=1.0)

            state = {
                "seen_mask": row_mask_bool.clone(),
                "apply_coef": apply_coef,
                "full_effective_tokens": full_effective_tokens,
                "full_entropy_mask": full_entropy_mask,
            }
            self._graft_mixed_entropy_state = state
        else:
            state["seen_mask"] = state["seen_mask"] | row_mask_bool

        is_final_subset = bool(state["seen_mask"].all())
        full_entropy_mask = state["full_entropy_mask"]

        # Intercept `_get_per_token_logps_and_entropies` so `entropies` is computed with
        # `entropy_requires_grad=True`, then temporarily suppress TRL's subset-normalized
        # entropy bonus & premature controller update inside `super()._compute_loss`.
        captured: dict[str, torch.Tensor | None] = {"entropies": None}
        orig_logps_fn = self._get_per_token_logps_and_entropies
        orig_high_ent_fn = getattr(self, "get_high_entropy_mask", None)

        def _capture_logps_and_suppress_trl_entropy(*fn_args: Any, **fn_kwargs: Any) -> Any:
            logps, entropies, aux_loss = orig_logps_fn(*fn_args, **fn_kwargs)
            captured["entropies"] = entropies
            if entropy_enabled:
                self._entropy_bonus_enabled = False
            return logps, entropies, aux_loss

        def _override_high_entropy_mask(
            entropies: torch.Tensor, sub_mask: torch.Tensor, threshold: float
        ) -> torch.Tensor:
            del entropies, threshold
            assert full_entropy_mask is not None
            return full_entropy_mask.to(device=sub_mask.device) & sub_mask.bool()

        self._get_per_token_logps_and_entropies = _capture_logps_and_suppress_trl_entropy  # type: ignore[method-assign]
        if full_entropy_mask is not None and orig_high_ent_fn is not None:
            self.get_high_entropy_mask = _override_high_entropy_mask  # type: ignore[method-assign]
        try:
            policy_loss = self._compute_loss(model, masked)
        finally:
            self._get_per_token_logps_and_entropies = orig_logps_fn  # type: ignore[method-assign]
            if full_entropy_mask is not None and orig_high_ent_fn is not None:
                self.get_high_entropy_mask = orig_high_ent_fn  # type: ignore[method-assign]
            if entropy_enabled:
                self._entropy_bonus_enabled = True

        if loss_type == "bnpo":
            full_tokens = _active_mask(clean).sum().float().clamp(min=1.0)
            sub_tokens = _active_mask(masked).sum().float()
            policy_loss = policy_loss * (sub_tokens / full_tokens)

        if not entropy_enabled:
            if is_final_subset:
                self._graft_mixed_entropy_state = None
            return policy_loss

        entropies = captured["entropies"]
        if entropies is None:
            if is_final_subset:
                self._graft_mixed_entropy_state = None
            return policy_loss

        mode = "train" if model.training else "eval"
        sub_mask = _active_mask(masked)
        effective_sub_mask = (
            sub_mask
            if full_entropy_mask is None
            else sub_mask * full_entropy_mask.to(device=sub_mask.device, dtype=sub_mask.dtype)
        )
        accumulation_factor = (
            float(
                getattr(self, "current_gradient_accumulation_steps", None)
                or getattr(self.args, "gradient_accumulation_steps", 1)
                or 1
            )
            if mode == "train"
            else 1.0
        )
        full_effective_tokens = state["full_effective_tokens"].to(
            device=entropies.device, dtype=entropies.dtype
        )
        sub_entropy_sum = (entropies * effective_sub_mask).sum()
        entropy_loss = sub_entropy_sum / full_effective_tokens / accumulation_factor
        apply_coef = float(state["apply_coef"])
        total_loss = policy_loss - apply_coef * entropy_loss

        metrics_map = getattr(self, "_metrics", None)
        if isinstance(metrics_map, Mapping) and mode in metrics_map:
            metrics_map[mode]["policy_loss"].append(
                self.accelerator.gather(policy_loss.detach()).nanmean().item()
            )

        if getattr(self, "use_adaptive_entropy", False) and mode == "train":
            stats = torch.stack(
                [sub_entropy_sum.detach(), effective_sub_mask.sum().detach().to(sub_entropy_sum.dtype)]
            )
            if getattr(self, "_entropy_window_stats", None) is None:
                self._entropy_window_stats = stats
            else:
                self._entropy_window_stats = self._entropy_window_stats + stats

            if is_final_subset and self.accelerator.sync_gradients:
                window_stats = self.accelerator.reduce(self._entropy_window_stats, reduction="sum")
                world_entropy = (window_stats[0] / window_stats[1].clamp(min=1.0)).item()
                if world_entropy <= self.args.entropy_target:
                    self.entropy_coef = min(
                        self.entropy_coef + self.args.entropy_coef_delta,
                        self.args.entropy_coef_max,
                    )
                else:
                    self.entropy_coef = max(
                        self.entropy_coef - self.args.entropy_coef_delta,
                        self.args.entropy_coef_min,
                    )
                self._last_world_entropy = world_entropy
                self._entropy_window_stats = None

        if is_final_subset:
            self._graft_mixed_entropy_state = None
            if (
                mode == "train"
                and self.accelerator.sync_gradients
                and isinstance(metrics_map, Mapping)
                and mode in metrics_map
            ):
                metrics_map[mode]["entropy_coef"].append(self.entropy_coef)

        return total_loss

    def _clip_grad_norm(self, model: Any) -> Any:
        if self._graft_config is None:
            return super()._clip_grad_norm(model)
        from actuator.adapters.trl.graft import clip_graft_gradients

        return clip_graft_gradients(
            model,
            self.args.max_grad_norm,
            accelerator=self.accelerator,
            optimizer=self.optimizer,
        )

    def _get_grad_norm(self, model: Any, grad_norm: Any = None) -> Any:
        if self._graft_config is not None and grad_norm is None:
            from actuator.adapters.trl.graft import unscale_graft_pre_grads

            unscale_graft_pre_grads(
                model,
                scaler=getattr(self.accelerator, "scaler", None),
                optimizer=self.optimizer,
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

        with graft_mode(model, "retain_only"):
            return super().prediction_step(
                model, inputs, prediction_loss_only, ignore_keys=ignore_keys
            )

    def training_step(
        self,
        model: Any,
        inputs: dict[str, Any],
        num_items_in_batch: Any = None,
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
                f"GRAFT GRPO training_step flag mismatch: {int(flagged.numel())} flag(s) for "
                f"{int(comp_ids.shape[0])} completion(s)."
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

    def _get_per_token_logps_and_entropies(self, *args: Any, **kwargs: Any) -> Any:
        result = super()._get_per_token_logps_and_entropies(*args, **kwargs)
        batch, self._weigh = self._weigh, None
        if batch is not None:
            batch["importance_sampling_ratio"] = self._sampling_weights(result[0].detach(), batch)
        return result

    def _old_is_scored(self) -> bool:
        """Whether TRL's old-policy forward would only score the policy the loss scores."""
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
        """vLLM's correction of ``batch`` with the policy's own log-probabilities as the old
        policy's, plus TRL's five sampling metrics."""
        mask = batch["completion_mask"]
        if "tool_mask" in batch:
            mask = mask * batch["tool_mask"]
        sampled = batch["sampling_per_token_logps"]
        gap = torch.nan_to_num((logps - sampled) * mask, nan=0.0)
        mode = self.vllm_importance_sampling_mode
        whole = mode in ("sequence_mask", "sequence_truncate")
        weights = torch.exp(gap.sum(dim=-1, keepdim=True) if whole else gap)
        low, high = self.vllm_importance_sampling_clip_min, self.vllm_importance_sampling_clip_max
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
        prefix = "sampling/sampling_logp_difference"
        metrics[f"{prefix}/mean"].append(
            gather(gaps.mean() if gaps.numel() else nothing).mean().item()
        )
        metrics[f"{prefix}/max"].append(
            gather(gaps.max() if gaps.numel() else nothing).max().item()
        )
        prefix = "sampling/importance_sampling_ratio"
        metrics[f"{prefix}/min"].append(
            nanmin(gather(each.min() if each.numel() else nothing)).item()
        )
        metrics[f"{prefix}/mean"].append(
            gather(each.mean() if each.numel() else nothing).nanmean().item()
        )
        metrics[f"{prefix}/max"].append(
            nanmax(gather(each.max() if each.numel() else nothing)).item()
        )
        return weights

    def _leave_out_zero_rows(self, inputs: dict[str, Any]) -> Any:
        """Drop zero-advantage rows where safe, returning the normalizer rescaling factor."""
        if self._graft_config is not None:
            return None
        if not (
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
        mask = inputs["completion_mask"]
        if "tool_mask" in inputs:
            mask = mask * inputs["tool_mask"]
        for key, value in list(inputs.items()):
            if isinstance(value, torch.Tensor) and value.dim() > 0 and value.shape[0] == rows:
                inputs[key] = value.index_select(0, kept)
        if self.loss_type == "dapo":
            return None
        if self.loss_type == "bnpo":
            return mask.index_select(0, kept).sum().clamp(min=1.0) / mask.sum().clamp(min=1.0)
        return kept.numel() / rows


class _FoldingGeneration(VLLMGeneration):
    """TRL's colocated vLLM synced by folding the LoRA adapter into vLLM's weights."""

    _layers: list[tuple[str, Any]] | None = None

    def sync_weights(self) -> None:
        if not self._layers:
            super().sync_weights()
            if self._layers is None:
                self._layers = _fold_layers(self.model, self._fix_param_name_to_vllm)
            return
        engine = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
        with torch.no_grad():
            engine.load_weights(_folded(self._layers))
        self.llm.reset_prefix_cache()


def _keeps_whole_weights(generation: VLLMGeneration) -> bool:
    return (
        generation.mode == "colocate"
        and not generation.enable_sleep_mode
        and not generation._dist.is_zero3
        and not generation._dist.is_fsdp
        and is_peft_model(generation.model)
    )


def _fold_layers(model: Any, vllm_name: Callable[..., str]) -> list[tuple[str, Any]]:
    config = getattr(model, "peft_config", None)
    if not isinstance(config, dict) or list(config) != [_ADAPTER]:
        return []
    if getattr(getattr(model, "config", None), "quantization_config", None) is not None:
        return []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and ".lora_A." not in name and ".lora_B." not in name:
            return []
    layers, bases = [], set()
    for name, module in model.named_modules():
        adapters = getattr(module, "lora_A", None)
        if not isinstance(adapters, torch.nn.ModuleDict) or len(adapters) == 0:
            continue
        if _unfoldable(module):
            return []
        weight = module.base_layer.weight
        base = (weight.untyped_storage().data_ptr(), weight.storage_offset())
        if base in bases:
            return []
        bases.add(base)
        weight_name = f"{name}.base_layer.weight".removeprefix("base_model.model.")
        layers.append(
            (
                vllm_name(
                    weight_name.replace(".base_layer", ""),
                    extra_prefixes=["modules_to_save.default."],
                ),
                module,
            )
        )
    return layers


def _unfoldable(module: Any) -> bool:
    adapters, ups = module.lora_A, getattr(module, "lora_B", {})
    base = getattr(module, "base_layer", None)
    scale = getattr(module, "scaling", {}).get(_ADAPTER)
    return bool(
        list(adapters) != [_ADAPTER]
        or _ADAPTER not in ups
        or getattr(module, "merged_adapters", None)
        or getattr(module, "disable_adapters", False)
        or getattr(module, "use_dora", {}).get(_ADAPTER, False)
        or (getattr(module, "lora_variant", None) or {}).get(_ADAPTER) is not None
        or getattr(module, "lora_bias", {}).get(_ADAPTER, False)
        or getattr(module, "fan_in_fan_out", False)
        or type(adapters[_ADAPTER]) is not torch.nn.Linear
        or type(ups[_ADAPTER]) is not torch.nn.Linear
        or isinstance(scale, bool)
        or not isinstance(scale, (int, float))
        or not isinstance(base, torch.nn.Linear)
        or base.weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or base.weight.requires_grad
    )


def _folded(layers: list[tuple[str, Any]]) -> Iterator[tuple[str, torch.Tensor]]:
    for name, module in layers:
        weight = module.base_layer.weight
        down = module.lora_A[_ADAPTER].weight.to(weight.dtype).float()
        up = module.lora_B[_ADAPTER].weight.to(weight.dtype).float()
        scale = module.scaling[_ADAPTER]
        folded = torch.empty_like(weight)
        rows = max(1, _FOLD_CHUNK_BYTES // (4 * weight.shape[1]))
        for start in range(0, weight.shape[0], rows):
            end = start + rows
            torch.add(weight[start:end], up[start:end] @ down, alpha=scale, out=folded[start:end])
        yield name, folded


def _random(model: Any) -> bool:
    for module in model.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd) and _positive(module.p):
            return True
        if any(
            _positive(getattr(module, n, None))
            for n in ("jitter_noise", "rank_dropout", "module_dropout")
        ):
            return True
    config = getattr(model, "config", None)
    for part in (config, getattr(config, "text_config", None)):
        if part is None:
            continue
        for key, value in part.to_dict().items():
            if (
                ("dropout" in key or key.endswith("pdrop") or "jitter" in key)
                and not key.startswith("classifier")
                and _positive(value)
            ):
                return True
    return False


def _routed(model: Any) -> bool:
    config = getattr(model, "config", None)
    names = (
        "num_experts",
        "num_local_experts",
        "n_routed_experts",
        "moe_num_experts",
        "num_experts_per_tok",
    )
    for part in (config, getattr(config, "text_config", None)):
        if part is not None and any(_positive_count(getattr(part, n, None)) for n in names):
            return True
    return False


def _positive(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_positive(v) for v in value.values())
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _positive_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


# ---------------------------------------------------------------------------
# Component 1: Token-Level Trajectory Stitching, AdvRangeGate & Versioning
# ---------------------------------------------------------------------------


_TOKEN_ROLE_NON_TRAINABLE = 0
_TOKEN_ROLE_ACTION = 1
_TOKEN_ROLE_COMPACTION = 2


@dataclass
class TurnSegment:
    """One contiguous segment of a multi-turn rollout trajectory at the token level."""

    token_ids: list[int]
    logprobs: list[float]
    loss_mask: list[int]
    role: Literal["assistant", "compaction", "tool", "env"] = "assistant"


@dataclass
class Trajectory:
    """One complete single-turn or multi-turn rollout ready for advantage & loss computation."""

    prompt_id: str
    policy_version: int
    end_policy_version: int
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    completion_logprobs: list[float]
    loss_mask: list[int]
    completion_text: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    reward: float = math.nan
    advantage: float = 0.0
    num_turns: int = 1
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    episode_id: str = ""
    segment_index: int = 0
    num_segments: int = 1
    segment_role: Literal["action", "compaction", "mixed"] = "mixed"
    token_weights: list[float] | None = None
    token_roles: list[int] | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and math.isfinite(self.reward) and any(self.loss_mask)

    def staleness(self, current_version: int) -> int:
        return max(0, current_version - self.policy_version)


@dataclass
class RolloutBatch:
    """A full signal-bearing batch of admitted, advantage-scored trajectories."""

    trajectories: list[Trajectory]
    policy_version: int
    mean_staleness: float = 0.0
    max_staleness: int = 0
    oversample_groups: int = 0
    rejected_zero_var: int = 0
    dropped_stale: int = 0

    def min_policy_version(self) -> int:
        if not self.trajectories:
            return self.policy_version
        return min(t.policy_version for t in self.trajectories)


def _stitch_trajectory_with_roles(
    segments: Sequence[TurnSegment],
) -> tuple[list[int], list[float], list[int], list[int]]:
    """Stitch multi-turn token segments and emit per-token role tags alongside loss masks."""
    completion_ids: list[int] = []
    completion_logprobs: list[float] = []
    loss_mask: list[int] = []
    token_roles: list[int] = []
    for seg in segments:
        n = len(seg.token_ids)
        if len(seg.logprobs) != n or len(seg.loss_mask) != n:
            raise ValueError(
                f"TurnSegment length mismatch: token_ids={n}, "
                f"logprobs={len(seg.logprobs)}, loss_mask={len(seg.loss_mask)}"
            )
        trainable_role = (
            _TOKEN_ROLE_COMPACTION if seg.role == "compaction" else _TOKEN_ROLE_ACTION
        )
        completion_ids.extend(int(t) for t in seg.token_ids)
        completion_logprobs.extend(float(lp) for lp in seg.logprobs)
        for m in seg.loss_mask:
            active = 1 if m else 0
            loss_mask.append(active)
            token_roles.append(trainable_role if active else _TOKEN_ROLE_NON_TRAINABLE)
    return completion_ids, completion_logprobs, loss_mask, token_roles


def _episode_buckets(group: Sequence[Trajectory]) -> list[tuple[str, list[int]]]:
    """Group trajectory indices by ``episode_id`` (empty IDs stay 1:1 per trajectory)."""
    buckets: dict[str, list[int]] = {}
    for idx, traj in enumerate(group):
        key = traj.episode_id if traj.episode_id else f"__traj_{idx}"
        buckets.setdefault(key, []).append(idx)
    return list(buckets.items())


def _is_valid_episode(group: Sequence[Trajectory], indices: Sequence[int]) -> bool:
    """Return True iff the episode did not fail, has finite reward, and has trainable tokens."""
    if not indices:
        return False
    if any(group[i].error is not None or not math.isfinite(group[i].reward) for i in indices):
        return False
    return any(group[i].ok for i in indices)


def compute_group_advantages(
    group: Sequence[Trajectory],
    *,
    scale_rewards: Literal["group", "none"] = "group",
    eps: float = 1e-6,
) -> list[float]:
    """Compute GRPO group-relative advantages for valid episodes in ``group``.

    When trajectories share an ``episode_id`` (multi-segment episodes), mean and std are computed
    strictly across unique valid episodes and broadcast to every valid segment of each episode so
    unequal segment counts never skew the group baseline. Single-segment trajectories with empty
    ``episode_id`` behave 1:1 per trajectory. Failed or NaN-reward episodes receive ``0.0`` and
    are excluded from the baseline.
    """
    buckets = _episode_buckets(group)
    valid_buckets = [
        indices for _, indices in buckets if _is_valid_episode(group, indices)
    ]
    if not valid_buckets:
        for traj in group:
            traj.advantage = 0.0
        return [0.0] * len(group)

    rewards = [group[indices[0]].reward for indices in valid_buckets]
    mean_r = sum(rewards) / len(rewards)
    if scale_rewards == "group" and len(rewards) > 1:
        var = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std = math.sqrt(var)
    else:
        std = 1.0

    out = [0.0] * len(group)
    for traj in group:
        traj.advantage = 0.0
    for indices, ep_reward in zip(valid_buckets, rewards, strict=True):
        diff = ep_reward - mean_r
        if scale_rewards == "group":
            adv = 0.0 if std < eps else diff / (std + eps)
        else:
            adv = diff
        for idx in indices:
            seg_adv = adv if group[idx].ok else 0.0
            group[idx].advantage = seg_adv
            out[idx] = seg_adv
    return out


def _resolve_token_roles(traj: Trajectory) -> list[int]:
    """Return per-token role tags aligned to ``traj.loss_mask``."""
    n = len(traj.loss_mask)
    if traj.token_roles is not None and len(traj.token_roles) == n:
        return [
            int(r) if m else _TOKEN_ROLE_NON_TRAINABLE
            for r, m in zip(traj.token_roles, traj.loss_mask, strict=True)
        ]
    default_role = (
        _TOKEN_ROLE_COMPACTION if traj.segment_role == "compaction" else _TOKEN_ROLE_ACTION
    )
    return [default_role if m else _TOKEN_ROLE_NON_TRAINABLE for m in traj.loss_mask]


def assign_segment_token_weights(
    batch_trajectories: Sequence[Trajectory],
    *,
    mode: Literal["uniform", "episode_token_norm", "foldact_split"] = "episode_token_norm",
    compaction_weight: float = 0.5,
    foldact_alpha: float = 0.35,
) -> list[list[float] | None]:
    """Assign per-token credit weights across single- or multi-segment episodes in a batch.

    Modes:
    - ``"uniform"``: leaves ``token_weights = None`` (equivalent to ``1.0`` on masked tokens).
    - ``"episode_token_norm"``: scales every episode inversely by its total trainable token count
      ``N_e`` and multiplies compaction-role tokens by ``compaction_weight``, then normalizes so
      the mean active token weight across the batch is ``1.0``.
    - ``"foldact_split"``: allocates fraction ``foldact_alpha`` of each episode's credit to
      compaction tokens and ``1 - foldact_alpha`` to action tokens (falling back to ``1 / N_e``
      when an episode contains only one trainable role), normalized to batch active mean ``1.0``.
    """
    if mode == "uniform":
        for traj in batch_trajectories:
            traj.token_weights = None
        return [None] * len(batch_trajectories)
    if mode not in ("episode_token_norm", "foldact_split"):
        raise ValueError(f"Unsupported segment_credit_mode {mode!r}")
    if compaction_weight < 0.0:
        raise ValueError(f"compaction_weight must be >= 0.0, got {compaction_weight}")
    if not (0.0 <= foldact_alpha <= 1.0):
        raise ValueError(f"foldact_alpha must be in [0.0, 1.0], got {foldact_alpha}")

    buckets = _episode_buckets(batch_trajectories)
    roles_per_traj = [_resolve_token_roles(t) for t in batch_trajectories]

    ep_action: dict[str, int] = {}
    ep_compact: dict[str, int] = {}
    ep_total: dict[str, int] = {}
    ep_valid: dict[str, bool] = {}

    for key, indices in buckets:
        valid = _is_valid_episode(batch_trajectories, indices)
        ep_valid[key] = valid
        n_act = 0
        n_cmp = 0
        for idx in indices:
            if not batch_trajectories[idx].ok:
                continue
            for r in roles_per_traj[idx]:
                if r == _TOKEN_ROLE_COMPACTION:
                    n_cmp += 1
                elif r == _TOKEN_ROLE_ACTION:
                    n_act += 1
        ep_action[key] = n_act
        ep_compact[key] = n_cmp
        ep_total[key] = n_act + n_cmp

    active_ep_counts = [
        ep_total[key] for key, _ in buckets if ep_valid[key] and ep_total[key] > 0
    ]
    if not active_ep_counts:
        out_empty: list[list[float] | None] = []
        for traj in batch_trajectories:
            w_empty = [0.0] * len(traj.completion_token_ids)
            traj.token_weights = w_empty
            out_empty.append(w_empty)
        return out_empty

    mean_ep_tokens = sum(active_ep_counts) / len(active_ep_counts)
    raw_weights: list[list[float]] = [
        [0.0] * len(t.completion_token_ids) for t in batch_trajectories
    ]

    for key, indices in buckets:
        if not ep_valid[key] or ep_total[key] <= 0:
            continue
        n_tot = ep_total[key]
        n_act = ep_action[key]
        n_cmp = ep_compact[key]
        if mode == "episode_token_norm":
            base = mean_ep_tokens / max(n_tot, 1)
            w_act = base
            w_cmp = base * float(compaction_weight)
        else:
            if n_act > 0 and n_cmp > 0:
                w_cmp = float(foldact_alpha) * (mean_ep_tokens / n_cmp)
                w_act = (1.0 - float(foldact_alpha)) * (mean_ep_tokens / n_act)
            else:
                fallback = mean_ep_tokens / max(n_tot, 1)
                w_act = fallback
                w_cmp = fallback
        for idx in indices:
            traj = batch_trajectories[idx]
            if not traj.ok:
                continue
            roles = roles_per_traj[idx]
            raw_weights[idx] = [
                w_cmp
                if r == _TOKEN_ROLE_COMPACTION
                else (w_act if r == _TOKEN_ROLE_ACTION else 0.0)
                for r in roles
            ]

    active_weight_sum = 0.0
    active_token_count = 0
    for idx, traj in enumerate(batch_trajectories):
        if not traj.ok:
            continue
        for w, m in zip(raw_weights[idx], traj.loss_mask, strict=True):
            if m:
                active_weight_sum += w
                active_token_count += 1

    scale = (
        (active_token_count / active_weight_sum)
        if active_weight_sum > 0.0 and active_token_count > 0
        else 1.0
    )

    out: list[list[float] | None] = []
    for idx, traj in enumerate(batch_trajectories):
        scaled = [w * scale if w != 0.0 else 0.0 for w in raw_weights[idx]]
        traj.token_weights = scaled
        out.append(scaled)
    return out


@dataclass
class AdvRangeGate:
    """Dynamic advantage-range admission gate for async GRPO rollout groups.

    Rejects rollout groups whose trainable advantages all fall inside
    ``[reject_min, reject_max]`` (default ``[0.0, 0.0]`` — zero-variance groups where every
    completion earned the exact same reward and would waste an optimizer step).
    """

    reject_min: float = 0.0
    reject_max: float = 0.0
    min_std: float = 1e-8
    enabled: bool = True
    groups_seen: int = 0
    groups_admitted: int = 0
    groups_rejected_zero_var: int = 0
    groups_rejected_all_failed: int = 0

    def admit(self, group: Sequence[Trajectory]) -> bool:
        """Return ``True`` if ``group`` carries non-trivial learning signal."""
        self.groups_seen += 1
        buckets = _episode_buckets(group)
        valid_buckets = [
            indices for _, indices in buckets if _is_valid_episode(group, indices)
        ]
        if not valid_buckets:
            self.groups_rejected_all_failed += 1
            return False
        if not self.enabled:
            self.groups_admitted += 1
            return True

        advantages: list[float] = []
        rewards: list[float] = []
        for indices in valid_buckets:
            rep = next((group[i] for i in indices if group[i].ok), group[indices[0]])
            advantages.append(rep.advantage)
            rewards.append(rep.reward)
        mean_r = sum(rewards) / len(rewards)
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))

        all_in_reject_band = all(self.reject_min <= adv <= self.reject_max for adv in advantages)
        if all_in_reject_band or std_r < self.min_std:
            self.groups_rejected_zero_var += 1
            return False
        self.groups_admitted += 1
        return True

    @property
    def acceptance_rate(self) -> float:
        return (self.groups_admitted / self.groups_seen) if self.groups_seen else 1.0


def min_fresh_version(current_version: int, max_off_policy_steps: int) -> int:
    """Oldest policy version allowed to train when the policy is at ``current_version``."""
    return current_version - max(0, int(max_off_policy_steps))


class PolicyVersionTracker:
    """Thread-safe monotonic policy version tracker for bounded staleness."""

    def __init__(self, initial: int = 0) -> None:
        self._version = int(initial)
        self._lock = threading.Lock()

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def advance(self, new_version: int | None = None) -> int:
        with self._lock:
            if new_version is None:
                self._version += 1
            else:
                self._version = max(self._version, int(new_version))
            return self._version

    def is_stale(self, policy_version: int, max_off_policy_steps: int) -> bool:
        return policy_version < min_fresh_version(self.version, max_off_policy_steps)


# ---------------------------------------------------------------------------
# Component 2: Off-Policy Clipped IS / IPO / IcePop / CISPO Loss
# ---------------------------------------------------------------------------


@dataclass
class OffPolicyLossConfig:
    """Configuration for off-policy importance-sampling RL losses."""

    loss_type: Literal["icepop", "ipo", "ppo", "cispo", "dapo", "dr_grpo", "trl"] = "icepop"
    ratio_low: float = 0.5
    ratio_high: float = 2.0
    ipo_eps: float = 0.2
    max_importance_ratio: float = 10.0
    beta: float = 0.0
    adv_tau: float = 1.0
    max_completion_length: int | None = None


def _capped_importance_ratio(log_ratio: torch.Tensor, max_ratio: float) -> torch.Tensor:
    max_log = log_ratio.new_tensor(max(max_ratio, 1.0)).log()
    capped = log_ratio.detach().clamp(max=max_log)
    return torch.exp(capped + (log_ratio - log_ratio.detach()))


def _mismatch_kl(log_ratio: torch.Tensor) -> torch.Tensor:
    clamped = log_ratio.clamp(min=-20.0, max=20.0)
    return torch.expm1(clamped) - clamped


def compute_off_policy_loss(
    trainer_logprobs: torch.Tensor,
    inference_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    config: OffPolicyLossConfig,
    *,
    ref_logprobs: torch.Tensor | None = None,
    token_weights: torch.Tensor | None = None,
    weight_normalizer: torch.Tensor | float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute token-level off-policy RL loss with IS correction (IcePop / IPO / PPO / CISPO).

    Args:
        trainer_logprobs: ``(B, T)`` log-probabilities under the current training policy.
        inference_logprobs: ``(B, T)`` log-probabilities recorded by the vLLM sampler.
        advantages: ``(B,)`` or ``(B, T)`` group-relative advantages.
        loss_mask: ``(B, T)`` binary/bool mask (``1`` on assistant tokens, ``0`` on padding
            and environment/tool observation tokens).
        config: :class:`OffPolicyLossConfig` selecting ``icepop``, ``ipo``, ``ppo``, or ``cispo``.
        ref_logprobs: Optional ``(B, T)`` reference log-probabilities when ``config.beta > 0``.
        token_weights: Optional ``(B, T)`` non-negative per-token credit weights. When ``None``
            (and ``weight_normalizer is None``), loss computation is bit-for-bit unweighted.
        weight_normalizer: Optional scalar denominator overriding ``w.sum()`` when accumulating
            weighted microbatches across a full generation batch.

    Returns:
        ``(scalar_loss, metrics_dict)``. Always anchors the autograd graph even if every token
        in a microbatch is masked so DDP/FSDP2 all-reduce stays synchronized.
    """
    if advantages.dim() == 1:
        advantages = advantages.unsqueeze(1).expand_as(trainer_logprobs)
    elif advantages.shape != trainer_logprobs.shape:
        advantages = advantages.expand_as(trainer_logprobs)

    mask = loss_mask.bool()
    anchor = trainer_logprobs.sum() * 0.0
    if not bool(mask.any()):
        return anchor, {
            "is_masked": 1.0,
            "is_clipped": 0.0,
            "mismatch_kl": 0.0,
            "mean_ratio": 1.0,
        }

    t_lp = trainer_logprobs[mask]
    i_lp = torch.nan_to_num(inference_logprobs[mask].to(t_lp.dtype), nan=0.0)
    adv = config.adv_tau * advantages[mask].to(t_lp.dtype)
    log_ratio = t_lp - i_lp
    detached_log_ratio = log_ratio.detach()
    mismatch = _mismatch_kl(detached_log_ratio)

    w: torch.Tensor | None = None
    denom: torch.Tensor | None = None
    has_positive_weight = True
    if token_weights is not None:
        w = torch.nan_to_num(token_weights[mask].to(t_lp.dtype), nan=0.0).clamp(min=0.0)
        has_positive_weight = bool((w > 0).any())
        if weight_normalizer is not None:
            denom = torch.as_tensor(
                weight_normalizer, dtype=t_lp.dtype, device=t_lp.device
            ).clamp(min=1e-6)
        else:
            denom = w.sum().clamp(min=1e-6)

    is_masked = torch.zeros_like(t_lp, dtype=torch.bool)
    is_clipped = torch.zeros_like(t_lp, dtype=torch.bool)

    if config.loss_type == "icepop":
        log_low = t_lp.new_tensor(max(config.ratio_low, 1e-6)).log()
        log_high = t_lp.new_tensor(max(config.ratio_high, 1e-6)).log()
        is_masked = (detached_log_ratio < log_low) | (detached_log_ratio > log_high)
        keep = ~is_masked
        if bool(keep.any()) and has_positive_weight:
            ratio = _capped_importance_ratio(log_ratio[keep], config.max_importance_ratio)
            pg_terms = -adv[keep] * ratio
            if w is not None and denom is not None:
                pg_loss = (w[keep] * pg_terms).sum() / denom
            else:
                pg_loss = pg_terms.sum() / t_lp.numel()
        else:
            pg_loss = anchor
    elif config.loss_type == "ipo":
        # Numerically stable |exp(t_lp) - exp(i_lp)| via expm1 (avoids cancellation near 0).
        larger = torch.maximum(t_lp.detach(), i_lp.detach())
        smaller = torch.minimum(t_lp.detach(), i_lp.detach())
        abs_prob_diff = torch.exp(larger) * -torch.expm1(smaller - larger)
        is_masked = abs_prob_diff > config.ipo_eps
        keep = ~is_masked
        if bool(keep.any()) and has_positive_weight:
            ratio = _capped_importance_ratio(log_ratio[keep], config.max_importance_ratio)
            pg_terms = -adv[keep] * ratio
            if w is not None and denom is not None:
                pg_loss = (w[keep] * pg_terms).sum() / denom
            else:
                pg_loss = pg_terms.sum() / t_lp.numel()
        else:
            pg_loss = anchor
    elif config.loss_type in ("ppo", "dapo", "dr_grpo"):
        ratio = _capped_importance_ratio(log_ratio, config.max_importance_ratio)
        clipped_ratio = ratio.clamp(config.ratio_low, config.ratio_high)
        per_tok = -torch.minimum(adv * ratio, adv * clipped_ratio)
        is_clipped = ((adv > 0) & (ratio.detach() > config.ratio_high)) | (
            (adv < 0) & (ratio.detach() < config.ratio_low)
        )
        if not has_positive_weight:
            pg_loss = anchor
        elif (
            config.loss_type == "dr_grpo"
            and config.max_completion_length
            and weight_normalizer is None
        ):
            dr_denom = max(
                float(int(trainer_logprobs.shape[0]) * int(config.max_completion_length)),
                1e-8,
            )
            pg_loss = ((w * per_tok) if w is not None else per_tok).sum() / dr_denom
        elif w is not None and denom is not None:
            pg_loss = (w * per_tok).sum() / denom
        else:
            pg_loss = per_tok.mean()
    elif config.loss_type == "cispo":
        log_low = t_lp.new_tensor(max(config.ratio_low, 1e-6)).log()
        log_high = t_lp.new_tensor(max(config.ratio_high, 1e-6)).log()
        clipped_log = detached_log_ratio.clamp(min=log_low, max=log_high)
        is_clipped = (detached_log_ratio < log_low) | (detached_log_ratio > log_high)
        weight = clipped_log.exp()
        per_tok = -weight * adv * t_lp
        if not has_positive_weight:
            pg_loss = anchor
        elif w is not None and denom is not None:
            pg_loss = (w * per_tok).sum() / denom
        else:
            pg_loss = per_tok.mean()
    else:
        raise ValueError(f"Unsupported off-policy loss_type {config.loss_type!r}")

    total_loss = pg_loss
    kl_mean = 0.0
    if config.beta > 0.0 and ref_logprobs is not None:
        ref_lp = ref_logprobs[mask].to(t_lp.dtype)
        diff = (ref_lp - t_lp).clamp(min=-20.0, max=20.0)
        per_tok_kl = torch.expm1(diff) - diff
        if w is not None and denom is not None:
            kl_loss = (w * per_tok_kl).sum() / denom if has_positive_weight else anchor
        else:
            kl_loss = per_tok_kl.mean()
        total_loss = total_loss + config.beta * kl_loss
        kl_mean = float(per_tok_kl.detach().mean().item())

    metrics = {
        "is_masked": float(is_masked.float().mean().item()),
        "is_clipped": float(is_clipped.float().mean().item()),
        "mismatch_kl": float(mismatch.mean().item()),
        "mean_ratio": float(detached_log_ratio.clamp(-10.0, 10.0).exp().mean().item()),
    }
    if config.beta > 0.0 and ref_logprobs is not None:
        metrics["kl"] = kl_mean
    return total_loss + anchor, metrics


# ---------------------------------------------------------------------------
# Component 3: Async vLLM Inference Client (stdlib HTTP, exact token IDs)
# ---------------------------------------------------------------------------


@dataclass
class GenerationOutput:
    """One completion returned by :class:`AsyncVLLMInferenceClient`."""

    prompt_token_ids: list[int]
    token_ids: list[int]
    logprobs: list[float]
    text: str = ""
    finish_reason: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)


def _parse_vllm_choice(
    choice: Mapping[str, Any],
    fallback_prompt_ids: Sequence[int],
    tokenizer: Any = None,
) -> GenerationOutput:
    """Parse one vLLM ``/v1/completions`` or ``/v1/chat/completions`` choice into exact tokens."""
    prompt_ids = list(choice.get("prompt_token_ids") or fallback_prompt_ids)
    token_ids_raw = choice.get("token_ids")
    text = str(choice.get("text") or "")
    tool_calls: list[ToolCall] = []

    msg = choice.get("message")
    if isinstance(msg, Mapping):
        if not text:
            text = str(msg.get("content") or "")
        for idx, raw_tc in enumerate(msg.get("tool_calls") or ()):
            fn = raw_tc.get("function", {}) if isinstance(raw_tc, Mapping) else {}
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            tool_calls.append(
                ToolCall(
                    name=str(fn.get("name", "")),
                    arguments=args if isinstance(args, dict) else {},
                    call_id=str(raw_tc.get("id") or f"call_{idx}"),
                )
            )

    lp_block = choice.get("logprobs")
    parsed_ids: list[int] = []
    parsed_lps: list[float] = []

    if isinstance(lp_block, Mapping):
        if "content" in lp_block and isinstance(lp_block["content"], list):
            for entry in lp_block["content"]:
                lp = entry.get("logprob", 0.0)
                parsed_lps.append(0.0 if lp is None or math.isnan(float(lp)) else float(lp))
                tok_str = str(entry.get("token", ""))
                if tok_str.startswith("token_id:"):
                    parsed_ids.append(int(tok_str.removeprefix("token_id:")))
        elif "token_logprobs" in lp_block:
            raw_lps = lp_block.get("token_logprobs") or []
            raw_toks = lp_block.get("tokens") or []
            for lp in raw_lps:
                parsed_lps.append(0.0 if lp is None or math.isnan(float(lp)) else float(lp))
            for tok in raw_toks:
                tok_str = str(tok)
                if tok_str.startswith("token_id:"):
                    parsed_ids.append(int(tok_str.removeprefix("token_id:")))

    if isinstance(token_ids_raw, list) and token_ids_raw:
        token_ids = [int(t) for t in token_ids_raw]
    elif parsed_ids:
        token_ids = parsed_ids
    elif tokenizer is not None and text:
        token_ids = list(tokenizer.encode(text, add_special_tokens=False))
    else:
        token_ids = []

    if len(parsed_lps) < len(token_ids):
        parsed_lps.extend([0.0] * (len(token_ids) - len(parsed_lps)))
    elif len(parsed_lps) > len(token_ids):
        parsed_lps = parsed_lps[: len(token_ids)]

    if not text and token_ids and tokenizer is not None:
        text = tokenizer.decode(token_ids, skip_special_tokens=True)

    return GenerationOutput(
        prompt_token_ids=[int(t) for t in prompt_ids],
        token_ids=token_ids,
        logprobs=parsed_lps,
        text=text,
        finish_reason=str(choice.get("finish_reason") or ""),
        tool_calls=tool_calls,
    )


GenerateFn = Callable[..., Awaitable[list[GenerationOutput]]]


class AsyncVLLMInferenceClient:
    """Async HTTP client for a vLLM OpenAI-compatible inference server (stdlib HTTP)."""

    def __init__(
        self,
        base_url: str,
        *,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
        tokenizer: Any = None,
        generate_fn: GenerateFn | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.tokenizer = tokenizer
        self._generate_fn = generate_fn
        self._resolved_model: str | None = model
        self._model_lock = threading.Lock()

    def set_model(self, model_name: str) -> None:
        """Update the target model or runtime LoRA adapter name thread-safely."""
        name = str(model_name).strip()
        if not name:
            raise ValueError("model_name must be a non-empty string")
        with self._model_lock:
            self.model = name
            self._resolved_model = name

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _resolve_model_sync(self) -> str:
        with self._model_lock:
            if self._resolved_model:
                return self._resolved_model
        url = f"{self.base_url}/v1/models"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        with urllib.request.urlopen(req, timeout=min(self.timeout, 15.0)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        entries = data.get("data") or []
        if not entries:
            raise RuntimeError(f"vLLM server at {self.base_url} reported no loaded models")
        resolved = str(entries[0]["id"])
        with self._model_lock:
            if self._resolved_model is None:
                self._resolved_model = resolved
            return self._resolved_model

    def _post_completions_sync(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/v1/completions"
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=self._headers(), method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    async def generate(
        self,
        prompt_token_ids: Sequence[int],
        *,
        n: int = 1,
        max_tokens: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        stop: Sequence[str] | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> list[GenerationOutput]:
        if self._generate_fn is not None:
            return await self._generate_fn(
                list(prompt_token_ids),
                n=n,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                stop=list(stop) if stop else None,
            )

        model = await asyncio.to_thread(self._resolve_model_sync)
        payload: dict[str, Any] = {
            "model": model,
            "prompt": list(prompt_token_ids),
            "n": int(n),
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "repetition_penalty": float(repetition_penalty),
            "logprobs": 0,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
        }
        if top_k is not None:
            payload["top_k"] = int(top_k)
        if min_p and min_p > 0.0:
            payload["min_p"] = float(min_p)
        if stop:
            payload["stop"] = list(stop)
        if extra_body:
            payload.update(extra_body)

        response = await asyncio.to_thread(self._post_completions_sync, payload)
        choices = response.get("choices") or []
        return [
            _parse_vllm_choice(choice, prompt_token_ids, tokenizer=self.tokenizer)
            for choice in choices
        ]


# ---------------------------------------------------------------------------
# Component 4: AsyncRolloutOrchestrator
# ---------------------------------------------------------------------------


@dataclass
class AsyncOrchestratorConfig:
    """Configuration for :class:`AsyncRolloutOrchestrator` and :class:`AsyncAgenticGRPOTrainer`."""

    vllm_base_url: str = "http://127.0.0.1:8000"
    model_name: str | None = None
    group_size: int = 8
    groups_per_batch: int = 1
    max_concurrent_rollouts: int = 32
    max_off_policy_steps: int = 2
    max_turns: int = 6
    max_completion_length: int = 2048
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    adv_gate: AdvRangeGate = field(default_factory=AdvRangeGate)
    max_oversample_factor: int = 8
    queue_maxsize: int = 4
    scale_rewards: Literal["group", "none"] = "group"
    off_policy_loss: OffPolicyLossConfig = field(default_factory=OffPolicyLossConfig)
    weight_sync_interval: int = 1
    non_blocking_weight_sync: bool = False
    stop_strings: list[str] | None = None
    request_timeout: float = 120.0
    batch_timeout: float | None = None
    enable_thinking: bool | None = None
    max_segment_tokens: int | None = None
    max_turn_tokens: int | None = None
    max_segments_per_episode: int = 12
    # "uniform": every trainable token counts once (0.2.3's loss, which had no token weights);
    # the other two are opt-in (assign_segment_token_weights).
    segment_credit_mode: Literal["uniform", "episode_token_norm", "foldact_split"] = "uniform"
    compaction_token_weight: float = 0.5
    foldact_compaction_alpha: float = 0.35


@dataclass
class OrchestratorMetrics:
    """Cumulative orchestrator statistics exposed to trainer logs and receipts."""

    batches_emitted: int = 0
    groups_dispatched: int = 0
    groups_admitted: int = 0
    groups_rejected_zero_var: int = 0
    groups_dropped_stale: int = 0
    rollouts_completed: int = 0
    rollouts_failed: int = 0
    failure_causes: Counter[str] = field(default_factory=Counter)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "batches_emitted": self.batches_emitted,
                "groups_dispatched": self.groups_dispatched,
                "groups_admitted": self.groups_admitted,
                "groups_rejected_zero_var": self.groups_rejected_zero_var,
                "groups_dropped_stale": self.groups_dropped_stale,
                "rollouts_completed": self.rollouts_completed,
                "rollouts_failed": self.rollouts_failed,
                "failure_causes": dict(sorted(self.failure_causes.items())),
            }


def _tokenize_prompt(
    tokenizer: Any,
    prompt: Any,
    *,
    tools_schema: list[Any] | None = None,
    enable_thinking: bool | None = None,
) -> list[int]:
    """Tokenize a string or chat message list into exact prompt token IDs."""
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
        return list(prompt)
    if isinstance(prompt, list) and hasattr(tokenizer, "apply_chat_template"):
        kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
        if tools_schema:
            kwargs["tools"] = tools_schema
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        try:
            rendered = tokenizer.apply_chat_template(prompt, **kwargs)
        except TypeError:
            kwargs.pop("tools", None)
            try:
                rendered = tokenizer.apply_chat_template(prompt, **kwargs)
            except TypeError:
                kwargs.pop("enable_thinking", None)
                rendered = tokenizer.apply_chat_template(prompt, **kwargs)
        if isinstance(rendered, Mapping) and "input_ids" in rendered:
            return [int(t) for t in rendered["input_ids"]]
        if hasattr(rendered, "input_ids"):
            return [int(t) for t in rendered.input_ids]
        return [int(t) for t in rendered]
    text = (
        prompt
        if isinstance(prompt, str)
        else "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}"
            for m in prompt
            if isinstance(m, Mapping)
        )
    )
    encoded = tokenizer(text, add_special_tokens=True)
    ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(t) for t in ids]


def _normalize_messages(prompt: Any) -> list[dict[str, Any]]:
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], Mapping):
        return [dict(m) for m in prompt]
    return [{"role": "user", "content": str(prompt)}]


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(t) for t in ids]


def _special_token_ids(tokenizer: Any) -> set[int]:
    specials: set[int] = set()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int):
        specials.add(eos_id)
    elif isinstance(eos_id, (list, tuple, set)):
        specials.update(int(x) for x in eos_id if isinstance(x, int))
    all_special = getattr(tokenizer, "all_special_ids", None)
    if all_special:
        specials.update(int(x) for x in all_special if isinstance(x, int))
    return specials


def _tokenize_observation(
    tokenizer: Any,
    observation: str,
    *,
    role: str = "user",
    prev_token_ids: Sequence[int] | None = None,
    messages_before: Sequence[Mapping[str, Any]] | None = None,
    enable_thinking: bool | None = None,
) -> list[int]:
    """Tokenize a tool/environment observation appended between multi-turn assistant replies.

    When ``tokenizer`` carries a real ``chat_template`` and ``messages_before`` is provided,
    renders exact model-agnostic chat-turn boundary tokens (closing the assistant turn if
    ``prev_token_ids`` did not already terminate on the closing special token, opening the
    observation turn for ``role``, and appending the assistant generation prompt). Otherwise
    preserves the default ``\\n{observation}\\n`` encoding for non-chat tokenizers.
    """
    if (
        messages_before is not None
        and bool(getattr(tokenizer, "chat_template", None))
        and hasattr(tokenizer, "apply_chat_template")
    ):
        sentinel = "__ACTUATOR_OBS_SENTINEL__"
        while sentinel in observation:
            sentinel = f"__ACTUATOR_OBS_{uuid.uuid4().hex[:8]}__"
        roles_to_try = [role, "user"] if role != "user" else ["user"]
        for target_role in roles_to_try:
            probe_msgs = [
                {"role": "user", "content": "x"},
                {"role": "assistant", "content": sentinel},
                {"role": target_role, "content": observation},
            ]
            tmpl_kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if enable_thinking is not None:
                tmpl_kwargs["enable_thinking"] = enable_thinking
            try:
                rendered = tokenizer.apply_chat_template(probe_msgs, **tmpl_kwargs)
            except TypeError:
                tmpl_kwargs.pop("enable_thinking", None)
                try:
                    rendered = tokenizer.apply_chat_template(probe_msgs, **tmpl_kwargs)
                except Exception as exc:  # noqa: BLE001
                    logger.debug(
                        "Chat template probe failed for role=%r: %s", target_role, exc
                    )
                    continue
            except Exception as exc:  # noqa: BLE001
                logger.debug("Chat template probe failed for role=%r: %s", target_role, exc)
                continue
            if isinstance(rendered, str) and sentinel in rendered:
                suffix = rendered[rendered.index(sentinel) + len(sentinel) :]
                suffix_ids = _encode_no_special(tokenizer, suffix)
                if prev_token_ids and suffix_ids:
                    specials = _special_token_ids(tokenizer)
                    if int(prev_token_ids[-1]) == int(suffix_ids[0]) and int(
                        suffix_ids[0]
                    ) in specials:
                        suffix_ids = suffix_ids[1:]
                return suffix_ids

    return _encode_no_special(tokenizer, f"\n{observation}\n")


class AsyncRolloutOrchestrator:
    """Decoupled ``asyncio`` multi-turn rollout orchestrator with AdvRangeGate & bounded staleness.

    Drives concurrent rollouts against a vLLM server (single-turn prompts, Python tools,
    :class:`RolloutEnvironment`, Prime Intellect ``verifiers``, Harbor containers, or custom
    ``rollout_func``), stitches trajectories at the token ID level with zero re-tokenization
    drift, filters zero-variance groups via :class:`AdvRangeGate` while oversampling until a
    full signal-bearing batch forms, and guarantees bounded staleness via version-tagged
    sweeps before shipping any batch to the trainer.
    """

    def __init__(
        self,
        *,
        config: AsyncOrchestratorConfig,
        tokenizer: Any,
        prompt_rows: Sequence[Mapping[str, Any]],
        inference_client: AsyncVLLMInferenceClient | None = None,
        reward_funcs: Sequence[Callable[..., Any]] | None = None,
        reward_weights: Sequence[float] | None = None,
        environment: RolloutEnvironment | None = None,
        tools: Sequence[Callable[..., Any]] | None = None,
        rollout_func: Callable[..., Any] | None = None,
        version_tracker: PolicyVersionTracker | None = None,
    ) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self.prompt_rows = [dict(row) for row in prompt_rows]
        if not self.prompt_rows:
            raise ValueError("AsyncRolloutOrchestrator requires at least one prompt row")
        self.client = inference_client or AsyncVLLMInferenceClient(
            config.vllm_base_url,
            model=config.model_name,
            timeout=config.request_timeout,
            tokenizer=tokenizer,
        )
        self.reward_funcs = list(reward_funcs or ())
        self.reward_weights = (
            [float(w) for w in reward_weights]
            if reward_weights is not None
            else [1.0] * len(self.reward_funcs)
        )
        self.environment = environment
        self.tools = {fn.__name__: fn for fn in (tools or ())}
        self.rollout_func = rollout_func
        self.version_tracker = version_tracker or PolicyVersionTracker(0)
        self.adv_gate = config.adv_gate
        self.metrics = OrchestratorMetrics()

        self._row_cursor = 0
        self._cursor_lock = threading.Lock()
        self._ready_queue: queue.Queue[RolloutBatch] = queue.Queue(
            maxsize=max(1, config.queue_maxsize)
        )
        self._stop_event = threading.Event()
        self._sync_pause_event = threading.Event()
        self._sync_pause_event.set()  # set = generation allowed; cleared while swapping weights
        self._inflight_cond = threading.Condition()
        self._inflight_generates = 0
        self._worker_error: BaseException | None = None
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def _next_prompt_row(self) -> dict[str, Any]:
        with self._cursor_lock:
            row = self.prompt_rows[self._row_cursor % len(self.prompt_rows)]
            self._row_cursor += 1
            return dict(row)

    def notify_policy_version(self, new_version: int) -> int:
        """Advance policy version and immediately sweep stale batches from the ready queue."""
        version = self.version_tracker.advance(new_version)
        self._sweep_ready_queue()
        return version

    def _sweep_ready_queue(self) -> int:
        """Remove any queued batch whose oldest trajectory exceeds ``max_off_policy_steps``."""
        kept: list[RolloutBatch] = []
        dropped = 0
        while True:
            try:
                batch = self._ready_queue.get_nowait()
            except queue.Empty:
                break
            if self.version_tracker.is_stale(
                batch.min_policy_version(), self.config.max_off_policy_steps
            ):
                dropped += 1
            else:
                kept.append(batch)
        for batch in kept:
            try:
                self._ready_queue.put_nowait(batch)
            except queue.Full:
                break
        if dropped:
            with self.metrics._lock:
                self.metrics.groups_dropped_stale += dropped * self.config.groups_per_batch
        return dropped

    @contextmanager
    def pause_for_weight_sync(self) -> Iterator[None]:
        """Pause new generation requests and drain in-flight calls while swapping weights."""
        with self._inflight_cond:
            self._sync_pause_event.clear()
            deadline = time.monotonic() + self.config.request_timeout
            while self._inflight_generates > 0 and not self._stop_event.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning(
                        "Timed out waiting for %d in-flight generation request(s) before weight sync.",
                        self._inflight_generates,
                    )
                    break
                self._inflight_cond.wait(timeout=remaining)
        try:
            yield
        finally:
            with self._inflight_cond:
                self._sync_pause_event.set()
                self._inflight_cond.notify_all()

    async def _wait_sync_clear(self) -> bool:
        """Wait asynchronously on the event loop until weight sync finishes or stops."""
        deadline = time.monotonic() + self.config.request_timeout
        while not self._sync_pause_event.is_set() and not self._stop_event.is_set():
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.005)
        return self._sync_pause_event.is_set() and not self._stop_event.is_set()

    def _try_acquire_generate_slot(self) -> bool:
        """Atomically claim an in-flight generation slot iff not paused and not stopped."""
        with self._inflight_cond:
            if not self._sync_pause_event.is_set() or self._stop_event.is_set():
                return False
            self._inflight_generates += 1
            return True

    def _release_generate_slot_sync(self) -> None:
        with self._inflight_cond:
            self._inflight_generates = max(0, self._inflight_generates - 1)
            if self._inflight_generates == 0:
                self._inflight_cond.notify_all()

    async def _generate_guarded(self, *args: Any, **kwargs: Any) -> list[GenerationOutput]:
        deadline = time.monotonic() + self.config.request_timeout
        acquired = False
        while not acquired:
            if self._stop_event.is_set() or time.monotonic() >= deadline:
                return []
            if self._try_acquire_generate_slot():
                acquired = True
                break
            await asyncio.sleep(0.005)
        try:
            return await self.client.generate(*args, **kwargs)
        finally:
            if acquired:
                self._release_generate_slot_sync()

    async def _run_single_episode(
        self,
        row: Mapping[str, Any],
        prompt_id: str,
        sem: asyncio.Semaphore,
    ) -> list[Trajectory]:
        """Execute one single-turn or multi-turn (optionally segmented) episode."""
        async with sem:
            if not self._sync_pause_event.is_set():
                await self._wait_sync_clear()

            episode_id = uuid.uuid4().hex[:12]
            start_version = self.version_tracker.version
            tools_schema = self.environment.tools_schema if self.environment is not None else None
            current_prompt_ids: list[int] = []
            running_ids: list[int] = []
            messages: list[dict[str, Any]] = []
            segments: list[TurnSegment] = []
            flushed_segments: list[Trajectory] = []
            compaction_events: list[Any] = []
            last_text = ""
            segment_turns = 0
            env_state: Any = None
            env_reward: float | None = None
            error_msg: str | None = None

            def _build_segment(
                seg_list: list[TurnSegment],
                seg_prompt_ids: list[int],
                seg_messages: list[dict[str, Any]],
                seg_text: str,
                seg_turns: int,
                seg_idx: int,
                end_ver: int,
            ) -> Trajectory:
                trimmed = list(seg_list)
                while (
                    trimmed
                    and trimmed[-1].role in ("tool", "env")
                    and not any(trimmed[-1].loss_mask)
                ):
                    trimmed.pop()
                comp_ids, comp_lps, comp_mask, tok_roles = _stitch_trajectory_with_roles(trimmed)
                has_action = any(r == _TOKEN_ROLE_ACTION for r in tok_roles)
                has_compaction = any(r == _TOKEN_ROLE_COMPACTION for r in tok_roles)
                if has_compaction and not has_action:
                    seg_role: Literal["action", "compaction", "mixed"] = "compaction"
                elif has_action and not has_compaction:
                    seg_role = "action"
                else:
                    seg_role = "mixed"
                return Trajectory(
                    prompt_id=prompt_id,
                    policy_version=start_version,
                    end_policy_version=end_ver,
                    prompt_token_ids=list(seg_prompt_ids),
                    completion_token_ids=comp_ids,
                    completion_logprobs=comp_lps,
                    loss_mask=comp_mask,
                    completion_text=seg_text,
                    messages=list(seg_messages),
                    reward=math.nan,
                    num_turns=seg_turns,
                    error=None,
                    metadata=dict(row),
                    episode_id=episode_id,
                    segment_index=seg_idx,
                    num_segments=1,
                    segment_role=seg_role,
                    token_roles=tok_roles,
                )

            try:
                if self.environment is not None:
                    env_state = await asyncio.to_thread(self.environment.reset, row)

                raw_prompt = row.get("prompt", "")
                if isinstance(env_state, Mapping) and env_state.get("initial_messages"):
                    raw_prompt = env_state["initial_messages"]
                current_prompt_ids = _tokenize_prompt(
                    self.tokenizer,
                    raw_prompt,
                    tools_schema=tools_schema,
                    enable_thinking=self.config.enable_thinking,
                )
                running_ids = list(current_prompt_ids)
                messages = _normalize_messages(raw_prompt)

                max_turns = (
                    min(self.config.max_turns, self.environment.max_turns)
                    if self.environment is not None
                    else (self.config.max_turns if self.tools else 1)
                )
                max_turns = max(1, max_turns)
                max_segments = max(1, int(self.config.max_segments_per_episode))

                for _turn in range(max_turns):
                    if self.version_tracker.is_stale(
                        start_version, self.config.max_off_policy_steps
                    ):
                        error_msg = "stale_cancelled"
                        break

                    if self.config.max_segment_tokens is not None:
                        remaining = self.config.max_segment_tokens - len(running_ids)
                    else:
                        remaining = self.config.max_completion_length - sum(
                            len(s.token_ids) for s in segments
                        )
                    if self.config.max_turn_tokens is not None:
                        remaining = min(remaining, self.config.max_turn_tokens)
                    if remaining <= 0:
                        break

                    outputs = await self._generate_guarded(
                        running_ids,
                        n=1,
                        max_tokens=remaining,
                        temperature=self.config.temperature,
                        top_p=self.config.top_p,
                        top_k=self.config.top_k,
                        min_p=self.config.min_p,
                        repetition_penalty=self.config.repetition_penalty,
                        stop=self.config.stop_strings,
                    )
                    if not outputs:
                        error_msg = "empty_generation"
                        break
                    gen = outputs[0]
                    segment_turns += 1
                    last_text = gen.text
                    asst_tokens = list(gen.token_ids)
                    asst_lps = list(gen.logprobs)
                    segments.append(
                        TurnSegment(
                            token_ids=asst_tokens,
                            logprobs=asst_lps,
                            loss_mask=[1] * len(asst_tokens),
                            role="assistant",
                        )
                    )
                    running_ids.extend(asst_tokens)
                    messages.append({"role": "assistant", "content": last_text})

                    if self.environment is not None:
                        step_res = await asyncio.to_thread(
                            self.environment.step,
                            env_state,
                            last_text,
                            gen.tool_calls or None,
                        )
                        step_info = step_res.info if isinstance(step_res.info, Mapping) else {}
                        if step_info.get("turn_role") == "compaction" and segments:
                            segments[-1].role = "compaction"
                        if "compaction_event" in step_info:
                            compaction_events.append(step_info["compaction_event"])
                        if step_res.done:
                            env_reward = float(step_res.reward)
                            break

                        ctx_reset = step_info.get("context_reset")
                        if ctx_reset:
                            if segments:
                                flushed_segments.append(
                                    _build_segment(
                                        segments,
                                        current_prompt_ids,
                                        messages,
                                        last_text,
                                        segment_turns,
                                        len(flushed_segments),
                                        self.version_tracker.version,
                                    )
                                )
                                segments = []
                                segment_turns = 0
                            if len(flushed_segments) >= max_segments:
                                break
                            current_prompt_ids = _tokenize_prompt(
                                self.tokenizer,
                                ctx_reset,
                                tools_schema=tools_schema,
                                enable_thinking=self.config.enable_thinking,
                            )
                            running_ids = list(current_prompt_ids)
                            messages = _normalize_messages(ctx_reset)
                            continue

                        obs_text = step_res.observation
                        obs_role = str(step_info.get("observation_role") or "tool")
                        obs_ids = _tokenize_observation(
                            self.tokenizer,
                            obs_text,
                            role=obs_role,
                            prev_token_ids=asst_tokens,
                            messages_before=messages,
                            enable_thinking=self.config.enable_thinking,
                        )
                        segments.append(
                            TurnSegment(
                                token_ids=obs_ids,
                                logprobs=[0.0] * len(obs_ids),
                                loss_mask=[0] * len(obs_ids),
                                role="tool",
                            )
                        )
                        running_ids.extend(obs_ids)
                        messages.append({"role": obs_role, "content": obs_text})
                    elif self.tools:
                        calls = gen.tool_calls or parse_tool_calls(last_text)
                        if not calls:
                            break
                        obs_parts: list[str] = []
                        for call in calls:
                            fn = self.tools.get(call.name)
                            if fn is None:
                                obs_parts.append(
                                    f'<tool_response name="{call.name}">Error: unknown tool</tool_response>'
                                )
                                continue
                            try:
                                result = await asyncio.to_thread(fn, **call.arguments)
                                obs_parts.append(
                                    f'<tool_response name="{call.name}">{result}</tool_response>'
                                )
                            except Exception as exc:  # noqa: BLE001
                                obs_parts.append(
                                    f'<tool_response name="{call.name}">Error: {exc}</tool_response>'
                                )
                        obs_text = "\n".join(obs_parts)
                        obs_ids = _tokenize_observation(
                            self.tokenizer,
                            obs_text,
                            role="user",
                            prev_token_ids=asst_tokens,
                            messages_before=messages,
                            enable_thinking=self.config.enable_thinking,
                        )
                        segments.append(
                            TurnSegment(
                                token_ids=obs_ids,
                                logprobs=[0.0] * len(obs_ids),
                                loss_mask=[0] * len(obs_ids),
                                role="tool",
                            )
                        )
                        running_ids.extend(obs_ids)
                        messages.append({"role": "tool", "content": obs_text})
                    else:
                        break

                if env_reward is None and self.environment is not None and error_msg is None:
                    env_reward = float(
                        await asyncio.to_thread(
                            self.environment.score, env_state, last_text, row
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                error_msg = f"{type(exc).__name__}: {exc}"
                with self.metrics._lock:
                    self.metrics.rollouts_failed += 1
                    self.metrics.failure_causes[type(exc).__name__] += 1
                logger.warning("Async rollout failed (%s): %s", prompt_id, error_msg)
            finally:
                if self.environment is not None and env_state is not None:
                    try:
                        await asyncio.to_thread(self.environment.close_episode, env_state)
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("close_episode failed (%s): %s", prompt_id, exc)

            end_version = self.version_tracker.version
            if segments or not flushed_segments:
                flushed_segments.append(
                    _build_segment(
                        segments,
                        current_prompt_ids,
                        messages,
                        last_text,
                        segment_turns,
                        len(flushed_segments),
                        end_version,
                    )
                )
            total_segments = len(flushed_segments)
            final_reward = env_reward if env_reward is not None else math.nan
            for seg_traj in flushed_segments:
                seg_traj.num_segments = total_segments
                seg_traj.end_policy_version = end_version
                seg_traj.reward = final_reward
                seg_traj.error = error_msg
                if compaction_events:
                    seg_traj.metadata["compaction_events"] = list(compaction_events)
            return flushed_segments

    async def _score_group_with_rewards(
        self,
        row: Mapping[str, Any],
        group: list[Trajectory],
    ) -> None:
        """Apply external ``reward_funcs`` (packs, TRL rewards, LLM judge, custom) to ``group``."""
        if not self.reward_funcs:
            return
        buckets = _episode_buckets(group)
        valid_episodes: list[tuple[list[int], int]] = []
        for _, indices in buckets:
            if any(group[i].error is not None for i in indices):
                continue
            rep_idx = max(indices, key=lambda i: group[i].segment_index)
            valid_episodes.append((indices, rep_idx))
        if not valid_episodes:
            return

        prompts = [row.get("prompt", "") for _ in valid_episodes]
        is_chat = isinstance(row.get("prompt"), list)
        completions = [
            [{"role": "assistant", "content": group[rep_idx].completion_text}]
            if is_chat
            else group[rep_idx].completion_text
            for _, rep_idx in valid_episodes
        ]
        completion_ids = [group[rep_idx].completion_token_ids for _, rep_idx in valid_episodes]
        extra_cols = {
            k: [row[k] for _ in valid_episodes]
            for k in row
            if k not in ("prompt", "completion", "completion_ids")
        }

        totals = [0.0] * len(valid_episodes)
        weight_sums = [0.0] * len(valid_episodes)
        any_valid = [False] * len(valid_episodes)

        for fn, weight in zip(self.reward_funcs, self.reward_weights, strict=False):
            if inspect.iscoroutinefunction(fn):
                scores = await fn(
                    prompts=prompts,
                    completions=completions,
                    completion_ids=completion_ids,
                    **extra_cols,
                )
            else:
                scores = await asyncio.to_thread(
                    fn,
                    prompts=prompts,
                    completions=completions,
                    completion_ids=completion_ids,
                    **extra_cols,
                )
            for pos, raw_val in enumerate(scores):
                if raw_val is None:
                    continue
                fval = float(raw_val)
                if math.isnan(fval):
                    continue
                totals[pos] += weight * fval
                weight_sums[pos] += weight
                any_valid[pos] = True

        for pos, (indices, _) in enumerate(valid_episodes):
            if any_valid[pos]:
                ext_r = totals[pos]
                for idx in indices:
                    env_r = group[idx].reward
                    group[idx].reward = ext_r if math.isnan(env_r) else (env_r + ext_r)

    async def _run_group(
        self,
        row: Mapping[str, Any],
        sem: asyncio.Semaphore,
    ) -> list[Trajectory]:
        """Run ``group_size`` concurrent rollouts for one prompt row and score them."""
        prompt_id = f"{row.get('task_id', 'prompt')}_{uuid.uuid4().hex[:8]}"
        with self.metrics._lock:
            self.metrics.groups_dispatched += 1

        # Custom rollout_func path (supported cleanly, never refused!)
        if self.rollout_func is not None:
            start_version = self.version_tracker.version
            prompts = [row.get("prompt", "")] * self.config.group_size
            result = await asyncio.to_thread(self.rollout_func, prompts, self)
            end_version = self.version_tracker.version
            p_ids_list = result["prompt_ids"]
            c_ids_list = result["completion_ids"]
            lps_list = result.get("logprobs")
            masks_list = result.get("loss_mask")
            group: list[Trajectory] = []
            for idx in range(len(c_ids_list)):
                c_ids = [int(t) for t in c_ids_list[idx]]
                lps = (
                    [float(x) for x in lps_list[idx]]
                    if lps_list is not None
                    else [0.0] * len(c_ids)
                )
                lmask = (
                    [1 if m else 0 for m in masks_list[idx]]
                    if masks_list is not None
                    else [1] * len(c_ids)
                )
                text = (
                    self.tokenizer.decode(c_ids, skip_special_tokens=True)
                    if hasattr(self.tokenizer, "decode")
                    else ""
                )
                group.append(
                    Trajectory(
                        prompt_id=prompt_id,
                        policy_version=start_version,
                        end_policy_version=end_version,
                        prompt_token_ids=[int(t) for t in p_ids_list[idx]],
                        completion_token_ids=c_ids,
                        completion_logprobs=lps,
                        loss_mask=lmask,
                        completion_text=text,
                        metadata=dict(row),
                    )
                )
            await self._score_group_with_rewards(row, group)
            compute_group_advantages(group, scale_rewards=self.config.scale_rewards)
            return group

        # Single-turn fast batching optimization: when no multi-turn env/tools are active,
        # issue a single n=group_size request to vLLM (prefill prompt once, sample G outputs!).
        is_multi_turn = bool(
            (self.environment is not None and self.environment.multi_turn) or self.tools
        )
        if not is_multi_turn:
            async with sem:
                if not self._sync_pause_event.is_set():
                    await self._wait_sync_clear()
                start_version = self.version_tracker.version
                raw_prompt = row.get("prompt", "")
                prompt_token_ids = _tokenize_prompt(
                    self.tokenizer,
                    raw_prompt,
                    enable_thinking=self.config.enable_thinking,
                )
                try:
                    outputs = await self._generate_guarded(
                        prompt_token_ids,
                        n=self.config.group_size,
                        max_tokens=self.config.max_completion_length,
                        temperature=self.config.temperature,
                        top_p=self.config.top_p,
                        top_k=self.config.top_k,
                        min_p=self.config.min_p,
                        repetition_penalty=self.config.repetition_penalty,
                        stop=self.config.stop_strings,
                    )
                except Exception as exc:  # noqa: BLE001
                    with self.metrics._lock:
                        self.metrics.rollouts_failed += self.config.group_size
                        self.metrics.failure_causes[type(exc).__name__] += self.config.group_size
                    return [
                        Trajectory(
                            prompt_id=prompt_id,
                            policy_version=start_version,
                            end_policy_version=self.version_tracker.version,
                            prompt_token_ids=prompt_token_ids,
                            completion_token_ids=[],
                            completion_logprobs=[],
                            loss_mask=[],
                            completion_text="",
                            error=f"{type(exc).__name__}: {exc}",
                            metadata=dict(row),
                        )
                        for _ in range(self.config.group_size)
                    ]
                end_version = self.version_tracker.version
                group = []
                for gen in outputs:
                    c_ids = list(gen.token_ids)
                    c_lps = list(gen.logprobs)
                    traj = Trajectory(
                        prompt_id=prompt_id,
                        policy_version=start_version,
                        end_policy_version=end_version,
                        prompt_token_ids=prompt_token_ids,
                        completion_token_ids=c_ids,
                        completion_logprobs=c_lps,
                        loss_mask=[1] * len(c_ids),
                        completion_text=gen.text,
                        metadata=dict(row),
                    )
                    if self.environment is not None:
                        state = None
                        try:
                            state = await asyncio.to_thread(self.environment.reset, row)
                            traj.reward = float(
                                await asyncio.to_thread(
                                    self.environment.score, state, gen.text, row
                                )
                            )
                        except Exception as exc:  # noqa: BLE001
                            traj.error = f"{type(exc).__name__}: {exc}"
                            traj.reward = math.nan
                        finally:
                            if state is not None:
                                try:
                                    await asyncio.to_thread(
                                        self.environment.close_episode, state
                                    )
                                except Exception as exc:  # noqa: BLE001
                                    logger.debug("close_episode failed (%s): %s", prompt_id, exc)
                    group.append(traj)
            episode_count = len(group)
        else:
            row_for_group = dict(row)
            row_for_group.setdefault("prompt_id", prompt_id)
            coros = [
                self._run_single_episode(row_for_group, prompt_id, sem)
                for _ in range(self.config.group_size)
            ]
            episode_lists: list[list[Trajectory]] = list(await asyncio.gather(*coros))
            group = [seg for ep in episode_lists for seg in ep]
            episode_count = len(episode_lists)

        await self._score_group_with_rewards(row, group)
        compute_group_advantages(group, scale_rewards=self.config.scale_rewards)
        with self.metrics._lock:
            self.metrics.rollouts_completed += episode_count
        return group

    async def collect_batch(self) -> RolloutBatch:
        """Continuously oversample concurrent groups until ``groups_per_batch`` pass AdvRangeGate."""
        sem = asyncio.Semaphore(max(1, self.config.max_concurrent_rollouts))
        target_groups = max(1, self.config.groups_per_batch)
        max_attempts = max(target_groups, target_groups * max(1, self.config.max_oversample_factor))

        admitted_groups: list[list[Trajectory]] = []
        fallback_groups: list[list[Trajectory]] = []
        attempts = 0
        rejected_zero_var = 0
        dropped_stale = 0

        while len(admitted_groups) < target_groups and attempts < max_attempts:
            if self._stop_event.is_set():
                break
            needed = target_groups - len(admitted_groups)
            # Launch a burst of parallel groups up to remaining attempts and concurrency budget.
            burst = min(
                needed,
                max_attempts - attempts,
                max(1, self.config.max_concurrent_rollouts // max(1, self.config.group_size)),
            )
            rows = [self._next_prompt_row() for _ in range(burst)]
            attempts += burst
            groups = await asyncio.gather(*(self._run_group(row, sem) for row in rows))

            for group in groups:
                # Hard bounded-staleness check on arrival.
                min_ver = min((t.policy_version for t in group), default=self.version_tracker.version)
                if self.version_tracker.is_stale(min_ver, self.config.max_off_policy_steps):
                    dropped_stale += 1
                    with self.metrics._lock:
                        self.metrics.groups_dropped_stale += 1
                    continue

                if self.adv_gate.admit(group):
                    admitted_groups.append(group)
                    with self.metrics._lock:
                        self.metrics.groups_admitted += 1
                else:
                    rejected_zero_var += 1
                    with self.metrics._lock:
                        self.metrics.groups_rejected_zero_var += 1
                    if any(t.ok for t in group):
                        fallback_groups.append(group)

        # Safety valve: if every oversampled group had zero variance, admit fallback groups so
        # training logs the zero-signal warning instead of deadlocking.
        if len(admitted_groups) < target_groups and fallback_groups:
            shortfall = target_groups - len(admitted_groups)
            logger.warning(
                "AdvRangeGate rejected %d/%d groups (zero reward variance); falling back to %d "
                "valid group(s) after max_oversample_factor=%d.",
                rejected_zero_var,
                attempts,
                min(shortfall, len(fallback_groups)),
                self.config.max_oversample_factor,
            )
            admitted_groups.extend(fallback_groups[:shortfall])

        trajectories = [traj for grp in admitted_groups[:target_groups] for traj in grp]
        if self.config.segment_credit_mode != "uniform" and any(
            t.episode_id for t in trajectories
        ):
            assign_segment_token_weights(
                trajectories,
                mode=self.config.segment_credit_mode,
                compaction_weight=self.config.compaction_token_weight,
                foldact_alpha=self.config.foldact_compaction_alpha,
            )
        current_ver = self.version_tracker.version
        staleness_vals = [t.staleness(current_ver) for t in trajectories]
        mean_stale = sum(staleness_vals) / len(staleness_vals) if staleness_vals else 0.0
        max_stale = max(staleness_vals) if staleness_vals else 0

        with self.metrics._lock:
            self.metrics.batches_emitted += 1

        return RolloutBatch(
            trajectories=trajectories,
            policy_version=current_ver,
            mean_staleness=mean_stale,
            max_staleness=max_stale,
            oversample_groups=attempts,
            rejected_zero_var=rejected_zero_var,
            dropped_stale=dropped_stale,
        )

    def start(self) -> None:
        """Start the background ``asyncio`` orchestrator thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_error = None
        self._thread = threading.Thread(
            target=self._run_background_loop,
            name="actuator-async-rl-orchestrator",
            daemon=True,
        )
        self._thread.start()

    def _run_background_loop(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._producer_loop())
        except BaseException as exc:  # noqa: BLE001 - propagated on next take_batch()
            self._worker_error = exc
        finally:
            try:
                loop.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug("Orchestrator event loop close error: %s", exc)
            self._loop = None

    async def _producer_loop(self) -> None:
        while not self._stop_event.is_set():
            batch = await self.collect_batch()
            if self._stop_event.is_set():
                break
            while not self._stop_event.is_set():
                # Re-verify freshness right before enqueuing.
                if self.version_tracker.is_stale(
                    batch.min_policy_version(), self.config.max_off_policy_steps
                ):
                    with self.metrics._lock:
                        self.metrics.groups_dropped_stale += self.config.groups_per_batch
                    break
                try:
                    self._ready_queue.put(batch, timeout=0.1)
                    break
                except queue.Full:
                    await asyncio.sleep(0.02)

    def take_batch(self, *, timeout: float | None = None) -> RolloutBatch:
        """Return the next fresh :class:`RolloutBatch`, sweeping stale items first."""
        if self._thread is None or not self._thread.is_alive():
            if self._worker_error is not None:
                raise self._worker_error
            self.start()

        deadline = None if timeout is None else (time.monotonic() + timeout)
        while True:
            if self._worker_error is not None:
                raise self._worker_error
            self._sweep_ready_queue()
            wait_s = 0.25 if deadline is None else max(0.01, min(0.25, deadline - time.monotonic()))
            try:
                batch = self._ready_queue.get(timeout=wait_s)
            except queue.Empty:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("Timed out waiting for async rollout batch") from None
                continue
            if self.version_tracker.is_stale(
                batch.min_policy_version(), self.config.max_off_policy_steps
            ):
                with self.metrics._lock:
                    self.metrics.groups_dropped_stale += self.config.groups_per_batch
                continue
            return batch

    def stop(self, *, timeout: float = 5.0) -> None:
        """Stop the background orchestrator cleanly and drain any blocked queue slot."""
        with self._inflight_cond:
            self._stop_event.set()
            self._sync_pause_event.set()
            self._inflight_cond.notify_all()
        while True:
            try:
                self._ready_queue.get_nowait()
            except queue.Empty:
                break
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


# ---------------------------------------------------------------------------
# Component 5: AsyncAgenticGRPOTrainer (1..M DDP / FSDP2 GPUs)
# ---------------------------------------------------------------------------


def _collate_trajectories(
    trajectories: Sequence[Trajectory],
    *,
    pad_token_id: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Pad variable-length stitched trajectories into TRL's GRPO batch tensor dictionary.

    Left-pads ``prompt_ids`` / ``prompt_mask`` and right-pads ``completion_ids``,
    ``completion_mask``, ``tool_mask`` (the exact assistant-only loss mask!), and
    ``sampling_per_token_logps``.
    """
    batch_size = len(trajectories)
    if batch_size == 0:
        raise ActuatorRefusal(
            "Cannot collate an empty rollout batch: all rollouts failed or were dropped."
        )
    max_prompt = max((len(t.prompt_token_ids) for t in trajectories), default=1)
    max_prompt = max(1, max_prompt)
    max_comp = max((len(t.completion_token_ids) for t in trajectories), default=1)
    max_comp = max(1, max_comp)

    prompt_ids = torch.full((batch_size, max_prompt), pad_token_id, dtype=torch.long, device=device)
    prompt_mask = torch.zeros((batch_size, max_prompt), dtype=torch.long, device=device)
    comp_ids = torch.full((batch_size, max_comp), pad_token_id, dtype=torch.long, device=device)
    comp_mask = torch.zeros((batch_size, max_comp), dtype=torch.long, device=device)
    tool_mask = torch.zeros((batch_size, max_comp), dtype=torch.long, device=device)
    sampling_lps = torch.zeros((batch_size, max_comp), dtype=torch.float32, device=device)
    token_weights = torch.zeros((batch_size, max_comp), dtype=torch.float32, device=device)
    advantages = torch.zeros((batch_size,), dtype=torch.float32, device=device)

    for idx, traj in enumerate(trajectories):
        p = traj.prompt_token_ids
        if p:
            prompt_ids[idx, max_prompt - len(p) :] = torch.tensor(p, dtype=torch.long, device=device)
            prompt_mask[idx, max_prompt - len(p) :] = 1
        c = traj.completion_token_ids
        if c:
            clen = len(c)
            comp_ids[idx, :clen] = torch.tensor(c, dtype=torch.long, device=device)
            comp_mask[idx, :clen] = 1
            tool_mask[idx, :clen] = torch.tensor(traj.loss_mask, dtype=torch.long, device=device)
            sampling_lps[idx, :clen] = torch.tensor(
                traj.completion_logprobs, dtype=torch.float32, device=device
            )
            if traj.token_weights is not None:
                if len(traj.token_weights) != clen:
                    raise ValueError(
                        f"Trajectory token_weights length mismatch: "
                        f"token_weights={len(traj.token_weights)}, completion_token_ids={clen}"
                    )
                token_weights[idx, :clen] = torch.tensor(
                    traj.token_weights, dtype=torch.float32, device=device
                )
            else:
                token_weights[idx, :clen] = tool_mask[idx, :clen].to(torch.float32)
        advantages[idx] = float(traj.advantage) if math.isfinite(traj.advantage) else 0.0

    effective_tokens = (comp_mask * tool_mask).sum().to(torch.float32)
    return {
        "prompt_ids": prompt_ids,
        "prompt_mask": prompt_mask,
        "completion_ids": comp_ids,
        "completion_mask": comp_mask,
        "tool_mask": tool_mask,
        "sampling_per_token_logps": sampling_lps,
        "token_weights": token_weights,
        "advantages": advantages,
        "num_items_in_batch": effective_tokens.clamp(min=1.0),
    }


def _trim_pad_columns(
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    *comp_aligned: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    int,
    tuple[torch.Tensor | None, ...],
]:
    """Trim pure-pad leading prompt columns and trailing completion columns shared across rows."""
    if prompt_mask.size(1) > 1:
        active_prompt_cols = prompt_mask.bool().any(dim=0)
        if bool(active_prompt_cols.any()):
            first_p = int(active_prompt_cols.nonzero(as_tuple=False)[0].item())
            if first_p > 0:
                prompt_ids = prompt_ids[:, first_p:]
                prompt_mask = prompt_mask[:, first_p:]
    kept_c = completion_mask.size(1)
    aligned = list(comp_aligned)
    if kept_c > 1:
        active_comp_cols = completion_mask.bool().any(dim=0)
        if bool(active_comp_cols.any()):
            last_c = int(active_comp_cols.nonzero(as_tuple=False)[-1].item()) + 1
            if last_c < kept_c:
                kept_c = last_c
                completion_ids = completion_ids[:, :kept_c]
                completion_mask = completion_mask[:, :kept_c]
                aligned = [t[:, :kept_c] if t is not None else None for t in aligned]
    return prompt_ids, prompt_mask, completion_ids, completion_mask, kept_c, tuple(aligned)


class _WeightSyncJoinCallback(TrainerCallback):
    """Join any pending non-blocking weight sync before ``optimizer.step()`` mutates weights."""

    def __init__(self, owner: AsyncAgenticGRPOTrainer) -> None:
        self._owner = owner

    def on_pre_optimizer_step(
        self, args: Any, state: Any, control: Any, **kwargs: Any
    ) -> Any:
        self._owner._flush_pending_weight_sync()
        return control


class AsyncAgenticGRPOTrainer(GRPOTrainer):
    """Decoupled async agentic GRPO trainer supporting 1..M DDP/FSDP2 GPUs & multi-turn envs.

    Eliminates single-GPU / no-environment / no-rollout_func restrictions:
    - Rank 0 owns :class:`AsyncRolloutOrchestrator`, running concurrent single-turn or
      multi-turn episodes against the vLLM server with :class:`AdvRangeGate` oversampling,
      token-level trajectory stitching, and bounded staleness.
    - Across multi-GPU DDP / FSDP2 ranks, rank 0 shards each admitted :class:`RolloutBatch`
      evenly across ranks via ``broadcast_object_list`` on the main thread.
    - Computes off-policy IcePop / IPO / PPO / CISPO / DAPO / Dr. GRPO loss (or TRL's IS loss
      when ``async_config`` names it) directly against the sampler's exact per-token logprobs,
      masking tool/environment tokens.
    - Coordinates periodic weight synchronization to vLLM and bumps the policy version so
      stale queued rollouts are swept immediately.

    Without ``async_config``, the loss is ``async_loss_type`` where given (a recipe run passes
    the ``trainer_args.loss_type`` it names, else IcePop, ``methods.build_method_trainer``), else
    ``args.loss_type``; one the trainer does not run is refused (``schema.async_loss_problem``).
    """

    def __init__(
        self,
        *args: Any,
        async_config: AsyncOrchestratorConfig | None = None,
        rollout_environment: RolloutEnvironment | None = None,
        inference_client: AsyncVLLMInferenceClient | None = None,
        on_weight_sync: Callable[[int], None] | None = None,
        async_loss_type: str | None = None,
        **kwargs: Any,
    ) -> None:
        self._async_loss_type = async_loss_type
        self._rollout_environment = rollout_environment
        self._injected_client = inference_client
        self._on_weight_sync = on_weight_sync
        self._custom_rollout_func = kwargs.pop("rollout_func", None)
        self._custom_tools = kwargs.get("tools")
        self._custom_env_factory = kwargs.get("environment_factory")

        # Keep base GRPOTrainer happy even when a custom environment supplies rewards/rollouts.
        super().__init__(*args, **kwargs)

        cfg = async_config or self._default_async_config()
        self.async_config = cfg
        # TRL's GRPOTrainer._compute_loss (called during eval() and when loss_type == "trl")
        # accepts only lowercase TRL loss names; normalize case/whitespace and map async-only
        # losses (icepop/ipo/ppo) to TRL's default ("dapo") so evaluation never crashes.
        from actuator.recipes.schema import _TRL_GRPO_LOSSES

        trl_loss = str(getattr(self, "loss_type", "dapo")).strip().lower()
        if trl_loss in _TRL_GRPO_LOSSES:
            self.loss_type = trl_loss
        elif cfg.off_policy_loss.loss_type != "trl":
            self.loss_type = "dapo"
        self._version_tracker = PolicyVersionTracker(0)
        self._orchestrator: AsyncRolloutOrchestrator | None = None
        self._last_synced_step: int = -1
        self._sync_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._pending_sync_future: concurrent.futures.Future[Any] | None = None

        if self.accelerator.is_main_process:
            self._orchestrator = self._build_orchestrator()
        if hasattr(self, "add_callback"):
            self.add_callback(_WeightSyncJoinCallback(self))

    def _default_async_config(self) -> AsyncOrchestratorConfig:
        from actuator.recipes.schema import ASYNC_DEFAULT_LOSS, async_loss_problem

        base_url = getattr(self.args, "vllm_server_base_url", None)
        if not base_url:
            host = getattr(self.args, "vllm_server_host", "127.0.0.1")
            port = getattr(self.args, "vllm_server_port", 8000)
            base_url = f"http://{host}:{port}"
        total_batch = (
            self.args.per_device_train_batch_size
            * self.accelerator.num_processes
            * self.args.steps_per_generation
        )
        group_size = max(2, int(self.num_generations))
        groups_per_batch = max(1, total_batch // group_size)
        env = getattr(self, "_rollout_environment", None)
        env_max_turns = getattr(env, "max_turns", None)
        max_turns = max(1, int(env_max_turns)) if env_max_turns is not None else 6
        chat_kwargs = getattr(self.args, "chat_template_kwargs", None)
        enable_thinking = (
            chat_kwargs.get("enable_thinking")
            if isinstance(chat_kwargs, Mapping) and "enable_thinking" in chat_kwargs
            else None
        )
        env_cfg = getattr(env, "config", None)
        env_budget = getattr(env_cfg, "context_budget", None)
        uses_compaction = env_budget is not None or bool(getattr(env, "uses_context_reset", False))
        raw_vllm_max_len = getattr(self.args, "vllm_max_model_length", None)
        vllm_max_len = (
            int(raw_vllm_max_len)
            if isinstance(raw_vllm_max_len, int) and raw_vllm_max_len > 0
            else None
        )
        max_segment_tokens: int | None = None
        max_turn_tokens: int | None = None
        max_segments_per_episode = 12
        if uses_compaction:
            max_segment_tokens = (
                vllm_max_len
                if vllm_max_len is not None
                else (int(env_budget) if env_budget is not None else None)
            )
            max_turn_tokens = int(self.max_completion_length)
            env_max_segments = getattr(env_cfg, "max_segments", None)
            if env_max_segments is not None:
                max_segments_per_episode = max(1, int(env_max_segments))
        named = getattr(self, "_async_loss_type", None)
        if named is None:
            named = getattr(self.args, "loss_type", ASYNC_DEFAULT_LOSS)
        unrun = async_loss_problem(named, key="loss_type")
        if unrun is not None:
            raise ActuatorRefusal(unrun)
        raw_loss_type = str(named).strip().lower()
        raw_eps = getattr(self.args, "epsilon", None)
        eps_low = float(raw_eps) if raw_eps is not None else 0.2
        raw_eps_high = getattr(self.args, "epsilon_high", None)
        eps_high = float(raw_eps_high) if raw_eps_high is not None else eps_low
        raw_cap = getattr(self.args, "vllm_importance_sampling_cap", None)
        max_is_ratio = (
            float(raw_cap) if (raw_cap is not None and float(raw_cap) > 0.0) else 10.0
        )
        raw_scale = getattr(self.args, "scale_rewards", "group")
        scale_rewards: Literal["group", "none"] = (
            "none"
            if (raw_loss_type == "dr_grpo" or raw_scale in (False, "none", "None"))
            else "group"
        )
        if raw_loss_type == "dr_grpo":
            off_policy_cfg = OffPolicyLossConfig(
                loss_type="dr_grpo",
                ratio_low=max(1e-6, 1.0 - eps_low),
                ratio_high=1.0 + eps_high,
                max_importance_ratio=max_is_ratio,
                beta=float(self.beta),
                max_completion_length=int(self.max_completion_length),
            )
        elif raw_loss_type in ("dapo", "ppo", "cispo"):
            off_policy_cfg = OffPolicyLossConfig(
                loss_type=raw_loss_type,  # type: ignore[arg-type]
                ratio_low=max(1e-6, 1.0 - eps_low),
                ratio_high=1.0 + eps_high,
                max_importance_ratio=max_is_ratio,
                beta=float(self.beta),
            )
        else:  # icepop or ipo (async_loss_problem refused every other name)
            off_policy_cfg = OffPolicyLossConfig(
                loss_type=raw_loss_type,  # type: ignore[arg-type]
                max_importance_ratio=max_is_ratio,
                beta=float(self.beta),
            )
        return AsyncOrchestratorConfig(
            vllm_base_url=base_url,
            group_size=group_size,
            groups_per_batch=groups_per_batch,
            max_turns=max_turns,
            max_completion_length=int(self.max_completion_length),
            temperature=float(self.temperature),
            top_p=float(self.top_p),
            top_k=int(self.top_k) if self.top_k is not None else -1,
            min_p=float(self.min_p or 0.0),
            repetition_penalty=float(self.repetition_penalty),
            scale_rewards=scale_rewards,
            enable_thinking=enable_thinking,
            max_segment_tokens=max_segment_tokens,
            max_turn_tokens=max_turn_tokens,
            max_segments_per_episode=max_segments_per_episode,
            off_policy_loss=off_policy_cfg,
            # Every trainable token counts once, as at 0.2.3, which had no token weights; an
            # environment that resets the context (env:context-compaction, whose episodes span
            # several segments) keeps the per-episode weighting it was built and run with.
            segment_credit_mode="episode_token_norm" if uses_compaction else "uniform",
        )

    def _build_orchestrator(self) -> AsyncRolloutOrchestrator:
        env = getattr(self, "_rollout_environment", None)
        if env is None and self._custom_env_factory is not None:
            from actuator.adapters.trl.environments import CallableEnvironmentAdapter

            env = CallableEnvironmentAdapter(self._custom_env_factory, name="environment_factory")
        if (
            env is not None
            and getattr(env, "tokenizer", None) is None
            and callable(getattr(env, "bind_runtime", None))
        ):
            env_enable_thinking = self.async_config.enable_thinking
            env.bind_runtime(
                tokenizer=self.processing_class,
                disable_thinking=(
                    (env_enable_thinking is False) if env_enable_thinking is not None else None
                ),
            )

        rows: list[dict[str, Any]] = []
        if self.train_dataset is not None:
            for item in self.train_dataset:
                rows.append(dict(item))
        elif env is not None:
            rows = env.dataset_rows()

        # When an environment already computes its own rewards (e.g. built-in or verifiers)
        # avoid double-scoring by passing only extra external reward funcs when distinct.
        reward_funcs: list[Any] = []
        reward_weights: list[float] | None = None
        if env is None:
            reward_funcs = list(self.reward_funcs)
            if self.reward_weights is not None:
                reward_weights = [float(w) for w in self.reward_weights.tolist()]
        elif self.reward_funcs:
            env_reward_name = getattr(env.reward_func(), "__name__", "")
            non_dup = [
                (fn, float(self.reward_weights[i]) if self.reward_weights is not None else 1.0)
                for i, fn in enumerate(self.reward_funcs)
                if getattr(fn, "__name__", "") != env_reward_name
            ]
            if non_dup:
                reward_funcs = [pair[0] for pair in non_dup]
                reward_weights = [pair[1] for pair in non_dup]

        return AsyncRolloutOrchestrator(
            config=self.async_config,
            tokenizer=self.processing_class,
            prompt_rows=rows,
            inference_client=self._injected_client,
            reward_funcs=reward_funcs,
            reward_weights=reward_weights,
            environment=env,
            tools=self._custom_tools,
            rollout_func=self._custom_rollout_func,
            version_tracker=self._version_tracker,
        )

    def _flush_pending_weight_sync(self, *, timeout: float | None = None) -> None:
        """Join any in-flight non-blocking weight sync before weights are mutated."""
        fut = self._pending_sync_future
        if fut is not None:
            self._pending_sync_future = None
            fut.result(timeout=timeout)

    def _maybe_sync_weights_to_vllm(self) -> None:
        """Sync updated trainer weights to vLLM every ``weight_sync_interval`` optimizer steps."""
        global_step = int(self.state.global_step)
        interval = max(1, int(self.async_config.weight_sync_interval))
        if global_step <= 0 or global_step == self._last_synced_step:
            return
        if global_step % interval != 0:
            return

        on_weight_sync = getattr(self, "_on_weight_sync", None)
        generation = getattr(self, "vllm_generation", None)
        if on_weight_sync is None and generation is None:
            if self._orchestrator is not None:
                self._orchestrator.notify_policy_version(global_step)
            self._last_synced_step = global_step
            return

        def _run_sync() -> None:
            if on_weight_sync is not None:
                on_weight_sync(global_step)
            else:
                assert generation is not None
                generation.sync_weights()

        def _do_sync() -> None:
            if self._orchestrator is not None:
                with self._orchestrator.pause_for_weight_sync():
                    _run_sync()
                self._orchestrator.notify_policy_version(global_step)
            else:
                _run_sync()

        if on_weight_sync is not None:
            self._flush_pending_weight_sync()
            _do_sync()
            self._last_synced_step = global_step
            return

        model = getattr(self, "model", None)
        unwrapped = (
            self.accelerator.unwrap_model(model)
            if model is not None and getattr(self, "accelerator", None) is not None
            else model
        )
        # TRL's PEFT sync calls merge_adapter()/unmerge_adapter() in-place on live weights,
        # which would race with main-thread forward()/backward() if run asynchronously.
        is_peft = isinstance(unwrapped, torch.nn.Module) and is_peft_model(unwrapped)
        can_non_blocking = (
            self.async_config.non_blocking_weight_sync
            and self.accelerator.num_processes == 1
            and not self.is_fsdp_enabled
            and not self.is_deepspeed_enabled
            and not is_peft
        )

        if can_non_blocking:
            self._flush_pending_weight_sync()
            if self._sync_executor is None:
                self._sync_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="actuator-weight-sync"
                )
            self._pending_sync_future = self._sync_executor.submit(_do_sync)
        else:
            self._flush_pending_weight_sync()
            _do_sync()
        self._last_synced_step = global_step

    def _generate_and_score_completions(self, inputs: Any) -> dict[str, Any]:
        """Pull a fresh, admitted, stitched rollout batch from the orchestrator across 1..M ranks."""
        if not self.model.training:
            return super()._generate_and_score_completions(inputs)

        self._maybe_sync_weights_to_vllm()
        world_size = self.accelerator.num_processes
        rank = self.accelerator.process_index

        if self.accelerator.is_main_process:
            assert self._orchestrator is not None
            batch_timeout = (
                self.async_config.batch_timeout
                if self.async_config.batch_timeout is not None
                else max(600.0, self.async_config.request_timeout * 4.0)
            )
            batch = self._orchestrator.take_batch(timeout=batch_timeout)
            trajs = list(batch.trajectories)
            if not trajs:
                causes = dict(self._orchestrator.metrics.failure_causes)
                cause_hint = f" Failure causes: {causes}." if causes else ""
                err_msg = (
                    "Async rollout orchestrator produced 0 usable trajectories "
                    f"(oversample_groups={batch.oversample_groups}, "
                    f"dropped_stale={batch.dropped_stale}).{cause_hint} "
                    "Verify the vLLM server is reachable and environment/reward scoring succeeds."
                )
                payload: Any = ("__error__", err_msg)
            else:
                # Size shards so every rank receives an identical count divisible by steps_per_generation.
                steps_per_gen = max(1, int(getattr(self.args, "steps_per_generation", 1)))
                per_rank = max(steps_per_gen, math.ceil(len(trajs) / world_size))
                if per_rank % steps_per_gen:
                    per_rank = ((per_rank // steps_per_gen) + 1) * steps_per_gen
                needed = per_rank * world_size
                has_custom_weights = any(t.token_weights is not None for t in batch.trajectories)
                global_weight_sum = (
                    sum(
                        float(w)
                        for t in batch.trajectories
                        if t.token_weights is not None
                        for w, m in zip(t.token_weights, t.loss_mask, strict=False)
                        if m
                    )
                    if has_custom_weights
                    else 0.0
                )
                if len(trajs) < needed and batch.trajectories:
                    ref_traj = batch.trajectories[0]
                    pad_prompt = ref_traj.prompt_token_ids[:1] or [0]
                    pad_comp = ref_traj.completion_token_ids[:1] or [0]
                    while len(trajs) < needed:
                        trajs.append(
                            Trajectory(
                                prompt_id=ref_traj.prompt_id,
                                policy_version=ref_traj.policy_version,
                                end_policy_version=ref_traj.end_policy_version,
                                prompt_token_ids=list(pad_prompt),
                                completion_token_ids=list(pad_comp),
                                completion_logprobs=[0.0] * len(pad_comp),
                                loss_mask=[0] * len(pad_comp),
                                completion_text="",
                                reward=math.nan,
                                advantage=0.0,
                                num_turns=0,
                                error="__pad__",
                                token_weights=[0.0] * len(pad_comp) if has_custom_weights else None,
                            )
                        )
                shards = [trajs[r * per_rank : (r + 1) * per_rank] for r in range(world_size)]
                ep_buckets = _episode_buckets(batch.trajectories)
                ep_rewards = [
                    batch.trajectories[idxs[0]].reward
                    for _, idxs in ep_buckets
                    if math.isfinite(batch.trajectories[idxs[0]].reward)
                ]
                stats = {
                    "mean_staleness": batch.mean_staleness,
                    "max_staleness": float(batch.max_staleness),
                    "oversample_ratio": batch.oversample_groups
                    / max(1, self.async_config.groups_per_batch),
                    "adv_gate_acceptance": self._orchestrator.adv_gate.acceptance_rate,
                    "dropped_stale": float(batch.dropped_stale),
                    "mean_reward": (
                        sum(ep_rewards) / max(1, len(ep_rewards))
                    ),
                    "mean_turns": (
                        sum(t.num_turns for t in batch.trajectories)
                        / max(1, len(batch.trajectories))
                    ),
                    "mean_segments": (
                        len(batch.trajectories) / max(1, len(ep_buckets))
                    ),
                }
                payload = (shards, stats, has_custom_weights, global_weight_sum)
        else:
            payload = None

        if world_size > 1:
            box = [payload]
            broadcast_object_list(box, from_process=0)
            payload = box[0]

        if isinstance(payload, tuple) and len(payload) == 2 and payload[0] == "__error__":
            raise ActuatorRefusal(str(payload[1]))
        shards, stats, has_custom_weights, global_weight_sum = payload

        local_trajs: list[Trajectory] = shards[rank]
        pad_id = (
            self.processing_class.pad_token_id
            if getattr(self.processing_class, "pad_token_id", None) is not None
            else (getattr(self.processing_class, "eos_token_id", None) or 0)
        )
        tensors = _collate_trajectories(
            local_trajs,
            pad_token_id=int(pad_id),
            device=self.accelerator.device,
        )
        if has_custom_weights and global_weight_sum > 0.0:
            tensors["batch_token_weight_sum"] = torch.tensor(
                global_weight_sum / max(1, world_size),
                dtype=torch.float32,
                device=self.accelerator.device,
            )

        # Compute reference logprobs if KL penalty is active (chunked by micro_bs with pad trim).
        if self.beta != 0.0:
            ref_micro_bs = max(1, int(self.args.per_device_train_batch_size))
            p_ids_all = tensors["prompt_ids"]
            p_mask_all = tensors["prompt_mask"]
            c_ids_all = tensors["completion_ids"]
            c_mask_all = tensors["completion_mask"]
            total_rows = p_ids_all.size(0)
            max_comp = c_ids_all.size(1)
            ref_lps_full: torch.Tensor | None = None
            with torch.no_grad():
                ref_ctx = (
                    nullcontext()
                    if self.ref_model is not None
                    else self.accelerator.unwrap_model(self.model).disable_adapter()
                )
                ref_target = self.ref_model if self.ref_model is not None else self.model
                with ref_ctx:
                    for start in range(0, total_rows, ref_micro_bs):
                        end = min(start + ref_micro_bs, total_rows)
                        p_ids_c, p_mask_c, c_ids_c, c_mask_c, kept_c, _ = _trim_pad_columns(
                            p_ids_all[start:end],
                            p_mask_all[start:end],
                            c_ids_all[start:end],
                            c_mask_all[start:end],
                        )
                        chunk_input_ids = torch.cat([p_ids_c, c_ids_c], dim=1)
                        chunk_attn_mask = torch.cat([p_mask_c, c_mask_c], dim=1)
                        chunk_ref_lps, _, _ = self._get_per_token_logps_and_entropies(
                            ref_target, chunk_input_ids, chunk_attn_mask, kept_c
                        )
                        if ref_lps_full is None:
                            ref_lps_full = torch.zeros(
                                (total_rows, max_comp),
                                dtype=chunk_ref_lps.dtype,
                                device=chunk_ref_lps.device,
                            )
                        ref_lps_full[start:end, :kept_c] = chunk_ref_lps
            assert ref_lps_full is not None
            tensors["ref_per_token_logps"] = ref_lps_full

        metrics = self._metrics["train"]
        for key, value in stats.items():
            metrics[f"async/{key}"].append(float(value))
        return tensors

    def training_step(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        num_items_in_batch: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        """Run one TRL training step, enforcing ``B <= per_device_train_batch_size`` sub-batches.

        When multi-segment episodes expand a generation batch beyond ``steps_per_generation``,
        TRL's ``split_tensor_dict`` yields micro-batches with ``row_count > per_device_train_batch_size``.
        Chunking those micro-batches into ``per_device_train_batch_size`` sub-batches guarantees
        zero left-padding for ``B=1`` and bounds peak logit VRAM while preserving exact gradients.
        """
        loss_cfg = self.async_config.off_policy_loss
        if loss_cfg.loss_type == "trl":
            return super().training_step(model, inputs, num_items_in_batch)

        time_before = time.perf_counter()
        if hasattr(self, "_prepare_context_parallel_inputs"):
            cp_context, inputs = self._prepare_context_parallel_inputs(model, inputs)
        else:
            cp_context = nullcontext

        with cp_context():
            model.train()
            if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
                self.optimizer.train()

            prepared = self._prepare_inputs(inputs)
            row_count = int(prepared["prompt_ids"].size(0)) if "prompt_ids" in prepared else 0
            micro_bs = max(1, int(self.args.per_device_train_batch_size))

            microbatch_weight_sum: torch.Tensor | float | None = None
            if row_count > micro_bs:
                n_chunks = math.ceil(row_count / micro_bs)
                if (
                    prepared.get("batch_token_weight_sum") is None
                    and "token_weights" in prepared
                    and "completion_mask" in prepared
                ):
                    if loss_cfg.loss_type == "dr_grpo" and loss_cfg.max_completion_length:
                        microbatch_weight_sum = float(
                            max(1, row_count * int(loss_cfg.max_completion_length))
                        )
                    else:
                        comp_m = prepared["completion_mask"]
                        tool_m = prepared.get("tool_mask")
                        eff_m = comp_m if tool_m is None else (comp_m * tool_m)
                        tw = prepared["token_weights"]
                        microbatch_weight_sum = (tw * eff_m.to(tw.dtype)).sum()
                sub_batches: list[dict[str, Any]] = []
                for start in range(0, row_count, micro_bs):
                    end = min(start + micro_bs, row_count)
                    sub: dict[str, Any] = {}
                    for key, val in prepared.items():
                        is_batch_tensor = (
                            isinstance(val, torch.Tensor)
                            and val.ndim > 0
                            and val.size(0) == row_count
                        )
                        is_batch_list = isinstance(val, list) and len(val) == row_count
                        if is_batch_tensor or is_batch_list:
                            sub[key] = val[start:end]
                        else:
                            sub[key] = val
                    sub_batches.append(sub)
            else:
                n_chunks = 1
                sub_batches = [prepared]

            del prepared

            kwargs: dict[str, Any] = {}
            optim_name = str(getattr(self.args, "optim", "") or "").lower()
            if optim_name in ("lomo", "adalomo") and hasattr(self, "_get_learning_rate"):
                kwargs["learning_rate"] = self._get_learning_rate()
            dist_type = str(getattr(self.accelerator, "distributed_type", "") or "").upper()
            is_deepspeed = "DEEPSPEED" in dist_type
            if is_deepspeed:
                kwargs["scale_wrt_gas"] = False

            total_loss: torch.Tensor | None = None
            for chunk_idx, sub_inputs in enumerate(sub_batches):
                use_no_sync = (
                    n_chunks > 1
                    and chunk_idx < n_chunks - 1
                    and getattr(self.accelerator, "num_processes", 1) > 1
                    and not is_deepspeed
                    and hasattr(self.accelerator, "no_sync")
                )
                sync_ctx = self.accelerator.no_sync(model) if use_no_sync else nullcontext()
                with sync_ctx:
                    with self.compute_loss_context_manager():
                        if getattr(self, "use_liger_kernel", False):
                            sub_inputs = dict(sub_inputs)
                            sub_inputs["_subbatch_divisor"] = n_chunks
                            if microbatch_weight_sum is not None:
                                sub_inputs["_subbatch_weight_normalizer"] = microbatch_weight_sum
                            sub_loss = self.compute_loss(
                                model, sub_inputs, num_items_in_batch=num_items_in_batch
                            )
                        else:
                            sub_loss = self._compute_loss(
                                model,
                                sub_inputs,
                                subbatch_divisor=n_chunks,
                                subbatch_weight_normalizer=microbatch_weight_sum,
                            )
                    if self.args.n_gpu > 1:
                        sub_loss = sub_loss.mean()
                    if (
                        not self.model_accepts_loss_kwargs or num_items_in_batch is None
                    ) and self.compute_loss_func is None:
                        sub_loss = sub_loss / self.current_gradient_accumulation_steps
                    self.accelerator.backward(sub_loss, **kwargs)
                detached = sub_loss.detach()
                total_loss = detached if total_loss is None else (total_loss + detached)

            if (
                self.args.torch_empty_cache_steps is not None
                and self.state.global_step % self.args.torch_empty_cache_steps == 0
                and torch.cuda.is_available()
            ):
                torch.cuda.empty_cache()

        self._step += 1
        time_after = time.perf_counter()
        self._current_train_step_time += time_after - time_before
        if self._step % self.current_gradient_accumulation_steps == 0:
            self._metrics["train"]["step_time"].append(self._current_train_step_time)
            self._current_train_step_time = 0.0
        assert total_loss is not None
        return total_loss

    def _compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        *,
        subbatch_divisor: int = 1,
        subbatch_weight_normalizer: torch.Tensor | float | None = None,
    ) -> Any:
        loss_cfg = self.async_config.off_policy_loss
        if not self.model.training or loss_cfg.loss_type == "trl":
            return super()._compute_loss(model, inputs)
        # Always read live self.beta so AdaptiveKLCallback updates take effect immediately.
        live_beta = float(getattr(self, "beta", loss_cfg.beta))
        if live_beta != loss_cfg.beta:
            loss_cfg = dataclass_replace(loss_cfg, beta=live_beta)

        divisor = max(1, int(inputs.get("_subbatch_divisor", subbatch_divisor)))
        sb_norm = inputs.get("_subbatch_weight_normalizer", subbatch_weight_normalizer)

        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        tool_mask_t = inputs.get("tool_mask")
        sampling_logps_t = inputs.get("sampling_per_token_logps")
        token_weights_t = inputs.get("token_weights")
        ref_logps_t = inputs.get("ref_per_token_logps")

        # Trim pure-pad columns shared by all rows in this microbatch (eliminates left-padding
        # for B=1 so fast attention stays eligible and bounds (B, T_comp, V) logit VRAM).
        (
            prompt_ids,
            prompt_mask,
            completion_ids,
            completion_mask,
            logits_to_keep,
            (tool_mask_t, sampling_logps_t, token_weights_t, ref_logps_t),
        ) = _trim_pad_columns(
            prompt_ids,
            prompt_mask,
            completion_ids,
            completion_mask,
            tool_mask_t,
            sampling_logps_t,
            token_weights_t,
            ref_logps_t,
        )

        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        mask = completion_mask if tool_mask_t is None else completion_mask * tool_mask_t

        per_token_logps, entropies, aux_loss = self._get_per_token_logps_and_entropies(
            model,
            input_ids,
            attention_mask,
            logits_to_keep,
            compute_entropy=True,
            compute_aux_loss=self.aux_loss_enabled,
        )
        sampling_logps = (
            sampling_logps_t if sampling_logps_t is not None else per_token_logps.detach()
        )
        weight_normalizer: torch.Tensor | float | None = None
        if inputs.get("batch_token_weight_sum") is not None:
            steps_per_gen = max(1, int(getattr(self.args, "steps_per_generation", 1)))
            weight_normalizer = inputs["batch_token_weight_sum"] / float(steps_per_gen)
        elif sb_norm is not None:
            weight_normalizer = sb_norm

        loss, loss_metrics = compute_off_policy_loss(
            trainer_logprobs=per_token_logps,
            inference_logprobs=sampling_logps,
            advantages=inputs["advantages"],
            loss_mask=mask,
            config=loss_cfg,
            ref_logprobs=ref_logps_t,
            token_weights=token_weights_t,
            weight_normalizer=weight_normalizer,
        )

        # Unweighted fallback without a shared normalizer must average across sub-batches.
        if weight_normalizer is None and divisor > 1:
            loss = loss / float(divisor)

        if self.aux_loss_enabled and aux_loss is not None:
            loss = loss + (self.aux_loss_coef * aux_loss) / float(divisor)

        normalizer = self.current_gradient_accumulation_steps if self.model.training else 1.0
        scaled_loss = loss / normalizer

        has_active = bool(mask.bool().any())
        metrics = self._metrics["train"]
        if has_active or divisor == 1:
            for key, value in loss_metrics.items():
                metrics[f"async/{key}"].append(float(value))
        if entropies is not None and has_active:
            metrics["entropy"].append(float(entropies[mask.bool()].detach().mean().item()))
        return scaled_loss

    def train(self, *args: Any, **kwargs: Any) -> Any:
        try:
            if self._orchestrator is not None:
                self._orchestrator.start()
            return super().train(*args, **kwargs)
        finally:
            self.close_orchestrator()

    def close_orchestrator(self) -> None:
        """Stop the background orchestrator and flush any pending non-blocking weight sync."""
        if self._pending_sync_future is not None:
            try:
                self._flush_pending_weight_sync(timeout=30.0)
            except Exception:  # noqa: BLE001
                self._pending_sync_future = None
        if self._sync_executor is not None:
            self._sync_executor.shutdown(wait=False)
            self._sync_executor = None
        if self._orchestrator is not None:
            self._orchestrator.stop()
