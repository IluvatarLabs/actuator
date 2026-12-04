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

:data:`PrefetchGRPOTrainer` is kept as an alias to :class:`AsyncAgenticGRPOTrainer` so callers
referencing that name continue working seamlessly.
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
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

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
    "PrefetchGRPOTrainer",
    "RolloutBatch",
    "Trajectory",
    "TurnSegment",
    "compute_group_advantages",
    "compute_off_policy_loss",
    "min_fresh_version",
    "stitch_trajectory",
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
    rescaling). The constructor is ``GRPOTrainer``'s."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._weigh: dict[str, Any] | None = None
        self._random: bool | None = None
        self._routed: bool | None = None
        super().__init__(*args, **kwargs)
        generation = getattr(self, "vllm_generation", None)
        if type(generation) is VLLMGeneration and _keeps_whole_weights(generation):
            generation.__class__ = _FoldingGeneration

    def _generate_and_score_completions(self, inputs: Any) -> dict[str, Any]:
        if not self._old_is_scored():
            return super()._generate_and_score_completions(inputs)
        self.vllm_importance_sampling_correction = False
        try:
            return super()._generate_and_score_completions(inputs)
        finally:
            self.vllm_importance_sampling_correction = True

    def _compute_loss(self, model: Any, inputs: dict[str, Any]) -> Any:
        inputs = dict(inputs)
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


@dataclass
class TurnSegment:
    """One contiguous segment of a multi-turn rollout trajectory at the token level."""

    token_ids: list[int]
    logprobs: list[float]
    loss_mask: list[int]
    role: Literal["assistant", "tool", "env"] = "assistant"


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


def stitch_trajectory(segments: Sequence[TurnSegment]) -> tuple[list[int], list[float], list[int]]:
    """Stitch multi-turn token segments directly at the token ID level (zero re-tokenization drift).

    Assistant segments keep exact generated ``token_ids`` and sampler ``logprobs`` with
    ``loss_mask = 1``. Environment/tool observation segments append their tokenized IDs with
    ``logprob = 0.0`` and ``loss_mask = 0`` so gradients never flow through environment outputs.
    """
    completion_ids: list[int] = []
    completion_logprobs: list[float] = []
    loss_mask: list[int] = []
    for seg in segments:
        n = len(seg.token_ids)
        if len(seg.logprobs) != n or len(seg.loss_mask) != n:
            raise ValueError(
                f"TurnSegment length mismatch: token_ids={n}, "
                f"logprobs={len(seg.logprobs)}, loss_mask={len(seg.loss_mask)}"
            )
        completion_ids.extend(int(t) for t in seg.token_ids)
        completion_logprobs.extend(float(lp) for lp in seg.logprobs)
        loss_mask.extend(1 if m else 0 for m in seg.loss_mask)
    return completion_ids, completion_logprobs, loss_mask


def compute_group_advantages(
    group: Sequence[Trajectory],
    *,
    scale_rewards: Literal["group", "none"] = "group",
    eps: float = 1e-6,
) -> list[float]:
    """Compute GRPO group-relative advantages for valid trajectories in ``group``.

    Failed or NaN-reward trajectories receive ``advantage = 0.0`` and are excluded from the
    group baseline so a broken container or judge failure never skews sibling rollouts.
    """
    valid_indices = [idx for idx, traj in enumerate(group) if traj.ok]
    if not valid_indices:
        for traj in group:
            traj.advantage = 0.0
        return [0.0] * len(group)

    rewards = [group[idx].reward for idx in valid_indices]
    mean_r = sum(rewards) / len(rewards)
    if scale_rewards == "group" and len(rewards) > 1:
        var = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std = math.sqrt(var)
    else:
        std = 1.0

    out = [0.0] * len(group)
    for idx in valid_indices:
        diff = group[idx].reward - mean_r
        if scale_rewards == "group":
            adv = 0.0 if std < eps else diff / (std + eps)
        else:
            adv = diff
        group[idx].advantage = adv
        out[idx] = adv
    for idx, traj in enumerate(group):
        if idx not in valid_indices:
            traj.advantage = 0.0
    return out


@dataclass
class AdvRangeGate:
    """Dynamic advantage-range admission gate (modeled on ``prime-rl``'s ``AdvRangeGate``).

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
        valid = [t for t in group if t.ok]
        if not valid:
            self.groups_rejected_all_failed += 1
            return False
        if not self.enabled:
            self.groups_admitted += 1
            return True

        advantages = [t.advantage for t in valid]
        rewards = [t.reward for t in valid]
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

    loss_type: Literal["icepop", "ipo", "ppo", "cispo", "trl"] = "icepop"
    ratio_low: float = 0.5
    ratio_high: float = 2.0
    ipo_eps: float = 0.2
    max_importance_ratio: float = 10.0
    beta: float = 0.0
    adv_tau: float = 1.0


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

    is_masked = torch.zeros_like(t_lp, dtype=torch.bool)
    is_clipped = torch.zeros_like(t_lp, dtype=torch.bool)

    if config.loss_type == "icepop":
        log_low = t_lp.new_tensor(max(config.ratio_low, 1e-6)).log()
        log_high = t_lp.new_tensor(max(config.ratio_high, 1e-6)).log()
        is_masked = (detached_log_ratio < log_low) | (detached_log_ratio > log_high)
        keep = ~is_masked
        if bool(keep.any()):
            ratio = _capped_importance_ratio(log_ratio[keep], config.max_importance_ratio)
            pg_terms = -adv[keep] * ratio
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
        if bool(keep.any()):
            ratio = _capped_importance_ratio(log_ratio[keep], config.max_importance_ratio)
            pg_terms = -adv[keep] * ratio
            pg_loss = pg_terms.sum() / t_lp.numel()
        else:
            pg_loss = anchor
    elif config.loss_type == "ppo":
        ratio = _capped_importance_ratio(log_ratio, config.max_importance_ratio)
        clipped_ratio = ratio.clamp(config.ratio_low, config.ratio_high)
        per_tok = -torch.minimum(adv * ratio, adv * clipped_ratio)
        is_clipped = ((adv > 0) & (ratio.detach() > config.ratio_high)) | (
            (adv < 0) & (ratio.detach() < config.ratio_low)
        )
        pg_loss = per_tok.mean()
    elif config.loss_type == "cispo":
        log_low = t_lp.new_tensor(max(config.ratio_low, 1e-6)).log()
        log_high = t_lp.new_tensor(max(config.ratio_high, 1e-6)).log()
        clipped_log = detached_log_ratio.clamp(min=log_low, max=log_high)
        is_clipped = (detached_log_ratio < log_low) | (detached_log_ratio > log_high)
        weight = clipped_log.exp()
        pg_loss = (-weight * adv * t_lp).mean()
    else:
        raise ValueError(f"Unsupported off-policy loss_type {config.loss_type!r}")

    total_loss = pg_loss
    kl_mean = 0.0
    if config.beta > 0.0 and ref_logprobs is not None:
        ref_lp = ref_logprobs[mask].to(t_lp.dtype)
        diff = (ref_lp - t_lp).clamp(min=-20.0, max=20.0)
        per_tok_kl = torch.expm1(diff) - diff
        total_loss = total_loss + config.beta * per_tok_kl.mean()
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

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _resolve_model_sync(self) -> str:
        if self._resolved_model:
            return self._resolved_model
        url = f"{self.base_url}/v1/models"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        with urllib.request.urlopen(req, timeout=min(self.timeout, 15.0)) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        entries = data.get("data") or []
        if not entries:
            raise RuntimeError(f"vLLM server at {self.base_url} reported no loaded models")
        self._resolved_model = str(entries[0]["id"])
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
        if top_k is not None and top_k > 0:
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


def _tokenize_prompt(tokenizer: Any, prompt: Any, *, tools_schema: list[Any] | None = None) -> list[int]:
    """Tokenize a string or chat message list into exact prompt token IDs."""
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
        return list(prompt)
    if isinstance(prompt, list) and hasattr(tokenizer, "apply_chat_template"):
        kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
        if tools_schema:
            kwargs["tools"] = tools_schema
        try:
            rendered = tokenizer.apply_chat_template(prompt, **kwargs)
        except TypeError:
            kwargs.pop("tools", None)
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


def _tokenize_observation(tokenizer: Any, observation: str) -> list[int]:
    """Tokenize a tool/environment observation appended between multi-turn assistant replies."""
    text = f"\n{observation}\n"
    if hasattr(tokenizer, "encode"):
        return [int(t) for t in tokenizer.encode(text, add_special_tokens=False)]
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(t) for t in ids]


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
        """Pause new generation requests while weights are swapped on the vLLM server."""
        self._sync_pause_event.clear()
        try:
            yield
        finally:
            self._sync_pause_event.set()

    def _wait_sync_clear_sync(self) -> None:
        self._sync_pause_event.wait(timeout=self.config.request_timeout)

    async def _run_single_episode(
        self,
        row: Mapping[str, Any],
        prompt_id: str,
        sem: asyncio.Semaphore,
    ) -> Trajectory:
        """Execute one single-turn or multi-turn episode with token-level stitching."""
        async with sem:
            if not self._sync_pause_event.is_set():
                await asyncio.to_thread(self._wait_sync_clear_sync)

            start_version = self.version_tracker.version
            tools_schema = self.environment.tools_schema if self.environment is not None else None
            raw_prompt = row.get("prompt", "")
            prompt_token_ids = _tokenize_prompt(self.tokenizer, raw_prompt, tools_schema=tools_schema)
            running_ids = list(prompt_token_ids)
            messages: list[dict[str, Any]] = (
                [dict(m) for m in raw_prompt]
                if isinstance(raw_prompt, list) and raw_prompt and isinstance(raw_prompt[0], Mapping)
                else [{"role": "user", "content": str(raw_prompt)}]
            )
            segments: list[TurnSegment] = []
            last_text = ""
            turns = 0
            env_state: Any = None
            env_reward: float | None = None
            error_msg: str | None = None

            try:
                if self.environment is not None:
                    env_state = await asyncio.to_thread(self.environment.reset, row)

                max_turns = (
                    min(self.config.max_turns, self.environment.max_turns)
                    if self.environment is not None
                    else (self.config.max_turns if self.tools else 1)
                )
                max_turns = max(1, max_turns)

                for _turn in range(max_turns):
                    if self.version_tracker.is_stale(
                        start_version, self.config.max_off_policy_steps
                    ):
                        error_msg = "stale_cancelled"
                        break

                    remaining = self.config.max_completion_length - sum(
                        len(s.token_ids) for s in segments
                    )
                    if remaining <= 0:
                        break

                    outputs = await self.client.generate(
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
                    turns += 1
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
                        if step_res.done:
                            env_reward = float(step_res.reward)
                            break
                        obs_text = step_res.observation
                        obs_ids = _tokenize_observation(self.tokenizer, obs_text)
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
                        obs_ids = _tokenize_observation(self.tokenizer, obs_text)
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
                    except Exception:  # noqa: BLE001
                        pass

            comp_ids, comp_lps, comp_mask = stitch_trajectory(segments)
            end_version = self.version_tracker.version
            return Trajectory(
                prompt_id=prompt_id,
                policy_version=start_version,
                end_policy_version=end_version,
                prompt_token_ids=prompt_token_ids,
                completion_token_ids=comp_ids,
                completion_logprobs=comp_lps,
                loss_mask=comp_mask,
                completion_text=last_text,
                messages=messages,
                reward=env_reward if env_reward is not None else math.nan,
                num_turns=turns,
                error=error_msg,
                metadata=dict(row),
            )

    async def _score_group_with_rewards(
        self,
        row: Mapping[str, Any],
        group: list[Trajectory],
    ) -> None:
        """Apply external ``reward_funcs`` (packs, TRL rewards, LLM judge, custom) to ``group``."""
        if not self.reward_funcs:
            return
        valid_indices = [idx for idx, t in enumerate(group) if t.error is None]
        if not valid_indices:
            return

        prompts = [row.get("prompt", "") for _ in valid_indices]
        is_chat = isinstance(row.get("prompt"), list)
        completions = [
            [{"role": "assistant", "content": group[idx].completion_text}]
            if is_chat
            else group[idx].completion_text
            for idx in valid_indices
        ]
        completion_ids = [group[idx].completion_token_ids for idx in valid_indices]
        extra_cols = {
            k: [row[k] for _ in valid_indices]
            for k in row
            if k not in ("prompt", "completion", "completion_ids")
        }

        totals = [0.0] * len(valid_indices)
        weight_sums = [0.0] * len(valid_indices)
        any_valid = [False] * len(valid_indices)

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

        for pos, idx in enumerate(valid_indices):
            if any_valid[pos]:
                env_r = group[idx].reward
                ext_r = totals[pos]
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
                    await asyncio.to_thread(self._wait_sync_clear_sync)
                start_version = self.version_tracker.version
                raw_prompt = row.get("prompt", "")
                prompt_token_ids = _tokenize_prompt(self.tokenizer, raw_prompt)
                try:
                    outputs = await self.client.generate(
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
                                except Exception:  # noqa: BLE001
                                    pass
                    group.append(traj)
        else:
            coros = [
                self._run_single_episode(row, prompt_id, sem)
                for _ in range(self.config.group_size)
            ]
            group = list(await asyncio.gather(*coros))

        await self._score_group_with_rewards(row, group)
        compute_group_advantages(group, scale_rewards=self.config.scale_rewards)
        with self.metrics._lock:
            self.metrics.rollouts_completed += len(group)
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
            except Exception:  # noqa: BLE001
                pass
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
        self._stop_event.set()
        self._sync_pause_event.set()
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

    def __enter__(self) -> AsyncRolloutOrchestrator:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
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
        advantages[idx] = float(traj.advantage) if math.isfinite(traj.advantage) else 0.0

    effective_tokens = (comp_mask * tool_mask).sum().to(torch.float32)
    return {
        "prompt_ids": prompt_ids,
        "prompt_mask": prompt_mask,
        "completion_ids": comp_ids,
        "completion_mask": comp_mask,
        "tool_mask": tool_mask,
        "sampling_per_token_logps": sampling_lps,
        "advantages": advantages,
        "num_items_in_batch": effective_tokens.clamp(min=1.0),
    }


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
    - Computes off-policy IcePop / IPO / PPO / CISPO loss (or TRL's IS loss when configured)
      directly against the sampler's exact per-token logprobs, masking tool/environment tokens.
    - Coordinates periodic weight synchronization to vLLM and bumps the policy version so
      stale queued rollouts are swept immediately.
    """

    def __init__(
        self,
        *args: Any,
        async_config: AsyncOrchestratorConfig | None = None,
        rollout_environment: RolloutEnvironment | None = None,
        inference_client: AsyncVLLMInferenceClient | None = None,
        **kwargs: Any,
    ) -> None:
        self._rollout_environment = rollout_environment
        self._injected_client = inference_client
        self._custom_rollout_func = kwargs.pop("rollout_func", None)
        self._custom_tools = kwargs.get("tools")
        self._custom_env_factory = kwargs.get("environment_factory")

        # Keep base GRPOTrainer happy even when a custom environment supplies rewards/rollouts.
        super().__init__(*args, **kwargs)

        cfg = async_config or self._default_async_config()
        self.async_config = cfg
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
        return AsyncOrchestratorConfig(
            vllm_base_url=base_url,
            group_size=group_size,
            groups_per_batch=groups_per_batch,
            max_completion_length=int(self.max_completion_length),
            temperature=float(self.temperature),
            top_p=float(self.top_p),
            top_k=int(self.top_k) if self.top_k is not None else -1,
            min_p=float(self.min_p or 0.0),
            repetition_penalty=float(self.repetition_penalty),
            off_policy_loss=OffPolicyLossConfig(
                loss_type="icepop",
                beta=float(self.beta),
            ),
        )

    def _build_orchestrator(self) -> AsyncRolloutOrchestrator:
        env = self._rollout_environment
        if env is None and self._custom_env_factory is not None:
            from actuator.adapters.trl.environments import CallableEnvironmentAdapter

            env = CallableEnvironmentAdapter(self._custom_env_factory, name="environment_factory")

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

        generation = getattr(self, "vllm_generation", None)
        if generation is None:
            if self._orchestrator is not None:
                self._orchestrator.notify_policy_version(global_step)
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

        def _do_sync() -> None:
            if self._orchestrator is not None:
                with self._orchestrator.pause_for_weight_sync():
                    generation.sync_weights()
                self._orchestrator.notify_policy_version(global_step)
            else:
                generation.sync_weights()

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
            batch = self._orchestrator.take_batch(timeout=self.async_config.request_timeout)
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
                while len(trajs) < needed and batch.trajectories:
                    trajs.append(batch.trajectories[len(trajs) % len(batch.trajectories)])
                shards = [trajs[r * per_rank : (r + 1) * per_rank] for r in range(world_size)]
                stats = {
                    "mean_staleness": batch.mean_staleness,
                    "max_staleness": float(batch.max_staleness),
                    "oversample_ratio": batch.oversample_groups
                    / max(1, self.async_config.groups_per_batch),
                    "adv_gate_acceptance": self._orchestrator.adv_gate.acceptance_rate,
                    "dropped_stale": float(batch.dropped_stale),
                    "mean_reward": (
                        sum(t.reward for t in batch.trajectories if math.isfinite(t.reward))
                        / max(1, sum(1 for t in batch.trajectories if math.isfinite(t.reward)))
                    ),
                    "mean_turns": (
                        sum(t.num_turns for t in batch.trajectories)
                        / max(1, len(batch.trajectories))
                    ),
                }
                payload = (shards, stats)
        else:
            payload = None

        if world_size > 1:
            box = [payload]
            broadcast_object_list(box, from_process=0)
            payload = box[0]

        if isinstance(payload, tuple) and len(payload) == 2 and payload[0] == "__error__":
            raise ActuatorRefusal(str(payload[1]))
        shards, stats = payload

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

        # Compute reference logprobs if KL penalty is active.
        if self.beta != 0.0:
            input_ids = torch.cat([tensors["prompt_ids"], tensors["completion_ids"]], dim=1)
            attention_mask = torch.cat([tensors["prompt_mask"], tensors["completion_mask"]], dim=1)
            logits_to_keep = tensors["completion_ids"].size(1)
            with torch.no_grad():
                if self.ref_model is not None:
                    ref_lps, _, _ = self._get_per_token_logps_and_entropies(
                        self.ref_model, input_ids, attention_mask, logits_to_keep
                    )
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_lps, _, _ = self._get_per_token_logps_and_entropies(
                            self.model, input_ids, attention_mask, logits_to_keep
                        )
            tensors["ref_per_token_logps"] = ref_lps

        metrics = self._metrics["train"]
        for key, value in stats.items():
            metrics[f"async/{key}"].append(float(value))
        return tensors

    def _compute_loss(self, model: Any, inputs: dict[str, Any]) -> Any:
        loss_cfg = self.async_config.off_policy_loss
        if not self.model.training or loss_cfg.loss_type == "trl":
            return super()._compute_loss(model, inputs)

        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)
        mask = completion_mask if "tool_mask" not in inputs else completion_mask * inputs["tool_mask"]

        per_token_logps, entropies, aux_loss = self._get_per_token_logps_and_entropies(
            model,
            input_ids,
            attention_mask,
            logits_to_keep,
            compute_entropy=True,
            compute_aux_loss=self.aux_loss_enabled,
        )
        sampling_logps = inputs.get("sampling_per_token_logps", per_token_logps.detach())
        loss, loss_metrics = compute_off_policy_loss(
            trainer_logprobs=per_token_logps,
            inference_logprobs=sampling_logps,
            advantages=inputs["advantages"],
            loss_mask=mask,
            config=loss_cfg,
            ref_logprobs=inputs.get("ref_per_token_logps"),
        )

        if self.aux_loss_enabled and aux_loss is not None:
            loss = loss + self.aux_loss_coef * aux_loss

        normalizer = self.current_gradient_accumulation_steps if self.model.training else 1.0
        scaled_loss = loss / normalizer

        metrics = self._metrics["train"]
        for key, value in loss_metrics.items():
            metrics[f"async/{key}"].append(float(value))
        if entropies is not None and bool(mask.bool().any()):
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


# Keep PrefetchGRPOTrainer exported as a clean alias so existing callers / readback checks work.
PrefetchGRPOTrainer = AsyncAgenticGRPOTrainer
