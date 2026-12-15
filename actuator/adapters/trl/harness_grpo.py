"""Harness-adapter GRPO helpers, non-pausing multi-LoRA async trainer, and 1-GPU sleep/wake loop.

Pure-Python routing, success-gated efficiency reward shaping, token-weight defaults,
container concurrency sizing, and HTTP sleep/wake coordination live at module scope with
zero ``torch`` or ``trl`` imports. The TRL ``AsyncGRPOTrainer`` subclass and chunked
log-probability helper load ``torch`` / ``trl`` lazily when called.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import inspect
import json
import logging
import math
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.adapters.trl.grpo_health import GrpoHealthMonitor
from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import RolloutResult

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_HARNESS_TOKEN_WEIGHT_MODE",
    "VALID_HARNESS_TOKEN_WEIGHT_MODES",
    "EfficiencyShaperConfig",
    "SingleGpuSleepWakeCoordinator",
    "SleepWakeConfig",
    "broadcast_episode_rewards_to_segments",
    "build_harness_async_grpo_trainer",
    "build_sleep_mode_vllm_command",
    "chunked_per_token_logps",
    "get_harness_async_grpo_trainer_class",
    "recommended_container_concurrency",
    "route_group_to_harness",
    "shape_group_rewards",
    "validate_init_adapter_path",
    "validate_shaper_config",
]

# Global token mean avoids stacking per-response length bias onto efficiency shaping.
DEFAULT_HARNESS_TOKEN_WEIGHT_MODE: Literal["uniform", "dr_grpo"] = "uniform"
VALID_HARNESS_TOKEN_WEIGHT_MODES: tuple[str, ...] = ("uniform", "dr_grpo")

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_TRAINER_CLASS_CACHE: type[Any] | None = None


# ---------------------------------------------------------------------------
# 1. Deterministic Per-Group Harness Routing
# ---------------------------------------------------------------------------


def route_group_to_harness(
    group_id: str,
    harnesses: Sequence[str],
    *,
    seed: int = 0,
) -> str:
    """Deterministically assign one prompt group to a single harness via SHA-256.

    Every generation in the same GRPO prompt group shares ``group_id`` and therefore runs
    inside the exact same harness, preventing cross-harness variance from corrupting
    group-relative advantages.
    """
    cleaned = [str(h).strip() for h in harnesses if str(h).strip()]
    if not cleaned:
        raise ValueError("harnesses must contain at least one non-empty harness name")
    if len(cleaned) == 1:
        return cleaned[0]
    key = f"{int(seed)}:{group_id}".encode()
    digest = hashlib.sha256(key).digest()
    idx = int.from_bytes(digest[:8], "big") % len(cleaned)
    return cleaned[idx]


# ---------------------------------------------------------------------------
# 2. Success-Gated Efficiency Reward Shaping & Segment Broadcast
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EfficiencyShaperConfig:
    """Configuration for success-gated efficiency reward shaping.

    Shaping is opt-in (``enabled=False`` by default) and strictly requires a
    correctness gate (``require_correctness_gate=True``) so failing or uniform-score
    groups never receive a brevity bonus.
    """

    enabled: bool = False
    weight: float = 0.1
    default_tool_budget: float = 30.0
    require_correctness_gate: bool = True
    spread_eps: float = 1e-8


def validate_shaper_config(config: EfficiencyShaperConfig) -> None:
    """Refuse unconditioned or numerically invalid efficiency shaper configurations."""
    if not config.require_correctness_gate:
        raise ActuatorRefusal(
            "Efficiency reward shaping requires require_correctness_gate=True so failing "
            "or zero-spread groups cannot earn a brevity bonus.",
            code="refused",
            facts={"require_correctness_gate": False},
            remedies=({"set": {"require_correctness_gate": True}},),
        )
    if not math.isfinite(config.weight) or config.weight < 0.0:
        raise ActuatorRefusal(
            f"Efficiency shaper weight must be finite and >= 0.0, got {config.weight!r}.",
            code="refused",
            facts={"weight": config.weight},
        )
    if not math.isfinite(config.default_tool_budget) or config.default_tool_budget <= 0.0:
        raise ActuatorRefusal(
            f"Efficiency shaper default_tool_budget must be finite and > 0.0, got "
            f"{config.default_tool_budget!r}.",
            code="refused",
            facts={"default_tool_budget": config.default_tool_budget},
        )
    if not math.isfinite(config.spread_eps) or config.spread_eps < 0.0:
        raise ActuatorRefusal(
            f"Efficiency shaper spread_eps must be finite and >= 0.0, got {config.spread_eps!r}.",
            code="refused",
            facts={"spread_eps": config.spread_eps},
        )


def _is_valid_rollout(ep: RolloutResult) -> bool:
    return bool(ep.ok and ep.infra_error is None and math.isfinite(ep.correctness))


def _effective_correctness(ep: RolloutResult) -> float:
    if ep.guard_blocks > 0 or any(t.guard_blocked for t in ep.turns):
        return 0.0
    return float(ep.correctness)


def _episode_tool_calls(ep: RolloutResult) -> int:
    turn_calls = sum(len(t.tool_calls) for t in ep.turns)
    return max(0, int(ep.n_tool_calls), turn_calls)


def shape_group_rewards(
    episodes: Sequence[RolloutResult],
    *,
    config: EfficiencyShaperConfig,
    family_tool_budget: float | None = None,
) -> list[float]:
    """Compute success-gated efficiency-shaped rewards for one prompt group.

    Formula for each valid episode when shaping is active:

    ``r = c + w * (1.0 if c >= 1.0 else 0.0) * clip(1.0 - n_calls / B, 0.0, 1.0)``

    where ``B = family_tool_budget or config.default_tool_budget``.

    Critical gate: if all valid episodes (``ok=True``, ``infra_error is None``, finite
    ``correctness``) share equal correctness (``max(c) - min(c) <= config.spread_eps`` —
    all-pass, all-fail, or equal-partial), shaping is disabled and raw correctness ``c``
    is returned so zero-spread groups keep zero advantage variance. Invalid episodes
    receive ``0.0`` and are excluded from the spread check.
    """
    validate_shaper_config(config)
    if not episodes:
        return []

    if family_tool_budget is not None and (
        not math.isfinite(family_tool_budget) or family_tool_budget <= 0.0
    ):
        raise ValueError(
            f"family_tool_budget must be positive and finite, got {family_tool_budget!r}"
        )

    validity: list[bool] = [_is_valid_rollout(ep) for ep in episodes]
    raw_scores: list[float] = [
        _effective_correctness(ep) if ok else 0.0
        for ep, ok in zip(episodes, validity, strict=True)
    ]

    if not config.enabled or config.weight == 0.0:
        return raw_scores

    valid_scores = [c for c, ok in zip(raw_scores, validity, strict=True) if ok]
    if len(valid_scores) < 2 or (max(valid_scores) - min(valid_scores)) <= config.spread_eps:
        return raw_scores

    budget = float(family_tool_budget) if family_tool_budget is not None else float(
        config.default_tool_budget
    )
    shaped: list[float] = []
    for ep, ok, c in zip(episodes, validity, raw_scores, strict=True):
        if not ok:
            shaped.append(0.0)
            continue
        if c >= 1.0:
            n_calls = _episode_tool_calls(ep)
            efficiency = max(0.0, min(1.0, 1.0 - (n_calls / budget)))
            shaped.append(c + config.weight * efficiency)
        else:
            shaped.append(c)
    return shaped


def broadcast_episode_rewards_to_segments(
    episode_rewards: Mapping[Any, float] | Sequence[float],
    segment_episode_ids: Sequence[Any],
) -> list[float]:
    """Apply episode-level rewards identically across every forked segment of each episode."""
    if isinstance(episode_rewards, Mapping):
        out: list[float] = []
        for ep_id in segment_episode_ids:
            if ep_id not in episode_rewards:
                raise KeyError(f"Unknown episode_id {ep_id!r} in episode_rewards mapping")
            out.append(float(episode_rewards[ep_id]))
        return out

    rewards_seq = list(episode_rewards)
    out = []
    for ep_id in segment_episode_ids:
        if not isinstance(ep_id, int) or isinstance(ep_id, bool):
            raise TypeError(
                f"Integer episode indices are required when episode_rewards is a sequence, "
                f"got {type(ep_id).__name__}"
            )
        if ep_id < 0 or ep_id >= len(rewards_seq):
            raise IndexError(
                f"Episode index {ep_id} out of range for {len(rewards_seq)} episode rewards"
            )
        out.append(float(rewards_seq[ep_id]))
    return out


# ---------------------------------------------------------------------------
# 3. Chunked Log-Probability & Entropy Computation (Lazy torch import)
# ---------------------------------------------------------------------------


def chunked_per_token_logps(
    hidden_states: Any,
    lm_head_weight: Any,
    target_ids: Any,
    *,
    lm_head_bias: Any | None = None,
    completion_mask: Any | None = None,
    temperature: float = 1.0,
    chunk_size: int = 1024,
    logit_scale: float = 1.0,
    softcap: float | None = None,
    return_entropy: bool = False,
) -> Any:
    """Compute exact per-token log-probabilities (and optional entropy) in token chunks.

    Materializes at most ``(chunk_size, vocab_size)`` float32 logits at once so long
    multi-turn contexts never allocate full ``(batch, seq_len, vocab_size)`` tensors.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0.0, got {temperature}")

    import torch
    import torch.nn.functional as F

    orig_shape = target_ids.shape
    h_dim = hidden_states.shape[-1]
    flat_h = hidden_states.reshape(-1, h_dim)
    flat_y = target_ids.reshape(-1).long()
    n_total = flat_y.shape[0]

    if completion_mask is not None:
        active_mask = completion_mask.reshape(-1).bool()
        active_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
    else:
        active_mask = None
        active_indices = None

    if active_indices is not None:
        if active_indices.numel() == 0:
            zeros = flat_h.new_zeros(orig_shape, dtype=torch.float32)
            return (zeros, zeros.clone()) if return_entropy else zeros
        work_h = flat_h.index_select(0, active_indices)
        work_y = flat_y.index_select(0, active_indices)
    else:
        work_h = flat_h
        work_y = flat_y

    logp_chunks: list[Any] = []
    ent_chunks: list[Any] = []
    n_work = work_y.shape[0]
    temp = float(temperature)

    for start in range(0, n_work, chunk_size):
        end = min(start + chunk_size, n_work)
        h_chunk = work_h[start:end]
        y_chunk = work_y[start:end]
        logits = F.linear(h_chunk, lm_head_weight, lm_head_bias)
        if logit_scale != 1.0:
            logits = logits * logit_scale
        if softcap is not None and softcap > 0.0:
            logits = softcap * torch.tanh(logits / softcap)
        logits_f32 = logits.float()
        if temp != 1.0:
            logits_f32 = logits_f32 / temp

        log_z = torch.logsumexp(logits_f32, dim=-1)
        chosen = logits_f32.gather(-1, y_chunk.unsqueeze(-1)).squeeze(-1)
        logp_chunks.append(chosen - log_z)

        if return_entropy:
            log_probs = logits_f32 - log_z.unsqueeze(-1)
            probs = torch.exp(log_probs)
            ent = -(probs * log_probs).sum(dim=-1)
            ent_chunks.append(ent)

    active_logps = torch.cat(logp_chunks, dim=0)
    if active_mask is not None:
        out_logps = active_logps.new_zeros(n_total).masked_scatter(active_mask, active_logps)
    else:
        out_logps = active_logps
    out_logps = out_logps.reshape(orig_shape)

    if not return_entropy:
        return out_logps

    active_ent = torch.cat(ent_chunks, dim=0)
    if active_mask is not None:
        out_ent = active_ent.new_zeros(n_total).masked_scatter(active_mask, active_ent)
    else:
        out_ent = active_ent
    return out_logps, out_ent.reshape(orig_shape)


# ---------------------------------------------------------------------------
# 4. Multi-GPU Non-Pausing Multi-LoRA AsyncGRPOTrainer Subclass (Lazy TRL)
# ---------------------------------------------------------------------------


def validate_init_adapter_path(adapter_path: str | Path) -> Path:
    """Validate that an initial PEFT LoRA adapter directory exists and holds ``adapter_config.json``."""
    target = Path(adapter_path).expanduser()
    if not target.is_dir() or not (target / "adapter_config.json").is_file():
        raise ActuatorRefusal(
            f"Initial LoRA adapter path is missing or does not contain adapter_config.json: {target}",
            code="refused",
            facts={"init_adapter_path": str(target)},
        )
    return target.resolve()


def get_harness_async_grpo_trainer_class() -> type[Any]:
    """Return the lazily constructed non-pausing multi-LoRA ``AsyncGRPOTrainer`` subclass.

    Based on TRL 1.14.2's ``trl.experimental.async_grpo.AsyncGRPOTrainer``:
    - Accepts a configurable ``vllm_lora_name`` instead of hardcoding ``"trl-policy"`` so
      multiple harness trainers can share one vLLM server.
    - Overrides ``_sync_weight_lora`` to save ``{vllm_lora_name}-v{N}``, register via
      ``load_lora_adapter`` (``load_inplace=False``), and lazily unload
      ``v - (max_staleness + 1)`` without calling server-wide ``/pause`` or ``/resume``.
    - Keeps chunked LM-head log-probability computation active so long contexts never
      materialize full ``(B, T, V)`` float32 logit tensors.
    """
    global _TRAINER_CLASS_CACHE
    if _TRAINER_CLASS_CACHE is not None:
        return _TRAINER_CLASS_CACHE

    import inspect

    from accelerate.utils import is_peft_model

    try:
        from trl.trainer import async_grpo_trainer as trl_async_grpo
    except ImportError:
        from trl.experimental.async_grpo import async_grpo_trainer as trl_async_grpo
    import trl.trainer.utils as trl_trainer_utils

    AsyncGRPOTrainer = trl_async_grpo.AsyncGRPOTrainer
    patch_chunked_lm_head = getattr(trl_trainer_utils, "patch_chunked_lm_head", None)
    has_tree_attention = hasattr(trl_async_grpo, "TREE_ATTENTION")
    accepts_rollout_worker = (
        "rollout_worker" in inspect.signature(AsyncGRPOTrainer.__init__).parameters
    )

    _loop_cls_override: Any = None
    _base_rollout_loop = getattr(trl_async_grpo, "AsyncRolloutLoop", None)
    if not accepts_rollout_worker and _base_rollout_loop is not None:
        class _HarnessRolloutLoop(_base_rollout_loop):  # type: ignore[valid-type,misc]
            """Marker loop satisfying TRL 1.19's reward-source check when Actuator supplies its worker."""

            async def generate_one(self, *args: Any, **kwargs: Any) -> Any:
                raise RuntimeError(
                    "External harness rollouts are driven by HarborOpenEnvRolloutWorker."
                )

        _loop_cls_override = _HarnessRolloutLoop

    class HarnessAsyncGRPOTrainer(AsyncGRPOTrainer):
        """Non-pausing multi-LoRA ``AsyncGRPOTrainer`` for shared-vLLM harness RL."""

        if _loop_cls_override is not None:
            loop_cls = _loop_cls_override

        def __init__(
            self,
            *args: Any,
            vllm_lora_name: str = "actuator-harness",
            chunk_size: int = 8192,
            use_liger_loss: bool = False,
            health_monitor: GrpoHealthMonitor | None = None,
            init_adapter_path: str | Path | None = None,
            **kwargs: Any,
        ) -> None:
            lora_name = str(vllm_lora_name).strip()
            if not lora_name:
                raise ValueError("vllm_lora_name must be a non-empty string")
            if chunk_size < 1:
                raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
            self._custom_vllm_lora_name = lora_name
            self._loaded_lora_names: set[str] = set()
            self._chunk_size = int(chunk_size)
            self._use_liger_loss = bool(use_liger_loss)
            self.health_monitor = health_monitor or GrpoHealthMonitor()
            resolved_init_adapter: Path | None = (
                validate_init_adapter_path(init_adapter_path)
                if init_adapter_path is not None
                else None
            )
            self._init_adapter_path = resolved_init_adapter

            if resolved_init_adapter is not None:
                from peft import PeftConfig

                saved_peft_cfg = PeftConfig.from_pretrained(str(resolved_init_adapter))
                saved_peft_cfg.inference_mode = False
                kwargs["peft_config"] = saved_peft_cfg

            # TRL AsyncGRPOTrainer rejects use_liger_kernel=True because it already computes
            # chunked / fused LM-head logprobs without full logit allocation.
            train_args = kwargs.get("args")
            if train_args is None and len(args) >= 3:
                train_args = args[2]
            if train_args is not None and getattr(train_args, "use_liger_kernel", False):
                logger.info(
                    "Clearing use_liger_kernel on AsyncGRPOConfig; chunked/fused LM head "
                    "(chunk_size=%d) computes per-token logprobs without full logit allocation.",
                    self._chunk_size,
                )
                train_args.use_liger_kernel = False

            custom_worker = (
                kwargs.pop("rollout_worker", None) if not accepts_rollout_worker else None
            )
            # HarborOpenEnvRolloutWorker captures chosen-token logprobs (not top-K sampler
            # distributions); under TRL 1.19's default score_centering=True, empty sampler_ids
            # would bypass PPO/GRPO ratio clipping. Force clipped GRPO (score_centering=False).
            if (
                custom_worker is not None
                and train_args is not None
                and getattr(train_args, "score_centering", False)
            ):
                logger.info(
                    "Disabling score_centering on AsyncGRPOConfig so external-harness rollouts "
                    "use clipped PPO/GRPO loss instead of unclipped importance-weighted loss."
                )
                train_args.score_centering = False

            explicit_attn: str | None = None
            if train_args is not None and isinstance(
                getattr(train_args, "model_init_kwargs", None), dict
            ):
                raw_attn = train_args.model_init_kwargs.pop("attn_implementation", None)
                if raw_attn is not None and str(raw_attn).strip():
                    if has_tree_attention:
                        logger.warning(
                            "Ignoring model_init_kwargs['attn_implementation']=%r under TRL "
                            "tree-packed AsyncGRPOTrainer so TREE_ATTENTION (%s) stays active.",
                            raw_attn,
                            getattr(trl_async_grpo, "TREE_ATTENTION", "tree_fa3"),
                        )
                    else:
                        explicit_attn = str(raw_attn).strip()

            # On TRL < 1.19 (no TREE_ATTENTION), AsyncGRPOTrainer.__init__ hardcodes
            # attn_implementation="kernels-community/flash-attn3" which only supports SM 8.0/9.0
            # and fails on SM 8.6 / SM 12.0 or offline. Never clobber TRL 1.19's TREE_ATTENTION.
            def _resolve_async_attn(default_attn: Any) -> Any:
                if has_tree_attention or default_attn != "kernels-community/flash-attn3":
                    return default_attn
                if explicit_attn is not None:
                    return explicit_attn
                try:
                    import torch

                    if torch.cuda.is_available():
                        major, minor = torch.cuda.get_device_capability()
                        offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in (
                            "1",
                            "true",
                            "yes",
                        )
                        if offline or (major, minor) not in ((8, 0), (9, 0)):
                            return "sdpa"
                except (ImportError, RuntimeError, AttributeError):
                    return "sdpa"
                return default_attn

            orig_create = getattr(trl_async_grpo, "create_model_from_path", None)
            orig_worker_cls = getattr(trl_async_grpo, "AsyncRolloutWorker", None)
            patch_create = callable(orig_create) and not has_tree_attention
            patch_worker = (
                custom_worker is not None
                and not accepts_rollout_worker
                and orig_worker_cls is not None
            )
            if patch_create:
                def _actuator_create_model_from_path(*c_args: Any, **c_kwargs: Any) -> Any:
                    resolved_attn = _resolve_async_attn(c_kwargs.get("attn_implementation"))
                    if resolved_attn is not None:
                        c_kwargs["attn_implementation"] = resolved_attn
                    return orig_create(*c_args, **c_kwargs)

                trl_async_grpo.create_model_from_path = _actuator_create_model_from_path
            if patch_worker:
                # Bind custom_worker directly inside TRL 1.19's rank-0 worker construction so
                # TRL never requires aiohttp or leaks unused mp.Queue/Value/Event handles.
                trl_async_grpo.AsyncRolloutWorker = lambda *_a, **_kw: custom_worker
            try:
                super().__init__(*args, **kwargs)
            finally:
                if patch_create:
                    trl_async_grpo.create_model_from_path = orig_create
                if patch_worker:
                    trl_async_grpo.AsyncRolloutWorker = orig_worker_cls
            if custom_worker is not None and self.accelerator.is_main_process:
                self.rollout_worker = custom_worker
                self.rollout_queue = custom_worker.rollout_buffer
            if resolved_init_adapter is not None and is_peft_model(self.model):
                from peft import load_peft_weights, set_peft_model_state_dict

                adapter_weights = load_peft_weights(str(resolved_init_adapter))
                if not adapter_weights:
                    raise ActuatorRefusal(
                        f"Initial LoRA adapter contains no weights: {resolved_init_adapter}",
                        code="refused",
                        facts={"init_adapter_path": str(resolved_init_adapter)},
                    )
                adapter_name = self._adapter_name or "default"
                set_peft_model_state_dict(
                    self.model,
                    adapter_weights,
                    adapter_name=adapter_name,
                )
            self._lora_name = self._custom_vllm_lora_name
            if (
                self._lora_sync
                and self.rollout_worker is not None
                and hasattr(self.rollout_worker, "_loop_kwargs")
            ):
                self.rollout_worker._loop_kwargs["lora_name"] = self._lora_name

            if self._chunk_size != 8192 and callable(patch_chunked_lm_head):
                base_model = (
                    self.model.get_base_model() if is_peft_model(self.model) else self.model
                )
                patch_chunked_lm_head(
                    base_model,
                    chunk_size=self._chunk_size,
                    temperature=self.temperature,
                    output_router_logits=self.aux_loss_enabled,
                )

        def _init_lora_sync(self, model: Any) -> bool:
            self._lora_name = self._custom_vllm_lora_name
            try:
                return super()._init_lora_sync(model)
            except Exception as exc:
                # vLLM 0.30.0 GET /server_info calls collect_env -> `uv pip list`
                # and can return HTTP 500 when VIRTUAL_ENV or uv is missing from
                # PATH (e.g. non-login shells / desktop / systemd). Fall back
                # cleanly once the vLLM server itself is ready and PEFT is active.
                if not is_peft_model(model):
                    raise
                self.vllm_client.wait_for_server_ready()
                logger.warning(
                    "vLLM /server_info probe failed (%s); falling back to PEFT adapter-only "
                    "sync for '%s' after confirming server readiness.",
                    exc,
                    self._lora_name,
                )
                return True

        def _load_lora_with_retry(self, lora_name: str, adapter_dir: str) -> None:
            try:
                self.vllm_client.load_lora_adapter(lora_name, adapter_dir)
            except Exception as exc:
                msg = str(exc).lower()
                if "already been loaded" in msg or "already loaded" in msg:
                    with contextlib.suppress(Exception):
                        self.vllm_client.unload_lora_adapter(lora_name)
                    self.vllm_client.load_lora_adapter(lora_name, adapter_dir)
                else:
                    raise
            self._loaded_lora_names.add(lora_name)

        def _unload_tracked_loras(self) -> None:
            if not getattr(self.accelerator, "is_main_process", True):
                return
            client = getattr(self, "vllm_client", None)
            if client is None:
                self._loaded_lora_names.clear()
                return
            for name in list(self._loaded_lora_names):
                with contextlib.suppress(Exception):
                    client.unload_lora_adapter(name)
            self._loaded_lora_names.clear()

        def _inner_training_loop(self, *args: Any, **kwargs: Any) -> Any:
            try:
                return super()._inner_training_loop(*args, **kwargs)
            finally:
                self._unload_tracked_loras()

        def _sync_weight_lora(self, t0: float) -> tuple[float, float, float]:
            """Publish ``{vllm_lora_name}-v{N}`` without server-wide ``/pause`` or ``/resume``."""
            version = self.model_version + 1
            adapter_dir = os.path.join(self._lora_dir, f"{self._lora_name}-v{version}")
            model = self.accelerator.unwrap_model(self.model)

            t_pause = time.time()
            self.accelerator.wait_for_everyone()
            t_barrier = time.time()

            trl_async_grpo.save_lora_adapter(
                model, self.accelerator, self._adapter_name, adapter_dir
            )
            t_transfer = time.time()
            self.accelerator.wait_for_everyone()

            if self.accelerator.is_main_process:
                self._load_lora_with_retry(f"{self._lora_name}-v{version}", adapter_dir)
                stale_version = version - (self.args.max_staleness + 1)
                if stale_version > 0:
                    stale_name = f"{self._lora_name}-v{stale_version}"
                    with contextlib.suppress(Exception):
                        self.vllm_client.unload_lora_adapter(stale_name)
                    self._loaded_lora_names.discard(stale_name)
                if stale_version > 1:
                    stale_dir = f"{self._lora_name}-v{stale_version - 1}"
                    shutil.rmtree(os.path.join(self._lora_dir, stale_dir), ignore_errors=True)
                self.model_version = version
                if self.rollout_worker:
                    self.rollout_worker.update_model_version(self.model_version)
            return t_pause, t_barrier, t_transfer

    _TRAINER_CLASS_CACHE = HarnessAsyncGRPOTrainer
    return HarnessAsyncGRPOTrainer


def build_harness_async_grpo_trainer(
    *args: Any,
    vllm_lora_name: str = "actuator-harness",
    chunk_size: int = 8192,
    use_liger_loss: bool = False,
    health_monitor: GrpoHealthMonitor | None = None,
    init_adapter_path: str | Path | None = None,
    **kwargs: Any,
) -> Any:
    """Instantiate the non-pausing multi-LoRA ``HarnessAsyncGRPOTrainer`` lazily."""
    trainer_cls = get_harness_async_grpo_trainer_class()
    return trainer_cls(
        *args,
        vllm_lora_name=vllm_lora_name,
        chunk_size=chunk_size,
        use_liger_loss=use_liger_loss,
        health_monitor=health_monitor,
        init_adapter_path=init_adapter_path,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# 5. Consumer 1-GPU HTTP Sleep/Wake Coordinator & Container Concurrency Sizing
# ---------------------------------------------------------------------------


def recommended_container_concurrency(
    free_host_ram_gib: float,
    *,
    per_container_gib: float = 4.0,
    max_cap: int = 4,
) -> int:
    """Compute safe local Docker container concurrency to avoid consumer host RAM exhaustion."""
    if not math.isfinite(per_container_gib) or per_container_gib <= 0.0:
        raise ValueError(f"per_container_gib must be > 0, got {per_container_gib!r}")
    if max_cap < 1:
        raise ValueError(f"max_cap must be >= 1, got {max_cap!r}")
    if not math.isfinite(free_host_ram_gib) or free_host_ram_gib <= 0.0:
        return 1
    return max(1, min(int(max_cap), int(free_host_ram_gib // per_container_gib)))


def _assert_loopback_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or host not in _LOOPBACK_HOSTS:
        raise ActuatorRefusal(
            f"SingleGpuSleepWakeCoordinator requires a loopback vLLM URL "
            f"(127.0.0.1/localhost/::1), got {url!r}.",
            code="refused",
            facts={"vllm_base_url": url},
        )
    return url.rstrip("/")


def _pick_ephemeral_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def build_sleep_mode_vllm_command(
    model: str,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    max_model_len: int = 16384,
    max_lora_rank: int = 32,
    max_loras: int = 4,
    gpu_memory_utilization: float = 0.85,
    extra_args: Sequence[str] = (),
) -> tuple[list[str], dict[str, str], str]:
    """Build a loopback-only ``vllm serve --enable-sleep-mode --enable-lora`` launch spec."""
    if host.lower() not in _LOOPBACK_HOSTS:
        raise ActuatorRefusal(
            f"Sleep-mode vLLM must bind to loopback only (127.0.0.1/localhost), got {host!r}.",
            code="refused",
            facts={"host": host},
        )
    resolved_port = int(port) if port > 0 else _pick_ephemeral_loopback_port()
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(model),
        "--host",
        host,
        "--port",
        str(resolved_port),
        "--enable-sleep-mode",
        "--enable-lora",
        "--max-lora-rank",
        str(int(max_lora_rank)),
        "--max-loras",
        str(int(max_loras)),
        "--max-model-len",
        str(int(max_model_len)),
        "--gpu-memory-utilization",
        str(float(gpu_memory_utilization)),
        *[str(arg) for arg in extra_args],
    ]
    env_overrides = {
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1",
    }
    return cmd, env_overrides, f"http://{host}:{resolved_port}"


@dataclass(frozen=True)
class SleepWakeConfig:
    """Settings for :class:`SingleGpuSleepWakeCoordinator`."""

    vllm_base_url: str
    lora_name: str = "actuator-harness"
    lora_dir: Path = Path(".vllm_lora")
    sleep_level: int = 1
    max_staleness: int = 2
    http_timeout_s: float = 120.0


def _call_flexible(fn: Callable[..., Any], *candidate_args: Any) -> Any:
    """Invoke ``fn`` with as many positional arguments from ``candidate_args`` as it accepts."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*candidate_args)
    params = list(sig.parameters.values())
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return fn(*candidate_args)
    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return fn(*candidate_args[: len(positional)])


class SingleGpuSleepWakeCoordinator:
    """Coordinate 1-GPU rollout and training phases via vLLM HTTP sleep mode.

    Executes the deterministic cycle:
    ``wake_up() -> load_lora(name, path) -> rollout_fn() -> sleep(level=1) ->
    train_step_fn() -> save_lora() -> cuda_empty_cache()``.

    Level 1 preserves frozen base weights in host RAM while freeing GPU VRAM. When
    ``sleep_level >= 2`` is explicitly configured, ``wake_up()`` immediately calls
    ``POST /collective_rpc {"method": "reload_weights"}`` right after ``/wake_up`` so
    rollouts never sample from discarded/uninitialized base weights.

    Uses pure-stdlib ``urllib`` against a strictly loopback vLLM HTTP server and avoids
    importing ``torch`` unless PyTorch is already loaded in the process.
    """

    def __init__(
        self,
        config: SleepWakeConfig | str,
        *,
        lora_name: str = "actuator-harness",
        lora_dir: str | Path = ".vllm_lora",
        sleep_level: int = 1,
        max_staleness: int = 2,
        http_timeout_s: float = 120.0,
        http_post: Callable[[str, dict[str, Any] | None, float], tuple[int, str]] | None = None,
        http_get: Callable[[str, float], tuple[int, str]] | None = None,
    ) -> None:
        if isinstance(config, SleepWakeConfig):
            base_url = config.vllm_base_url
            lora_name = config.lora_name
            lora_dir = config.lora_dir
            sleep_level = config.sleep_level
            max_staleness = config.max_staleness
            http_timeout_s = config.http_timeout_s
        else:
            base_url = str(config)

        self.base_url = _assert_loopback_url(base_url)
        cleaned_name = str(lora_name).strip()
        if not cleaned_name:
            raise ValueError("lora_name must be a non-empty string")
        if sleep_level not in (1, 2):
            raise ValueError(f"sleep_level must be 1 or 2, got {sleep_level!r}")
        self.lora_name = cleaned_name
        self.lora_dir = Path(lora_dir).resolve()
        self.sleep_level = int(sleep_level)
        self.max_staleness = max(0, int(max_staleness))
        self.http_timeout_s = float(http_timeout_s)
        self.config = SleepWakeConfig(
            vllm_base_url=self.base_url,
            lora_name=self.lora_name,
            lora_dir=self.lora_dir,
            sleep_level=self.sleep_level,
            max_staleness=self.max_staleness,
            http_timeout_s=self.http_timeout_s,
        )
        self._http_post = http_post or self._default_post
        self._http_get = http_get or self._default_get

        self.version = 0
        self._sleeping = False
        self._last_sleep_level: int | None = None
        self._latest_lora_path: Path | None = None
        self._loaded_versions: list[int] = []
        self._loaded_lora_names: list[str] = []
        self._proc: subprocess.Popen[Any] | None = None

    @staticmethod
    def _default_post(
        url: str, payload: dict[str, Any] | None, timeout_s: float
    ) -> tuple[int, str]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else b""
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return int(resp.status), resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as err:
            body = err.read().decode("utf-8", errors="replace")
            return int(err.code), body

    @staticmethod
    def _default_get(url: str, timeout_s: float) -> tuple[int, str]:
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return int(resp.status), resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as err:
            body = err.read().decode("utf-8", errors="replace")
            return int(err.code), body

    def _post_ok(self, path: str, payload: dict[str, Any] | None = None) -> str:
        status, body = self._http_post(f"{self.base_url}{path}", payload, self.http_timeout_s)
        if status < 200 or status >= 300:
            raise RuntimeError(f"vLLM POST {path} failed with HTTP {status}: {body[:400]}")
        return body

    def health_check(self) -> bool:
        """Return True when the loopback vLLM server answers ``GET /health`` with 200."""
        try:
            status, _ = self._http_get(f"{self.base_url}/health", min(5.0, self.http_timeout_s))
            return status == 200
        except OSError:
            return False

    def is_sleeping(self) -> bool:
        """Query ``GET /is_sleeping`` when exposed, falling back to tracked state."""
        try:
            status, body = self._http_get(
                f"{self.base_url}/is_sleeping", min(5.0, self.http_timeout_s)
            )
            if status == 200 and body:
                data = json.loads(body)
                if isinstance(data, dict) and "is_sleeping" in data:
                    self._sleeping = bool(data["is_sleeping"])
        except (OSError, ValueError):
            pass
        return self._sleeping

    def wake_up(self) -> None:
        """Wake the loopback vLLM server so KV cache and weights are resident for rollouts.

        If configured with (or last slept at) ``sleep_level >= 2``, immediately reloads
        base weights via ``POST /collective_rpc {"method": "reload_weights"}`` before
        any LoRA adapter is loaded so rollouts never sample from discarded weights.
        """
        self._post_ok("/wake_up")
        last_lvl = self._last_sleep_level
        if self.config.sleep_level >= 2 or (last_lvl is not None and last_lvl >= 2):
            self._post_ok("/collective_rpc", {"method": "reload_weights"})
        self._sleeping = False

    def sleep(self, level: int | None = None) -> None:
        """Put the loopback vLLM server to sleep (default ``level=1`` offloads weights to CPU)."""
        lvl = self.sleep_level if level is None else int(level)
        if lvl not in (1, 2):
            raise ValueError(f"sleep level must be 1 or 2, got {lvl!r}")
        self._post_ok(f"/sleep?level={lvl}")
        self._last_sleep_level = lvl
        self._sleeping = True

    def load_lora(self, name: str, path: str | Path) -> None:
        """Register a versioned LoRA adapter directory on the awake vLLM server."""
        cleaned = str(name)
        abs_path = os.path.abspath(str(path))
        payload = {"lora_name": cleaned, "lora_path": abs_path, "load_inplace": False}
        status, body = self._http_post(
            f"{self.base_url}/v1/load_lora_adapter", payload, self.http_timeout_s
        )
        if status == 400 and (
            "already been loaded" in body.lower() or "already loaded" in body.lower()
        ):
            self.unload_lora(cleaned)
            status, body = self._http_post(
                f"{self.base_url}/v1/load_lora_adapter", payload, self.http_timeout_s
            )
        if status < 200 or status >= 300:
            raise RuntimeError(
                f"vLLM POST /v1/load_lora_adapter failed with HTTP {status}: {body[:400]}"
            )
        if cleaned not in self._loaded_lora_names:
            self._loaded_lora_names.append(cleaned)

    def unload_lora(self, name: str) -> None:
        """Unload a stale LoRA adapter from the awake vLLM server (best effort)."""
        try:
            self._http_post(
                f"{self.base_url}/v1/unload_lora_adapter",
                {"lora_name": str(name)},
                self.http_timeout_s,
            )
        except OSError:
            logger.debug("Ignoring transport error while unloading stale LoRA %s", name)

    def unload_all_loras(self) -> None:
        """Best-effort unload of every LoRA version registered by this coordinator."""
        names = list(
            dict.fromkeys(
                [
                    *self._loaded_lora_names,
                    *(f"{self.lora_name}-v{ver}" for ver in self._loaded_versions),
                ]
            )
        )
        self._loaded_lora_names.clear()
        self._loaded_versions.clear()
        for name in names:
            with contextlib.suppress(Exception):
                self.unload_lora(name)

    @staticmethod
    def cuda_empty_cache() -> None:
        """Run GC and empty the CUDA caching allocator when ``torch`` is already loaded."""
        gc.collect()
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            return
        cuda = getattr(torch_mod, "cuda", None)
        if cuda is not None and cuda.is_available():
            cuda.synchronize()
            cuda.empty_cache()

    def _prune_stale_loras(self, active_version: int) -> None:
        cutoff = active_version - (self.max_staleness + 1)
        remaining: list[int] = []
        for ver in self._loaded_versions:
            if ver <= cutoff:
                stale_name = f"{self.lora_name}-v{ver}"
                self.unload_lora(stale_name)
                if stale_name in self._loaded_lora_names:
                    self._loaded_lora_names.remove(stale_name)
                if ver > 1:
                    stale_dir = self.lora_dir / f"{self.lora_name}-v{ver - 1}"
                    shutil.rmtree(stale_dir, ignore_errors=True)
            else:
                remaining.append(ver)
        self._loaded_versions = remaining

    def run_cycle(
        self,
        *,
        rollout_fn: Callable[..., Any],
        train_step_fn: Callable[..., Any],
        save_lora_fn: Callable[..., Any],
        initial_lora_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run one complete 1-GPU rollout + sleep + train + save + cache-clear cycle."""
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        self.wake_up()
        timings["wake_s"] = time.perf_counter() - t0

        lora_to_load = self._latest_lora_path
        if lora_to_load is None and initial_lora_path is not None:
            lora_to_load = Path(initial_lora_path)

        active_lora_name: str | None = None
        t0 = time.perf_counter()
        if lora_to_load is not None:
            active_lora_name = f"{self.lora_name}-v{self.version}"
            self.load_lora(active_lora_name, lora_to_load)
            if self.version not in self._loaded_versions:
                self._loaded_versions.append(self.version)
            self._prune_stale_loras(self.version)
        timings["load_lora_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        try:
            rollout_result = _call_flexible(rollout_fn, active_lora_name)
        finally:
            timings["rollout_s"] = time.perf_counter() - t0
            t_sleep = time.perf_counter()
            self.sleep(level=self.sleep_level)
            timings["sleep_s"] = time.perf_counter() - t_sleep

        try:
            t0 = time.perf_counter()
            train_result = _call_flexible(train_step_fn, rollout_result)
            timings["train_s"] = time.perf_counter() - t0

            next_version = self.version + 1
            next_lora_name = f"{self.lora_name}-v{next_version}"
            next_lora_dir = self.lora_dir / next_lora_name
            next_lora_dir.parent.mkdir(parents=True, exist_ok=True)

            t0 = time.perf_counter()
            saved = _call_flexible(save_lora_fn, next_lora_dir)
            timings["save_lora_s"] = time.perf_counter() - t0

            self.version = next_version
            self._latest_lora_path = Path(saved).resolve() if saved else next_lora_dir
        finally:
            t0 = time.perf_counter()
            self.cuda_empty_cache()
            timings["empty_cache_s"] = time.perf_counter() - t0

        return {
            "version": self.version,
            "active_lora_name": active_lora_name,
            "next_lora_name": f"{self.lora_name}-v{self.version}",
            "next_lora_path": str(self._latest_lora_path),
            "rollout_result": rollout_result,
            "train_result": train_result,
            "timings": {k: round(v, 4) for k, v in timings.items()},
        }

    def start_server(
        self,
        model: str,
        *,
        max_model_len: int = 16384,
        max_lora_rank: int = 32,
        max_loras: int = 4,
        gpu_memory_utilization: float = 0.85,
        ready_timeout_s: float = 240.0,
        extra_args: Sequence[str] = (),
    ) -> str:
        """Spawn a loopback sleep-mode vLLM server and wait until ``/health`` returns 200."""
        if self._proc is not None and self._proc.poll() is None:
            return self.base_url
        parsed = urllib.parse.urlparse(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 0
        cmd, env_overrides, url = build_sleep_mode_vllm_command(
            model,
            host=host,
            port=port,
            max_model_len=max_model_len,
            max_lora_rank=max_lora_rank,
            max_loras=max_loras,
            gpu_memory_utilization=gpu_memory_utilization,
            extra_args=extra_args,
        )
        self.base_url = _assert_loopback_url(url)
        env = dict(os.environ)
        env.update(env_overrides)
        self._proc = subprocess.Popen(cmd, env=env)

        deadline = time.monotonic() + float(ready_timeout_s)
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"Sleep-mode vLLM server exited early with code {self._proc.returncode}"
                )
            if self.health_check():
                return self.base_url
            time.sleep(0.5)
        self.stop_server()
        raise TimeoutError(
            f"Timed out after {ready_timeout_s:.0f}s waiting for loopback vLLM at {self.base_url}"
        )

    def stop_server(self, timeout_s: float = 15.0) -> None:
        """Terminate any managed loopback vLLM subprocess cleanly."""
        proc = self._proc
        self._proc = None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
