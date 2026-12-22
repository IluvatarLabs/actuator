"""SKALD annealed teacher tilting and SDPO advantage-gate trainer hooks.

Apache-2.0 pure-PyTorch implementation with lazy ``torch`` and ``trl`` imports
(zero heavy ML imports at module load time) and zero overhead when disabled.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

__all__ = [
    "apply_skald_annealed_tilt",
    "make_skald_sdft_trainer_cls",
    "make_skald_sdpo_trainer_cls",
]


def apply_skald_annealed_tilt(
    student_logp: torch.Tensor,
    teacher_logp: torch.Tensor,
    *,
    tilt_init: float,
    global_step: int,
    max_steps: int,
) -> tuple[torch.Tensor, float]:
    """Annealed exponential teacher tilt ``log_softmax(log_p + gamma(t) * log_q.detach())``."""
    import torch.nn.functional as F

    gamma0 = float(tilt_init)
    if gamma0 <= 0.0:
        return teacher_logp, 0.0
    progress = max(0.0, min(1.0, float(max(0, int(global_step))) / float(max(1, int(max_steps)))))
    gamma = gamma0 * max(0.0, 1.0 - progress)
    if gamma <= 0.0:
        return teacher_logp, 0.0
    tilted = F.log_softmax(teacher_logp.float() + gamma * student_logp.detach().float(), dim=-1)
    return tilted.to(dtype=teacher_logp.dtype), float(gamma)


def _record_metrics(trainer: Any, mode: str, metrics: Mapping[str, float]) -> None:
    sink = getattr(trainer, "_metrics", None)
    if not isinstance(sink, dict):
        return
    bucket = sink.setdefault(mode, defaultdict(list))
    for key, val in metrics.items():
        fval = float(val)
        if math.isfinite(fval):
            bucket[key].append(fval)


def _global_masked_mean(trainer: Any, x: torch.Tensor, mask: torch.Tensor) -> float:
    import torch

    totals = trainer.accelerator.reduce(
        torch.stack([(x * mask).sum().float(), mask.sum().float()]), reduction="sum"
    )
    return float((totals[0] / totals[1].clamp(min=1.0)).item())


def _normalize_topk(
    student_logp: torch.Tensor, teacher_logp: torch.Tensor, add_tail: bool, loss_utils: Any
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch

    if add_tail:
        return loss_utils.add_tail_bucket(student_logp), loss_utils.add_tail_bucket(teacher_logp)
    return (
        student_logp - torch.logsumexp(student_logp, dim=-1, keepdim=True),
        teacher_logp - torch.logsumexp(teacher_logp, dim=-1, keepdim=True),
    )


def _tilt_and_finalize(
    trainer: Any,
    mode: str,
    s_logp: torch.Tensor,
    t_logp: torch.Tensor,
    mask: torch.Tensor,
    inputs: Mapping[str, Any],
    student_tok_fn: Callable[[], torch.Tensor],
    loss_utils: Any,
) -> torch.Tensor:
    args = trainer.args
    state = getattr(trainer, "state", None)
    t_logp, gamma = apply_skald_annealed_tilt(
        s_logp,
        t_logp,
        tilt_init=float(getattr(trainer, "_skald_tilt_init", 0.0)),
        global_step=int(getattr(state, "global_step", 0) or 0),
        max_steps=int(getattr(state, "max_steps", 0) or getattr(args, "max_steps", 0) or 1),
    )
    per_token_loss = loss_utils.compute_divergence(s_logp, t_logp, args.distillation_alpha)
    if args.distillation_is_clip is not None:
        old_logps = inputs.get("old_per_token_logps")
        if old_logps is not None:
            per_token_loss = loss_utils.apply_importance_sampling_clipping(
                per_token_loss, student_tok_fn(), old_logps, args.distillation_is_clip
            )
    loss = ((per_token_loss * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).mean()
    trainer._log_self_distillation_metric(mode, _global_masked_mean(trainer, per_token_loss, mask))
    _record_metrics(trainer, mode, {"skald/tilt_gamma": gamma})
    return loss


def _self_distillation_skald_loss(
    trainer: Any,
    model: Any,
    inputs: Mapping[str, Any],
    distillation_logits: Any,
    *,
    loss_utils: Any,
) -> torch.Tensor:
    """SKALD annealed-tilt self-distillation loss for ``SDFTTrainer`` and ``SDPOTrainer``."""
    import torch
    import torch.nn.functional as F
    from trl.trainer.utils import selective_log_softmax

    args = trainer.args
    mode_name = args.distillation_mode
    if mode_name == "sampled_token":
        raise ValueError(
            "skald_tilt_init > 0.0 is unsupported with distillation_mode='sampled_token' "
            "(tilting requires token distribution logits); set distillation_mode to 'topk_logits' "
            "or 'full_logits', or set skald_tilt_init=0.0."
        )
    if mode_name == "topk_logits":
        if args.distillation_topk is None:
            raise ValueError(
                "`distillation_mode='topk_logits'` requires `distillation_topk` to be set."
            )
        s_logits = distillation_logits.student_logits
        t_logits = distillation_logits.teacher_logits
        topk_s, topk_idx = torch.topk(s_logits, k=args.distillation_topk, dim=-1)
        s_logp = topk_s - torch.logsumexp(s_logits, dim=-1, keepdim=True)
        t_logp = torch.gather(t_logits, dim=-1, index=topk_idx) - torch.logsumexp(
            t_logits, dim=-1, keepdim=True
        )
        s_logp, t_logp = _normalize_topk(s_logp, t_logp, args.distillation_add_tail, loss_utils)
    elif mode_name == "full_logits":
        s_logp = F.log_softmax(distillation_logits.student_logits, dim=-1)
        t_logp = F.log_softmax(distillation_logits.teacher_logits, dim=-1)
    else:
        raise ValueError(
            (
                "distillation_mode must be 'sampled_token', 'full_logits', or 'topk_logits', "
                f"got {mode_name!r}"
            )
        )

    return _tilt_and_finalize(
        trainer,
        "train" if model.training else "eval",
        s_logp,
        t_logp,
        distillation_logits.loss_mask,
        inputs,
        lambda: selective_log_softmax(
            distillation_logits.student_logits, distillation_logits.completion_ids
        ),
        loss_utils,
    )


def _server_distillation_skald_loss(
    trainer: Any, model: Any, inputs: Mapping[str, Any], *, loss_utils: Any, is_sdpo: bool
) -> torch.Tensor:
    """Server-teacher SKALD annealed-tilt path for ``SDFTTrainer`` and ``SDPOTrainer``."""
    import torch
    from trl.trainer.utils import selective_log_softmax

    args = trainer.args
    if args.distillation_mode == "sampled_token":
        raise ValueError(
            "skald_tilt_init > 0.0 is unsupported with distillation_mode='sampled_token'; "
            "set distillation_mode to 'topk_logits' or 'full_logits', or set skald_tilt_init=0.0."
        )
    if trainer.state.global_step != trainer._last_loaded_step:
        trainer.vllm_generation.sync_weights()
        trainer.accelerator.wait_for_everyone()
        trainer._last_loaded_step = trainer.state.global_step

    completion_ids = inputs["completion_ids"]
    completion_mask = inputs["completion_mask"]
    logits_to_keep = completion_ids.size(1)
    if is_sdpo:
        sd_mask = inputs.get("self_distillation_mask")
        loss_mask = completion_mask if sd_mask is None else completion_mask * sd_mask.unsqueeze(1)
    else:
        loss_mask = completion_mask
        if trainer.num_loss_tokens_to_skip > 0:
            pos = torch.arange(completion_mask.size(1), device=completion_mask.device).unsqueeze(0)
            loss_mask = completion_mask * (pos >= trainer.num_loss_tokens_to_skip).long()

    student_logits = trainer._forward_logits(
        model=model,
        input_ids=torch.cat([inputs["prompt_ids"], completion_ids], dim=1),
        attention_mask=torch.cat([inputs["prompt_mask"], completion_mask], dim=1),
        logits_to_keep=logits_to_keep,
    )
    mode = "train" if model.training else "eval"
    teacher = trainer._get_teacher_token_logprobs_from_server(inputs, logits_to_keep)
    required = loss_mask.bool()
    student_tok = selective_log_softmax(student_logits, completion_ids)
    teacher_tok = teacher["actual_logprobs"]
    if (required & ~torch.isfinite(teacher_tok)).any():
        raise ValueError("Teacher server returned no logprob for a required completion token.")
    teacher_tok = torch.where(required, teacher_tok, torch.zeros_like(teacher_tok))
    trainer._metrics[mode]["self_distillation/server_logprob_abs_diff"].append(
        _global_masked_mean(trainer, (student_tok.detach() - teacher_tok).abs(), loss_mask)
    )

    keep = required.unsqueeze(-1)
    s_topk = torch.where(
        keep,
        torch.gather(
            torch.log_softmax(student_logits, dim=-1), dim=-1, index=teacher["topk_token_ids"]
        ),
        0.0,
    )
    t_topk = torch.where(keep, teacher["topk_logprobs"], torch.zeros_like(teacher["topk_logprobs"]))
    s_topk, t_topk = _normalize_topk(s_topk, t_topk, args.distillation_add_tail, loss_utils)
    return _tilt_and_finalize(
        trainer, mode, s_topk, t_topk, loss_mask, inputs, lambda: student_tok, loss_utils
    )


def make_skald_sdft_trainer_cls(base_cls: Any) -> type:
    """Build a lightweight ``SDFTTrainer`` subclass adding SKALD annealed teacher tilt."""

    class SKALDSDFTTrainer(base_cls):
        def __init__(self, *args: Any, skald_tilt_init: float = 0.0, **kwargs: Any) -> None:
            self._skald_tilt_init = max(0.0, float(skald_tilt_init))
            super().__init__(*args, **kwargs)

        def _compute_self_distillation_loss(
            self, model: Any, inputs: Any, distillation_logits: Any
        ) -> Any:
            if self._skald_tilt_init <= 0.0:
                return super()._compute_self_distillation_loss(model, inputs, distillation_logits)
            from trl.experimental.sdft import loss_utils

            return _self_distillation_skald_loss(
                self, model, inputs, distillation_logits, loss_utils=loss_utils
            )

        def _compute_server_distillation_loss(self, model: Any, inputs: Any) -> Any:
            if self._skald_tilt_init <= 0.0:
                return super()._compute_server_distillation_loss(model, inputs)
            from trl.experimental.sdft import loss_utils

            return _server_distillation_skald_loss(
                self, model, inputs, loss_utils=loss_utils, is_sdpo=False
            )

    SKALDSDFTTrainer.__name__ = f"SKALD{base_cls.__name__}"
    return SKALDSDFTTrainer


def make_skald_sdpo_trainer_cls(base_cls: Any) -> type:
    """Build a lightweight ``SDPOTrainer`` subclass adding SKALD tilt and advantage gating."""

    class SKALDSDPOTrainer(base_cls):
        def __init__(
            self,
            *args: Any,
            skald_tilt_init: float = 0.0,
            skald_advantage_gate: bool = False,
            **kwargs: Any,
        ) -> None:
            self._skald_tilt_init = max(0.0, float(skald_tilt_init))
            self._skald_advantage_gate = bool(skald_advantage_gate)
            super().__init__(*args, **kwargs)

        def _prepare_training_batch(self, inputs: Any) -> Any:
            batch = super()._prepare_training_batch(inputs)
            if not self._skald_advantage_gate:
                return batch
            advantages = batch.get("advantages")
            sd_mask = batch.get("self_distillation_mask")
            if advantages is None or sd_mask is None:
                return batch
            mode = "train" if self.model.training else "eval"
            num_gen = int(self.num_generations if mode == "train" else self.num_generations_eval)
            local_bs = int(advantages.shape[0])
            all_adv = self.accelerator.gather(advantages)
            if num_gen > 1 and all_adv.numel() % num_gen == 0:
                prompt_pos = (all_adv.view(-1, num_gen).max(dim=1).values > 0.0).repeat_interleave(
                    num_gen
                )
            else:
                prompt_pos = all_adv > 0.0
            start = int(self.accelerator.process_index) * local_bs
            batch["self_distillation_mask"] = sd_mask * prompt_pos[start : start + local_bs].to(
                device=sd_mask.device, dtype=sd_mask.dtype
            )
            _record_metrics(
                self,
                mode,
                {"skald/advantage_gate_active_frac": float(prompt_pos.float().mean().item())},
            )
            return batch

        def _compute_self_distillation_loss(
            self, model: Any, inputs: Any, distillation_logits: Any
        ) -> Any:
            if self._skald_tilt_init <= 0.0:
                return super()._compute_self_distillation_loss(model, inputs, distillation_logits)
            from trl.experimental.sdpo import loss_utils

            return _self_distillation_skald_loss(
                self, model, inputs, distillation_logits, loss_utils=loss_utils
            )

        def _compute_server_distillation_loss(self, model: Any, inputs: Any) -> Any:
            if self._skald_tilt_init <= 0.0:
                return super()._compute_server_distillation_loss(model, inputs)
            from trl.experimental.sdpo import loss_utils

            return _server_distillation_skald_loss(
                self, model, inputs, loss_utils=loss_utils, is_sdpo=True
            )

    SKALDSDPOTrainer.__name__ = f"SKALD{base_cls.__name__}"
    return SKALDSDPOTrainer
