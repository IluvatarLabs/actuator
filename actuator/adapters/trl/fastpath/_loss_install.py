"""Put the Triton loss behind TRL's fused LM head for SFT and DPO, where both give the same loss."""

from __future__ import annotations

import contextlib
import inspect
import types
import weakref
from collections.abc import Iterable, Iterator
from typing import Any

import torch

from actuator.adapters.trl.fastpath import loss
from actuator.adapters.trl.fastpath._patch import base_of, inactive
from actuator.adapters.trl.fastpath.chunked_lm_head import _text_config, logit_scale_and_softcap
from actuator.errors import ActuatorDefect

_DONE = "TRL's fused LM head runs"
_DPO_DONE = "TRL's fused DPO LM head runs"
_POLICY_ONLY = ("past_key_values", "output_hidden_states", "output_attentions")


@contextlib.contextmanager
def _eval_mode(modules: Iterable[Any]) -> Iterator[None]:
    training = [m for m in modules if m.training]
    for module in training:
        module.training = False
    try:
        yield
    finally:
        for module in training:
            module.training = True


def _reference(trainer: Any, model: Any, args: Any, kwargs: Any) -> tuple[torch.Tensor, Any]:
    """Hidden states and head weight of the reference: another model, or this one's base."""
    kwargs = {k: v for k, v in kwargs.items() if k not in _POLICY_ONLY}
    kwargs.update(use_cache=False, output_router_logits=False, return_dict=True)
    unwrap = trainer.accelerator.unwrap_model
    other = getattr(trainer, "_actuator_preserve_ref_model", None)
    if other is None:
        other = getattr(trainer, "ref_model", None)
    if other is not None:
        ref = base_of(unwrap(other))
        modules = ref.modules()
        adapters = contextlib.nullcontext()
    else:
        ref = model
        live = getattr(trainer, "_actuator_live_model", None) or trainer.model
        peft_model = unwrap(live)
        walks = getattr(trainer, "_actuator_lean_step", None)
        modules = model.modules() if walks is None else walks.of(live).modules
        disable = type(peft_model).disable_adapter if walks is None else walks.without_adapters
        adapters = disable(peft_model)
    with adapters, _eval_mode(modules), torch.no_grad():
        hidden = ref.base_model(*args, **kwargs).last_hidden_state
    return hidden, loss.output_head(ref).weight


class _FusedForward:
    """The forward of one model whose loss the kernels compute."""

    def __init__(
        self, target: Any, *, compact: bool = False, ref_only: bool = False, trainer: Any = None
    ) -> None:
        self.previous = vars(target)["forward"]
        self.softcap = logit_scale_and_softcap(target)[1] or 0.0
        self.text_config = _text_config(target)
        self.compact = compact
        self.ref_only = ref_only
        self.trainer = trainer

    def install(self, target: Any) -> None:
        fused = self

        def forward(self: Any, *args: Any, **kwargs: Any) -> Any:
            fused_lm_head = kwargs.get("fused_lm_head", False)
            labels = kwargs.get("labels")
            shift_labels = kwargs.get("shift_labels")
            unlabeled = labels is None and shift_labels is None
            scored = kwargs.get("support_ids") is not None or kwargs.get("score_ids") is not None
            evaluates = not (fused.ref_only or self.training)
            if not fused_lm_head or evaluates or unlabeled or scored:
                return fused.previous(*args, **kwargs)
            num_items = kwargs.pop("num_items_in_batch", None)
            aux_coef = kwargs.pop("router_aux_loss_coef", None)
            for key in ("fused_lm_head", "labels", "shift_labels", "support_ids", "score_ids"):
                kwargs.pop(key, None)
            kwargs["use_cache"] = False
            if getattr(fused.text_config, "output_router_logits", False):
                kwargs.setdefault("output_router_logits", True)
            out = self.base_model(*args, **kwargs)
            taken = (labels, shift_labels, num_items)
            if fused.anchors(self):
                return fused.with_kl(self, out, args, kwargs, *taken)
            return fused.cross_entropy(self, out, kwargs, aux_coef, *taken)

        forward.__signature__ = inspect.signature(self.previous.__func__)
        target.forward = types.MethodType(forward, target)

    def anchors(self, model: Any) -> bool:
        """Whether this step also measures the KL from the reference."""
        trainer = self.trainer() if self.trainer is not None else None
        if trainer is None or not getattr(trainer, "_actuator_fused_kl_active", False):
            return False
        anchor = getattr(trainer, "_actuator_preserve_anchor", None)
        planned = getattr(trainer, "_actuator_fused_kl_context", None) is not None
        learns = model.training and torch.is_grad_enabled()
        frozen = not loss.output_head(model).weight.requires_grad
        return planned and learns and frozen and anchor is not None and anchor.config.fused

    def with_kl(
        self,
        model: Any,
        out: Any,
        args: Any,
        kwargs: Any,
        labels: Any,
        shift_labels: Any,
        num_items: Any,
    ) -> Any:
        from trl.trainer.utils import FusedCausalLMOutput

        trainer = self.trainer()
        anchor = trainer._actuator_preserve_anchor
        step, kl_items = trainer._actuator_fused_kl_context
        hidden = out.last_hidden_state
        ref_hidden, ref_weight = _reference(trainer, model, args, kwargs)
        if ref_hidden.shape != hidden.shape:
            raise ActuatorDefect(
                "fused preservation KL received mismatched hidden-state shapes: "
                f"policy {tuple(hidden.shape)} vs reference {tuple(ref_hidden.shape)}"
            )
        head = loss.output_head(model).weight
        weight = loss.whole(head)
        attention = kwargs.get("attention_mask")
        config = anchor.config
        total, sums, counted, kl_counted = loss.loss_with_kl(
            hidden.to(weight.device),
            ref_hidden.to(weight.device),
            (weight, weight if ref_weight is head else ref_weight.to(weight.device)),
            *(None if x is None else x.to(weight.device) for x in (labels, shift_labels)),
            None if attention is None else attention.to(weight.device),
            kl_items if num_items is None else num_items,
            loss.KLTerm(anchor.kl_coef, config.temperature, config.direction, self.softcap),
            kl_ignore_index=config.ignore_index,
        )
        anchor.record_fused_kl(sums[3], kl_counted, step=step, kl_coef=anchor.kl_coef)
        aux = None
        if kwargs.get("output_router_logits"):
            aux = loss._moe_aux_loss(out, self.text_config, attention, 0.0, total)[1]
        result = FusedCausalLMOutput(loss=total, aux_loss=aux)
        result._actuator_fused_kl_stats = (sums[2], sums[1], counted)
        return result

    def cross_entropy(
        self,
        model: Any,
        out: Any,
        kwargs: Any,
        router_aux_loss_coef: Any,
        labels: Any,
        shift_labels: Any,
        num_items: Any,
    ) -> Any:
        from trl.trainer.utils import FusedCausalLMOutput

        weight = loss.whole(loss.output_head(model).weight)
        hidden = out.last_hidden_state.to(weight.device)
        targets = (labels if shift_labels is None else shift_labels).to(weight.device)
        if shift_labels is None:
            hidden = hidden[:, :-1]
            targets = targets[:, 1:]
        mask = targets != -100
        rows = hidden.reshape(-1, hidden.size(-1))
        wanted = targets.reshape(-1).contiguous()
        kept = loss.kept_rows(wanted, None, -100) if self.compact else None
        if kept is not None:
            rows = rows.index_select(0, kept)
            wanted = wanted[kept]
        if self.compact and (self.ref_only or not torch.is_grad_enabled()):
            rows = rows.to(loss.compute_dtype(rows))
            values = (loss.fused_token_nll(rows, weight, wanted, softcap=self.softcap),)
        else:
            learns = torch.is_grad_enabled() and rows.requires_grad
            values = loss.FusedTokenLoss.apply(
                rows, weight, wanted, self.softcap, learns, self.compact
            )
        values = [None if v is None else loss.spread(v, kept, mask.shape) for v in values]
        nll, entropy, top1, mean_logits = values + [None] * (4 - len(values))
        total = nll.sum() / loss._divisor(mask, num_items)
        aux = None
        if kwargs.get("output_router_logits"):
            attention = kwargs.get("attention_mask")
            total, aux = loss._moe_aux_loss(
                out, self.text_config, attention, router_aux_loss_coef, total
            )
        return FusedCausalLMOutput(
            loss=total,
            log_probs=-nll,
            entropy=entropy,
            mean_logits=mean_logits,
            is_top1=top1,
            label_mask=mask,
            aux_loss=aux,
        )


def _problem(target: Any, args: Any, done: str, unpatched: str) -> str | None:
    """Why the kernels cannot take over ``target``'s fused forward, or ``None``."""
    from actuator.adapters.trl.fastpath.attention import _AUTOCAST

    problem = loss._head_problem(target, done)
    if problem is not None:
        return problem
    if not loss._has_fused_forward(target):
        return unpatched
    autocast = _AUTOCAST.get(args.mixed_precision)
    if autocast == "float16":
        return f"float16 mixed precision conflicts with fused_loss gradient rounding; {done}"
    weight = loss.output_head(target).weight
    dtype = getattr(torch, autocast) if autocast is not None else weight.dtype
    softcap = logit_scale_and_softcap(target)[1] or 0.0
    problem = loss.kernel_problem(dtype, weight.size(0), weight.device, softcap=softcap)
    return problem and f"the loss kernel did not run here ({problem}); {done}"


def _needs_logits(trainer: Any) -> str | None:
    """Why this SFT trainer's own loss reads something the kernels do not give."""
    from trl import SFTTrainer

    args = trainer.args
    own = type(trainer).compute_loss is not SFTTrainer.compute_loss
    if own and getattr(trainer, "_actuator_lean_step", None) is None:
        return f"{type(trainer).__name__} defines its own compute_loss"
    if args.loss_type != "nll":
        return f"fused_loss requires loss_type='nll', got {args.loss_type!r}"
    if args.use_liger_kernel:
        return "use_liger_kernel is active on this SFT trainer"
    if trainer.compute_loss_func is not None:
        return "custom compute_loss_func reads full model logits"
    if trainer.label_smoother is not None:
        return "label_smoother reads full model logits"
    if args.label_smoothing_factor > 0:
        return "label_smoothing_factor > 0 requires full logits"
    return None


def install(trainer: Any) -> dict[str, Any]:
    """Install the kernels' cross-entropy on an SFT or DPO trainer whose loss they can compute."""
    from trl import DPOTrainer, SFTTrainer

    if isinstance(trainer, DPOTrainer):
        if trainer.use_weighting:
            return inactive(
                f"WPO weighting requires log_sum_sq_probs from TRL's fused head; {_DPO_DONE}"
            )
        models = [m for m in (trainer.model, trainer.ref_model) if m is not None]
        targets = [loss.causal_lm(trainer, m) for m in models]
        unpatched = f"TRL's fused LM head forward is not installed on the DPO model; {_DPO_DONE}"
        for target in targets:
            problem = _problem(target, trainer.args, _DPO_DONE, unpatched)
            if problem is not None:
                return inactive(problem)
        for i, target in enumerate(targets):
            _FusedForward(target, compact=True, ref_only=i > 0).install(target)
        softcap = logit_scale_and_softcap(targets[0])[1]
        return {"active": True, "modules": len(targets), "why_not": None, "softcap": softcap}
    if not isinstance(trainer, SFTTrainer):
        return inactive(
            f"fused_loss covers SFT and DPO, and {type(trainer).__name__} trains another method"
        )
    target = base_of(trainer.model)
    unpatched = "TRL's fused LM head forward is not installed on the model"
    problem = _needs_logits(trainer) or _problem(target, trainer.args, _DONE, unpatched)
    if problem is not None:
        return inactive(problem)
    _FusedForward(target, trainer=weakref.ref(trainer)).install(target)
    trainer._actuator_fused_loss_active = True
    anchor = getattr(trainer, "_actuator_preserve_anchor", None)
    if anchor is not None:
        from actuator.control.preserve import can_use_fused_kl

        ref_model = getattr(trainer, "_actuator_preserve_ref_model", None)
        trainer._actuator_fused_kl_active = can_use_fused_kl(trainer, anchor, ref_model=ref_model)
    softcap = logit_scale_and_softcap(target)[1]
    return {"active": True, "modules": 1, "why_not": None, "softcap": softcap}
