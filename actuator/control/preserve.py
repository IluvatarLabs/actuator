"""Capability preservation: adapter-toggled KL anchor, A-GEM projection, and replay mixing."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
import random
import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from actuator.control.safety import Stateful, _unwrap_model
from actuator.recipes.schema.control import PreservationAnchorConfig as PreservationAnchorConfig

__all__ = [
    "PreservationAnchor",
    "PreservationAnchorConfig",
    "apply_agem_step",
    "can_use_fused_kl",
    "mix_replay_dataset",
    "project_conflicting_gradients",
]

_REF_KEYS = (
    "input_ids",
    "attention_mask",
    "position_ids",
    "inputs_embeds",
    "token_type_ids",
    "cu_seq_lens_q",
    "cu_seq_lens_k",
    "max_length_q",
    "max_length_k",
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
)


@contextlib.contextmanager
def _eval_mode(module: Any):
    flipped = [m for m in module.modules() if m.training is True]
    for m in flipped:
        m.training = False
    try:
        yield
    finally:
        for m in flipped:
            m.training = True


def _head_info(model: Any) -> Any:
    from actuator.adapters.trl.fastpath.chunked_lm_head import resolve_lm_head_and_softcap

    info = resolve_lm_head_and_softcap(model)
    weight = getattr(info.lm_head, "weight", None)
    if not hasattr(weight, "full_tensor"):
        return info
    bias = getattr(info.lm_head, "bias", None)
    gathered = (weight.full_tensor(), bias.full_tensor() if bias is not None else None)
    return dataclasses.replace(info, lm_head=gathered, is_plain_linear=False)


def _hidden(out: Any) -> Any:
    states = getattr(out, "last_hidden_state", None)
    return states if states is not None else out[0]


def _uses_fused_sft(tr: Any) -> bool:
    if "trl" not in sys.modules:
        return False
    from trl import SFTTrainer

    return isinstance(tr, SFTTrainer) and (
        type(tr).compute_loss is SFTTrainer.compute_loss
        or getattr(tr, "_actuator_lean_step", None) is not None
    )


def can_use_fused_kl(trainer: Any, anchor: Any, *, ref_model: Any = None) -> bool:
    """Can the fused SFT head also score the reference, so one chunked pass yields CE and KL?"""
    args = getattr(trainer, "args", None)
    model = getattr(trainer, "model", None)
    if (
        model is None
        or not getattr(trainer, "_actuator_fused_loss_active", False)
        or not anchor.config.fused
        or anchor.config.project_conflicts
        or not _uses_fused_sft(trainer)
        or getattr(args, "loss_type", "nll") != "nll"
        or getattr(args, "label_smoothing_factor", 0.0)
        or getattr(trainer, "compute_loss_func", None) is not None
        or getattr(trainer, "label_smoother", None) is not None
        or getattr(trainer, "num_virtual_tokens", 0)
    ):
        return False
    accelerator = getattr(trainer, "accelerator", None)
    unwrapped = _unwrap_model(model, accelerator)
    policy = _head_info(unwrapped)
    weight = getattr(policy.lm_head, "weight", None)
    if getattr(weight, "requires_grad", False) or policy.logit_scale != 1.0:
        return False
    if ref_model is None:
        ref_model = getattr(trainer, "ref_model", None)
    if ref_model is None:
        return hasattr(unwrapped, "disable_adapter")
    ref = _head_info(_unwrap_model(ref_model, accelerator))
    ref_weight = getattr(ref.lm_head, "weight", None)
    sharded = getattr(trainer, "is_fsdp_enabled", False) or any(
        hasattr(m, "unshard") for m in (ref_model, ref.unwrapped)
    )
    if sharded or weight is None or ref_weight is None or ref.lm_head.bias is not None:
        return False
    return (
        hasattr(ref.unwrapped, "base_model")
        and weight.dim() == ref_weight.dim() == 2
        and weight.size(0) == ref_weight.size(0)
        and weight.device == ref_weight.device
        and ref.logit_scale == 1.0
        and (policy.softcap or 0.0) == (ref.softcap or 0.0)
    )


def _record_fused_metrics(tr: Any, inputs: Mapping[str, Any], out: Any) -> None:
    """Log the entropy, token accuracy, and auxiliary loss TRL's own ``compute_loss`` would have."""
    stats = getattr(out, "_actuator_fused_kl_stats", None)
    if stats is None:
        return
    import torch

    accelerator = getattr(tr, "accelerator", None)
    gather = accelerator.gather_for_metrics if accelerator is not None else torch.Tensor.clone
    with torch.no_grad():
        correct, entropy, tokens = (gather(t.detach()).sum() for t in stats)
        values = {
            "entropy": torch.where(tokens > 0, entropy / tokens, 0.0),
            "mean_token_accuracy": torch.where(tokens > 0, correct / tokens, 0.0),
        }
        if getattr(tr, "aux_loss_enabled", False) and out.aux_loss is not None:
            values["aux_loss"] = gather(out.aux_loss.detach()).mean()
        lean = getattr(tr, "_actuator_lean_step", None)
        if lean is not None and hasattr(tr, "_actuator_token_count"):
            lean.pending.append([*values.items(), ("num_tokens", tr._actuator_token_count(inputs))])
            return
        metrics = getattr(tr, "_metrics", None) or {}
        if "train" in metrics and float(tokens) > 0:
            for name, value in values.items():
                metrics["train"].setdefault(name, []).append(float(value))


def project_conflicting_gradients(
    task_grads: Sequence[Any], retain_grads: Sequence[Any], *, eps: float = 1e-30
) -> tuple[list[Any], bool]:
    """Project ``task_grads`` orthogonal to ``retain_grads`` when ``dot < 0`` (A-GEM)."""
    if len(task_grads) != len(retain_grads):
        raise ValueError(
            f"task_grads and retain_grads must have equal length, got {len(task_grads)} "
            f"and {len(retain_grads)}"
        )
    if not task_grads:
        return [], False
    import torch

    dot_acc = ret_acc = None
    for gt, gr in zip(task_grads, retain_grads, strict=True):
        if gr is None:
            continue
        gr_f = gr.detach().float()
        r_sq = (gr_f * gr_f).sum()
        ret_acc = r_sq if ret_acc is None else (ret_acc + r_sq.to(ret_acc.device))
        if gt is not None:
            d_val = (gt.detach().float().to(gr_f.device) * gr_f).sum()
            dot_acc = d_val if dot_acc is None else (dot_acc + d_val.to(dot_acc.device))
    if dot_acc is None or ret_acc is None:
        return list(task_grads), False
    dot_val, ret_norm_sq = torch.stack([dot_acc, ret_acc.to(dot_acc.device)]).tolist()
    if (
        not (math.isfinite(dot_val) and math.isfinite(ret_norm_sq))
        or ret_norm_sq <= eps
        or dot_val >= 0.0
    ):
        return list(task_grads), False
    coeff = dot_val / max(ret_norm_sq, eps)
    projected: list[Any] = []
    with torch.no_grad():
        for gt, gr in zip(task_grads, retain_grads, strict=True):
            if gt is None and gr is None:
                projected.append(None)
            elif gr is None:
                projected.append(gt)
            elif gt is None:
                projected.append((-coeff * gr.detach().float()).to(dtype=gr.dtype))
            else:
                gt_f = gt.detach().float()
                projected.append(
                    (gt_f - coeff * gr.detach().float().to(device=gt_f.device)).to(dtype=gt.dtype)
                )
    return projected, True


def apply_agem_step(
    task_loss: Any,
    retain_loss: Any,
    params: Iterable[Any],
    *,
    retain_graph: bool = False,
    accumulate: bool = True,
    eps: float = 1e-30,
) -> bool:
    """Backward both losses, dropping the part of the task gradient that opposes the retain one.

    Adds the result to the gradients already accumulated and returns whether the two conflicted.
    """
    import torch

    params_list = [p for p in params if getattr(p, "requires_grad", False)]
    task_req = bool(getattr(task_loss, "requires_grad", False))
    ret_req = bool(getattr(retain_loss, "requires_grad", False))
    if not params_list or (not task_req and not ret_req):
        return False
    held = [p.grad for p in params_list] if accumulate else [None] * len(params_list)

    def gradients(loss: Any, required: bool, keep: bool) -> list[Any]:
        for p in params_list:
            p.grad = None
        if required:
            loss.backward(retain_graph=keep)
        return [p.grad.detach().clone() if p.grad is not None else None for p in params_list]

    try:
        task = gradients(task_loss, task_req, ret_req or retain_graph)
        if task_req and all(g is None for g in task):
            raise RuntimeError("A-GEM backward produced no gradients.")
        retain = gradients(retain_loss, ret_req, retain_graph)
        projected, conflict = project_conflicting_gradients(task, retain, eps=eps)
        with torch.no_grad():
            for p, prev, gp, gr in zip(params_list, held, projected, retain, strict=True):
                total = gp.detach().to(p.device, p.dtype) if gp is not None else None
                if gr is not None:
                    r_cast = gr.detach().to(p.device, p.dtype)
                    total = r_cast if total is None else total + r_cast
                if total is None:
                    p.grad = prev
                else:
                    p.grad = total.clone() if prev is None else prev.add_(total)
    except Exception:
        for p, prev in zip(params_list, held, strict=True):
            p.grad = prev
        raise
    return conflict


def mix_replay_dataset(
    train_ds: Any, replay_ds: Any, ratio: float, *, seed: int = 42, shuffle: bool = True
) -> Any:
    """Add replay rows (repeating them if needed) until they make up ``ratio`` of the dataset."""
    if not math.isfinite(ratio) or not (0.0 <= ratio < 1.0):
        raise ValueError(f"ratio must be in [0, 1), got {ratio}")
    if ratio == 0.0 or not replay_ds or not train_ds:
        return train_ds
    wanted = max(1, round(len(train_ds) * ratio / (1.0 - ratio)))
    rng = random.Random(seed)
    order: list[int] = []
    while len(order) < wanted:
        again = list(range(len(replay_ds)))
        rng.shuffle(again)
        order += again
    order = order[:wanted]
    if hasattr(train_ds, "select") and hasattr(replay_ds, "select"):
        from datasets import concatenate_datasets

        mixed = concatenate_datasets([train_ds, replay_ds.select(order)])
        return mixed.shuffle(seed=seed) if shuffle else mixed
    if not isinstance(train_ds, Sequence) or not isinstance(replay_ds, Sequence):
        raise TypeError("train_ds and replay_ds must be Sequences or Hugging Face Datasets")
    rows = [*train_ds, *(replay_ds[i] for i in order)]
    if shuffle:
        rng.shuffle(rows)
    return rows


class PreservationAnchor(Stateful):
    """Adds ``kl_coef * KL(reference, policy)`` to a trainer's loss and tracks the per-step KL.

    The reference is the policy with its adapter disabled, or ``ref_model`` where one is given.
    """

    _STATE = ("kl_coef", "last_kl", "last_step", "steps_applied", "agem_conflicts", "agem_steps")
    _STATE += ("step_kl_sum", "step_token_count")
    _NAN_FIELDS = ("last_kl",)

    def __init__(self, config: PreservationAnchorConfig | None = None) -> None:
        self.config = config or PreservationAnchorConfig()
        self.kl_coef = float(self.config.kl_coef)
        self.last_kl = math.nan
        self.last_penalty = 0.0
        self.last_step: int | None = None
        self.steps_applied = self.agem_conflicts = self.agem_steps = 0
        self.step_kl_sum: Any = 0.0
        self.step_token_count: Any = 0
        # (model, task loss, KL term, trainer divides by accumulation, accumulation steps)
        self._pending_agem: tuple[Any, Any, Any, bool, int] | None = None

    def state_dict(self) -> dict[str, Any]:
        kl = float(self.step_kl_sum)
        state = {**super().state_dict(), "step_token_count": int(self.step_token_count)}
        penalty = self.kl_coef * self.last_kl if math.isfinite(self.last_kl) else self.last_penalty
        return {**state, "step_kl_sum": kl if math.isfinite(kl) else 0.0, "last_penalty": penalty}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        super().load_state_dict(state)
        self.kl_coef = float(self.kl_coef)
        self.last_penalty = float(state.get("last_penalty", 0.0))
        if state.get("step_kl_sum") is None:
            self.step_kl_sum = 0.0
            self.step_token_count = 0

    @property
    def has_pending_step_kl(self) -> bool:
        return hasattr(self.step_kl_sum, "detach") or bool(self.step_token_count)

    def record_microbatch_kl(self, kl_sum: float, token_count: int) -> None:
        count = int(token_count)
        if count > 0 and math.isfinite(kl_sum):
            self.step_kl_sum = self.step_kl_sum + float(kl_sum)
            self.step_token_count = self.step_token_count + count

    def should_apply(self, step: int) -> bool:
        return self.kl_coef > 0.0 and step % self.config.every_n_steps == 0

    def record_fused_kl(self, kl_sum: Any, token_count: Any, *, step: int, kl_coef: float) -> None:
        """Add one micro-batch's summed KL. Tensors stay on their device until the step ends."""
        if step != self.last_step or not self.config.step_mean:
            self.step_kl_sum = 0.0
            self.step_token_count = 0
        self.step_kl_sum = self.step_kl_sum + kl_sum.detach().reshape(())
        self.step_token_count = self.step_token_count + token_count
        self.last_step = step
        self.steps_applied += 1

    def consume_step_kl(self, all_reduce: bool = True) -> float:
        """Token-weighted mean KL of the finished step over every rank; resets the step totals."""
        kl_sum = self.step_kl_sum
        tokens = self.step_token_count
        has_tensor = hasattr(kl_sum, "detach") or hasattr(tokens, "detach")
        if has_tensor or (all_reduce and "torch" in sys.modules):
            import torch
            import torch.distributed as dist

            if (
                all_reduce
                and dist.is_available()
                and dist.is_initialized()
                and dist.get_world_size() > 1
            ):
                on_cuda = (
                    torch.cuda.is_available() and "gloo" not in str(dist.get_backend()).lower()
                )
                device = torch.device("cuda", torch.cuda.current_device()) if on_cuda else "cpu"
                totals = torch.zeros(2, dtype=torch.float64, device=device)
                totals[0] = kl_sum
                totals[1] = tokens
                dist.all_reduce(totals)
                kl_sum, tokens = totals.tolist()
        mean = float(kl_sum) / float(tokens) if float(tokens) > 0 else math.nan
        self.last_kl = mean if math.isfinite(mean) else math.nan
        self.last_penalty = (
            float(self.kl_coef * self.last_kl) if math.isfinite(self.last_kl) else 0.0
        )
        self.step_kl_sum = 0.0
        self.step_token_count = 0
        return self.last_kl

    def _compute_kl_parts(
        self,
        policy: Any,
        ref: Any,
        inputs: Mapping[str, Any],
        policy_head: Any = None,
        ref_head: Any = None,
    ) -> tuple[Any, int]:
        """Mean KL over the tokens the loss counts, and how many there are.

        ``policy`` and ``ref`` are hidden states when heads are given, logits otherwise.
        """
        from actuator.adapters.trl.fastpath.chunked_lm_head import chunked_kl_jsd

        labels = inputs.get("labels")
        shift_labels = inputs.get("shift_labels")
        attention = inputs.get("attention_mask")
        ignore = self.config.ignore_index
        mask = None
        if shift_labels is not None:
            mask = shift_labels != ignore
            if attention is not None and attention.shape == mask.shape:
                mask = mask & attention.bool()
        elif labels is not None or attention is not None:
            policy = policy[..., :-1, :]
            ref = ref[..., :-1, :]
            masks = [labels[..., 1:] != ignore] if labels is not None else []
            if attention is not None and (labels is None or attention.ndim == labels.ndim):
                masks.append(attention[..., 1:].bool())
            mask = functools.reduce(lambda a, b: a & b, masks)
        if mask is None:
            tokens = math.prod(policy.shape[:-1])
        else:
            if mask.shape != policy.shape[:-1] or ref.shape[:-1] != policy.shape[:-1]:
                raise RuntimeError(f"PreservationAnchor mask {mask.shape} != {policy.shape}.")
            mask = mask.to(policy.device)
            tokens = int(mask.sum())
        if tokens == 0:
            return policy.sum().float() * 0.0, 0
        mean = chunked_kl_jsd(
            policy,
            ref.to(policy.device),
            student_head=policy_head,
            teacher_head=ref_head,
            mask=mask,
            mode=f"{self.config.direction}_kl",
            temperature=self.config.temperature,
        )
        return mean, tokens

    def compute_kl(
        self,
        policy_logits: Any,
        ref_logits: Any,
        *,
        labels: Any = None,
        shift_labels: Any = None,
        attention_mask: Any = None,
    ) -> Any:
        """Compute masked next-token KL in float32 (forward=KL(ref||pol), reverse=KL(pol||ref))."""
        inputs = {"labels": labels, "shift_labels": shift_labels, "attention_mask": attention_mask}
        mean, tokens = self._compute_kl_parts(policy_logits, ref_logits, inputs)
        if tokens > 0:
            val = float(mean.detach().item())
            if self.config.step_mean:
                self.record_microbatch_kl(val * tokens, tokens)
            else:
                self.step_kl_sum = val * tokens
                self.step_token_count = tokens
            self.last_kl = val
        else:
            if not self.config.step_mean:
                self.step_kl_sum = 0.0
                self.step_token_count = 0
            self.last_kl = math.nan
        return mean

    def penalty(
        self,
        model: Any,
        inputs: Mapping[str, Any],
        policy_logits: Any,
        *,
        step: int = 0,
        ref_model: Any = None,
        accelerator: Any = None,
        divisor: Any = None,
        head: Any = None,
        backbone_call: tuple[tuple[Any, ...], dict[str, Any]] | None = None,
    ) -> Any:
        """The weighted KL term: from hidden states through ``head``, or from ``policy_logits``."""
        if not self.should_apply(step):
            self.last_penalty = 0.0
            return None
        import torch

        reference = ref_model if ref_model is not None else model
        if ref_model is not None:
            adapter_off: Any = contextlib.nullcontext()
        else:
            peft_model = _unwrap_model(model, accelerator)
            if not hasattr(peft_model, "disable_adapter"):
                raise ValueError("PreservationAnchor requires disable_adapter() or ref_model=")
            adapter_off = peft_model.disable_adapter()
        ref_head = head
        with adapter_off, _eval_mode(reference), torch.no_grad():
            if head is not None and backbone_call is not None:
                if ref_model is not None:
                    ref_head = _head_info(_unwrap_model(ref_model, accelerator))
                args, kw = backbone_call
                kw = {k: v for k, v in kw.items() if k != "output_router_logits"}
                ref = _hidden(ref_head.backbone(*args, **{**kw, "use_cache": False}))
            else:
                forward = {k: inputs[k] for k in _REF_KEYS if inputs.get(k) is not None}
                ref = reference(**forward, use_cache=False).logits
        mean, tokens = self._compute_kl_parts(policy_logits, ref, inputs, head, ref_head)
        self.record_fused_kl(mean * tokens, tokens, step=step, kl_coef=self.kl_coef)
        if divisor is not None:
            divisor = divisor.to(mean.device) if hasattr(divisor, "to") else divisor
            mean = mean * tokens / max(divisor, 1)
        return mean * self.kl_coef

    def _fused_loss(self, tr: Any, model: Any, inputs: Mapping[str, Any], step: int, items: Any):
        """One forward through the fused head, which adds the KL term to its cross-entropy."""
        aux_on = getattr(tr, "aux_loss_enabled", False)
        call = {**inputs, "use_cache": False}
        if aux_on:
            call["output_router_logits"] = True
        context = {"_actuator_live_model": model, "_actuator_fused_kl_context": (step, items)}
        previous = {name: getattr(tr, name, None) for name in context}
        vars(tr).update(context)
        try:
            out = model(**call, fused_lm_head=True)
        finally:
            vars(tr).update(previous)
        loss = out.loss
        if tr.args.average_tokens_across_devices and items is not None:
            loss = loss * (tr.accelerator.num_processes // max(1, tr.get_tp_size()))
        aux_weight = float(getattr(tr, "router_aux_loss_coef", 0.0) or 0.0)
        if aux_on and aux_weight and out.aux_loss is not None:
            steps = tr.current_gradient_accumulation_steps if items is not None else 1
            loss = loss + aux_weight * out.aux_loss.to(loss.device) / max(1, steps)
        _record_fused_metrics(tr, inputs, out)
        return loss

    def _loss_with_policy(self, run: Any, info: Any, return_outputs: bool) -> Any:
        """The trainer's own ``(loss, outputs)`` plus what the KL needs from that same forward."""
        import torch

        if info.backbone is None or info.lm_head is None:
            loss, outputs = run(return_outputs=True)
            return loss, outputs, {"policy_logits": getattr(outputs, "logits", None)}
        caught: list[dict[str, Any]] = []

        def capture(_module: Any, a: Any, kw: Any, out: Any) -> None:
            if not caught and torch.is_grad_enabled():
                call = (tuple(a), dict(kw))
                caught.append({"policy_logits": _hidden(out), "backbone_call": call, "head": info})

        hook = info.backbone.register_forward_hook(capture, with_kwargs=True)
        try:
            # TRL's fused-head trainers build the outputs in a forward of their own: only on request
            out = run(return_outputs=return_outputs)
        finally:
            hook.remove()
        loss, outputs = out if return_outputs else (out, None)
        return loss, outputs, caught[0] if caught else {"policy_logits": None}

    def wrap_compute_loss(self, trainer: Any, *, ref_model: Any = None) -> None:
        """Add this anchor to ``trainer.compute_loss`` (and A-GEM to its backward, when asked)."""
        args = getattr(trainer, "args", None)
        if getattr(args, "loss_type", "nll") == "dft" and _uses_fused_sft(trainer):
            raise ValueError("PreservationAnchor requires loss_type='nll' with TRL's fused head.")
        original = trainer.compute_loss
        trainer._actuator_preserve_anchor = self
        trainer._actuator_preserve_ref_model = ref_model
        trainer._actuator_fused_kl_active = can_use_fused_kl(trainer, self, ref_model=ref_model)

        @functools.wraps(original)
        def compute_loss(
            model: Any,
            inputs: Mapping[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            import torch

            self._pending_agem = None
            step = int(getattr(getattr(trainer, "state", None), "global_step", 0))
            items = num_items_in_batch
            run = functools.partial(original, model, inputs, num_items_in_batch=items)
            if not (model.training and torch.is_grad_enabled() and self.should_apply(step)):
                return run(return_outputs=return_outputs)
            has_labels = any(inputs.get(k) is not None for k in ("labels", "shift_labels"))
            if trainer._actuator_fused_kl_active and has_labels and not return_outputs:
                return self._fused_loss(trainer, model, inputs, step, items)
            accelerator = getattr(trainer, "accelerator", None)
            kept = {k: inputs.get(k) for k in ("labels", "shift_labels", "attention_mask")}
            info = _head_info(_unwrap_model(model, accelerator))
            loss, outputs, policy = self._loss_with_policy(run, info, return_outputs)
            if policy["policy_logits"] is None:
                raise RuntimeError("PreservationAnchor found no differentiable policy forward.")
            accumulation = int(getattr(trainer, "current_gradient_accumulation_steps", 1) or 1)
            takes_items = getattr(trainer, "model_accepts_loss_kwargs", False) and items is not None
            custom = getattr(trainer, "compute_loss_func", None) is not None
            trainer_divides = not takes_items and not custom
            per_token = "head" not in policy and not trainer_divides and items is not None
            resolved_ref = (
                ref_model if ref_model is not None else getattr(trainer, "ref_model", None)
            )
            term = self.penalty(
                model,
                {**inputs, **{k: v for k, v in kept.items() if v is not None}},
                step=step,
                ref_model=resolved_ref,
                accelerator=accelerator,
                divisor=items if per_token else None,
                **policy,
            )
            if not trainer_divides and not per_token:
                term = term / accumulation
            term = term.to(dtype=loss.dtype)
            if self.config.project_conflicts:
                self._pending_agem = (model, loss, term, trainer_divides, accumulation)
            loss = loss + term
            return (loss, outputs) if return_outputs else loss

        trainer.compute_loss = compute_loss
        if self.config.project_conflicts:
            self._wrap_backward(trainer)

    def backward_with_agem(
        self,
        model: Any,
        task_loss: Any,
        retain_loss: Any,
        *,
        accelerator: Any = None,
        trainer_divides: bool = False,
        grad_accum: int = 1,
        n_gpu: int = 1,
        retain_graph: bool = False,
    ) -> bool:
        """Run A-GEM projected backward pass for separable ``task_loss`` and ``retain_loss``."""
        from torch.nn.parallel import DistributedDataParallel

        kind = str(getattr(accelerator, "distributed_type", "")).upper()
        if isinstance(model, DistributedDataParallel) or any(
            name in kind for name in ("DEEPSPEED", "FSDP", "MULTI_")
        ):
            raise RuntimeError("A-GEM unsupported under distributed training.")
        scale = 1.0 / grad_accum if trainer_divides and grad_accum > 1 else 1.0
        losses = [part.mean() if n_gpu > 1 else part for part in (task_loss, retain_loss)]
        losses = [part * scale for part in losses]
        if getattr(accelerator, "scaler", None) is not None:
            losses = [accelerator.scaler.scale(part) for part in losses]
        params = [p for p in model.parameters() if p.requires_grad]
        conflicted = apply_agem_step(*losses, params, retain_graph=retain_graph)
        self.agem_steps += 1
        self.agem_conflicts += int(conflicted)
        return conflicted

    def _wrap_backward(self, trainer: Any) -> None:
        accelerator = trainer.accelerator
        original = accelerator.backward
        if getattr(original, "_actuator_agem_wrapped", False):
            return

        @functools.wraps(original)
        def backward(loss: Any, **kw: Any) -> Any:
            pending = self._pending_agem
            self._pending_agem = None
            if pending is None:
                return original(loss, **kw)
            model, task, retain, trainer_divides, accumulation = pending
            n_gpu = int(getattr(getattr(trainer, "args", None), "n_gpu", 1) or 1)
            self.backward_with_agem(
                model,
                task,
                retain,
                accelerator=accelerator,
                trainer_divides=trainer_divides,
                grad_accum=accumulation,
                n_gpu=n_gpu,
                retain_graph=bool(kw.get("retain_graph", False)),
            )

        backward._actuator_agem_wrapped = True
        accelerator.backward = backward
