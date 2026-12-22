"""Internal model-inspection, fused-KL eligibility, A-GEM, and replay helpers for ``actuator.control.preserve``."""

from __future__ import annotations

import contextlib
import inspect
import logging
import math
import random
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

logger = logging.getLogger(__name__)

_LOGIT_SCALE_ATTRS = ("logit_scale", "output_multiplier", "lm_head_multiplier", "logits_scaling")
# 32M logits per tile (128 MiB in float32) avoids materializing whole-batch (tokens, vocab) matrices.
_KL_TILE_ELEMENTS = 1 << 25


@contextlib.contextmanager
def _eval_mode(module: Any, *, walks: Any = None):
    if (
        walks is not None
        and hasattr(walks, "of")
        and getattr(walks, "model", None) in (None, module)
    ):
        all_modules = walks.of(module).modules
    elif hasattr(module, "modules"):
        all_modules = module.modules()
    else:
        all_modules = (module,)
    flipped = [m for m in all_modules if getattr(m, "training", False) is True]
    for m in flipped:
        m.training = False
    try:
        yield
    finally:
        for m in flipped:
            m.training = True


def _unwrap_model(model: Any, accelerator: Any = None) -> Any:
    if accelerator is not None and hasattr(accelerator, "unwrap_model"):
        return accelerator.unwrap_model(model)
    return getattr(model, "module", model)


def _causal_model(model: Any) -> Any:
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _output_head(target: Any) -> Any:
    head = getattr(target, "lm_head", None)
    if head is not None:
        return head
    getter = getattr(target, "get_output_embeddings", None)
    return getter() if callable(getter) else None


def _softcap_of(target: Any) -> float:
    config = getattr(target, "config", None)
    if config is None:
        return 0.0
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    cap = getattr(text, "final_logit_softcapping", None)
    return float(cap) if isinstance(cap, (int, float)) and cap > 0 else 0.0


def _has_non_unit_logit_scale(target: Any) -> bool:
    config = getattr(target, "config", None)
    if config is None:
        return False
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    return any(
        not isinstance(val := getattr(text, attr, None), bool)
        and isinstance(val, (int, float))
        and float(val) != 1.0
        for attr in _LOGIT_SCALE_ATTRS
    )


def _uses_fused_sft_loss(trainer: Any) -> bool:
    """Whether ``trainer.compute_loss`` runs TRL's fused LM head (no differentiable logits)."""
    try:
        from trl import SFTTrainer
    except ImportError:
        return False
    if not isinstance(trainer, SFTTrainer):
        return False
    if getattr(type(trainer), "compute_loss", None) is SFTTrainer.compute_loss:
        return True
    return getattr(trainer, "_actuator_lean_step", None) is not None


def _fused_head_model(model: Any, accelerator: Any = None) -> Any | None:
    """Return the causal LM whose forward TRL's ``add_fused_lm_head`` patched, else ``None``."""
    unwrapped = _unwrap_model(model, accelerator)
    base = unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
    forward = getattr(base, "forward", None)
    code = getattr(getattr(forward, "__func__", forward), "__code__", None)
    if code is None:
        return None
    named = code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
    return base if "fused_lm_head" in named else None


def _logit_transform(config: Any) -> tuple[float, float | None]:
    """Return ``(scale, softcap)`` applied by a model's forward to ``lm_head`` outputs."""
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    scale = next(
        (
            v
            for k in ("logit_scale", "output_multiplier", "lm_head_multiplier")
            if (v := getattr(text, k, None)) is not None
        ),
        None,
    )
    if scale is None:
        scaling = getattr(text, "logits_scaling", None)
        if scaling is not None:
            scale = scaling if getattr(text, "model_type", None) == "hyperclovax" else 1 / scaling
    return (1.0 if scale is None else float(scale)), getattr(text, "final_logit_softcapping", None)


def _backbone_of(lm: Any) -> Any:
    config = lm.config
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    backbone_attr = "base_model"
    if text is not config:
        import transformers
        from packaging.version import Version

        if Version(transformers.__version__) < Version("5.0.0"):
            backbone_attr = "model"
    return getattr(lm, backbone_attr)


def _head_of(lm: Any) -> tuple[Any, Any, float, float | None]:
    """Return ``(weight, bias, scale, softcap)`` gathered across FSDP2 when sharded."""
    head = lm.get_output_embeddings()
    weight = head.weight
    bias = head.bias
    with contextlib.suppress(ImportError):
        from torch.distributed.tensor import DTensor

        if isinstance(weight, DTensor):
            weight = weight.full_tensor()
            bias = bias.full_tensor() if bias is not None else None
    scale, softcap = _logit_transform(lm.config)
    return weight, bias, scale, softcap


def _project(hidden: Any, head: tuple[Any, Any, float, float | None]) -> Any:
    import torch
    import torch.nn.functional as F

    weight, bias, scale, softcap = head
    logits = F.linear(hidden.to(weight.device), weight, bias)
    if scale != 1.0:
        logits = logits * scale
    if softcap:
        logits = softcap * torch.tanh(logits / softcap)
    return logits


def _caught_forward(backbone: Any, run: Any, *, grad: bool) -> tuple[Any, Any, tuple, dict]:
    """Capture ``(result, hidden_states, args, kwargs)`` from the first forward of ``backbone``."""
    import torch

    caught: list[Any] = []

    def catch(_module: Any, args: Any, kwargs: Any, output: Any) -> None:
        if not caught and (torch.is_grad_enabled() or not grad):
            hidden = getattr(output, "last_hidden_state", None)
            caught.append((hidden if hidden is not None else output[0], args, kwargs))

    handle = backbone.register_forward_hook(catch, with_kwargs=True)
    try:
        result = run()
    finally:
        handle.remove()
    if not caught:
        kind = "differentiable policy" if grad else "reference"
        raise RuntimeError(
            (
                f"PreservationAnchor found no {kind} forward in this training step; cannot "
                "compute the KL penalty."
            )
        )
    hidden, args, kwargs = caught[0]
    return result, hidden, tuple(args), dict(kwargs)


def _takes_logits_to_keep(lm: Any) -> bool:
    with contextlib.suppress(TypeError, ValueError):
        return "logits_to_keep" in inspect.signature(type(lm).forward).parameters
    return False


def can_use_fused_kl(trainer: Any, anchor: Any, *, ref_model: Any = None) -> bool:
    """Whether ``trainer`` can evaluate ``anchor`` through the chunked Triton fused CE+KL path."""
    if not (
        bool(getattr(trainer, "_actuator_fused_loss_active", False))
        and _uses_fused_sft_loss(trainer)
    ):
        return False
    if not anchor.config.fused or anchor.config.project_conflicts:
        return False
    args = getattr(trainer, "args", None)
    if (
        getattr(args, "loss_type", "nll") != "nll"
        or float(getattr(args, "label_smoothing_factor", 0.0) or 0.0) > 0.0
        or getattr(trainer, "compute_loss_func", None) is not None
        or getattr(trainer, "label_smoother", None) is not None
        or int(getattr(trainer, "num_virtual_tokens", 0) or 0) > 0
    ):
        return False
    model = getattr(trainer, "model", None)
    if model is None:
        return False

    accelerator = getattr(trainer, "accelerator", None)
    resolved_ref = ref_model if ref_model is not None else getattr(trainer, "ref_model", None)
    unwrapped = _unwrap_model(model, accelerator)
    pol_causal = _causal_model(unwrapped)
    pol_head = _output_head(pol_causal)
    pol_w = getattr(pol_head, "weight", None)
    if (
        pol_w is not None and bool(getattr(pol_w, "requires_grad", False))
    ) or _has_non_unit_logit_scale(pol_causal):
        return False
    if resolved_ref is None:
        return hasattr(unwrapped, "disable_adapter")

    ref_causal = _causal_model(_unwrap_model(resolved_ref, accelerator))
    ref_head = _output_head(ref_causal) if hasattr(ref_causal, "base_model") else None
    ref_w = getattr(ref_head, "weight", None) if ref_head is not None else None
    if (
        pol_head is None
        or ref_head is None
        or pol_w is None
        or ref_w is None
        or getattr(ref_head, "bias", None) is not None
    ):
        return False
    if (
        bool(getattr(trainer, "is_fsdp_enabled", False))
        or hasattr(ref_w, "full_tensor")
        or hasattr(resolved_ref, "unshard")
        or hasattr(ref_causal, "unshard")
        or pol_w.dim() != 2
        or ref_w.dim() != 2
        or pol_w.size(0) != ref_w.size(0)
        or pol_w.device != ref_w.device
        or _has_non_unit_logit_scale(ref_causal)
    ):
        return False
    return _softcap_of(pol_causal) == _softcap_of(ref_causal)


@contextlib.contextmanager
def _restore_logits_forward(target: Any):
    """Temporarily restore an unpatched causal LM ``forward`` for eager KL fallback."""
    inst_fwd = vars(target).get("forward") if hasattr(target, "__dict__") else None
    fn = getattr(inst_fwd, "__func__", None)
    if getattr(fn, "__name__", None) not in ("_chunked_ce_forward", "_actuator_fused_ce_forward"):
        yield False
        return
    original = getattr(fn, "_actuator_original_forward", None)
    if original is None and fn is not None:
        try:
            original = inspect.getclosurevars(fn).nonlocals.get("original_forward")
        except (AttributeError, TypeError, ValueError) as exc:
            logger.debug("Closure lookup for original_forward failed: %s", exc)
            original = None
    if original is not None:
        target.forward = original
    else:
        delattr(target, "forward")
    try:
        yield True
    finally:
        target.forward = inst_fwd


def _record_sft_tokens(trainer: Any, inputs: Mapping[str, Any]) -> None:
    walks = getattr(trainer, "_actuator_lean_step", None)
    if walks is not None and hasattr(trainer, "_actuator_token_count"):
        walks.pending.append([("num_tokens", trainer._actuator_token_count(inputs))])
        return
    metrics_by_mode = getattr(trainer, "_metrics", None)
    if not isinstance(metrics_by_mode, Mapping) or "train" not in metrics_by_mode:
        return
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is not None and "attention_mask" in inputs:
        num_tokens = accelerator.gather_for_metrics(inputs["attention_mask"].sum()).sum().item()
        trainer._total_train_tokens = getattr(trainer, "_total_train_tokens", 0) + (
            num_tokens // getattr(trainer, "_tp_size", 1)
        )
    elif accelerator is not None and "position_ids" in inputs:
        import torch

        ids = inputs["position_ids"]
        num_tokens = (
            accelerator.gather_for_metrics(
                torch.full((), ids.numel(), dtype=torch.int64, device=ids.device)
            )
            .sum()
            .item()
        )
        trainer._total_train_tokens = getattr(trainer, "_total_train_tokens", 0) + (
            num_tokens // getattr(trainer, "_tp_size", 1)
        )
    metrics_by_mode["train"]["num_tokens"] = [getattr(trainer, "_total_train_tokens", 0)]


def _record_fused_kl_sft_metrics(trainer: Any, inputs: Mapping[str, Any], outputs: Any) -> None:
    import torch

    stats = getattr(outputs, "_actuator_fused_kl_stats", None)
    walks = getattr(trainer, "_actuator_lean_step", None)
    accelerator = getattr(trainer, "accelerator", None)
    if (
        stats is not None
        and walks is not None
        and accelerator is not None
        and hasattr(trainer, "_actuator_token_count")
    ):
        correct, entropy_sum, counted = stats
        gather = accelerator.gather_for_metrics
        with torch.no_grad():
            num_valid = gather(counted.detach()).sum()
            ent = gather(entropy_sum.detach()).sum()
            corr = gather(correct.detach()).sum()
            found: list[tuple[str, Any]] = [
                ("entropy", torch.where(num_valid > 0, ent / num_valid, 0.0)),
                ("mean_token_accuracy", torch.where(num_valid > 0, corr / num_valid, 0.0)),
                ("num_tokens", trainer._actuator_token_count(inputs)),
            ]
            if (
                getattr(trainer, "aux_loss_enabled", False)
                and getattr(outputs, "aux_loss", None) is not None
            ):
                found.append(("aux_loss", gather(outputs.aux_loss.detach()).mean()))
        walks.pending.append(found)
        return

    _record_sft_tokens(trainer, inputs)
    metrics_by_mode = getattr(trainer, "_metrics", None)
    if stats is None or not isinstance(metrics_by_mode, Mapping) or "train" not in metrics_by_mode:
        return
    correct, entropy_sum, counted = stats
    train_metrics = metrics_by_mode["train"]
    with torch.no_grad():
        if accelerator is not None:
            num_valid = accelerator.gather_for_metrics(counted.detach()).sum().item()
            ent_val = accelerator.gather_for_metrics(entropy_sum.detach()).sum().item()
            corr_val = accelerator.gather_for_metrics(correct.detach()).sum().item()
        else:
            num_valid = counted.detach().item()
            ent_val = entropy_sum.detach().item()
            corr_val = correct.detach().item()
    if num_valid > 0:
        train_metrics.setdefault("entropy", []).append(float(ent_val / num_valid))
        train_metrics.setdefault("mean_token_accuracy", []).append(float(corr_val / num_valid))
    if (
        getattr(trainer, "aux_loss_enabled", False)
        and getattr(outputs, "aux_loss", None) is not None
    ):
        aux_t = outputs.aux_loss.detach()
        aux_val = (
            accelerator.gather_for_metrics(aux_t).mean().item()
            if accelerator is not None
            else aux_t.mean().item()
        )
        train_metrics.setdefault("aux_loss", []).append(float(aux_val))


def project_conflicting_gradients(
    task_grads: Sequence[Any], retain_grads: Sequence[Any], *, eps: float = 1e-30
) -> tuple[list[Any], bool]:
    """Project ``task_grads`` orthogonal to ``retain_grads`` when ``dot < 0`` (A-GEM)."""
    if len(task_grads) != len(retain_grads):
        raise ValueError(
            (
                f"task_grads and retain_grads must have equal length, got {len(task_grads)} "
                f"and {len(retain_grads)}"
            )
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
    """Compute task & retain gradients, project conflicts (A-GEM), and write ``g_proj + g_ret``."""
    import torch

    params_list = [p for p in params if getattr(p, "requires_grad", False)]
    task_req = bool(getattr(task_loss, "requires_grad", False))
    ret_req = bool(getattr(retain_loss, "requires_grad", False))
    if not params_list or (not task_req and not ret_req):
        return False

    saved_grads: list[Any] = (
        [p.grad for p in params_list] if accumulate else [None] * len(params_list)
    )
    try:
        for p in params_list:
            p.grad = None
        if task_req:
            task_loss.backward(retain_graph=True if ret_req else retain_graph)
            task_grads: tuple[Any, ...] = tuple(
                p.grad.detach().clone() if p.grad is not None else None for p in params_list
            )
            if not any(g is not None for g in task_grads):
                raise RuntimeError(
                    "A-GEM backward pass produced no gradients for any trainable parameter."
                )
        else:
            task_grads = (None,) * len(params_list)

        for p in params_list:
            p.grad = None
        if ret_req:
            retain_loss.backward(retain_graph=retain_graph)
            retain_grads: tuple[Any, ...] = tuple(
                p.grad.detach().clone() if p.grad is not None else None for p in params_list
            )
        else:
            retain_grads = (None,) * len(params_list)

        proj_task_grads, conflicted = project_conflicting_gradients(
            task_grads, retain_grads, eps=eps
        )
        with torch.no_grad():
            for param, prev, gp, gr in zip(
                params_list, saved_grads, proj_task_grads, retain_grads, strict=True
            ):
                if gp is None and gr is None:
                    param.grad = prev
                    continue
                if gp is not None and gr is not None:
                    combined = gp.detach().to(
                        device=param.device, dtype=param.dtype
                    ) + gr.detach().to(device=param.device, dtype=param.dtype)
                else:
                    src = gp if gp is not None else gr
                    combined = src.detach().to(device=param.device, dtype=param.dtype)
                if prev is not None:
                    prev.add_(combined)
                    param.grad = prev
                else:
                    param.grad = combined.clone()
    except Exception:
        for param, prev in zip(params_list, saved_grads, strict=True):
            param.grad = prev
        raise
    return conflicted


def mix_replay_dataset(
    train_ds: Any, replay_ds: Any, ratio: float, *, seed: int = 42, shuffle: bool = True
) -> Any:
    """Mix ``replay_ds`` into ``train_ds`` so replay rows form ~``ratio`` of total rows."""
    if not math.isfinite(ratio) or not (0.0 <= ratio < 1.0):
        raise ValueError(f"ratio must be in [0, 1), got {ratio}")
    if ratio == 0.0 or replay_ds is None or len(replay_ds) == 0 or len(train_ds) == 0:
        return train_ds

    n_replay = max(1, round(len(train_ds) * ratio / (1.0 - ratio)))
    rng = random.Random(seed)
    pool = list(range(len(replay_ds)))
    indices = []
    while len(indices) < n_replay:
        chunk = list(pool)
        rng.shuffle(chunk)
        indices.extend(chunk[: n_replay - len(indices)])

    if hasattr(train_ds, "select") and hasattr(replay_ds, "select"):
        from datasets import concatenate_datasets

        mixed = concatenate_datasets([train_ds, replay_ds.select(indices)])
        return mixed.shuffle(seed=seed) if shuffle else mixed
    if not isinstance(train_ds, Sequence) or not isinstance(replay_ds, Sequence):
        raise TypeError("train_ds and replay_ds must be Sequences or Hugging Face Datasets")
    combined = list(train_ds) + [replay_ds[i] for i in indices]
    if shuffle:
        rng.shuffle(combined)
    return combined
