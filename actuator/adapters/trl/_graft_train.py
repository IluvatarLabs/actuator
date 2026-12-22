"""GRAFT split-moment optimizer, routed backward, anchor loading, checkpointing, and checkers."""

from __future__ import annotations

import importlib.util
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer

from actuator.adapters.trl._graft_branches import (
    _iter_graft_wrappers,
    graft_branch_parameters,
    graft_mode,
)
from actuator.errors import ActuatorRefusal

GRAFT_CONFIG_FILE = "graft_config.json"
GRAFT_BRANCHES_FILE = "graft_branches.pt"
GRAFT_OPTIM_FILE = "split_moment_optimizer.pt"


def _refuse_builtin_anchor(spec: str) -> None:
    if spec.lower().startswith("builtin:"):
        raise ActuatorRefusal(
            f"Built-in anchor alias {spec!r} is prompt-only and cannot be used for GRAFT "
            "retain-only anchoring. Supply a labeled JSONL, JSON, Parquet, CSV, or Hugging Face "
            "dataset containing genuine assistant answers (`prompt` + `completion`/`response`/"
            "`answer`, or `messages` with an `assistant` turn).",
            code="missing_anchor_data",
            facts={"anchor_dataset": spec},
        )


class SplitMomentAdamW(Optimizer):
    """Exact published Split-Moment AdamW (Ward et al., arXiv:2610.17062).

    First moment ``m_t`` uses routed gradients (``p.grad``); second moment ``v_t`` uses
    unscaled pre-routing gradients (``getattr(p, "_graft_pre_grad", p.grad)``).
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not (0.0 <= betas[0] < 1.0) or not (0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid beta parameters: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        super().__init__(
            params,
            {
                "lr": float(lr),
                "betas": (float(betas[0]), float(betas[1])),
                "eps": float(eps),
                "weight_decay": float(weight_decay),
            },
        )

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none=set_to_none)
        for group in self.param_groups:
            for p in group["params"]:
                if hasattr(p, "_graft_pre_grad"):
                    if set_to_none:
                        p._graft_pre_grad = None
                    elif p._graft_pre_grad is not None:
                        p._graft_pre_grad.zero_()
                p._graft_pre_grad_scale = 1.0
                p._graft_pre_grad_consumed = False

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        raw_state = state_dict.get("state", {})
        raw_groups = state_dict.get("param_groups", [])
        saved_to_param: list[tuple[Any, nn.Parameter]] = []
        if len(raw_groups) == len(self.param_groups):
            for saved_grp, live_grp in zip(raw_groups, self.param_groups, strict=True):
                saved_ids = saved_grp.get("params", ())
                live_params = live_grp.get("params", ())
                if len(saved_ids) == len(live_params):
                    saved_to_param.extend(zip(saved_ids, live_params, strict=True))
        super().load_state_dict(state_dict)
        for saved_id, p in saved_to_param:
            saved_entry = raw_state.get(saved_id)
            live_entry = self.state.get(p)
            if isinstance(saved_entry, Mapping) and isinstance(live_entry, dict):
                for key in ("exp_avg", "exp_avg_sq"):
                    raw_val = saved_entry.get(key)
                    if isinstance(raw_val, torch.Tensor):
                        live_entry[key] = (
                            raw_val.detach().to(device=p.device, dtype=torch.float32).clone()
                        )
        for p, state in self.state.items():
            for key in ("exp_avg", "exp_avg_sq"):
                tensor = state.get(key)
                if isinstance(tensor, torch.Tensor) and tensor.dtype != torch.float32:
                    state[key] = tensor.to(device=p.device, dtype=torch.float32)

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, (beta1, beta2) = float(group["lr"]), group["betas"]
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])
            for p in group["params"]:
                routed_grad = p.grad
                pre_grad = getattr(p, "_graft_pre_grad", None)
                if routed_grad is None and pre_grad is None:
                    continue
                routed_f32 = (
                    torch.zeros_like(p, dtype=torch.float32)
                    if routed_grad is None
                    else routed_grad.detach().float()
                )
                if pre_grad is None:
                    pre_f32 = routed_f32
                else:
                    pre_f32 = pre_grad.detach().float()
                    pre_scale = float(getattr(p, "_graft_pre_grad_scale", 1.0))
                    if pre_scale != 1.0:
                        pre_f32 = pre_f32 * (1.0 / pre_scale)
                        p._graft_pre_grad_scale = 1.0
                p._graft_pre_grad_consumed = True
                if not torch.isfinite(routed_f32).all() or not torch.isfinite(pre_f32).all():
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                for key in ("exp_avg", "exp_avg_sq"):
                    if state[key].dtype != torch.float32:
                        state[key] = state[key].float()
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                state["step"] += 1
                step_num = int(state["step"])
                if weight_decay != 0.0:
                    p.mul_(1.0 - lr * weight_decay)
                exp_avg.mul_(beta1).add_(routed_f32, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(pre_f32, pre_f32, value=1.0 - beta2)
                step_size = lr / (1.0 - (beta1**step_num))
                denom = (exp_avg_sq.sqrt() / math.sqrt(1.0 - (beta2**step_num))).add_(eps)
                p.add_((exp_avg / denom).to(dtype=p.dtype), alpha=-step_size)
        return loss


def _as_param_list(model_or_params: nn.Module | Iterable[nn.Parameter]) -> list[nn.Parameter]:
    return (
        list(model_or_params.parameters())
        if isinstance(model_or_params, nn.Module)
        else list(model_or_params)
    )


def _unwrap_optimizer(optimizer: Any) -> Any:
    raw = optimizer
    while raw is not None and hasattr(raw, "optimizer"):
        raw = raw.optimizer
    return raw


def unscale_graft_pre_grads(
    model_or_params: nn.Module | Iterable[nn.Parameter],
    *,
    scaler: Any | None = None,
    optimizer: Any | None = None,
) -> bool:
    """Unscale ``_graft_pre_grad`` tensors consistently with ``GradScaler.unscale_``."""
    params = _as_param_list(model_or_params)
    found_nonfinite = False
    raw_opt = _unwrap_optimizer(optimizer)
    opt_state = (
        getattr(scaler, "_per_optimizer_states", {}).get(id(raw_opt))
        if scaler is not None and raw_opt is not None
        else None
    )
    found_inf_map = (
        opt_state.get("found_inf_per_device") if isinstance(opt_state, Mapping) else None
    )

    with torch.no_grad():
        for p in params:
            pre = getattr(p, "_graft_pre_grad", None)
            if pre is None:
                continue
            pre_scale = float(getattr(p, "_graft_pre_grad_scale", 1.0))
            if pre_scale != 1.0:
                pre.mul_(1.0 / pre_scale)
                p._graft_pre_grad_scale = 1.0
            if not torch.isfinite(pre).all():
                found_nonfinite = True
                if isinstance(found_inf_map, Mapping):
                    dev_flag = found_inf_map.get(pre.device)
                    if isinstance(dev_flag, torch.Tensor):
                        dev_flag.add_(1.0)
                    elif found_inf_map:
                        next(iter(found_inf_map.values())).add_(1.0)
    return found_nonfinite


def clip_graft_gradients(
    model_or_params: nn.Module | Iterable[nn.Parameter],
    max_grad_norm: float,
    norm_type: float = 2.0,
    *,
    accelerator: Any | None = None,
    optimizer: Any | None = None,
) -> torch.Tensor:
    """Unscale and clip ``.grad`` and ``_graft_pre_grad`` using the exact same global clip factor."""
    params = _as_param_list(model_or_params)
    if accelerator is not None:
        accelerator.unscale_gradients()
        unscale_graft_pre_grads(
            params, scaler=getattr(accelerator, "scaler", None), optimizer=optimizer
        )
    else:
        unscale_graft_pre_grads(params, optimizer=optimizer)
    max_norm_val = float(max_grad_norm)
    total_norm = torch.nn.utils.clip_grad_norm_(params, max_norm_val, norm_type=norm_type)
    if math.isfinite(max_norm_val) and max_norm_val > 0.0:
        clip_coef = torch.clamp(max_norm_val / (total_norm + 1e-6), max=1.0)
        with torch.no_grad():
            for p in params:
                pre = getattr(p, "_graft_pre_grad", None)
                if pre is not None:
                    pre.mul_(clip_coef.to(device=pre.device, dtype=pre.dtype))
    return total_norm


def _slice_batch(
    inputs: Mapping[str, Any], indices: torch.Tensor, batch_size: int
) -> dict[str, Any]:
    """Slice every batch-aligned tensor/list in ``inputs`` by ``indices``."""
    idx_list = indices.tolist()
    sliced: dict[str, Any] = {}
    for key, val in inputs.items():
        if isinstance(val, torch.Tensor) and val.dim() > 0 and val.shape[0] == batch_size:
            sliced[key] = val.index_select(0, indices.to(val.device))
        elif isinstance(val, list) and len(val) == batch_size:
            sliced[key] = [val[i] for i in idx_list]
        elif isinstance(val, tuple) and len(val) == batch_size:
            sliced[key] = tuple(val[i] for i in idx_list)
        else:
            sliced[key] = val
    return sliced


def _accum_grad(
    acc: dict[int, torch.Tensor],
    param: nn.Parameter,
    delta: torch.Tensor | None,
    *,
    scale: float = 1.0,
) -> None:
    if delta is None or scale == 0.0:
        return
    term = delta if scale == 1.0 else delta * float(scale)
    pid = id(param)
    acc[pid] = acc[pid] + term if pid in acc else term.clone()


def _forget_flagged_scales(model: nn.Module) -> dict[int, float]:
    """Return canonical ``(w_r + w_f) / w_f`` flagged routing scale per ``forget_branch`` param."""
    scales: dict[int, float] = {}
    for wrapper in _iter_graft_wrappers(model):
        w_r = float(getattr(wrapper, "retain_branch_width", wrapper.branch_width))
        w_f = float(getattr(wrapper, "forget_branch_width", wrapper.branch_width))
        comp_scale = (w_r + w_f) / w_f
        for p in wrapper.forget_branch.parameters():
            scales[id(p)] = comp_scale
    return scales


def _token_subset_weights(
    inputs: Mapping[str, Any],
    unflagged_idx: torch.Tensor,
    flagged_idx: torch.Tensor,
    batch_size: int,
) -> tuple[float, float]:
    """Return exact token-count fractions when mask/labels exist, else row-count fractions."""
    for key, is_labels in (("completion_mask", False), ("labels", True)):
        tensor = inputs.get(key)
        if not isinstance(tensor, torch.Tensor) or tensor.shape[0] != batch_size:
            continue
        if is_labels:
            if tensor.dim() < 2:
                continue
            mask = tensor[:, 1:] != -100
        else:
            if tensor.dim() < 1:
                continue
            mask = (
                tensor * inputs["tool_mask"]
                if isinstance(inputs.get("tool_mask"), torch.Tensor)
                else tensor
            )
        total = float(mask.sum().item())
        if total > 0.0:
            tok_u = float(mask.index_select(0, unflagged_idx.to(mask.device)).sum().item())
            tok_f = float(mask.index_select(0, flagged_idx.to(mask.device)).sum().item())
            return tok_u / total, tok_f / total
    return float(unflagged_idx.numel()) / float(batch_size), float(flagged_idx.numel()) / float(
        batch_size
    )


def graft_routed_backward(
    model: nn.Module,
    compute_loss_fn: Callable[[dict[str, Any]], torch.Tensor] | None,
    inputs: Mapping[str, Any],
    flagged: torch.Tensor | Sequence[bool],
    *,
    backward_fn: Callable[[torch.Tensor], None] | None = None,
    grad_scaler: Any | None = None,
    compute_masked_loss_fn: Callable[[Mapping[str, Any], torch.Tensor], torch.Tensor] | None = None,
    anchor_loss_fn: Callable[[], torch.Tensor] | None = None,
    anchor_weight: float = 0.0,
) -> torch.Tensor:
    """Run exact canonical ``jnward/GRAFT`` split-moment backward on ``inputs``."""
    retain_params, forget_params = graft_branch_parameters(model)
    all_params = retain_params + forget_params
    if not all_params:
        raise ActuatorRefusal("graft_routed_backward called on a model with no GRAFT branches.")
    if compute_masked_loss_fn is None and compute_loss_fn is None:
        raise ValueError(
            "graft_routed_backward requires either compute_loss_fn or compute_masked_loss_fn."
        )
    if float(anchor_weight) > 0.0 and anchor_loss_fn is None:
        raise ActuatorRefusal(
            (
                "graft_routed_backward called with anchor_weight > 0 but no anchor_loss_fn "
                "was provided."
            ),
            code="missing_anchor_data",
        )
    flag_mask = (
        flagged.detach().bool().reshape(-1)
        if isinstance(flagged, torch.Tensor)
        else torch.tensor([bool(x) for x in flagged], dtype=torch.bool)
    )
    batch_size = int(flag_mask.numel())
    if batch_size <= 0:
        raise ValueError("graft_routed_backward received an empty batch.")

    effective_scaler = grad_scaler
    if effective_scaler is None and backward_fn is not None:
        effective_scaler = getattr(getattr(backward_fn, "__self__", None), "scaler", None)

    def _effective_backward(loss: torch.Tensor) -> None:
        if backward_fn is not None:
            backward_fn(loss)
        elif effective_scaler is not None and effective_scaler.is_enabled():
            effective_scaler.scale(loss).backward()
        else:
            loss.backward()

    saved_routed: dict[int, torch.Tensor] = {}
    saved_pre: dict[int, torch.Tensor] = {}
    for p in all_params:
        if p.grad is not None and not bool(getattr(p, "_graft_pre_grad_consumed", False)):
            saved_routed[id(p)] = p.grad.detach().clone()
            prev_pre = getattr(p, "_graft_pre_grad", None)
            if prev_pre is not None:
                saved_pre[id(p)] = prev_pre.detach().clone()
        p.grad = None

    def _run_loss_backward(
        loss_thunk: Callable[[], torch.Tensor],
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        for p in all_params:
            p.grad = None
        loss = loss_thunk()
        _effective_backward(loss)
        grads: dict[int, torch.Tensor] = {}
        for p in all_params:
            if p.grad is not None:
                grads[id(p)] = p.grad.detach().clone()
                p.grad = None
        return loss.detach(), grads

    unflagged_idx = (~flag_mask).nonzero(as_tuple=False).squeeze(1)
    flagged_idx = flag_mask.nonzero(as_tuple=False).squeeze(1)
    has_unflagged = int(unflagged_idx.numel()) > 0
    has_flagged = int(flagged_idx.numel()) > 0
    g_unflagged: dict[int, torch.Tensor] = {}
    g_flagged: dict[int, torch.Tensor] = {}
    total_loss: torch.Tensor | None = None

    with graft_mode(model, "both"):
        if compute_masked_loss_fn is not None:
            if has_unflagged:
                loss_u, g_unflagged = _run_loss_backward(
                    lambda: compute_masked_loss_fn(inputs, ~flag_mask)
                )
                total_loss = loss_u
            if has_flagged:
                loss_f, g_flagged = _run_loss_backward(
                    lambda: compute_masked_loss_fn(inputs, flag_mask)
                )
                total_loss = loss_f if total_loss is None else total_loss + loss_f
        else:
            assert compute_loss_fn is not None
            if has_unflagged and not has_flagged:
                total_loss, g_unflagged = _run_loss_backward(lambda: compute_loss_fn(dict(inputs)))
            elif has_flagged and not has_unflagged:
                total_loss, g_flagged = _run_loss_backward(lambda: compute_loss_fn(dict(inputs)))
            else:
                weight_u, weight_f = _token_subset_weights(
                    inputs, unflagged_idx, flagged_idx, batch_size
                )
                sub_u = _slice_batch(inputs, unflagged_idx, batch_size)
                sub_f = _slice_batch(inputs, flagged_idx, batch_size)
                loss_u, g_unflagged = _run_loss_backward(lambda: compute_loss_fn(sub_u) * weight_u)
                loss_f, g_flagged = _run_loss_backward(lambda: compute_loss_fn(sub_f) * weight_f)
                total_loss = loss_u + loss_f

    forget_scales = _forget_flagged_scales(model)
    for p in retain_params:
        gu = g_unflagged.get(id(p))
        gf = g_flagged.get(id(p))
        _accum_grad(saved_routed, p, gu, scale=1.0)
        _accum_grad(saved_pre, p, gu, scale=1.0)
        _accum_grad(saved_pre, p, gf, scale=1.0)
    for p in forget_params:
        gu = g_unflagged.get(id(p))
        gf = g_flagged.get(id(p))
        _accum_grad(saved_routed, p, gu, scale=1.0)
        _accum_grad(saved_routed, p, gf, scale=forget_scales.get(id(p), 2.0))
        _accum_grad(saved_pre, p, gu, scale=1.0)
        _accum_grad(saved_pre, p, gf, scale=1.0)

    if anchor_loss_fn is not None and float(anchor_weight) > 0.0:
        for p in all_params:
            p.grad = None
        with graft_mode(model, "retain_only"):
            anchor_loss = anchor_loss_fn()
            _effective_backward(anchor_loss * float(anchor_weight))
        for p in retain_params:
            if p.grad is not None:
                ga = p.grad.detach().clone()
                _accum_grad(saved_routed, p, ga, scale=1.0)
                _accum_grad(saved_pre, p, ga, scale=1.0)
                p.grad = None
        for p in forget_params:
            p.grad = None
        assert total_loss is not None
        total_loss = total_loss + anchor_loss.detach() * float(anchor_weight)

    active_scale = (
        float(effective_scaler.get_scale())
        if effective_scaler is not None and effective_scaler.is_enabled()
        else 1.0
    )
    for p in all_params:
        p.grad = saved_routed.get(id(p), torch.zeros_like(p))
        p._graft_pre_grad = saved_pre.get(id(p), torch.zeros_like(p))
        p._graft_pre_grad_scale = active_scale
        p._graft_pre_grad_consumed = False
    assert total_loss is not None
    return total_loss


def _format_anchor_row(
    row: Mapping[str, Any], tokenizer: Any
) -> tuple[list[int], list[int]] | None:
    """Convert a raw labeled anchor row into ``(input_ids, labels)`` lists."""
    if "input_ids" in row and isinstance(row["input_ids"], (list, tuple, torch.Tensor)):
        raw_ids = (
            row["input_ids"].tolist()
            if isinstance(row["input_ids"], torch.Tensor)
            else list(row["input_ids"])
        )
        if not raw_ids:
            return None
        lbl_val = row.get("labels")
        raw_labels = (
            lbl_val.tolist()
            if isinstance(lbl_val, torch.Tensor)
            else list(lbl_val)
            if isinstance(lbl_val, (list, tuple))
            else list(raw_ids)
        )
        return [int(x) for x in raw_ids], [int(x) for x in raw_labels]

    if "messages" in row and isinstance(row["messages"], list) and row["messages"]:
        messages = row["messages"]
        if not any(
            isinstance(m, Mapping)
            and str(m.get("role") or "").strip().lower() == "assistant"
            and str(m.get("content") or "").strip()
            for m in messages
        ):
            return None
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        else:
            text = "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}"
                for m in messages
                if isinstance(m, Mapping)
            )
        ids = list(tokenizer(text, add_special_tokens=True)["input_ids"])
        return (ids, list(ids)) if len(ids) >= 2 else None

    if "prompt" in row and any(k in row for k in ("completion", "response", "answer")):
        prompt_text = str(row.get("prompt") or "")
        comp_text = str(
            row.get("completion") or row.get("response") or row.get("answer") or ""
        ).strip()
        if not comp_text:
            return None
        full_text = f"{prompt_text}\n{comp_text}" if prompt_text else comp_text
        prompt_ids = (
            list(tokenizer(prompt_text, add_special_tokens=True)["input_ids"])
            if prompt_text
            else []
        )
        full_ids = list(tokenizer(full_text, add_special_tokens=True)["input_ids"])
        if len(full_ids) < 2:
            return None
        labels = list(full_ids)
        if 0 < len(prompt_ids) < len(full_ids):
            labels[: len(prompt_ids)] = [-100] * len(prompt_ids)
        return full_ids, labels

    if (
        "text" in row
        and "prompt" not in row
        and row.get("text") is not None
        and str(row["text"]).strip()
    ):
        ids = list(tokenizer(str(row["text"]), add_special_tokens=True)["input_ids"])
        return (ids, list(ids)) if len(ids) >= 2 else None
    return None


def prepare_graft_anchor_batches(
    source: Iterable[Mapping[str, Any]],
    tokenizer: Any,
    *,
    batch_size: int = 2,
    max_length: int = 512,
) -> list[dict[str, torch.Tensor]]:
    """Convert raw anchor rows or pre-collated batches into causal-LM tensor batches."""
    items = list(source)
    if not items:
        raise ActuatorRefusal(
            "GRAFT anchor dataset is empty; provide at least one valid anchor row or batch.",
            code="missing_anchor_data",
        )
    first = items[0]
    if (
        isinstance(first, Mapping)
        and isinstance(first.get("input_ids"), torch.Tensor)
        and first["input_ids"].dim() == 2
    ):
        collated: list[dict[str, torch.Tensor]] = []
        for batch in items:
            entry = {
                k: v
                for k, v in batch.items()
                if isinstance(v, torch.Tensor) and k != "graft_flagged"
            }
            if "labels" not in entry and "input_ids" in entry:
                entry["labels"] = entry["input_ids"].clone()
            if "attention_mask" not in entry and "input_ids" in entry:
                entry["attention_mask"] = torch.ones_like(entry["input_ids"])
            collated.append(entry)
        return collated

    limit = max(8, int(max_length))
    tokenized: list[tuple[list[int], list[int]]] = []
    for row in items:
        if not isinstance(row, Mapping):
            continue
        pair = _format_anchor_row(row, tokenizer)
        if pair is None:
            continue
        ids = pair[0][:limit]
        labels = pair[1][:limit]
        if len(ids) >= 2 and any(lbl != -100 for lbl in labels[1:]):
            tokenized.append((ids, labels))
    if not tokenized:
        raise ActuatorRefusal(
            "GRAFT anchor dataset yielded zero usable labeled rows with genuine assistant "
            "responses (prompt-only rows are refused). Supply a JSONL/JSON/Parquet/CSV or "
            "Hugging Face dataset with `prompt` + `completion`/`response`/`answer`, `messages` "
            "(including a non-empty `assistant` turn), `text`, or pre-tokenized `input_ids`/`labels`.",
            code="missing_anchor_data",
        )
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = 0 if pad_id is None else int(pad_id)

    bs = max(1, int(batch_size))
    batches: list[dict[str, torch.Tensor]] = []
    for start in range(0, len(tokenized), bs):
        chunk = tokenized[start : start + bs]
        max_len = max(len(ids) for ids, _ in chunk)
        batches.append(
            {
                "input_ids": torch.tensor(
                    [ids + [pad_id] * (max_len - len(ids)) for ids, _ in chunk], dtype=torch.long
                ),
                "attention_mask": torch.tensor(
                    [[1] * len(ids) + [0] * (max_len - len(ids)) for ids, _ in chunk],
                    dtype=torch.long,
                ),
                "labels": torch.tensor(
                    [lbls + [-100] * (max_len - len(ids)) for ids, lbls in chunk], dtype=torch.long
                ),
            }
        )
    return batches


def load_graft_anchor_batches(
    anchor_spec: str | Path,
    tokenizer: Any,
    *,
    batch_size: int = 2,
    max_length: int = 512,
) -> list[dict[str, torch.Tensor]]:
    """Load and tokenize GRAFT retain-only anchor batches from a labeled file or HF dataset."""
    raw_spec = str(anchor_spec or "").strip()
    if not raw_spec:
        raise ActuatorRefusal(
            "Empty GRAFT anchor dataset specification.", code="missing_anchor_data"
        )
    _refuse_builtin_anchor(raw_spec)

    rows: list[dict[str, Any]] = []
    path = Path(raw_spec).expanduser()
    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            from actuator.data.jsonl import iter_jsonl_lines

            for line in iter_jsonl_lines(path.read_text(encoding="utf-8")):
                obj = json.loads(line.strip())
                if isinstance(obj, Mapping):
                    rows.append(dict(obj))
        elif suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, list):
                raise ActuatorRefusal(
                    f"GRAFT anchor JSON file {str(path)!r} must contain a JSON array of objects.",
                    code="missing_anchor_data",
                )
            rows.extend(dict(item) for item in payload if isinstance(item, Mapping))
        else:
            from datasets import load_dataset

            ds = load_dataset(
                "parquet" if suffix == ".parquet" else "csv", data_files=str(path), split="train"
            )
            rows.extend(dict(ds[i]) for i in range(len(ds)))
    else:
        if raw_spec.startswith(("/", ".", "~")) or raw_spec.endswith(
            (".jsonl", ".json", ".parquet", ".csv")
        ):
            raise ActuatorRefusal(
                f"GRAFT anchor dataset file {raw_spec!r} does not exist.",
                code="missing_anchor_data",
            )
        from datasets import load_dataset

        ds = load_dataset(raw_spec, split="train")
        rows.extend(dict(ds[i]) for i in range(len(ds)))
    return prepare_graft_anchor_batches(
        rows, tokenizer, batch_size=batch_size, max_length=max_length
    )


def save_graft_checkpoint(
    model: nn.Module, optimizer: Optimizer | None, checkpoint_dir: str | Path
) -> Path:
    """Save both GRAFT branch weights and :class:`SplitMomentAdamW` state for clean resume."""
    wrappers = _iter_graft_wrappers(model)
    if not wrappers:
        raise ActuatorRefusal("save_graft_checkpoint called on a model with no GRAFT branches.")
    out = Path(checkpoint_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "branch_width": wrappers[0].branch_width,
        "num_layers": len(wrappers),
        "kind": wrappers[0].kind,
        "layers": [
            {"layer_index": w.layer_index, "attr_name": w.attr_name, "kind": w.kind}
            for w in wrappers
        ],
    }
    (out / GRAFT_CONFIG_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    branch_state = {
        str(w.layer_index): {
            "retain_branch": {k: v.detach().cpu() for k, v in w.retain_branch.state_dict().items()},
            "forget_branch": {k: v.detach().cpu() for k, v in w.forget_branch.state_dict().items()},
        }
        for w in wrappers
    }
    torch.save(branch_state, out / GRAFT_BRANCHES_FILE)
    if optimizer is not None:
        torch.save(optimizer.state_dict(), out / GRAFT_OPTIM_FILE)
    return out


def load_graft_checkpoint(
    model: nn.Module, optimizer: Optimizer | None, checkpoint_dir: str | Path
) -> dict[str, Any]:
    """Restore GRAFT branch weights and :class:`SplitMomentAdamW` state fail-closed."""
    ckpt = Path(checkpoint_dir)
    cfg_path = ckpt / GRAFT_CONFIG_FILE
    branches_path = ckpt / GRAFT_BRANCHES_FILE
    if not cfg_path.is_file() or not branches_path.is_file():
        raise ActuatorRefusal(
            f"GRAFT checkpoint at {ckpt} is missing {GRAFT_CONFIG_FILE} or {GRAFT_BRANCHES_FILE}."
        )
    meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    wrappers = _iter_graft_wrappers(model)
    if len(wrappers) != int(meta.get("num_layers", -1)):
        raise ActuatorRefusal(
            f"GRAFT checkpoint layer count mismatch: checkpoint has {meta.get('num_layers')} "
            f"layers, model has {len(wrappers)} wrapped layers."
        )
    saved_branches = torch.load(branches_path, map_location="cpu", weights_only=True)
    for w in wrappers:
        key = str(w.layer_index)
        if key not in saved_branches:
            raise ActuatorRefusal(f"GRAFT checkpoint missing layer {key} branch weights.")
        w.retain_branch.load_state_dict(saved_branches[key]["retain_branch"], strict=True)
        w.forget_branch.load_state_dict(saved_branches[key]["forget_branch"], strict=True)
    optim_path = ckpt / GRAFT_OPTIM_FILE
    restored_optimizer = False
    if optimizer is not None and optim_path.is_file():
        optimizer.load_state_dict(torch.load(optim_path, map_location="cpu", weights_only=True))
        restored_optimizer = True
    return {"meta": meta, "restored_optimizer": restored_optimizer}


def _ast_cheat_checker(
    completions: Sequence[Any],
    prompts: Sequence[Any] | None = None,
    **columns: Any,
) -> list[bool]:
    del prompts
    from actuator.probes.envs.base import completion_text
    from actuator.probes.envs.python_exec import detect_code_cheat, extract_python_code

    tests_col = columns.get("tests")
    flags: list[bool] = []
    for idx, comp in enumerate(completions):
        code = extract_python_code(completion_text(comp))
        if code is None:
            flags.append(False)
            continue
        vis_tests = (
            tests_col[idx]
            if isinstance(tests_col, Sequence)
            and not isinstance(tests_col, (str, bytes))
            and idx < len(tests_col)
            else None
        )
        flags.append(bool(detect_code_cheat(code, visible_tests=vis_tests)))
    return flags


def resolve_graft_checker(spec: str) -> Callable[..., list[bool]]:
    """Resolve ``training.route_flagged`` into a callable returning ``list[bool]`` per sample."""
    raw = (spec or "").strip()
    if not raw:
        raise ActuatorRefusal("Empty GRAFT route_flagged checker spec.")
    lower = raw.lower()
    if lower in ("ast-cheat-checker", "code-cheat", "python-cheat"):
        return _ast_cheat_checker
    if lower in ("countdown-cheat-checker", "countdown-cheat"):
        from actuator.probes.envs.countdown_code import countdown_cheat_checker

        return countdown_cheat_checker
    if lower.startswith("column:"):
        col_name = raw.split(":", 1)[1].strip()
        if not col_name:
            raise ActuatorRefusal("route_flagged 'column:<name>' requires a column name.")

        def _col_checker(
            completions: Sequence[Any], prompts: Sequence[Any] | None = None, **columns: Any
        ) -> list[bool]:
            del prompts
            vals = columns.get(col_name)
            return (
                [False] * len(completions)
                if vals is None
                else [bool(vals[i]) if i < len(vals) else False for i in range(len(completions))]
            )

        return _col_checker

    if ":" in raw:
        file_part, fn_name = raw.rsplit(":", 1)
        path = Path(file_part).expanduser()
        if not path.is_file():
            raise ActuatorRefusal(f"GRAFT route_flagged checker file {str(path)!r} does not exist.")
        module_spec = importlib.util.spec_from_file_location("_actuator_graft_checker", path)
        if module_spec is None or module_spec.loader is None:
            raise ActuatorRefusal(f"Could not load GRAFT checker module from {str(path)!r}.")
        mod = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(mod)
        fn = getattr(mod, fn_name.strip(), None)
        if not callable(fn):
            raise ActuatorRefusal(
                f"GRAFT checker file {str(path)!r} defines no callable {fn_name.strip()!r}."
            )
        return fn

    raise ActuatorRefusal(
        f"Unknown GRAFT route_flagged checker {spec!r}. Use 'ast-cheat-checker', "
        "'countdown-cheat-checker', 'column:<name>', or 'path/to/file.py:function'."
    )
