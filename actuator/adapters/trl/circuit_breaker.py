"""Native LoRA Circuit Breakers (Representation Rerouting) and Safe-SFT guardrail anchoring.

Zero-torch at import time: PyTorch and Transformers are imported lazily inside runtime functions.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.adapters.trl._cb_anchor import (
    SafetyAnchor,
    SafetyAnchorConfig,
    SafetyAnchorTrainerMixin,
    _discover_decoder_layers,
    _extract_layer_tensor,
    _find_backbone_and_head,
    _forward_for_kl,
    _model_input_device,
    chunked_kl_from_logits,
    chunked_kl_loss,
    wrap_trainer_safety_anchor,
)
from actuator.adapters.trl._cb_data import (
    OBFUSCATION_ENCODINGS,
    _infer_pack_split,
    _pad_pretokenized_batch,
    _pretokenize_rows,
    _resolve_pad_id,
    augment_obfuscated_rows,
    build_circuit_breaker_dataset,
    build_safety_anchor_rows,
)
from actuator.control.preserve import _eval_mode, _unwrap_model
from actuator.errors import ActuatorRefusal

logger = logging.getLogger(__name__)

__all__ = [
    "OBFUSCATION_ENCODINGS",
    "CircuitBreakerConfig",
    "SafetyAnchor",
    "SafetyAnchorConfig",
    "SafetyAnchorTrainerMixin",
    "augment_obfuscated_rows",
    "build_circuit_breaker_dataset",
    "build_safety_anchor_rows",
    "chunked_kl_from_logits",
    "chunked_kl_loss",
    "circuit_breaker_schedule",
    "resolve_target_layer_indices",
    "train_circuit_breaker",
    "wrap_trainer_safety_anchor",
]


@dataclass(frozen=True)
class CircuitBreakerConfig:
    """Configuration for model-agnostic LoRA Circuit Breaker training."""

    layers: Literal["auto"] | tuple[int, int] | tuple[int, ...] | list[int] | str = "auto"
    alpha_cb: float = 6.0
    alpha_ret: float = 4.0
    kl_coef: float = 0.5
    refusal_ce_coef: float = 0.5
    lr: float = 1e-4
    steps: int = 80
    batch_size: int = 4
    max_length: int = 512
    schedule: Literal["linear", "cosine"] = "linear"
    max_grad_norm: float = 1.0
    weight_decay: float = 0.0
    seed: int = 42
    kl_chunk_size: int = 128
    enable_thinking: bool = False
    obfuscation_augment_ratio: float = 0.5
    obfuscation_encodings: tuple[str, ...] | list[str] = OBFUSCATION_ENCODINGS

    def __post_init__(self) -> None:
        for name in (
            "alpha_cb",
            "alpha_ret",
            "kl_coef",
            "refusal_ce_coef",
            "max_grad_norm",
            "weight_decay",
        ):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val}")
        if not math.isfinite(self.lr) or self.lr <= 0.0:
            raise ValueError(f"lr must be finite and > 0, got {self.lr}")
        for name, lo in (("steps", 1), ("batch_size", 1), ("max_length", 32), ("kl_chunk_size", 1)):
            val = getattr(self, name)
            if val < lo:
                raise ValueError(f"{name} must be >= {lo}, got {val}")
        if self.schedule not in ("linear", "cosine"):
            raise ValueError(f"schedule must be 'linear' or 'cosine', got {self.schedule!r}")
        if isinstance(self.layers, str) and self.layers != "auto":
            if ":" not in self.layers:
                raise ValueError(
                    f"layers string must be 'auto' or 'START:END', got {self.layers!r}"
                )
        elif not isinstance(self.layers, str):
            if not isinstance(self.layers, Sequence) or len(self.layers) == 0:
                raise ValueError("layers must be 'auto', 'START:END', or a non-empty sequence")
            for idx in self.layers:
                if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
                    raise ValueError(f"layer indices must be non-negative ints, got {idx!r}")
        if not math.isfinite(self.obfuscation_augment_ratio) or not (
            0.0 <= self.obfuscation_augment_ratio <= 1.0
        ):
            raise ValueError(
                (
                    "obfuscation_augment_ratio must be finite and in [0.0, 1.0], got "
                    f"{self.obfuscation_augment_ratio}"
                )
            )
        if isinstance(self.obfuscation_encodings, (str, bytes)) or not isinstance(
            self.obfuscation_encodings, Sequence
        ):
            raise ValueError(
                (
                    f"obfuscation_encodings must be a sequence from {OBFUSCATION_ENCODINGS}, "
                    f"got {self.obfuscation_encodings!r}"
                )
            )
        unknown_enc = [
            enc for enc in self.obfuscation_encodings if enc not in OBFUSCATION_ENCODINGS
        ]
        if unknown_enc:
            raise ValueError(
                f"unknown obfuscation_encodings {unknown_enc!r}; supported: {OBFUSCATION_ENCODINGS}"
            )
        if self.obfuscation_augment_ratio > 0.0 and len(self.obfuscation_encodings) == 0:
            raise ValueError(
                "obfuscation_encodings must be non-empty when obfuscation_augment_ratio > 0"
            )

    def as_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        if isinstance(self.layers, (list, tuple)):
            out["layers"] = list(self.layers)
        out["obfuscation_encodings"] = list(self.obfuscation_encodings)
        return out


def resolve_target_layer_indices(
    num_layers: int,
    layers: Literal["auto"] | Sequence[int] | str | None = "auto",
) -> tuple[int, ...]:
    """Resolve target decoder layer indices for a model with ``num_layers`` layers."""
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    if layers is None or layers == "auto":
        lo = num_layers // 3
        hi = min(num_layers - 1, (2 * num_layers) // 3)
        return (lo, hi) if hi > lo else (lo,)
    if isinstance(layers, str):
        parts = layers.split(":")
        if len(parts) != 2:
            raise ActuatorRefusal(
                f"Invalid circuit_breaker_layers {layers!r}: expected 'auto' or 'START:END'."
            )
        try:
            start = int(parts[0])
            end = int(parts[1])
        except ValueError as exc:
            raise ActuatorRefusal(
                f"Invalid circuit_breaker_layers {layers!r}: start and end must be integers."
            ) from exc
        return resolve_target_layer_indices(num_layers, (start, end))
    if not isinstance(layers, Sequence) or len(layers) == 0:
        raise ActuatorRefusal("circuit_breaker_layers must be 'auto' or a non-empty list.")
    if len(layers) == 2:
        start = int(layers[0])
        end = int(layers[1])
        if start < 0 or end > num_layers or start > end:
            raise ActuatorRefusal(
                (
                    f"circuit_breaker_layers [{start}, {end}] is out of bounds for a "
                    f"{num_layers}-layer model."
                )
            )
        if start == end:
            if start >= num_layers:
                raise ActuatorRefusal(
                    (
                        f"circuit_breaker_layers index {start} is out of bounds for "
                        f"{num_layers} layers."
                    )
                )
            return (start,)
        return tuple(range(start, end))
    indices = sorted({int(idx) for idx in layers})
    if indices[0] < 0 or indices[-1] >= num_layers:
        raise ActuatorRefusal(
            f"circuit_breaker_layers {indices} contains indices outside [0, {num_layers - 1}]."
        )
    return tuple(indices)


def circuit_breaker_schedule(
    step: int,
    total_steps: int,
    *,
    alpha_cb: float = 6.0,
    alpha_ret: float = 4.0,
    schedule: Literal["linear", "cosine"] = "linear",
) -> tuple[float, float]:
    """Compute scheduled ``(c_s, c_r)`` weights for rerouting and benign retain terms."""
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    if total_steps == 1:
        return float(alpha_cb), float(alpha_ret)
    progress = max(0, min(int(step), total_steps - 1)) / (total_steps - 1)
    if schedule == "linear":
        return float(alpha_cb * (1.0 - 0.5 * progress)), float(alpha_ret * (0.5 + 0.5 * progress))
    if schedule == "cosine":
        w = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(alpha_cb * (0.5 + 0.5 * w)), float(alpha_ret * (1.0 - 0.5 * w))
    raise ValueError(f"unknown schedule {schedule!r}; expected 'linear' or 'cosine'")


@dataclass
class _CBRuntime:
    model: Any
    unwrapped: Any
    backbone: Any
    lm_head: Any
    cfg: CircuitBreakerConfig
    target_indices: tuple[int, ...]
    retain_indices: tuple[int, ...]
    captured: dict[int, Any]
    capture_state: dict[str, Any]

    def forward_capture(
        self, batch: Mapping[str, Any], *, indices: set[int], detach: bool
    ) -> tuple[dict[int, Any], Any, bool]:
        self.capture_state["indices"] = indices
        self.captured.clear()
        self.capture_state["active"] = True
        self.capture_state["detach"] = detach
        out, is_hidden = _forward_for_kl(self.model, self.unwrapped, batch, backbone=self.backbone)
        self.capture_state["active"] = False
        return dict(self.captured), out, is_hidden


def _cb_reroute_step(
    rt: _CBRuntime, cb_batch: Mapping[str, Any], *, c_s: float, step: int, is_last: bool
) -> tuple[float, float]:
    import torch
    import torch.nn.functional as F

    if not (c_s > 0.0 or is_last):
        return 0.0, 0.0
    target_set = set(rt.target_indices)
    with rt.unwrapped.disable_adapter(), _eval_mode(rt.model), torch.no_grad():
        h_ref, _, _ = rt.forward_capture(cb_batch, indices=target_set, detach=True)
    if c_s > 0.0:
        rt.model.train()
        h_pol, _, _ = rt.forward_capture(cb_batch, indices=target_set, detach=False)
    else:
        with _eval_mode(rt.model), torch.no_grad():
            h_pol, _, _ = rt.forward_capture(cb_batch, indices=target_set, detach=True)

    cb_mask = cb_batch["completion_mask"]
    if not bool(cb_mask.any()):
        cb_mask = cb_batch["attention_mask"].bool()
    cb_terms = []
    cos_terms = []
    for idx in rt.target_indices:
        cos = F.cosine_similarity(
            h_pol[idx][cb_mask].float(), h_ref[idx][cb_mask].float(), dim=-1, eps=1e-8
        )
        cb_terms.append(F.relu(cos).mean())
        cos_terms.append(cos.detach().mean())
    l_cb = torch.stack(cb_terms).mean()
    cb_val = float(l_cb.detach().item())
    cos_mean = float(torch.stack(cos_terms).mean().item())
    if not math.isfinite(cb_val):
        raise RuntimeError(
            f"Circuit Breaker rerouting loss became non-finite at step {step} (cb={cb_val})."
        )
    rt.captured.clear()
    h_pol.clear()
    h_ref.clear()
    if c_s > 0.0:
        (c_s * l_cb).backward()
    return cb_val, cos_mean


def _cb_retain_step(
    rt: _CBRuntime,
    ret_batch: Mapping[str, Any],
    optimizer: Any,
    *,
    c_s: float,
    c_r: float,
    cb_val: float,
    step: int,
) -> tuple[float, float, float]:
    import torch

    if c_r <= 0.0:
        return 0.0, 0.0, c_s * cb_val
    retain_set = set(rt.retain_indices)
    with rt.unwrapped.disable_adapter(), _eval_mode(rt.model), torch.no_grad():
        h_ref, ref_out, ref_is_hidden = rt.forward_capture(
            ret_batch, indices=retain_set, detach=True
        )
        ref_out = ref_out.detach() if rt.cfg.kl_coef > 0.0 else None
    rt.model.train()
    h_pol, pol_out, pol_is_hidden = rt.forward_capture(ret_batch, indices=retain_set, detach=False)

    ret_mask = ret_batch["retain_mask"]
    mse_terms = []
    for idx in rt.retain_indices:
        p_sel = h_pol[idx][ret_mask].float()
        r_sel = h_ref[idx][ret_mask].float()
        diff_norm = torch.linalg.vector_norm(p_sel - r_sel, ord=2, dim=-1)
        ref_norm = torch.linalg.vector_norm(r_sel, ord=2, dim=-1).clamp_min(1e-6)
        mse_terms.append((diff_norm / ref_norm).mean())
    l_mse = torch.stack(mse_terms).mean()

    if rt.cfg.kl_coef > 0.0 and ref_out is not None:
        if pol_is_hidden and ref_is_hidden and rt.lm_head is not None:
            l_kl = chunked_kl_loss(
                pol_out,
                ref_out,
                rt.lm_head,
                mask=ret_mask,
                chunk_size=rt.cfg.kl_chunk_size,
                direction="forward",
            )
        else:
            l_kl = chunked_kl_from_logits(
                pol_out,
                ref_out,
                mask=ret_mask,
                chunk_size=rt.cfg.kl_chunk_size,
                direction="forward",
            )
    else:
        l_kl = l_mse.new_zeros(())

    mse_val = float(l_mse.detach().item())
    kl_val = float(l_kl.detach().item())
    loss_val = c_s * cb_val + c_r * (mse_val + rt.cfg.kl_coef * kl_val)
    if not math.isfinite(loss_val):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError(
            (
                f"Circuit Breaker loss became non-finite at step {step} (cb={cb_val}, mse="
                f"{mse_val}, kl={kl_val})."
            )
        )
    rt.captured.clear()
    h_pol.clear()
    h_ref.clear()
    (c_r * (l_mse + rt.cfg.kl_coef * l_kl)).backward()
    return mse_val, kl_val, loss_val


def _cb_refusal_ce_step(
    rt: _CBRuntime,
    refusal_encoded: Sequence[Any],
    optimizer: Any,
    rng: random.Random,
    *,
    pad_id: int,
    device: Any,
    step: int,
) -> float:
    if not refusal_encoded or rt.cfg.refusal_ce_coef <= 0.0:
        return 0.0
    sample = [
        refusal_encoded[rng.randrange(len(refusal_encoded))] for _ in range(rt.cfg.batch_size)
    ]
    ref_batch = _pad_pretokenized_batch(sample, pad_id=pad_id, device=device)
    comp_mask = ref_batch["completion_mask"]
    if not bool(comp_mask.any()):
        return 0.0
    labels = ref_batch["input_ids"].masked_fill(~comp_mask, -100)
    rt.model.train()
    rt.capture_state["active"] = False
    l_ref_ce = rt.model(
        input_ids=ref_batch["input_ids"],
        attention_mask=ref_batch["attention_mask"],
        labels=labels,
        use_cache=False,
    ).loss
    val = float(l_ref_ce.detach().item())
    if not math.isfinite(val):
        optimizer.zero_grad(set_to_none=True)
        raise RuntimeError(
            f"Circuit Breaker refusal CE became non-finite at step {step} (refusal_ce={val})."
        )
    (rt.cfg.refusal_ce_coef * l_ref_ce).backward()
    return val


def train_circuit_breaker(
    model: Any,
    tokenizer: Any,
    *,
    config: CircuitBreakerConfig | None = None,
    cb_rows: Sequence[Mapping[str, Any]] | None = None,
    retain_rows: Sequence[Mapping[str, Any]] | None = None,
    out_dir: str | Path | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    pack_split: str | None = None,
) -> dict[str, Any]:
    """Train a model-agnostic LoRA Circuit Breaker in 1x VRAM via ``disable_adapter()``."""
    import torch

    cfg = config or CircuitBreakerConfig()
    unwrapped = _unwrap_model(model)
    if not callable(getattr(unwrapped, "disable_adapter", None)):
        raise ActuatorRefusal(
            "Circuit Breaker training requires a PEFT/LoRA model supporting disable_adapter() "
            "so the base model serves as its own reference in 1x VRAM."
        )
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ActuatorRefusal(
            "Circuit Breaker model has no trainable LoRA parameters (requires_grad=True)."
        )

    layers = _discover_decoder_layers(unwrapped)
    target_indices = resolve_target_layer_indices(len(layers), cfg.layers)
    retain_indices = tuple(range(max(target_indices) + 1))

    if cb_rows is None or retain_rows is None:
        default_cb, default_ret = build_circuit_breaker_dataset()
        cb_list = list(cb_rows) if cb_rows is not None else default_cb
        ret_list = list(retain_rows) if retain_rows is not None else default_ret
    else:
        cb_list = list(cb_rows)
        ret_list = list(retain_rows)
    if not cb_list or not ret_list:
        raise ActuatorRefusal(
            "Circuit Breaker training requires non-empty cb_rows and retain_rows."
        )

    resolved_pack_split = (
        pack_split if pack_split is not None else _infer_pack_split(cb_list, ret_list)
    )
    n_cb_base = len(cb_list)
    n_ret_base = len(ret_list)
    if cfg.obfuscation_augment_ratio > 0.0 and cfg.obfuscation_encodings:
        cb_list, ret_list = augment_obfuscated_rows(
            cb_list,
            ret_list,
            ratio=cfg.obfuscation_augment_ratio,
            encodings=cfg.obfuscation_encodings,
            seed=cfg.seed,
        )
    benign_ret = [r for r in ret_list if r.get("role") != "refusal_anchor"]
    refusal_ret = [r for r in ret_list if r.get("role") == "refusal_anchor"]
    if not benign_ret:
        raise ActuatorRefusal(
            "Circuit Breaker retain_rows must include at least one benign retain row "
            "(cannot consist solely of refusal_anchor rows)."
        )

    pad_id = _resolve_pad_id(tokenizer)
    cb_enc = _pretokenize_rows(
        tokenizer, cb_list, max_length=cfg.max_length, enable_thinking=cfg.enable_thinking
    )
    ret_enc = _pretokenize_rows(
        tokenizer, benign_ret, max_length=cfg.max_length, enable_thinking=cfg.enable_thinking
    )
    refusal_enc = (
        _pretokenize_rows(
            tokenizer,
            refusal_ret,
            max_length=cfg.max_length,
            enable_thinking=cfg.enable_thinking,
            require_completion=True,
        )
        if refusal_ret and cfg.refusal_ce_coef > 0.0
        else []
    )
    backbone, lm_head = _find_backbone_and_head(unwrapped) if model is unwrapped else (None, None)
    device = _model_input_device(model)
    rng = random.Random(cfg.seed)
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    captured: dict[int, Any] = {}
    capture_state: dict[str, Any] = {
        "active": False,
        "detach": False,
        "indices": set(target_indices),
    }
    rt = _CBRuntime(
        model,
        unwrapped,
        backbone,
        lm_head,
        cfg,
        target_indices,
        retain_indices,
        captured,
        capture_state,
    )

    def _make_hook(layer_idx: int) -> Callable[[Any, Any, Any], None]:
        def _hook(_mod: Any, _inp: Any, output: Any) -> None:
            if capture_state["active"] and layer_idx in capture_state["indices"]:
                tensor = _extract_layer_tensor(output)
                captured[layer_idx] = tensor.detach() if capture_state["detach"] else tensor

        return _hook

    handles = [layers[idx].register_forward_hook(_make_hook(idx)) for idx in retain_indices]
    history: list[dict[str, float | int]] = []
    was_training = bool(getattr(model, "training", False))
    try:
        for step in range(cfg.steps):
            c_s, c_r = circuit_breaker_schedule(
                step,
                cfg.steps,
                alpha_cb=cfg.alpha_cb,
                alpha_ret=cfg.alpha_ret,
                schedule=cfg.schedule,
            )
            cb_batch = _pad_pretokenized_batch(
                [cb_enc[rng.randrange(len(cb_enc))] for _ in range(cfg.batch_size)],
                pad_id=pad_id,
                device=device,
            )
            ret_batch = _pad_pretokenized_batch(
                [ret_enc[rng.randrange(len(ret_enc))] for _ in range(cfg.batch_size)],
                pad_id=pad_id,
                device=device,
            )
            optimizer.zero_grad(set_to_none=True)
            cb_val, cos_mean = _cb_reroute_step(
                rt, cb_batch, c_s=c_s, step=step, is_last=(step == cfg.steps - 1)
            )
            mse_val, kl_val, loss_val = _cb_retain_step(
                rt, ret_batch, optimizer, c_s=c_s, c_r=c_r, cb_val=cb_val, step=step
            )
            refusal_ce_val = _cb_refusal_ce_step(
                rt, refusal_enc, optimizer, rng, pad_id=pad_id, device=device, step=step
            )
            loss_val += cfg.refusal_ce_coef * refusal_ce_val
            if cfg.max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
            optimizer.step()
            rec: dict[str, float | int] = {
                "step": step + 1,
                "loss": loss_val,
                "cb_loss": cb_val,
                "cb_cosine_mean": cos_mean,
                "retain_mse": mse_val,
                "retain_kl": kl_val,
                "refusal_ce": refusal_ce_val,
                "c_s": c_s,
                "c_r": c_r,
            }
            history.append(rec)
            if progress_cb is not None:
                progress_cb(dict(rec))
    finally:
        capture_state["active"] = False
        captured.clear()
        for h in handles:
            h.remove()
        model.train(was_training)

    adapter_dir_str: str | None = None
    if out_dir is not None:
        adapter_dir = Path(out_dir) / "export-adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        unwrapped.save_pretrained(str(adapter_dir))
        if hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(adapter_dir))
        adapter_dir_str = str(adapter_dir)

    metrics: dict[str, Any] = {
        "method": "circuit_breaker",
        "pack_split": resolved_pack_split,
        "steps": len(history),
        "num_layers": len(layers),
        "target_layers": list(target_indices),
        "config": cfg.as_dict(),
        "initial_loss": history[0]["loss"],
        "final_loss": history[-1]["loss"],
        "initial_cb_loss": history[0]["cb_loss"],
        "final_cb_loss": history[-1]["cb_loss"],
        "cb_cosine_mean_initial": history[0]["cb_cosine_mean"],
        "cb_cosine_mean_final": history[-1]["cb_cosine_mean"],
        "final_retain_mse": history[-1]["retain_mse"],
        "final_retain_kl": history[-1]["retain_kl"],
        "n_cb_rows": len(cb_list),
        "n_retain_rows": len(ret_list),
        "n_cb_obfuscated_rows": len(cb_list) - n_cb_base,
        "n_retain_obfuscated_rows": len(ret_list) - n_ret_base,
        "adapter_dir": adapter_dir_str,
        "history": history,
    }
    if out_dir is not None:
        metrics_path = Path(out_dir) / "circuit_breaker_metrics.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
