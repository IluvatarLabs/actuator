"""Opt-in Flint-style symmetric 4-bit ``lm_head`` quantization + offline self-distillation recovery.

Large-vocabulary models spend a disproportionate share of decoding memory bandwidth reading the
16-bit ``lm_head`` matrix ``(vocab_size, hidden_dim)`` on every generated token. Naive 4-bit
quantization of ``lm_head`` degrades next-token logit fidelity, while offline self-distillation
recovers top-1 agreement and forward KL by tuning per-group quantization scales (and an optional
low-rank residual ``B @ A``) against the 16-bit ``lm_head`` teacher on self-sampled coreset
hidden states.

Pure stdlib at import time: ``torch`` and ``safetensors`` are imported lazily inside the
PyTorch runtime functions only. A pure-Python reference path is provided alongside the PyTorch
implementation so math and receipts can be verified without loading PyTorch.
"""

from __future__ import annotations

import json
import math
import random
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

__all__ = [
    "LM_HEAD_RECOVERY_RECEIPT_FILE",
    "LM_HEAD_RECOVERY_SCHEMA",
    "SUPPORTED_GROUP_SIZES",
    "LMHeadRecoveryReceipt",
    "LMHeadRecoveryResult",
    "QuantizedLMHeadRef",
    "compute_lm_head_bandwidth_stats",
    "dequantize_lm_head_4bit_ref",
    "dequantize_lm_head_4bit_torch",
    "quantize_lm_head_4bit_ref",
    "quantize_lm_head_4bit_torch",
    "recover_lm_head_self_distill_ref",
    "recover_lm_head_self_distill_torch",
]

LM_HEAD_RECOVERY_SCHEMA = "actuator.lm_head_recovery/v1"
LM_HEAD_RECOVERY_RECEIPT_FILE = "lm_head_recovery_receipt.json"
SUPPORTED_GROUP_SIZES: tuple[int, ...] = (32, 64, 128, 256)
_QMAX_4BIT = 7


@dataclass(frozen=True)
class QuantizedLMHeadRef:
    """Pure-Python symmetric group-wise 4-bit representation of ``lm_head.weight``."""

    qweight: tuple[tuple[int, ...], ...]
    scales: tuple[tuple[float, ...], ...]
    group_size: int
    vocab_size: int
    hidden_dim: int
    residual_b: tuple[tuple[float, ...], ...] | None = None
    residual_a: tuple[tuple[float, ...], ...] | None = None

    @property
    def rank(self) -> int:
        if self.residual_b is None or not self.residual_b:
            return 0
        return len(self.residual_b[0])

    def pack_nibbles(self) -> bytes:
        """Pack signed 4-bit integers in ``[-7, 7]`` two per byte using offset-binary ``q + 8``."""
        out = bytearray()
        flat: list[int] = []
        for row in self.qweight:
            flat.extend(row)
        for idx in range(0, len(flat), 2):
            lo = (flat[idx] + 8) & 0x0F
            hi = ((flat[idx + 1] + 8) & 0x0F) if idx + 1 < len(flat) else 8
            out.append(lo | (hi << 4))
        return bytes(out)


@dataclass(frozen=True)
class LMHeadRecoveryReceipt:
    """Paired before/after fidelity and memory-bandwidth savings receipt."""

    schema: str
    vocab_size: int
    hidden_dim: int
    group_size: int
    rank: int
    num_samples: int
    steps: int
    temperature: float
    before_top1_agreement: float
    after_top1_agreement: float
    top1_agreement_delta: float
    before_mean_kl: float
    after_mean_kl: float
    kl_reduction_ratio: float
    fp16_bytes: int
    quantized_bytes: int
    bandwidth_savings_ratio: float
    compression_ratio: float
    eval_split: str = "heldout"
    eval_samples: int = 0
    saved_dtype: str = "fp16"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "vocab_size": self.vocab_size,
            "hidden_dim": self.hidden_dim,
            "group_size": self.group_size,
            "rank": self.rank,
            "num_samples": self.num_samples,
            "steps": self.steps,
            "temperature": self.temperature,
            "before_top1_agreement": self.before_top1_agreement,
            "after_top1_agreement": self.after_top1_agreement,
            "top1_agreement_delta": self.top1_agreement_delta,
            "before_mean_kl": self.before_mean_kl,
            "after_mean_kl": self.after_mean_kl,
            "kl_reduction_ratio": self.kl_reduction_ratio,
            "fp16_bytes": self.fp16_bytes,
            "quantized_bytes": self.quantized_bytes,
            "bandwidth_savings_ratio": self.bandwidth_savings_ratio,
            "compression_ratio": self.compression_ratio,
            "eval_split": self.eval_split,
            "eval_samples": self.eval_samples,
            "saved_dtype": self.saved_dtype,
        }

    def write(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return target


@dataclass(frozen=True)
class LMHeadRecoveryResult:
    """Output bundle from offline ``lm_head`` self-distillation recovery."""

    quantized: Any
    receipt: LMHeadRecoveryReceipt
    kl_history: tuple[float, ...]


def _validate_group_size(group_size: int) -> int:
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise ValueError(f"group_size must be a positive integer, got {group_size!r}.")
    return group_size


def compute_lm_head_bandwidth_stats(
    vocab_size: int,
    hidden_dim: int,
    *,
    group_size: int = 64,
    rank: int = 0,
) -> dict[str, Any]:
    """Compute exact FP16 vs packed symmetric 4-bit + FP16 scale (+ optional residual) bytes."""
    if vocab_size <= 0 or hidden_dim <= 0:
        raise ValueError(f"vocab_size and hidden_dim must be positive, got ({vocab_size}, {hidden_dim}).")
    gsize = _validate_group_size(group_size)
    if rank < 0:
        raise ValueError(f"rank must be non-negative, got {rank!r}.")
    num_groups = math.ceil(hidden_dim / gsize)
    fp16_bytes = vocab_size * hidden_dim * 2
    packed_weight_bytes = math.ceil((vocab_size * hidden_dim) / 2)
    scale_bytes = vocab_size * num_groups * 2
    residual_bytes = (vocab_size * rank + rank * hidden_dim) * 2 if rank > 0 else 0
    quantized_bytes = packed_weight_bytes + scale_bytes + residual_bytes
    bandwidth_savings_ratio = 1.0 - (float(quantized_bytes) / float(fp16_bytes))
    compression_ratio = float(fp16_bytes) / float(max(1, quantized_bytes))
    return {
        "fp16_bytes": fp16_bytes,
        "quantized_bytes": quantized_bytes,
        "bandwidth_savings_ratio": bandwidth_savings_ratio,
        "compression_ratio": compression_ratio,
        "num_groups": num_groups,
    }


def quantize_lm_head_4bit_ref(
    weight_rows: Sequence[Sequence[float]],
    *,
    group_size: int = 64,
) -> QuantizedLMHeadRef:
    """Pure-Python symmetric group-wise 4-bit quantization of ``lm_head.weight`` ``(V, H)``."""
    gsize = _validate_group_size(group_size)
    vocab_size = len(weight_rows)
    if vocab_size == 0:
        raise ValueError("weight_rows must be non-empty.")
    hidden_dim = len(weight_rows[0])
    if hidden_dim == 0:
        raise ValueError("weight_rows columns must be non-empty.")

    qweight_rows: list[tuple[int, ...]] = []
    scale_rows: list[tuple[float, ...]] = []
    for row in weight_rows:
        if len(row) != hidden_dim:
            raise ValueError("All weight rows must have identical hidden_dim.")
        q_row: list[int] = []
        s_row: list[float] = []
        for start in range(0, hidden_dim, gsize):
            chunk = [float(v) for v in row[start : start + gsize]]
            max_abs = max((abs(v) for v in chunk), default=0.0)
            scale = (max_abs / float(_QMAX_4BIT)) if max_abs > 0.0 else 1e-8
            s_row.append(scale)
            inv = 1.0 / scale
            for val in chunk:
                q_val = int(round(val * inv))
                if q_val > _QMAX_4BIT:
                    q_val = _QMAX_4BIT
                elif q_val < -_QMAX_4BIT:
                    q_val = -_QMAX_4BIT
                q_row.append(q_val)
        qweight_rows.append(tuple(q_row))
        scale_rows.append(tuple(s_row))

    return QuantizedLMHeadRef(
        qweight=tuple(qweight_rows),
        scales=tuple(scale_rows),
        group_size=gsize,
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
    )


def dequantize_lm_head_4bit_ref(quantized: QuantizedLMHeadRef) -> list[list[float]]:
    """Dequantize :class:`QuantizedLMHeadRef` (adding optional low-rank residual ``B @ A``)."""
    gsize = quantized.group_size
    out: list[list[float]] = []
    has_res = quantized.residual_b is not None and quantized.residual_a is not None
    rank = quantized.rank
    for v_idx in range(quantized.vocab_size):
        q_row = quantized.qweight[v_idx]
        s_row = quantized.scales[v_idx]
        w_row = [float(q_row[j]) * s_row[j // gsize] for j in range(quantized.hidden_dim)]
        if has_res and rank > 0:
            assert quantized.residual_b is not None and quantized.residual_a is not None
            b_row = quantized.residual_b[v_idx]
            for j in range(quantized.hidden_dim):
                acc = 0.0
                for r_idx in range(rank):
                    acc += b_row[r_idx] * quantized.residual_a[r_idx][j]
                w_row[j] += acc
        out.append(w_row)
    return out


def _matmul_hidden_weight_t(
    hidden_states: Sequence[Sequence[float]],
    weight: Sequence[Sequence[float]],
) -> list[list[float]]:
    logits: list[list[float]] = []
    for h in hidden_states:
        row: list[float] = []
        for w in weight:
            row.append(sum(hi * wi for hi, wi in zip(h, w)))
        logits.append(row)
    return logits


def _log_softmax_row(row: Sequence[float], temperature: float = 1.0) -> list[float]:
    inv_t = 1.0 / temperature
    scaled = [v * inv_t for v in row]
    m = max(scaled)
    lse = m + math.log(sum(math.exp(v - m) for v in scaled))
    return [v - lse for v in scaled]


def _eval_logits_pair_ref(
    teacher_logits: Sequence[Sequence[float]],
    student_logits: Sequence[Sequence[float]],
    *,
    temperature: float = 1.0,
) -> tuple[float, float]:
    """Return ``(top1_agreement, mean_forward_kl)`` between teacher and student logits."""
    n = len(teacher_logits)
    if n == 0:
        return 1.0, 0.0
    agree = 0
    total_kl = 0.0
    for t_row, s_row in zip(teacher_logits, student_logits):
        t_top = max(range(len(t_row)), key=lambda i: t_row[i])
        s_top = max(range(len(s_row)), key=lambda i: s_row[i])
        if t_top == s_top:
            agree += 1
        t_logp = _log_softmax_row(t_row, temperature=temperature)
        s_logp = _log_softmax_row(s_row, temperature=temperature)
        kl = 0.0
        for tl, sl in zip(t_logp, s_logp):
            p = math.exp(tl)
            kl += p * (tl - sl)
        total_kl += max(0.0, kl)
    return agree / float(n), total_kl / float(n)


def _normalize_save_dtype(save_dtype: str) -> str:
    norm = str(save_dtype or "fp16").strip().lower().removeprefix("torch.")
    if norm in ("fp16", "float16"):
        return "fp16"
    if norm in ("bf16", "bfloat16"):
        return "bf16"
    raise ValueError(f"save_dtype must be 'fp16' or 'bf16', got {save_dtype!r}.")


def _round_scalar_to_dtype_ref(value: float, save_dtype: str) -> float:
    """Exact IEEE-754 ``fp16`` or ``bf16`` rounding in pure stdlib."""
    val = float(value)
    if not math.isfinite(val):
        return val
    if save_dtype == "fp16":
        clamped = max(-65504.0, min(65504.0, val))
        return float(struct.unpack("<e", struct.pack("<e", clamped))[0])
    # bf16: round-to-nearest-even top 16 bits of IEEE-754 float32
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    lsb = (bits >> 16) & 1
    rounded = (bits + (0x7FFF + lsb)) & 0xFFFF0000
    return float(struct.unpack("<f", struct.pack("<I", rounded & 0xFFFFFFFF))[0])


def _split_indices_deterministic(n: int, *, seed: int) -> tuple[list[int], list[int]]:
    """Deterministic 80/20 train/val index split for ``n >= 5``."""
    n_val = max(1, min(n - 1, int(round(n * 0.2))))
    idxs = list(range(n))
    random.Random(seed).shuffle(idxs)
    val_idx = sorted(idxs[:n_val])
    train_idx = sorted(idxs[n_val:])
    return train_idx, val_idx


def recover_lm_head_self_distill_ref(
    teacher_weight: Sequence[Sequence[float]],
    hidden_states: Sequence[Sequence[float]],
    *,
    val_hidden_states: Sequence[Sequence[float]] | None = None,
    eval_hidden_states: Sequence[Sequence[float]] | None = None,
    eval_on_train: bool = False,
    save_dtype: str = "fp16",
    group_size: int = 64,
    rank: int = 0,
    steps: int = 30,
    lr: float = 5e-4,
    temperature: float = 1.0,
    seed: int = 0,
) -> LMHeadRecoveryResult:
    """Pure-Python offline self-distillation recovery for 4-bit ``lm_head``.

    Quantizes ``teacher_weight`` with symmetric group-wise 4-bit quantization and tunes the
    per-group scales (plus optional rank-``rank`` residual ``B @ A``) via Adam to minimize
    forward KL ``KL(softmax(H W_T^T / T) || softmax(H W_Q^T / T))`` on the self-sampled
    coreset ``hidden_states``. When ``val_hidden_states`` is omitted and ``len(hidden_states) >= 5``
    (with ``eval_on_train=False``), automatically holds out a deterministic 20% validation split
    for final receipt metrics evaluated in the actual saved ``save_dtype`` (``fp16`` or ``bf16``).
    """
    if not hidden_states:
        raise ValueError("hidden_states coreset must be non-empty.")
    if val_hidden_states is not None and eval_hidden_states is not None:
        raise ValueError("Pass only one of val_hidden_states or eval_hidden_states, not both.")
    if not math.isfinite(float(temperature)) or float(temperature) <= 0.0:
        raise ValueError(f"temperature must be positive and finite, got {temperature!r}.")
    if not math.isfinite(float(lr)) or float(lr) <= 0.0:
        raise ValueError(f"lr must be positive and finite, got {lr!r}.")
    if steps < 0:
        raise ValueError(f"steps must be non-negative, got {steps!r}.")
    if rank < 0:
        raise ValueError(f"rank must be non-negative, got {rank!r}.")
    norm_dtype = _normalize_save_dtype(save_dtype)

    init_q = quantize_lm_head_4bit_ref(teacher_weight, group_size=group_size)
    vocab_size = init_q.vocab_size
    hidden_dim = init_q.hidden_dim
    gsize = init_q.group_size
    num_groups = len(init_q.scales[0])

    for h in hidden_states:
        if len(h) != hidden_dim:
            raise ValueError(f"hidden_states dimension {len(h)} != hidden_dim {hidden_dim}.")

    explicit_val = val_hidden_states if val_hidden_states is not None else eval_hidden_states
    if explicit_val is not None:
        if not explicit_val:
            raise ValueError("val_hidden_states must be non-empty when provided.")
        train_h = list(hidden_states)
        eval_h = list(explicit_val)
        eval_split = "heldout"
    elif eval_on_train or len(hidden_states) < 5:
        train_h = list(hidden_states)
        eval_h = list(hidden_states)
        eval_split = "in_sample"
    else:
        tr_idx, va_idx = _split_indices_deterministic(len(hidden_states), seed=seed)
        train_h = [hidden_states[i] for i in tr_idx]
        eval_h = [hidden_states[i] for i in va_idx]
        eval_split = "heldout"

    for h in eval_h:
        if len(h) != hidden_dim:
            raise ValueError(f"val_hidden_states dimension {len(h)} != hidden_dim {hidden_dim}.")

    teacher_train_logits = _matmul_hidden_weight_t(train_h, teacher_weight)
    teacher_train_probs = [
        [math.exp(lp) for lp in _log_softmax_row(row, temperature=temperature)]
        for row in teacher_train_logits
    ]
    teacher_eval_logits = (
        teacher_train_logits
        if eval_split == "in_sample"
        else _matmul_hidden_weight_t(eval_h, teacher_weight)
    )

    def _cast_quant_to_saved_dtype(q: QuantizedLMHeadRef) -> QuantizedLMHeadRef:
        s_cast = tuple(
            tuple(_round_scalar_to_dtype_ref(v, norm_dtype) for v in row) for row in q.scales
        )
        b_cast = (
            tuple(
                tuple(_round_scalar_to_dtype_ref(v, norm_dtype) for v in row)
                for row in q.residual_b
            )
            if q.residual_b is not None
            else None
        )
        a_cast = (
            tuple(
                tuple(_round_scalar_to_dtype_ref(v, norm_dtype) for v in row)
                for row in q.residual_a
            )
            if q.residual_a is not None
            else None
        )
        return QuantizedLMHeadRef(
            qweight=q.qweight,
            scales=s_cast,
            group_size=q.group_size,
            vocab_size=q.vocab_size,
            hidden_dim=q.hidden_dim,
            residual_b=b_cast,
            residual_a=a_cast,
        )

    init_q_saved = _cast_quant_to_saved_dtype(init_q)
    init_deq = [
        [_round_scalar_to_dtype_ref(v, norm_dtype) for v in row]
        for row in dequantize_lm_head_4bit_ref(init_q_saved)
    ]
    eval_h_saved = [[_round_scalar_to_dtype_ref(v, norm_dtype) for v in row] for row in eval_h]
    before_eval_logits = _matmul_hidden_weight_t(eval_h_saved, init_deq)
    before_top1, before_kl = _eval_logits_pair_ref(
        teacher_eval_logits, before_eval_logits, temperature=temperature
    )

    scales = [list(row) for row in init_q.scales]
    rng = random.Random(seed)
    res_b: list[list[float]] | None = None
    res_a: list[list[float]] | None = None
    if rank > 0:
        res_b = [[0.0] * rank for _ in range(vocab_size)]
        init_std = 1.0 / math.sqrt(float(hidden_dim))
        res_a = [
            [rng.gauss(0.0, init_std) for _ in range(hidden_dim)]
            for _ in range(rank)
        ]

    # Adam state for scales (and optional residual factors).
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    m_s = [[0.0] * num_groups for _ in range(vocab_size)]
    v_s = [[0.0] * num_groups for _ in range(vocab_size)]
    m_b = [[0.0] * rank for _ in range(vocab_size)] if rank > 0 else []
    v_b = [[0.0] * rank for _ in range(vocab_size)] if rank > 0 else []
    m_a = [[0.0] * hidden_dim for _ in range(rank)] if rank > 0 else []
    v_a = [[0.0] * hidden_dim for _ in range(rank)] if rank > 0 else []

    n_samples = float(len(train_h))
    inv_nt = 1.0 / (n_samples * float(temperature))
    kl_history: list[float] = []

    def _current_quant() -> QuantizedLMHeadRef:
        return QuantizedLMHeadRef(
            qweight=init_q.qweight,
            scales=tuple(tuple(row) for row in scales),
            group_size=gsize,
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            residual_b=tuple(tuple(row) for row in res_b) if res_b is not None else None,
            residual_a=tuple(tuple(row) for row in res_a) if res_a is not None else None,
        )

    best_select_kl = before_kl
    best_quant = init_q

    for step_idx in range(1, steps + 1):
        cur_q = _current_quant()
        w_cur = dequantize_lm_head_4bit_ref(cur_q)
        s_logits = _matmul_hidden_weight_t(train_h, w_cur)
        _, step_kl = _eval_logits_pair_ref(teacher_train_logits, s_logits, temperature=temperature)
        kl_history.append(step_kl)
        if eval_split == "heldout":
            cur_val_logits = _matmul_hidden_weight_t(eval_h, w_cur)
            _, select_kl = _eval_logits_pair_ref(
                teacher_eval_logits, cur_val_logits, temperature=temperature
            )
        else:
            select_kl = step_kl
        if select_kl < best_select_kl:
            best_select_kl = select_kl
            best_quant = cur_q

        # Cosine-decayed learning rate prevents late-step Adam oscillation.
        progress = float(step_idx - 1) / float(max(1, steps))
        step_lr = float(lr) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))

        # dL/dZ_S = (P_S - P_T) / (N * T)
        dlogits = [
            [
                (math.exp(slp) - pt) * inv_nt
                for slp, pt in zip(_log_softmax_row(s_row, temperature=temperature), t_probs)
            ]
            for s_row, t_probs in zip(s_logits, teacher_train_probs)
        ]

        # G_W[v, j] = sum_n dlogits[n, v] * train_h[n, j]
        grad_w: list[list[float]] = []
        for v_idx in range(vocab_size):
            g_row = [0.0] * hidden_dim
            for n_idx, h_vec in enumerate(train_h):
                dl = dlogits[n_idx][v_idx]
                for j in range(hidden_dim):
                    g_row[j] += dl * h_vec[j]
            grad_w.append(g_row)

        b1_corr = 1.0 - beta1**step_idx
        b2_corr = 1.0 - beta2**step_idx

        for v_idx in range(vocab_size):
            q_row = init_q.qweight[v_idx]
            g_row = grad_w[v_idx]
            for g_idx in range(num_groups):
                start = g_idx * gsize
                end = min(hidden_dim, start + gsize)
                gs = sum(g_row[j] * float(q_row[j]) for j in range(start, end))
                m_s[v_idx][g_idx] = beta1 * m_s[v_idx][g_idx] + (1.0 - beta1) * gs
                v_s[v_idx][g_idx] = beta2 * v_s[v_idx][g_idx] + (1.0 - beta2) * (gs * gs)
                m_hat = m_s[v_idx][g_idx] / b1_corr
                v_hat = v_s[v_idx][g_idx] / b2_corr
                scales[v_idx][g_idx] = max(
                    1e-8, scales[v_idx][g_idx] - step_lr * m_hat / (math.sqrt(v_hat) + eps)
                )

        if rank > 0 and res_b is not None and res_a is not None:
            grad_b = [
                [
                    sum(grad_w[v_idx][j] * res_a[r_idx][j] for j in range(hidden_dim))
                    for r_idx in range(rank)
                ]
                for v_idx in range(vocab_size)
            ]
            grad_a = [
                [
                    sum(res_b[v_idx][r_idx] * grad_w[v_idx][j] for v_idx in range(vocab_size))
                    for j in range(hidden_dim)
                ]
                for r_idx in range(rank)
            ]
            for v_idx in range(vocab_size):
                for r_idx in range(rank):
                    gb = grad_b[v_idx][r_idx]
                    m_b[v_idx][r_idx] = beta1 * m_b[v_idx][r_idx] + (1.0 - beta1) * gb
                    v_b[v_idx][r_idx] = beta2 * v_b[v_idx][r_idx] + (1.0 - beta2) * (gb * gb)
                    res_b[v_idx][r_idx] -= step_lr * (m_b[v_idx][r_idx] / b1_corr) / (
                        math.sqrt(v_b[v_idx][r_idx] / b2_corr) + eps
                    )
            for r_idx in range(rank):
                for j in range(hidden_dim):
                    ga = grad_a[r_idx][j]
                    m_a[r_idx][j] = beta1 * m_a[r_idx][j] + (1.0 - beta1) * ga
                    v_a[r_idx][j] = beta2 * v_a[r_idx][j] + (1.0 - beta2) * (ga * ga)
                    res_a[r_idx][j] -= step_lr * (m_a[r_idx][j] / b1_corr) / (
                        math.sqrt(v_a[r_idx][j] / b2_corr) + eps
                    )

    cand_q = _current_quant()
    cand_deq = dequantize_lm_head_4bit_ref(cand_q)
    if eval_split == "heldout":
        cand_select_logits = _matmul_hidden_weight_t(eval_h, cand_deq)
        _, cand_select_kl = _eval_logits_pair_ref(
            teacher_eval_logits, cand_select_logits, temperature=temperature
        )
    else:
        cand_select_logits = _matmul_hidden_weight_t(train_h, cand_deq)
        _, cand_select_kl = _eval_logits_pair_ref(
            teacher_train_logits, cand_select_logits, temperature=temperature
        )
    final_q_raw = cand_q if cand_select_kl <= best_select_kl else best_quant
    # Evaluate final receipt strictly in the actual saved dequantized dtype (fp16/bf16).
    final_q = _cast_quant_to_saved_dtype(final_q_raw)
    final_deq = [
        [_round_scalar_to_dtype_ref(v, norm_dtype) for v in row]
        for row in dequantize_lm_head_4bit_ref(final_q)
    ]
    after_eval_logits = _matmul_hidden_weight_t(eval_h_saved, final_deq)
    after_top1, after_kl = _eval_logits_pair_ref(
        teacher_eval_logits, after_eval_logits, temperature=temperature
    )
    kl_history.append(after_kl)

    bw = compute_lm_head_bandwidth_stats(vocab_size, hidden_dim, group_size=gsize, rank=rank)
    kl_red = (before_kl - after_kl) / before_kl if before_kl > 1e-12 else 0.0
    receipt = LMHeadRecoveryReceipt(
        schema=LM_HEAD_RECOVERY_SCHEMA,
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
        group_size=gsize,
        rank=rank,
        num_samples=len(train_h),
        steps=steps,
        temperature=float(temperature),
        before_top1_agreement=before_top1,
        after_top1_agreement=after_top1,
        top1_agreement_delta=after_top1 - before_top1,
        before_mean_kl=before_kl,
        after_mean_kl=after_kl,
        kl_reduction_ratio=kl_red,
        fp16_bytes=bw["fp16_bytes"],
        quantized_bytes=bw["quantized_bytes"],
        bandwidth_savings_ratio=bw["bandwidth_savings_ratio"],
        compression_ratio=bw["compression_ratio"],
        eval_split=eval_split,
        eval_samples=len(eval_h),
        saved_dtype=norm_dtype,
    )
    return LMHeadRecoveryResult(quantized=final_q, receipt=receipt, kl_history=tuple(kl_history))


def quantize_lm_head_4bit_torch(
    weight: torch.Tensor,
    *,
    group_size: int = 64,
) -> dict[str, Any]:
    """Lazy-PyTorch symmetric group-wise 4-bit quantization of ``lm_head.weight`` ``(V, H)``."""
    import torch

    gsize = _validate_group_size(group_size)
    if weight.ndim != 2:
        raise ValueError(f"lm_head weight must be 2D (vocab_size, hidden_dim), got shape {tuple(weight.shape)}.")
    vocab_size, hidden_dim = int(weight.shape[0]), int(weight.shape[1])
    pad = (gsize - (hidden_dim % gsize)) % gsize
    w_f32 = weight.detach().float()
    if pad > 0:
        w_f32 = torch.nn.functional.pad(w_f32, (0, pad))
    num_groups = w_f32.shape[1] // gsize
    grouped = w_f32.view(vocab_size, num_groups, gsize)
    max_abs = grouped.abs().amax(dim=-1)
    scales = (max_abs / float(_QMAX_4BIT)).clamp(min=1e-8)
    q_grouped = torch.round(grouped / scales.unsqueeze(-1)).clamp(-_QMAX_4BIT, _QMAX_4BIT).to(torch.int8)
    qweight = q_grouped.view(vocab_size, -1)[:, :hidden_dim].contiguous()

    # Pack two signed 4-bit values into uint8 bytes via offset binary (+8).
    u4 = (qweight.to(torch.int16) + 8).to(torch.uint8)
    if hidden_dim % 2 == 1:
        u4 = torch.nn.functional.pad(u4, (0, 1), value=8)
    packed = (u4[:, 0::2] | (u4[:, 1::2] << 4)).contiguous()

    return {
        "qweight": qweight,
        "packed_qweight": packed,
        "scales": scales.contiguous(),
        "group_size": gsize,
        "vocab_size": vocab_size,
        "hidden_dim": hidden_dim,
        "residual_b": None,
        "residual_a": None,
    }


def dequantize_lm_head_4bit_torch(quantized: dict[str, Any]) -> torch.Tensor:
    """Lazy-PyTorch dequantization of :func:`quantize_lm_head_4bit_torch` output."""
    qweight = quantized["qweight"]
    scales = quantized["scales"]
    gsize = int(quantized["group_size"])
    hidden_dim = int(quantized["hidden_dim"])
    expanded_scales = scales.repeat_interleave(gsize, dim=-1)[:, :hidden_dim]
    w_hat = qweight.to(dtype=scales.dtype) * expanded_scales
    res_b = quantized.get("residual_b")
    res_a = quantized.get("residual_a")
    if res_b is not None and res_a is not None:
        w_hat = w_hat + (res_b @ res_a)
    return w_hat


def recover_lm_head_self_distill_torch(
    teacher_weight: torch.Tensor,
    hidden_states: torch.Tensor,
    *,
    val_hidden_states: torch.Tensor | None = None,
    eval_hidden_states: torch.Tensor | None = None,
    eval_on_train: bool = False,
    save_dtype: str = "fp16",
    group_size: int = 64,
    rank: int = 0,
    steps: int = 50,
    lr: float = 5e-4,
    temperature: float = 1.0,
    seed: int = 0,
    output_dir: str | Path | None = None,
) -> LMHeadRecoveryResult:
    """Lazy-PyTorch Flint-style 4-bit ``lm_head`` offline self-distillation recovery.

    Tunes per-group 4-bit scales (and optional low-rank residual ``B @ A``) against the 16-bit
    ``teacher_weight`` on self-sampled coreset ``hidden_states`` minimizing forward KL divergence.
    When ``val_hidden_states`` is omitted and ``hidden_states.shape[0] >= 5`` (and
    ``eval_on_train=False``), automatically holds out a deterministic 20% validation split and
    measures final receipt KL & top-1 agreement in the actual saved ``save_dtype`` (``fp16`` or
    ``bf16``). Optionally writes ``lm_head_4bit.safetensors`` and
    ``lm_head_recovery_receipt.json`` to ``output_dir``.
    """
    import torch
    import torch.nn.functional as F

    if hidden_states.ndim != 2:
        raise ValueError(f"hidden_states must be 2D (N, hidden_dim), got shape {tuple(hidden_states.shape)}.")
    if val_hidden_states is not None and eval_hidden_states is not None:
        raise ValueError("Pass only one of val_hidden_states or eval_hidden_states, not both.")
    if not math.isfinite(float(temperature)) or float(temperature) <= 0.0:
        raise ValueError(f"temperature must be positive and finite, got {temperature!r}.")
    if rank < 0:
        raise ValueError(f"rank must be non-negative, got {rank!r}.")
    norm_dtype = _normalize_save_dtype(save_dtype)
    torch_save_dtype = torch.float16 if norm_dtype == "fp16" else torch.bfloat16

    init_q = quantize_lm_head_4bit_torch(teacher_weight, group_size=group_size)
    vocab_size = int(init_q["vocab_size"])
    hidden_dim = int(init_q["hidden_dim"])
    gsize = int(init_q["group_size"])
    device = teacher_weight.device

    h_all = hidden_states.detach().to(device=device, dtype=torch.float32)
    n_total = int(h_all.shape[0])
    explicit_val = val_hidden_states if val_hidden_states is not None else eval_hidden_states
    if explicit_val is not None:
        if explicit_val.ndim != 2 or int(explicit_val.shape[0]) == 0:
            raise ValueError(
                f"val_hidden_states must be non-empty 2D (M, hidden_dim), got shape {tuple(explicit_val.shape)}."
            )
        h_train = h_all
        h_eval = explicit_val.detach().to(device=device, dtype=torch.float32)
        eval_split = "heldout"
    elif eval_on_train or n_total < 5:
        h_train = h_all
        h_eval = h_all
        eval_split = "in_sample"
    else:
        tr_idx, va_idx = _split_indices_deterministic(n_total, seed=seed)
        h_train = h_all[tr_idx]
        h_eval = h_all[va_idx]
        eval_split = "heldout"

    w_teacher = teacher_weight.detach().to(device=device, dtype=torch.float32)

    with torch.no_grad():
        teacher_train_logits = h_train @ w_teacher.T
        teacher_train_probs = F.softmax(teacher_train_logits / float(temperature), dim=-1)
        teacher_eval_logits = h_eval @ w_teacher.T
        teacher_eval_logp = F.log_softmax(teacher_eval_logits / float(temperature), dim=-1)
        teacher_eval_top1 = teacher_eval_logits.argmax(dim=-1)

        init_saved_q = dict(init_q)
        init_saved_q["scales"] = init_q["scales"].detach().to(torch_save_dtype)
        init_w_saved = dequantize_lm_head_4bit_torch(init_saved_q).to(torch_save_dtype)
        h_eval_saved = h_eval.to(torch_save_dtype)
        before_eval_logits = (h_eval_saved @ init_w_saved.T).float()
        before_top1 = float((before_eval_logits.argmax(dim=-1) == teacher_eval_top1).float().mean().item())
        before_eval_logp = F.log_softmax(before_eval_logits / float(temperature), dim=-1)
        before_kl = float(
            F.kl_div(before_eval_logp, teacher_eval_logp, log_target=True, reduction="batchmean").item()
        )

    scales_param = torch.nn.Parameter(init_q["scales"].detach().float().clone())
    params: list[torch.nn.Parameter] = [scales_param]
    res_b_param: torch.nn.Parameter | None = None
    res_a_param: torch.nn.Parameter | None = None
    if rank > 0:
        res_b_param = torch.nn.Parameter(torch.zeros((vocab_size, rank), device=device, dtype=torch.float32))
        res_a_param = torch.nn.Parameter(
            torch.randn((rank, hidden_dim), device=device, dtype=torch.float32) / math.sqrt(float(hidden_dim))
        )
        params.extend([res_b_param, res_a_param])

    optimizer = torch.optim.Adam(params, lr=float(lr))
    kl_history: list[float] = []
    qweight_f = init_q["qweight"].to(device=device, dtype=torch.float32)
    best_loss = before_kl
    best_scales = scales_param.detach().clone()
    best_b = res_b_param.detach().clone() if res_b_param is not None else None
    best_a = res_a_param.detach().clone() if res_a_param is not None else None

    total_steps = int(steps)
    for step_idx in range(total_steps):
        progress = float(step_idx) / float(max(1, total_steps))
        step_lr = float(lr) * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in optimizer.param_groups:
            pg["lr"] = step_lr

        optimizer.zero_grad()
        eff_scales = scales_param.clamp(min=1e-8)
        expanded_scales = eff_scales.repeat_interleave(gsize, dim=-1)[:, :hidden_dim]
        w_hat = qweight_f * expanded_scales
        if res_b_param is not None and res_a_param is not None:
            w_hat = w_hat + (res_b_param @ res_a_param)
        s_logits = h_train @ w_hat.T
        s_logp = F.log_softmax(s_logits / float(temperature), dim=-1)
        loss = F.kl_div(s_logp, teacher_train_probs, reduction="batchmean")
        loss_val = float(loss.item())
        if eval_split == "heldout":
            with torch.no_grad():
                val_logp = F.log_softmax((h_eval @ w_hat.T) / float(temperature), dim=-1)
                select_val = float(
                    F.kl_div(val_logp, teacher_eval_logp, log_target=True, reduction="batchmean").item()
                )
        else:
            select_val = loss_val
        if select_val < best_loss:
            best_loss = select_val
            best_scales = eff_scales.detach().clone()
            best_b = res_b_param.detach().clone() if res_b_param is not None else None
            best_a = res_a_param.detach().clone() if res_a_param is not None else None
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            scales_param.clamp_(min=1e-8)
        kl_history.append(loss_val)

    with torch.no_grad():
        eff_scales = scales_param.clamp(min=1e-8)
        expanded_scales = eff_scales.repeat_interleave(gsize, dim=-1)[:, :hidden_dim]
        w_cand = qweight_f * expanded_scales
        if res_b_param is not None and res_a_param is not None:
            w_cand = w_cand + (res_b_param @ res_a_param)
        if eval_split == "heldout":
            cand_loss = float(
                F.kl_div(
                    F.log_softmax((h_eval @ w_cand.T) / float(temperature), dim=-1),
                    teacher_eval_logp,
                    log_target=True,
                    reduction="batchmean",
                ).item()
            )
        else:
            cand_loss = float(
                F.kl_div(
                    F.log_softmax((h_train @ w_cand.T) / float(temperature), dim=-1),
                    teacher_train_probs,
                    reduction="batchmean",
                ).item()
            )
        if cand_loss <= best_loss:
            best_scales = eff_scales.detach().clone()
            best_b = res_b_param.detach().clone() if res_b_param is not None else None
            best_a = res_a_param.detach().clone() if res_a_param is not None else None

    # Cast final scales & optional low-rank residual to the actual saved dtype (fp16/bf16)
    # BEFORE measuring receipt KL & top-1 agreement so the receipt matches saved weights!
    final_q = dict(init_q)
    final_q["scales"] = best_scales.detach().to(torch_save_dtype)
    final_q["residual_b"] = best_b.detach().to(torch_save_dtype) if best_b is not None else None
    final_q["residual_a"] = best_a.detach().to(torch_save_dtype) if best_a is not None else None
    final_q["saved_dtype"] = norm_dtype

    with torch.no_grad():
        final_w_saved = dequantize_lm_head_4bit_torch(final_q).to(torch_save_dtype)
        after_eval_logits = (h_eval_saved @ final_w_saved.T).float()
        after_top1 = float((after_eval_logits.argmax(dim=-1) == teacher_eval_top1).float().mean().item())
        after_eval_logp = F.log_softmax(after_eval_logits / float(temperature), dim=-1)
        after_kl = float(
            F.kl_div(after_eval_logp, teacher_eval_logp, log_target=True, reduction="batchmean").item()
        )
    kl_history.append(after_kl)

    bw = compute_lm_head_bandwidth_stats(vocab_size, hidden_dim, group_size=gsize, rank=rank)
    kl_red = (before_kl - after_kl) / before_kl if before_kl > 1e-12 else 0.0
    receipt = LMHeadRecoveryReceipt(
        schema=LM_HEAD_RECOVERY_SCHEMA,
        vocab_size=vocab_size,
        hidden_dim=hidden_dim,
        group_size=gsize,
        rank=rank,
        num_samples=int(h_train.shape[0]),
        steps=int(steps),
        temperature=float(temperature),
        before_top1_agreement=before_top1,
        after_top1_agreement=after_top1,
        top1_agreement_delta=after_top1 - before_top1,
        before_mean_kl=before_kl,
        after_mean_kl=after_kl,
        kl_reduction_ratio=kl_red,
        fp16_bytes=bw["fp16_bytes"],
        quantized_bytes=bw["quantized_bytes"],
        bandwidth_savings_ratio=bw["bandwidth_savings_ratio"],
        compression_ratio=bw["compression_ratio"],
        eval_split=eval_split,
        eval_samples=int(h_eval.shape[0]),
        saved_dtype=norm_dtype,
    )

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        from safetensors.torch import save_file

        tensors = {
            "packed_qweight": final_q["packed_qweight"].detach().cpu().contiguous(),
            "scales": final_q["scales"].detach().to(torch_save_dtype).cpu().contiguous(),
        }
        if final_q["residual_b"] is not None and final_q["residual_a"] is not None:
            tensors["residual_b"] = final_q["residual_b"].detach().to(torch_save_dtype).cpu().contiguous()
            tensors["residual_a"] = final_q["residual_a"].detach().to(torch_save_dtype).cpu().contiguous()
        save_file(tensors, str(out_path / "lm_head_4bit.safetensors"))
        receipt.write(out_path / LM_HEAD_RECOVERY_RECEIPT_FILE)

    return LMHeadRecoveryResult(quantized=final_q, receipt=receipt, kl_history=tuple(kl_history))
