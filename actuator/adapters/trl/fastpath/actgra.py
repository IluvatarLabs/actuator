"""Clean-room Apache-2.0 ActGRA low-memory full-weight optimizer and BF16 rounding remainder.

Implements activation-fitted gradient projection with compact stochastic rounding remainders
for full-weight BF16 training on single and multi-GPU DDP CUDA setups:

- :class:`RoundingRemainder`: stores 4-bit (packed bias-8 nibbles, 0.5 bytes/param) or 8-bit
  (signed INT8, 1.0 byte/param) stochastic rounding remainders alongside BF16 weights and applies
  low-rank updates with FP32 decoupled weight decay in bounded row chunks using 100% branchless
  ``torch.where`` arithmetic (zero device-to-host synchronizations per step).
- :func:`prepare_actgra_model`: discovers text decoder stacks generically via
  :func:`~actuator.adapters.trl.fastpath.compile._find_layer_lists`, validates native BF16
  support, excludes MoE routers and non-text towers, refuses unsupported 3D stacked expert
  parameters, and freezes projected linear weights plus input/output embeddings *before*
  ``fastpath.install()`` so ``fused_loss`` remains active.
- :class:`ActGRAOptimizer`: real ``torch.optim.Optimizer`` subclass with zero module-tree
  mutation (binds projected ``nn.Linear.forward`` via ``types.MethodType``), checkpoint-safe
  custom autograd (:class:`_ActGRALinearFn` saving only projected activations ``x_proj``),
  periodic Gaussian-sketch QR basis refitting with momentum transport, direct FP32-master AdamW
  for small 1D/convolution parameters reading live ``param_groups``, ``weights_only=True``
  safe checkpoint state, and a unified gradient protocol consumed by :class:`_ActGRATrainerMixin`,
  :mod:`~actuator.adapters.trl.fastpath.step`, and :mod:`~actuator.control.safety`.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
import inspect
import math
import os
import types
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from actuator.adapters.trl.fastpath.compile import _TEXT_EMBEDDINGS, _find_layer_lists, _in_tower
from actuator.adapters.trl.rl_stability import (
    _discover_moe_routers,
    is_moe_model,
    is_moe_router_name,
)
from actuator.errors import ActuatorRefusal

__all__ = [
    "ACTGRA_DEFAULT_BETAS",
    "ACTGRA_DEFAULT_CHUNK_ROWS",
    "ACTGRA_DEFAULT_EPS",
    "ACTGRA_DEFAULT_MIN_SKETCH_TOKENS",
    "ACTGRA_DEFAULT_RANK",
    "ACTGRA_DEFAULT_REFRESH",
    "ACTGRA_DEFAULT_REMAINDER_BITS",
    "ActGRAConfig",
    "ActGRAOptimizer",
    "RoundingRemainder",
    "make_actgra_trainer_class",
    "prepare_actgra_model",
    "uninstall_actgra",
    "unwrap_actgra_optimizer",
]

ACTGRA_DEFAULT_RANK = 128
ACTGRA_DEFAULT_REFRESH = 8
ACTGRA_DEFAULT_MIN_SKETCH_TOKENS = 4096
ACTGRA_DEFAULT_REMAINDER_BITS = 4
ACTGRA_DEFAULT_BETAS: tuple[float, float] = (0.9, 0.95)
ACTGRA_DEFAULT_EPS = 1e-8
ACTGRA_DEFAULT_CHUNK_ROWS = 1024

_SEED_MASK = 0x7FFF_FFFF_FFFF_FFFF
_UINT_MASK = 0xFFFF_FFFF_FFFF_FFFF
_SPLITMIX_GAMMA = 0x9E37_79B9_7F4A_7C15
_SPLITMIX_MUL_A = 0xBF58_476D_1CE4_E5B9
_SPLITMIX_MUL_B = 0x94D0_49BB_1331_11EB
_SPLITMIX_GAMMA_SIGNED = _SPLITMIX_GAMMA - (1 << 64)
_SPLITMIX_MUL_A_SIGNED = _SPLITMIX_MUL_A - (1 << 64)
_SPLITMIX_MUL_B_SIGNED = _SPLITMIX_MUL_B - (1 << 64)
_HALF_ULP_FLOOR = 1.1920929e-7
_ACTGRA_PREPARED_ATTR = "_actuator_actgra_prepared"
_ACTGRA_STATE_ATTR = "_actuator_actgra_state"
_ACTGRA_UNINSTALL_ATTR = "_actuator_actgra_uninstall"

_ACTGRA_TRAINER_CLASSES: dict[type, type] = {}


def _to_signed_int64(value: int) -> int:
    """Convert an unsigned 64-bit integer into its exact signed int64 two's-complement value."""
    masked = value & _UINT_MASK
    return masked - (1 << 64) if masked >= (1 << 63) else masked


def _splitmix_hash(state: int) -> int:
    """Pure-integer 64-bit SplitMix mixing function (exact mod 2^64)."""
    z = state & _UINT_MASK
    z = ((z ^ (z >> 30)) * _SPLITMIX_MUL_A) & _UINT_MASK
    z = ((z ^ (z >> 27)) * _SPLITMIX_MUL_B) & _UINT_MASK
    return (z ^ (z >> 31)) & _UINT_MASK


def _deterministic_uniform(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    base_key_signed: int,
    element_offset: int,
) -> torch.Tensor:
    """Generate hardware-independent uniform ``[0, 1)`` FP32 values via stateless SplitMix.

    Produces bit-identical draws on CPU and across CUDA GPUs with different SM counts,
    independent of thread-block launch geometry or row-chunking boundaries.
    """
    numel = 1
    for dim in shape:
        numel *= int(dim)
    if numel == 0:
        return torch.empty(shape, device=device, dtype=torch.float32)

    z = torch.arange(
        element_offset,
        element_offset + numel,
        device=device,
        dtype=torch.int64,
    )
    z.mul_(_SPLITMIX_GAMMA_SIGNED).add_(base_key_signed)
    tmp = z.bitwise_right_shift(30)
    tmp.bitwise_and_(0x3_FFFF_FFFF)
    z.bitwise_xor_(tmp)
    z.mul_(_SPLITMIX_MUL_A_SIGNED)
    tmp = z.bitwise_right_shift(27)
    tmp.bitwise_and_(0x1F_FFFF_FFFF)
    z.bitwise_xor_(tmp)
    z.mul_(_SPLITMIX_MUL_B_SIGNED)
    tmp = z.bitwise_right_shift(31)
    tmp.bitwise_and_(0x1_FFFF_FFFF)
    z.bitwise_xor_(tmp)
    del tmp
    out = z.bitwise_right_shift(40).bitwise_and_(0xFF_FFFF).to(torch.float32)
    out.mul_(1.0 / 16777216.0)
    return out.reshape(shape)


def _dist_world_size() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_world_size())
    return 1


def _dist_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank())
    return 0


def _env_world_size() -> int:
    world_size = _dist_world_size()
    if world_size > 1:
        return world_size
    raw = os.environ.get("WORLD_SIZE", "")
    try:
        parsed = int(raw)
    except ValueError:
        return 1
    return parsed if parsed > 1 else 1


def _supports_reduce_avg(tensor: torch.Tensor) -> bool:
    if tensor.device.type != "cuda" or not hasattr(torch.distributed.ReduceOp, "AVG"):
        return False
    return "nccl" in str(torch.distributed.get_backend()).lower()


def _unwrap_model(model: Any) -> Any:
    """Unwrap DDP and ``torch.compile`` wrappers via ``._orig_mod`` and ``.module``."""
    current = model
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        inner = getattr(current, "_orig_mod", None)
        if isinstance(inner, nn.Module):
            current = inner
            continue
        inner = getattr(current, "module", None)
        if isinstance(inner, nn.Module):
            current = inner
            continue
        break
    return current


def _check_not_bool(name: str, value: Any) -> None:
    if isinstance(value, bool):
        raise ValueError(f"ActGRAConfig.{name} cannot be a boolean, got {value!r}")


@dataclass(frozen=True)
class ActGRAConfig:
    """Validated configuration for :class:`ActGRAOptimizer`."""

    rank: int = ACTGRA_DEFAULT_RANK
    refresh: int = ACTGRA_DEFAULT_REFRESH
    min_sketch_tokens: int = ACTGRA_DEFAULT_MIN_SKETCH_TOKENS
    remainder_bits: int = ACTGRA_DEFAULT_REMAINDER_BITS
    lr: float = 1e-6
    betas: tuple[float, float] = ACTGRA_DEFAULT_BETAS
    eps: float = ACTGRA_DEFAULT_EPS
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    seed: int = 42
    chunk_rows: int = ACTGRA_DEFAULT_CHUNK_ROWS

    def __post_init__(self) -> None:
        _check_not_bool("rank", self.rank)
        _check_not_bool("refresh", self.refresh)
        _check_not_bool("min_sketch_tokens", self.min_sketch_tokens)
        _check_not_bool("remainder_bits", self.remainder_bits)
        _check_not_bool("lr", self.lr)
        _check_not_bool("eps", self.eps)
        _check_not_bool("weight_decay", self.weight_decay)
        _check_not_bool("max_grad_norm", self.max_grad_norm)
        _check_not_bool("seed", self.seed)
        _check_not_bool("chunk_rows", self.chunk_rows)

        if not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError(f"ActGRAConfig.rank must be an integer >= 1, got {self.rank!r}")
        if not isinstance(self.refresh, int) or self.refresh < 1:
            raise ValueError(
                f"ActGRAConfig.refresh must be an integer >= 1, got {self.refresh!r}"
            )
        if not isinstance(self.min_sketch_tokens, int) or self.min_sketch_tokens < 1:
            raise ValueError(
                "ActGRAConfig.min_sketch_tokens must be an integer >= 1, "
                f"got {self.min_sketch_tokens!r}"
            )
        if self.remainder_bits not in (4, 8):
            raise ValueError(
                f"ActGRAConfig.remainder_bits must be 4 or 8, got {self.remainder_bits!r}"
            )
        if not math.isfinite(self.lr) or self.lr <= 0.0:
            raise ValueError(f"ActGRAConfig.lr must be finite and > 0, got {self.lr!r}")
        if (
            not isinstance(self.betas, (tuple, list))
            or len(self.betas) != 2
            or any(
                isinstance(b, bool) or not math.isfinite(b) or not (0.0 <= float(b) < 1.0)
                for b in self.betas
            )
        ):
            raise ValueError(
                f"ActGRAConfig.betas must be a pair of floats in [0, 1), got {self.betas!r}"
            )
        if not math.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError(f"ActGRAConfig.eps must be finite and > 0, got {self.eps!r}")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError(
                f"ActGRAConfig.weight_decay must be finite and >= 0, got {self.weight_decay!r}"
            )
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0.0:
            raise ValueError(
                f"ActGRAConfig.max_grad_norm must be finite and > 0, got {self.max_grad_norm!r}"
            )
        if not isinstance(self.seed, int):
            raise ValueError(f"ActGRAConfig.seed must be an integer, got {self.seed!r}")
        if (
            not isinstance(self.chunk_rows, int)
            or self.chunk_rows < 2
            or self.chunk_rows % 2 != 0
        ):
            raise ValueError(
                "ActGRAConfig.chunk_rows must be an even integer >= 2 so 4-bit nibbles align "
                f"to byte boundaries, got {self.chunk_rows!r}"
            )
        object.__setattr__(self, "betas", (float(self.betas[0]), float(self.betas[1])))

    @classmethod
    def from_recipe(
        cls,
        recipe: Any,
        *,
        lr: float | None = None,
        weight_decay: float | None = None,
        max_grad_norm: float | None = None,
        seed: int | None = None,
    ) -> ActGRAConfig:
        """Build an :class:`ActGRAConfig` from a recipe object and optional overrides."""
        settings = getattr(recipe, "trainer_settings", None)
        engine_args = getattr(recipe, "engine_args", None)
        ea = engine_args if isinstance(engine_args, Mapping) else {}
        trainer_args = getattr(recipe, "trainer_args", None)
        ta = trainer_args if isinstance(trainer_args, Mapping) else {}

        rank = getattr(settings, "actgra_rank", None)
        remainder_bits = getattr(settings, "actgra_remainder_bits", None)
        refresh = ea.get("actgra_refresh")
        min_sketch_tokens = ea.get("actgra_min_sketch_tokens")

        resolved_lr = lr
        if resolved_lr is None:
            resolved_lr = ta.get("learning_rate")
        if resolved_lr is None:
            resolved_lr = getattr(settings, "learning_rate", None)
        resolved_wd = weight_decay
        if resolved_wd is None:
            resolved_wd = ta.get("weight_decay")
        if resolved_wd is None:
            resolved_wd = getattr(settings, "weight_decay", None)
        resolved_clip = max_grad_norm
        if resolved_clip is None:
            cand = ta.get("max_grad_norm")
            if cand is None:
                cand = getattr(settings, "max_grad_norm", None)
            if cand is not None and float(cand) > 0.0:
                resolved_clip = float(cand)
        raw_beta1 = ta.get("adam_beta1")
        raw_beta2 = ta.get("adam_beta2")
        resolved_betas = (
            ACTGRA_DEFAULT_BETAS[0] if raw_beta1 is None else float(raw_beta1),
            ACTGRA_DEFAULT_BETAS[1] if raw_beta2 is None else float(raw_beta2),
        )
        raw_eps = ta.get("adam_epsilon")
        resolved_eps = ACTGRA_DEFAULT_EPS if raw_eps is None else float(raw_eps)
        resolved_seed = seed
        if resolved_seed is None:
            resolved_seed = getattr(settings, "seed", None)

        return cls(
            rank=ACTGRA_DEFAULT_RANK if rank is None else int(rank),
            refresh=ACTGRA_DEFAULT_REFRESH if refresh is None else int(refresh),
            min_sketch_tokens=(
                ACTGRA_DEFAULT_MIN_SKETCH_TOKENS
                if min_sketch_tokens is None
                else int(min_sketch_tokens)
            ),
            remainder_bits=(
                ACTGRA_DEFAULT_REMAINDER_BITS if remainder_bits is None else int(remainder_bits)
            ),
            lr=1e-6 if resolved_lr is None else float(resolved_lr),
            betas=resolved_betas,
            eps=resolved_eps,
            weight_decay=0.0 if resolved_wd is None else float(resolved_wd),
            max_grad_norm=1.0 if resolved_clip is None else float(resolved_clip),
            seed=42 if resolved_seed is None else int(resolved_seed),
        )


def _half_ulp(weight_fp32: torch.Tensor) -> torch.Tensor:
    """Return half of one BF16 unit in the last place for each FP32 entry.

    BF16 has 7 explicit mantissa bits, so half a ULP at exponent ``2^e`` is ``2^(e - 8) = 2^e / 256``.
    Masking ``0x7F800000`` strips the sign bit and mantissa simultaneously; clamping at ``2^-23``
    keeps zero and subnormal entries strictly positive and finite.
    """
    contiguous = weight_fp32 if weight_fp32.is_contiguous() else weight_fp32.contiguous()
    exponent = (contiguous.view(torch.int32) & 0x7F800000).view(torch.float32)
    return exponent.mul_(1.0 / 256.0).clamp_min_(_HALF_ULP_FLOOR)


class RoundingRemainder:
    """Compact 4-bit or 8-bit stochastic rounding remainder paired with a 2D BF16 weight."""

    def __init__(
        self,
        weight: torch.Tensor,
        bits: int,
        *,
        chunk_rows: int = ACTGRA_DEFAULT_CHUNK_ROWS,
    ) -> None:
        if bits not in (4, 8):
            raise ValueError(f"RoundingRemainder bits must be 4 or 8, got {bits!r}")
        if not isinstance(chunk_rows, int) or isinstance(chunk_rows, bool) or chunk_rows < 2 or chunk_rows % 2 != 0:
            raise ValueError(f"RoundingRemainder chunk_rows must be an even integer >= 2, got {chunk_rows!r}")
        self.bits = bits
        self.chunk_rows = chunk_rows
        self._standalone_step = 0
        if bits == 4:
            # 0x88 packs two bias-8 zero nibbles (8 - 8 = 0) per byte.
            self.counts = torch.full(
                ((weight.numel() + 1) // 2,),
                0x88,
                dtype=torch.uint8,
                device=weight.device,
            )
        else:
            self.counts = torch.zeros_like(weight, dtype=torch.int8)

    @torch.no_grad()
    def add_low_rank_(
        self,
        weight: torch.Tensor,
        update: torch.Tensor,
        basis: torch.Tensor,
        generator: torch.Generator | None = None,
        *,
        decay_factor: float = 1.0,
        base_seed: int | None = None,
        step: int | None = None,
        layer_seed: int = 0,
    ) -> None:
        """Apply ``decay_factor * (W + remainder) + update @ basis`` in bounded row chunks.

        Writes the rounded BF16 result back into ``weight`` in place (preserving storage
        aliases) and updates the packed 4-bit or 8-bit stochastic rounding remainder using a
        hardware-independent stateless SplitMix64 stream with zero device-to-host syncs.
        """
        if step is None:
            self._standalone_step += 1
            eff_step = self._standalone_step
            eff_base_seed = (
                int(base_seed)
                if base_seed is not None
                else (int(generator.initial_seed()) if generator is not None else 0)
            )
        else:
            eff_step = int(step)
            eff_base_seed = 0 if base_seed is None else int(base_seed)

        base_key_unsigned = _splitmix_hash(
            (eff_base_seed & _UINT_MASK)
            ^ ((eff_step * _SPLITMIX_GAMMA) & _UINT_MASK)
            ^ ((int(layer_seed) * _SPLITMIX_MUL_A) & _UINT_MASK)
        )
        base_key_signed = _to_signed_int64(base_key_unsigned)

        row_count, width = weight.shape
        step_rows = self.chunk_rows
        for start in range(0, row_count, step_rows):
            stop = min(start + step_rows, row_count)
            if self.bits == 4:
                # Even chunk_rows guarantees start * width is even, aligning every chunk start to a byte.
                byte_start = (start * width) // 2
                byte_stop = (stop * width + 1) // 2
                stored_counts = self.counts[byte_start:byte_stop]
            else:
                stored_counts = self.counts[start:stop]
            self._add_low_rank_block_(
                weight[start:stop],
                update[start:stop],
                basis,
                stored_counts,
                base_key_signed=base_key_signed,
                element_offset=start * width,
                decay_factor=decay_factor,
            )

    def _add_low_rank_block_(
        self,
        target: torch.Tensor,
        update: torch.Tensor,
        basis: torch.Tensor,
        stored_counts: torch.Tensor,
        *,
        base_key_signed: int,
        element_offset: int,
        decay_factor: float = 1.0,
    ) -> None:
        if self.bits == 4:
            lo = stored_counts & 0x0F
            hi = stored_counts >> 4
            counts = (
                torch.stack((lo, hi), dim=1)
                .flatten()[: target.numel()]
                .reshape_as(target)
                .float()
                .sub_(8.0)
            )
            scale = 8.0
        else:
            counts = stored_counts.float()
            scale = 127.0

        high = target.float()
        reconstructed = high.add_(counts.mul_(1.0 / scale).mul_(_half_ulp(high)))
        if decay_factor != 1.0:
            reconstructed.mul_(decay_factor)

        if update.dtype == basis.dtype:
            lifted = update @ basis
        else:
            lifted = update.to(dtype=basis.dtype) @ basis
        reconstructed.add_(lifted)

        rounded = reconstructed.to(torch.bfloat16)
        next_high = rounded.float()
        next_half_ulp = _half_ulp(next_high)
        stochastic = _deterministic_uniform(
            tuple(reconstructed.shape),
            device=reconstructed.device,
            base_key_signed=base_key_signed,
            element_offset=element_offset,
        )
        quantized = reconstructed.sub_(next_high).div_(next_half_ulp).mul_(scale)
        quantized.add_(stochastic).floor_()

        if self.bits == 4:
            # Fully branchless carry handling: quantized == +8 carries to the next BF16 value
            # and stores the resulting signed remainder in [-8, +7], with zero CUDA->CPU syncs.
            carry = quantized >= 8.0
            shifted = (next_high + 2.0 * next_half_ulp).to(torch.bfloat16)
            shifted_high = shifted.float()
            shifted_counts = (
                (next_high + next_half_ulp - shifted_high)
                .div_(_half_ulp(shifted_high))
                .mul_(scale)
                .round_()
            )
            rounded = torch.where(carry, shifted, rounded)
            quantized = torch.where(carry, shifted_counts, quantized)

            nibbles = quantized.clamp_(-8.0, 7.0).add_(8.0).to(torch.uint8).flatten()
            stored_counts.copy_(nibbles[::2])
            half = nibbles.numel() // 2
            if half > 0:
                stored_counts[:half].bitwise_or_(nibbles[1::2] << 4)
        else:
            stored_counts.copy_(quantized.clamp_(-127.0, 127.0).to(torch.int8))

        target.copy_(rounded)


@dataclass
class _ProjectedLinear:
    name: str
    module: nn.Linear
    rank: int
    seed: int
    remainder_bits: int
    chunk_rows: int = ACTGRA_DEFAULT_CHUNK_ROWS
    active: bool = True
    _grads_synced_box: list[bool] = field(default_factory=lambda: [False], repr=False)
    momentum: torch.Tensor = field(init=False)
    variance: torch.Tensor = field(init=False)
    remainder: RoundingRemainder = field(init=False)
    basis: torch.Tensor | None = field(init=False, default=None)
    gradient: torch.Tensor | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        rows, width = self.module.weight.shape
        self.rank = min(self.rank, rows, width)
        device = self.module.weight.device
        self.momentum = torch.zeros((rows, self.rank), dtype=torch.bfloat16, device=device)
        self.variance = torch.zeros((rows, 1), dtype=torch.float32, device=device)
        self.remainder = RoundingRemainder(
            self.module.weight,
            self.remainder_bits,
            chunk_rows=self.chunk_rows,
        )

    @torch.no_grad()
    def refit(self, activation_sketch: torch.Tensor, tokens: int, seed: int) -> None:
        """Fit a sign-canonicalized reduced QR basis from the sketch and transport momentum.

        Under multi-GPU DDP, rank 0 computes the reduced QR basis and broadcasts the FP32
        basis to all ranks before momentum transport so every rank keeps bit-exact bases and
        transported momentum tensors.
        """
        world_size = _dist_world_size()
        rank_dim, width = activation_sketch.shape
        basis_rows = min(rank_dim, width)
        if world_size <= 1 or _dist_rank() == 0:
            activation_sketch.mul_(1.0 / math.sqrt(max(1, tokens)))
            generator = torch.Generator(device=activation_sketch.device).manual_seed(
                (seed + 7919) & _SEED_MASK
            )
            signs = torch.randint(
                0,
                2,
                activation_sketch.shape,
                device=activation_sketch.device,
                generator=generator,
                dtype=torch.int8,
            )
            inv_sqrt_width = 1.0 / math.sqrt(width)
            perturbation = torch.where(signs > 0, inv_sqrt_width, -inv_sqrt_width)
            mean_norm = activation_sketch.norm(dim=1).mean().clamp_min_(1e-6)
            activation_sketch.add_(perturbation.mul_(1e-3 * mean_norm))

            basis, triangular = torch.linalg.qr(activation_sketch.T.contiguous(), mode="reduced")
            diagonal_signs = triangular.diagonal().sign()
            diagonal_signs.masked_fill_(diagonal_signs == 0, 1.0)
            basis = basis.mul_(diagonal_signs).T.contiguous()
        else:
            basis = torch.empty(
                (basis_rows, width),
                dtype=torch.float32,
                device=activation_sketch.device,
            )

        if world_size > 1:
            torch.distributed.broadcast(basis, src=0)

        if self.basis is not None:
            transport = self.basis.float() @ basis.T
            self.momentum.copy_(self.momentum.float() @ transport)

        self.basis = basis.to(torch.bfloat16)
        self.seed = seed


@dataclass
class _ActivationSketch:
    value: torch.Tensor
    seed: int
    tokens: int = 0
    sequences: int = 0

    def add(
        self,
        inputs: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> None:
        activations = inputs.detach().reshape(-1, inputs.shape[-1])
        if activations.numel() == 0:
            return
        if valid_mask is not None:
            mask_flat = valid_mask.reshape(-1)
            if mask_flat.numel() == activations.shape[0]:
                if mask_flat.device != activations.device:
                    mask_flat = mask_flat.to(device=activations.device, non_blocking=True)
                activations = activations[mask_flat]
                if activations.shape[0] == 0:
                    return
            else:
                nonzero = activations.abs().amax(dim=-1) > 0
                if bool(nonzero.any()):
                    activations = activations[nonzero]
        else:
            nonzero = activations.abs().amax(dim=-1) > 0
            if bool(nonzero.any()):
                activations = activations[nonzero]
        tokens = int(activations.shape[0])
        if tokens == 0:
            return
        self.sequences += 1
        draw_seed = (
            _splitmix_hash(
                (self.seed & _UINT_MASK)
                ^ ((self.sequences * _SPLITMIX_GAMMA) & _UINT_MASK)
                ^ ((self.tokens * _SPLITMIX_MUL_A) & _UINT_MASK)
                ^ ((tokens * _SPLITMIX_MUL_B) & _UINT_MASK)
            )
            & _SEED_MASK
        )
        generator = torch.Generator(device=activations.device).manual_seed(draw_seed)
        omega = torch.randn(
            (self.value.shape[0], tokens),
            device=activations.device,
            dtype=torch.float32,
            generator=generator,
        )
        self.value.addmm_(omega, activations.float())
        self.tokens += tokens


class _CalibrationHandle:
    """Progress handle yielded by :meth:`ActGRAOptimizer.calibrate`."""

    def __init__(
        self,
        sketches: dict[str, _ActivationSketch],
        layer_names: Sequence[str],
        min_sketch_tokens: int,
        comm_device: torch.device,
    ) -> None:
        self._sketches = sketches
        self._layer_names = tuple(layer_names)
        self._layer_count = len(self._layer_names)
        self._min_sketch_tokens = max(1, int(min_sketch_tokens))
        self._comm_device = comm_device
        self._active_valid_mask: torch.Tensor | None = None

    def set_valid_mask(self, valid_mask: torch.Tensor | None) -> None:
        """Set the per-token boolean mask for the active calibration forward batch."""
        self._active_valid_mask = valid_mask

    @property
    def local_tokens_collected(self) -> int:
        if len(self._sketches) < self._layer_count or not self._sketches:
            return 0
        return min(sketch.tokens for sketch in self._sketches.values())

    @property
    def tokens_collected(self) -> int:
        if not self._layer_names:
            return 0
        if _dist_world_size() <= 1:
            return self.local_tokens_collected
        local_counts = [
            self._sketches[name].tokens if name in self._sketches else 0
            for name in self._layer_names
        ]
        counts_t = torch.tensor(local_counts, dtype=torch.int64, device=self._comm_device)
        torch.distributed.all_reduce(counts_t, op=torch.distributed.ReduceOp.SUM)
        return int(counts_t.min().item())

    @property
    def done(self) -> bool:
        return self.tokens_collected >= self._min_sketch_tokens


class _ActGRALinearFn(torch.autograd.Function):
    """Autograd function projecting inputs onto the active basis without allocating dense dW.

    Saves only ``x_proj`` via ``ctx.save_for_backward`` so non-reentrant activation checkpointing
    evicts and recomputes ``x_proj`` cleanly while executing ``backward`` strictly once per
    microbatch under both reentrant and non-reentrant checkpointing.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        bias: torch.Tensor | None,
        weight: torch.Tensor,
        state: _ProjectedLinear,
    ) -> torch.Tensor:
        y = F.linear(x, weight, bias)
        x_flat = x.detach().reshape(-1, x.shape[-1])
        basis = state.basis
        if basis is None:
            raise RuntimeError(f"ActGRA layer {state.name!r} has no fitted projection basis")
        x_proj = x_flat @ basis.to(dtype=x_flat.dtype).T
        ctx.save_for_backward(x_proj)
        ctx.weight = weight
        ctx.state = state
        ctx.has_bias = bias is not None
        ctx.x_dtype = x.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        return y

    @staticmethod
    def backward(
        ctx: Any,
        grad_out: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, None, None]:
        (x_proj,) = ctx.saved_tensors
        weight: torch.Tensor = ctx.weight
        state: _ProjectedLinear = ctx.state

        grad_flat = grad_out.reshape(-1, grad_out.shape[-1])
        sketched = (grad_flat.T @ x_proj.to(dtype=grad_flat.dtype)).float()
        if state.gradient is None:
            state.gradient = sketched
        else:
            state.gradient.add_(sketched)
        state._grads_synced_box[0] = False

        dx: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            dx_flat = grad_flat.to(dtype=weight.dtype) @ weight
            dx = dx_flat.reshape(*grad_out.shape[:-1], weight.shape[1]).to(dtype=ctx.x_dtype)

        db: torch.Tensor | None = None
        if ctx.has_bias and ctx.needs_input_grad[1]:
            db = grad_flat.sum(dim=0, dtype=torch.float32).to(dtype=ctx.bias_dtype)

        return dx, db, None, None


def _actgra_linear_forward(self_mod: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """Bound ``nn.Linear.forward`` routing active training calls through :class:`_ActGRALinearFn`."""
    state: _ProjectedLinear | None = getattr(self_mod, _ACTGRA_STATE_ATTR, None)
    if state is None or not state.active or not torch.is_grad_enabled():
        return F.linear(x, self_mod.weight, self_mod.bias)
    if state.basis is None:
        raise RuntimeError(
            f"ActGRA layer {state.name!r} has no fitted projection basis; "
            "calibrate the optimizer before running forward/backward."
        )
    return _ActGRALinearFn.apply(x, self_mod.bias, self_mod.weight, state)


def _embed_anchor_hook(_module: Any, _inputs: Any, output: Any) -> Any:
    """Attach ``requires_grad=True`` to text embeddings during grad-enabled passes only."""
    if (
        torch.is_grad_enabled()
        and isinstance(output, torch.Tensor)
        and output.is_floating_point()
        and not output.requires_grad
    ):
        output.requires_grad_(True)
    return output


def _find_input_embedding_module(model: Any, layer_lists: list[Any]) -> nn.Module | None:
    get_in = getattr(model, "get_input_embeddings", None)
    if callable(get_in):
        emb = get_in()
        if isinstance(emb, nn.Module):
            return emb
    modules = dict(model.named_modules())
    layer_list_ids = {id(ll) for ll in layer_lists}
    for name, mod in modules.items():
        if id(mod) not in layer_list_ids:
            continue
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        parent = modules.get(parent_name)
        if parent is None:
            continue
        for attr in _TEXT_EMBEDDINGS:
            cand = getattr(parent, attr, None)
            if isinstance(cand, nn.Module):
                return cand
    return None


@dataclass
class _PreparedActGRA:
    projected_modules: list[tuple[str, nn.Linear]]
    small_params: list[tuple[str, nn.Parameter]]
    input_embedding: nn.Module
    frozen_routers: list[str]
    config: ActGRAConfig


def prepare_actgra_model(
    model: nn.Module,
    config: ActGRAConfig | None = None,
) -> dict[str, Any]:
    """Discover decoder linears generically and freeze ActGRA-managed weights before ``fastpath.install()``.

    Must run before ``fastpath.install()`` so ``fused_loss`` observes the frozen output head
    and stays active. Idempotent on a model prepared with the same configuration.
    """
    model = _unwrap_model(model)
    cfg = config if config is not None else ActGRAConfig()

    # Check CUDA native BF16 capability when weights reside on CUDA.
    for param in model.parameters():
        if param.device.type == "cuda":
            if not torch.cuda.is_bf16_supported():
                raise ActuatorRefusal(
                    "ActGRA requires a CUDA GPU with native bfloat16 support (compute capability >= 8.0).",
                    code="hardware_unsupported",
                    facts={"optim": "actgra", "device": str(param.device)},
                )
            break

    layer_lists = _find_layer_lists(model)
    if not layer_lists:
        raise ActuatorRefusal(
            "ActGRA could not discover a text decoder layer stack on this model.",
            code="model_unsupported",
            facts={"optim": "actgra", "model_class": type(model).__name__},
        )

    decoder_module_ids: set[int] = set()
    decoder_param_ids: set[int] = set()
    for layer_list in layer_lists:
        for layer in layer_list:
            for mod in layer.modules():
                decoder_module_ids.add(id(mod))
            for param in layer.parameters():
                decoder_param_ids.add(id(param))

    # Refuse 3D stacked MoE expert tensors loudly rather than misclassifying them.
    for mod_name, mod in model.named_modules():
        if id(mod) not in decoder_module_ids or _in_tower(mod_name):
            continue
        if isinstance(mod, nn.Conv1d):
            continue
        for param_name, param in mod.named_parameters(recurse=False):
            full_name = f"{mod_name}.{param_name}" if mod_name else param_name
            if param.ndim >= 3 and not full_name.endswith("conv1d.weight"):
                raise ActuatorRefusal(
                    f"ActGRA does not support 3D stacked expert parameter {full_name!r} "
                    f"with shape {tuple(param.shape)}; use LoRA/QLoRA or layer offloading instead.",
                    code="model_unsupported",
                    facts={
                        "optim": "actgra",
                        "parameter": full_name,
                        "shape": list(param.shape),
                    },
                )

    moe_model = is_moe_model(model)
    routers = _discover_moe_routers(model, linear_only=False) if moe_model else []
    router_module_ids = {id(mod) for _, mod in routers}
    router_param_ids: set[int] = set()
    frozen_routers: list[str] = []
    for router_name, router_mod in routers:
        frozen_routers.append(router_name)
        for p in router_mod.parameters():
            router_param_ids.add(id(p))

    input_emb = _find_input_embedding_module(model, layer_lists)
    if input_emb is None:
        raise ActuatorRefusal(
            "ActGRA could not locate the model's input embedding module to anchor gradients.",
            code="model_unsupported",
            facts={"optim": "actgra", "model_class": type(model).__name__},
        )

    emb_param_ids: set[int] = {id(p) for p in input_emb.parameters()}
    get_out = getattr(model, "get_output_embeddings", None)
    if callable(get_out):
        out_emb = get_out()
        if isinstance(out_emb, nn.Module):
            emb_param_ids.update(id(p) for p in out_emb.parameters())
    lm_head = getattr(model, "lm_head", None)
    if isinstance(lm_head, nn.Module):
        emb_param_ids.update(id(p) for p in lm_head.parameters())

    projected_modules: list[tuple[str, nn.Linear]] = []
    projected_weight_ids: set[int] = set()
    conv1d_param_ids: set[int] = set()

    for name, mod in model.named_modules():
        if id(mod) not in decoder_module_ids or _in_tower(name):
            continue
        if isinstance(mod, nn.Conv1d):
            conv1d_param_ids.update(id(p) for p in mod.parameters(recurse=False))
            continue
        if not isinstance(mod, nn.Linear):
            continue
        if id(mod) in router_module_ids or (moe_model and is_moe_router_name(name)):
            router_param_ids.update(id(p) for p in mod.parameters())
            if name not in frozen_routers:
                frozen_routers.append(name)
            continue
        if id(mod.weight) in emb_param_ids:
            continue
        if mod.weight.ndim != 2:
            raise ActuatorRefusal(
                f"ActGRA requires 2D weights for projected linear {name!r}, "
                f"got shape {tuple(mod.weight.shape)}.",
                code="model_unsupported",
                facts={"optim": "actgra", "module": name, "shape": list(mod.weight.shape)},
            )
        if mod.weight.dtype != torch.bfloat16:
            raise ActuatorRefusal(
                f"ActGRA requires bfloat16 weights for projected linear {name!r}, "
                f"received {mod.weight.dtype}.",
                code="incompatible",
                facts={"optim": "actgra", "module": name, "dtype": str(mod.weight.dtype)},
            )
        projected_modules.append((name, mod))
        projected_weight_ids.add(id(mod.weight))

    if not projected_modules:
        raise ActuatorRefusal(
            "ActGRA discovered no eligible bfloat16 decoder linear layers to project.",
            code="model_unsupported",
            facts={"optim": "actgra", "model_class": type(model).__name__},
        )

    small_params: list[tuple[str, nn.Parameter]] = []
    seen_param_ids: set[int] = set()
    for name, param in model.named_parameters():
        pid = id(param)
        if pid in seen_param_ids:
            continue
        seen_param_ids.add(pid)
        if (
            pid in projected_weight_ids
            or pid in emb_param_ids
            or pid in router_param_ids
            or _in_tower(name)
        ):
            param.requires_grad_(False)
            continue
        if param.ndim == 1 or (
            pid in decoder_param_ids
            and (pid in conv1d_param_ids or name.endswith("conv1d.weight"))
        ):
            param.requires_grad_(True)
            small_params.append((name, param))
            continue
        raise ActuatorRefusal(
            f"ActGRA has no parameter update rule for {name!r} "
            f"(shape={tuple(param.shape)}, ndim={param.ndim}).",
            code="model_unsupported",
            facts={"optim": "actgra", "parameter": name, "shape": list(param.shape)},
        )

    world_size = _env_world_size()
    if world_size > 1 and not small_params:
        raise ActuatorRefusal(
            "ActGRA under multi-GPU DDP requires at least one trainable small/1D parameter "
            "(for example RMSNorm or LayerNorm weights) so DistributedDataParallel can attach "
            "a gradient reducer.",
            code="model_unsupported",
            facts={"optim": "actgra", "world_size": world_size, "small_params": 0},
        )

    prepared = _PreparedActGRA(
        projected_modules=projected_modules,
        small_params=small_params,
        input_embedding=input_emb,
        frozen_routers=sorted(frozen_routers),
        config=cfg,
    )
    setattr(model, _ACTGRA_PREPARED_ATTR, prepared)
    return {
        "projected_layers": len(projected_modules),
        "small_params": len(small_params),
        "frozen_routers": len(prepared.frozen_routers),
        "rank": cfg.rank,
        "remainder_bits": cfg.remainder_bits,
    }


def uninstall_actgra(model: nn.Module) -> None:
    """Unbind ActGRA forward hooks and restore every projected ``nn.Linear`` cleanly."""
    base_model = _unwrap_model(model)
    for target in (model, base_model):
        uninstaller = getattr(target, _ACTGRA_UNINSTALL_ATTR, None)
        if callable(uninstaller):
            uninstaller()
            return
    # Best-effort fallback if prepare_actgra_model ran without optimizer installation.
    for mod in base_model.modules():
        if hasattr(mod, _ACTGRA_STATE_ATTR):
            delattr(mod, _ACTGRA_STATE_ATTR)
            own_fwd = vars(mod).get("forward")
            if getattr(own_fwd, "__func__", None) is _actgra_linear_forward:
                mod.__dict__.pop("forward", None)
    for target in (model, base_model):
        if hasattr(target, _ACTGRA_PREPARED_ATTR):
            delattr(target, _ACTGRA_PREPARED_ATTR)


class ActGRAOptimizer(torch.optim.Optimizer):
    """Low-memory full-weight BF16 optimizer using activation-projected gradients and compact remainders.

    Exposes two ``param_groups`` so standard LR schedulers and :class:`~actuator.control.safety.SafetyGuard`
    work natively without a nested optimizer:

    - Group 0 (``actgra_projected``): live hyperparameters (``lr``, ``betas``, ``eps``,
      ``weight_decay``) for projected BF16 decoder linears.
    - Group 1 (``actgra_small``, when present): trainable 1D norm, bias, and decoder convolution
      parameters updated via FP32-master AdamW with ``weight_decay=0.0``.
    """

    def __init__(
        self,
        model: nn.Module,
        config: ActGRAConfig | None = None,
    ) -> None:
        cfg = config if config is not None else ActGRAConfig()
        base_model = _unwrap_model(model)
        existing_uninstall = getattr(base_model, _ACTGRA_UNINSTALL_ATTR, None)
        if callable(existing_uninstall):
            existing_uninstall()

        prepared: _PreparedActGRA | None = getattr(base_model, _ACTGRA_PREPARED_ATTR, None)
        if prepared is None:
            prepare_actgra_model(base_model, cfg)
            prepared = getattr(base_model, _ACTGRA_PREPARED_ATTR)
        assert prepared is not None

        world_size = _dist_world_size()
        if world_size > 1 and not prepared.small_params:
            raise ActuatorRefusal(
                "ActGRA under multi-GPU DDP requires at least one trainable small/1D parameter "
                "(for example RMSNorm or LayerNorm weights) so DistributedDataParallel can attach "
                "a gradient reducer.",
                code="model_unsupported",
                facts={"optim": "actgra", "world_size": world_size, "small_params": 0},
            )

        self.model = base_model
        self.config = cfg
        self.rank = cfg.rank
        self.refresh = cfg.refresh
        self.min_sketch_tokens = cfg.min_sketch_tokens
        self.remainder_bits = cfg.remainder_bits
        self.max_grad_norm = cfg.max_grad_norm
        self.seed = cfg.seed
        self.chunk_rows = cfg.chunk_rows

        self.step_number: int = 0
        self._refitted_at: int = -1
        self._calibrating: bool = False
        self._grads_synced_box: list[bool] = [False]
        self._layers: dict[str, _ProjectedLinear] = {}
        self._generators: dict[torch.device, torch.Generator] = {}
        self._small_params: list[tuple[str, nn.Parameter]] = list(prepared.small_params)
        self._saved_forwards: list[tuple[nn.Linear, bool, Any]] = []
        self._hook_handles: list[Any] = []

        for idx, (mod_name, module) in enumerate(prepared.projected_modules):
            layer_name = f"{mod_name}.weight"
            layer_seed = (cfg.seed * 10007 + idx * 1009 + 17) & _SEED_MASK
            layer_state = _ProjectedLinear(
                name=layer_name,
                module=module,
                rank=cfg.rank,
                seed=layer_seed,
                remainder_bits=cfg.remainder_bits,
                chunk_rows=cfg.chunk_rows,
                _grads_synced_box=self._grads_synced_box,
            )
            self._layers[layer_name] = layer_state
            device = module.weight.device
            if device not in self._generators:
                # Rank- and device-index-independent seed so rounding remainders stay bit-exact under DDP.
                local_seed = (cfg.seed ^ (0x5A5A3C3C + len(self._generators))) & _SEED_MASK
                self._generators[device] = torch.Generator(device=device).manual_seed(local_seed)

        param_groups: list[dict[str, Any]] = [
            {
                "name": "actgra_projected",
                "params": [],
                "lr": float(cfg.lr),
                "betas": cfg.betas,
                "eps": float(cfg.eps),
                "weight_decay": float(cfg.weight_decay),
            }
        ]
        if self._small_params:
            param_groups.append(
                {
                    "name": "actgra_small",
                    "params": [param for _, param in self._small_params],
                    "lr": float(cfg.lr),
                    "betas": cfg.betas,
                    "eps": float(cfg.eps),
                    "weight_decay": 0.0,
                }
            )
        defaults = {
            "lr": float(cfg.lr),
            "betas": cfg.betas,
            "eps": float(cfg.eps),
            "weight_decay": float(cfg.weight_decay),
        }
        super().__init__(param_groups, defaults)

        # Eagerly initialize FP32 master and AdamW moment buffers for deterministic checkpointing.
        for _, param in self._small_params:
            master = param.detach().to(dtype=torch.float32, copy=True)
            self.state[param] = {
                "master": master,
                "exp_avg": torch.zeros_like(master),
                "exp_avg_sq": torch.zeros_like(master),
            }

        # Bind projected linear forwards in place (zero module-tree mutation) and anchor embeddings.
        for layer_state in self._layers.values():
            mod = layer_state.module
            had_own = "forward" in vars(mod)
            prev_fwd = vars(mod).get("forward")
            self._saved_forwards.append((mod, had_own, prev_fwd))
            setattr(mod, _ACTGRA_STATE_ATTR, layer_state)
            mod.forward = types.MethodType(_actgra_linear_forward, mod)  # type: ignore[method-assign]

        self._hook_handles.append(
            prepared.input_embedding.register_forward_hook(_embed_anchor_hook)
        )
        setattr(base_model, _ACTGRA_UNINSTALL_ATTR, self.uninstall)

    @property
    def _grads_synced(self) -> bool:
        return self._grads_synced_box[0]

    @_grads_synced.setter
    def _grads_synced(self, value: bool) -> None:
        self._grads_synced_box[0] = bool(value)

    def uninstall(self) -> None:
        """Restore every bound ``nn.Linear.forward`` and remove embedding hooks cleanly."""
        while self._hook_handles:
            handle = self._hook_handles.pop()
            handle.remove()
        while self._saved_forwards:
            mod, had_own, prev_fwd = self._saved_forwards.pop()
            if hasattr(mod, _ACTGRA_STATE_ATTR):
                delattr(mod, _ACTGRA_STATE_ATTR)
            if had_own:
                mod.__dict__["forward"] = prev_fwd
            else:
                mod.__dict__.pop("forward", None)
        if getattr(self.model, _ACTGRA_UNINSTALL_ATTR, None) == self.uninstall:
            delattr(self.model, _ACTGRA_UNINSTALL_ATTR)
        if hasattr(self.model, _ACTGRA_PREPARED_ATTR):
            delattr(self.model, _ACTGRA_PREPARED_ATTR)

    @property
    def needs_refit(self) -> bool:
        """Return ``True`` when the projection basis must be calibrated before the next step."""
        return (
            any(layer.basis is None for layer in self._layers.values())
            or (self.step_number % self.refresh == 0 and self._refitted_at != self.step_number)
        )

    @contextmanager
    def calibrate(self) -> Iterator[_CalibrationHandle]:
        """Collect representative activation sketches under ``no_grad`` and refit all QR bases."""
        if self._calibrating:
            raise RuntimeError("ActGRAOptimizer.calibrate() cannot be re-entered while active")
        self._calibrating = True
        prev_active = {name: layer.active for name, layer in self._layers.items()}
        sketches: dict[str, _ActivationSketch] = {}
        handles: list[Any] = []
        target_tokens = max(1, self.min_sketch_tokens)
        dist_rank = _dist_rank()
        step_mix = (self.step_number * _SPLITMIX_MUL_A) & _UINT_MASK
        rank_mix = ((dist_rank + 1) * _SPLITMIX_GAMMA) & _UINT_MASK

        comm_device = next(
            (layer.module.weight.device for layer in self._layers.values()),
            torch.device("cpu"),
        )
        cal_handle = _CalibrationHandle(
            sketches,
            list(self._layers.keys()),
            target_tokens,
            comm_device,
        )

        def _make_pre_hook(layer: _ProjectedLinear) -> Any:
            next_layer_seed = (layer.seed + 100003) & _SEED_MASK
            rank_sketch_seed = (
                _splitmix_hash(next_layer_seed ^ rank_mix ^ step_mix) & _SEED_MASK
            )

            def _collect(_module: Any, inputs: tuple[Any, ...]) -> None:
                if not inputs or not isinstance(inputs[0], torch.Tensor):
                    return
                sketch = sketches.get(layer.name)
                if sketch is None:
                    weight = layer.module.weight
                    sketch = _ActivationSketch(
                        value=torch.zeros(
                            (layer.rank, weight.shape[1]),
                            device=weight.device,
                            dtype=torch.float32,
                        ),
                        seed=rank_sketch_seed,
                    )
                    sketches[layer.name] = sketch
                if sketch.tokens < target_tokens:
                    sketch.add(inputs[0], valid_mask=cal_handle._active_valid_mask)

            return _collect

        succeeded = False
        try:
            for layer in self._layers.values():
                layer.active = False
                handles.append(layer.module.register_forward_pre_hook(_make_pre_hook(layer)))
            with torch.no_grad():
                yield cal_handle
            succeeded = True
        finally:
            cal_handle.set_valid_mask(None)
            for handle in handles:
                handle.remove()
            for name, layer in self._layers.items():
                layer.active = prev_active[name]
            self._calibrating = False
            if not succeeded:
                sketches.clear()

        layer_items = list(self._layers.items())
        world_size = _dist_world_size()
        if world_size > 1 and layer_items:
            local_counts = [
                sketches[name].tokens if name in sketches else 0
                for name, _ in layer_items
            ]
            counts_t = torch.tensor(local_counts, dtype=torch.int64, device=comm_device)
            torch.distributed.all_reduce(counts_t, op=torch.distributed.ReduceOp.SUM)
            global_counts = counts_t.tolist()
            missing = [
                name
                for (name, _), count in zip(layer_items, global_counts, strict=True)
                if count <= 0
            ]
            if missing:
                sketches.clear()
                preview = ", ".join(missing[:5])
                suffix = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
                raise RuntimeError(
                    f"Missing input activations during ActGRA calibration for {preview}{suffix}"
                )
            for (name, layer), global_tokens in zip(layer_items, global_counts, strict=True):
                next_layer_seed = (layer.seed + 100003) & _SEED_MASK
                sketch = sketches.pop(name, None)
                if sketch is None:
                    weight = layer.module.weight
                    sketch = _ActivationSketch(
                        value=torch.zeros(
                            (layer.rank, weight.shape[1]),
                            device=weight.device,
                            dtype=torch.float32,
                        ),
                        seed=next_layer_seed,
                    )
                if not sketch.value.is_contiguous():
                    sketch.value = sketch.value.contiguous()
                torch.distributed.all_reduce(sketch.value, op=torch.distributed.ReduceOp.SUM)
                layer.refit(sketch.value, int(global_tokens), next_layer_seed)
        else:
            missing = [
                name for name in self._layers if name not in sketches or sketches[name].tokens <= 0
            ]
            if missing:
                sketches.clear()
                preview = ", ".join(missing[:5])
                suffix = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
                raise RuntimeError(
                    f"Missing input activations during ActGRA calibration for {preview}{suffix}"
                )
            for name, layer in layer_items:
                next_layer_seed = (layer.seed + 100003) & _SEED_MASK
                sketch = sketches.pop(name)
                layer.refit(sketch.value, sketch.tokens, next_layer_seed)
        self._refitted_at = self.step_number

    # ------------------------------------------------------------------
    # Unified Gradient Protocol
    # ------------------------------------------------------------------

    @torch.no_grad()
    def sync_projected_grads_(self) -> None:
        """Idempotently all-reduce projected gradients across DDP ranks using AVG semantics.

        Uses a tiny presence mask (all-reduce MAX) first so sparse/conditional layers (for
        example MoE experts active on a subset of ranks) zero-fill missing ranks before
        all-reducing in deterministic layer order, preventing collective mismatches.
        """
        if self._grads_synced:
            return
        world_size = _dist_world_size()
        if world_size <= 1:
            self._grads_synced = True
            return

        layers = list(self._layers.values())
        if not layers:
            self._grads_synced = True
            return

        comm_device = layers[0].module.weight.device
        present = torch.tensor(
            [1 if layer.gradient is not None else 0 for layer in layers],
            dtype=torch.int32,
            device=comm_device,
        )
        torch.distributed.all_reduce(present, op=torch.distributed.ReduceOp.MAX)
        present_list = present.tolist()
        if any(present_list):
            pending: list[tuple[Any, torch.Tensor, bool]] = []
            for layer, has_grad in zip(layers, present_list, strict=True):
                if not has_grad:
                    continue
                grad = layer.gradient
                if grad is None:
                    grad = torch.zeros(
                        (layer.module.weight.shape[0], layer.rank),
                        dtype=torch.float32,
                        device=layer.module.weight.device,
                    )
                    layer.gradient = grad
                elif not grad.is_contiguous():
                    grad = grad.contiguous()
                    layer.gradient = grad
                use_avg = _supports_reduce_avg(grad)
                op = (
                    torch.distributed.ReduceOp.AVG
                    if use_avg
                    else torch.distributed.ReduceOp.SUM
                )
                work = torch.distributed.all_reduce(grad, op=op, async_op=True)
                pending.append((work, grad, use_avg))
            inv_world = 1.0 / float(world_size)
            for work, grad, use_avg in pending:
                if work is not None:
                    work.wait()
                if not use_avg:
                    grad.mul_(inv_world)
        self._grads_synced = True

    def iter_grad_tensors(self) -> Iterator[torch.Tensor]:
        """Yield every populated projected gradient tensor and small parameter ``.grad``."""
        for layer in self._layers.values():
            if layer.gradient is not None:
                yield layer.gradient
        for _, param in self._small_params:
            if param.grad is not None:
                yield param.grad

    @torch.no_grad()
    def has_nonfinite_grads(self) -> bool:
        """Return ``True`` if any projected or small parameter gradient contains NaN or Inf."""
        self.sync_projected_grads_()
        grads = list(self.iter_grad_tensors())
        if not grads:
            return False
        primary_device = grads[0].device
        flags = [
            (~torch.isfinite(g)).any().to(device=primary_device)
            for g in grads
        ]
        return bool(torch.stack(flags).any().item())

    @torch.no_grad()
    def _unified_norm_tensor(self) -> torch.Tensor:
        """Compute the exact global L2 norm across projected and small gradients on device."""
        self.sync_projected_grads_()
        grads = list(self.iter_grad_tensors())
        if not grads:
            primary_device = next(iter(self._generators), torch.device("cpu"))
            return torch.zeros((), device=primary_device, dtype=torch.float32)

        by_device: dict[torch.device, list[torch.Tensor]] = {}
        for grad in grads:
            by_device.setdefault(grad.device, []).append(grad)

        per_tensor: list[torch.Tensor] = []
        primary_device = grads[0].device
        for group in by_device.values():
            try:
                norms = torch._foreach_norm(group, 2.0)
            except (RuntimeError, TypeError):
                norms = [torch.linalg.vector_norm(t, 2.0) for t in group]
            for norm in norms:
                per_tensor.append(norm.detach().to(device=primary_device, dtype=torch.float32))

        return torch.linalg.vector_norm(torch.stack(per_tensor), 2.0)

    @torch.no_grad()
    def grad_norm(self) -> float:
        """Return the scalar global L2 gradient norm across projected and small parameters."""
        return float(self._unified_norm_tensor().item())

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm: float) -> torch.Tensor:
        """Clip projected and small gradients together in place; returns the pre-clip norm tensor."""
        self.sync_projected_grads_()
        total_norm = self._unified_norm_tensor()
        if max_norm > 0.0 and math.isfinite(max_norm):
            clip_coef = (float(max_norm) / (total_norm + 1e-6)).clamp(max=1.0)
            coef_cache: dict[torch.device, torch.Tensor] = {clip_coef.device: clip_coef}
            for grad in self.iter_grad_tensors():
                coef = coef_cache.get(grad.device)
                if coef is None:
                    coef = clip_coef.to(device=grad.device)
                    coef_cache[grad.device] = coef
                grad.mul_(coef)
        return total_norm

    def zero_projected_grads(self) -> None:
        """Clear all accumulated projected gradient tensors."""
        for layer in self._layers.values():
            layer.gradient = None
        self._grads_synced = False

    def zero_grad(self, set_to_none: bool = True) -> None:  # type: ignore[override]
        """Clear both projected gradients and small parameter gradients."""
        for layer in self._layers.values():
            if set_to_none:
                layer.gradient = None
            elif layer.gradient is not None:
                layer.gradient.zero_()
        self._grads_synced = False
        super().zero_grad(set_to_none=set_to_none)

    # ------------------------------------------------------------------
    # Optimizer Step & Checkpoint Serialization
    # ------------------------------------------------------------------

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        """Apply one ActGRA update to projected BF16 weights and FP32-master small parameters."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self.sync_projected_grads_()
        if self.has_nonfinite_grads():
            raise FloatingPointError("ActGRA gradient is nonfinite")

        next_step = self.step_number + 1
        proj_group = self.param_groups[0]
        lr = float(proj_group["lr"])
        beta1, beta2 = proj_group["betas"]
        eps = float(proj_group["eps"])
        weight_decay = float(proj_group["weight_decay"])

        bias_correction1 = 1.0 - (beta1 ** next_step)
        bias_correction2 = 1.0 - (beta2 ** next_step)
        decay_factor = (1.0 - lr * weight_decay) if weight_decay > 0.0 else 1.0

        for layer in self._layers.values():
            grad = layer.gradient
            if grad is None:
                continue
            if layer.basis is None:
                raise RuntimeError(
                    f"ActGRA layer {layer.name!r} has no fitted projection basis at step {next_step}."
                )
            layer.variance.mul_(beta2).add_(
                grad.square().mean(dim=1, keepdim=True),
                alpha=1.0 - beta2,
            )
            momentum = layer.momentum.float().mul_(beta1).add_(grad, alpha=1.0 - beta1)
            layer.momentum.copy_(momentum)

            corrected_momentum = momentum.div_(bias_correction1)
            denom = layer.variance.div(bias_correction2).sqrt_().add_(eps)
            normalized = corrected_momentum.div_(denom)

            weight = layer.module.weight
            scale = -lr * math.sqrt(weight.shape[1] / layer.rank)
            update = normalized.mul_(scale).to(torch.bfloat16)
            layer.remainder.add_low_rank_(
                weight,
                update,
                layer.basis,
                self._generators[weight.device],
                decay_factor=decay_factor,
                base_seed=self.seed,
                step=next_step,
                layer_seed=layer.seed,
            )
            layer.gradient = None

        if len(self.param_groups) > 1:
            small_group = self.param_groups[1]
            s_lr = float(small_group["lr"])
            s_beta1, s_beta2 = small_group["betas"]
            s_eps = float(small_group["eps"])
            s_wd = float(small_group["weight_decay"])
            s_bc1 = 1.0 - (s_beta1 ** next_step)
            s_bc2_sqrt = math.sqrt(1.0 - (s_beta2 ** next_step))
            step_size = s_lr / s_bc1

            for param in small_group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                grad_fp32 = grad.detach().float()
                st = self.state[param]
                if not st:
                    master = param.detach().to(dtype=torch.float32, copy=True)
                    st["master"] = master
                    st["exp_avg"] = torch.zeros_like(master)
                    st["exp_avg_sq"] = torch.zeros_like(master)
                master = st["master"]
                exp_avg = st["exp_avg"]
                exp_avg_sq = st["exp_avg_sq"]

                if s_wd > 0.0:
                    master.mul_(1.0 - s_lr * s_wd)
                exp_avg.mul_(s_beta1).add_(grad_fp32, alpha=1.0 - s_beta1)
                exp_avg_sq.mul_(s_beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - s_beta2)
                denom = (exp_avg_sq.sqrt() / s_bc2_sqrt).add_(s_eps)
                master.addcdiv_(exp_avg, denom, value=-step_size)
                param.data.copy_(master.to(dtype=param.dtype))

        self._grads_synced = False
        self.step_number = next_step
        return loss

    def state_dict(self) -> dict[str, Any]:
        """Serialize optimizer state using only plain Python primitives and tensors."""
        if self._calibrating:
            raise RuntimeError("Cannot save ActGRAOptimizer state during calibration")
        base = super().state_dict()
        base["actgra"] = {
            "version": 1,
            "step_number": int(self.step_number),
            "refitted_at": int(self._refitted_at),
            "settings": [
                int(self.rank),
                int(self.refresh),
                int(self.min_sketch_tokens),
                int(self.remainder_bits),
            ],
            "projected": {
                name: {
                    "basis": None if layer.basis is None else layer.basis.detach(),
                    "momentum": layer.momentum.detach(),
                    "variance": layer.variance.detach(),
                    "remainder": layer.remainder.counts.detach(),
                    "seed": int(layer.seed),
                }
                for name, layer in self._layers.items()
            },
            "rounding_rng": [
                generator.get_state().cpu() for generator in self._generators.values()
            ],
        }
        return base

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore optimizer state preserving FP32 masters/variances and CPU RNG byte tensors."""
        if self._calibrating:
            raise RuntimeError("Cannot load ActGRAOptimizer state during calibration")
        actgra_state = state_dict.get("actgra")
        if not isinstance(actgra_state, Mapping) or actgra_state.get("version") != 1:
            raise ValueError("Incompatible or missing 'actgra' section in optimizer state_dict")

        saved_settings = list(actgra_state.get("settings", ()))
        if len(saved_settings) < 4 or (
            int(saved_settings[0]) != self.rank
            or int(saved_settings[3]) != self.remainder_bits
        ):
            raise ValueError(
                "ActGRA checkpoint settings do not match current rank/remainder_bits: "
                f"saved={saved_settings!r}, current=({self.rank}, {self.remainder_bits})"
            )

        saved_projected = actgra_state.get("projected")
        if not isinstance(saved_projected, Mapping) or set(saved_projected.keys()) != set(
            self._layers.keys()
        ):
            raise ValueError("ActGRA checkpoint projected layers do not match the live model")

        saved_rng = actgra_state.get("rounding_rng")
        if saved_rng is not None and not isinstance(saved_rng, Sequence):
            raise ValueError("ActGRA checkpoint rounding_rng must be a sequence when present")

        raw_state = state_dict.get("state", {})
        raw_groups = state_dict.get("param_groups", [])
        saved_to_param: list[tuple[Any, nn.Parameter]] = []
        if len(raw_groups) == len(self.param_groups):
            for saved_grp, live_grp in zip(raw_groups, self.param_groups, strict=True):
                saved_ids = saved_grp.get("params", ())
                live_params = live_grp.get("params", ())
                if len(saved_ids) == len(live_params):
                    saved_to_param.extend(zip(saved_ids, live_params, strict=True))

        # Load base groups/state without mutating caller's dict, then restore FP32 dtypes
        # that torch.optim.Optimizer.load_state_dict downcasts to param.dtype (BF16).
        super().load_state_dict(
            {
                "state": raw_state,
                "param_groups": raw_groups,
            }
        )

        for saved_id, param in saved_to_param:
            saved_entry = raw_state.get(saved_id)
            if not isinstance(saved_entry, Mapping):
                continue
            live_entry = self.state.get(param)
            if not isinstance(live_entry, dict):
                continue
            for key in ("master", "exp_avg", "exp_avg_sq"):
                raw_val = saved_entry.get(key)
                if isinstance(raw_val, torch.Tensor):
                    live_entry[key] = (
                        raw_val.detach().to(device=param.device, dtype=torch.float32).clone()
                    )

        for param, entry in self.state.items():
            for key in ("master", "exp_avg", "exp_avg_sq"):
                tensor = entry.get(key)
                if isinstance(tensor, torch.Tensor) and tensor.dtype != torch.float32:
                    entry[key] = tensor.to(device=param.device, dtype=torch.float32)

        for name, layer in self._layers.items():
            saved = saved_projected[name]
            device = layer.module.weight.device
            basis = saved.get("basis")
            layer.basis = (
                None if basis is None else basis.detach().to(device=device, dtype=torch.bfloat16).clone()
            )
            layer.momentum.copy_(saved["momentum"].to(device=device, dtype=torch.bfloat16))
            layer.variance.copy_(saved["variance"].to(device=device, dtype=torch.float32))
            layer.remainder.counts.copy_(
                saved["remainder"].to(device=device, dtype=layer.remainder.counts.dtype)
            )
            layer.seed = int(saved["seed"])
            layer.gradient = None

        restored_step = int(actgra_state["step_number"])
        if isinstance(saved_rng, Sequence) and len(saved_rng) == len(self._generators):
            for idx, (generator, rng_state) in enumerate(
                zip(self._generators.values(), saved_rng, strict=True)
            ):
                state_bytes = rng_state.detach().to(device="cpu", dtype=torch.uint8).contiguous()
                if state_bytes.numel() == generator.get_state().numel():
                    generator.set_state(state_bytes)
                else:
                    fallback_seed = (
                        self.seed ^ (0x5A5A3C3C + idx) ^ (restored_step * _SPLITMIX_GAMMA)
                    ) & _SEED_MASK
                    generator.manual_seed(fallback_seed)
        else:
            for idx, generator in enumerate(self._generators.values()):
                fallback_seed = (
                    self.seed ^ (0x5A5A3C3C + idx) ^ (restored_step * _SPLITMIX_GAMMA)
                ) & _SEED_MASK
                generator.manual_seed(fallback_seed)

        self._grads_synced = False
        self.step_number = restored_step
        self._refitted_at = int(actgra_state["refitted_at"])


def unwrap_actgra_optimizer(optimizer: Any) -> ActGRAOptimizer | None:
    """Unwrap ``optimizer`` (including Accelerate wrappers) to an :class:`ActGRAOptimizer` or ``None``."""
    opt = optimizer
    seen: set[int] = set()
    while opt is not None and id(opt) not in seen:
        seen.add(id(opt))
        if isinstance(opt, ActGRAOptimizer):
            return opt
        opt = getattr(opt, "optimizer", None)
    return None


def _is_tokenized_batch(sample: Any) -> bool:
    if not isinstance(sample, Mapping):
        return False
    for key in ("input_ids", "chosen_input_ids", "prompt_ids"):
        val = sample.get(key)
        if isinstance(val, torch.Tensor) and val.numel() > 0:
            return True
    return False


def _move_to_device(tensor: Any, device: torch.device | None) -> Any:
    if device is None or not isinstance(tensor, torch.Tensor):
        return tensor
    return tensor.to(device=device, non_blocking=True) if tensor.device != device else tensor


def _calibration_forward_batches(
    sample: Mapping[str, Any],
    device: torch.device | None,
) -> list[tuple[dict[str, Any], torch.Tensor | None]]:
    """Extract ``(forward_kwargs, valid_token_mask)`` pairs from SFT, DPO, ORPO, or GRPO batches.

    ``valid_token_mask`` excludes padded positions and DDP zero-loss filler trajectories so
    ActGRA sketches see only real training tokens.
    """
    if isinstance(sample.get("prompt_ids"), torch.Tensor) and isinstance(
        sample.get("completion_ids"), torch.Tensor
    ):
        prompt_ids = _move_to_device(sample["prompt_ids"], device)
        completion_ids = _move_to_device(sample["completion_ids"], device)
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
        prompt_mask = sample.get("prompt_mask")
        completion_mask = sample.get("completion_mask")
        if isinstance(prompt_mask, torch.Tensor) and isinstance(completion_mask, torch.Tensor):
            attn_mask = torch.cat(
                [_move_to_device(prompt_mask, device), _move_to_device(completion_mask, device)],
                dim=1,
            )
            kwargs["attention_mask"] = attn_mask
            valid_mask: torch.Tensor = attn_mask > 0
        else:
            valid_mask = torch.ones_like(input_ids, dtype=torch.bool)

        batch_rows = int(input_ids.shape[0])
        tool_mask = sample.get("tool_mask")
        token_weights = sample.get("token_weights")
        if (
            isinstance(tool_mask, torch.Tensor)
            and tool_mask.ndim >= 2
            and int(tool_mask.shape[0]) == batch_rows
        ):
            row_active = (
                (_move_to_device(tool_mask, device) > 0).reshape(batch_rows, -1).any(dim=1)
            )
            valid_mask = valid_mask & row_active.unsqueeze(1)
        elif (
            isinstance(token_weights, torch.Tensor)
            and token_weights.ndim >= 2
            and int(token_weights.shape[0]) == batch_rows
        ):
            row_active = (
                (_move_to_device(token_weights, device).abs() > 0)
                .reshape(batch_rows, -1)
                .any(dim=1)
            )
            valid_mask = valid_mask & row_active.unsqueeze(1)
        if (
            isinstance(completion_mask, torch.Tensor)
            and completion_mask.ndim >= 2
            and int(completion_mask.shape[0]) == batch_rows
        ):
            comp_active = (
                (_move_to_device(completion_mask, device) > 0)
                .reshape(batch_rows, -1)
                .any(dim=1)
            )
            valid_mask = valid_mask & comp_active.unsqueeze(1)
        return [(kwargs, valid_mask)]

    if isinstance(sample.get("chosen_input_ids"), torch.Tensor):
        out: list[tuple[dict[str, Any], torch.Tensor | None]] = []
        for prefix in ("chosen_", "rejected_"):
            ids = sample.get(f"{prefix}input_ids")
            if not isinstance(ids, torch.Tensor):
                continue
            moved_ids = _move_to_device(ids, device)
            kwargs = {"input_ids": moved_ids, "use_cache": False}
            mask = sample.get(f"{prefix}attention_mask")
            valid_mask_pref: torch.Tensor | None = None
            if isinstance(mask, torch.Tensor):
                moved_mask = _move_to_device(mask, device)
                kwargs["attention_mask"] = moved_mask
                if tuple(moved_mask.shape) == tuple(moved_ids.shape):
                    valid_mask_pref = moved_mask > 0
            out.append((kwargs, valid_mask_pref))
        return out

    if isinstance(sample.get("input_ids"), torch.Tensor):
        moved_ids = _move_to_device(sample["input_ids"], device)
        kwargs = {"input_ids": moved_ids, "use_cache": False}
        for key in (
            "attention_mask",
            "position_ids",
            "cu_seq_lens_q",
            "cu_seq_lens_k",
            "seq_idx",
        ):
            val = sample.get(key)
            if isinstance(val, torch.Tensor):
                kwargs[key] = _move_to_device(val, device)
        for key in ("max_length_q", "max_length_k"):
            val = sample.get(key)
            if val is not None:
                kwargs[key] = (
                    _move_to_device(val, device) if isinstance(val, torch.Tensor) else val
                )
        attn = kwargs.get("attention_mask")
        valid_mask_sft: torch.Tensor | None = (
            (attn > 0)
            if isinstance(attn, torch.Tensor) and tuple(attn.shape) == tuple(moved_ids.shape)
            else None
        )
        return [(kwargs, valid_mask_sft)]

    return []


class _ActGRATrainerMixin:
    """Unified TRL trainer mixin wiring :class:`ActGRAOptimizer`, calibration, and clipping.

    Avoids forking any TRL training loop:
    - SFT / DPO / ORPO calibrate on prefetched accumulation windows inside ``get_batch_samples``.
    - GRPO calibrates on tokenized prompt+completion rollouts inside ``_prepare_inputs``.
    - Gradient clipping and norm reporting delegate to :class:`ActGRAOptimizer`'s unified protocol.
    """

    _actuator_actgra_base: type
    _actuator_actgra_config: ActGRAConfig | None = None

    def __init__(
        self,
        *args: Any,
        actgra_config: ActGRAConfig | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if actgra_config is not None:
            self._actuator_actgra_config = (
                actgra_config
                if isinstance(actgra_config, ActGRAConfig)
                else ActGRAConfig(**dict(actgra_config))
            )
        super().__init__(*args, **kwargs)

    def _resolve_actgra_config(self) -> ActGRAConfig:
        raw_cfg = getattr(self, "_actuator_actgra_config", None)
        if isinstance(raw_cfg, ActGRAConfig):
            base: ActGRAConfig | None = raw_cfg
        elif isinstance(raw_cfg, Mapping):
            base = ActGRAConfig(**dict(raw_cfg))
        else:
            base = None

        args = getattr(self, "args", None)
        if args is None:
            return base if base is not None else ActGRAConfig()

        def _finite_float(val: Any) -> float | None:
            if val is None or isinstance(val, bool):
                return None
            try:
                fval = float(val)
            except (TypeError, ValueError):
                return None
            return fval if math.isfinite(fval) else None

        lr = _finite_float(getattr(args, "learning_rate", None))
        wd = _finite_float(getattr(args, "weight_decay", None))
        clip = _finite_float(getattr(args, "max_grad_norm", None))
        b1 = _finite_float(getattr(args, "adam_beta1", None))
        b2 = _finite_float(getattr(args, "adam_beta2", None))
        eps = _finite_float(getattr(args, "adam_epsilon", None))
        raw_seed = getattr(args, "seed", None)
        seed = (
            int(raw_seed)
            if isinstance(raw_seed, int) and not isinstance(raw_seed, bool)
            else None
        )

        if base is None:
            eff_b1 = b1 if b1 is not None and 0.0 <= b1 < 1.0 else ACTGRA_DEFAULT_BETAS[0]
            eff_b2 = (
                b2
                if b2 is not None and 0.0 <= b2 < 1.0 and abs(b2 - 0.999) > 1e-12
                else ACTGRA_DEFAULT_BETAS[1]
            )
            return ActGRAConfig(
                lr=lr if lr is not None and lr > 0.0 else 1e-6,
                betas=(eff_b1, eff_b2),
                eps=eps if eps is not None and eps > 0.0 else ACTGRA_DEFAULT_EPS,
                weight_decay=wd if wd is not None and wd >= 0.0 else 0.0,
                max_grad_norm=clip if clip is not None and clip > 0.0 else 1.0,
                seed=seed if seed is not None else 42,
            )

        eff_lr = lr if lr is not None and lr > 0.0 else base.lr
        eff_wd = wd if wd is not None and wd >= 0.0 else base.weight_decay
        eff_clip = clip if clip is not None and clip > 0.0 else base.max_grad_norm
        eff_b1 = b1 if b1 is not None and 0.0 <= b1 < 1.0 else base.betas[0]
        if b2 is not None and 0.0 <= b2 < 1.0:
            if abs(b2 - 0.999) <= 1e-12 and base.betas[1] == ACTGRA_DEFAULT_BETAS[1]:
                eff_b2 = base.betas[1]
            else:
                eff_b2 = b2
        else:
            eff_b2 = base.betas[1]
        eff_eps = eps if eps is not None and eps > 0.0 else base.eps
        eff_seed = base.seed if base.seed != 42 else (seed if seed is not None else base.seed)
        return replace(
            base,
            lr=eff_lr,
            betas=(eff_b1, eff_b2),
            eps=eff_eps,
            weight_decay=eff_wd,
            max_grad_norm=eff_clip,
            seed=eff_seed,
        )

    def create_optimizer(self) -> Any:
        if getattr(self, "optimizer", None) is None:
            cfg = self._resolve_actgra_config()
            self.optimizer = ActGRAOptimizer(self.model, config=cfg)
            self.actuator_custom_optim = "actgra"
        return self.optimizer

    def _unwrap_actgra_optimizer(self) -> ActGRAOptimizer | None:
        return unwrap_actgra_optimizer(getattr(self, "optimizer", None))

    def _calibration_device(self) -> torch.device | None:
        accel = getattr(self, "accelerator", None)
        if accel is not None and getattr(accel, "device", None) is not None:
            return accel.device
        first = next(_unwrap_model(self.model).parameters(), None)
        return first.device if first is not None else None

    def _calibration_target(self) -> tuple[Any, bool]:
        """Return ``(callable_module, accepts_logits_to_keep)`` avoiding full-vocab LM head logits."""
        target = _unwrap_model(self.model)
        decoder = getattr(target, "base_model", None)
        if decoder is not None and decoder is not target and isinstance(decoder, nn.Module):
            try:
                sig = inspect.signature(decoder.forward)
            except (TypeError, ValueError):
                sig = None
            if sig is not None and "input_ids" in sig.parameters:
                return decoder, False
        accepts_ltk = False
        try:
            sig = inspect.signature(target.forward)
            accepts_ltk = "logits_to_keep" in sig.parameters
        except (TypeError, ValueError):
            accepts_ltk = False
        return target, accepts_ltk

    def _run_actgra_calibration(
        self,
        opt: ActGRAOptimizer,
        samples: Sequence[Mapping[str, Any]],
    ) -> None:
        device = self._calibration_device()
        fwd_batches: list[tuple[dict[str, Any], torch.Tensor | None]] = []
        for sample in samples:
            fwd_batches.extend(_calibration_forward_batches(sample, device))

        if _dist_world_size() > 1:
            comm_device = device if device is not None else next(
                iter(opt._generators), torch.device("cpu")
            )
            n_batches_t = torch.tensor([len(fwd_batches)], dtype=torch.int64, device=comm_device)
            torch.distributed.all_reduce(n_batches_t, op=torch.distributed.ReduceOp.MIN)
            n_batches = int(n_batches_t.item())
            if n_batches <= 0:
                return
            fwd_batches = fwd_batches[:n_batches]
        elif not fwd_batches:
            return

        target_mod, accepts_ltk = self._calibration_target()
        with opt.calibrate() as cal, torch.no_grad():
            for fwd_kwargs, valid_mask in fwd_batches:
                has_valid = valid_mask is None or bool(valid_mask.any().item())
                if has_valid:
                    if accepts_ltk and "logits_to_keep" not in fwd_kwargs:
                        fwd_kwargs["logits_to_keep"] = 1
                    cal.set_valid_mask(valid_mask)
                    try:
                        target_mod(**fwd_kwargs)
                    finally:
                        cal.set_valid_mask(None)
                if cal.done:
                    return

    def get_batch_samples(
        self,
        epoch_iterator: Any,
        num_batches: Any,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        result = super().get_batch_samples(epoch_iterator, num_batches, *args, **kwargs)
        batch_samples = result[0] if isinstance(result, tuple) and result else ()
        opt = self._unwrap_actgra_optimizer()
        if opt is not None and opt.needs_refit:
            tokenized = [sample for sample in batch_samples if _is_tokenized_batch(sample)]
            if tokenized or _dist_world_size() > 1:
                self._run_actgra_calibration(opt, tokenized)
        return result

    def _prepare_inputs(self, generation_batch: Any) -> Any:
        prepared = super()._prepare_inputs(generation_batch)
        opt = self._unwrap_actgra_optimizer()
        if opt is not None and opt.needs_refit and getattr(self.model, "training", False):
            candidates: list[Mapping[str, Any]] = []
            buffered = getattr(self, "_buffered_inputs", None)
            if isinstance(buffered, Sequence) and not isinstance(buffered, (str, bytes)):
                candidates = [item for item in buffered if _is_tokenized_batch(item)]
            if not candidates and _is_tokenized_batch(prepared):
                candidates = [prepared]
            if candidates or _dist_world_size() > 1:
                self._run_actgra_calibration(opt, candidates)
        return prepared

    def _clip_grad_norm(self, model: Any) -> Any:
        opt = self._unwrap_actgra_optimizer()
        if opt is not None:
            max_norm = float(getattr(self.args, "max_grad_norm", 0.0) or 0.0)
            return opt.clip_grad_norm_(max_norm)
        return super()._clip_grad_norm(model)

    def _get_grad_norm(self, model: Any, grad_norm: Any = None) -> Any:
        if grad_norm is None:
            opt = self._unwrap_actgra_optimizer()
            if opt is not None:
                grad_norm = opt.grad_norm()
        return super()._get_grad_norm(model, grad_norm=grad_norm)

    def train(self, *args: Any, **kwargs: Any) -> Any:
        accel = getattr(self, "accelerator", None)
        had_own = accel is not None and "clip_grad_norm_" in vars(accel)
        orig_clip = getattr(accel, "clip_grad_norm_", None) if accel is not None else None
        if accel is not None and callable(orig_clip):
            trainer_self = self

            def _actgra_accel_clip(
                parameters: Any,
                max_norm: float,
                norm_type: float = 2.0,
            ) -> Any:
                opt = trainer_self._unwrap_actgra_optimizer()
                if opt is not None and float(norm_type) == 2.0:
                    return opt.clip_grad_norm_(float(max_norm))
                return orig_clip(parameters, max_norm, norm_type=norm_type)

            accel.clip_grad_norm_ = _actgra_accel_clip
        try:
            return super().train(*args, **kwargs)
        finally:
            if accel is not None and callable(orig_clip):
                if had_own:
                    accel.clip_grad_norm_ = orig_clip
                else:
                    accel.__dict__.pop("clip_grad_norm_", None)


def make_actgra_trainer_class(base_cls: type) -> type:
    """Return a cached TRL trainer subclass combining :class:`_ActGRATrainerMixin` with ``base_cls``."""
    if issubclass(base_cls, _ActGRATrainerMixin):
        return base_cls
    cached = _ACTGRA_TRAINER_CLASSES.get(base_cls)
    if cached is not None:
        return cached
    made = type(
        f"ActGRA{base_cls.__name__}",
        (_ActGRATrainerMixin, base_cls),
        {
            "_actuator_actgra_base": base_cls,
            "__module__": __name__,
            "__doc__": base_cls.__doc__,
        },
    )
    _ACTGRA_TRAINER_CLASSES[base_cls] = made
    return made
