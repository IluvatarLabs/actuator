"""Core ActGRA configuration, SplitMix64 rounding remainder, projection state, and model prep."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
import os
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


def _to_signed_int64(value: int) -> int:
    masked = value & _UINT_MASK
    return masked - (1 << 64) if masked >= (1 << 63) else masked


def _splitmix_hash(state: int) -> int:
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
    """Stateless SplitMix64 uniform ``[0, 1)`` FP32 draws (bit-identical across CPU/CUDA/DDP)."""
    numel = math.prod(int(dim) for dim in shape)
    if numel == 0:
        return torch.empty(shape, device=device, dtype=torch.float32)

    z = torch.arange(element_offset, element_offset + numel, device=device, dtype=torch.int64)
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
    try:
        parsed = int(os.environ.get("WORLD_SIZE", ""))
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


_NON_BOOL_CONFIG_FIELDS = (
    "rank",
    "refresh",
    "min_sketch_tokens",
    "remainder_bits",
    "lr",
    "eps",
    "weight_decay",
    "max_grad_norm",
    "seed",
    "chunk_rows",
)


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
        for fname in _NON_BOOL_CONFIG_FIELDS:
            _check_not_bool(fname, getattr(self, fname))
        if not isinstance(self.rank, int) or self.rank < 1:
            raise ValueError(f"ActGRAConfig.rank must be an integer >= 1, got {self.rank!r}")
        if not isinstance(self.refresh, int) or self.refresh < 1:
            raise ValueError(f"ActGRAConfig.refresh must be an integer >= 1, got {self.refresh!r}")
        if not isinstance(self.min_sketch_tokens, int) or self.min_sketch_tokens < 1:
            raise ValueError(
                (
                    "ActGRAConfig.min_sketch_tokens must be an integer >= 1, got "
                    f"{self.min_sketch_tokens!r}"
                )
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
        if not isinstance(self.chunk_rows, int) or self.chunk_rows < 2 or self.chunk_rows % 2 != 0:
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
        ea = getattr(recipe, "engine_args", None)
        ea = ea if isinstance(ea, Mapping) else {}
        ta = getattr(recipe, "trainer_args", None)
        ta = ta if isinstance(ta, Mapping) else {}

        rank = getattr(settings, "actgra_rank", None)
        remainder_bits = getattr(settings, "actgra_remainder_bits", None)
        refresh = ea.get("actgra_refresh")
        min_sketch_tokens = ea.get("actgra_min_sketch_tokens")

        resolved_lr = (
            lr
            if lr is not None
            else ta.get("learning_rate", getattr(settings, "learning_rate", None))
        )
        resolved_wd = (
            weight_decay
            if weight_decay is not None
            else ta.get("weight_decay", getattr(settings, "weight_decay", None))
        )
        resolved_clip = max_grad_norm
        if resolved_clip is None:
            cand = ta.get("max_grad_norm", getattr(settings, "max_grad_norm", None))
            if cand is not None and float(cand) > 0.0:
                resolved_clip = float(cand)
        raw_b1 = ta.get("adam_beta1")
        raw_b2 = ta.get("adam_beta2")
        resolved_betas = (
            ACTGRA_DEFAULT_BETAS[0] if raw_b1 is None else float(raw_b1),
            ACTGRA_DEFAULT_BETAS[1] if raw_b2 is None else float(raw_b2),
        )
        raw_eps = ta.get("adam_epsilon")
        resolved_seed = seed if seed is not None else getattr(settings, "seed", None)

        return cls(
            rank=ACTGRA_DEFAULT_RANK if rank is None else int(rank),
            refresh=ACTGRA_DEFAULT_REFRESH if refresh is None else int(refresh),
            min_sketch_tokens=(
                ACTGRA_DEFAULT_MIN_SKETCH_TOKENS
                if min_sketch_tokens is None
                else int(min_sketch_tokens)
            ),
            remainder_bits=ACTGRA_DEFAULT_REMAINDER_BITS
            if remainder_bits is None
            else int(remainder_bits),
            lr=1e-6 if resolved_lr is None else float(resolved_lr),
            betas=resolved_betas,
            eps=ACTGRA_DEFAULT_EPS if raw_eps is None else float(raw_eps),
            weight_decay=0.0 if resolved_wd is None else float(resolved_wd),
            max_grad_norm=1.0 if resolved_clip is None else float(resolved_clip),
            seed=42 if resolved_seed is None else int(resolved_seed),
        )


def _half_ulp(weight_fp32: torch.Tensor) -> torch.Tensor:
    """Return half of one BF16 ULP for each FP32 entry (clamped at ``2^-23``)."""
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
        if (
            not isinstance(chunk_rows, int)
            or isinstance(chunk_rows, bool)
            or chunk_rows < 2
            or chunk_rows % 2 != 0
        ):
            raise ValueError(
                f"RoundingRemainder chunk_rows must be an even integer >= 2, got {chunk_rows!r}"
            )
        self.bits = bits
        self.chunk_rows = chunk_rows
        self._standalone_step = 0
        if bits == 4:
            self.counts = torch.full(
                ((weight.numel() + 1) // 2,), 0x88, dtype=torch.uint8, device=weight.device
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
        """Apply ``decay_factor * (W + remainder) + update @ basis`` in bounded row chunks."""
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

        base_key_signed = _to_signed_int64(
            _splitmix_hash(
                (eff_base_seed & _UINT_MASK)
                ^ ((eff_step * _SPLITMIX_GAMMA) & _UINT_MASK)
                ^ ((int(layer_seed) * _SPLITMIX_MUL_A) & _UINT_MASK)
            )
        )
        row_count, width = weight.shape
        for start in range(0, row_count, self.chunk_rows):
            stop = min(start + self.chunk_rows, row_count)
            if self.bits == 4:
                stored_counts = self.counts[(start * width) // 2 : (stop * width + 1) // 2]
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
        lifted = (update if update.dtype == basis.dtype else update.to(dtype=basis.dtype)) @ basis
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
            self.module.weight, self.remainder_bits, chunk_rows=self.chunk_rows
        )

    @torch.no_grad()
    def refit(self, activation_sketch: torch.Tensor, tokens: int, seed: int) -> None:
        """Fit sign-canonicalized reduced QR basis (rank-0 broadcast under DDP) and transport momentum."""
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
                (basis_rows, width), dtype=torch.float32, device=activation_sketch.device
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

    def add(self, inputs: torch.Tensor, *, valid_mask: torch.Tensor | None = None) -> None:
        activations = inputs.detach().reshape(-1, inputs.shape[-1])
        if activations.numel() == 0:
            return
        used_mask = False
        if valid_mask is not None:
            mask_flat = valid_mask.reshape(-1)
            if mask_flat.numel() == activations.shape[0]:
                if mask_flat.device != activations.device:
                    mask_flat = mask_flat.to(device=activations.device, non_blocking=True)
                activations = activations[mask_flat]
                used_mask = True
        if not used_mask:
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
    """Autograd function projecting inputs onto the active basis without allocating dense dW."""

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
        parent = modules.get(name.rsplit(".", 1)[0] if "." in name else "")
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


def _collect_decoder_and_router_ids(
    model: nn.Module, layer_lists: list[Any]
) -> tuple[set[int], set[int], set[int], set[int], list[str], bool]:
    decoder_module_ids: set[int] = set()
    decoder_param_ids: set[int] = set()
    for layer_list in layer_lists:
        for layer in layer_list:
            decoder_module_ids.update(id(mod) for mod in layer.modules())
            decoder_param_ids.update(id(param) for param in layer.parameters())

    for mod_name, mod in model.named_modules():
        if id(mod) not in decoder_module_ids or _in_tower(mod_name) or isinstance(mod, nn.Conv1d):
            continue
        for param_name, param in mod.named_parameters(recurse=False):
            full_name = f"{mod_name}.{param_name}" if mod_name else param_name
            if param.ndim >= 3 and not full_name.endswith("conv1d.weight"):
                raise ActuatorRefusal(
                    f"ActGRA does not support 3D stacked expert parameter {full_name!r} "
                    f"with shape {tuple(param.shape)}; use LoRA/QLoRA or layer offloading instead.",
                    code="model_unsupported",
                    facts={"optim": "actgra", "parameter": full_name, "shape": list(param.shape)},
                )

    moe_model = is_moe_model(model)
    routers = _discover_moe_routers(model, linear_only=False) if moe_model else []
    router_module_ids = {id(mod) for _, mod in routers}
    router_param_ids = {id(p) for _, router_mod in routers for p in router_mod.parameters()}
    frozen_routers = [router_name for router_name, _ in routers]
    return (
        decoder_module_ids,
        decoder_param_ids,
        router_module_ids,
        router_param_ids,
        frozen_routers,
        moe_model,
    )


def prepare_actgra_model(
    model: nn.Module,
    config: ActGRAConfig | None = None,
) -> dict[str, Any]:
    """Discover decoder linears generically and freeze ActGRA-managed weights before ``fastpath.install()``."""
    model = _unwrap_model(model)
    cfg = config if config is not None else ActGRAConfig()

    for param in model.parameters():
        if param.device.type == "cuda":
            if not torch.cuda.is_bf16_supported():
                raise ActuatorRefusal(
                    (
                        "ActGRA requires a CUDA GPU with native bfloat16 support (compute "
                        "capability >= 8.0)."
                    ),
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

    (
        decoder_module_ids,
        decoder_param_ids,
        router_module_ids,
        router_param_ids,
        frozen_routers,
        moe_model,
    ) = _collect_decoder_and_router_ids(model, layer_lists)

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
                (
                    f"ActGRA requires 2D weights for projected linear {name!r}, got shape "
                    f"{tuple(mod.weight.shape)}."
                ),
                code="model_unsupported",
                facts={"optim": "actgra", "module": name, "shape": list(mod.weight.shape)},
            )
        if mod.weight.dtype != torch.bfloat16:
            raise ActuatorRefusal(
                (
                    f"ActGRA requires bfloat16 weights for projected linear {name!r}, "
                    f"received {mod.weight.dtype}."
                ),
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
        elif param.ndim == 1 or (
            pid in decoder_param_ids and (pid in conv1d_param_ids or name.endswith("conv1d.weight"))
        ):
            param.requires_grad_(True)
            small_params.append((name, param))
        else:
            raise ActuatorRefusal(
                (
                    f"ActGRA has no parameter update rule for {name!r} (shape="
                    f"{tuple(param.shape)}, ndim={param.ndim})."
                ),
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
    for mod in base_model.modules():
        if hasattr(mod, _ACTGRA_STATE_ATTR):
            delattr(mod, _ACTGRA_STATE_ATTR)
            own_fwd = vars(mod).get("forward")
            if getattr(own_fwd, "__func__", None) is _actgra_linear_forward:
                mod.__dict__.pop("forward", None)
    for target in (model, base_model):
        if hasattr(target, _ACTGRA_PREPARED_ATTR):
            delattr(target, _ACTGRA_PREPARED_ATTR)
