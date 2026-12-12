"""Deterministic perturbation, reward shaping, and precision-safe weight updates for ES.

Implements the mathematical core of Evolution Strategies for LLMs (arXiv:2509.24372) while
fixing three numerical/statistical bugs in the authors' reference implementation:

1. **Zero BF16 restore drift & zero BF16 update underflow**:
   - ``"fp32_cpu"`` (default): keeps exact FP32 master weights on CPU (optionally pinned on
     CUDA), materializes perturbed weights to the device in bounded chunks, restores from the
     exact master copy (zero drift), and accumulates updates in FP32 on CPU.
   - ``"bf16_cpu_sr"``: keeps exact base weights in model dtype on CPU (zero restore drift,
     half the host RAM of ``fp32_cpu``), accumulates deltas in FP32, and applies unbiased
     stochastic rounding when writing back to BF16/FP16 so tiny ``~1e-5`` updates never
     underflow to zero.
   - ``"native_inplace"``: in-place perturb/restore with a chunked FP32 step accumulator
     (zero extra host RAM; exact Algorithm 2 reproduction mode).
2. **True i.i.d. per-parameter seeding**: derives independent 63-bit seeds per parameter
   (and per chunk) via :func:`splitmix64` under ``noise_mode="iid"`` (default), while
   preserving ``noise_mode="layer_shared"`` for exact paper reproduction.
3. **Antithetic (mirrored) sampling & reward shaping**: emits ``(seed, +1.0)`` / ``(seed, -1.0)``
   pairs, folds pairs into ``N // 2`` noise regenerations during the update step, and supports
   both ``"z_score"`` and ``"centered_rank"`` shaping with an explicit zero-variance skip guard.

Zero third-party imports at module top-level: PyTorch is imported lazily inside runtime methods.
"""

from __future__ import annotations

import hashlib
import math
import os
import struct
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "MASTER_WEIGHT_MODES",
    "NOISE_MODES",
    "REWARD_SHAPING_MODES",
    "TorchESWeightManager",
    "derive_param_seed",
    "fold_antithetic_updates",
    "format_weight_digest",
    "sample_iteration_tasks",
    "shape_rewards",
    "splitmix64",
    "stochastic_round_to_dtype",
]

_MASK64 = (1 << 64) - 1
_MASK63 = (1 << 63) - 1
_CHUNK_ELEMS = 8_388_608  # 8M elems = 32 MiB in FP32 / 16 MiB in BF16
_CHECKSUM_SAMPLE_LIMIT = 2048
_SHARD_SEED_SALT = 0xA0761D6478BD642F
_LAYER_SHARED_SHARD_SALT = 0xD1B54A32D192ED03
_SR_SHARD_SALT = 0x9E3779B97F4A7C15
_QKV_KV_SLICE_SALT = 0x94D049BB133111EB

MASTER_WEIGHT_MODES: tuple[str, ...] = ("fp32_cpu", "bf16_cpu_sr", "native_inplace")
NOISE_MODES: tuple[str, ...] = ("iid", "layer_shared")
REWARD_SHAPING_MODES: tuple[str, ...] = ("z_score", "centered_rank")


def splitmix64(seed: int, index: int = 0) -> int:
    """Deterministic 64-bit SplitMix64 hash mixing ``seed`` and ``index``.

    Returns a non-negative 63-bit integer in ``[0, 2**63 - 1]`` so the derived seed is
    accepted directly by PyTorch ``Generator.manual_seed``, MLX ``mx.random.key``, and
    standard 64-bit RNGs across platforms without signed/unsigned overflow.
    """
    x = (int(seed) & _MASK64) ^ (((int(index) + 1) * 0x9E3779B97F4A7C15) & _MASK64)
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    x = (x ^ (x >> 31)) & _MASK64
    return x & _MASK63


def derive_param_seed(
    base_seed: int,
    param_index: int,
    noise_mode: str = "iid",
    *,
    shard_id: int = 0,
) -> int:
    """Derive a per-parameter RNG seed from ``base_seed``, ``param_index``, and ``shard_id``.

    - ``"iid"`` (default): mixes ``base_seed`` and ``param_index`` with :func:`splitmix64`
      so distinct layers of identical shape receive independent Gaussian noise.
    - ``"layer_shared"``: reuses ``base_seed`` for every replicated parameter to reproduce
      the paper's reference implementation verbatim.
    - ``shard_id``: when ``> 0`` (tensor-parallel sharded parameters on rank ``shard_id``),
      mixes ``shard_id`` with an independent domain salt so distinct TP shards of a global
      weight matrix never receive correlated noise, while replicated parameters keep
      ``shard_id=0`` so all TP ranks stay bitwise-synchronized.
    """
    sid = int(shard_id)
    if sid < 0:
        raise ValueError(f"shard_id must be >= 0, got {shard_id}")
    if noise_mode == "iid":
        if sid == 0:
            return splitmix64(base_seed, param_index)
        mixed_index = (
            ((int(param_index) + 1) << 20)
            ^ ((sid * 0x517CC1B727220A95) & _MASK64)
            ^ _SHARD_SEED_SALT
        ) & _MASK64
        return splitmix64(base_seed, mixed_index)
    if noise_mode == "layer_shared":
        if sid == 0:
            return int(base_seed) & _MASK63
        mixed_index = ((sid << 32) ^ _LAYER_SHARED_SHARD_SALT) & _MASK64
        return splitmix64(base_seed, mixed_index)
    raise ValueError(
        f"Unknown noise_mode {noise_mode!r}; expected one of {', '.join(NOISE_MODES)}"
    )


def _derive_chunk_seed(param_seed: int, chunk_index: int) -> int:
    """Derive a deterministic seed for chunk ``chunk_index`` of a parameter tensor."""
    if chunk_index == 0:
        return param_seed
    return splitmix64(param_seed, chunk_index)


def _checksum_sample_indices(total: int, max_samples: int = _CHECKSUM_SAMPLE_LIMIT) -> list[int]:
    """Return deterministic strided flat indices covering ``[0, total)`` including endpoints."""
    if total <= 0:
        return []
    if total <= max_samples:
        return list(range(total))
    stride = max(1, total // max_samples)
    indices = list(range(0, total, stride))
    if indices[-1] != total - 1:
        indices.append(total - 1)
    return indices


def _pack_fp32_samples(values: Sequence[float]) -> bytes:
    """Pack float samples as canonical little-endian IEEE-754 float32 (normalizing -0.0)."""
    normalized = [0.0 if v == 0.0 else float(v) for v in values]
    for v in normalized:
        if not math.isfinite(v):
            raise RuntimeError("Non-finite parameter detected in ES weights")
    return struct.pack(f"<{len(normalized)}f", *normalized)


def format_weight_digest(content_hex: str, total_sq: float) -> str:
    """Validate accumulated squared L2 norm and format the canonical ES content digest."""
    if not math.isfinite(total_sq) or total_sq < 0.0:
        raise RuntimeError("Non-finite parameter detected in ES weights")
    norm = math.sqrt(total_sq)
    if not math.isfinite(norm):
        raise RuntimeError("Non-finite parameter detected in ES weights")
    return f"sha256:{content_hex}|l2:{norm:.12e}"


def sample_iteration_tasks(
    iteration_seed: int,
    population_size: int,
    antithetic: bool = True,
) -> list[tuple[int, float]]:
    """Sample ``population_size`` deterministic ``(seed, sign)`` perturbation tasks.

    When ``antithetic=True``, ``population_size`` must be even; ``population_size // 2``
    independent base seeds are generated and emitted as mirrored ``(s, +1.0), (s, -1.0)`` pairs.
    """
    if population_size < 1:
        raise ValueError(f"population_size must be >= 1, got {population_size}")
    if antithetic:
        if population_size % 2 != 0:
            raise ValueError(
                f"antithetic sampling requires an even population_size, got {population_size}"
            )
        tasks: list[tuple[int, float]] = []
        for pair_idx in range(population_size // 2):
            base_seed = splitmix64(iteration_seed, pair_idx)
            tasks.append((base_seed, 1.0))
            tasks.append((base_seed, -1.0))
        return tasks
    return [(splitmix64(iteration_seed, idx), 1.0) for idx in range(population_size)]


def fold_antithetic_updates(
    tasks: Sequence[tuple[int, float]],
    coeffs: Sequence[float],
    antithetic: bool = True,
) -> list[tuple[int, float]]:
    """Combine signed perturbation tasks with normalized coefficients.

    For antithetic pairs ``(s, +1.0)`` and ``(s, -1.0)`` with coefficients ``z_pos`` and
    ``z_neg``, emits a single entry ``(s, z_pos - z_neg)`` so the weight update only
    regenerates ``N // 2`` noise draws while remaining mathematically identical to
    ``sum_i (coeff_i * sign_i * eps_i)``. Zero-weight entries are omitted.
    """
    if len(tasks) != len(coeffs):
        raise ValueError(
            f"tasks length ({len(tasks)}) does not match coeffs length ({len(coeffs)})"
        )
    if not antithetic:
        out: list[tuple[int, float]] = []
        for (seed, sign), coeff in zip(tasks, coeffs, strict=True):
            net = float(sign) * float(coeff)
            if net != 0.0 and math.isfinite(net):
                out.append((int(seed), net))
        return out

    # Preserve first-seen seed order while folding all signs sharing the same base seed.
    accum: dict[int, float] = {}
    order: list[int] = []
    for (seed, sign), coeff in zip(tasks, coeffs, strict=True):
        key = int(seed)
        if key not in accum:
            accum[key] = 0.0
            order.append(key)
        accum[key] += float(sign) * float(coeff)
    return [
        (seed, net)
        for seed in order
        if (net := accum[seed]) != 0.0 and math.isfinite(net)
    ]


def shape_rewards(
    rewards: Sequence[float],
    mode: str = "z_score",
) -> tuple[list[float], bool]:
    """Shape raw population rewards into ES update coefficients.

    Returns ``(coeffs, zero_variance_skipped)``. Whenever the population reward standard
    deviation is ``< 1e-8`` (or ``rewards`` is empty), returns all-zero coefficients and
    ``zero_variance_skipped=True`` so the trainer cleanly skips the weight update.

    Supported modes:
    - ``"z_score"``: ``(r - mean) / std``
    - ``"centered_rank"``: tie-safe mid-rank utility transform linearly mapped to ``[-0.5, 0.5]``
    """
    if mode not in REWARD_SHAPING_MODES:
        raise ValueError(
            f"Unknown reward_shaping {mode!r}; expected one of {', '.join(REWARD_SHAPING_MODES)}"
        )
    n = len(rewards)
    if n == 0:
        return [], True

    vals = [float(r) if math.isfinite(float(r)) else 0.0 for r in rewards]
    mean = math.fsum(vals) / n
    var = math.fsum((v - mean) ** 2 for v in vals) / n
    std = math.sqrt(var)
    if std < 1e-8:
        return [0.0] * n, True

    if mode == "z_score":
        return [(v - mean) / std for v in vals], False

    # Centered rank transform (Salimans et al. 2017) with average mid-ranks for ties.
    indexed = sorted(enumerate(vals), key=lambda pair: pair[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j - 1)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    denom = float(n - 1) if n > 1 else 1.0
    return [r / denom - 0.5 for r in ranks], False


def stochastic_round_to_dtype(
    tensor_fp32: Any,
    target_dtype: Any,
    *,
    generator: Any | None = None,
) -> Any:
    """Unbiased stochastic rounding from an FP32 tensor to ``target_dtype`` (BF16/FP16/FP32).

    For ``torch.bfloat16``, adds uniform random 16-bit integer noise to the lower 16 mantissa
    bits of the IEEE-754 sign-magnitude FP32 representation before truncating to BF16, ensuring
    ``E[round(x)] == x`` for every finite positive or negative value so tiny ES updates
    (``~1e-5``) accumulate without underflowing to zero.
    """
    import torch

    if target_dtype == torch.float32:
        return tensor_fp32
    if target_dtype == torch.float64:
        return tensor_fp32.to(torch.float64)

    x = tensor_fp32.contiguous()
    if target_dtype == torch.bfloat16:
        bits = x.view(torch.int32)
        rand_low16 = torch.randint(
            0,
            1 << 16,
            bits.shape,
            dtype=torch.int32,
            device=bits.device,
            generator=generator,
        )
        rounded_bits = (bits + rand_low16) & (-65536)
        rounded = rounded_bits.view(torch.float32).to(torch.bfloat16)
        # Preserve non-finite entries untouched (prevent carry corrupting NaN/Inf).
        finite = torch.isfinite(x)
        if not bool(finite.all()):
            rounded = torch.where(finite, rounded, x.to(torch.bfloat16))
        return rounded

    if target_dtype == torch.float16:
        # Unbiased stochastic rounding for FP16 using exact neighbor interpolation.
        nearest = x.to(torch.float16)
        nearest_f32 = nearest.to(torch.float32)
        diff = x - nearest_f32
        direction = torch.where(
            diff >= 0,
            torch.full_like(nearest, float("inf")),
            torch.full_like(nearest, float("-inf")),
        )
        other = torch.nextafter(nearest, direction)
        other_f32 = other.to(torch.float32)
        gap = (other_f32 - nearest_f32).abs()
        prob = torch.where(gap > 0, (diff.abs() / gap.clamp_min(1e-38)).clamp(0.0, 1.0), 0.0)
        u = torch.rand(x.shape, dtype=torch.float32, device=x.device, generator=generator)
        chosen = torch.where(u < prob, other, nearest)
        finite = torch.isfinite(x)
        if not bool(finite.all()):
            chosen = torch.where(finite, chosen, nearest)
        return chosen

    return x.to(target_dtype)


class TorchESWeightManager:
    """Precision-safe, bounded-VRAM weight perturbation and update manager for PyTorch models.

    Tracks all eligible floating-point parameters in deterministic name-sorted order so
    independent worker processes map ``param_index`` identically without IPC synchronization.
    All noise generation, perturbation, restoration, and accumulation run in bounded flat chunks
    (<= 32 MiB FP32 scratch per tensor) so even large ``lm_head`` projections never spike VRAM.
    """

    def __init__(
        self,
        model: Any,
        *,
        master_weights: str = "fp32_cpu",
        noise_mode: str = "iid",
        trainable_only: bool = False,
        sr_seed: int = 0,
        chunk_elems: int = _CHUNK_ELEMS,
        tp_rank: int = 0,
        tp_size: int = 1,
        sharded_param_names: set[str] | frozenset[str] | None = None,
        qkv_slices: Mapping[str, tuple[int, int, int, int]] | None = None,
    ) -> None:
        import torch

        if master_weights not in MASTER_WEIGHT_MODES:
            raise ValueError(
                f"Unknown master_weights {master_weights!r}; "
                f"expected one of {', '.join(MASTER_WEIGHT_MODES)}"
            )
        if noise_mode not in NOISE_MODES:
            raise ValueError(
                f"Unknown noise_mode {noise_mode!r}; expected one of {', '.join(NOISE_MODES)}"
            )
        if chunk_elems <= 0:
            raise ValueError(f"chunk_elems must be > 0, got {chunk_elems}")
        if int(tp_size) < 1:
            raise ValueError(f"tp_size must be >= 1, got {tp_size}")
        if not (0 <= int(tp_rank) < int(tp_size)):
            raise ValueError(f"tp_rank must be in [0, {tp_size}), got {tp_rank}")

        self.master_weights = master_weights
        self.noise_mode = noise_mode
        self.trainable_only = trainable_only
        self.chunk_elems = int(chunk_elems)
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self._sr_step = 0
        self._sr_base_seed = int(sr_seed)
        self._active_perturbation: tuple[int, float, float] | None = None

        selected: list[tuple[str, Any]] = []
        for name, param in sorted(model.named_parameters(), key=lambda item: item[0]):
            if not param.is_floating_point():
                continue
            if trainable_only and not param.requires_grad:
                continue
            selected.append((name, param))
        if not selected:
            raise ValueError(
                "No eligible floating-point parameters found for ES "
                f"(trainable_only={trainable_only})"
            )

        self._params: list[tuple[str, Any]] = selected
        self._shard_ids: list[int] = []
        self._qkv_slices: list[tuple[int, int, int, int] | None] = []
        for name, param in selected:
            if self.tp_size <= 1:
                self._shard_ids.append(0)
            elif sharded_param_names is not None:
                self._shard_ids.append(self.tp_rank if name in sharded_param_names else 0)
            elif (
                getattr(param, "is_sharded", False)
                or isinstance(getattr(param, "output_dim", None), int)
                or isinstance(getattr(param, "input_dim", None), int)
            ):
                self._shard_ids.append(self.tp_rank)
            else:
                self._shard_ids.append(0)

            slice_spec = qkv_slices.get(name) if qkv_slices else None
            if slice_spec is not None:
                q_rows, kv_rows, q_shard_id, kv_shard_id = (int(v) for v in slice_spec)
                if (
                    param.ndim < 1
                    or q_rows <= 0
                    or kv_rows <= 0
                    or q_rows + 2 * kv_rows != int(param.shape[0])
                    or q_shard_id < 0
                    or kv_shard_id < 0
                ):
                    raise ValueError(
                        f"Invalid qkv_slices metadata {slice_spec!r} for parameter {name!r} "
                        f"with shape {tuple(param.shape)}"
                    )
                self._qkv_slices.append((q_rows, kv_rows, q_shard_id, kv_shard_id))
            else:
                self._qkv_slices.append(None)
        self._masters: list[Any] | None = None

        has_cuda = torch.cuda.is_available() and any(p.device.type == "cuda" for _, p in selected)
        if master_weights == "fp32_cpu":
            masters: list[Any] = []
            for _name, param in selected:
                cpu_copy = param.detach().to(device="cpu", dtype=torch.float32, copy=True)
                if has_cuda:
                    try:
                        cpu_copy = cpu_copy.pin_memory()
                    except RuntimeError:
                        pass
                masters.append(cpu_copy)
            self._masters = masters
        elif master_weights == "bf16_cpu_sr":
            masters = []
            for _name, param in selected:
                cpu_copy = param.detach().to(device="cpu", dtype=param.dtype, copy=True)
                if has_cuda:
                    try:
                        cpu_copy = cpu_copy.pin_memory()
                    except RuntimeError:
                        pass
                masters.append(cpu_copy)
            self._masters = masters

    @property
    def num_params(self) -> int:
        return len(self._params)

    @property
    def total_elements(self) -> int:
        return sum(int(p.numel()) for _, p in self._params)

    @property
    def is_perturbed(self) -> bool:
        return self._active_perturbation is not None

    @property
    def sr_step(self) -> int:
        return self._sr_step

    def _make_generator(self, device: Any, seed: int) -> Any:
        import torch

        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed) & _MASK63)
        return gen

    def _chunk_noise(self, length: int, device: Any, param_seed: int, chunk_idx: int) -> Any:
        import torch

        chunk_seed = _derive_chunk_seed(param_seed, chunk_idx)
        gen = self._make_generator(device, chunk_seed)
        return torch.randn(length, device=device, dtype=torch.float32, generator=gen)

    def _param_segments(self, idx: int, param: Any) -> list[tuple[int, int, int, int]]:
        """Return ``[(flat_start, flat_end, shard_id, slice_salt), ...]`` for parameter ``idx``.

        For normal parameters this is a single segment covering ``[0, numel)`` with
        ``slice_salt=0``. For TP-replicated fused QKV parameters (``tp_size > total_num_kv_heads``),
        splits Q (``[:q_rows]``, seeded by ``q_shard_id``) from K/V (``[q_rows:]``, seeded by
        ``kv_shard_id`` with ``_QKV_KV_SLICE_SALT``) so every TP rank holding a replica of the same
        KV head receives bitwise-identical noise and updates while Q remains independent per rank.
        """
        total = int(param.numel())
        qkv = self._qkv_slices[idx]
        if qkv is None:
            return [(0, total, self._shard_ids[idx], 0)]
        q_rows, _kv_rows, q_shard_id, kv_shard_id = qkv
        row_stride = total // int(param.shape[0])
        q_elems = q_rows * row_stride
        return [
            (0, q_elems, q_shard_id, 0),
            (q_elems, total, kv_shard_id, _QKV_KV_SLICE_SALT),
        ]

    def _segment_seed(self, base_seed: int, idx: int, shard_id: int, slice_salt: int) -> int:
        p_seed = derive_param_seed(base_seed, idx, self.noise_mode, shard_id=shard_id)
        if slice_salt:
            return splitmix64(p_seed, slice_salt)
        return p_seed

    def _segment_sr_seed(
        self, sr_step_seed: int, idx: int, shard_id: int, slice_salt: int
    ) -> int:
        base = (
            splitmix64(sr_step_seed, idx)
            if shard_id == 0
            else splitmix64(
                splitmix64(sr_step_seed, idx),
                ((shard_id << 24) ^ _SR_SHARD_SALT) & _MASK64,
            )
        )
        if slice_salt:
            return splitmix64(base, slice_salt)
        return base

    def perturb(self, seed: int, sigma: float, sign: float = 1.0) -> None:
        """Apply deterministic Gaussian perturbation ``sign * sigma * eps`` to all tracked weights."""
        import torch

        if self._active_perturbation is not None:
            self.restore()

        scale = float(sign) * float(sigma)
        with torch.no_grad():
            for idx, (_name, param) in enumerate(self._params):
                flat = param.data.view(-1)
                master_flat = self._masters[idx].view(-1) if self._masters is not None else None

                for seg_start, seg_end, shard_id, slice_salt in self._param_segments(idx, param):
                    p_seed = self._segment_seed(seed, idx, shard_id, slice_salt)
                    for chunk_idx, start in enumerate(range(seg_start, seg_end, self.chunk_elems)):
                        end = min(start + self.chunk_elems, seg_end)
                        eps = self._chunk_noise(end - start, param.device, p_seed, chunk_idx)
                        if master_flat is not None:
                            # copy=True prevents CPU fp32_cpu aliasing from mutating the immutable master!
                            base_chunk = master_flat[start:end].to(
                                device=param.device, dtype=torch.float32, copy=True
                            )
                            base_chunk.add_(eps, alpha=scale)
                            flat[start:end].copy_(base_chunk.to(dtype=param.dtype))
                        else:
                            flat[start:end].add_(eps.to(dtype=param.dtype), alpha=scale)

        self._active_perturbation = (int(seed), float(sigma), float(sign))

    def restore(self) -> None:
        """Restore exact unperturbed weights (zero drift for ``fp32_cpu`` and ``bf16_cpu_sr``)."""
        import torch

        if self._active_perturbation is None:
            return

        seed, sigma, sign = self._active_perturbation
        with torch.no_grad():
            if self._masters is not None:
                for idx, (_name, param) in enumerate(self._params):
                    flat = param.data.view(-1)
                    master_flat = self._masters[idx].view(-1)
                    total = flat.numel()
                    for start in range(0, total, self.chunk_elems):
                        end = min(start + self.chunk_elems, total)
                        flat[start:end].copy_(
                            master_flat[start:end].to(device=param.device, dtype=param.dtype)
                        )
            else:
                inv_scale = -float(sign) * float(sigma)
                for idx, (_name, param) in enumerate(self._params):
                    flat = param.data.view(-1)
                    for seg_start, seg_end, shard_id, slice_salt in self._param_segments(
                        idx, param
                    ):
                        p_seed = self._segment_seed(seed, idx, shard_id, slice_salt)
                        for chunk_idx, start in enumerate(
                            range(seg_start, seg_end, self.chunk_elems)
                        ):
                            end = min(start + self.chunk_elems, seg_end)
                            eps = self._chunk_noise(end - start, param.device, p_seed, chunk_idx)
                            flat[start:end].add_(eps.to(dtype=param.dtype), alpha=inv_scale)

        self._active_perturbation = None

    def apply_update(
        self,
        tasks: Sequence[tuple[int, float]],
        coeffs: Sequence[float],
        alpha: float,
        population_size: int,
        antithetic: bool = True,
    ) -> str:
        """Apply the ES gradient step ``theta += (alpha / N) * sum_i (coeff_i * sign_i * eps_i)``.

        Returns the post-update content digest for cross-worker parity verification.
        """
        import torch

        if self._active_perturbation is not None:
            self.restore()

        folded = fold_antithetic_updates(tasks, coeffs, antithetic=antithetic)
        if not folded or alpha == 0.0:
            return self.checksum()

        step_scale = float(alpha) / float(population_size)
        sr_step_seed = splitmix64(self._sr_base_seed, self._sr_step)
        self._sr_step += 1

        with torch.no_grad():
            for idx, (_name, param) in enumerate(self._params):
                flat = param.data.view(-1)
                master_flat = self._masters[idx].view(-1) if self._masters is not None else None

                for seg_start, seg_end, shard_id, slice_salt in self._param_segments(idx, param):
                    param_seeds = [
                        (
                            self._segment_seed(base_seed, idx, shard_id, slice_salt),
                            net_coeff,
                        )
                        for base_seed, net_coeff in folded
                    ]
                    sr_param_seed = self._segment_sr_seed(sr_step_seed, idx, shard_id, slice_salt)

                    for chunk_idx, start in enumerate(range(seg_start, seg_end, self.chunk_elems)):
                        end = min(start + self.chunk_elems, seg_end)
                        length = end - start
                        acc = torch.zeros(length, device=param.device, dtype=torch.float32)
                        for p_seed, net_coeff in param_seeds:
                            eps = self._chunk_noise(length, param.device, p_seed, chunk_idx)
                            acc.add_(eps, alpha=net_coeff)
                        acc.mul_(step_scale)

                        if self.master_weights == "fp32_cpu" and master_flat is not None:
                            delta_cpu = acc.to(device="cpu", dtype=torch.float32)
                            master_flat[start:end].add_(delta_cpu)
                            flat[start:end].copy_(
                                master_flat[start:end].to(device=param.device, dtype=param.dtype)
                            )
                        elif self.master_weights == "bf16_cpu_sr" and master_flat is not None:
                            updated_fp32 = master_flat[start:end].to(
                                device=param.device, dtype=torch.float32, copy=True
                            )
                            updated_fp32.add_(acc)
                            sr_gen = self._make_generator(
                                param.device,
                                splitmix64(sr_param_seed, chunk_idx),
                            )
                            rounded = stochastic_round_to_dtype(
                                updated_fp32, param.dtype, generator=sr_gen
                            )
                            master_flat[start:end].copy_(rounded.to(device="cpu"))
                            flat[start:end].copy_(rounded)
                        else:
                            flat[start:end].add_(acc.to(dtype=param.dtype))

        return self.checksum()

    def save_master_state(
        self,
        checkpoint_dir: str | Path,
        *,
        rank_suffix: str = "",
    ) -> dict[str, Any]:
        """Persist rolling FP32 master weights (when ``fp32_cpu``) and SR step metadata."""
        if self._active_perturbation is not None:
            self.restore()

        ckpt_path = Path(checkpoint_dir)
        ckpt_path.mkdir(parents=True, exist_ok=True)
        meta: dict[str, Any] = {
            "master_weights": self.master_weights,
            "sr_step": int(self._sr_step),
            "tp_rank": int(self.tp_rank),
            "tp_size": int(self.tp_size),
            "saved_master_file": None,
            "master_weights_files": [],
        }
        if self.master_weights == "fp32_cpu" and self._masters is not None:
            import torch

            master_name = f"es_master_weights{rank_suffix}.pt"
            dest = ckpt_path / master_name
            payload = {
                name: master.detach().to(device="cpu", dtype=torch.float32).contiguous()
                for (name, _param), master in zip(self._params, self._masters, strict=True)
            }
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{master_name}.", suffix=".tmp", dir=str(ckpt_path)
            )
            os.close(fd)
            try:
                torch.save(payload, tmp_name)
                os.replace(tmp_name, dest)
            except BaseException:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
            meta["saved_master_file"] = master_name
            meta["master_weights_files"] = [master_name]
        return meta

    def load_master_state(
        self,
        checkpoint_dir: str | Path,
        *,
        sr_step: int | None = None,
        rank_suffix: str = "",
    ) -> bool:
        """Restore exact FP32 master weights (when present) and ``sr_step`` from a checkpoint."""
        self._active_perturbation = None
        if sr_step is not None:
            self._sr_step = int(sr_step)

        if self.master_weights != "fp32_cpu" or self._masters is None:
            return False

        ckpt_path = Path(checkpoint_dir)
        master_file = ckpt_path / f"es_master_weights{rank_suffix}.pt"
        if not master_file.is_file():
            return False
        if master_file.stat().st_size <= 0:
            raise RuntimeError(
                f"Missing or unreadable ES FP32 master weights in checkpoint {ckpt_path}: "
                f"{master_file.name} is empty"
            )

        import torch

        try:
            try:
                saved = torch.load(str(master_file), map_location="cpu", weights_only=True)
            except TypeError:
                saved = torch.load(str(master_file), map_location="cpu")
        except Exception as exc:
            raise RuntimeError(
                f"Missing or unreadable ES FP32 master weights in checkpoint {ckpt_path}: "
                f"failed to load {master_file.name} ({exc})"
            ) from exc

        if not isinstance(saved, dict):
            raise RuntimeError(  # noqa: TRY004
                f"Corrupted ES master weights file {master_file}: expected state dict"
            )

        expected_names = [name for name, _ in self._params]
        missing = [name for name in expected_names if name not in saved]
        if missing:
            raise RuntimeError(
                f"ES master weights file {master_file} is missing {len(missing)} parameter(s), "
                f"starting with {missing[:3]}"
            )

        with torch.no_grad():
            for idx, (name, param) in enumerate(self._params):
                src = saved[name]
                if tuple(src.shape) != tuple(param.shape):
                    raise RuntimeError(
                        f"ES master weights shape mismatch for {name!r}: "
                        f"saved {tuple(src.shape)} vs model {tuple(param.shape)}"
                    )
                src_fp32 = src.detach().to(device="cpu", dtype=torch.float32, copy=True)
                self._masters[idx].copy_(src_fp32)
                flat = param.data.view(-1)
                master_flat = self._masters[idx].view(-1)
                total = flat.numel()
                for start in range(0, total, self.chunk_elems):
                    end = min(start + self.chunk_elems, total)
                    flat[start:end].copy_(
                        master_flat[start:end].to(device=param.device, dtype=param.dtype)
                    )
        return True

    def checksum(self) -> str:
        """Return a collision-resistant content digest (SHA-256 + L2 norm) of managed weights.

        Raises :class:`RuntimeError` if any parameter contains ``NaN`` or ``Inf``.
        """
        import torch

        hasher = hashlib.sha256()
        total_sq = 0.0
        with torch.no_grad():
            for name, param in self._params:
                flat = param.data.view(-1)
                total = flat.numel()
                hasher.update(name.encode("utf-8"))
                hasher.update(b"\x00")
                hasher.update(str(tuple(param.shape)).encode("utf-8"))
                hasher.update(b"\x00")

                param_sq = 0.0
                for start in range(0, total, self.chunk_elems):
                    end = min(start + self.chunk_elems, total)
                    chunk = flat[start:end]
                    if not bool(torch.isfinite(chunk).all()):
                        raise RuntimeError(
                            f"Non-finite parameter detected in ES weights ({name!r})"
                        )
                    # Always move to CPU before float64 conversion so Apple Silicon MPS never
                    # allocates an unsupported torch.float64 device tensor while keeping exact
                    # bit-identical float64 L2 accumulation across CUDA, CPU, and MPS.
                    chunk_f64 = chunk.detach().cpu().to(dtype=torch.float64)
                    dot_val = float(torch.dot(chunk_f64, chunk_f64).item())
                    if not math.isfinite(dot_val) or dot_val < 0.0:
                        raise RuntimeError(
                            f"Non-finite parameter detected in ES weights ({name!r})"
                        )
                    param_sq += dot_val
                if not math.isfinite(param_sq):
                    raise RuntimeError(f"Non-finite parameter detected in ES weights ({name!r})")
                total_sq += param_sq
                hasher.update(struct.pack("<d", param_sq))

                sample_idx = _checksum_sample_indices(total)
                if sample_idx:
                    idx_t = torch.tensor(sample_idx, dtype=torch.long, device=flat.device)
                    samples = flat.index_select(0, idx_t).detach().cpu().to(dtype=torch.float32)
                    hasher.update(_pack_fp32_samples(samples.tolist()))

        return format_weight_digest(hasher.hexdigest(), total_sq)
