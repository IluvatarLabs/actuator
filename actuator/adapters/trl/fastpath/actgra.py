"""ActGRA: train every weight in bfloat16, with Adam on a projection of each gradient.

A linear's gradient is kept only along ``rank`` directions its inputs span, and what rounding the
update to bfloat16 would lose is carried in a few bits per weight.
"""

from __future__ import annotations

import functools
import math
import os
import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch._utils import _flatten_dense_tensors, _take_tensors, _unflatten_dense_tensors
from torch.nn.utils import clip_grads_with_norm_, get_total_norm
from torch.optim.adamw import adamw

from actuator.adapters.trl.fastpath._patch import Patches
from actuator.adapters.trl.rl_stability import _discover_moe_routers
from actuator.control.safety import _unwrap_model
from actuator.errors import ActuatorRefusal
from actuator.modeling.probes import _in_tower, discover_decoder_layers

_PREPARED = "_actuator_actgra_prepared"
_UNINSTALL = "_actuator_actgra_uninstall"
_BUCKET_BYTES = 32 * 1024 * 1024
_GOLDEN = 0x9E3779B1 - 2**32
_SMALLEST_HALF_ULP = 2.0**-23
_CHUNK_ROWS = 1024  # even, so that a chunk of 4-bit codes ends on a byte
_FORWARD_KEYS = (
    "input_ids",
    "attention_mask",
    "position_ids",
    "cu_seq_lens_q",
    "cu_seq_lens_k",
    "seq_idx",
    "max_length_q",
    "max_length_k",
)


def _world() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def _rank() -> int:
    return dist.get_rank() if _world() > 1 else 0


def _seed(*parts: int) -> int:
    return random.Random(repr(parts)).getrandbits(63)


def _refuse(message: str, code: str = "model_unsupported", **facts: Any) -> ActuatorRefusal:
    return ActuatorRefusal(message, code=code, facts={"optim": "actgra", **facts})


@dataclass(frozen=True)
class ActGRAConfig:
    rank: int = 128
    refresh: int = 8
    min_sketch_tokens: int = 4096
    remainder_bits: int = 4
    lr: float = 1e-6
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    weight_decay: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        rules = {
            "lr": (0.0 < self.lr < math.inf, "finite and > 0"),
            "eps": (0.0 < self.eps < math.inf, "finite and > 0"),
            "betas": (
                len(self.betas) == 2 and all(0.0 <= b < 1.0 for b in self.betas),
                "a pair of floats in [0, 1)",
            ),
            "weight_decay": (0.0 <= self.weight_decay < math.inf, "finite and >= 0"),
        }
        for name, (holds, wanted) in rules.items():
            if not holds:
                raise ValueError(
                    f"ActGRAConfig.{name} must be {wanted}, got {getattr(self, name)!r}"
                )

    @classmethod
    def from_recipe(cls, recipe: Any, *, seed: int | None = None) -> ActGRAConfig:
        """The recipe's settings; the trainer adds the learning rate, decay and epsilon it runs."""
        settings = recipe.trainer_settings
        engine = recipe.engine_args or {}
        trainer = recipe.trainer_args or {}
        asked = {
            "rank": settings.actgra_rank,
            "remainder_bits": settings.actgra_remainder_bits,
            "refresh": engine.get("actgra_refresh"),
            "min_sketch_tokens": engine.get("actgra_min_sketch_tokens"),
            "seed": seed,
        }
        betas = (trainer.get("adam_beta1", cls.betas[0]), trainer.get("adam_beta2", cls.betas[1]))
        return cls(betas=betas, **{k: int(v) for k, v in asked.items() if v is not None})


# --- Weights finer than bfloat16 ---


def _half_ulp(wide: torch.Tensor) -> torch.Tensor:
    """Half the gap to the next bfloat16 above each float32 number."""
    power = (wide.view(torch.int32) & 0x7F800000).view(torch.float32)
    return power.mul_(1.0 / 256.0).clamp_min_(_SMALLEST_HALF_ULP)


def _dither(like: torch.Tensor, key: int) -> torch.Tensor:
    """An even spread over ``[0, 1)`` that ``key`` shifts, the same on every kind of card."""
    steps = torch.arange(like.numel(), dtype=torch.int32, device=like.device)
    steps.mul_(_GOLDEN).add_(key % 2**32 - 2**31)
    return steps.to(torch.float32).mul_(2.0**-32).add_(0.5).view_as(like)


class RoundingRemainder:
    """What a bfloat16 weight lost to rounding, in 4 or 8 bits for each number.

    A code is one of ``2**bits`` even steps from half an ulp below the weight to half above it.
    """

    def __init__(self, weight: torch.Tensor, bits: int) -> None:
        self.bits = bits
        self.top = 2**bits - 1
        count = weight.numel() if bits == 8 else (weight.numel() + 1) // 2
        # The two codes on either side of zero.
        middle = 0x80 if bits == 8 else 0x87
        self.codes = torch.full((count,), middle, dtype=torch.uint8, device=weight.device)

    def _read(self, start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.bits == 8:
            stored = self.codes[start:stop]
            return stored, stored.float()
        stored = self.codes[start // 2 : (stop + 1) // 2]
        pairs = torch.stack((stored & 0x0F, stored >> 4), dim=1)
        return stored, pairs.flatten()[: stop - start].float()

    @torch.no_grad()
    def add_(
        self,
        weight: torch.Tensor,
        update: torch.Tensor,
        basis: torch.Tensor,
        *,
        keep: float = 1.0,
        key: int = 0,
    ) -> None:
        """``weight = weight * keep + update @ basis``, rounded up or down in proportion."""
        rows, width = weight.shape
        for row in range(0, rows, _CHUNK_ROWS):
            target = weight[row : row + _CHUNK_ROWS]
            start = row * width
            stored, codes = self._read(start, start + target.numel())
            wide = target.float()
            lost = codes.mul_(2.0 / self.top).sub_(1.0).view_as(wide).mul_(_half_ulp(wide))
            exact = wide.add_(lost)
            if keep != 1.0:
                exact.mul_(keep)
            exact.add_(update[row : row + _CHUNK_ROWS] @ basis)
            rounded = exact.to(torch.bfloat16)
            wide = rounded.float()
            place = exact.sub_(wide).div_(_half_ulp(wide)).add_(1.0).mul_(self.top / 2.0)
            place.add_(_dither(place, _seed(key, row))).floor_().clamp_(0.0, self.top)
            codes = place.to(torch.uint8).flatten()
            if self.bits == 4:
                low, high = F.pad(codes, (0, len(codes) % 2)).view(-1, 2).unbind(1)
                codes = low | (high << 4)
            stored.copy_(codes)
            target.copy_(rounded)


# --- One projected linear ---


class _Projected:
    """A linear trained through its projection: Adam state, basis, rounding remainder."""

    def __init__(self, name: str, module: nn.Linear, config: ActGRAConfig) -> None:
        self.name = name
        self.module = module
        weight = module.weight
        rows, width = weight.shape
        self.rank = min(config.rank, rows, width)
        self.basis: torch.Tensor | None = None
        self.grad: torch.Tensor | None = None
        self.unsynced = False
        self.momentum = weight.new_zeros((rows, self.rank))
        self.variance = weight.new_zeros((rows, 1), dtype=torch.float32)
        self.remainder = RoundingRemainder(weight, config.remainder_bits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.module.weight
        bias = self.module.bias
        if not torch.is_grad_enabled():
            return F.linear(x, weight, bias)
        if self.basis is None:
            raise RuntimeError(
                f"ActGRA layer {self.name!r} has no fitted projection basis; calibrate the "
                "optimizer before running forward/backward."
            )
        return _ProjectedProduct.apply(x, bias, weight, self)

    def fit(self, sketch: torch.Tensor) -> None:
        """Span the sketch's rows, and carry the momentum over to the new directions."""
        if _rank() == 0:
            typical = sketch.norm(dim=1).mean().clamp_min(1e-6)
            sketch.add_(
                torch.randn_like(sketch), alpha=1e-3 * float(typical) / sketch.shape[1] ** 0.5
            )
            basis = torch.linalg.qr(sketch.T).Q.T.contiguous()
        else:
            basis = torch.empty_like(sketch)
        if _world() > 1:
            dist.broadcast(basis, src=0)
        if self.basis is not None:
            self.momentum.copy_(self.momentum.float() @ (self.basis.float() @ basis.T))
        self.basis = basis.to(self.momentum.dtype)

    def step(self, group: Mapping[str, Any], number: int, key: int) -> None:
        first, second = group["betas"]
        lr = group["lr"]
        weight = self.module.weight
        grad = self.grad
        self.variance.mul_(second).add_(grad.square().mean(1, keepdim=True), alpha=1.0 - second)
        mean = self.momentum.float().mul_(first).add_(grad, alpha=1.0 - first)
        self.momentum.copy_(mean)
        spread = self.variance.div(1.0 - second**number).sqrt_().add_(group["eps"])
        size = -lr * math.sqrt(weight.shape[1] / self.rank) / (1.0 - first**number)
        update = mean.div_(spread).mul_(size).to(self.basis.dtype)
        keep = 1.0 - lr * group["weight_decay"]
        self.remainder.add_(weight, update, self.basis, keep=keep, key=key)


class _ProjectedProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Any, bias: Any, weight: Any, layer: _Projected) -> torch.Tensor:
        flat = x.detach().reshape(-1, x.shape[-1])
        ctx.save_for_backward(flat @ layer.basis.to(flat.dtype).T)
        ctx.layer = layer
        ctx.weight = weight
        ctx.dtypes = (x.dtype, None if bias is None else bias.dtype)
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, Any, None, None]:
        (seen,) = ctx.saved_tensors
        layer = ctx.layer
        rows = grad_out.reshape(-1, grad_out.shape[-1])
        part = (rows.T @ seen.to(rows.dtype)).float()
        layer.grad = part if layer.grad is None else layer.grad.add_(part)
        layer.unsynced = True
        grad_x = grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_x = (rows.to(ctx.weight.dtype) @ ctx.weight).to(ctx.dtypes[0])
            grad_x = grad_x.view(*grad_out.shape[:-1], -1)
        if ctx.needs_input_grad[1]:
            grad_bias = rows.sum(dim=0, dtype=torch.float32).to(ctx.dtypes[1])
        return grad_x, grad_bias, None, None


class _Sketch:
    """A random mix of the inputs one linear sees, one row for each direction to fit."""

    def __init__(self, layer: _Projected, enough: int, seed: int) -> None:
        weight = layer.module.weight
        self.layer = layer
        self.enough = enough
        self.tokens = 0
        self.value = weight.new_zeros((layer.rank, weight.shape[1]), dtype=torch.float32)
        self.generator = torch.Generator(weight.device).manual_seed(seed)

    def add(self, x: torch.Tensor, real: torch.Tensor | None, tokens: int) -> None:
        if self.tokens >= self.enough:
            return
        rows = x.reshape(-1, x.shape[-1])
        mix = torch.empty((len(self.value), len(rows)), device=x.device)
        mix.normal_(generator=self.generator)
        if real is not None and real.numel() == len(rows):
            mix.mul_(real.reshape(-1))
            self.tokens += tokens
        else:
            self.tokens += len(rows)
        self.value.addmm_(mix, rows.float())


# --- The model ---


@dataclass
class _Prepared:
    projected: list[tuple[str, nn.Linear]]
    small: list[nn.Parameter]


def prepare_actgra_model(model: nn.Module, config: ActGRAConfig | None = None) -> dict[str, Any]:
    """Choose what ActGRA projects, trains as it is, and freezes, before the fast path installs."""
    model = _unwrap_model(model)
    config = config or ActGRAConfig()
    kind = type(model).__name__
    device = next(model.parameters()).device
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise _refuse(
            "ActGRA requires a CUDA GPU with native bfloat16 support (compute capability >= 8.0).",
            code="hardware_unsupported",
            device=str(device),
        )
    decoder = discover_decoder_layers(model)
    if not decoder:
        raise _refuse(
            "ActGRA could not discover a text decoder layer stack on this model.", model_class=kind
        )
    embedding = model.get_input_embeddings()
    if embedding is None:
        raise _refuse(
            "ActGRA could not locate the model's input embedding module to anchor gradients.",
            model_class=kind,
        )
    routers = [module for _, module in _discover_moe_routers(model)]
    projected = []
    convolutions = set()
    for _, prefix, layer in decoder:
        for name, module in layer.named_modules(prefix=prefix):
            if isinstance(module, nn.Conv1d):
                convolutions.add(id(module.weight))
            elif isinstance(module, nn.Linear) and module not in routers:
                if module.weight.dtype != torch.bfloat16:
                    raise _refuse(
                        f"ActGRA requires bfloat16 weights for projected linear {name!r}, "
                        f"received {module.weight.dtype}.",
                        code="incompatible",
                        module=name,
                        dtype=str(module.weight.dtype),
                    )
                projected.append((name, module))
    if not projected:
        raise _refuse(
            "ActGRA discovered no eligible bfloat16 decoder linear layers to project.",
            model_class=kind,
        )
    still = [embedding, model.get_output_embeddings(), *routers]
    frozen = {id(p) for module in still if module is not None for p in module.parameters()}
    frozen.update(id(module.weight) for _, module in projected)
    small = []
    for name, parameter in model.named_parameters():
        shape = tuple(parameter.shape)
        trains = not (id(parameter) in frozen or _in_tower(name))
        parameter.requires_grad_(trains)
        if not trains:
            continue
        if len(shape) >= 3 and id(parameter) not in convolutions:
            raise _refuse(
                f"ActGRA does not support 3D stacked expert parameter {name!r} with shape "
                f"{shape}; use LoRA/QLoRA or layer offloading instead.",
                parameter=name,
                shape=list(shape),
            )
        if len(shape) == 2:
            raise _refuse(
                f"ActGRA has no parameter update rule for {name!r} (shape={shape}, ndim=2).",
                parameter=name,
                shape=list(shape),
            )
        small.append(parameter)
    world = max(_world(), int(os.environ.get("WORLD_SIZE") or 1))
    if world > 1 and not small:
        raise _refuse(
            "ActGRA under multi-GPU DDP requires at least one trainable small/1D parameter (for "
            "example RMSNorm or LayerNorm weights) so DistributedDataParallel can attach a "
            "gradient reducer.",
            world_size=world,
            small_params=0,
        )
    setattr(model, _PREPARED, _Prepared(projected, small))
    return {
        "projected_layers": len(projected),
        "small_params": len(small),
        "frozen_routers": len(routers),
        "rank": config.rank,
        "remainder_bits": config.remainder_bits,
    }


def uninstall_actgra(model: nn.Module) -> None:
    """Give every projected linear its own forward back."""
    model = _unwrap_model(model)
    undo = getattr(model, _UNINSTALL, None)
    if undo is not None:
        undo()
    vars(model).pop(_PREPARED, None)


class ActGRAOptimizer(torch.optim.Optimizer):
    """Projected Adam on decoder linears and AdamW in float32 on norms, biases and convolutions."""

    def __init__(self, model: nn.Module, config: ActGRAConfig | None = None) -> None:
        self.model = _unwrap_model(model)
        self.config = config or ActGRAConfig()
        if getattr(self.model, _PREPARED, None) is None:
            prepare_actgra_model(self.model, self.config)
        prepared = getattr(self.model, _PREPARED)
        uninstall_actgra(self.model)
        setattr(self.model, _PREPARED, prepared)
        self.step_number = 0
        self._fitted_at = -1
        self._layers = [_Projected(f"{n}.weight", m, self.config) for n, m in prepared.projected]
        defaults = {k: getattr(self.config, k) for k in ("lr", "betas", "eps", "weight_decay")}
        groups = [{"name": "actgra_projected", "params": []}]
        if prepared.small:
            groups.append({"name": "actgra_small", "params": prepared.small, "weight_decay": 0.0})
        super().__init__(groups, defaults)
        self._small = prepared.small
        for parameter in self._small:
            master = parameter.detach().to(torch.float32, copy=True)
            self.state[parameter] = {
                "master": master,
                "exp_avg": torch.zeros_like(master),
                "exp_avg_sq": torch.zeros_like(master),
            }
        self._patches = Patches()
        for layer in self._layers:
            self._patches.set(layer.module, "forward", layer.forward)
        self.model.enable_input_require_grads()
        setattr(self.model, _UNINSTALL, self.uninstall)

    def uninstall(self) -> None:
        self._patches.undo()
        self.model.disable_input_require_grads()
        for name in (_UNINSTALL, _PREPARED):
            vars(self.model).pop(name, None)

    # --- Fitting the projections ---

    @property
    def needs_refit(self) -> bool:
        due = self.step_number % self.config.refresh == 0 and self._fitted_at != self.step_number
        return due or any(layer.basis is None for layer in self._layers)

    def _tokens(self, sketches: Sequence[_Sketch]) -> list[int]:
        counts = torch.tensor([sketch.tokens for sketch in sketches])
        if _world() > 1:
            counts = counts.to(sketches[0].value.device)
            dist.all_reduce(counts)
        return counts.tolist()

    @torch.no_grad()
    def refit(self, forward: Callable[..., Any], batches: Sequence[tuple[dict, Any]]) -> None:
        """Fit every projection to the inputs ``forward`` gives it over ``(inputs, mask)`` pairs."""
        count = len(batches)
        if _world() > 1:
            fewest = torch.tensor(count, device=self._layers[0].momentum.device)
            dist.all_reduce(fewest, op=dist.ReduceOp.MIN)
            count = int(fewest)
        if count == 0:
            return
        enough = self.config.min_sketch_tokens
        when = (self.config.seed, self.step_number, _rank())
        sketches = [_Sketch(layer, enough, _seed(*when, i)) for i, layer in enumerate(self._layers)]
        mask = None
        tokens = 0

        def watch(sketch: _Sketch) -> Any:
            return sketch.layer.module.register_forward_pre_hook(
                lambda _module, inputs: sketch.add(inputs[0], mask, tokens)
            )

        hooks = [watch(sketch) for sketch in sketches]
        try:
            for inputs, mask in batches[:count]:
                tokens = 0 if mask is None else int(mask.sum())
                if mask is None or tokens:
                    forward(**inputs)
                if min(self._tokens(sketches)) >= enough:
                    break
        finally:
            for hook in hooks:
                hook.remove()
        missing = [
            sketch.layer.name
            for sketch, tokens in zip(sketches, self._tokens(sketches))
            if tokens == 0
        ]
        if missing:
            more = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
            raise RuntimeError(
                "Missing input activations during ActGRA calibration for "
                f"{', '.join(missing[:5])}{more}"
            )
        while sketches:
            sketch = sketches.pop()
            if _world() > 1:
                dist.reduce(sketch.value, dst=0)
            sketch.layer.fit(sketch.value)
        self._fitted_at = self.step_number

    # --- Gradients, as the trainer and the safety guard read them ---

    def _holders(self) -> list[Any]:
        return [holder for holder in (*self._layers, *self._small) if holder.grad is not None]

    def iter_grad_tensors(self) -> Iterator[torch.Tensor]:
        return (holder.grad for holder in self._holders())

    @torch.no_grad()
    def sync_projected_grads_(self) -> None:
        """Average the projected gradients over the ranks; DDP averages only its own parameters."""
        if _world() == 1 or not any(layer.unsynced for layer in self._layers):
            return
        used = torch.tensor(
            [layer.grad is not None for layer in self._layers],
            dtype=torch.int32,
            device=self._layers[0].momentum.device,
        )
        dist.all_reduce(used, op=dist.ReduceOp.MAX)
        grads = []
        for layer, anywhere in zip(self._layers, used.tolist()):
            layer.unsynced = False
            if anywhere:
                if layer.grad is None:
                    layer.grad = torch.zeros_like(layer.momentum, dtype=torch.float32)
                grads.append(layer.grad)
        for bucket in _take_tensors(grads, _BUCKET_BYTES):
            flat = _flatten_dense_tensors(bucket)
            dist.all_reduce(flat)
            flat.div_(_world())
            torch._foreach_copy_(bucket, _unflatten_dense_tensors(flat, bucket))

    @torch.no_grad()
    def _norm(self, order: float) -> torch.Tensor:
        self.sync_projected_grads_()
        return get_total_norm([grad.float() for grad in self.iter_grad_tensors()], order)

    def grad_norm(self) -> float:
        return float(self._norm(2.0))

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm: float) -> torch.Tensor:
        total = self._norm(2.0)
        if 0.0 < max_norm < math.inf:
            clip_grads_with_norm_(self._holders(), max_norm, total)
        return total

    def zero_projected_grads(self) -> None:
        for layer in self._layers:
            layer.grad = None
            layer.unsynced = False

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.zero_projected_grads()
        super().zero_grad(set_to_none=set_to_none)

    # --- The step ---

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if not math.isfinite(self._norm(math.inf)):
            raise FloatingPointError("ActGRA gradient is nonfinite")
        number = self.step_number + 1
        projected, *small = self.param_groups
        for index, layer in enumerate(self._layers):
            if layer.grad is not None:
                layer.step(projected, number, _seed(self.config.seed, number, index))
                layer.grad = None
        for group in small:
            self._step_small(group, number)
        self.step_number = number
        return loss

    def _step_small(self, group: Mapping[str, Any], number: int) -> None:
        moved = [p for p in group["params"] if p.grad is not None]
        states = [self.state[p] for p in moved]
        masters = [state["master"] for state in states]
        adamw(
            masters,
            [p.grad.float() for p in moved],
            [state["exp_avg"] for state in states],
            [state["exp_avg_sq"] for state in states],
            [],
            [torch.tensor(float(number - 1)) for _ in moved],
            amsgrad=False,
            beta1=group["betas"][0],
            beta2=group["betas"][1],
            lr=group["lr"],
            weight_decay=group["weight_decay"],
            eps=group["eps"],
            maximize=False,
        )
        torch._foreach_copy_(moved, masters)

    # --- Checkpoints ---

    def _settings(self) -> list[int]:
        c = self.config
        return [c.rank, c.refresh, c.min_sketch_tokens, c.remainder_bits]

    def state_dict(self) -> dict[str, Any]:
        projected = {
            layer.name: {
                "basis": layer.basis,
                "momentum": layer.momentum,
                "variance": layer.variance,
                "remainder": layer.remainder.codes,
            }
            for layer in self._layers
        }
        own = {
            "version": 2,
            "step_number": self.step_number,
            "refitted_at": self._fitted_at,
            "seed": self.config.seed,
            "settings": self._settings(),
            "projected": projected,
        }
        return {**super().state_dict(), "actgra": own}

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        saved = state_dict.get("actgra")
        if not isinstance(saved, Mapping) or saved.get("version") not in (1, 2):
            raise ValueError("Incompatible or missing 'actgra' section in optimizer state_dict")
        rank, _, _, bits = saved["settings"]
        if (rank, bits) != (self.config.rank, self.config.remainder_bits):
            raise ValueError(
                "ActGRA checkpoint settings do not match current rank/remainder_bits: "
                f"saved={saved['settings']!r}, current=({self.config.rank}, "
                f"{self.config.remainder_bits})"
            )
        projected = saved["projected"]
        if set(projected) != {layer.name for layer in self._layers}:
            raise ValueError("ActGRA checkpoint projected layers do not match the live model")
        # torch's own loading would round the float32 masters to the parameters' bfloat16.
        state = self.state
        super().load_state_dict({"state": {}, "param_groups": state_dict["param_groups"]})
        self.state = state
        for index, parameter in enumerate(self._small):
            for key, value in state_dict["state"][index].items():
                state[parameter][key].copy_(value)
        for layer in self._layers:
            own = projected[layer.name]
            layer.basis = None if own["basis"] is None else own["basis"].to(layer.momentum)
            layer.momentum.copy_(own["momentum"])
            layer.variance.copy_(own["variance"])
            codes = own["remainder"]
            if codes.dtype == torch.int8:  # version 1 counted 8-bit steps from zero
                codes = codes.short() + 128
            layer.remainder.codes.copy_(codes.flatten())
        self.zero_projected_grads()
        self.step_number = saved["step_number"]
        self._fitted_at = saved["refitted_at"]
        if saved.get("seed") is not None:
            self.config = replace(self.config, seed=int(saved["seed"]))


# --- The trainer ---


def _plain(sample: Mapping[str, Any]) -> tuple[dict[str, Any], Any]:
    inputs = {key: sample[key] for key in _FORWARD_KEYS if sample.get(key) is not None}
    mask = inputs.get("attention_mask")
    fits = mask is not None and mask.shape == inputs["input_ids"].shape
    return inputs, mask > 0 if fits else None


def _calibration_batches(sample: Any) -> list[tuple[dict[str, Any], Any]]:
    """The forward inputs of a training batch, each with the mask of its real tokens."""
    if not isinstance(sample, Mapping):
        return []
    if sample.get("completion_ids") is not None:
        ids = torch.cat([sample["prompt_ids"], sample["completion_ids"]], dim=1)
        mask = torch.cat([sample["prompt_mask"], sample["completion_mask"]], dim=1)
        real = mask > 0
        # A row no completion token of which is trained is filler.
        for key in ("completion_mask", "tool_mask", "token_weights"):
            if sample.get(key) is not None:
                real = real & (sample[key] != 0).any(dim=1, keepdim=True)
        return [({"input_ids": ids, "attention_mask": mask}, real)]
    if sample.get("chosen_input_ids") is not None:
        return [
            _plain({k.removeprefix(side): v for k, v in sample.items() if k.startswith(side)})
            for side in ("chosen_", "rejected_")
        ]
    return [_plain(sample)] if sample.get("input_ids") is not None else []


class _ActGRATrainerMixin:
    _actuator_actgra_base: type
    _actuator_actgra_config: ActGRAConfig | None = None

    def __init__(
        self, *args: Any, actgra_config: ActGRAConfig | None = None, **kwargs: Any
    ) -> None:
        self._actuator_actgra: ActGRAOptimizer | None = None
        self._actuator_actgra_config = actgra_config
        super().__init__(*args, **kwargs)

    def create_optimizer(self, *args: Any, **kwargs: Any) -> Any:
        if self.optimizer is None:
            config = replace(
                self._actuator_actgra_config or ActGRAConfig(),
                lr=self.args.learning_rate,
                weight_decay=self.args.weight_decay,
                eps=self.args.adam_epsilon,
            )
            self._actuator_actgra = ActGRAOptimizer(self.model, config)
            self.optimizer = self._actuator_actgra
            self.actuator_custom_optim = "actgra"
            self.accelerator.clip_grad_norm_ = self._actuator_clip
        return self.optimizer

    def _actuator_clip(self, _parameters: Any, max_norm: float, norm_type: float = 2.0) -> Any:
        """The projected gradients are no parameter's own, so the optimizer clips them all."""
        return self._actuator_actgra.clip_grad_norm_(max_norm)

    def _actuator_refit(self, samples: Sequence[Any]) -> None:
        from accelerate.utils import send_to_device

        batches = [
            send_to_device(batch, self.accelerator.device)
            for sample in samples
            for batch in _calibration_batches(sample)
        ]
        decoder = _unwrap_model(self.model).base_model
        self._actuator_actgra.refit(functools.partial(decoder, use_cache=False), batches)

    def get_batch_samples(self, *args: Any, **kwargs: Any) -> Any:
        batches, count = super().get_batch_samples(*args, **kwargs)
        if self._actuator_actgra is not None and self._actuator_actgra.needs_refit:
            self._actuator_refit(batches)
        return batches, count

    def _prepare_inputs(self, generation_batch: Any) -> Any:
        prepared = super()._prepare_inputs(generation_batch)
        optimizer = self._actuator_actgra
        # GRPO's batches exist only once it has generated them.
        if optimizer is not None and optimizer.needs_refit and self.model.training:
            self._actuator_refit(getattr(self, "_buffered_inputs", None) or [prepared])
        return prepared


@functools.cache
def make_actgra_trainer_class(base: type) -> type:
    if issubclass(base, _ActGRATrainerMixin):
        return base
    facts = {"_actuator_actgra_base": base, "__module__": __name__, "__doc__": base.__doc__}
    return type(f"ActGRA{base.__name__}", (_ActGRATrainerMixin, base), facts)
