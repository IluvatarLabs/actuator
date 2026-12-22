"""Clean-room Apache-2.0 ActGRA low-memory full-weight optimizer and TRL trainer mixin."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
import inspect
import math
import types
from typing import Any

import torch
from torch import nn

from actuator.adapters.trl.fastpath._actgra_core import (
    ACTGRA_DEFAULT_BETAS,
    ACTGRA_DEFAULT_CHUNK_ROWS,
    ACTGRA_DEFAULT_EPS,
    ACTGRA_DEFAULT_MIN_SKETCH_TOKENS,
    ACTGRA_DEFAULT_RANK,
    ACTGRA_DEFAULT_REFRESH,
    ACTGRA_DEFAULT_REMAINDER_BITS,
    _ACTGRA_PREPARED_ATTR,
    _ACTGRA_STATE_ATTR,
    _ACTGRA_UNINSTALL_ATTR,
    _SEED_MASK,
    _SPLITMIX_GAMMA,
    _SPLITMIX_MUL_A,
    _UINT_MASK,
    ActGRAConfig,
    RoundingRemainder,
    _ActivationSketch,
    _CalibrationHandle,
    _PreparedActGRA,
    _ProjectedLinear,
    _actgra_linear_forward,
    _dist_rank,
    _dist_world_size,
    _embed_anchor_hook,
    _splitmix_hash,
    _supports_reduce_avg,
    _unwrap_model,
    prepare_actgra_model,
    uninstall_actgra,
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

_ACTGRA_TRAINER_CLASSES: dict[type, type] = {}


def _raise_missing_calibration(missing: Sequence[str]) -> None:
    preview = ", ".join(missing[:5])
    suffix = f" (+{len(missing) - 5} more)" if len(missing) > 5 else ""
    raise RuntimeError(f"Missing input activations during ActGRA calibration for {preview}{suffix}")


class ActGRAOptimizer(torch.optim.Optimizer):
    """Low-memory full-weight BF16 optimizer using activation-projected gradients and remainders."""

    def __init__(self, model: nn.Module, config: ActGRAConfig | None = None) -> None:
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
            self._layers[layer_name] = _ProjectedLinear(
                name=layer_name,
                module=module,
                rank=cfg.rank,
                seed=layer_seed,
                remainder_bits=cfg.remainder_bits,
                chunk_rows=cfg.chunk_rows,
                _grads_synced_box=self._grads_synced_box,
            )
            device = module.weight.device
            if device not in self._generators:
                local_seed = (cfg.seed ^ (0x5A5A3C3C + len(self._generators))) & _SEED_MASK
                self._generators[device] = torch.Generator(device=device).manual_seed(local_seed)

        defaults = {
            "lr": float(cfg.lr),
            "betas": cfg.betas,
            "eps": float(cfg.eps),
            "weight_decay": float(cfg.weight_decay),
        }
        param_groups: list[dict[str, Any]] = [
            {"name": "actgra_projected", "params": [], **defaults}
        ]
        if self._small_params:
            param_groups.append(
                {
                    "name": "actgra_small",
                    "params": [param for _, param in self._small_params],
                    **defaults,
                    "weight_decay": 0.0,
                }
            )
        super().__init__(param_groups, defaults)

        for _, param in self._small_params:
            master = param.detach().to(dtype=torch.float32, copy=True)
            self.state[param] = {
                "master": master,
                "exp_avg": torch.zeros_like(master),
                "exp_avg_sq": torch.zeros_like(master),
            }

        for layer_state in self._layers.values():
            mod = layer_state.module
            self._saved_forwards.append((mod, "forward" in vars(mod), vars(mod).get("forward")))
            setattr(mod, _ACTGRA_STATE_ATTR, layer_state)
            setattr(mod, "forward", types.MethodType(_actgra_linear_forward, mod))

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
            self._hook_handles.pop().remove()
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
        return any(layer.basis is None for layer in self._layers.values()) or (
            self.step_number % self.refresh == 0 and self._refitted_at != self.step_number
        )

    def _finalize_calibration(
        self, sketches: dict[str, _ActivationSketch], comm_device: torch.device
    ) -> None:
        layer_items = list(self._layers.items())
        world_size = _dist_world_size()
        if world_size > 1 and layer_items:
            local_counts = [sketches[n].tokens if n in sketches else 0 for n, _ in layer_items]
            counts_t = torch.tensor(local_counts, dtype=torch.int64, device=comm_device)
            torch.distributed.all_reduce(counts_t, op=torch.distributed.ReduceOp.SUM)
            global_counts = counts_t.tolist()
            missing = [n for (n, _), c in zip(layer_items, global_counts, strict=True) if c <= 0]
            if missing:
                sketches.clear()
                _raise_missing_calibration(missing)
            for (name, layer), global_tokens in zip(layer_items, global_counts, strict=True):
                next_seed = (layer.seed + 100003) & _SEED_MASK
                sketch = sketches.pop(name, None)
                if sketch is None:
                    w = layer.module.weight
                    sketch = _ActivationSketch(
                        value=torch.zeros(
                            (layer.rank, w.shape[1]), device=w.device, dtype=torch.float32
                        ),
                        seed=next_seed,
                    )
                if not sketch.value.is_contiguous():
                    sketch.value = sketch.value.contiguous()
                torch.distributed.all_reduce(sketch.value, op=torch.distributed.ReduceOp.SUM)
                layer.refit(sketch.value, int(global_tokens), next_seed)
            return

        missing = [n for n in self._layers if n not in sketches or sketches[n].tokens <= 0]
        if missing:
            sketches.clear()
            _raise_missing_calibration(missing)
        for name, layer in layer_items:
            sketch = sketches.pop(name)
            layer.refit(sketch.value, sketch.tokens, (layer.seed + 100003) & _SEED_MASK)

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
        step_mix = (self.step_number * _SPLITMIX_MUL_A) & _UINT_MASK
        rank_mix = ((_dist_rank() + 1) * _SPLITMIX_GAMMA) & _UINT_MASK
        comm_device = next(
            (layer.module.weight.device for layer in self._layers.values()), torch.device("cpu")
        )
        cal_handle = _CalibrationHandle(
            sketches, list(self._layers.keys()), target_tokens, comm_device
        )

        def _make_pre_hook(layer: _ProjectedLinear) -> Any:
            next_layer_seed = (layer.seed + 100003) & _SEED_MASK
            rank_sketch_seed = _splitmix_hash(next_layer_seed ^ rank_mix ^ step_mix) & _SEED_MASK

            def _collect(_module: Any, inputs: tuple[Any, ...]) -> None:
                if not inputs or not isinstance(inputs[0], torch.Tensor):
                    return
                sketch = sketches.get(layer.name)
                if sketch is None:
                    w = layer.module.weight
                    sketch = _ActivationSketch(
                        value=torch.zeros(
                            (layer.rank, w.shape[1]), device=w.device, dtype=torch.float32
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

        self._finalize_calibration(sketches, comm_device)
        self._refitted_at = self.step_number

    @torch.no_grad()
    def sync_projected_grads_(self) -> None:
        """Idempotently all-reduce projected gradients across DDP ranks using AVG semantics."""
        if self._grads_synced:
            return
        world_size = _dist_world_size()
        layers = list(self._layers.values())
        if world_size <= 1 or not layers:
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
                op = torch.distributed.ReduceOp.AVG if use_avg else torch.distributed.ReduceOp.SUM
                pending.append(
                    (torch.distributed.all_reduce(grad, op=op, async_op=True), grad, use_avg)
                )
            inv_world = 1.0 / float(world_size)
            for work, grad, use_avg in pending:
                if work is not None:
                    work.wait()
                if not use_avg:
                    grad.mul_(inv_world)
        self._grads_synced = True

    def iter_grad_tensors(self) -> Iterator[torch.Tensor]:
        for layer in self._layers.values():
            if layer.gradient is not None:
                yield layer.gradient
        for _, param in self._small_params:
            if param.grad is not None:
                yield param.grad

    @torch.no_grad()
    def has_nonfinite_grads(self) -> bool:
        self.sync_projected_grads_()
        grads = list(self.iter_grad_tensors())
        if not grads:
            return False
        primary_device = grads[0].device
        flags = [(~torch.isfinite(g)).any().to(device=primary_device) for g in grads]
        return bool(torch.stack(flags).any().item())

    @torch.no_grad()
    def _unified_norm_tensor(self) -> torch.Tensor:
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
        return float(self._unified_norm_tensor().item())

    @torch.no_grad()
    def clip_grad_norm_(self, max_norm: float) -> torch.Tensor:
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
        for layer in self._layers.values():
            layer.gradient = None
        self._grads_synced = False

    def zero_grad(self, set_to_none: bool = True) -> None:
        for layer in self._layers.values():
            if set_to_none:
                layer.gradient = None
            elif layer.gradient is not None:
                layer.gradient.zero_()
        self._grads_synced = False
        super().zero_grad(set_to_none=set_to_none)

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
        bias_correction1 = 1.0 - (beta1**next_step)
        bias_correction2 = 1.0 - (beta2**next_step)
        decay_factor = (1.0 - lr * weight_decay) if weight_decay > 0.0 else 1.0

        for layer in self._layers.values():
            grad = layer.gradient
            if grad is None:
                continue
            if layer.basis is None:
                raise RuntimeError(
                    (
                        f"ActGRA layer {layer.name!r} has no fitted projection basis at step "
                        f"{next_step}."
                    )
                )
            layer.variance.mul_(beta2).add_(
                grad.square().mean(dim=1, keepdim=True), alpha=1.0 - beta2
            )
            momentum = layer.momentum.float().mul_(beta1).add_(grad, alpha=1.0 - beta1)
            layer.momentum.copy_(momentum)
            denom = layer.variance.div(bias_correction2).sqrt_().add_(eps)
            normalized = momentum.div_(bias_correction1).div_(denom)
            weight = layer.module.weight
            update = normalized.mul_(-lr * math.sqrt(weight.shape[1] / layer.rank)).to(
                torch.bfloat16
            )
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
            self._step_small_group(self.param_groups[1], next_step)

        self._grads_synced = False
        self.step_number = next_step
        return loss

    def _step_small_group(self, small_group: dict[str, Any], next_step: int) -> None:
        s_lr = float(small_group["lr"])
        s_beta1, s_beta2 = small_group["betas"]
        s_eps = float(small_group["eps"])
        s_wd = float(small_group["weight_decay"])
        s_bc2_sqrt = math.sqrt(1.0 - (s_beta2**next_step))
        step_size = s_lr / (1.0 - (s_beta1**next_step))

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

    def state_dict(self) -> dict[str, Any]:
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
            "rounding_rng": [g.get_state().cpu() for g in self._generators.values()],
        }
        return base

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if self._calibrating:
            raise RuntimeError("Cannot load ActGRAOptimizer state during calibration")
        actgra_state = state_dict.get("actgra")
        if not isinstance(actgra_state, Mapping) or actgra_state.get("version") != 1:
            raise ValueError("Incompatible or missing 'actgra' section in optimizer state_dict")

        saved_settings = list(actgra_state.get("settings", ()))
        if len(saved_settings) < 4 or (
            int(saved_settings[0]) != self.rank or int(saved_settings[3]) != self.remainder_bits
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

        super().load_state_dict({"state": raw_state, "param_groups": raw_groups})

        for saved_id, param in saved_to_param:
            saved_entry = raw_state.get(saved_id)
            live_entry = self.state.get(param)
            if isinstance(saved_entry, Mapping) and isinstance(live_entry, dict):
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
                None
                if basis is None
                else basis.detach().to(device=device, dtype=torch.bfloat16).clone()
            )
            layer.momentum.copy_(saved["momentum"].to(device=device, dtype=torch.bfloat16))
            layer.variance.copy_(saved["variance"].to(device=device, dtype=torch.float32))
            layer.remainder.counts.copy_(
                saved["remainder"].to(device=device, dtype=layer.remainder.counts.dtype)
            )
            layer.seed = int(saved["seed"])
            layer.gradient = None

        restored_step = int(actgra_state["step_number"])
        has_matching_rng = isinstance(saved_rng, Sequence) and len(saved_rng) == len(
            self._generators
        )
        for idx, generator in enumerate(self._generators.values()):
            restored = False
            if has_matching_rng:
                state_bytes = (
                    saved_rng[idx].detach().to(device="cpu", dtype=torch.uint8).contiguous()
                )
                if state_bytes.numel() == generator.get_state().numel():
                    generator.set_state(state_bytes)
                    restored = True
            if not restored:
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
    return any(
        isinstance((val := sample.get(k)), torch.Tensor) and val.numel() > 0
        for k in ("input_ids", "chosen_input_ids", "prompt_ids")
    )


def _move_to_device(tensor: Any, device: torch.device | None) -> Any:
    if device is None or not isinstance(tensor, torch.Tensor):
        return tensor
    return tensor.to(device=device, non_blocking=True) if tensor.device != device else tensor


def _row_active_mask(
    tensor: Any, batch_rows: int, device: torch.device | None, *, use_abs: bool = False
) -> torch.Tensor | None:
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.ndim < 2
        or int(tensor.shape[0]) != batch_rows
    ):
        return None
    moved = _move_to_device(tensor, device)
    cond = (moved.abs() > 0) if use_abs else (moved > 0)
    return cond.reshape(batch_rows, -1).any(dim=1).unsqueeze(1)


def _calibration_forward_batches(
    sample: Mapping[str, Any],
    device: torch.device | None,
) -> list[tuple[dict[str, Any], torch.Tensor | None]]:
    """Extract ``(forward_kwargs, valid_token_mask)`` pairs from SFT, DPO, ORPO, or GRPO batches."""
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
            valid_mask = attn_mask > 0
        else:
            valid_mask = torch.ones_like(input_ids, dtype=torch.bool)

        batch_rows = int(input_ids.shape[0])
        tool_row = _row_active_mask(sample.get("tool_mask"), batch_rows, device)
        if tool_row is not None:
            valid_mask = valid_mask & tool_row
        else:
            wt_row = _row_active_mask(sample.get("token_weights"), batch_rows, device, use_abs=True)
            if (wt_row) is not None:
                valid_mask = valid_mask & wt_row
        comp_row = _row_active_mask(completion_mask, batch_rows, device)
        if comp_row is not None:
            valid_mask = valid_mask & comp_row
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
            valid_pref: torch.Tensor | None = None
            if isinstance(mask, torch.Tensor):
                moved_mask = _move_to_device(mask, device)
                kwargs["attention_mask"] = moved_mask
                if tuple(moved_mask.shape) == tuple(moved_ids.shape):
                    valid_pref = moved_mask > 0
            out.append((kwargs, valid_pref))
        return out

    if isinstance(sample.get("input_ids"), torch.Tensor):
        moved_ids = _move_to_device(sample["input_ids"], device)
        kwargs = {"input_ids": moved_ids, "use_cache": False}
        for key in ("attention_mask", "position_ids", "cu_seq_lens_q", "cu_seq_lens_k", "seq_idx"):
            val = sample.get(key)
            if isinstance(val, torch.Tensor):
                kwargs[key] = _move_to_device(val, device)
        for key in ("max_length_q", "max_length_k"):
            val = sample.get(key)
            if val is not None:
                kwargs[key] = _move_to_device(val, device) if isinstance(val, torch.Tensor) else val
        attn = kwargs.get("attention_mask")
        valid_sft = (
            (attn > 0)
            if isinstance(attn, torch.Tensor) and tuple(attn.shape) == tuple(moved_ids.shape)
            else None
        )
        return [(kwargs, valid_sft)]

    return []


class _ActGRATrainerMixin:
    """Unified TRL trainer mixin wiring :class:`ActGRAOptimizer`, calibration, and clipping."""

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
            base = raw_cfg
        elif isinstance(raw_cfg, Mapping):
            base = ActGRAConfig(**dict(raw_cfg))
        else:
            base = ActGRAConfig()

        args = getattr(self, "args", None)
        if args is None:
            return base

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
            int(raw_seed) if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) else None
        )

        eff_b1 = b1 if b1 is not None and 0.0 <= b1 < 1.0 else base.betas[0]
        if b2 is not None and 0.0 <= b2 < 1.0:
            eff_b2 = (
                base.betas[1]
                if abs(b2 - 0.999) <= 1e-12 and base.betas[1] == ACTGRA_DEFAULT_BETAS[1]
                else b2
            )
        else:
            eff_b2 = base.betas[1]
        return replace(
            base,
            lr=lr if lr is not None and lr > 0.0 else base.lr,
            betas=(eff_b1, eff_b2),
            eps=eps if eps is not None and eps > 0.0 else base.eps,
            weight_decay=wd if wd is not None and wd >= 0.0 else base.weight_decay,
            max_grad_norm=clip if clip is not None and clip > 0.0 else base.max_grad_norm,
            seed=base.seed if base.seed != 42 else (seed if seed is not None else base.seed),
        )

    def create_optimizer(self) -> Any:
        if getattr(self, "optimizer", None) is None:
            self.optimizer = ActGRAOptimizer(self.model, config=self._resolve_actgra_config())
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
            accepts_ltk = "logits_to_keep" in inspect.signature(target.forward).parameters
        except (TypeError, ValueError):
            accepts_ltk = False
        return target, accepts_ltk

    def _run_actgra_calibration(
        self, opt: ActGRAOptimizer, samples: Sequence[Mapping[str, Any]]
    ) -> None:
        device = self._calibration_device()
        fwd_batches: list[tuple[dict[str, Any], torch.Tensor | None]] = []
        for sample in samples:
            fwd_batches.extend(_calibration_forward_batches(sample, device))

        if _dist_world_size() > 1:
            comm_device = (
                device if device is not None else next(iter(opt._generators), torch.device("cpu"))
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
                if valid_mask is None or bool(valid_mask.any().item()):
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
        self, epoch_iterator: Any, num_batches: Any, *args: Any, **kwargs: Any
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
            return opt.clip_grad_norm_(float(getattr(self.args, "max_grad_norm", 0.0) or 0.0))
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

            def _actgra_accel_clip(parameters: Any, max_norm: float, norm_type: float = 2.0) -> Any:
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
