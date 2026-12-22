"""Gradient-domain safety guard: NaN/Inf detection, interlock, ZClip, and LR backoff.

Provides single-pass O(1)-sync gradient inspection (``walk_gradients`` and
``NonFiniteSensor``), pre-step non-finite neutralization (``GradientInterlock``),
adaptive EMA z-score gradient clipping (``ZClip``, arXiv:2504.02507), and
sustained loss-spike LR backoff / checkpoint rollback signaling (``SafetyGuard``).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "ClipMode",
    "GradWalk",
    "GradientInterlock",
    "NonFiniteReading",
    "NonFiniteSensor",
    "RollbackRequest",
    "SafetyConfig",
    "SafetyGuard",
    "SafetyStepResult",
    "ZClip",
    "ZClipConfig",
    "ZClipResult",
    "is_non_finite",
    "walk_gradients",
]

NO_GRADIENTS_CAUSE = (
    "no parameter carried a gradient at this step; norm and finiteness are undefined"
)


def _noop_hook(args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
    return control


def _unwrap_model(model: Any) -> Any:
    """Unwrap DDP and ``torch.compile`` wrappers via ``._orig_mod`` and ``.module``."""
    current = model
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        inner = getattr(current, "_orig_mod", None)
        if inner is not None and callable(getattr(inner, "parameters", None)):
            current = inner
            continue
        inner = getattr(current, "module", None)
        if inner is not None and callable(getattr(inner, "parameters", None)):
            current = inner
            continue
        break
    return current


def _unwrap_custom_grad_optimizer(optimizer: Any) -> Any:
    """Unwrap ``optimizer`` (including Accelerate wrappers) if it exposes custom projected gradients."""
    opt = optimizer
    seen: set[int] = set()
    while opt is not None and id(opt) not in seen:
        seen.add(id(opt))
        if (
            callable(getattr(opt, "iter_grad_tensors", None))
            and callable(getattr(opt, "zero_projected_grads", None))
            and callable(getattr(opt, "clip_grad_norm_", None))
        ):
            return opt
        opt = getattr(opt, "optimizer", None)
    return None


def _collect_extra_grads(
    parameters: Iterable[Any] | None,
    optimizer: Any,
    *,
    existing_grads: Sequence[Any] | None = None,
) -> tuple[list[Any] | None, list[Any] | None]:
    """Return ``(materialized_params, combined_grads)`` deduplicating custom optimizer grads."""
    custom_opt = _unwrap_custom_grad_optimizer(optimizer)
    if custom_opt is None:
        return (list(parameters) if parameters is not None else None), (
            list(existing_grads) if existing_grads is not None else None
        )
    sync_grads = getattr(custom_opt, "sync_projected_grads_", None)
    if callable(sync_grads):
        sync_grads()
    param_list = list(parameters) if parameters is not None else None
    seen_ids: set[int] = set()
    if param_list is not None:
        for param in param_list:
            if param.grad is not None:
                seen_ids.add(id(param.grad))
    combined: list[Any] = []
    if existing_grads is not None:
        for grad in existing_grads:
            if grad is not None and id(grad) not in seen_ids:
                seen_ids.add(id(grad))
                combined.append(grad)
    for grad in custom_opt.iter_grad_tensors():
        if grad is not None and id(grad) not in seen_ids:
            seen_ids.add(id(grad))
            combined.append(grad)
    return param_list, (combined if combined else None)


def _scale_lr(optimizer: Any, lr_scheduler: Any, factor: float) -> float | None:
    new_lr: float | None = None
    opt = optimizer
    seen_opt: set[int] = set()
    while opt is not None and id(opt) not in seen_opt and not hasattr(opt, "param_groups"):
        seen_opt.add(id(opt))
        opt = getattr(opt, "optimizer", None)
    if opt is not None and hasattr(opt, "param_groups"):
        for group in opt.param_groups:
            if "lr" in group:
                group["lr"] = float(group["lr"]) * factor
                if new_lr is None:
                    new_lr = float(group["lr"])
    sched = lr_scheduler
    seen_sched: set[int] = set()
    while sched is not None and id(sched) not in seen_sched:
        seen_sched.add(id(sched))
        if hasattr(sched, "base_lrs") or hasattr(sched, "_last_lr"):
            break
        sched = getattr(sched, "scheduler", None)
    if sched is not None and hasattr(sched, "base_lrs"):
        sched.base_lrs = [float(lr) * factor for lr in sched.base_lrs]
    if sched is not None and hasattr(sched, "_last_lr"):
        sched._last_lr = [float(lr) * factor for lr in sched._last_lr]
    return new_lr


def is_non_finite(tensor: Any) -> bool:
    """Return True iff ``tensor`` contains any NaN or +/-Inf."""
    import torch

    return bool((~torch.isfinite(tensor)).any().item())


@dataclass(frozen=True)
class GradWalk:
    """Single-pass global L2 gradient norm and finiteness verdict."""

    grad_norm: float
    non_finite: bool
    n_tensors: int
    n_non_finite: int
    unmeasurable: bool = False

    @property
    def cause(self) -> str:
        if self.unmeasurable:
            return NO_GRADIENTS_CAUSE
        if self.non_finite and self.n_non_finite == 0:
            return f"all {self.n_tensors} gradients finite, but combined L2 norm overflowed"
        if self.non_finite:
            return f"{self.n_non_finite} of {self.n_tensors} gradient tensors are non-finite"
        return ""


def walk_gradients(
    parameters: Iterable[Any] | None = None, *, grads: Sequence[Any] | None = None
) -> GradWalk:
    """Global L2 grad norm and finiteness in one pass and one device->host sync."""
    import torch

    collected: list[Any] = []
    if parameters is not None:
        collected.extend(p.grad for p in parameters if p.grad is not None)
    if grads is not None:
        collected.extend(grads)
    if not collected:
        return GradWalk(float("nan"), True, 0, 0, unmeasurable=True)

    groups: dict[tuple[type[Any], Any], list[Any]] = {}
    for grad in collected:
        key = (type(grad), getattr(grad, "device", None))
        groups.setdefault(key, []).append(grad)

    per_tensor: list[Any] = []
    for group in groups.values():
        try:
            per_tensor.extend(torch._foreach_norm(group, 2.0))
        except (RuntimeError, TypeError):
            per_tensor.extend(torch.linalg.vector_norm(t, 2.0) for t in group)

    normalized: list[Any] = []
    target_device: Any = None
    for norm in per_tensor:
        item = norm.detach()
        if hasattr(item, "full_tensor"):
            item = item.full_tensor()
        if target_device is None:
            target_device = getattr(item, "device", None)
        if target_device is not None:
            item = item.to(device=target_device, dtype=torch.float32)
        else:
            item = item.to(torch.float32)
        normalized.append(item)

    stacked = torch.stack(normalized)
    total = torch.linalg.vector_norm(stacked, 2.0)
    n_bad = (~torch.isfinite(stacked)).sum().to(torch.float32)
    norm_value, bad_value = torch.stack([total, n_bad]).tolist()
    non_finite = not math.isfinite(norm_value)
    return GradWalk(
        float("nan") if non_finite else float(norm_value),
        non_finite,
        len(collected),
        int(bad_value),
    )


@dataclass(frozen=True)
class NonFiniteReading:
    """Gradient-domain or direct-loss finiteness reading."""

    detected: bool
    value: float
    n_grads_checked: int
    n_non_finite_grads: int
    loss_non_finite: bool
    unmeasurable: bool
    cause: str


class NonFiniteSensor:
    """Gradient-domain NaN/Inf sensor immune to logged-loss filtering."""

    def check(
        self,
        *,
        walk: GradWalk | None = None,
        parameters: Iterable[Any] | None = None,
        grads: Sequence[Any] | None = None,
        optimizer: Any = None,
        loss: Any = None,
    ) -> NonFiniteReading:
        if (
            walk is None
            and parameters is None
            and grads is None
            and optimizer is None
            and loss is None
        ):
            raise ValueError(
                "NonFiniteSensor.check requires walk=, parameters=, grads=, optimizer=, or loss="
            )
        if walk is None and (parameters is not None or grads is not None or optimizer is not None):
            param_list, combined_grads = _collect_extra_grads(
                parameters, optimizer, existing_grads=grads
            )
            walk = walk_gradients(param_list, grads=combined_grads)

        loss_bad = loss is not None and is_non_finite(loss)
        grads_bad = walk is not None and walk.non_finite and not walk.unmeasurable
        detected = grads_bad or loss_bad
        unmeasurable = walk is not None and walk.unmeasurable and loss is None
        value = float("nan") if unmeasurable else (1.0 if detected else 0.0)
        cause = (
            walk.cause
            if (walk is not None and (unmeasurable or grads_bad))
            else ("non-finite loss tensor detected" if loss_bad else "")
        )
        return NonFiniteReading(
            detected,
            value,
            0 if walk is None else walk.n_tensors,
            0 if walk is None else walk.n_non_finite,
            bool(loss_bad),
            unmeasurable,
            cause,
        )


@dataclass
class GradientInterlock:
    """Zeroes non-finite gradients before ``optimizer.step()`` so weights stay finite."""

    armed: bool = True
    breaches: int = 0
    prevented: int = 0
    tensors_zeroed: int = 0
    steps: tuple[int, ...] = ()

    def observe(self, *, step: int, prevented_tensors: int | None) -> None:
        self.breaches += 1
        self.steps = (*self.steps, int(step))
        if prevented_tensors is not None:
            self.prevented += 1
            self.tensors_zeroed += int(prevented_tensors)

    def check_and_neutralize(
        self,
        model: Any,
        walk: GradWalk,
        step: int,
        *,
        optimizer: Any = None,
    ) -> int | None:
        if not walk.non_finite or walk.unmeasurable:
            return None
        if not self.armed:
            self.observe(step=step, prevented_tensors=None)
            return None
        import torch

        custom_opt = _unwrap_custom_grad_optimizer(optimizer)
        unwrapped = _unwrap_model(model)
        with torch.no_grad():
            neutralised = 0
            seen_ids: set[int] = set()
            for param in unwrapped.parameters():
                if param.grad is not None:
                    seen_ids.add(id(param.grad))
                    param.grad.zero_()
                    neutralised += 1
            if custom_opt is not None:
                for grad in custom_opt.iter_grad_tensors():
                    if grad is not None and id(grad) not in seen_ids:
                        seen_ids.add(id(grad))
                        neutralised += 1
                custom_opt.zero_projected_grads()
        self.observe(step=step, prevented_tensors=neutralised)
        logger.warning(
            "gradient interlock: zeroed %d tensor(s) at step %d (%d non-finite)",
            neutralised,
            step,
            walk.n_non_finite,
        )
        return neutralised

    @property
    def breaching_update_applied(self) -> bool | None:
        return None if self.breaches == 0 else (self.prevented < self.breaches)

    def state_dict(self) -> dict[str, Any]:
        return {
            "armed": self.armed,
            "breaches": self.breaches,
            "prevented": self.prevented,
            "tensors_zeroed": self.tensors_zeroed,
            "steps": list(self.steps),
            "breaching_update_applied": self.breaching_update_applied,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.armed = bool(state.get("armed", True))
        self.breaches = int(state.get("breaches", 0))
        self.prevented = int(state.get("prevented", 0))
        self.tensors_zeroed = int(state.get("tensors_zeroed", 0))
        self.steps = tuple(int(s) for s in state.get("steps", ()))


class ClipMode(str, Enum):
    RECIPROCAL = "reciprocal"
    MAX = "max"
    MEAN = "mean"


@dataclass(frozen=True)
class ZClipConfig:
    """Configuration for adaptive EMA z-score gradient clipping."""

    alpha_new: float = 0.03
    z_threshold: float = 2.5
    warmup_steps: int = 25
    eps: float = 1e-6
    mode: ClipMode = ClipMode.RECIPROCAL
    halt_consecutive: int = 5
    min_std: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha_new <= 1.0:
            raise ValueError(f"alpha_new must be in (0, 1], got {self.alpha_new}")
        if self.z_threshold <= 0.0 or self.eps <= 0.0:
            raise ValueError("z_threshold and eps must be > 0")
        if self.warmup_steps < 1 or self.halt_consecutive < 1:
            raise ValueError("warmup_steps and halt_consecutive must be >= 1")
        if self.min_std is not None and self.min_std < 0.0:
            raise ValueError(f"min_std must be >= 0 or None, got {self.min_std}")

    @property
    def history_weight(self) -> float:
        return 1.0 - self.alpha_new

    @property
    def resolved_min_std(self) -> float:
        return self.eps if self.min_std is None else self.min_std


@dataclass(frozen=True)
class ZClipResult:
    grad_norm: float
    clipped_norm: float
    z: float
    fired: bool
    in_warmup: bool
    non_finite: bool
    armed: bool = False
    degenerate_variance: bool = False


class ZClip:
    """Adaptive EMA z-score gradient clipping tracker (arXiv:2504.02507)."""

    def __init__(self, config: ZClipConfig | None = None) -> None:
        self.config = config or ZClipConfig()
        self.mean: float = 0.0
        self.variance: float = 0.0
        self.initialized: bool = False
        self.armed: bool = False
        self.latched: bool = False
        self.consecutive_strikes: int = 0
        self._warmup: list[float] = []
        self._seen: int = 0

    def update(self, grad_norm: float) -> ZClipResult:
        raw = float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm)
        if not math.isfinite(raw):
            self.consecutive_strikes = 0
            return ZClipResult(
                raw, raw, float("nan"), False, not self.initialized, True, self.armed
            )

        self._seen += 1
        if not self.initialized:
            self._warmup.append(raw)
            if len(self._warmup) >= self.config.warmup_steps:
                n = len(self._warmup)
                mean = math.fsum(self._warmup) / n
                self.mean = mean
                self.variance = math.fsum((v - mean) ** 2 for v in self._warmup) / n
                self.initialized = True
            return ZClipResult(raw, raw, float("nan"), False, True, False, False)

        if not self.armed:
            if math.sqrt(self.variance) >= self.config.resolved_min_std:
                self.armed = True
            else:
                self._absorb(raw)
                return ZClipResult(
                    raw, raw, float("nan"), False, False, False, False, degenerate_variance=True
                )

        std = math.sqrt(self.variance)
        z = (raw - self.mean) / (std + self.config.eps)
        fired = z > self.config.z_threshold
        clipped = raw
        if fired:
            if self.config.mode is ClipMode.RECIPROCAL:
                zeta = (self.config.z_threshold**2) / z
            elif self.config.mode is ClipMode.MAX:
                zeta = self.config.z_threshold
            else:
                zeta = 0.0
            clipped = max(self.config.eps, self.mean + zeta * std)

        self._absorb(clipped)
        if fired:
            self.consecutive_strikes += 1
            if self.consecutive_strikes >= self.config.halt_consecutive:
                self.latched = True
        else:
            self.consecutive_strikes = 0
        return ZClipResult(raw, clipped, z, fired, False, False, True)

    def reset_latch(self) -> None:
        self.latched = False
        self.consecutive_strikes = 0

    def _absorb(self, value: float) -> None:
        a = self.config.alpha_new
        self.mean = (1.0 - a) * self.mean + a * value
        self.variance = (1.0 - a) * self.variance + a * (value - self.mean) ** 2

    def state_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean,
            "variance": self.variance,
            "initialized": self.initialized,
            "armed": self.armed,
            "latched": self.latched,
            "consecutive_strikes": self.consecutive_strikes,
            "warmup": list(self._warmup),
            "seen": self._seen,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.mean = float(state["mean"])
        self.variance = float(state["variance"])
        self.initialized = bool(state["initialized"])
        self.armed = bool(state.get("armed", False))
        self.latched = bool(state["latched"])
        self.consecutive_strikes = int(state["consecutive_strikes"])
        self._warmup = [float(v) for v in state.get("warmup", [])]
        self._seen = int(state.get("seen", 0))


@dataclass(frozen=True)
class RollbackRequest:
    step: int
    reason: str
    checkpoint: str | None
    consecutive_non_finite: int
    consecutive_loss_spikes: int
    lr_backoffs: int


@dataclass(frozen=True)
class SafetyStepResult:
    step: int
    walk: GradWalk
    non_finite: NonFiniteReading
    tensors_zeroed: int | None
    zclip: ZClipResult | None
    applied_clip_bound: float | None
    lr_backed_off: bool
    rollback_requested: bool


@dataclass(frozen=True)
class SafetyConfig:
    """Configuration for :class:`SafetyGuard`."""

    interlock: bool = True
    zclip: bool = True
    zclip_config: ZClipConfig = field(default_factory=ZClipConfig)
    max_grad_norm: float | None = None
    max_consecutive_non_finite: int = 3
    loss_spike_factor: float = 3.0
    loss_spike_patience: int = 3
    loss_ema_alpha: float = 0.1
    loss_warmup_steps: int = 10
    lr_backoff_factor: float = 0.5
    max_lr_backoffs: int = 2
    halt_on_rollback: bool = True

    def __post_init__(self) -> None:
        if self.max_grad_norm is not None and self.max_grad_norm < 0.0:
            raise ValueError(f"max_grad_norm must be >= 0 or None, got {self.max_grad_norm}")
        if self.max_consecutive_non_finite < 1 or self.loss_spike_patience < 1:
            raise ValueError("max_consecutive_non_finite and loss_spike_patience must be >= 1")
        if self.loss_spike_factor <= 1.0:
            raise ValueError(f"loss_spike_factor must be > 1.0, got {self.loss_spike_factor}")
        if not 0.0 < self.loss_ema_alpha <= 1.0 or not 0.0 < self.lr_backoff_factor <= 1.0:
            raise ValueError("loss_ema_alpha and lr_backoff_factor must lie in (0, 1]")
        if self.loss_warmup_steps < 1 or self.max_lr_backoffs < 0:
            raise ValueError("loss_warmup_steps must be >= 1 and max_lr_backoffs >= 0")


class SafetyGuard:
    """Unified stability guard usable standalone or as a Hugging Face TrainerCallback."""

    def __init__(self, config: SafetyConfig | None = None) -> None:
        self.config = config or SafetyConfig()
        self.non_finite_sensor = NonFiniteSensor()
        self.interlock = GradientInterlock(armed=self.config.interlock)
        self.zclip = ZClip(self.config.zclip_config)
        self.hard_max_grad_norm: float = (
            0.0 if self.config.max_grad_norm is None else float(self.config.max_grad_norm)
        )
        self.clips: int = 0
        self.last_raw_norm: float = float("nan")
        self.last_applied_norm: float = float("nan")
        self.consecutive_non_finite: int = 0
        self.loss_ema: float | None = None
        self.loss_steps: int = 0
        self.consecutive_loss_spikes: int = 0
        self.lr_backoffs: int = 0
        self.latest_checkpoint: str | None = None
        self.rollback_request: RollbackRequest | None = None
        self.last_step_result: SafetyStepResult | None = None
        self._accelerator: Any = None
        self._trainer: Any = None

    def __getattr__(self, name: str) -> Any:
        if name.startswith("on_"):
            return _noop_hook
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def attach_trainer(self, trainer: Any) -> SafetyGuard:
        """Adopt ``args.max_grad_norm`` behind ZClip sensing; refuse loss-scaled fp16."""
        self._trainer = trainer
        self._accelerator = getattr(trainer, "accelerator", None)
        args = getattr(trainer, "args", None)
        if not self.config.zclip or args is None:
            return self
        scaler = getattr(self._accelerator, "scaler", None)
        reasons = [
            r
            for r, cond in (
                ("args.fp16=True", bool(getattr(args, "fp16", False))),
                (f"live GradScaler ({type(scaler).__name__})", scaler is not None),
            )
            if cond
        ]
        if reasons:
            raise ValueError(
                f"SafetyGuard with zclip=True is refused under {', '.join(reasons)}: "
                "loss-scaled fp16 gradients distort pre-clip norm readings"
            )
        fixed = float(getattr(args, "max_grad_norm", 0.0) or 0.0)
        if self.config.max_grad_norm is None and fixed > 0.0:
            self.hard_max_grad_norm = fixed
        if fixed > 0.0:
            args.max_grad_norm = 0.0
        return self

    def _resolve_optimizer(self, optimizer: Any = None) -> Any:
        if optimizer is not None:
            return optimizer
        return getattr(self._trainer, "optimizer", None)

    def _clip_model_gradients(
        self,
        model: Any,
        bound: float,
        accelerator: Any = None,
        optimizer: Any = None,
    ) -> None:
        custom_opt = _unwrap_custom_grad_optimizer(self._resolve_optimizer(optimizer))
        if custom_opt is not None:
            custom_opt.clip_grad_norm_(bound)
            return
        import torch

        unwrapped = _unwrap_model(model)
        accel = accelerator if accelerator is not None else self._accelerator
        if accel is not None and hasattr(accel, "clip_grad_norm_"):
            accel.clip_grad_norm_(unwrapped.parameters(), bound)
        else:
            torch.nn.utils.clip_grad_norm_(unwrapped.parameters(), bound)

    def _request_rollback(self, step: int, reason: str) -> RollbackRequest:
        req = RollbackRequest(
            int(step),
            reason,
            self.latest_checkpoint,
            self.consecutive_non_finite,
            self.consecutive_loss_spikes,
            self.lr_backoffs,
        )
        self.rollback_request = req
        logger.warning(
            "SafetyGuard: rollback requested at step %d (reason=%s, checkpoint=%s)",
            req.step,
            req.reason,
            req.checkpoint,
        )
        return req

    def before_optimizer_step(
        self,
        model: Any,
        *,
        step: int,
        accelerator: Any = None,
        optimizer: Any = None,
        lr_scheduler: Any = None,
    ) -> SafetyStepResult:
        """Inspect gradients, neutralize non-finite grads, and apply adaptive ZClip."""
        resolved_opt = self._resolve_optimizer(optimizer)
        unwrapped = _unwrap_model(model)
        param_list, extra_grads = _collect_extra_grads(unwrapped.parameters(), resolved_opt)
        walk = walk_gradients(param_list, grads=extra_grads)
        nf = self.non_finite_sensor.check(walk=walk)
        self.last_raw_norm = walk.grad_norm

        if walk.unmeasurable:
            res = SafetyStepResult(int(step), walk, nf, None, None, None, False, False)
            self.last_step_result = res
            return res

        if walk.non_finite:
            zeroed = self.interlock.check_and_neutralize(model, walk, step, optimizer=resolved_opt)
            self.consecutive_non_finite += 1
            z_res = self.zclip.update(float("nan")) if self.config.zclip else None
            self.last_applied_norm = float("nan")
            rb = self.consecutive_non_finite >= self.config.max_consecutive_non_finite
            if rb:
                self._request_rollback(step, "repeated_non_finite_gradients")
            res = SafetyStepResult(int(step), walk, nf, zeroed, z_res, None, False, rb)
            self.last_step_result = res
            return res

        self.consecutive_non_finite = 0
        z_res = self.zclip.update(walk.grad_norm) if self.config.zclip else None
        bound = self.hard_max_grad_norm
        if z_res is not None and z_res.fired:
            bound = min(z_res.clipped_norm, bound) if bound > 0.0 else z_res.clipped_norm

        applied_bound: float | None = None
        if bound > 0.0:
            self._clip_model_gradients(
                model, bound, accelerator=accelerator, optimizer=resolved_opt
            )
            applied_bound = bound
            self.last_applied_norm = min(walk.grad_norm, bound)
            if walk.grad_norm > bound:
                self.clips += 1
        else:
            self.last_applied_norm = walk.grad_norm

        lr_backed_off = False
        rollback_now = False
        if z_res is not None and self.zclip.latched:
            if (
                self.lr_backoffs < self.config.max_lr_backoffs
                and self.config.lr_backoff_factor < 1.0
            ):
                _scale_lr(resolved_opt, lr_scheduler, self.config.lr_backoff_factor)
                self.lr_backoffs += 1
                self.zclip.reset_latch()
                lr_backed_off = True
            else:
                self._request_rollback(step, "sustained_gradient_spikes")
                rollback_now = True

        res = SafetyStepResult(
            int(step), walk, nf, None, z_res, applied_bound, lr_backed_off, rollback_now
        )
        self.last_step_result = res
        return res

    def observe_loss(
        self, loss: float, *, step: int, optimizer: Any = None, lr_scheduler: Any = None
    ) -> str:
        """Track loss EMA; trigger LR backoff or rollback on sustained spikes."""
        val = float(loss)
        if not math.isfinite(val):
            self.consecutive_non_finite += 1
            if self.consecutive_non_finite >= self.config.max_consecutive_non_finite:
                self._request_rollback(step, "repeated_non_finite_loss")
                return "rollback"
            return "non_finite"

        self.loss_steps += 1
        if self.loss_ema is None:
            self.loss_ema = val
            self.consecutive_loss_spikes = 0
            return "ok"

        if (
            self.loss_steps > self.config.loss_warmup_steps
            and val > self.config.loss_spike_factor * max(self.loss_ema, 1e-8)
        ):
            self.consecutive_loss_spikes += 1
            if self.consecutive_loss_spikes >= self.config.loss_spike_patience:
                if (
                    self.lr_backoffs < self.config.max_lr_backoffs
                    and self.config.lr_backoff_factor < 1.0
                ):
                    _scale_lr(optimizer, lr_scheduler, self.config.lr_backoff_factor)
                    self.lr_backoffs += 1
                    self.consecutive_loss_spikes = 0
                    return "lr_backoff"
                self._request_rollback(step, "sustained_loss_spike")
                return "rollback"
            return "spike"

        self.consecutive_loss_spikes = 0
        a = self.config.loss_ema_alpha
        self.loss_ema = (1.0 - a) * self.loss_ema + a * val
        return "ok"

    def on_pre_optimizer_step(
        self,
        args: Any,
        state: Any,
        control: Any,
        model: Any = None,
        optimizer: Any = None,
        lr_scheduler: Any = None,
        **kwargs: Any,
    ) -> Any:
        if model is None:
            return control
        res = self.before_optimizer_step(
            model,
            step=int(getattr(state, "global_step", 0)),
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
        )
        if res.rollback_requested and self.config.halt_on_rollback and control is not None:
            control.should_training_stop = True
        return control

    def on_log(
        self,
        args: Any,
        state: Any,
        control: Any,
        logs: Mapping[str, Any] | None = None,
        optimizer: Any = None,
        lr_scheduler: Any = None,
        **kwargs: Any,
    ) -> Any:
        if logs and isinstance(logs.get("loss"), (int, float)):
            action = self.observe_loss(
                float(logs["loss"]),
                step=int(getattr(state, "global_step", 0)),
                optimizer=optimizer,
                lr_scheduler=lr_scheduler,
            )
            if action == "rollback" and self.config.halt_on_rollback and control is not None:
                control.should_training_stop = True
        return control

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if self.consecutive_non_finite == 0 and self.consecutive_loss_spikes == 0:
            self.latest_checkpoint = f"checkpoint-{int(getattr(state, 'global_step', 0))}"
        return control

    def state_dict(self) -> dict[str, Any]:
        req = self.rollback_request
        return {
            "interlock": self.interlock.state_dict(),
            "zclip": self.zclip.state_dict(),
            "hard_max_grad_norm": self.hard_max_grad_norm,
            "clips": self.clips,
            "consecutive_non_finite": self.consecutive_non_finite,
            "loss_ema": self.loss_ema,
            "loss_steps": self.loss_steps,
            "consecutive_loss_spikes": self.consecutive_loss_spikes,
            "lr_backoffs": self.lr_backoffs,
            "latest_checkpoint": self.latest_checkpoint,
            "rollback_request": None
            if req is None
            else {
                "step": req.step,
                "reason": req.reason,
                "checkpoint": req.checkpoint,
                "consecutive_non_finite": req.consecutive_non_finite,
                "consecutive_loss_spikes": req.consecutive_loss_spikes,
                "lr_backoffs": req.lr_backoffs,
            },
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "interlock" in state:
            self.interlock.load_state_dict(state["interlock"])
        if "zclip" in state:
            self.zclip.load_state_dict(state["zclip"])
        self.hard_max_grad_norm = float(state.get("hard_max_grad_norm", self.hard_max_grad_norm))
        self.clips = int(state.get("clips", 0))
        self.consecutive_non_finite = int(state.get("consecutive_non_finite", 0))
        self.loss_ema = None if state.get("loss_ema") is None else float(state["loss_ema"])
        self.loss_steps = int(state.get("loss_steps", 0))
        self.consecutive_loss_spikes = int(state.get("consecutive_loss_spikes", 0))
        self.lr_backoffs = int(state.get("lr_backoffs", 0))
        self.latest_checkpoint = state.get("latest_checkpoint")
        req = state.get("rollback_request")
        self.rollback_request = None if req is None else RollbackRequest(**req)
