"""Gradient-domain safety guard: NaN/Inf interlock, ZClip (arXiv:2504.02507), and LR backoff."""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from actuator.recipes.schema.control import SafetyConfig as SafetyConfig, ZClipConfig as ZClipConfig

logger = logging.getLogger(__name__)
_CUSTOM_OPS = ("iter_grad_tensors", "zero_projected_grads", "clip_grad_norm_", "grad_norm")
NO_GRADIENTS_CAUSE = (
    "no parameter carried a gradient at this step; norm and finiteness are undefined"
)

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
    "non_finite_parameters",
    "walk_gradients",
]


def _noop_hook(args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
    return control


class Stateful:
    """Checkpoint state as the plain attributes named in ``_STATE``; NaN is stored as ``None``."""

    _STATE: tuple[str, ...] = ()
    _NAN_FIELDS: tuple[str, ...] = ()

    def state_dict(self) -> dict[str, Any]:
        state = {k: getattr(self, k) for k in self._STATE}
        return {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in state.items()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        for key in self._STATE:
            if key in state:
                value = state[key]
                if value is None and key in self._NAN_FIELDS:
                    value = math.nan
                setattr(self, key, value)


def _unwrap_attr(obj: Any, attr: str, pred: Any) -> Any:
    """The first object down the ``attr`` chain that satisfies ``pred``, else ``None``."""
    seen: set[int] = set()
    while obj is not None and id(obj) not in seen:
        if pred(obj):
            return obj
        seen.add(id(obj))
        obj = getattr(obj, attr, None)
    return None


def _unwrap_model(model: Any, accelerator: Any = None) -> Any:
    if accelerator is not None and hasattr(accelerator, "unwrap_model"):
        model = accelerator.unwrap_model(model)
    seen: set[int] = set()
    while model is not None and id(model) not in seen:
        seen.add(id(model))
        inner = getattr(model, "_orig_mod", None)
        inner = getattr(model, "module", None) if inner is None else inner
        if not callable(getattr(inner, "parameters", None)):
            return model
        model = inner
    return model


def _unwrap_custom_grad_optimizer(opt: Any) -> Any:
    return _unwrap_attr(
        opt, "optimizer", lambda o: all(callable(getattr(o, m, None)) for m in _CUSTOM_OPS)
    )


def _scale_lr(opt: Any, sched: Any, factor: float) -> None:
    opt = _unwrap_attr(opt, "optimizer", lambda o: hasattr(o, "param_groups"))
    for group in getattr(opt, "param_groups", ()):
        if "lr" in group:
            group["lr"] = float(group["lr"]) * factor
    sched = _unwrap_attr(
        sched, "scheduler", lambda s: hasattr(s, "base_lrs") or hasattr(s, "_last_lr")
    )
    for attr in ("base_lrs", "_last_lr"):
        if hasattr(sched, attr):
            setattr(sched, attr, [float(v) * factor for v in getattr(sched, attr)])


def is_non_finite(tensor: Any) -> bool:
    """Return True iff ``tensor`` contains any NaN or +/-Inf."""
    import torch

    return bool((~torch.isfinite(tensor)).any().item())


def non_finite_parameters(model: Any, *, limit: int = 4, trainable_only: bool = True) -> list[str]:
    """Return up to ``limit`` parameter names on ``model`` carrying NaN or Inf values."""
    if model is None:
        return []
    target = _unwrap_model(model)
    if not callable(getattr(target, "named_parameters", None)):
        target = getattr(target, "transformers_model", None) or getattr(target, "model", None)
    if target is None or not callable(getattr(target, "named_parameters", None)):
        return []
    import torch

    named = list(target.named_parameters())
    if trainable_only:
        checked = [(name, param) for name, param in named if getattr(param, "requires_grad", False)]
        if not checked:
            checked = named
    else:
        checked = named
    bad: list[str] = []
    for name, param in checked:
        tensor = getattr(param, "ds_tensor", None) if param.numel() == 0 else param
        if tensor is None or getattr(tensor, "is_meta", False) or tensor.numel() == 0:
            continue
        if hasattr(tensor, "to_local"):
            tensor = tensor.to_local()
            if tensor.numel() == 0:
                continue
        if not tensor.is_floating_point():
            continue
        data = tensor.detach()
        try:
            finite = bool(torch.isfinite(data).all().item())
        except (RuntimeError, NotImplementedError):
            finite = bool(torch.isfinite(data.float()).all().item())
        if not finite:
            bad.append(name)
            if len(bad) >= limit:
                break
    return bad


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
    parameters: Iterable[Any] | None = None,
    *,
    grads: Sequence[Any] | None = None,
    optimizer: Any = None,
) -> GradWalk:
    """Global L2 grad norm and finiteness in one pass and one device->host sync."""
    import torch

    custom = _unwrap_custom_grad_optimizer(optimizer)
    if callable(getattr(custom, "sync_projected_grads_", None)):
        custom.sync_projected_grads_()
    collected: dict[int, Any] = {}
    if parameters is not None:
        for param in parameters:
            if param.grad is not None:
                collected[id(param.grad)] = param.grad
    if grads is not None:
        for grad in grads:
            if grad is not None:
                collected[id(grad)] = grad
    if custom is not None:
        for grad in custom.iter_grad_tensors():
            if grad is not None:
                collected[id(grad)] = grad
    if not collected:
        return GradWalk(math.nan, True, 0, 0, unmeasurable=True)
    groups: dict[Any, list[Any]] = {}
    for grad in collected.values():
        groups.setdefault((type(grad), getattr(grad, "device", None)), []).append(grad)
    norms: list[Any] = []
    for group in groups.values():
        try:
            norms.extend(torch._foreach_norm(group, 2.0))
        except (RuntimeError, TypeError):
            norms.extend(torch.linalg.vector_norm(t, 2.0) for t in group)
    full = [
        n.full_tensor() if hasattr(n, "full_tensor") else n for n in (t.detach() for t in norms)
    ]
    target_device = getattr(full[0], "device", None)
    stacked = torch.stack(
        [
            t.to(device=target_device, dtype=torch.float32)
            if target_device is not None
            else t.to(torch.float32)
            for t in full
        ]
    )
    total = torch.linalg.vector_norm(stacked, 2.0)
    n_bad = (~torch.isfinite(stacked)).sum().to(torch.float32)
    norm_val, bad_val = torch.stack([total, n_bad]).tolist()
    non_finite = not math.isfinite(norm_val)
    return GradWalk(
        math.nan if non_finite else float(norm_val),
        non_finite,
        len(collected),
        int(bad_val),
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
            walk = walk_gradients(parameters, grads=grads, optimizer=optimizer)
        loss_bad = loss is not None and is_non_finite(loss)
        grads_bad = walk is not None and walk.non_finite and not walk.unmeasurable
        detected = grads_bad or loss_bad
        unmeasurable = walk is not None and walk.unmeasurable and loss is None
        value = math.nan if unmeasurable else (1.0 if detected else 0.0)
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

        custom = _unwrap_custom_grad_optimizer(optimizer)
        seen: set[int] = set()
        with torch.no_grad():
            for param in _unwrap_model(model).parameters():
                if param.grad is not None:
                    seen.add(id(param.grad))
                    param.grad.zero_()
            if custom is not None:
                for grad in custom.iter_grad_tensors():
                    if grad is not None:
                        seen.add(id(grad))
                custom.zero_projected_grads()
        neutralised = len(seen)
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
class ZClipResult:
    grad_norm: float
    clipped_norm: float
    z: float
    fired: bool
    in_warmup: bool
    non_finite: bool
    armed: bool = False
    degenerate_variance: bool = False


class ZClip(Stateful):
    """Clip a gradient norm whose z-score against its own running mean exceeds the threshold."""

    _STATE = ("mean", "variance", "initialized", "armed", "latched", "consecutive_strikes")
    _STATE += ("warmup", "seen")

    def __init__(self, config: ZClipConfig | None = None) -> None:
        self.config = config or ZClipConfig()
        self.mean = self.variance = 0.0
        self.initialized = self.armed = self.latched = False
        self.consecutive_strikes = self.seen = 0
        self.warmup: list[float] = []

    def _track(self, norm: float) -> None:
        a = self.config.alpha_new
        self.mean = (1.0 - a) * self.mean + a * norm
        self.variance = (1.0 - a) * self.variance + a * (norm - self.mean) ** 2

    def reset_latch(self) -> None:
        self.latched = False
        self.consecutive_strikes = 0

    def state_dict(self) -> dict[str, Any]:
        return {**super().state_dict(), "warmup": list(self.warmup)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        super().load_state_dict(state)
        self.mean = float(self.mean)
        self.variance = float(self.variance)
        self.initialized = bool(self.initialized)
        self.armed = bool(self.armed)
        self.latched = bool(self.latched)
        self.consecutive_strikes = int(self.consecutive_strikes)
        self.seen = int(self.seen)
        self.warmup = [float(v) for v in self.warmup]

    def update(self, grad_norm: float) -> ZClipResult:
        """Feed one pre-clip norm; returns a :class:`ZClipResult` describing whether it fired."""
        c = self.config
        raw = float(grad_norm.item() if hasattr(grad_norm, "item") else grad_norm)
        if not math.isfinite(raw):
            self.consecutive_strikes = 0
            return ZClipResult(raw, raw, math.nan, False, not self.initialized, True, self.armed)
        self.seen += 1
        if not self.initialized:
            self.warmup.append(raw)
            n = len(self.warmup)
            if n >= c.warmup_steps:
                self.mean = math.fsum(self.warmup) / n
                self.variance = math.fsum((v - self.mean) ** 2 for v in self.warmup) / n
                self.initialized = True
            return ZClipResult(raw, raw, math.nan, False, True, False, False)
        std = math.sqrt(self.variance)
        if not self.armed and std < c.resolved_min_std:
            self._track(raw)
            return ZClipResult(
                raw, raw, math.nan, False, False, False, False, degenerate_variance=True
            )
        self.armed = True
        z = (raw - self.mean) / (std + c.eps)
        fired = z > c.z_threshold
        clipped = raw
        if fired:
            zeta = {"reciprocal": c.z_threshold**2 / z, "max": c.z_threshold}
            clipped = max(c.eps, self.mean + zeta.get(c.mode, 0.0) * std)
        self._track(clipped)
        if fired:
            self.consecutive_strikes += 1
            self.latched = self.latched or self.consecutive_strikes >= c.halt_consecutive
        else:
            self.consecutive_strikes = 0
        return ZClipResult(raw, clipped, z, fired, False, False, True)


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


class SafetyGuard(Stateful):
    """Zeroes non-finite gradients, clips outliers, and backs off or stops on sustained trouble."""

    _STATE = ("clips", "consecutive_non_finite", "loss_steps", "consecutive_loss_spikes")
    _STATE += ("lr_backoffs", "hard_max_grad_norm", "loss_ema", "latest_checkpoint")

    def __init__(self, config: SafetyConfig | None = None, trainer: Any = None) -> None:
        self.config = config or SafetyConfig()
        self.non_finite_sensor = NonFiniteSensor()
        self.interlock = GradientInterlock(armed=self.config.interlock)
        self.zclip = ZClip(self.config.zclip_config)
        self.clips = self.consecutive_non_finite = self.consecutive_loss_spikes = 0
        self.loss_steps = self.lr_backoffs = 0
        self.hard_max_grad_norm = float(self.config.max_grad_norm or 0.0)
        self.last_raw_norm = self.last_applied_norm = math.nan
        self.loss_ema: float | None = None
        self.latest_checkpoint: str | None = None
        self.rollback_request: RollbackRequest | None = None
        self.last_step_result: SafetyStepResult | None = None
        self.accelerator: Any = None
        self._trainer: Any = None
        self._neutralized_step: int | None = None
        if trainer is not None:
            self.attach_trainer(trainer)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("on_"):
            return _noop_hook
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def attach_trainer(self, trainer: Any) -> SafetyGuard:
        """Adopt ``args.max_grad_norm`` behind ZClip sensing; refuse loss-scaled fp16."""
        self._trainer = trainer
        self.accelerator = getattr(trainer, "accelerator", None)
        for cb in getattr(getattr(trainer, "callback_handler", None), "callbacks", ()):
            if hasattr(cb, "attach_safety_guard"):
                cb.attach_safety_guard(self)
        args = getattr(trainer, "args", None)
        if not self.config.zclip or args is None:
            return self
        if getattr(args, "fp16", False) or getattr(self.accelerator, "scaler", None):
            raise ValueError("SafetyGuard(zclip=True) refused under fp16 / GradScaler")
        fixed = float(getattr(args, "max_grad_norm", 0.0) or 0.0)
        if fixed > 0.0:
            args.max_grad_norm = 0.0
            if self.config.max_grad_norm is None:
                self.hard_max_grad_norm = fixed
        return self

    def state_dict(self) -> dict[str, Any]:
        req = self.rollback_request
        return {
            "interlock": self.interlock.state_dict(),
            "zclip": self.zclip.state_dict(),
            **super().state_dict(),
            "rollback_request": None if req is None else asdict(req),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if "interlock" in state:
            self.interlock.load_state_dict(state["interlock"])
        elif any(
            k in state for k in ("interlock_breaches", "interlock_prevented", "tensors_zeroed")
        ):
            self.interlock.breaches = int(state.get("interlock_breaches", 0))
            self.interlock.prevented = int(state.get("interlock_prevented", 0))
            self.interlock.tensors_zeroed = int(state.get("tensors_zeroed", 0))
        if "zclip" in state:
            self.zclip.load_state_dict(state["zclip"])
        super().load_state_dict(state)
        self.hard_max_grad_norm = float(self.hard_max_grad_norm)
        self.clips = int(self.clips)
        self.consecutive_non_finite = int(self.consecutive_non_finite)
        self.loss_ema = None if self.loss_ema is None else float(self.loss_ema)
        self.loss_steps = int(self.loss_steps)
        self.consecutive_loss_spikes = int(self.consecutive_loss_spikes)
        self.lr_backoffs = int(self.lr_backoffs)
        req = state.get("rollback_request")
        if req is None or isinstance(req, RollbackRequest):
            self.rollback_request = req
        else:
            self.rollback_request = RollbackRequest(**req)

    def _resolve_optimizer(self, optimizer: Any = None) -> Any:
        return optimizer if optimizer is not None else getattr(self._trainer, "optimizer", None)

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
        logger.warning("SafetyGuard: rollback requested at step %d (%s)", req.step, req.reason)
        return req

    def _backed_off(self, opt: Any, sched: Any) -> bool:
        c = self.config
        if self.lr_backoffs >= c.max_lr_backoffs or c.lr_backoff_factor >= 1.0:
            return False
        _scale_lr(opt, sched, c.lr_backoff_factor)
        self.lr_backoffs += 1
        return True

    def _clip_gradients(self, params: list[Any], bound: float, opt: Any, accel: Any) -> None:
        custom = _unwrap_custom_grad_optimizer(opt)
        if custom is not None:
            custom.clip_grad_norm_(bound)
            return
        import torch

        clip = getattr(accel, "clip_grad_norm_", torch.nn.utils.clip_grad_norm_)
        clip(params, bound)

    def _clear_neutralized_tr_loss(self) -> None:
        """Reset HF Trainer's running ``_tr_loss`` after an interlock-neutralized step.

        Called ONLY when ``interlock.check_and_neutralize`` actually zeroed gradients on this step:
        with ``logging_nan_inf_filter=False``, Trainer's ``tr_loss -= tr_loss`` leaves NaN as NaN,
        which would poison every subsequent logged loss and final ``train_loss``.
        """
        tr_loss = getattr(self._trainer, "_tr_loss", None)
        if tr_loss is not None and is_non_finite(tr_loss):
            tr_loss.zero_()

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
        c = self.config
        resolved_opt = self._resolve_optimizer(optimizer)
        params = list(_unwrap_model(model).parameters())
        walk = walk_gradients(params, optimizer=resolved_opt)
        nf = self.non_finite_sensor.check(walk=walk)
        self.last_raw_norm = walk.grad_norm
        if walk.unmeasurable:
            self._neutralized_step = None
            res = SafetyStepResult(int(step), walk, nf, None, None, None, False, False)
            self.last_step_result = res
            return res
        if walk.non_finite:
            zeroed = self.interlock.check_and_neutralize(model, walk, step, optimizer=resolved_opt)
            self.consecutive_non_finite += 1
            z_res = self.zclip.update(math.nan) if c.zclip else None
            self.last_applied_norm = math.nan
            rb = self.consecutive_non_finite >= c.max_consecutive_non_finite
            if rb:
                self._request_rollback(step, "repeated_non_finite_gradients")
            if zeroed is not None and not (rb and c.halt_on_rollback):
                self._neutralized_step = int(step)
                self._clear_neutralized_tr_loss()
            else:
                self._neutralized_step = None
            res = SafetyStepResult(int(step), walk, nf, zeroed, z_res, None, False, rb)
            self.last_step_result = res
            return res
        self.consecutive_non_finite = 0
        self._neutralized_step = None
        if (
            not c.halt_on_rollback
            and self.rollback_request is not None
            and self.rollback_request.reason
            in ("repeated_non_finite_gradients", "repeated_non_finite_loss")
        ):
            self.rollback_request = None
        z_res = self.zclip.update(walk.grad_norm) if c.zclip else None
        z_bound = z_res.clipped_norm if (z_res is not None and z_res.fired) else None
        bound = min((b for b in (z_bound, self.hard_max_grad_norm) if b), default=0.0)
        applied_bound: float | None = None
        if bound > 0.0:
            accel = accelerator if accelerator is not None else self.accelerator
            self._clip_gradients(params, bound, resolved_opt, accel)
            applied_bound = bound
            self.last_applied_norm = min(walk.grad_norm, bound)
            self.clips += int(walk.grad_norm > bound)
        else:
            self.last_applied_norm = walk.grad_norm
        lr_backed_off = False
        rollback_now = False
        if z_res is not None and self.zclip.latched:
            if self._backed_off(resolved_opt, lr_scheduler):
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

    def check_gradients(self, model: Any, step: int, opt: Any, sched: Any) -> bool:
        """Guard one optimizer step; ``True`` when training should stop and roll back."""
        return self.before_optimizer_step(
            model, step=step, optimizer=opt, lr_scheduler=sched
        ).rollback_requested

    def observe_loss(
        self,
        loss: float,
        *,
        step: int | None = None,
        optimizer: Any = None,
        lr_scheduler: Any = None,
    ) -> str:
        """Track loss EMA; trigger LR backoff or rollback on sustained spikes."""
        c = self.config
        current_step = self.loss_steps if step is None else int(step)
        val = float(loss)
        if not math.isfinite(val):
            self.consecutive_non_finite += 1
            if self.consecutive_non_finite >= c.max_consecutive_non_finite:
                self._request_rollback(current_step, "repeated_non_finite_loss")
                return "rollback"
            return "non_finite"
        self.loss_steps += 1
        if self.loss_ema is None:
            self.loss_ema = val
            self.consecutive_loss_spikes = 0
            return "ok"
        if self.loss_steps > c.loss_warmup_steps and val > c.loss_spike_factor * max(
            self.loss_ema, 1e-8
        ):
            self.consecutive_loss_spikes += 1
            if self.consecutive_loss_spikes >= c.loss_spike_patience:
                if self._backed_off(optimizer, lr_scheduler):
                    self.consecutive_loss_spikes = 0
                    return "lr_backoff"
                self._request_rollback(current_step, "sustained_loss_spike")
                return "rollback"
            return "spike"
        self.consecutive_loss_spikes = 0
        self.loss_ema = (1.0 - c.loss_ema_alpha) * self.loss_ema + c.loss_ema_alpha * val
        return "ok"

    def check_loss(self, loss: float, step: int, opt: Any, sched: Any) -> bool:
        """Track the logged loss; ``True`` when training should stop and roll back."""
        return self.observe_loss(loss, step=step, optimizer=opt, lr_scheduler=sched) == "rollback"

    def note_checkpoint(self, step: int) -> None:
        if self.consecutive_non_finite == 0 and self.consecutive_loss_spikes == 0:
            self.latest_checkpoint = f"checkpoint-{step}"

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
        stop = self.check_gradients(
            model, int(getattr(state, "global_step", 0)), optimizer, lr_scheduler
        )
        if stop and self.config.halt_on_rollback and control is not None:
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
            step = int(getattr(state, "global_step", 0))
            if self._neutralized_step is not None and step in (
                self._neutralized_step,
                self._neutralized_step + 1,
            ):
                return control
            self._neutralized_step = None
            loss = float(logs["loss"])
            stop = self.check_loss(loss, step, optimizer, lr_scheduler)
            if (
                math.isfinite(loss)
                and not self.config.halt_on_rollback
                and self.rollback_request is not None
                and self.rollback_request.reason == "repeated_non_finite_loss"
            ):
                self.rollback_request = None
            if stop and self.config.halt_on_rollback and control is not None:
                control.should_training_stop = True
        return control

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self.note_checkpoint(int(getattr(state, "global_step", 0)))
        return control
