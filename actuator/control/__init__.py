"""ML-native closed-loop training control (strictly optional, zero calibration)."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from actuator.control.preserve import (
    PreservationAnchor as PreservationAnchor,
    apply_agem_step as apply_agem_step,
    mix_replay_dataset as mix_replay_dataset,
    project_conflicting_gradients as project_conflicting_gradients,
)
from actuator.control.safety import (
    ClipMode as ClipMode,
    GradientInterlock as GradientInterlock,
    GradWalk as GradWalk,
    NonFiniteReading as NonFiniteReading,
    NonFiniteSensor as NonFiniteSensor,
    RollbackRequest as RollbackRequest,
    SafetyGuard as SafetyGuard,
    SafetyStepResult as SafetyStepResult,
    Stateful,
    ZClip as ZClip,
    ZClipResult as ZClipResult,
    _noop_hook,
    is_non_finite as is_non_finite,
    walk_gradients as walk_gradients,
)
from actuator.errors import ActuatorRefusal
from actuator.recipes.schema.control import (
    AdaptiveControllerConfig as AdaptiveControllerConfig,
    ControlConfig as ControlConfig,
    PreservationAnchorConfig as PreservationAnchorConfig,
    SafetyConfig as SafetyConfig,
    ZClipConfig as ZClipConfig,
)

__all__ = [
    "AdaptiveControllerConfig",
    "AdaptiveKLController",
    "AdaptiveStep",
    "ClipMode",
    "ControlConfig",
    "ControlSession",
    "GradWalk",
    "GradientInterlock",
    "MultiplicativeDualController",
    "NonFiniteReading",
    "NonFiniteSensor",
    "PreservationAnchor",
    "PreservationAnchorConfig",
    "RollbackRequest",
    "SafetyConfig",
    "SafetyGuard",
    "SafetyStepResult",
    "ZClip",
    "ZClipConfig",
    "ZClipResult",
    "apply_agem_step",
    "attach_control",
    "is_non_finite",
    "mix_replay_dataset",
    "project_conflicting_gradients",
    "walk_gradients",
]

_KL_KEYS = ("kl", "async/kl", "objective/kl", "train/kl")
_NO_KL_TERM = {"orpo": "ORPOTrainer", "distill": "DistillationTrainer", "cpo": "CPOTrainer"}
_NOT_SFT = ("GKDTrainer", "RewardTrainer", "PRMTrainer", "BCOTrainer", *_NO_KL_TERM.values())


@dataclass(frozen=True)
class AdaptiveStep:
    """Record of one controller update."""

    step: int
    metric: float
    smoothed: float
    previous_value: float
    new_value: float
    action: str


class AdaptiveKLController(Stateful):
    """Deadband multiplicative dual controller (direct-acting by default for KL steering)."""

    _STATE = ("value", "ema", "steps", "increases", "decreases", "holds")

    def __init__(
        self,
        config: AdaptiveControllerConfig | None = None,
        start: float | None = None,
        *,
        direct_acting: bool = True,
        **kwargs: Any,
    ) -> None:
        if config is None:
            defaults: dict[str, Any] = {
                "target": 0.1,
                "init_value": 0.05,
                "min_value": 1e-4,
                "max_value": 10.0,
            }
            defaults.update(kwargs)
            config = AdaptiveControllerConfig(**defaults)
        elif kwargs:
            raise TypeError(
                f"unexpected keyword arguments with config: {', '.join(sorted(kwargs))}"
            )
        self.config = config
        self.direct_acting = bool(direct_acting)
        initial = start if start is not None else config.init_value
        self._init_value = self._clamped(float(0.1 if initial is None else initial))
        self.reset()

    def reset(self) -> None:
        self.value = self._init_value
        self.ema: float | None = None
        self.steps = self.increases = self.decreases = self.holds = 0

    @property
    def kl_coef(self) -> float:
        return self.value

    def apply_to(self, target_obj: Any, attr: str) -> float:
        setattr(target_obj, attr, float(self.value))
        return self.value

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        super().load_state_dict(state)
        self.value = self._clamped(float(self.value))
        self.ema = None if self.ema is None else float(self.ema)
        self.steps = int(self.steps)
        self.increases = int(self.increases)
        self.decreases = int(self.decreases)
        self.holds = int(self.holds)

    def _clamped(self, value: float) -> float:
        return max(self.config.min_value, min(self.config.max_value, value))

    def update(self, metric: float, *, step: int | None = None) -> AdaptiveStep:
        c = self.config
        current_step = self.steps if step is None else int(step)
        prev = self.value
        val = float(metric)
        if not math.isfinite(val):
            self.holds += 1
            return AdaptiveStep(
                current_step,
                val,
                math.nan if self.ema is None else self.ema,
                prev,
                prev,
                "skip_non_finite",
            )
        self.steps += 1
        a = c.ema_alpha
        smoothed = val if (self.ema is None or a >= 1.0) else (1.0 - a) * self.ema + a * val
        self.ema = smoothed
        upper = c.upper_bound
        lower = c.lower_bound
        need_inc = smoothed > upper if self.direct_acting else smoothed < lower
        need_dec = smoothed < lower if self.direct_acting else smoothed > upper
        if need_inc and current_step < c.warmup_steps:
            self.holds += 1
            action = "warmup_hold"
        elif need_inc:
            cand = c.zero_step if self.value <= 0.0 else self.value * c.factor
            self.value = self._clamped(cand)
            self.increases += 1
            action = "increase"
        elif need_dec:
            self.value = self._clamped(self.value / c.factor)
            self.decreases += 1
            action = "decrease"
        else:
            self.holds += 1
            action = "hold"
        return AdaptiveStep(current_step, val, smoothed, prev, self.value, action)


MultiplicativeDualController = AdaptiveKLController


@dataclass
class ControlSession:
    """The controllers attached to one trainer, and their joint checkpoint state."""

    config: ControlConfig
    safety: SafetyGuard | None = None
    preserve: PreservationAnchor | None = None
    adaptive_kl: AdaptiveKLController | None = None
    callback: Any = None
    trainer: Any = None
    transform_kind: str | None = None
    grpo: bool = False
    last_kl_step: int | None = None

    @property
    def attached(self) -> bool:
        return self.config.is_active

    def _parts(self) -> dict[str, Stateful]:
        parts = {k: getattr(self, k) for k in ("safety", "preserve", "adaptive_kl")}
        return {k: part for k, part in parts.items() if part is not None}

    def state_dict(self) -> dict[str, Any]:
        return {k: part.state_dict() for k, part in self._parts().items()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        for key, part in self._parts().items():
            if key in state:
                part.load_state_dict(state[key])
        if self.preserve is not None:
            self.last_kl_step = self.preserve.last_step
        self.apply_kl_weight()

    def set_beta(self, beta: float) -> None:
        tr = self.trainer
        off_policy = getattr(getattr(tr, "async_config", None), "off_policy_loss", None)
        for holder in (tr, getattr(tr, "args", None), off_policy):
            if hasattr(holder, "beta"):
                holder.beta = float(beta)

    def apply_kl_weight(self) -> None:
        """Hand the controller's weight to the anchor, or to a trainer with its own KL term."""
        if self.adaptive_kl is None:
            return
        weight = self.adaptive_kl.value
        if self.preserve is not None:
            self.preserve.kl_coef = weight
        elif self.trainer is None:
            return
        elif self.grpo and weight <= 0:
            # GRPO skips the reference pass at beta=0, so the KL could never be measured again.
            self.set_beta(min(1e-8, self.adaptive_kl.config.max_value))
        else:
            self.set_beta(weight)

    def step_end(self) -> None:
        anchor = self.preserve
        if anchor is None:
            return
        anchor._pending_agem = None
        if anchor.last_step is None or anchor.last_step == self.last_kl_step:
            return
        self.last_kl_step = anchor.last_step
        kl = anchor.consume_step_kl()
        if self.adaptive_kl is not None:
            self.adaptive_kl.update(kl, step=anchor.last_step)
            self.apply_kl_weight()

    def logged(self, logs: Mapping[str, Any], step: int) -> None:
        if self.adaptive_kl is None or self.preserve is not None:
            return
        kl = next((logs[k] for k in _KL_KEYS if isinstance(logs.get(k), (int, float))), None)
        if kl is not None:
            self.adaptive_kl.update(float(kl), step=step)
            self.apply_kl_weight()


class _ControlCallbackCore:
    # On resume the trainer rebuilds this class with no arguments and sets ``control_state``.
    control_state: dict[str, Any] | None = None

    def __init__(self, session: ControlSession) -> None:
        self.session = session

    def __getattr__(self, name: str) -> Any:
        if name.startswith("on_"):
            return _noop_hook
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def state(self) -> dict[str, Any]:
        return {"args": {}, "attributes": {"control_state": self.session.state_dict()}}

    def on_train_begin(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
        if self.control_state is not None:
            self.session.load_state_dict(self.control_state)
            self.control_state = None
        # The trainer's save looks this up, and a checkpoint from a run without control lacks it.
        if hasattr(state, "stateful_callbacks"):
            state.stateful_callbacks.setdefault(type(self).__name__, self.state())
        return control

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
        if self.session.safety is not None:
            return self.session.safety.on_pre_optimizer_step(args, state, control, **kw)
        return control

    def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
        self.session.step_end()
        return control

    def on_train_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
        if self.session.preserve is not None:
            self.session.preserve._pending_agem = None
        return control

    def on_log(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
        if self.session.safety is not None:
            control = self.session.safety.on_log(args, state, control, **kw)
        logs = kw.get("logs") or {}
        self.session.logged(logs, int(getattr(state, "global_step", 0)))
        return control

    def on_save(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
        if self.session.safety is not None:
            return self.session.safety.on_save(args, state, control, **kw)
        return control


def _build_callback(session: ControlSession) -> Any:
    if "transformers" not in sys.modules:
        return _ControlCallbackCore(session)
    try:
        from transformers import TrainerCallback
        from transformers.trainer_callback import ExportableState
    except ImportError:
        return _ControlCallbackCore(session)

    class ActuatorControlCallback(_ControlCallbackCore, TrainerCallback, ExportableState):
        def __init__(self) -> None:
            super().__init__(session)

    return ActuatorControlCallback()


def _use_native_grpo_kl(session: ControlSession) -> None:
    """GRPO already carries a reference KL: steer its ``beta`` instead of adding an anchor."""
    tr = session.trainer
    anchor = session.preserve
    adaptive = session.adaptive_kl
    if anchor is not None and anchor.config.project_conflicts:
        raise ActuatorRefusal(
            "A-GEM is not supported on GRPO; omit --agem.", code="compat_conflict"
        )
    weight = adaptive.value if adaptive else anchor.kl_coef
    current = getattr(tr, "beta", None) or getattr(getattr(tr, "args", None), "beta", None) or 0.0
    model = getattr(tr, "model", None)
    no_reference = not getattr(tr, "ref_model", None) and not hasattr(model, "disable_adapter")
    needs_kl = weight > 0 or (adaptive and adaptive.config.max_value > 0)
    if needs_kl and current <= 0 and model is not None and no_reference:
        raise ActuatorRefusal(
            "Full-weight GRPO cannot enable KL after construction with beta=0.",
            code="compat_conflict",
        )
    session.preserve = None
    if adaptive is None and weight > 0:
        session.set_beta(weight)


def attach_control(
    trainer: Any,
    config: ControlConfig | Mapping[str, Any] | None,
    *,
    ref_model: Any = None,
    transform_kind: str | None = None,
) -> ControlSession:
    """Attach the configured controllers to an HF/TRL ``trainer``; inactive config changes nothing."""
    if config is None or isinstance(config, Mapping):
        config = ControlConfig.from_dict(config)
    if not isinstance(config, ControlConfig):
        raise TypeError(f"expected ControlConfig, Mapping, or None; got {type(config).__name__}")
    session = ControlSession(config=config, trainer=trainer, transform_kind=transform_kind)
    if not config.is_active:
        return session
    if config.safety is not None:
        session.safety = SafetyGuard(config.safety, trainer)
    if config.preserve is not None:
        session.preserve = PreservationAnchor(config.preserve)
    if config.adaptive_kl is not None:
        session.adaptive_kl = AdaptiveKLController(config.adaptive_kl, config.start)
    if trainer is None:
        session.apply_kl_weight()
        return session
    kind = str(transform_kind or "").strip().lower()
    name = type(trainer).__name__
    session.grpo = kind == "grpo" or "GRPO" in name
    if session.adaptive_kl is not None:
        steerable = (
            any(hasattr(t, "beta") for t in (trainer, getattr(trainer, "args", None)))
            and kind not in _NO_KL_TERM
            and name not in (*_NO_KL_TERM.values(), "GKDTrainer")
        )
        if session.preserve is None and not steerable:
            if kind != "sft" if kind else name in _NOT_SFT:
                raise ActuatorRefusal(
                    f"control.adaptive_kl requires a KL term, which {kind or name!r} lacks."
                )
            session.preserve = PreservationAnchor(PreservationAnchorConfig())
    if session.grpo and (session.preserve or session.adaptive_kl):
        _use_native_grpo_kl(session)
    session.apply_kl_weight()
    anchor = session.preserve
    if anchor is not None:
        merges_safety_rows = anchor.config.project_conflicts and anchor.config.safety_anchor
        if anchor.kl_coef > 0 or session.adaptive_kl is not None or merges_safety_rows:
            anchor.wrap_compute_loss(trainer, ref_model=ref_model)
    args = getattr(trainer, "args", None)
    if args is not None and hasattr(args, "restore_callback_states_from_checkpoint"):
        args.restore_callback_states_from_checkpoint = True
    if hasattr(trainer, "add_callback"):
        cb = _build_callback(session)
        session.callback = cb
        trainer.add_callback(cb)
    return session
