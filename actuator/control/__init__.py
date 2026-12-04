"""ML-native closed-loop training control for Actuator.

Strictly optional (including complete omission), zero calibration passes, and
composable over any Hugging Face / TRL trainer or standalone training loop.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from actuator.control.adaptive import (
    AdaptiveControllerConfig,
    AdaptiveEntropyController,
    AdaptiveKLController,
    AdaptiveStep,
    MultiplicativeDualController,
)
from actuator.control.curriculum import (
    CurriculumConfig,
    GroupDecision,
    OnlineDifficultyCurriculum,
)
from actuator.control.early_stop import (
    EarlyStopConfig,
    EarlyStopDecision,
    PlateauEarlyStop,
)
from actuator.control.preserve import (
    PreservationAnchor,
    PreservationAnchorConfig,
    mix_replay_dataset,
)
from actuator.control.safety import (
    ClipMode,
    GradientInterlock,
    GradWalk,
    NonFiniteReading,
    NonFiniteSensor,
    RollbackRequest,
    SafetyConfig,
    SafetyGuard,
    SafetyStepResult,
    ZClip,
    ZClipConfig,
    ZClipResult,
    is_non_finite,
    walk_gradients,
)

__all__ = [
    "AdaptiveControllerConfig",
    "AdaptiveEntropyController",
    "AdaptiveKLController",
    "AdaptiveStep",
    "ClipMode",
    "ControlConfig",
    "ControlSession",
    "CurriculumConfig",
    "EarlyStopConfig",
    "EarlyStopDecision",
    "GradWalk",
    "GradientInterlock",
    "GroupDecision",
    "MultiplicativeDualController",
    "NonFiniteReading",
    "NonFiniteSensor",
    "OnlineDifficultyCurriculum",
    "PlateauEarlyStop",
    "PreservationAnchor",
    "PreservationAnchorConfig",
    "RollbackRequest",
    "SafetyConfig",
    "SafetyGuard",
    "SafetyStepResult",
    "ZClip",
    "ZClipConfig",
    "ZClipResult",
    "attach_control",
    "is_non_finite",
    "mix_replay_dataset",
    "walk_gradients",
]

_KL_LOG_KEYS = ("kl", "objective/kl", "train/kl")
_ENTROPY_LOG_KEYS = ("entropy", "policy/entropy", "train/entropy")
_COMPONENTS = ("safety", "preserve", "adaptive_kl", "adaptive_entropy", "curriculum", "early_stop")


def _noop_hook(args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
    return control


def _coerce_subconfig(value: Any, cls: type[Any]) -> Any:
    if value is None or isinstance(value, cls):
        return value
    if isinstance(value, Mapping):
        data = dict(value)
        if cls is SafetyConfig and isinstance(data.get("zclip_config"), Mapping):
            zc = dict(data["zclip_config"])
            if "mode" in zc and isinstance(zc["mode"], str):
                zc["mode"] = ClipMode(zc["mode"])
            data["zclip_config"] = ZClipConfig(**zc)
        return cls(**data)
    raise TypeError(f"expected {cls.__name__} or Mapping, got {type(value).__name__}")


@dataclass(frozen=True)
class ControlConfig:
    """Top-level configuration for optional closed-loop training control."""

    enabled: bool = True
    safety: SafetyConfig | None = None
    preserve: PreservationAnchorConfig | None = None
    adaptive_kl: AdaptiveControllerConfig | None = None
    adaptive_entropy: AdaptiveControllerConfig | None = None
    curriculum: CurriculumConfig | None = None
    early_stop: EarlyStopConfig | None = None

    @classmethod
    def none(cls) -> ControlConfig:
        """Disable all control hooks (complete omission)."""
        return cls(enabled=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ControlConfig:
        """Construct from a plain dict or Pydantic ``model_dump()`` payload."""
        if not data:
            return cls.none()
        preserve_raw = data.get("preserve")
        if (
            isinstance(preserve_raw, Mapping)
            and "replay_dataset" not in preserve_raw
            and data.get("replay_dataset") is not None
        ):
            preserve_raw = {**preserve_raw, "replay_dataset": data["replay_dataset"]}
        return cls(
            enabled=bool(data.get("enabled", True)),
            safety=_coerce_subconfig(data.get("safety"), SafetyConfig),
            preserve=_coerce_subconfig(preserve_raw, PreservationAnchorConfig),
            adaptive_kl=_coerce_subconfig(data.get("adaptive_kl"), AdaptiveControllerConfig),
            adaptive_entropy=_coerce_subconfig(
                data.get("adaptive_entropy"), AdaptiveControllerConfig
            ),
            curriculum=_coerce_subconfig(data.get("curriculum"), CurriculumConfig),
            early_stop=_coerce_subconfig(data.get("early_stop"), EarlyStopConfig),
        )

    def to_dict(self) -> dict[str, Any]:
        def _plain(val: Any) -> Any:
            if isinstance(val, Enum):
                return val.value
            if isinstance(val, dict):
                return {k: _plain(v) for k, v in val.items()}
            if isinstance(val, list):
                return [_plain(v) for v in val]
            if isinstance(val, tuple):
                return tuple(_plain(v) for v in val)
            return val

        return _plain(asdict(self))

    @property
    def is_active(self) -> bool:
        return self.enabled and any(getattr(self, name) is not None for name in _COMPONENTS)


@dataclass
class ControlSession:
    """Live handles for every control component attached to a training run."""

    config: ControlConfig
    safety: SafetyGuard | None = None
    preserve: PreservationAnchor | None = None
    adaptive_kl: AdaptiveKLController | None = None
    adaptive_entropy: AdaptiveEntropyController | None = None
    curriculum: OnlineDifficultyCurriculum | None = None
    early_stop: PlateauEarlyStop | None = None
    callback: Any = None
    trainer: Any = None

    @property
    def attached(self) -> bool:
        return self.config.is_active

    def state_dict(self) -> dict[str, Any]:
        return {
            name: getattr(self, name).state_dict()
            for name in _COMPONENTS
            if getattr(self, name) is not None
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        for name in _COMPONENTS:
            comp = getattr(self, name)
            if comp is not None and name in state:
                comp.load_state_dict(state[name])


def _extract_metric(logs: Mapping[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        val = logs.get(key)
        if isinstance(val, (int, float)):
            return float(val)
    return None


class _ControlCallbackCore:
    """Dispatches trainer lifecycle events to an attached :class:`ControlSession`."""

    def __init__(self, session: ControlSession) -> None:
        self.session = session
        self.control_state: dict[str, Any] | None = None
        self._restored: bool = False
        self._last_kl_step: int | None = None

    def __getattr__(self, name: str) -> Any:
        if name.startswith("on_"):
            return _noop_hook
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def _push_restored_coefficients(self) -> None:
        trainer = self.session.trainer
        if self.session.adaptive_kl is not None:
            if self.session.preserve is not None:
                self.session.preserve.kl_coef = self.session.adaptive_kl.kl_coef
            elif trainer is not None and hasattr(trainer, "beta"):
                trainer.beta = self.session.adaptive_kl.kl_coef
        if self.session.adaptive_entropy is not None:
            if trainer is not None and hasattr(trainer, "entropy_coef"):
                trainer.entropy_coef = self.session.adaptive_entropy.entropy_coef

    def on_train_begin(self, args, state, control, **kwargs):
        if self.control_state is not None and not self._restored:
            self.session.load_state_dict(self.control_state)
            self._restored = True
            self._push_restored_coefficients()
        return control

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self.session.safety is not None:
            return self.session.safety.on_pre_optimizer_step(args, state, control, **kwargs)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if self.session.adaptive_kl is not None and self.session.preserve is not None:
            measured_step = self.session.preserve.last_step
            if measured_step is not None and measured_step != self._last_kl_step:
                self._last_kl_step = measured_step
                self.session.adaptive_kl.update(self.session.preserve.last_kl, step=measured_step)
                self.session.preserve.kl_coef = self.session.adaptive_kl.kl_coef
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if self.session.safety is not None:
            control = self.session.safety.on_log(args, state, control, logs=logs, **kwargs)
        if not logs:
            return control
        step = int(getattr(state, "global_step", 0))
        trainer = self.session.trainer
        if self.session.adaptive_kl is not None and self.session.preserve is None:
            kl = _extract_metric(logs, _KL_LOG_KEYS)
            if kl is not None:
                self.session.adaptive_kl.update(kl, step=step)
                if trainer is not None and hasattr(trainer, "beta"):
                    trainer.beta = self.session.adaptive_kl.kl_coef
        if self.session.adaptive_entropy is not None:
            entropy = _extract_metric(logs, _ENTROPY_LOG_KEYS)
            if entropy is not None:
                self.session.adaptive_entropy.update(entropy, step=step)
                if trainer is not None and hasattr(trainer, "entropy_coef"):
                    trainer.entropy_coef = self.session.adaptive_entropy.entropy_coef
        return control

    def on_evaluate(self, args, state, control, **kwargs):
        if self.session.early_stop is not None:
            return self.session.early_stop.on_evaluate(args, state, control, **kwargs)
        return control

    def on_save(self, args, state, control, **kwargs):
        if self.session.safety is not None:
            return self.session.safety.on_save(args, state, control, **kwargs)
        return control


def _build_callback(session: ControlSession) -> Any:
    try:
        from transformers import TrainerCallback
        from transformers.trainer_callback import ExportableState
    except ImportError:
        return _ControlCallbackCore(session)

    class ActuatorControlCallback(_ControlCallbackCore, TrainerCallback, ExportableState):
        def __init__(self) -> None:
            super().__init__(session)

        def state(self) -> dict[str, Any]:
            return {"args": {}, "attributes": {"control_state": self.session.state_dict()}}

    return ActuatorControlCallback()


def attach_control(
    trainer: Any,
    config: ControlConfig | Mapping[str, Any] | None,
    *,
    ref_model: Any = None,
) -> ControlSession:
    """Attach optional ML-native control hooks to a Hugging Face / TRL trainer.

    When ``config`` is ``None`` or inactive, this is a strict no-op.
    """
    if config is None:
        resolved = ControlConfig.none()
    elif isinstance(config, ControlConfig):
        resolved = config
    elif isinstance(config, Mapping):
        resolved = ControlConfig.from_dict(config)
    else:
        raise TypeError(f"expected ControlConfig, Mapping, or None; got {type(config).__name__}")

    if not resolved.is_active:
        return ControlSession(config=resolved, trainer=trainer)

    safety = SafetyGuard(resolved.safety) if resolved.safety is not None else None
    preserve = PreservationAnchor(resolved.preserve) if resolved.preserve is not None else None
    adaptive_kl = (
        AdaptiveKLController(resolved.adaptive_kl) if resolved.adaptive_kl is not None else None
    )
    adaptive_entropy = (
        AdaptiveEntropyController(resolved.adaptive_entropy)
        if resolved.adaptive_entropy is not None
        else None
    )
    curriculum = (
        OnlineDifficultyCurriculum(resolved.curriculum)
        if resolved.curriculum is not None
        else None
    )
    early_stop = PlateauEarlyStop(resolved.early_stop) if resolved.early_stop is not None else None

    if adaptive_kl is not None and preserve is not None:
        preserve.kl_coef = adaptive_kl.kl_coef

    session = ControlSession(
        config=resolved, safety=safety, preserve=preserve, adaptive_kl=adaptive_kl,
        adaptive_entropy=adaptive_entropy, curriculum=curriculum, early_stop=early_stop,
        trainer=trainer,
    )

    if trainer is not None:
        if safety is not None:
            safety.attach_trainer(trainer)
        if preserve is not None and (preserve.kl_coef > 0.0 or adaptive_kl is not None):
            preserve.wrap_compute_loss(trainer, ref_model=ref_model)

        needs_cb = any(
            x is not None for x in (safety, preserve, adaptive_kl, adaptive_entropy, early_stop)
        )
        if needs_cb and hasattr(trainer, "add_callback"):
            args = getattr(trainer, "args", None)
            if args is not None and hasattr(args, "restore_callback_states_from_checkpoint"):
                args.restore_callback_states_from_checkpoint = True
            cb = _build_callback(session)
            session.callback = cb
            trainer.add_callback(cb)

    return session
