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
    AdaptiveKLController,
    AdaptiveStep,
    MultiplicativeDualController,
)
from actuator.control.preserve import (
    PreservationAnchor,
    PreservationAnchorConfig,
    apply_agem_step,
    mix_replay_dataset,
    project_conflicting_gradients,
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
from actuator.errors import ActuatorRefusal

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

_KL_LOG_KEYS = ("kl", "async/kl", "objective/kl", "train/kl")
_COMPONENTS = ("safety", "preserve", "adaptive_kl")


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
    callback: Any = None
    trainer: Any = None
    transform_kind: str | None = None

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
            elif trainer is not None:
                _push_adaptive_native_beta(
                    trainer,
                    self.session.adaptive_kl,
                    transform_kind=self.session.transform_kind,
                )

    def on_train_begin(self, args, state, control, **kwargs):
        if self.control_state is not None and not self._restored:
            self.session.load_state_dict(self.control_state)
            self._restored = True
            if self.session.preserve is not None:
                self._last_kl_step = self.session.preserve.last_step
            self._push_restored_coefficients()
        return control

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self.session.safety is not None:
            return self.session.safety.on_pre_optimizer_step(args, state, control, **kwargs)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        preserve = self.session.preserve
        if preserve is not None:
            preserve._pending_agem = None
            measured_step = preserve.last_step
            if measured_step is not None and measured_step != self._last_kl_step:
                self._last_kl_step = measured_step
                if preserve.config.step_mean or preserve.has_pending_step_kl:
                    step_kl = preserve.consume_step_kl()
                else:
                    step_kl = preserve.last_kl
                if self.session.adaptive_kl is not None:
                    self.session.adaptive_kl.update(step_kl, step=measured_step)
                    preserve.kl_coef = self.session.adaptive_kl.kl_coef
        return control

    def on_train_end(self, args, state, control, **kwargs):
        if self.session.preserve is not None:
            self.session.preserve._pending_agem = None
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
                if trainer is not None:
                    _push_adaptive_native_beta(
                        trainer,
                        self.session.adaptive_kl,
                        transform_kind=self.session.transform_kind,
                    )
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


_NON_KL_BETA_TRAINERS: frozenset[str] = frozenset(
    {"ORPOTrainer", "DistillationTrainer", "GKDTrainer", "CPOTrainer"}
)
_NON_SFT_SUBCLASS_TRAINERS: frozenset[str] = frozenset(
    {
        "DistillationTrainer",
        "GKDTrainer",
        "RewardTrainer",
        "ORPOTrainer",
        "PRMTrainer",
        "CPOTrainer",
        "BCOTrainer",
    }
)
_NON_KL_BETA_KINDS: frozenset[str] = frozenset({"orpo", "distill", "cpo"})


def _has_native_beta(trainer: Any, *, transform_kind: str | None = None) -> bool:
    """Whether ``trainer`` exposes a native KL penalty coefficient (e.g. GRPO/DPO/KTO).

    Excludes trainers whose ``beta`` weights a non-KL loss term (such as ORPO's odds-ratio term
    or Distillation/GKD's generalized JSD interpolation weight).
    """
    if transform_kind is not None and str(transform_kind).strip().lower() in _NON_KL_BETA_KINDS:
        return False
    if type(trainer).__name__ in _NON_KL_BETA_TRAINERS:
        return False
    if hasattr(trainer, "beta"):
        return True
    args = getattr(trainer, "args", None)
    return args is not None and hasattr(args, "beta")


def _is_grpo_trainer(trainer: Any, *, transform_kind: str | None = None) -> bool:
    """Whether ``trainer`` is a GRPO trainer (which computes KL natively via ``beta`` and
    does not support ``compute_loss(..., return_outputs=True)``)."""
    if transform_kind is not None and str(transform_kind).strip().lower() == "grpo":
        return True
    return trainer is not None and "GRPO" in type(trainer).__name__


def _set_native_beta(trainer: Any, beta: float) -> None:
    if hasattr(trainer, "beta"):
        trainer.beta = float(beta)
    trainer_args = getattr(trainer, "args", None)
    if trainer_args is not None and hasattr(trainer_args, "beta"):
        trainer_args.beta = float(beta)
    off_loss = getattr(getattr(trainer, "async_config", None), "off_policy_loss", None)
    if off_loss is not None and hasattr(off_loss, "beta"):
        off_loss.beta = float(beta)


def _push_adaptive_native_beta(
    trainer: Any,
    adaptive_kl: AdaptiveKLController,
    *,
    transform_kind: str | None = None,
) -> None:
    """Apply ``adaptive_kl.kl_coef`` to a trainer's native ``beta``, keeping a bounded strictly
    positive floor (``min(1e-8, max_value)``) on GRPO trainers whenever ``max_value > 0`` so TRL
    continues computing and logging ``kl`` across warmup and checkpoint restoration."""
    applied_beta = float(adaptive_kl.kl_coef)
    max_val = float(adaptive_kl.config.max_value or 0.0)
    if (
        applied_beta <= 0.0
        and max_val > 0.0
        and _is_grpo_trainer(trainer, transform_kind=transform_kind)
    ):
        applied_beta = min(1e-8, max_val)
    _set_native_beta(trainer, applied_beta)


def attach_control(
    trainer: Any,
    config: ControlConfig | Mapping[str, Any] | None,
    *,
    ref_model: Any = None,
    transform_kind: str | None = None,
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

    if (
        adaptive_kl is not None
        and preserve is None
        and trainer is not None
        and not _has_native_beta(trainer, transform_kind=transform_kind)
    ):
        norm_kind = str(transform_kind).strip().lower() if transform_kind is not None else None
        is_sft = (
            norm_kind == "sft"
            if norm_kind is not None
            else type(trainer).__name__ not in _NON_SFT_SUBCLASS_TRAINERS
        )
        if not is_sft:
            label = norm_kind or type(trainer).__name__
            raise ActuatorRefusal(
                f"control.adaptive_kl requires a KL penalty term, which {label!r} does not "
                f"expose natively. Use SFT/DPO/GRPO/KTO or configure control.preserve explicitly."
            )
        preserve = PreservationAnchor(
            PreservationAnchorConfig(
                kl_coef=adaptive_kl.kl_coef,
                every_n_steps=1,
                step_mean=True,
                fused=True,
            )
        )

    if (
        (preserve is not None or adaptive_kl is not None)
        and trainer is not None
        and _is_grpo_trainer(trainer, transform_kind=transform_kind)
    ):
        if preserve is not None and preserve.config.project_conflicts:
            raise ActuatorRefusal(
                "A-GEM gradient conflict projection (--agem / control.preserve.project_conflicts) "
                "is not supported on GRPO because TRL's GRPOTrainer computes per-token KL natively "
                "via `beta` and does not support returning logits from compute_loss. Remove --agem "
                "or use SFT/DPO.",
                code="compat_conflict",
            )
        target_beta = (
            adaptive_kl.kl_coef
            if adaptive_kl is not None
            else (preserve.kl_coef if preserve is not None else 0.0)
        )
        will_use_kl = target_beta > 0.0 or (
            adaptive_kl is not None and float(adaptive_kl.config.max_value or 0.0) > 0.0
        )
        if will_use_kl:
            cur_beta = float(
                getattr(trainer, "beta", None)
                or getattr(getattr(trainer, "args", None), "beta", None)
                or 0.0
            )
            model_obj = getattr(trainer, "model", None)
            if (
                cur_beta <= 0.0
                and getattr(trainer, "ref_model", None) is None
                and model_obj is not None
                and not hasattr(model_obj, "disable_adapter")
            ):
                raise ActuatorRefusal(
                    "Full-weight GRPO cannot enable KL preservation after GRPOTrainer was "
                    "constructed with beta=0 (no frozen reference model was created). Set "
                    "`training.beta` or configure `control.preserve` / `control.adaptive_kl` "
                    "before constructing GRPOTrainer.",
                    code="compat_conflict",
                )
        if adaptive_kl is not None:
            _push_adaptive_native_beta(trainer, adaptive_kl, transform_kind=transform_kind)
        elif target_beta > 0.0:
            _set_native_beta(trainer, target_beta)
        # GRPO owns its KL penalty via native `beta`; leaving `preserve=None` avoids wrapping
        # `GRPOTrainer.compute_loss` with `return_outputs=True` and lets `adaptive_kl` steer
        # native `trainer.beta` from logged `kl`.
        preserve = None

    if adaptive_kl is not None and preserve is not None:
        preserve.kl_coef = adaptive_kl.kl_coef

    session = ControlSession(
        config=resolved,
        safety=safety,
        preserve=preserve,
        adaptive_kl=adaptive_kl,
        trainer=trainer,
        transform_kind=transform_kind,
    )

    if trainer is not None:
        if safety is not None:
            safety.attach_trainer(trainer)
        if preserve is not None and (
            preserve.kl_coef > 0.0
            or adaptive_kl is not None
            or (preserve.config.project_conflicts and preserve.config.safety_anchor)
        ):
            preserve.wrap_compute_loss(trainer, ref_model=ref_model)

        needs_cb = any(x is not None for x in (safety, preserve, adaptive_kl))
        if needs_cb and hasattr(trainer, "add_callback"):
            args = getattr(trainer, "args", None)
            if args is not None and hasattr(args, "restore_callback_states_from_checkpoint"):
                args.restore_callback_states_from_checkpoint = True
            cb = _build_callback(session)
            session.callback = cb
            trainer.add_callback(cb)

    return session
