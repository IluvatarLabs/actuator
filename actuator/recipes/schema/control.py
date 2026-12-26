"""The ``control:`` section: what training keeps the model close to, and what stops a bad step."""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Annotated, Any, ClassVar, Literal

from pydantic import Field, model_validator

from actuator.recipes.schema.fields import (
    BY_TRL,
    Amount,
    Count,
    Int,
    Number,
    Positive,
    Section,
    Text,
    Whole,
    setting,
)

_Weight = Annotated[Number, Field(gt=0, le=1)]
_More = Annotated[Number, Field(gt=1)]


class _PositionalSection(Section):
    """A ``Section`` accepting positional fields (matching v0.4 dataclasses) and ``to_dict()``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        names = tuple(type(self).model_fields)
        if len(args) > len(names):
            raise TypeError(
                f"{type(self).__name__}() takes at most {len(names)} positional "
                f"arguments ({len(args)} given)"
            )
        for name, value in zip(names, args):
            if name in kwargs:
                raise TypeError(
                    f"{type(self).__name__}() got multiple values for argument {name!r}"
                )
            kwargs[name] = value
        super().__init__(**kwargs)

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        params = [
            inspect.Parameter(
                name,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                default=(
                    inspect.Parameter.empty
                    if info.is_required()
                    else (info.default_factory() if info.default_factory else info.default)
                ),
                annotation=info.annotation,
            )
            for name, info in cls.model_fields.items()
        ]
        cls.__signature__ = inspect.Signature(params, return_annotation=None)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="python")


class ZClipConfig(_PositionalSection):
    """ZClip (arXiv:2504.02507): cut a gradient that is far above its own running mean."""

    alpha_new: _Weight = setting(0.03, "Weight of the newest gradient in that mean.")
    z_threshold: Positive = setting(2.5, "Standard deviations above it from which one is cut.")
    warmup_steps: Count = setting(25, "Steps that only measure.")
    eps: Positive = setting(1e-6, "Smallest gradient it cuts to.")
    mode: Literal["reciprocal", "max", "mean"] = setting("reciprocal", "How far it cuts.")
    halt_consecutive: Count = setting(5, "Cuts in a row that count as an alarm.")
    min_std: Amount | None = setting(None, "Spread below which nothing is cut.")

    @property
    def history_weight(self) -> float:
        return 1.0 - self.alpha_new

    @property
    def resolved_min_std(self) -> float:
        return self.eps if self.min_std is None else self.min_std


class SafetyConfig(_PositionalSection):
    interlock: bool = setting(
        True, "Skip a step with broken gradients.", was=("control.safety.nan_guard",)
    )
    zclip: bool = setting(True, "Cut gradients that stand out.")
    zclip_config: ZClipConfig = ZClipConfig()
    max_grad_norm: Amount | None = setting(None, "Longest gradient; a longer one is cut to it.")
    max_consecutive_non_finite: Count = setting(3, "Broken steps in a row that slow training down.")
    loss_spike_factor: _More = setting(3.0, "How many times its mean a loss may be.")
    loss_spike_patience: Count = setting(3, "Such losses in a row that slow training down.")
    loss_ema_alpha: _Weight = setting(0.1, "Weight of the newest loss in that mean.")
    loss_warmup_steps: Count = setting(10, "Losses that only measure.")
    lr_backoff_factor: _Weight = setting(0.5, "What the learning rate is multiplied by then.")
    max_lr_backoffs: Whole = setting(2, "How often that may happen before the run stops.")
    halt_on_rollback: bool = setting(
        True, "Stop the run then.", was=("control.safety.rollback_on_spike",)
    )


class PreservationAnchorConfig(_PositionalSection):
    kl_coef: Amount = setting(
        0.0,
        "Penalty on answers that move away from the original model's.",
        flag="--preserve-kl",
        was=("control.preserve.beta",),
    )
    every_n_steps: Count = setting(
        1, "Steps between two such comparisons.", was=("control.preserve.every_steps",)
    )
    temperature: Positive = setting(1.0, "Temperature both models are compared at.")
    direction: Literal["forward", "reverse"] = setting("forward", "Direction of the KL.")
    ignore_index: Int = setting(-100, "Label of the tokens that are not compared.")
    replay_ratio: Annotated[Number, Field(ge=0, lt=1)] = setting(
        0.0, "Share of the training rows that are older ones.", was=("control.replay_ratio",)
    )
    replay_seed: Int = setting(42, "Seed they are drawn with.")
    replay_dataset: Text | None = setting(
        None,
        "The older rows: a file, or a dataset on the Hub.",
        was=("control.replay_dataset",),
        file=True,
    )
    step_mean: bool = setting(True, "Weigh each step by its tokens.")
    fused: bool = setting(True, "Compare inside the loss kernel, which saves memory.")
    project_conflicts: bool = setting(
        False, "A-GEM: drop the part of a step that works against it.", flag="--agem"
    )
    safety_anchor: bool = setting(
        False,
        "Keep refusing harmful requests, by examples of it between the steps.",
        flag="--preserve-safety",
        was=("config.preserve_safety",),
    )
    safety_every_n_steps: Count = setting(4, "Steps between two of those examples.")
    safety_dataset: Text | None = setting(
        None,
        "Examples of your own for it.",
        flag="--safety-data",
        was=("config.safety_data",),
        file=True,
    )


class AdaptiveControllerConfig(_PositionalSection):
    target: Amount = setting(
        ...,
        "How far answers may move from the original's; the penalty is steered towards it.",
        flag="--adaptive-kl",
        was=("control.adaptive_kl.floor",),
    )
    init_value: Amount | None = setting(
        None, "Penalty it starts with; left out, that of `control.preserve.kl_coef`, or 0.1."
    )
    min_value: Amount = setting(0.0, "Smallest penalty.")
    max_value: Amount = setting(10.0, "Largest penalty.")
    factor: _More = setting(1.15, "Step of a change.", flag="--adaptive-kl-factor")
    deadband: Amount = setting(0.2, "Share around the target that changes nothing.")
    ema_alpha: _Weight = setting(
        0.25, "Weight of the newest measurement.", flag="--adaptive-kl-ema"
    )
    zero_step: Positive = setting(1e-4, "First penalty after 0.")
    warmup_steps: Whole = setting(4, "Steps before the penalty may rise.")

    @model_validator(mode="before")
    @classmethod
    def _bounds(cls, said: Any) -> Any:
        """Files of v0.4 may name both limits as ``bounds``."""
        if not isinstance(said, Mapping) or "bounds" not in said:
            return said
        least, most = said["bounds"]
        rest = {name: value for name, value in said.items() if name != "bounds"}
        return {"min_value": least, "max_value": most, **rest}

    @model_validator(mode="after")
    def _within(self) -> AdaptiveControllerConfig:
        start = self.min_value if self.init_value is None else self.init_value
        if not self.min_value <= start <= self.max_value:
            raise ValueError("needs min_value <= init_value <= max_value")
        return self

    @property
    def lower_bound(self) -> float:
        return self.target * max(0.0, 1.0 - self.deadband)

    @property
    def upper_bound(self) -> float:
        return self.target * (1.0 + self.deadband)


class ControlConfig(_PositionalSection):
    read_by: ClassVar = BY_TRL
    enabled: bool = setting(True, "Use what stands here.")
    safety: SafetyConfig | None = setting(None, "What stops a bad step.")
    preserve: PreservationAnchorConfig | None = setting(
        None, "What it stays close to.", was=("control.preserve_kl",)
    )
    adaptive_kl: AdaptiveControllerConfig | None = setting(None, "A penalty that steers itself.")

    @classmethod
    def none(cls) -> ControlConfig:
        return cls(enabled=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ControlConfig:
        if not data:
            return cls.none()
        payload = dict(data)
        replay = payload.pop("replay_dataset", None)
        if replay is not None and isinstance(payload.get("preserve"), Mapping):
            payload["preserve"] = {"replay_dataset": replay, **payload["preserve"]}
        return cls.model_validate(payload)

    @property
    def start(self) -> float:
        """The penalty a run that steers it starts with."""
        steered = self.adaptive_kl
        if steered.init_value is not None:
            return steered.init_value
        fixed = (self.preserve and self.preserve.kl_coef) or 0.1
        return max(steered.min_value, min(fixed, steered.max_value))

    @property
    def is_active(self) -> bool:
        return self.enabled and any((self.safety, self.preserve, self.adaptive_kl))
