"""Runtime structural seam checks for the TRL / Transformers adapter.

Minor-version differences against :data:`PINNED_MINORS` emit a clear
:class:`UserWarning` rather than blocking a user's existing PyTorch /
Transformers / TRL environment. A run fails with :class:`SeamError` only if an
actual required Python package, symbol, or method is missing at runtime.
"""

from __future__ import annotations

import inspect
import logging
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from actuator.errors import ActuatorRefusal, install_command

logger = logging.getLogger(__name__)

__all__ = [
    "LOAD_HOOKS",
    "OVERRIDE_ENV",
    "PINNED_MINORS",
    "SeamError",
    "SeamReport",
    "SeamVersionError",
    "check_seams",
    "installed_versions",
    "load_hooks",
]

OVERRIDE_ENV = "ACTUATOR_TRL_ALLOW_UNPINNED"
"""Kept for environment compatibility; minor-version drift warns by default."""

PINNED_MINORS: dict[str, tuple[int, int]] = {
    "trl": (1, 14),
    "transformers": (5, 15),
    "torch": (2, 13),
    "accelerate": (1, 15),
}
"""Reference ``(major, minor)`` versions verified against Actuator's test suite."""


class SeamError(ActuatorRefusal, RuntimeError):
    """A required TRL or Transformers symbol/method is missing or incompatible."""


class SeamVersionError(SeamError):
    """Raised only when a caller explicitly requests ``check_seams(strict=True)``."""


@dataclass(frozen=True)
class SeamReport:
    """Installed substrate versions and drift summary."""

    versions: dict[str, str]
    pinned: dict[str, str]
    drifted: tuple[str, ...]
    ok: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "versions": dict(self.versions),
            "pinned": dict(self.pinned),
            "drifted": list(self.drifted),
            "ok": self.ok,
        }


def installed_versions() -> dict[str, str]:
    """Installed version strings for every tracked ML package (``"absent"`` if missing)."""
    out: dict[str, str] = {}
    for name in PINNED_MINORS:
        try:
            module = __import__(name)
            out[name] = str(getattr(module, "__version__", "unknown"))
        except Exception:  # noqa: BLE001 - report half-installed packages honestly
            out[name] = "absent"
    return out


def _minor_of(version: str) -> tuple[int, int] | None:
    parts = version.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return None


def _check_versions(strict: bool) -> tuple[dict[str, str], tuple[str, ...]]:
    versions = installed_versions()
    drifted: list[str] = []
    detail: list[str] = []
    for name, pin in PINNED_MINORS.items():
        found = versions[name]
        got = _minor_of(found)
        if got is None or got != pin:
            drifted.append(name)
            have = "not installed" if found == "absent" else f"{found} installed"
            detail.append(f"{name}: {have} (tested against {pin[0]}.{pin[1]}.x)")
    if drifted and strict:
        raise SeamVersionError(
            f"Installed library minor versions differ from tested pins: {'; '.join(detail)}. "
            f"Proceeding without strict mode checks required symbols at runtime instead."
        )
    if drifted:
        message = (
            "Running with unpinned ML library minor versions ("
            + "; ".join(detail)
            + "). Proceeding after verifying required runtime symbols."
        )
        warnings.warn(message, UserWarning, stacklevel=3)
        logger.warning("%s", message)
    return versions, tuple(drifted)


def _check_structure() -> None:
    """Verify the public TRL and Transformers symbols Actuator actually depends on."""
    try:
        from transformers import TrainerCallback, TrainingArguments
        from transformers.trainer_callback import ExportableState
        from trl import DPOTrainer, SFTTrainer
    except ImportError as exc:  # pragma: no cover
        raise SeamError(
            f"The TRL adapter needs the training libraries installed: "
            f"{install_command('cuda')} or {install_command('trl')} ({exc})"
        ) from exc

    if not hasattr(TrainerCallback, "on_step_end"):
        raise SeamError(
            "TrainerCallback has no on_step_end hook; optional training callbacks cannot attach."
        )

    for trainer in (DPOTrainer, SFTTrainer):
        try:
            sig = inspect.signature(trainer.compute_loss)
        except (AttributeError, ValueError) as exc:
            raise SeamError(f"{trainer.__name__} has no inspectable compute_loss") from exc
        missing = {"model", "inputs"} - set(sig.parameters)
        if missing:
            raise SeamError(
                f"{trainer.__name__}.compute_loss{sig} is missing {sorted(missing)}."
            )

    for method in ("state", "from_state"):
        if not hasattr(ExportableState, method):
            raise SeamError(
                f"ExportableState is missing required method {method}()."
            )

    if "restore_callback_states_from_checkpoint" not in TrainingArguments.__dataclass_fields__:
        raise SeamError(
            "TrainingArguments is missing restore_callback_states_from_checkpoint."
        )


LOAD_HOOKS = (
    ("core_model_loading", "set_param_for_module", ("model", "target_name", "param_value")),
    ("modeling_utils", "caching_allocator_warmup", ("model", "expanded_device_map", "hf_quantizer")),
)
"""``(transformers module, function, its leading parameters)`` for 4-bit MoE expert loading."""


def load_hooks() -> tuple[Callable[..., Any], ...]:
    """Return the Transformers load-time functions in :data:`LOAD_HOOKS`, checked by signature."""
    import importlib

    found = []
    for module_name, name, leading in LOAD_HOOKS:
        try:
            module = importlib.import_module(f"transformers.{module_name}")
        except ImportError as exc:
            raise SeamError(
                f"transformers.{module_name} could not be imported for 4-bit MoE loading ({exc})."
            ) from exc
        function = getattr(module, name, None)
        try:
            parameters = tuple(inspect.signature(function).parameters)[: len(leading)]
        except (TypeError, ValueError):
            parameters = ()
        if parameters != leading:
            raise SeamError(
                f"transformers.{module_name}.{name} is missing or no longer takes {leading}, "
                f"which 4-bit MoE expert loading requires. Nothing was loaded."
            )
        found.append(function)
    return tuple(found)


def check_seams(*, strict: bool | None = None) -> SeamReport:
    """Warn on minor-version drift and fail only when a required runtime symbol is missing."""
    if strict is None:
        strict = False
    elif strict and os.environ.get(OVERRIDE_ENV, "") in ("1", "true", "yes"):
        strict = False
    versions, drifted = _check_versions(strict)
    _check_structure()
    return SeamReport(
        versions=versions,
        pinned={k: f"{v[0]}.{v[1]}.x" for k, v in PINNED_MINORS.items()},
        drifted=drifted,
        ok=not drifted,
    )
