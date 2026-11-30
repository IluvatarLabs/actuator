"""Setpoint objects — resolved exactly once, by the runtime.

The four kinds: ``absolute(x) | relative(alpha) | calibrated(payload) | band(lo, hi)``.

WHY this module exists: a controller that subtracts the setpoint internally, fed
by a host that already pre-subtracted it in its callback, subtracts it twice —
two data conventions on one wire. Here there is no public target field to zero
and no private flag to poke: a controller receives a raw measurement and a
``ResolvedSetpoint``, and subtraction happens in exactly one place —
:meth:`ResolvedSetpoint.error`.

The calibrated form enforces a plant-sign invariant: under the
reverse-acting (K<0) convention the lambda=0 endpoint must produce a strictly
larger PV than the lambda=lambda_max endpoint, otherwise the midpoint is a
setpoint the controller can never reach and we refuse rather than write it.

Stdlib only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ResolvedSetpoint",
    "Setpoint",
    "SetpointAlreadyResolvedError",
    "SetpointResolutionError",
]

_KINDS = ("absolute", "relative", "calibrated", "band")


class SetpointResolutionError(ValueError):
    """A setpoint could not be resolved (missing reference, bad payload)."""


class SetpointAlreadyResolvedError(RuntimeError):
    """A setpoint was resolved twice.

    Resolution is a one-shot, runtime-owned act. Re-resolving would mean two
    different targets existed for one signal during one run — exactly the
    ambiguity this type exists to prevent. Use ``PINode.retarget()`` with a new
    Setpoint if the target legitimately moves.
    """


def _check_finite(name: str, x: Any) -> float:
    if not isinstance(x, (int, float)) or isinstance(x, bool):
        raise TypeError(f"{name} must be a real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


@dataclass(frozen=True)
class ResolvedSetpoint:
    """A frozen, resolved control target.

    ``value`` is set for point setpoints (absolute/relative/calibrated);
    ``lo``/``hi`` are set for band setpoints. Exactly one of the two forms is
    populated. ``provenance`` records how the target was arrived at so the
    decision log can show it (every DecisionRecord carries
    measurement, setpoint and error).
    """

    kind: str
    value: float | None = None
    lo: float | None = None
    hi: float | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # This type is a public export and PINode.load_state_dict builds one straight from
        # checkpoint data, so the invariants the docstring states are enforced here rather
        # than assumed.
        if self.kind not in _KINDS:
            raise ValueError(f"unknown setpoint kind {self.kind!r}; expected one of {_KINDS}")
        if self.kind == "band":
            if self.lo is None or self.hi is None:
                raise ValueError("band setpoint requires both lo and hi")
            if self.value is not None:
                raise ValueError(
                    "a band setpoint must not carry a point value; exactly one of "
                    "(value) or (lo, hi) is populated"
                )
            lo = _check_finite("band lo", self.lo)
            hi = _check_finite("band hi", self.hi)
            if lo > hi:
                raise ValueError(f"band requires lo <= hi, got lo={lo}, hi={hi}")
        else:
            if self.value is None:
                raise ValueError(f"{self.kind} setpoint requires a value")
            if self.lo is not None or self.hi is not None:
                raise ValueError(
                    f"a {self.kind} setpoint must not carry band bounds; exactly one of "
                    f"(value) or (lo, hi) is populated"
                )
            _check_finite(f"{self.kind} setpoint value", self.value)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ResolvedSetpoint:
        """Rebuild from :meth:`as_dict` — the checkpoint-restore path."""
        return cls(
            kind=d["kind"],
            value=d.get("value"),
            lo=d.get("lo"),
            hi=d.get("hi"),
            provenance=dict(d.get("provenance", {})),
        )

    # -- the ONLY place a setpoint is subtracted from a measurement ---------

    def error(self, measurement: float) -> float:
        """Control error under the direct-acting convention.

        Point setpoint: ``measurement - value``.
        Band setpoint: distance outside the band, zero inside (deadband
        regulation — steer *into a band*, not to a point).
        """
        if self.kind == "band":
            assert self.lo is not None and self.hi is not None  # narrowed by __post_init__
            if measurement > self.hi:
                return measurement - self.hi
            if measurement < self.lo:
                return measurement - self.lo
            return 0.0
        assert self.value is not None  # narrowed by __post_init__
        return measurement - self.value

    @property
    def display(self) -> float:
        """A single number for logs: the target, or the band midpoint."""
        if self.kind == "band":
            assert self.lo is not None and self.hi is not None
            return 0.5 * (self.lo + self.hi)
        assert self.value is not None
        return self.value

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "value": self.value,
            "lo": self.lo,
            "hi": self.hi,
            "provenance": dict(self.provenance),
        }


class Setpoint:
    """An unresolved setpoint declaration. Construct via the class methods."""

    __slots__ = ("_alpha", "_hi", "_kind", "_lo", "_payload", "_resolved", "_value")

    def __init__(
        self,
        kind: str,
        *,
        value: float | None = None,
        alpha: float | None = None,
        lo: float | None = None,
        hi: float | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> None:
        if kind not in _KINDS:
            raise ValueError(f"unknown setpoint kind {kind!r}; expected one of {_KINDS}")
        self._kind = kind
        self._value = value
        self._alpha = alpha
        self._lo = lo
        self._hi = hi
        self._payload = dict(payload) if payload is not None else None
        self._resolved: ResolvedSetpoint | None = None

    # -- constructors -------------------------------------------------------

    @classmethod
    def absolute(cls, value: float) -> Setpoint:
        """A fixed target. ``Setpoint.absolute(0.10)``."""
        return cls("absolute", value=_check_finite("absolute setpoint", value))

    @classmethod
    def relative(cls, alpha: float) -> Setpoint:
        """A fraction of a measured reference: ``target = alpha * reference``.

        The reference is supplied once, at resolution time, never by mutating a
        config field mid-run.
        """
        a = _check_finite("alpha", alpha)
        if a <= 0.0:
            raise ValueError(f"alpha must be positive, got {a}")
        return cls("relative", alpha=a)

    @classmethod
    def calibrated(cls, payload: Mapping[str, Any]) -> Setpoint:
        """Midpoint of a measured PV range: ``(pv_lo + pv_hi) / 2``.

        The payload is data, not a path — file/JSON loading is the host's job.
        """
        if not isinstance(payload, Mapping):
            raise TypeError(f"calibrated payload must be a mapping, got {type(payload).__name__}")
        return cls("calibrated", payload=payload)

    @classmethod
    def band(cls, lo: float, hi: float) -> Setpoint:
        """Deadband regulation: error is the distance outside ``[lo, hi]``."""
        lo_f = _check_finite("band lo", lo)
        hi_f = _check_finite("band hi", hi)
        if lo_f > hi_f:
            raise ValueError(f"band requires lo <= hi, got lo={lo_f}, hi={hi_f}")
        return cls("band", lo=lo_f, hi=hi_f)

    # -- introspection ------------------------------------------------------

    @property
    def kind(self) -> str:
        return self._kind

    @property
    def is_resolved(self) -> bool:
        return self._resolved is not None

    @property
    def needs_reference(self) -> bool:
        """True iff :meth:`resolve` requires a ``reference`` argument."""
        return self._kind == "relative"

    @property
    def resolved(self) -> ResolvedSetpoint:
        if self._resolved is None:
            raise SetpointResolutionError("setpoint has not been resolved yet")
        return self._resolved

    # -- resolution (once) --------------------------------------------------

    def resolve(self, reference: float | None = None) -> ResolvedSetpoint:
        """Resolve to a frozen :class:`ResolvedSetpoint`. Callable exactly once."""
        if self._resolved is not None:
            raise SetpointAlreadyResolvedError(
                f"setpoint (kind={self._kind!r}) was already resolved to "
                f"{self._resolved.display!r}. Resolution is a one-shot, "
                f"runtime-owned act; use retarget() to move a live target."
            )
        self._resolved = self._compute(reference)
        return self._resolved

    def _compute(self, reference: float | None) -> ResolvedSetpoint:
        if self._kind == "absolute":
            assert self._value is not None
            return ResolvedSetpoint(
                kind="absolute", value=self._value, provenance={"declared": self._value}
            )

        if self._kind == "band":
            assert self._lo is not None and self._hi is not None
            return ResolvedSetpoint(
                kind="band",
                lo=self._lo,
                hi=self._hi,
                provenance={"declared_lo": self._lo, "declared_hi": self._hi},
            )

        if self._kind == "relative":
            if reference is None:
                raise SetpointResolutionError(
                    "relative setpoint requires a reference measurement: "
                    "resolve(reference=<measured value>)"
                )
            if not isinstance(reference, (int, float)) or not math.isfinite(float(reference)):
                raise SetpointResolutionError(
                    f"relative setpoint reference must be finite, got {reference!r}"
                )
            assert self._alpha is not None
            ref = float(reference)
            return ResolvedSetpoint(
                kind="relative",
                value=self._alpha * ref,
                provenance={"alpha": self._alpha, "reference": ref},
            )

        # calibrated
        payload = self._payload or {}
        missing = [k for k in ("pv_lo", "pv_hi") if k not in payload]
        if missing:
            raise SetpointResolutionError(
                f"calibrated setpoint payload missing required key(s) {missing}; "
                f"got keys {sorted(payload)}"
            )
        try:
            pv_lo = _check_finite("pv_lo", payload["pv_lo"])
            pv_hi = _check_finite("pv_hi", payload["pv_hi"])
        except ValueError as exc:
            raise SetpointResolutionError(str(exc)) from exc

        # The plant-sign invariant (see the module docstring).
        if pv_lo <= pv_hi:
            raise SetpointResolutionError(
                f"plant sign inversion: expected pv_lo > pv_hi under a K<0 plant, got "
                f"pv_lo={pv_lo}, pv_hi={pv_hi}. Under K<0 the lambda=0 endpoint yields the "
                f"HIGHER PV and the lambda=lambda_max endpoint the lower one. Computing the "
                f"midpoint here would silently write a setpoint the controller can never "
                f"reach. Check the calibration measurements and the plant sign."
            )

        target = (pv_lo + pv_hi) / 2.0
        declared = payload.get("target")
        if declared is not None:
            declared_f = _check_finite("target", declared)
            if abs(declared_f - target) > 1e-9 * max(1.0, abs(target)):
                raise SetpointResolutionError(
                    f"calibrated payload target={declared_f} disagrees with the midpoint of its "
                    f"own endpoints ((pv_lo + pv_hi)/2 = {target}). Refusing to guess which one "
                    f"the operator meant."
                )
        return ResolvedSetpoint(
            kind="calibrated",
            value=target,
            provenance={"pv_lo": pv_lo, "pv_hi": pv_hi, "midpoint": target},
        )

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return (
            f"Setpoint(kind={self._kind!r}, value={self._value!r}, alpha={self._alpha!r}, "
            f"lo={self._lo!r}, hi={self._hi!r}, resolved={self.is_resolved})"
        )


def coerce_resolved(sp: Setpoint | ResolvedSetpoint) -> ResolvedSetpoint:
    """Accept either form at a node boundary; resolve reference-free declarations.

    A ``relative`` setpoint has no reference here by construction, so it must be
    resolved by the runtime before it reaches a node — we refuse rather than
    inventing a reference.
    """
    if isinstance(sp, ResolvedSetpoint):
        return sp
    if not isinstance(sp, Setpoint):
        raise TypeError(f"expected Setpoint or ResolvedSetpoint, got {type(sp).__name__}")
    if sp.is_resolved:
        return sp.resolved
    if sp.needs_reference:
        raise SetpointResolutionError(
            "a relative setpoint must be resolved by the runtime against its reference "
            "before being handed to a controller node: sp.resolve(reference=...)"
        )
    return sp.resolve()
