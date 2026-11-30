"""Envelope deviation — how far a signal has left the band it was supposed to stay in.

This module measures how far a signal sits outside a nominal band, such as a pre-run
predicted reward/loss trajectory, and feeds the ``envelope_breach`` guardrail preset
(:mod:`actuator.recipes.presets`): a sufficiently surprising measurement voids the
plan — a prediction-error breach beyond the certified envelope trips
``envelope_breach`` rather than being absorbed silently into the next update.

An envelope is
a nominal band ``[lo, hi]`` for a declared signal at a point in the run, plus one
number saying how far outside it the plant is. Where the band *comes from* is
explicit:

* **configured** — an operator states the band.
* **calibrated** — the band is measured from a baseline run (the
  ``SETPOINT_CAL`` step), by handing the measured bounds in.
* **predicted** — :class:`ScaleLawPrior` evaluates the scale-law equation of
  arXiv 2607.16097 from an explicitly fitted coefficient set and an explicitly
  declared band half-width.  It has no fitted defaults and does not infer coefficients from a
  model name.  The paper relates outcome to reinforcement compute; it does not
  identify the response of an Actuator knob, so the RLS initialization is a
  separate, explicit plant claim in :mod:`actuator.core.ident`.

**The normalization is fixed on purpose.** :meth:`EnvelopeBand.deviation` returns
the excursion in **band half-widths**, so ``0`` is anywhere inside the band
(including its edges), ``1`` is one half-width outside, and ``2`` is two
half-widths outside. One definition,
declared once, because the alternative is every recipe inventing its own
normalizer and no two ``envelope_breach`` thresholds meaning the same thing.

Stdlib only: this is arithmetic, and a guardrail preset that needed torch to be
*described* would be untestable without a GPU stack.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

__all__ = [
    "EnvelopeBand",
    "ScaleLawCoefficients",
    "ScaleLawPrior",
    "band_deviation",
]


def _finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


@dataclass(frozen=True)
class ScaleLawCoefficients:
    """One externally fitted instance of arXiv 2607.16097's equation.

    ``f(L) = alpha_f + beta_f * exp(-gamma_f * L)`` and
    ``g(N,T) = alpha_g + beta_g*log10(T) + gamma_g*log10(N)``.  These six
    numbers are evidence inputs, never library defaults.
    """

    alpha_f: float
    beta_f: float
    gamma_f: float
    alpha_g: float
    beta_g: float
    gamma_g: float

    def __post_init__(self) -> None:
        for name in (
            "alpha_f",
            "beta_f",
            "gamma_f",
            "alpha_g",
            "beta_g",
            "gamma_g",
        ):
            _finite(name, getattr(self, name))
        if self.gamma_f <= 0.0:
            raise ValueError(f"gamma_f must be positive, got {self.gamma_f}")


@dataclass(frozen=True)
class ScaleLawPrior:
    """A pre-run predicted trajectory with explicit fit and uncertainty inputs.

    The prediction is
    ``f(L_pt) + g(N,T) * (log10(C_RL) - log10(C_ref))``.  ``band_half_width``
    is required because the cited equation provides a centerline, not a generic
    confidence band for an arbitrary training plant.
    """

    coefficients: ScaleLawCoefficients
    pretraining_loss: float
    parameter_count: int
    pretraining_tokens: int
    reference_compute: float
    band_half_width: float
    source: str

    def __post_init__(self) -> None:
        if not isinstance(self.coefficients, ScaleLawCoefficients):
            raise TypeError("coefficients must be ScaleLawCoefficients")
        _finite("pretraining_loss", self.pretraining_loss)
        if isinstance(self.parameter_count, bool) or self.parameter_count <= 0:
            raise ValueError("parameter_count must be a positive integer")
        if isinstance(self.pretraining_tokens, bool) or self.pretraining_tokens <= 0:
            raise ValueError("pretraining_tokens must be a positive integer")
        if _finite("reference_compute", self.reference_compute) <= 0.0:
            raise ValueError("reference_compute must be positive")
        if _finite("band_half_width", self.band_half_width) <= 0.0:
            raise ValueError("band_half_width must be positive")
        if not self.source.strip():
            raise ValueError("a scale-law prior must name its fitted source")

    def expected(self, reinforcement_compute: float) -> float:
        compute = _finite("reinforcement_compute", reinforcement_compute)
        if compute <= 0.0:
            raise ValueError("reinforcement_compute must be positive")
        c = self.coefficients
        center = c.alpha_f + c.beta_f * math.exp(
            -c.gamma_f * float(self.pretraining_loss)
        )
        slope = (
            c.alpha_g
            + c.beta_g * math.log10(self.pretraining_tokens)
            + c.gamma_g * math.log10(self.parameter_count)
        )
        return center + slope * (
            math.log10(compute) - math.log10(self.reference_compute)
        )

    def band(self, reinforcement_compute: float) -> EnvelopeBand:
        center = self.expected(reinforcement_compute)
        width = float(self.band_half_width)
        return EnvelopeBand(
            lo=center - width,
            hi=center + width,
            source=(
                f"predicted scale-law trajectory from {self.source}; "
                f"C_RL={float(reinforcement_compute):g}"
            ),
        )


def band_deviation(value: float, lo: float, hi: float) -> float:
    """Excursion outside ``[lo, hi]``, in half-widths of the band.

    ``0.0`` inside, edges included; ``1.0`` one half-width outside, and so on; a
    zero-width band gives ``inf`` for any value off it (below). A
    non-finite ``value`` gives ``nan`` — never ``0.0``, which would read as
    "comfortably inside the envelope" at the moment the plant stopped producing
    numbers.
    """
    if hi < lo:
        raise ValueError(f"an envelope band needs lo <= hi, got lo={lo}, hi={hi}")
    if not math.isfinite(value):
        return float("nan")
    if lo <= value <= hi:
        return 0.0
    half_width = (hi - lo) / 2.0
    excursion = (value - hi) if value > hi else (lo - value)
    if half_width <= 0.0:
        # A zero-width band is a *setpoint*, not an envelope: any deviation is
        # infinitely many half-widths out. Reported as inf rather than as a
        # ZeroDivisionError, so a mis-specified recipe breaches loudly instead of
        # crashing inside a control point.
        return float("inf")
    return excursion / half_width


@dataclass(frozen=True)
class EnvelopeBand:
    """A nominal band for one signal, and where the band came from.

    :attr:`source` is required and free-form because it is the only thing that
    makes a band auditable: ``"configured by operator"`` and ``"calibrated on
    baseline run r-17"`` and ``"scale-law prior"`` are three different claims, and
    the receipt should not have to guess which one a number is.
    """

    lo: float
    hi: float
    source: str

    def __post_init__(self) -> None:
        if not (math.isfinite(self.lo) and math.isfinite(self.hi)):
            raise ValueError(f"envelope bounds must be finite, got [{self.lo}, {self.hi}]")
        if self.hi < self.lo:
            raise ValueError(f"an envelope band needs lo <= hi, got [{self.lo}, {self.hi}]")
        if not self.source:
            raise ValueError(
                "an envelope band must name its source ('configured', 'calibrated on "
                "<run>', ...). A band with no provenance is a number a guardrail "
                "would act on and nobody could check."
            )

    def deviation(self, value: float) -> float:
        """This band's excursion metric — see :func:`band_deviation`."""
        return band_deviation(value, self.lo, self.hi)

    def reading(self, observe: Callable[[], float]) -> Callable[..., float]:
        """A host-signal closure for ``attach(signals={...})``.

        ``observe`` returns the raw signal; the closure returns its deviation, so
        the guardrail's threshold is stated in half-widths and never in the raw
        signal's units.
        """

        def fn(_host: object, _step: int) -> float:
            return self.deviation(float(observe()))

        return fn

    def as_dict(self) -> dict[str, float | str]:
        return {"lo": self.lo, "hi": self.hi, "source": self.source}
