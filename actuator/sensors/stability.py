"""Grad-norm EMA z-score and NaN/Inf predicates — guardrail inputs.

The algorithm is reimplemented from the published description in:

    Abhay Kumar, Louis Owen, Nilabhra Roy Chowdhury, Fabian Güra.
    *"ZClip: Adaptive Spike Mitigation for LLM Pre-Training."*
    arXiv:2504.02507, April 2025. Preprint; no venue.

The published algorithm is reimplemented as an Actuator sensor and actuator
interface, not imported as a ZClip package dependency. **No ZClip source code was
consulted, copied, or vendored.** The algorithm description in the paper is the
technical source.

**Sensor, not actuator.** Actuator splits ZClip into a sensor and an actuator.
This module is the sensor half: it computes the z-score and the *recommended*
clip bound, and folds that bound into its own statistics. It never touches a
gradient — ``base.Sensor`` is "pure with respect to the plant: a sensor never
writes". Applying the bound is the actuator's job, in its own phase.

**Per-step order (the paper's Algorithm 1, its practical form).** Note this
differs from a literal reading of the paper's section 2.3.1 equation block, which
as printed scores ``g_t`` against statistics that already include ``g_t``. The
Algorithm-1 order is the self-consistent one and is what is implemented, because
section 2.3.4 folds the *clipped* value into the statistics — which is only
possible if the spike decision precedes the update. *This ordering is an inference from the
paper's own internal consistency, not a sentence quoted from it.*

1. observe the global grad norm ``g`` (one scalar for the whole model);
2. ``z = (g - mean) / (sqrt(variance) + eps)`` against the **stale** statistics;
3. spike iff ``z > z_threshold`` (**strict, one-sided** — a small norm is not a
   spike). On a spike ``g* = mean + zeta * sqrt(variance)`` with ``zeta`` per
   :class:`ClipMode`; otherwise ``g* = g``. **No ``eps`` in the clip target**;
   ``eps`` exists only to keep step 2 from dividing by zero;
4. the actuator clips to ``g*`` and the optimizer steps;
5. ``mean <- history_weight * mean + alpha_new * g*``;
6. ``variance <- history_weight * variance + alpha_new * (g* - mean_new) ** 2``,
   using the **new** mean.

Statistics are updated with the **clipped** value on spike steps and the raw
value otherwise, and are **never skipped** — the sensor senses the
post-actuation plant, where it matters. Updating with the raw norm would let a
single spike poison the very mean it is meant to be detected against.

**The alpha convention — a genuine footgun, defused by naming.**
The paper writes ``mu_t = alpha * mu_{t-1} + (1 - alpha) * g_t``: **alpha weights
history**, default ``0.97``. Actuator's EMA convention,
``smoothed = (1 - alpha) * old + alpha * new_observation``, puts alpha on the
**new sample**. Same symbol, inverted meaning: writing ``0.97`` into that form
yields an almost unsmoothed tracker, the opposite of the paper's intent. This
module keeps that algebraic form (it matches ``actuator/core/pi.py``) and renames
the parameter :attr:`GradNormTrackerConfig.alpha_new` so the two can
never be silently swapped. ``alpha_new = 0.03`` **is** the paper's ``alpha = 0.97``.

**Default provenance, labelled.** ``alpha`` 0.97 and ``z_threshold`` 2.5 are the
paper's stated defaults. ``warmup_steps = 25`` is **partially verified**: the
paper gives it only as an "e.g." and never sweeps it. ``eps = 1e-6`` is from the
algorithm listing. ``variance = sigma**2`` at the warm-up handoff is an
**inference** — the paper seeds ``sigma`` while the EMA recursion carries a
variance, and the bridging identity is never written down. There is **no bias
correction** anywhere; warm-start seeding replaces it.

**NaN/Inf is ours, not the paper's.** The paper is silent on non-finite gradient
norms. The behaviour here — a non-finite reading **resets the consecutive-strike
counter but never clears a latch** (you cannot judge over-threshold on NaN), and
never corrupts the statistics — is the rule
:class:`~actuator.core.guardrail.ConsecutiveOver` follows. Consecutive-strike
escalation uses ``halt_consecutive = 5``. Attribute none of this to the paper.

**The zero-variance guard — an Actuator extension, NOT part of the algorithm.**
**arXiv:2504.02507 does not address sigma = 0.** The paper's procedure has a
degenerate branch: if the warm-up window happens to be perfectly flat, the seeded
variance is exactly zero, ``z = (g - mean) / eps`` is enormous for *any*
subsequent deviation, every step is therefore classified as a spike and clipped
all the way back to the mean, and the mean can never move again. The detector
looks alive — it reports a z-score, it fires, it records clips — while having
silently stopped measuring anything. That is a controller that has stopped
controlling with every record still reading healthy, which is the exact failure
class this project exists to catch, so it is guarded at the boundary rather than
left for a downstream consumer to notice.

The guard: after warm-up, the tracker **does not arm** while the standard
deviation is below :attr:`GradNormTrackerConfig.min_std`. It keeps folding
observations into its statistics (so genuine dispersion can appear), performs no
clipping, and reports a wiring diagnostic. It arms as soon as real variance is
observed. The default floor is ``eps``, which is not arbitrary: below ``eps`` the
z-score's denominator is dominated by the epsilon rather than by dispersion, so
``z`` has stopped being a measure of anything. Set ``min_std=0.0`` to disable the
guard and get the paper's raw behaviour.

**Arming is one-way, and that is a deliberate limit rather than an oversight.**
Once :attr:`GradNormTracker.armed` is set it is never cleared. A stream that
arms during a lively warm-up and *then* goes flat — a replayed feed, a frozen
model, a sensor stuck on one value — is therefore scored against a collapsing
denominator: every deviation reads as an enormous ``z``, each step clips back to
the mean, and after ``halt_consecutive`` strikes the latch sets on five
genuine-looking phantom spikes. A symmetric disarm is **not** obviously right (it
would let a genuinely calm plant silently switch the guard off), so the
behaviour stands and is stated here instead.

**Why :class:`NonFiniteSensor` reads gradients and not a logged loss.**
``transformers`` sets ``logging_nan_inf_filter=True`` by default, which replaces
a NaN/Inf loss with the running average *before it is ever logged*. A NaN sensor
that reads a logged scalar is therefore structurally blind — it cannot observe
the event it exists to catch. This sensor reads the **gradient domain**
(parameters' ``.grad``) or a **directly passed** loss tensor, never a logged one.

**One walk over the gradients, one device->host synchronization.**
:func:`walk_gradients` is the single pass both gradient-domain sensors share. It
exists because the alternative — a per-tensor ``torch.isfinite(g).all()`` in a
Python ``if`` plus a per-tensor ``float(g.norm() ** 2)``, followed by
:class:`NonFiniteSensor` walking every parameter *again* — synchronizes device and
host three times per gradient tensor on every optimizer step, so its cost grows
with the model. Here the reduction is built on device with
``torch._foreach_norm`` and crosses to the host exactly once, so the sync cost is
**O(1) in the number of tensors**.

The same pass avoids two correctness defects of a split walk:

* a walk that **skips** a non-finite tensor while accumulating reports a *finite
  partial norm over the surviving parameters* — a plausible number at the exact
  moment the run is diverging, which leaves the tracker's non-finite branch
  unreachable. The 2-norm of a tensor containing any NaN/±Inf is itself
  non-finite and non-negative terms cannot cancel, so ``isfinite(total)`` here
  *is* the finiteness predicate: one fact, one derivation, both consumers.
* a model where **nothing** carries a gradient would report ``0.0`` — a healthy
  tiny gradient — forever, silently. Here that is :attr:`GradWalk.unmeasurable`,
  and the value is ``nan`` with a cause, per this package's never-``0.0`` rule.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch

from actuator.sensors.base import Measurement

__all__ = [
    "ClipMode",
    "GradNormContext",
    "GradNormSensor",
    "GradNormTracker",
    "GradNormTrackerConfig",
    "GradWalk",
    "NonFiniteContext",
    "NonFiniteSensor",
    "Seeding",
    "ZClipResult",
    "is_non_finite",
    "walk_gradients",
]


def is_non_finite(tensor: torch.Tensor) -> bool:
    """Does this tensor contain any NaN or +/-Inf?

    A Python ``bool``, not a tensor: this is a *predicate* consumed by guardrail
    logic in ``actuator/core``, which is stdlib-only and must never receive a
    torch object.
    """
    return bool((~torch.isfinite(tensor)).any().item())


NO_GRADIENTS_CAUSE = (
    "no parameter carried a gradient at this control point, so the global norm and "
    "the finiteness predicate are both undefined. Reported as non-finite rather than "
    "0.0, which reads as a healthy tiny gradient and would do so forever. Usual "
    "causes: a frozen backbone whose trainable head lives on another module, a PEFT "
    "wrapper the walk was not pointed at, or DeepSpeed ZeRO-2/3, where gradients live "
    "in the engine's flat buffers and never appear on param.grad"
)


@dataclass(frozen=True)
class GradWalk:
    """One pass over the gradients: the global L2 norm **and** the finiteness fact.

    Both numbers come from the same reduction, so they can never disagree, and
    they cross from device to host together — see the module docstring for why.
    """

    grad_norm: float
    """The global 2-norm over every gradient tensor, exactly as
    ``torch.nn.utils.clip_grad_norm_`` computes it (norm-of-per-tensor-norms).
    ``nan`` when any gradient is non-finite, and ``nan`` — never ``0.0`` — when
    there was nothing to measure."""

    non_finite: bool
    """True when any gradient held a NaN or ±Inf, **or** when nothing could be
    measured at all (:attr:`unmeasurable`)."""

    n_tensors: int
    """Gradient tensors seen. ``0`` is the wiring diagnostic, not a quiet zero."""

    n_non_finite: int
    """How many of them were non-finite. Rides the same single sync."""

    unmeasurable: bool = False
    """No tensor carried a gradient. :data:`NO_GRADIENTS_CAUSE` says what that means."""

    @property
    def cause(self) -> str:
        if self.unmeasurable:
            return NO_GRADIENTS_CAUSE
        if self.non_finite and self.n_non_finite == 0:
            # Every per-tensor norm was finite and the *reduction* was not: the
            # sum of squares overflowed fp32. A real event on a large model with a
            # genuinely huge gradient, and "0 of N tensors are non-finite" would
            # read as a contradiction rather than as the diagnosis it is.
            return (
                f"all {self.n_tensors} gradient tensors are individually finite, "
                f"but their combined 2-norm is not: the reduction overflowed. This "
                f"is what torch.nn.utils.clip_grad_norm_ would also have computed, "
                f"so the run is diverging in magnitude rather than in a single "
                f"tensor. Reported as non-finite, never as a partial norm"
            )
        if self.non_finite:
            return (
                f"{self.n_non_finite} of {self.n_tensors} gradient tensors are "
                f"non-finite; the global norm is reported as nan rather than as a "
                f"partial norm over the survivors"
            )
        return ""


def walk_gradients(
    parameters: Iterable[torch.nn.Parameter] | None = None,
    *,
    grads: Sequence[torch.Tensor] | None = None,
) -> GradWalk:
    """Global grad norm + finiteness in **one** pass and **one** host sync.

    ``parameters`` are read through ``.grad`` (``None`` gradients are not tensors
    and are counted by their absence, not skipped silently — see
    :attr:`GradWalk.n_tensors`); ``grads`` are used directly. Both may be given.

    The reduction mirrors ``torch.nn.utils.clip_grad_norm_``: a per-tensor 2-norm
    via ``torch._foreach_norm`` and then the 2-norm of those, so the number this
    returns is the number HF's clip would have bounded. Everything up to the final
    ``tolist()`` stays on the device. Sharded gradients (FSDP2's DTensors) give sharded
    norms, which are gathered into the global per-tensor norms first, so every rank reads
    the one-process value to float32 rounding.
    """
    collected: list[torch.Tensor] = []
    if parameters is not None:
        collected.extend(p.grad for p in parameters if p.grad is not None)
    if grads is not None:
        collected.extend(grads)

    if not collected:
        return GradWalk(
            grad_norm=float("nan"),
            non_finite=True,
            n_tensors=0,
            n_non_finite=0,
            unmeasurable=True,
        )

    per_tensor = torch._foreach_norm(collected, 2.0)
    stacked = torch.stack([n.detach().to(torch.float32) for n in per_tensor])
    if torch.distributed.is_available():
        from torch.distributed.tensor import DTensor

        if isinstance(stacked, DTensor):
            # torch's own total norm stays a DTensor over sharded gradients
            # (nn/utils/clip_grad.py:105); accelerate's FSDP2 clip documentation points to
            # torchtitan's FSDP docs (accelerator.py:2981), and torchtitan's clip_grad_norm_
            # reads the norm through full_tensor() (read at main, unpinned). A collective:
            # every rank walks here, at on_pre_optimizer_step, and reads the same global
            # norms and verdict.
            stacked = stacked.full_tensor()
    total = torch.linalg.vector_norm(stacked, 2.0)
    n_bad = (~torch.isfinite(stacked)).sum().to(torch.float32)
    # The one and only device -> host crossing. Packing the two scalars into a
    # single tensor is what keeps the sync count independent of tensor count.
    norm_value, bad_value = torch.stack([total, n_bad]).tolist()

    non_finite = not math.isfinite(norm_value)
    return GradWalk(
        # Never a finite partial norm: if anything was non-finite the honest global
        # norm is non-finite, and +/-inf is normalised to nan so a recorded value
        # can never be mistaken for a very large real gradient.
        grad_norm=float("nan") if non_finite else float(norm_value),
        non_finite=non_finite,
        n_tensors=len(collected),
        n_non_finite=int(bad_value),
    )


class ClipMode(str, Enum):
    """How far to clip once a spike is detected. ``zeta`` is the target z-score."""

    RECIPROCAL = "reciprocal"
    """``zeta = z_threshold**2 / z`` — the paper's default. Shrinks as ``z`` grows,
    so a worse spike is cut harder."""

    MAX = "max"
    """``zeta = z_threshold``. Continuous at the threshold."""

    MEAN = "mean"
    """``zeta = 0``: clip all the way back to the running mean. Discontinuous."""


class Seeding(str, Enum):
    """How the statistics are initialized."""

    WARMUP = "warmup"
    """Collect ``warmup_steps`` raw norms with **no clipping**, then seed the mean
    and the variance from them using the **population** normalizer ``1/N``. The
    paper's procedure and the default."""

    FIRST_SAMPLE = "first_sample"
    """Seed the mean from the first observation (guarded by an ``initialized``
    flag). Offered because it is the house convention. Clipping still waits for a
    second observation, since a z-score is undefined while the variance is exactly
    zero."""


@dataclass(frozen=True)
class GradNormTrackerConfig:
    """Tuning surface. Every default carries its provenance in the module docstring."""

    alpha_new: float = 0.03
    """Weight on the **new** sample (Actuator's algebraic convention).
    ``0.03`` is the paper's ``alpha = 0.97`` on history. VERIFIED (swept)."""

    z_threshold: float = 2.5
    """Spike fires when ``z > z_threshold``, strictly. VERIFIED (swept)."""

    warmup_steps: int = 25
    """PARTIALLY VERIFIED — the paper states this only as an "e.g." and never sweeps it."""

    eps: float = 1e-6
    """Guards the z-score denominator only; never enters the clip target."""

    mode: ClipMode = ClipMode.RECIPROCAL
    seeding: Seeding = Seeding.WARMUP

    halt_consecutive: int = 5
    """Consecutive spikes before the latch sets."""

    min_std: float | None = None
    """Standard-deviation floor below which the tracker refuses to arm.

    **Actuator extension; arXiv:2504.02507 does not address sigma = 0.** ``None``
    resolves to :attr:`eps`, below which the z-score's denominator is dominated by
    the epsilon rather than by dispersion. ``0.0`` disables the guard and restores
    the paper's raw (degenerate) behaviour.
    """

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha_new <= 1.0:
            raise ValueError(f"alpha_new must be in (0, 1], got {self.alpha_new}")
        if self.z_threshold <= 0:
            raise ValueError(f"z_threshold must be > 0, got {self.z_threshold}")
        if self.warmup_steps < 1:
            raise ValueError(f"warmup_steps must be >= 1, got {self.warmup_steps}")
        if self.eps <= 0:
            raise ValueError(f"eps must be > 0, got {self.eps}")
        if self.halt_consecutive < 1:
            raise ValueError(f"halt_consecutive must be >= 1, got {self.halt_consecutive}")
        if self.min_std is not None and self.min_std < 0:
            raise ValueError(f"min_std must be >= 0 or None, got {self.min_std}")

    @property
    def history_weight(self) -> float:
        """``1 - alpha_new`` — the paper's ``alpha``. Exposed so the mapping is testable."""
        return 1.0 - self.alpha_new

    @property
    def resolved_min_std(self) -> float:
        """The effective floor: :attr:`min_std`, or :attr:`eps` when unset."""
        return self.eps if self.min_std is None else self.min_std


@dataclass(frozen=True)
class ZClipResult:
    """One step's verdict.

    ``z`` is ``nan`` during warm-up, on a non-finite input, and while the tracker
    is unarmed — in every case because it is genuinely undefined, never as a
    stand-in for a value that could not be computed.
    """

    grad_norm: float
    clipped_norm: float
    z: float
    fired: bool
    in_warmup: bool
    non_finite: bool
    armed: bool = False
    degenerate_variance: bool = False
    """Set while the zero-variance guard is withholding arming. Actuator extension."""


class GradNormTracker:
    """EMA of the gradient-norm mean and variance, with z-score spike detection.

    Stateful, and **checkpointed with the plant**. Holds no torch tensors, so
    :meth:`state_dict` is JSON by construction; the TRL adapter writes it into
    ``trainer_state.json`` beside the kernel's own state
    (``actuator.adapters.trl.callback.ActuatorCallback.state``) and reloads it on
    resume. That wiring is the point, not a nicety: veRL's adaptive KL coefficient
    silently resets on resume (TRL ≥ 1.8.0 does checkpoint its GRPO entropy
    coefficient), and a tracker whose state is not carried reproduces exactly that
    failure, disarming the spike guard for a full warm-up window after every
    resume. A host that carries this object must carry its state too, or say it
    does not.
    """

    def __init__(self, config: GradNormTrackerConfig | None = None) -> None:
        self.config = config or GradNormTrackerConfig()
        self.mean: float = 0.0
        self.variance: float = 0.0
        self.initialized: bool = False
        self.armed: bool = False
        """Seeded *and* holding enough dispersion for a z-score to mean anything."""

        self.latched: bool = False
        self.consecutive_strikes: int = 0
        self._warmup: list[float] = []
        self._seen: int = 0

    # -- the step ----------------------------------------------------------

    def update(self, grad_norm: float | torch.Tensor) -> ZClipResult:
        """Observe one global gradient norm and return the verdict.

        Never writes to the plant. On a non-finite input the statistics are left
        untouched, the strike counter resets, and the latch is preserved.
        """
        raw = float(grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm)

        if not math.isfinite(raw):
            # Resetting is not forgiveness: the latch is what remembers, and only
            # reset_latch() clears it.
            self.consecutive_strikes = 0
            return ZClipResult(
                grad_norm=raw,
                clipped_norm=raw,
                z=float("nan"),
                fired=False,
                in_warmup=not self.initialized,
                non_finite=True,
                armed=self.armed,
            )

        self._seen += 1

        if not self.initialized:
            self._seed(raw)
            return ZClipResult(
                grad_norm=raw,
                clipped_norm=raw,
                z=float("nan"),
                fired=False,
                in_warmup=True,
                non_finite=False,
                armed=False,
            )

        if not self.armed:
            # Actuator extension; the paper does not address sigma = 0. Keep
            # learning so real dispersion can appear, but clip nothing until a
            # z-score would mean something.
            if math.sqrt(self.variance) >= self.config.resolved_min_std:
                self.armed = True
            else:
                self._absorb(raw)
                return ZClipResult(
                    grad_norm=raw,
                    clipped_norm=raw,
                    z=float("nan"),
                    fired=False,
                    in_warmup=False,
                    non_finite=False,
                    armed=False,
                    degenerate_variance=True,
                )

        std = math.sqrt(self.variance)
        z = (raw - self.mean) / (std + self.config.eps)
        fired = z > self.config.z_threshold

        clipped = raw
        if fired:
            zeta = self._zeta(z)
            clipped = self.mean + zeta * std  # no eps here, by design

        self._absorb(clipped)

        if fired:
            self.consecutive_strikes += 1
            if self.consecutive_strikes >= self.config.halt_consecutive:
                self.latched = True
        else:
            self.consecutive_strikes = 0

        return ZClipResult(
            grad_norm=raw,
            clipped_norm=clipped,
            z=z,
            fired=fired,
            in_warmup=False,
            non_finite=False,
            armed=True,
        )

    def reset_latch(self) -> None:
        """Clear the latch. The *only* thing that may — see the module docstring."""
        self.latched = False

    # -- internals ---------------------------------------------------------

    def _seed(self, raw: float) -> None:
        """Warm-up collection. Only ever called while ``initialized`` is False."""
        if self.config.seeding is Seeding.WARMUP:
            self._warmup.append(raw)
            if len(self._warmup) >= self.config.warmup_steps:
                n = len(self._warmup)
                mean = sum(self._warmup) / n
                # Population normalizer 1/N, not the sample 1/(N-1).
                self.mean = mean
                self.variance = sum((v - mean) ** 2 for v in self._warmup) / n
                self.initialized = True
            return

        # FIRST_SAMPLE: mean from the first observation, zero variance. The
        # arming gate then withholds clipping until dispersion actually appears,
        # which is what a z-score needs and what a cold start does not supply.
        self.mean = raw
        self.variance = 0.0
        self.initialized = True

    def _absorb(self, value: float) -> None:
        """EMA in Actuator's algebraic form; variance uses the **new** mean."""
        a = self.config.alpha_new
        self.mean = (1.0 - a) * self.mean + a * value
        self.variance = (1.0 - a) * self.variance + a * (value - self.mean) ** 2

    def _zeta(self, z: float) -> float:
        mode = self.config.mode
        if mode is ClipMode.RECIPROCAL:
            return (self.config.z_threshold**2) / z
        if mode is ClipMode.MAX:
            return self.config.z_threshold
        return 0.0

    # -- persistence -------------------------------------------------------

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
class GradNormContext:
    """What :class:`GradNormSensor` reads: one global gradient norm."""

    grad_norm: float | torch.Tensor


@dataclass
class GradNormSensor:
    """The grad-norm z-score, as a :class:`~actuator.sensors.base.Sensor`.

    The measured value is ``z``. A non-finite input is reported as a non-finite
    ``Measurement``; it is never substituted with ``0.0``, which would read as
    "perfectly average gradient" at the exact moment the run is diverging.
    """

    tracker: GradNormTracker = field(default_factory=GradNormTracker)
    name: str = "stability.grad_norm_z"
    reduce: str = "max"
    """``max`` across ranks: a spike on one rank is a spike for the run."""

    meta_extra: Mapping[str, Any] = field(default_factory=dict)

    def measure(self, ctx: GradNormContext, step: int) -> Measurement:
        result = self.tracker.update(ctx.grad_norm)
        meta: dict[str, Any] = {
            "grad_norm": result.grad_norm,
            "clipped_norm": result.clipped_norm,
            "fired": result.fired,
            "in_warmup": result.in_warmup,
            "mean": self.tracker.mean,
            "variance": self.tracker.variance,
            "consecutive_strikes": self.tracker.consecutive_strikes,
            "latched": self.tracker.latched,
            "armed": result.armed,
            **dict(self.meta_extra),
        }
        value = result.z
        if result.non_finite:
            meta["non_finite"] = True
            meta["cause"] = "non-finite gradient norm; statistics and latch preserved"
            value = float("nan")
        elif result.degenerate_variance:
            # Wiring diagnostic, same shape as the non-finite path: a real
            # reading is impossible, so we say so rather than emit a number.
            meta["degenerate_variance"] = True
            meta["diagnostic"] = (
                "observed gradient-norm variance is below min_std, so a z-score is "
                "undefined; arming deferred until real dispersion appears. Usually a "
                "wiring problem (a constant or replayed grad norm), not a quiet plant. "
                "Actuator extension; arXiv:2504.02507 does not address sigma = 0"
            )
            value = float("nan")
        return Measurement(
            name=self.name,
            value=value,
            as_of_step=int(step),
            reduce=self.reduce,
            meta=meta,
        )


@dataclass(frozen=True)
class NonFiniteContext:
    """What :class:`NonFiniteSensor` reads.

    Supply ``parameters`` (their ``.grad`` is inspected) and/or a ``loss`` tensor
    handed over **directly**. Never a logged scalar — see the module docstring on
    ``logging_nan_inf_filter``.
    """

    parameters: Iterable[torch.nn.Parameter] | None = None
    loss: torch.Tensor | None = None
    grads: Sequence[torch.Tensor] | None = None

    walk: GradWalk | None = None
    """An already-computed :func:`walk_gradients` result.

    Pass it when something upstream has *just* walked the same gradients — the
    TRL adapter does, at ``on_pre_optimizer_step``, so the grad-norm and the
    finiteness sensors share one pass instead of taking two. When absent this
    sensor walks them itself, still in one pass. This field is the reason a
    control point costs O(1) syncs rather than O(tensors).
    """


@dataclass
class NonFiniteSensor:
    """A 0/1 predicate: did anything non-finite appear this step?

    **On the value 0.0.** Elsewhere in this package returning ``0.0`` for a value
    that could not be computed is forbidden. Here ``0.0`` is not a substitution —
    it is the predicate's genuine "clean" reading, and ``1.0`` is "non-finite
    detected". ``meta["non_finite"]`` carries the same fact as a bool.

    **The one case where the predicate is not computable** is a gradient domain
    with nothing in it (:attr:`GradWalk.unmeasurable`). That reads ``nan``, not
    ``0.0``: "I looked and everything was fine" and "there was nothing to look
    at" are different facts, and a frozen backbone, a PEFT wrapper or DeepSpeed
    ZeRO would otherwise report a clean run forever.
    """

    name: str = "stability.non_finite"
    reduce: str = "max"
    meta_extra: Mapping[str, Any] = field(default_factory=dict)

    def measure(self, ctx: NonFiniteContext, step: int) -> Measurement:
        if (
            ctx.walk is None
            and ctx.parameters is None
            and ctx.loss is None
            and ctx.grads is None
        ):
            raise ValueError(
                "NonFiniteContext needs parameters=, grads=, loss= or walk=; this "
                "sensor reads the gradient domain or a directly-passed loss, never a "
                "logged scalar (transformers' logging_nan_inf_filter would have "
                "replaced it)"
            )

        walk = ctx.walk
        if walk is None and (ctx.parameters is not None or ctx.grads is not None):
            walk = walk_gradients(ctx.parameters, grads=ctx.grads)

        loss_bad = ctx.loss is not None and is_non_finite(ctx.loss)
        grads_bad = walk is not None and walk.non_finite and not walk.unmeasurable
        detected = grads_bad or loss_bad

        meta: dict[str, Any] = {
            "non_finite": detected,
            "n_grads_checked": 0 if walk is None else walk.n_tensors,
            "n_non_finite_grads": 0 if walk is None else walk.n_non_finite,
            "loss_non_finite": bool(loss_bad),
            "domain": "gradient",
            **dict(self.meta_extra),
        }
        value = 1.0 if detected else 0.0
        if walk is not None and walk.unmeasurable and ctx.loss is None:
            # Not a substitution and not a clean bill of health: a wiring
            # diagnostic, in the same shape GradNormSensor uses for sigma = 0.
            meta["unmeasurable"] = True
            meta["cause"] = walk.cause
            value = float("nan")
        return Measurement(
            name=self.name,
            value=value,
            as_of_step=int(step),
            reduce=self.reduce,
            meta=meta,
        )
