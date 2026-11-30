"""Sensor qualification — the gate that decides what may steer.

Sensor qualification is a gate, not a hope: before a signal may drive an active
controller, the correlation gate must pass, or the controller is capped at
``guard`` mode. The reason is the thermostat in the kitchen while the bedroom is
on fire: a controller steering on a sensor that tracks nothing regulates the wrong
quantity, so the product enforces the check rather than documenting it.

Two choices define the gate itself:

1. **Thresholds.** ``|rho| >= 0.7`` **and** ``p <= 0.05`` on at least ``n >= 10``
   pairs (``DEFAULT_MIN_ABS_RHO``, ``DEFAULT_MAX_P``, ``DEFAULT_MIN_N``). The ``p``
   criterion is not optional: a sensor at ``|rho| = 0.95, p = 0.2`` fails.
2. **No scipy.** One function does not justify a scipy dependency, so the midrank
   correlation and the Student-t tail are implemented here against the stdlib.
   Numeric parity with ``scipy.stats.spearmanr`` is pinned by a frozen reference
   table in ``tests/sensors/test_qualify.py`` (1e-6 on rho, 1e-4 on p).

**This module lives in ``actuator/contract`` and that is load-bearing.** The guard
cap in :mod:`actuator.contract.host` is decided in the contract, and the contract
may not import a sensor — ``tests/test_import_purity.py``: *"the dependency arrow
points outward, never back."* A gate living with the sensors could not be enforced
where the cap is decided, and each host would have to validate at its own attach
seam or not at all: a host that skipped it would let a fabricated qualification
through ``build()`` to an ACTIVE controller with an empty ``capped`` field.

Qualification is a **contract** concept, not a sensor one — the rule is about what
may authorize steering, and that authority is the contract's to grant — so
:func:`validate_declared_qualification` is called from
:func:`actuator.contract.host.preflight`, for every host, at exactly the point where
the cap is decided. ``actuator.sensors.qualify`` re-exports this module unchanged.

**Stdlib-only**, which is what lets it live here at all: the contract is the one
import surface a host sees and it must stay installable without a trainer stack.

**Two rules about what the gate is computed on:**

1. **The gate correlates innovations (first differences), not levels.** Training
   trajectories are monotone-drifting and serially dependent, so ANY two
   co-drifting series produce ``|rho| -> 1`` on levels, and the t-test's p assumes
   i.i.d. pairs it does not have — a levels gate passes most easily in exactly
   the dangerous case (two monotone series with no causal tracking: the
   thermostat in the kitchen while the bedroom is on fire). Differencing removes
   the shared trend; what remains is the step-to-step co-movement a sensor must
   actually track before it may steer.
2. **Samples are bound to the plant they were measured on.** Gains never transfer
   across plants, and neither does sensor validity: whether a sensor tracks its
   property is a fact about one plant. Declared samples therefore carry the identity
   of the model they were measured on, and the gate refuses samples whose plant is
   absent or is not the plant being steered.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "DEFAULT_MAX_P",
    "DEFAULT_MIN_ABS_RHO",
    "DEFAULT_MIN_N",
    "SAMPLES_SCHEMA",
    "Qualification",
    "QualificationError",
    "check_gate",
    "rankdata",
    "spearman",
    "validate_declared_qualification",
]

DEFAULT_MIN_N: int = 10
DEFAULT_MIN_ABS_RHO: float = 0.7
DEFAULT_MAX_P: float = 0.05


# ---------------------------------------------------------------------------
# Statistics (stdlib reimplementations of scipy's rankdata and spearmanr)
# ---------------------------------------------------------------------------


def rankdata(values: Sequence[float]) -> list[float]:
    """Midranks — ``scipy.stats.rankdata(method="average")``.

    Ties get the average of the ranks they span. Ordinal ranking would change rho
    on any series with a repeated value, and probe metrics tie constantly (a
    capability score of 0.0 on eight probes is one tie of eight).
    """
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        average = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = average
        i = j + 1
    return ranks


def _two_sided_t_p(t: float, df: int) -> float:
    """``2 * StudentT(df).sf(|t|)`` for a whole number of degrees of freedom.

    Abramowitz and Stegun, *Handbook of Mathematical Functions*, 26.7.3 (odd ``df``)
    and 26.7.4 (even ``df``): with ``theta = atan(|t| / sqrt(df))``, the probability
    ``A = P(|T| <= |t|)`` is a finite sum of powers of ``cos(theta)``, each power's
    coefficient the one before times ``(k - 1) / k``. The p-value is ``1 - A``, with
    no special function and no iteration to converge. It is exact to rounding in
    absolute terms, so a p no larger than the rounding of ``1 - A`` comes out as
    rounding and is clamped at zero: the stance :func:`spearman` already takes at
    ``|rho| == 1``.
    """
    theta = math.atan(abs(t) / math.sqrt(df))
    c = math.cos(theta)
    lowest = df % 2  # the series starts at cos**1 for odd df, cos**0 for even
    series, term = 0.0, c**lowest
    for power in range(lowest, df - 1, 2):
        series += term
        term *= c * c * (power + 1) / (power + 2)
    if lowest:
        covered = 2.0 / math.pi * (theta + math.sin(theta) * series)
    else:
        covered = math.sin(theta) * series
    return max(0.0, 1.0 - covered)


def spearman(x: Sequence[float], y: Sequence[float]) -> tuple[float, float]:
    """Spearman rank correlation and its two-sided p-value.

    Equivalent to ``scipy.stats.spearmanr(x, y)`` for the 1-D two-sample case:
    Pearson correlation of midranks, with the p-value from the same t-transform
    scipy uses, ``t = rho * sqrt((n - 2) / (1 - rho**2))`` on ``n - 2`` degrees of
    freedom.
    """
    n = len(x)
    if n != len(y):
        raise ValueError(f"spearman needs series of the same length, got {n} and {len(y)}")
    if n < 3:
        return float("nan"), float("nan")

    rx, ry = rankdata(x), rankdata(y)
    mx, my = sum(rx) / n, sum(ry) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    if sxx <= 0.0 or syy <= 0.0:
        # Every value tied in at least one series: rho is undefined, and scipy
        # returns a silent nan here. This checks for it explicitly.
        return float("nan"), float("nan")

    rho = sxy / math.sqrt(sxx * syy)
    rho = max(-1.0, min(1.0, rho))

    df = n - 2
    denom = 1.0 - rho * rho
    if denom <= 0.0:
        # |rho| == 1 exactly. t is infinite, the tail is zero. scipy arrives at a
        # denormal rho and reports ~1e-64; both are "p is zero to any tolerance
        # a gate at 0.05 could care about".
        return rho, 0.0
    t = rho * math.sqrt(df / denom)
    return rho, _two_sided_t_p(t, df)


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Qualification:
    """One sensor's verdict, as it is written into the audit and the recipe.

    A named payload rather than a bare ``dict``, because it crosses into
    ``SignalSpec.qualification`` and a reader of a receipt has to be able to tell
    what was checked.
    """

    qualified: bool
    rho: float
    p: float
    n: int
    reason: str
    thresholds: Mapping[str, float] = field(default_factory=dict)
    probe: str | None = None

    samples_path: str | None = None
    """Where the evidence was read from, when it was read from a file.

    ``None`` for an inline declaration, whose bytes are the recipe's own and are
    therefore already inside the run's config digest."""

    samples_sha256: str | None = None
    """``sha256:<hex>`` of the exact bytes this verdict was computed from.

    Without it, the evidence that authorizes ACTIVE steering is not pinned in the
    run it authorizes. A path is a location, not an identity — run A writes a
    samples artifact, run B declares it and steers at active, and nothing in run
    B's record would say which bytes passed the gate. The digest is computed from
    the bytes the gate parsed, in the same ``sha256:<hex>`` spelling
    :class:`actuator.audit.evidence.Artifact` uses, so the string is directly
    comparable to the producing run's receipt entry for the same file."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "qualified": self.qualified,
            "rho": self.rho,
            "p": self.p,
            "n": self.n,
            "reason": self.reason,
            "thresholds": dict(self.thresholds),
            "probe": self.probe,
            "samples_path": self.samples_path,
            "samples_sha256": self.samples_sha256,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Qualification:
        return cls(
            qualified=bool(d["qualified"]),
            rho=float(d["rho"]),
            p=float(d["p"]),
            n=int(d["n"]),
            reason=str(d["reason"]),
            thresholds=dict(d.get("thresholds", {})),
            probe=d.get("probe"),
            samples_path=d.get("samples_path"),
            samples_sha256=d.get("samples_sha256"),
        )


_DIFF_DEGENERACY_RTOL = 1e-9
"""When a differenced series' spread is this small relative to its magnitude,
the series was constant-increment up to float rounding: its "innovations" are
pure representation jitter, and ranking jitter would let the gate turn on noise.
Refused as degenerate instead — see :func:`check_gate`."""


def _differences(values: Sequence[float]) -> list[float]:
    return [b - a for a, b in itertools.pairwise(values)]


def _degenerate(diffs: Sequence[float]) -> bool:
    """True when the differenced series carries no real innovations.

    Exactly constant increments (a pure trend) give ``spread == 0``; increments
    that are constant up to float rounding give a spread of a few ulps, which is
    still no measurement. The threshold is a degeneracy guard on the instrument,
    not a statistical criterion — the gate's thresholds are untouched.
    """
    if not diffs:
        return True
    lo, hi = min(diffs), max(diffs)
    scale = max(abs(lo), abs(hi))
    return (hi - lo) <= scale * _DIFF_DEGENERACY_RTOL


def check_gate(
    sensor: Sequence[float],
    target: Sequence[float],
    *,
    min_n: int = DEFAULT_MIN_N,
    min_abs_rho: float = DEFAULT_MIN_ABS_RHO,
    max_p: float = DEFAULT_MAX_P,
    probe: str | None = None,
) -> Qualification:
    """Does this sensor track the property it claims to track?

    ``sensor`` is the candidate fast PV (probe KL, hidden-state drift, entropy);
    ``target`` is the slow ground truth it is supposed to predict, sampled at the
    same checkpoints. Non-finite values are dropped **pairwise** — one NaN removes
    one observation, not the series.

    **The correlation is computed on first differences (innovations), and that is
    load-bearing.** Correlating the LEVELS of the two series across checkpoints of
    one run is close to vacuous: levels of a training trajectory drift
    monotonically and are serially dependent, so any two co-drifting series — a
    sensor that tracks nothing and a ground truth that merely degrades over time —
    produce ``|rho| -> 1`` with a p-value whose i.i.d. assumption the data
    violates, passing most easily in exactly the failure the gate exists to
    prevent (the thermostat in the kitchen). Differencing removes the shared trend;
    a sensor qualifies only if its step-to-step MOVES track the ground truth's
    step-to-step moves. The thresholds are ``|rho| >= 0.7``, ``p <= 0.05`` and
    ``n >= 10``; ``n`` counts differenced pairs, so the minimum evidence is
    ``min_n + 1`` finite checkpoints.

    Differences are taken over the pairs that survive non-finite masking, so a
    difference spanning a masked checkpoint is a longer-interval innovation —
    kept, because discarding both of its neighbours would throw away real
    measurements to satisfy a bookkeeping preference.

    A differenced series that is constant up to float rounding (a perfectly
    linear trend) is refused as **degenerate**: it carries no innovations, and
    its float jitter must not be ranked as if it were data. Degenerate evidence
    is unqualifiable, never passing.

    Never raises for data-level problems: a refusal is reported as
    ``qualified=False`` with a ``reason``, so a caller can summarize every sensor
    uniformly. It *does* raise on caller errors (length mismatch).
    """
    if len(sensor) != len(target):
        raise ValueError(
            f"sensor and target must be the same length, got {len(sensor)} and "
            f"{len(target)}; they are sampled at the same checkpoints by construction"
        )

    thresholds = {"min_n": float(min_n), "min_abs_rho": min_abs_rho, "max_p": max_p}
    pairs = [
        (float(a), float(b))
        for a, b in zip(sensor, target)
        if math.isfinite(a) and math.isfinite(b)
    ]

    def refuse(reason: str, n: int) -> Qualification:
        return Qualification(
            qualified=False,
            rho=float("nan"),
            p=float("nan"),
            n=n,
            reason=reason,
            thresholds=thresholds,
            probe=probe,
        )

    d_sensor = _differences([a for a, _ in pairs])
    d_target = _differences([b for _, b in pairs])
    n = len(d_sensor)

    if n < min_n:
        return refuse(
            f"n={n}<min_n={min_n} differenced pairs after non-finite masking "
            f"(the innovations gate needs at least {min_n + 1} finite checkpoints)",
            n,
        )
    for name, diffs in (("sensor", d_sensor), ("target", d_target)):
        if _degenerate(diffs):
            return refuse(
                f"the differenced {name} series has (near-)zero variance: a "
                f"constant-increment series is a pure trend with no innovations "
                f"to correlate. Unqualifiable as measured.",
                n,
            )

    rho, p = spearman(d_sensor, d_target)
    if math.isnan(rho):
        return refuse("rho=nan (no rank variance in a differenced series)", n)

    reasons: list[str] = []
    if abs(rho) < min_abs_rho:
        reasons.append(f"|rho|={abs(rho):.3f}<min_abs_rho={min_abs_rho:.3f}")
    if p > max_p:
        reasons.append(f"p={p:.4f}>max_p={max_p:.4f}")

    qualified = not reasons
    reason = (
        f"rho={rho:+.3f} p={p:.4g} n={n} innovations (pass)"
        if qualified
        else "; ".join(reasons) + " (on innovations)"
    )
    return Qualification(
        qualified=qualified,
        rho=rho,
        p=p,
        n=n,
        reason=reason,
        thresholds=thresholds,
        probe=probe,
    )


# ---------------------------------------------------------------------------
# The gate, wired: a declared `qualified: true` is checked, never believed
# ---------------------------------------------------------------------------


class QualificationError(ActuatorRefusal, ValueError):
    """A recipe claims a sensor is qualified and the evidence does not carry it."""


_AGREEMENT_TOL = 5e-3

SAMPLES_SCHEMA = "actuator.qualification-samples/v1"
"""The producer artifact a sampling run writes (``actuator.recipes.flows``): the
paired (fast PV, slow ground truth) series per wire, the sampling cadence, the
pairing convention (``alignment``) and the identity of the plant they were
measured on. A ``qualification.samples`` declaration may be this file's path —
or a ``{path, sha256}`` pin of it — instead of an inline mapping, and the gate
reads the evidence verbatim from it.

**The version names the shape a consumer must understand**, and this gate matches
it by equality. ``alignment`` is descriptive: the gate does not read it, so an
artifact without the key is read exactly as one with it. The version changes only
for a change that would make a reader wrong about the numbers."""


def _is_digest(value: Any) -> bool:
    """``sha256:<64 lowercase hex>``.

    :class:`actuator.recipes.native.PinnedPath`'s exact spelling and
    :func:`actuator.audit.evidence.digest_bytes`' exact output, so one pin
    format travels the whole product and an operator can copy the digest the
    producing run's receipt printed.
    """
    if not isinstance(value, str):
        return False
    prefix, _, hexpart = value.partition(":")
    return (
        prefix == "sha256"
        and len(hexpart) == 64
        and all(c in "0123456789abcdef" for c in hexpart)
    )


def _declared_reference(name: str, samples: Any) -> tuple[str, str | None] | None:
    """``(path, declared digest)`` when the declaration points at an artifact.

    ``None`` when it does not, which means the samples are inline and the gate
    reads them straight out of the document.

    **Two accepted reference forms, and the difference is what the gate can
    promise:**

    * ``samples: <path>`` — a bare path. The gate digests the bytes it read and
      **records** that digest on the verdict. Nothing is verified, because
      nothing was declared to verify against.
    * ``samples: {path: <path>, sha256: "sha256:<hex>"}`` — a **pin**, in the
      shape :class:`actuator.recipes.native.PinnedPath` already uses for every
      other historical artifact in the product. The gate re-derives the digest
      and **refuses a mismatch**: a pin that is never checked is just a path
      with extra typing. This is the form the guard->active promotion teaches —
      the producing run's receipt already prints the digest of the artifact it
      wrote, so pinning it is a copy, and a later edit of those bytes then stops
      the next run instead of silently re-authorizing it.
    """
    if isinstance(samples, str):
        return (samples, None) if samples.strip() else None
    if not isinstance(samples, Mapping) or "path" not in samples:
        return None
    unknown = sorted(set(samples) - {"path", "sha256"})
    if unknown:
        raise QualificationError(
            f"signal {name!r}: qualification.samples declares a path, so it is a "
            f"reference to a qualification-samples artifact, and it carries "
            f"unexpected key(s) {unknown}. The reference form is {{path, "
            f"sha256}} — the same pin shape the rest of the product uses. A "
            f"misspelled digest key would silently turn a pin back into a path, "
            f"so it is named instead of ignored."
        )
    path = samples.get("path")
    if not isinstance(path, str) or not path.strip():
        raise QualificationError(
            f"signal {name!r}: qualification.samples.path must be the path of a "
            f"qualification-samples artifact, got {path!r}."
        )
    digest = samples.get("sha256")
    if digest is not None and not _is_digest(digest):
        raise QualificationError(
            f"signal {name!r}: qualification.samples.sha256 must be "
            f"'sha256:<64 hex digits>' (the spelling the producing run's receipt "
            f"prints), got {digest!r}. A digest the gate cannot parse is not "
            f"verified against anything, so it is refused rather than dropped."
        )
    return str(path), (str(digest) if digest is not None else None)


def _number(name: str, where: str, value: Any) -> float:
    """One number out of operator-authored evidence, or a named refusal.

    **This is the only coercion in this module's evidence path.** A bare
    ``float(v)`` inside a comprehension would let an artifact whose series held a
    string, a nested object or a scalar raise ``ValueError``/``TypeError`` straight
    out of the gate. Those are not :class:`ActuatorRefusal`s, so the CLI's refusal
    handler would miss them and report **exit 3, "INTERNAL ERROR. This is a defect
    in Actuator"** for what is an operator input mistake — and at the contract door
    the exception would escape ``preflight()`` entirely, which breaks the totality
    of the refusal report.

    ``actuator/errors.py`` states the rule this applies: *"a raise site that
    cannot carry a marker must be wrapped into one at the boundary that owns the
    operation it fails — and the wrap is part of the feature, not cleanup."*
    ``float()`` cannot carry a marker, and this is that boundary.

    A ``null`` is a reading that did not happen (strict JSON cannot carry NaN,
    so the producer records a missing measurement as null). It becomes a NaN
    here and is masked pairwise by :func:`check_gate`, never treated as a
    number.
    """
    if value is None:
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise QualificationError(
            f"signal {name!r}: {where} is {value!r:.80} "
            f"({type(value).__name__}), which is not a number and not null. A "
            f"checkpoint reading is a measurement or it is absent (null, masked "
            f"pairwise); there is no third thing the gate could correlate."
        ) from None


def _series(name: str, key: str, raw: Any) -> list[float]:
    """One whole sample series, coerced through :func:`_number`, or refused.

    Used for **both** series, so neither can be the one that was left
    unguarded. The container itself is checked first: a scalar is not iterable
    and a string iterates into characters, so both have to be named rather than
    coerced into whatever they happen to yield.
    """
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise QualificationError(
            f"signal {name!r}: qualification.samples.{key} must be a list of "
            f"numbers (one reading per checkpoint), got "
            f"{type(raw).__name__} {raw!r:.80}. The gate reads the two series "
            f"as measured, so a malformed series is refused by name rather than "
            f"coerced into whatever it happens to iterate as."
        )
    return [
        _number(name, f"qualification.samples.{key}[{index}]", value)
        for index, value in enumerate(raw)
    ]


def _samples_from_reference(
    name: str, reference: str, declared_digest: str | None
) -> tuple[Mapping[str, Any], str, str]:
    """Load one signal's samples block out of a producer artifact, by identity.

    Returns ``(block, path, sha256)``. The path is used as declared: absolute,
    or relative to the working directory the run is launched from. The artifact
    is self-sufficient — plant identity, probe and the pairing convention travel
    inside it — so the declaration stays one line.

    **The digest is of the bytes this call parsed**, taken from the single read
    rather than by re-opening the file, so the identity recorded on the verdict
    is provably the content the gate ran on.
    :func:`actuator.audit.evidence.digest_bytes` is the product's one digest
    spelling, which is what makes the recorded value comparable to the producing
    run's receipt entry for the same file. A ``declared_digest`` (the pinned
    form) is verified against it here, and a mismatch refuses.
    """
    from actuator.audit.evidence import digest_bytes

    path = Path(reference).expanduser()
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise QualificationError(
            f"signal {name!r}: qualification.samples names {str(path)!r} and it "
            f"could not be read ({exc}). Relative paths resolve against the "
            f"working directory. No gate was run."
        ) from None
    except ValueError as exc:
        raise QualificationError(
            f"signal {name!r}: qualification.samples names {str(path)!r} and it "
            f"could not be opened ({exc}). No gate was run."
        ) from None
    digest = digest_bytes(payload)
    if declared_digest is not None and digest != declared_digest:
        raise QualificationError(
            f"signal {name!r}: qualification.samples pins {str(path)!r} at "
            f"{declared_digest} and the file on disk is {digest}. The declared "
            f"pin is the claim 'these are the bytes that passed the gate', so a "
            f"different file is refused rather than requalified — the evidence "
            f"that authorizes active steering is identified by content, not by "
            f"location. Re-pin deliberately if the samples were "
            f"legitimately regenerated."
        )
    try:
        document = json.loads(payload)
    except ValueError as exc:
        raise QualificationError(
            f"signal {name!r}: qualification.samples file {str(path)!r} is not "
            f"valid JSON ({exc})."
        ) from None
    declared_schema = document.get("schema") if isinstance(document, Mapping) else None
    if declared_schema != SAMPLES_SCHEMA:
        raise QualificationError(
            f"signal {name!r}: {str(path)!r} declares schema {declared_schema!r} "
            f"but the gate consumes {SAMPLES_SCHEMA!r} — the artifact a "
            f"qualification-sampling run writes into its report directory."
        )
    signals = document.get("signals")
    if not isinstance(signals, Mapping) or name not in signals:
        available = sorted(signals) if isinstance(signals, Mapping) else []
        raise QualificationError(
            f"signal {name!r}: {str(path)!r} carries no samples for this wire. "
            f"It holds: {available or 'none'}. Samples qualify the wire they were "
            f"measured on, never a neighbour."
        )
    raw_block = signals[name]
    if not isinstance(raw_block, Mapping):
        raise QualificationError(
            f"signal {name!r}: {str(path)!r} holds a "
            f"{type(raw_block).__name__} for this wire, not a samples block. "
            f"Each entry under 'signals' is a mapping carrying at least 'sensor' "
            f"and 'target' — the artifact is malformed, and malformed evidence "
            f"is refused rather than reported as an internal error."
        )
    block = dict(raw_block)
    missing = [key for key in ("sensor", "target") if key not in block]
    if missing:
        raise QualificationError(
            f"signal {name!r}: {str(path)!r} carries a samples block for this "
            f"wire with no {' and no '.join(missing)} series. A qualification "
            f"sample is a PAIR — the fast PV and the slow ground truth at the "
            f"same checkpoints — so a block missing either half is evidence of "
            f"nothing. It holds: {sorted(block) or 'nothing'}."
        )
    plant = document.get("plant")
    # The artifact's plant identity governs every signal inside it: one sampling
    # run measures one plant. A `setdefault` would leave that invariant *stated
    # and unenforced* — a per-signal `plant` would silently override the root,
    # which is the one field the whole binding rests on — so a disagreement is
    # refused instead of resolved in favour of the narrower scope.
    declared_plant = block.get("plant")
    if declared_plant is not None and declared_plant != plant:
        raise QualificationError(
            f"signal {name!r}: {str(path)!r} declares plant "
            f"{declared_plant!r} on this wire and {plant!r} at the artifact "
            f"root. One sampling run measures one plant, so the root identity "
            f"governs every signal inside the artifact; two disagreeing "
            f"identities mean nobody can say which model this evidence is "
            f"about. Remove the per-signal plant, or regenerate the samples."
        )
    block["plant"] = plant
    return block, str(path), digest


def _is_unpinned_hub_id(model: str) -> bool:
    """A Hub id with no ``@revision``, as opposed to a local path or a plant name.

    The split rule is :func:`actuator.recipes.schema.hub_source`'s, reimplemented
    rather than imported because the contract may not depend on the recipes
    package (``tests/test_import_purity.py``: the dependency arrow points
    outward). No test compares the two; they are kept in step by hand.
    """
    if "/" not in model:
        # A plant name, not a repository: `simulated-fopdt-plant`,
        # `synthetic-conformance-plant`. Nothing to pin.
        return False
    path = Path(model)
    try:
        local = path.is_absolute() or path.exists()
    except OSError:
        # An identity the filesystem will not even answer about (a name past
        # NAME_MAX, say) is not an existing local checkout. Answered rather than
        # raised: a bare OSError here is the same exit-3 escape `_number` guards
        # against, and `Path.exists` only swallows *some* of what it can raise.
        local = False
    if local:
        # A local checkout: `models/run@2` is a directory, not a pin, so an
        # existing local path is never parsed for a revision.
        return False
    head, at, revision = model.rpartition("@")
    return not (at and head and revision)


def _validate_plant_binding(
    name: str, samples: Mapping[str, Any], expected_plant: str | None
) -> None:
    """Refuse samples that are not bound to the plant being steered.

    Fail closed on absence: gains never transfer across plants, and neither does
    sensor validity. Unbound samples are evidence about
    *some* plant, which is not evidence about *this* one.

    Three refusals, in order of how specific and actionable they are: no
    identity at all, an identity that is not the plant being steered, and an
    identity that does not identify anything.
    """
    plant = samples.get("plant")
    model = plant.get("model") if isinstance(plant, Mapping) else None
    if not isinstance(model, str) or not model.strip():
        raise QualificationError(
            f"signal {name!r}: qualification samples carry no plant identity. "
            f"Declare qualification.samples.plant.model — the model the paired "
            f"(sensor, target) series were measured on — or regenerate the "
            f"samples with a qualification-sampling run, whose artifact records "
            f"it. Gains never transfer across plants and neither does sensor "
            f"validity, so unbound samples are refused rather than assumed "
            f"local."
        )
    if expected_plant is not None and model != expected_plant:
        raise QualificationError(
            f"signal {name!r}: qualification samples were measured on plant "
            f"{model!r}, but this run steers {expected_plant!r}. Sensor validity "
            f"does not transfer across plants (the same physics as 'gains never "
            f"transfer'), so the gate refuses to requalify them here. Run a "
            f"qualification-sampling pass on {expected_plant!r} to cut a key for "
            f"this plant."
        )
    if _is_unpinned_hub_id(model):
        raise QualificationError(
            f"signal {name!r}: qualification samples name plant {model!r}, which "
            f"is an unpinned Hub id — it resolves to whatever refs/main says on "
            f"the day of the run, so it binds these samples to no particular "
            f"model: when upstream moves main, a receipt that names the id stops "
            f"being reproducible. Plant matching is exact "
            f"string equality, so an unpinned id would let samples measured "
            f"before a move authorize active steering after it. Pin it as "
            f"'{model}@<revision>' — the same revision the recipe's model field "
            f"names — and regenerate the samples if you cannot say which "
            f"revision they were measured on."
        )


def _decode_samples(
    name: str, evidence: Mapping[str, Any]
) -> tuple[Mapping[str, Any], str | None, str | None]:
    """``(samples, path, sha256)`` for a declaration, inline or by reference.

    ``path``/``sha256`` are ``None`` for an inline declaration: its bytes are
    the recipe's own and are already inside the run's config digest, so there is
    no second artifact to identify.
    """
    reference = _declared_reference(name, evidence.get("samples"))
    if reference is not None:
        return _samples_from_reference(name, *reference)
    samples = evidence.get("samples")
    if (
        not isinstance(samples, Mapping)
        or "sensor" not in samples
        or "target" not in samples
    ):
        raise QualificationError(
            f"signal {name!r} declares qualified: true but carries no samples to "
            f"re-run the correlation gate against. Qualification is a "
            f"gate, not a hope: a `qualified` boolean an author simply writes is a "
            f"claim, and this is the seam that would otherwise let it authorize "
            f"active steering unchecked. Declare qualification.samples — either "
            f"inline (samples.sensor and samples.target, the fast PV and the slow "
            f"ground truth at the same checkpoints, with samples.plant.model naming "
            f"the model they were measured on), as the path of a "
            f"qualification-samples artifact ({SAMPLES_SCHEMA}) written by a "
            f"sampling run on this plant, or as that artifact pinned by content "
            f"({{path, sha256}}). Or declare qualified: false and let the "
            f"controller run at guard. Declared evidence keys: "
            f"{sorted(evidence) or 'none'}."
        )
    return samples, None, None


def validate_declared_qualification(
    name: str,
    cfg: Mapping[str, Any],
    *,
    min_n: int = DEFAULT_MIN_N,
    min_abs_rho: float = DEFAULT_MIN_ABS_RHO,
    max_p: float = DEFAULT_MAX_P,
    expected_plant: str | None = None,
) -> Qualification | None:
    """Re-run :func:`check_gate` over a recipe's own evidence. Refuse if it fails.

    Qualification is a gate, not a hope, and the product must be incapable of
    selling snake oil. A guard cap keyed on the **boolean**
    ``SignalSpec.qualified``, which a recipe author simply writes, with the
    ``qualification`` evidence block beside it stored, serialized and never
    checked, would let one word in a recipe remove the cap: through ``attach()``,
    ``{"rho": 0.01, "n": 2, "p": 0.99, "probe": "I made this up"}`` with
    ``qualified: true`` would produce a controller in **ACTIVE** mode with an empty
    ``capped`` field, and nothing would record that the gate never ran.

    So the flag is not evidence of anything; the **samples** are::

        probe/drift:
          qualified: true
          qualification:
            probe: gsm8k-mini
            samples:
              sensor: [ ... ]   # the fast PV at each checkpoint
              target: [ ... ]   # the slow ground truth at the same checkpoints
              plant:
                model: your-org/the-model   # the plant they were measured on

    or the path of a producer artifact (:data:`SAMPLES_SCHEMA`) written by a
    qualification-sampling run::

        probe/drift:
          qualified: true
          qualification:
            samples: reports/prior-guard-run/qualification-samples.json

    or — the form the guard->active promotion teaches — that artifact **pinned by
    content**, which is the same ``{path, sha256}`` shape every other historical
    artifact in the product uses (:class:`actuator.recipes.native.PinnedPath`)::

        probe/drift:
          qualified: true
          qualification:
            samples:
              path: reports/prior-guard-run/qualification-samples.json
              sha256: sha256:<the digest the producing run's receipt printed>

    Both reference forms **record** the path and the digest of the bytes the gate
    read on the returned verdict (``samples_path``/``samples_sha256``), so the
    consuming run's own receipt says which bytes authorized its steering. The
    pinned form additionally **verifies** the digest and refuses a mismatch: the
    single highest-consequence permission in the product — evidence that lifts
    the guard cap — must not be consumed with no recorded identity, or an edit
    between the producing run and the consuming one is invisible. A path is a
    location; a pin is an identity.

    The gate is re-run on the samples' **innovations** (see :func:`check_gate` for
    why), and the samples must be **bound to this plant**: absent plant identity
    is refused fail-closed; a mismatch against
    the plant the caller names (``expected_plant``) is refused, because sensor
    validity does not transfer across plants any more than gains do; and an
    unpinned Hub id is refused because it identifies no particular model at all.

    **No artifact content can leave this function as anything but a refusal.**
    Malformed series, malformed blocks and malformed declared summaries are
    :class:`QualificationError`s naming the signal, the key and
    the value — never bare ``ValueError``/``TypeError``, which the CLI reports as
    *"INTERNAL ERROR ... a defect in Actuator"* and which escapes the contract's
    preflight report entirely.

    ``rho``/``p``/``n`` may still be declared beside the samples, and if they are
    they must **agree** with the recomputation — a summary that disagrees with
    its own data is a laundering mechanism, caught at the
    only place it can be caught. Declared *without* samples they are a relay, not
    evidence, and that is refused too: a number entering a spec requires a named
    verifier and a named method, not a relay, and a recipe is a spec.

    Returns the recomputed :class:`Qualification` (which the caller records), or
    ``None`` when the signal does not claim to be qualified — an unqualified
    signal needs no evidence, because the guard cap already limits what it may
    authorize.

    Raises:
        QualificationError: the claim is unsupported, unbound or bound to a
            different plant, fails the gate, or contradicts the numbers declared
            with it.
    """
    if not bool(cfg.get("qualified", False)):
        return None

    evidence = cfg.get("qualification") or {}
    if not isinstance(evidence, Mapping):
        raise QualificationError(
            f"signal {name!r} declares qualified: true with a non-mapping "
            f"qualification block ({type(evidence).__name__})"
        )

    # THE artifact-content boundary. Everything inside this block
    # reads operator-authored bytes, and `actuator/errors.py`'s stated rule is
    # that a raise site which cannot carry a refusal marker must be wrapped into
    # one at the boundary that owns the operation it fails. Each shape below
    # refuses by name; the wrap is what makes the taxonomy TOTAL, so a shape
    # nobody enumerated still refuses at exit 2 rather than being reported as a
    # defect in Actuator — and it is placed around the *whole* content path
    # because an enumeration of shapes misses the ones nobody thought of.
    try:
        samples, samples_path, samples_sha256 = _decode_samples(name, evidence)
        _validate_plant_binding(name, samples, expected_plant)
        sensor = _series(name, "sensor", samples["sensor"])
        target = _series(name, "target", samples["target"])
        if len(sensor) != len(target):
            raise QualificationError(
                f"signal {name!r}: qualification.samples.sensor has {len(sensor)} "
                f"points and .target has {len(target)}; they are sampled at the "
                f"same checkpoints by construction, so a mismatch means the "
                f"pairing is already wrong"
            )
    except QualificationError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OSError) as exc:
        raise QualificationError(
            f"signal {name!r}: qualification.samples could not be read as "
            f"evidence ({type(exc).__name__}: {exc}). The gate refuses malformed "
            f"evidence rather than reporting it as an internal Actuator defect; "
            f"nothing was qualified."
        ) from None

    result = check_gate(
        sensor,
        target,
        min_n=min_n,
        min_abs_rho=min_abs_rho,
        max_p=max_p,
        probe=evidence.get("probe") or samples.get("probe"),
    )
    if not result.qualified:
        raise QualificationError(
            f"signal {name!r} declares qualified: true, but its own evidence fails "
            f"the correlation gate: {result.reason} (thresholds "
            f"|rho|>={min_abs_rho}, p<={max_p}, n>={min_n}, applied to the samples' "
            f"first differences: levels of co-drifting training series "
            f"correlate vacuously). Recomputed from the declared samples, not "
            f"read off the declared summary. Declare qualified: false -- an "
            f"unqualified sensor may inform a guardrail, it just may not steer."
        )

    for key, computed in (("rho", result.rho), ("p", result.p), ("n", float(result.n))):
        if key not in evidence or evidence[key] is None:
            # Explicitly absent is no claim, so there is nothing to agree with.
            # Stated rather than left to `abs(nan - x) > tol` being False.
            continue
        # Guarded like the series: a declared `rho: "high"` must not leave here
        # as a bare ValueError -> exit 3.
        declared = _number(name, f"qualification.{key}", evidence[key])
        tolerance = 0.0 if key == "n" else _AGREEMENT_TOL
        if abs(declared - computed) > tolerance:
            raise QualificationError(
                f"signal {name!r}: qualification declares {key}={declared:g} but the "
                f"same samples give {key}={computed:g}. The summary and the evidence "
                f"disagree, so one of them is describing a different experiment and "
                f"neither may authorize steering. Drop the declared {key} (it is "
                f"recomputed here anyway) or fix the samples."
            )
    # The verdict carries the identity of the bytes it was computed from, so the
    # consuming run's receipt records WHICH evidence lifted its guard cap and
    # not merely that some evidence did.
    return replace(result, samples_path=samples_path, samples_sha256=samples_sha256)
