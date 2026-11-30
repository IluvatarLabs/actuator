"""Guardrail presets — the shipped library, as configs of the one GuardrailNode.

The library ships as configs of the single GuardrailNode: ``nan_halt``,
``spike_zscore`` (the ZClip detector of arXiv 2504.02507 → clip-tighten → escalate),
``two_tier_restart`` (an alert tier that only observes, then a restart tier that acts),
``entropy_floor``
(override-select to relax anchoring on mode collapse), ``envelope_breach``,
``probe_cliff`` (capability drop > threshold → HALT → rollback tighten),
``cost_ceiling`` (a budget cap that stops the run before the budget is spent). All
**seven** are shipped.

**Shipping a preset is not the same as it running.** The override selector
**adopts** a declared anchoring loop as its child rather than competing with it
for ``anchor.lambda``, so ``entropy_floor`` compiles beside ``controllers.anchor``,
and every preset is matched against :mod:`actuator.recipes.backends` at compile,
so a preset this backend cannot run is refused before the operator pays for a
reference measurement.

They are plain dictionaries that merge into a recipe, which is why this module is
**stdlib-only and stays in the fast test suite** — a guardrail preset that needed
torch to be *described* would be untestable without a GPU stack.

Every preset is a config of the same node — predicate -> debounce/patience ->
action -> latch — so every preset halts with one semantics.

**Limitations, each declared rather than papered over:**

* ``spike_zscore``'s full ladder is *clip -> skip -> halt*. The **skip rung is
  unavailable on the TRL callback tier**: ``on_step_end`` fires after
  ``optimizer.step()``, so by the time Actuator is consulted the step has already
  happened, and the adapter therefore does not declare ``skip_step``/``skip_batch``.
  The preset ships **clip-tighten -> halt** and says so in :attr:`Preset.notes`.
* ``spike_zscore``'s clip rung also requires that **Actuator, not the trainer, owns
  the clip**. This is not a preference: transformers clips at
  ``trainer.py:1780-1781`` and only then fires ``on_pre_optimizer_step``
  (``:1784``), the one event where a callback can still reach ``.grad``, so a fixed
  ``max_grad_norm`` makes every reading of ``stability/grad_zscore`` equal to
  ``min(raw, max_grad_norm)`` and the preset watches a stream in which its own
  trigger cannot occur. From a recipe that is ``transform.grad_clip: actuator``,
  which adopts the user's bound and hands the enforcement point to the callback.
* Guardrails escalating to ``rollback`` (``probe_cliff``, ``two_tier_restart``)
  need a host that declares the verb. The TRL adapter declares it only with a
  supervisor attached and ``actuator run`` does not run one, so these two are
  **refused at compile** on this backend rather than silently degraded — before a
  reference measurement is paid for, and naming ``guardrails[i]``.
* ``probe_cliff`` needs ``probe/quality`` as well, which nothing here produces:
  scoring a probe pack means generating completions, and the slow task metric is
  *never a fast PV*. Both blockers are reported in one refusal rather than one at
  a time, so an operator is never pointed at only one of them.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = ["PRESETS", "Preset", "apply_presets", "preset"]


@dataclass(frozen=True)
class Preset:
    """One named guardrail configuration, plus what it needs to exist.

    A preset that declared a controller reading a signal nobody registered would
    fail at assembly with a confusing error, so each preset carries its own
    ``signals`` and ``knobs`` fragments and :func:`apply_presets` merges them.
    """

    name: str
    controllers: Mapping[str, Any]
    signals: Mapping[str, Any] = field(default_factory=dict)
    knobs: Mapping[str, Any] = field(default_factory=dict)
    notes: str = ""

    @property
    def requires_verbs(self) -> tuple[str, ...]:
        """The verbs this preset's controllers actually declare — **derived**.

        Not a stored field beside ``controllers``: two declarations of one fact
        would need a test to keep them consistent. Preflight matches a recipe
        against the host's declared capabilities using the *controllers*, so the
        controllers are the source of truth and this reads them.
        """
        return tuple(
            sorted(
                {
                    str(v)
                    for block in self.controllers.values()
                    for v in block.get("verbs", ())
                }
            )
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "controllers": copy.deepcopy(dict(self.controllers)),
            "signals": copy.deepcopy(dict(self.signals)),
            "knobs": copy.deepcopy(dict(self.knobs)),
            "requires_verbs": list(self.requires_verbs),
            "notes": self.notes,
        }


def _guardrail(
    *,
    observes: str,
    predicate: Mapping[str, Any],
    verbs: Sequence[str],
    mode: str = "guard",
    halt_patience: int = 3,
    rollback_patience: int | None = None,
    halt_max_checks: int | None = None,
    latch: str = "none",
    cadence: str = "1step",
    patience: int = 1,
    auto_resume: bool = True,
    runs_after: Sequence[str] = (),
    on_non_finite_input: str | None = None,
) -> dict[str, Any]:
    """A guardrail block in the shape ``actuator.contract.loader`` accepts.

    ``initial_state`` is always ``armed``: an assembled-but-unarmed guardrail is a
    **refusal**, because a recipe that declares protection and forgets
    one ``activate()`` call runs completely unprotected while looking protected.
    """
    block: dict[str, Any] = {
        "kind": "guardrail",
        "mode": mode,
        "observes": observes,
        "predicate": dict(predicate),
        "halt_patience": halt_patience,
        "rollback_patience": rollback_patience,
        "halt_max_checks": halt_max_checks,
        "auto_resume": auto_resume,
        "latch": latch,
        "initial_state": "armed",
        "verbs": list(verbs),
        "subscribe": {"cadence": cadence, "patience": patience},
    }
    if runs_after:
        block["runs_after"] = list(runs_after)
    if on_non_finite_input is not None:
        block["on_non_finite_input"] = on_non_finite_input
    return block


def _signal(unit: str, *, reduce: str = "mean", mode: str = "host") -> dict[str, Any]:
    """A guardrail's own input is **not** auto-qualified.

    The qualification gate caps an *active* controller on an unqualified sensor at
    ``guard``; a guardrail already sits at ``guard``, so an unqualified reading may
    legitimately inform it. Marking these ``qualified: True`` by default would launder an
    unvalidated signal into something allowed to steer, so they are left honest and
    a recipe qualifies them explicitly once the correlation gate has run.
    """
    return {"mode": mode, "reduce": reduce, "unit": unit, "qualified": False}


# ---------------------------------------------------------------------------
# The presets
# ---------------------------------------------------------------------------

NAN_HALT = Preset(
    name="nan_halt",
    signals={"stability/non_finite": _signal("bool", reduce="max")},
    controllers={
        "nan_halt": _guardrail(
            observes="signal:stability/non_finite",
            # A boolean. One breach is the whole evidence there is going to be:
            # patience on a NaN buys nothing but more corrupted steps.
            predicate={"kind": "absolute_threshold", "threshold": 0.5, "direction": "above"},
            verbs=["halt"],
            halt_patience=1,
            rollback_patience=None,
            halt_max_checks=None,
            # Permanent: a run that produced a NaN does not get to decide it is
            # better now. Un-latching is an operator action.
            latch="permanent",
            auto_resume=False,
            # ``NonFiniteSensor`` reports a gradient domain with nothing in it as
            # NaN, not as the clean boolean 0.0. This guardrail owns that input
            # failure explicitly: it halts immediately and authors the decision,
            # while unrelated controllers keep the graph's ordinary hold/escalate
            # policy.
            on_non_finite_input="halt",
        )
    },
    notes=(
        "Senses the gradient domain, never the logged loss: transformers' "
        "logging_nan_inf_filter defaults to True and replaces a NaN/Inf loss with "
        "the running average before it is ever logged, so a guardrail reading "
        "logged loss is structurally blind to the thing it exists to catch."
    ),
)

SPIKE_ZSCORE = Preset(
    name="spike_zscore",
    signals={"stability/grad_zscore": _signal("z", reduce="max")},
    knobs={
        "optim.max_grad_norm": {
            "min": 0.05,
            "max": 5.0,
            "max_delta": 0.25,
            "default": 1.0,
            "writers": [{"controller": "spike_clip"}],
        }
    },
    controllers={
        "spike_clip": {
            "kind": "pi",
            "mode": "guard",
            "measurement": "signal:stability/grad_zscore",
            "knob": "optim.max_grad_norm",
            "k_p": 0.2,
            "k_i": 0.05,
            "bounds": [0.05, 5.0],
            "slew": 0.25,
            "action": "reverse",
            "setpoint": {"kind": "absolute", "value": 2.0},
            "subscribe": {"cadence": "1step"},
        },
        "spike_halt": _guardrail(
            observes="signal:stability/grad_zscore",
            predicate={"kind": "absolute_threshold", "threshold": 6.0, "direction": "above"},
            verbs=["halt"],
            halt_patience=5,
            latch="recoverable",
            runs_after=["spike_clip"],
        ),
    },
    notes=(
        "The full ladder is clip -> skip -> halt; this ships clip -> halt. The "
        "skip rung is unavailable on the TRL callback tier (on_step_end fires after "
        "optimizer.step(), so the step being skipped has already happened) and the "
        "adapter therefore does not declare skip_step/skip_batch. THE CLIP MUST BE "
        "ACTUATOR-OWNED: on TRL, construct the host with grad_clip='actuator' "
        "(TRLHost adopts your max_grad_norm as its bound and sets the trainer's to "
        "0). transformers clips at trainer.py:1780-1781, BEFORE the only event a "
        "callback can read gradients at (on_pre_optimizer_step, :1784), so a fixed "
        "max_grad_norm caps every reading of stability/grad_zscore at the bound and "
        "the spike this preset exists to catch cannot appear in its own input. "
        "The TRL host refuses such a run before it trains "
        "(TRLHost.refuse_blind_grad_sensing) rather than letting it look protected."
    ),
)

PROBE_CLIFF = Preset(
    name="probe_cliff",
    signals={"probe/quality": _signal("capability loss (lower is better)", reduce="rank0")},
    controllers={
        "probe_cliff": _guardrail(
            observes="signal:probe/quality",
            # BestSeenDelta is a *badness* predicate: it tracks the running minimum
            # and breaches when the value climbs above best + delta. So the signal
            # is capability LOSS, where lower is better.
            predicate={"kind": "best_seen_delta", "delta": 0.45},
            verbs=["halt", "rollback"],
            halt_patience=2,
            rollback_patience=2,
            halt_max_checks=4,
        )
    },
    notes=(
        "Escalates halt -> rollback, so it needs a host that declares the rollback "
        "verb. The TRL adapter declares it only with a supervisor attached "
        "(cooperative restart); without one this preset is refused at preflight, "
        "which is the capability system working as designed."
    ),
)

TWO_TIER_RESTART = Preset(
    name="two_tier_restart",
    signals={"stability/grad_zscore": _signal("z", reduce="max")},
    controllers={
        # The alert tier: loud, early, and it never stops the run.
        "tier1_alert": _guardrail(
            observes="signal:stability/grad_zscore",
            predicate={"kind": "absolute_threshold", "threshold": 3.0, "direction": "above"},
            verbs=[],
            mode="shadow",
            halt_patience=3,
            latch="none",
        ),
        # The restart tier: later, stricter, and terminal.
        "tier2_restart": _guardrail(
            observes="signal:stability/grad_zscore",
            predicate={"kind": "absolute_threshold", "threshold": 8.0, "direction": "above"},
            verbs=["halt", "rollback"],
            halt_patience=2,
            rollback_patience=1,
            latch="recoverable",
            runs_after=["tier1_alert"],
        ),
    },
    notes=(
        "Two tiers: an alert tier that only ever observes, and a "
        "restart tier that acts. The alert tier is declared with NO verbs and at "
        "shadow, so it cannot stop anything even by misconfiguration -- the "
        "separation is structural, not a matter of tuning two thresholds."
    ),
)

COST_CEILING = Preset(
    name="cost_ceiling",
    signals={"cost/budget_fraction": _signal("fraction of StepBudget", reduce="max")},
    controllers={
        "cost_ceiling": _guardrail(
            observes="signal:cost/budget_fraction",
            # 0.9, not 1.0, and the boundary is the decision. A ceiling AT the
            # budget cannot fire and should not: `reconcile_steps` refuses a host
            # that asks for a different length and `TRLHost.advance` writes
            # `max_steps`, so the run already stops there -- and the comparison is
            # strict, so `1.0 > 1.0` is False even once the producer reports the
            # fraction SPENT. At 1.0 it would be a guardrail that could not breach
            # on a run of any length, which is `compile.py`'s own phrase for the
            # thing it refuses other presets to prevent: a guardrail on the
            # receipt with nothing behind it. Making it fire instead would be
            # worse -- with halt_patience=1 and a permanent latch, every completed
            # run would end `halted` after its last optimizer step had already
            # been applied, reporting a stop it did not cause. A cost ceiling is
            # meaningful strictly below the budget: a budget cap stops the run
            # before the budget is spent.
            predicate={"kind": "absolute_threshold", "threshold": 0.9, "direction": "above"},
            verbs=["halt"],
            halt_patience=1,
            latch="permanent",
            auto_resume=False,
        )
    },
    notes=(
        "Reads a fraction of the contract's StepBudget -- the single frozen "
        "accounting the contract holds precisely so there is one derivation of the "
        "run's length. Two derivations, one counting the processes and one not, "
        "differ by the process count, and a cost ceiling computed from a local step "
        "count would inherit that disagreement."
    ),
)

ENTROPY_FLOOR = Preset(
    name="entropy_floor",
    signals={
        "policy/entropy": _signal("nats", reduce="mean"),
        "probe/drift": _signal("drift (lower is better)", reduce="mean"),
    },
    knobs={
        "anchor.lambda": {
            "min": 0.0,
            "max": 5.0,
            "max_delta": 0.25,
            "default": 0.0,
            "writers": [{"controller": "entropy_floor"}],
        }
    },
    controllers={
        "entropy_floor": {
            "kind": "selector",
            "mode": "guard",
            "knob": "anchor.lambda",
            # min-select: the loop asking for the LOOSER anchor wins, which is what
            # "relax anchoring on mode collapse" means as a control law. Industrial
            # override control (Shinskey 1970): one actuator, several objectives,
            # the tighter constraint wins at every instant -- and here the binding
            # constraint on the way down is the entropy floor, not the drift target.
            "select": "min",
            "hysteresis_band": 0.05,
            "children": {
                # The preservation loop: drift above target raises lambda.
                "anchor_track": {
                    "measurement": "signal:probe/drift",
                    "k_p": 40.0,
                    "k_i": 2.0,
                    "bounds": [0.0, 5.0],
                    "slew": 0.25,
                    # This codebase's convention, stated at ResolvedSetpoint.error,
                    # is error = measurement - value, so a *direct*-acting
                    # controller raises its output as the PV rises. Inverted from
                    # common process-control naming, on purpose; do not
                    # "fix" it.
                    "action": "direct",
                    "setpoint": {"kind": "absolute", "value": 1e-4},
                    "subscribe": {"cadence": "1step"},
                },
                # The collapse loop: entropy below the floor drags lambda down.
                # error = entropy - floor, so direct action lowers the output as
                # entropy falls; actuator/core/select.py records why that
                # arithmetic lives on the child rather than in the selector.
                "entropy_relax": {
                    "measurement": "signal:policy/entropy",
                    "k_p": 1.0,
                    "k_i": 0.05,
                    "bounds": [0.0, 5.0],
                    "slew": 0.25,
                    "action": "direct",
                    "setpoint": {"kind": "absolute", "value": 1.0},
                    "subscribe": {"cadence": "1step"},
                },
            },
        }
    },
    notes=(
        "entropy_floor: override-select to relax anchoring on mode "
        "collapse. Not a guardrail -- it emits no verbs and stops nothing. It is "
        "the OverrideSelector wired with the entropy sensor as its "
        "override-select input (mode-collapse floor). Two loops own one knob and "
        "min-select arbitrates, so a run whose policy entropy is collapsing gets "
        "its preservation penalty relaxed instead of a second controller quietly "
        "fighting the first for anchor.lambda. NEEDS THE ANCHOR TIER: anchor.lambda "
        "is only bindable on a trainer from actuator.adapters.trl.trainers, and "
        "TRLHost refuses the knob at declaration time otherwise. The absolute "
        "entropy floor (1.0 nat) and drift target (1e-4) are PLACEHOLDER SCALES, "
        "not measured defaults -- entropy floors are model- and tokenizer-specific "
        "and the SETPOINT_CAL step is where a real one comes from."
    ),
)

ENVELOPE_BREACH = Preset(
    name="envelope_breach",
    signals={"envelope/deviation": _signal("band half-widths", reduce="max")},
    controllers={
        "envelope_breach": _guardrail(
            observes="signal:envelope/deviation",
            # EnvelopeBand.deviation is zero everywhere inside the band and
            # positive only outside it. The strict predicate therefore fires on
            # any finite excursion without inventing an extra tolerance margin.
            predicate={"kind": "absolute_threshold", "threshold": 0.0, "direction": "above"},
            verbs=["halt"],
            halt_patience=3,
            latch="recoverable",
        )
    },
    notes=(
        "A sufficiently surprising measurement voids the plan: a "
        "prediction-error breach beyond the certified envelope trips "
        "envelope_breach rather than being absorbed silently into the next "
        "update. This ships the GENERAL form: a band-deviation guardrail on any "
        "declared signal against a nominal band, where the band is configured or "
        "calibrated and the reading is actuator.sensors.envelope.EnvelopeBand."
        "deviation (the excursion outside the band in half-widths: 0.0 inside it, "
        "edges included, and 1.0 one half-width beyond an edge). WHAT IS NOT HERE: "
        "the feedforward envelope prior -- the pre-run predicted trajectory from "
        "pretraining-scale laws (arXiv 2607.16097) -- which would SUPPLY the band. "
        "The band's provenance is a required field on EnvelopeBand precisely so a "
        "predicted band and an operator's guess can never look alike in a receipt. "
        "halt_patience=3 "
        "because a single excursion is a surprise and three is a plan that no "
        "longer describes the run."
    ),
)

PRESETS: dict[str, Preset] = {
    p.name: p
    for p in (
        NAN_HALT,
        SPIKE_ZSCORE,
        TWO_TIER_RESTART,
        ENTROPY_FLOOR,
        ENVELOPE_BREACH,
        PROBE_CLIFF,
        COST_CEILING,
    )
}
"""The seven shipped presets, in the order the module docstring names them."""


def preset(name: str) -> Preset:
    """Resolve one guardrail preset: shipped first, then the registry.

    Shipped-first is deterministic PRIORITY, not a privileged validation tier: a
    registry preset is read by the same
    :class:`Preset` reader and merged by the same ``apply_presets`` checks — it
    just may never silently replace the name of a shipped protection, so a pack
    declaring ``presets: [nan_halt]`` is inert here by construction.

    The registry import is function-local so that importing this module (which
    ``actuator.recipes.compile`` does at module scope) costs nothing extra, and
    the registry walk happens only when a name is not shipped.
    """
    if name in PRESETS:
        return PRESETS[name]
    from actuator.packs.discovery import preset_files, read_preset

    files = preset_files()
    if name in files:
        return read_preset(files[name], name)
    raise KeyError(
        f"unknown guardrail preset {name!r}; shipped presets are {sorted(PRESETS)} "
        f"and no installed pack provides it"
    )


def apply_presets(
    recipe: Mapping[str, Any],
    names: Sequence[str],
    *,
    resolved: Mapping[str, Preset] | None = None,
) -> dict[str, Any]:
    """Merge presets into a recipe. Returns a new recipe; the input is untouched.

    A collision is a hard error rather than a silent overwrite: two definitions of
    one controller is exactly the ambiguity the single-writer rule exists to
    prevent, and a preset quietly replacing a hand-written guardrail would be the
    worst possible way to find that out.

    ``resolved`` lets a caller that already resolved the names (the compiler's
    `_resolved_guardrails`) hand the objects over rather than resolving twice —
    a registry preset resolves by reading a file, and two reads of one file are
    two chances for it to differ.
    """
    out = copy.deepcopy(dict(recipe))
    for section in ("signals", "knobs", "controllers"):
        out.setdefault(section, {})
    for name in names:
        p = resolved[name] if resolved is not None else preset(name)
        for section, block in (
            ("signals", p.signals),
            ("knobs", p.knobs),
            ("controllers", p.controllers),
        ):
            for key, value in block.items():
                existing = out[section].get(key)
                if existing is not None and existing != value:
                    raise ValueError(
                        f"preset {name!r} defines {section}.{key!r}, which the recipe "
                        f"already defines differently. Rename one, or drop the preset "
                        f"and configure it by hand -- silently overwriting a "
                        f"hand-written guardrail with a preset is not a merge."
                    )
                out[section][key] = copy.deepcopy(value)
    return out
