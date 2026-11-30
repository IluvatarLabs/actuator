"""Appliance recipe -> AHC recipe (``actuator.contract.build``).

**Compile down; never re-implement.** What this module emits is the ordinary
mapping the contract loader consumes — same keys, same semantics,
same refusals. The appliance is an AHC host like any other, and that is
a property of the wiring rather than a claim in a docstring precisely because the
document that reaches ``build()`` from here is indistinguishable from one written
by hand.

**The origin map is the other half of the job.** The contract refuses in its own
vocabulary: *"controller 'anchor' reads signal 'probe/drift', which is not in the
declared read surface"*. Every symbol in that sentence is one the compiler
invented. :attr:`CompiledRecipe.origin` records which appliance key produced each
emitted controller, signal and knob, and :meth:`CompiledRecipe.explain` runs a
preflight report back through it, so the operator is told about
``preserve[0].sensor`` — the thing they typed.

**Setpoint resolution happens exactly once.** A ``relative`` setpoint
cannot be resolved from the document: it needs a measured reference. The contract
loader refuses one outright (``loader._setpoint``) so the resolution cannot
happen anywhere by accident. Here the split is explicit: with no ``calibration``
the setpoint compiles to a structurally valid placeholder and the controller is
listed in :attr:`CompiledRecipe.unresolved`; with one, it resolves and the list is
empty. ``actuator validate`` reports the first state; :mod:`actuator.recipes.flows`
produces the second, after SETPOINT_CAL.

**Gain resolution follows the same boundary.** A gain-less loop compiles as a
disabled placeholder for plantless validation. ``flows.calibrate`` may recompile
it with an ``identified_gains`` mapping, but only after the ordinary AHC tuner has
recorded a shadow ``set_gains`` counterfactual at the AUTHORIZE evidence tier.
Operator-declared gains remain a separate override source; the compiler refuses
to let the two sources collide.
"""

from __future__ import annotations

import copy
import difflib
import json
import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.spec import HELDOUT, LM_EVAL
from actuator.recipes.presets import PRESETS, Preset, apply_presets, preset
from actuator.recipes.schema import (
    _BETA_KINDS,
    SENSOR_GRAMMAR,
    ApplianceRecipe,
    ControllerSpec,
    PreserveEntry,
    SensorBinding,
    leverage_of,
    leverage_property_class,
)

__all__ = [
    "OWNED_TRAINER_ARGS",
    "CompileError",
    "CompiledRecipe",
    "compile_recipe",
    "trainer_args_problem",
]


class CompileError(ActuatorRefusal, ValueError):
    """The recipe is well-formed but cannot become a control system.

    Distinct from ``RecipeValidationError`` (the document is malformed) and from
    ``RecipeError`` (the contract cannot assemble the emitted document). This is
    the layer in between: everything that is refusable while still knowing which
    appliance key is responsible.
    """


#: Readings that are `nan` until their sensor arms, and for how many steps. A
#: stage whose input is non-finite is HELD, and the kernel halts the run after
#: enough consecutive holds -- so the hold budget has to outlast the warm-up, and
#: it is derived from this table rather than restated as a constant.
_SENSOR_WARMUP: dict[str, int] = {"stability/grad_zscore": 25}


def _hold_budget_for_wires(wires: Any, *, default: int = 25) -> int:
    warmups = [_SENSOR_WARMUP[wire] for wire in wires if wire in _SENSOR_WARMUP]
    return max(default, max(warmups) + 5) if warmups else default


def _hold_budget(recipe: ApplianceRecipe) -> int:
    """How many consecutive held ticks the kernel tolerates before halting.

    The longest warm-up any declared sensor has, plus a margin, so a sensor that
    is merely *arming* can never be mistaken for a plant that has stopped
    producing numbers. With no warming sensor declared, the kernel's own default
    stands.
    """
    declared = {
        sig
        for preset_obj in _resolved_guardrails(recipe).values()
        for sig in preset_obj.signals
    }
    declared |= {
        SENSOR_GRAMMAR[p.sensor].wire for p in recipe.preserve if p.sensor is not None
    }
    return _hold_budget_for_wires(declared)


def _resolved_guardrails(recipe: ApplianceRecipe) -> dict[str, Any]:
    """Every declared guardrail preset, resolved ONCE — shipped or registry.

    The one resolution both `_hold_budget` and `_emit_guardrails` read, so a
    REGISTRY preset declaring `stability/grad_zscore` gets the same hold budget
    as a shipped one: longer than the sensor's warm-up, never a halt at warm-up.

    Refusals carry the recipe key: an unknown name and a malformed preset FILE
    are different diagnoses (the second pack exists and provides the name; its
    bytes are what is broken), and both must exit as refusals naming
    `guardrails[i]`, never as a traceback wearing "defect in Actuator".
    """
    from actuator.packs.discovery import PresetContentError

    resolved: dict[str, Any] = {}
    for index, name in enumerate(recipe.guardrails):
        try:
            resolved[name] = preset(name)
        except PresetContentError as exc:
            raise CompileError(f"guardrails[{index}]: {exc}") from None
        except KeyError:
            raise CompileError(
                f"guardrails[{index}]: unknown preset {name!r}. Actuator ships "
                f"{sorted(PRESETS)}, and no installed pack provides it "
                f"(`actuator packs list` shows what is installed and why anything "
                f"was refused)."
            ) from None
    return resolved


_ANCHOR_TIER_SENSORS: frozenset[str] = frozenset(
    {"probe.drift/mse", "probe.drift/cosine", "probe.kl", "probe.loss"}
)
"""Registry sensors read off a **frozen-probe forward the trainer runs**.

Which is what decides that a run needs an anchored trainer, and therefore which
pack that trainer takes its probes from. Named here rather than inferred from the
wire, because ``probe/drift`` is the wire and the *variant* is the half of the
frozen grammar the wire cannot carry.

``probe.kl`` is in the set because it is a divergence measured on the same shape
of frozen probe batch, against the declared frozen teacher, and it selects its
probes from the regulated pack for the same reason: the property measured and the
property preserved are the same prompts. ``probe.loss`` is the model's own
next-token loss on the anchor's probes, read off the logits of the same forward the
drift is read from, so a loop regulating it anchors on its own pack likewise."""

_LAW_KINDS: dict[str, str] = {"pi": "pi", "p": "pi"}
"""Recipe law name -> contract stage kind.

``p`` and ``pi`` are the *same kernel stage*: with ``k_i == 0`` the node runs
Åström & Hägglund's incremental P (2006, Fig. 13.11B,
``delta = k_p*e + u_b - u_{t-1}``), a P controller, and the kernel treats
``k_p == k_i == 0`` as disabled. What differs is the **name the operator declared
and the receipt prints**, and the schema refuses a mismatch between the name and
the gains in either direction. The laws
`nupi`, `stooke_pid`, `threshold` and `rebalance` are runtime Pack laws, chosen with
``packs.<id>.law``; under ``controllers.<id>.law`` the schema's closed `Literal`
refuses them at the document rather than here."""

#: Which knobs bind on which transform is declared once, in
#: `actuator.recipes.backends`, beside the signals and verbs it belongs with, and
#: `_refuse_unmatched_capabilities` reads it there -- so a knob added to the host
#: has one place to be declared rather than two that a test has to keep in
#: agreement.


@dataclass(frozen=True)
class CompiledRecipe:
    """An AHC recipe, plus the map back to the document that produced it."""

    config: dict[str, Any]
    origin: dict[str, str]
    recipe: ApplianceRecipe
    sensors: dict[str, SensorBinding]
    """Wire signal name -> the registry binding a recipe named it by. The receipt
    prints both names."""

    probes: tuple[str, ...] = ()
    """Every probe pack this run must score, in declaration order."""

    invariants: tuple[str, ...] = ()
    """The subset whose setpoint is an invariant — what the ship-gate
    blocks an export on."""

    regulated_probe: str | None = None
    """The probe pack the anchor tier anchors on, resolved **once**, here.

    Derived over every assembled loop, a guardrail preset's included, and
    ``actuator.adapters.trl.appliance`` reads it rather than iterating
    ``recipe.controllers`` (the OPERATOR-declared loops only), so the compiler and
    the builder cannot disagree about which controllers exist."""

    steered: tuple[str, ...] = ()
    """The probe packs a controller actively regulates, in declaration order.

    The ship-gate certifies on **held-out** prompts, so this set and :attr:`invariants`
    have to be disjoint and :func:`_resolve_steering` checks that they
    are. Recorded rather than recomputed because the receipt prints it: a reader
    should be able to see which prompts were steered against without re-deriving
    the controller-to-preserve linkage themselves."""

    unresolved: tuple[str, ...] = ()
    """Controllers whose setpoint still needs a measured reference."""

    ungained: tuple[str, ...] = ()
    """Controllers with no gains, from any source. Gains are plant-identified,
    never transferred. These compile to the kernel's own
    **disabled** controller (``k_p == k_i == 0``, ``PIController.enabled`` False)
    until bounded appliance calibration produces an AUTHORIZE-tier result."""

    gains: dict[str, dict[str, Any]] = field(default_factory=dict)
    """Controller id -> ``{k_p, k_i, source}``. The source is on the receipt
    because a gain with no provenance cannot show it was plant-identified."""

    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def needs_anchor_tier(self) -> bool:
        """Whether a DPO or SFT run needs its anchored trainer (``ActuatorDPOTrainer``,
        ``ActuatorSFTTrainer``): the backend table's one predicate
        (``BackendCapabilities.anchor_tier_needs``); compile refuses a config that needs
        it with no loop regulating a probe, and on any other transform."""
        from actuator.recipes.backends import BACKENDS

        backend = BACKENDS.get(self.recipe.transform.backend)
        return backend is not None and bool(backend.anchor_tier_needs(self.config))

    @property
    def control_omitted(self) -> bool:
        """No guardrail, controller or pack compiled: the run trains the native
        recipe with no control system attached (control is optional, including
        complete omission)."""
        return not self.config["controllers"]

    def loops(self) -> list[tuple[str, dict[str, Any], str | None]]:
        """``(controller id, block, parent selector id)`` for EVERY compiled loop.

        **The one enumeration of "which controllers exist".** Three populations
        are reachable — ``recipe.controllers`` (operator-declared),
        ``config["controllers"]`` (assembled, presets included) and the selector
        *children* a composed loop lives in — and a reader that picks the wrong
        one misses loops: a held-out check run on the operator set alone would
        never check a preset-supplied loop reading the fast PV.
        """
        return [
            (cid, dict(block), parent)
            for cid, block, parent in _assembled_loops(self.config)
        ]

    def block(self, cid: str) -> dict[str, Any] | None:
        """One controller's compiled block, wherever it ended up."""
        for found, block, _parent in self.loops():
            if found == cid:
                return block
        return None

    def anchor_binding(self) -> SensorBinding | None:
        """The sensor binding for the pack the anchor tier regulates.

        One accessor, so the appliance builder does not re-derive the
        preserve-entry linkage to get at the variant.
        """
        if self.regulated_probe is None:
            return None
        for entry in self.recipe.preserve:
            if entry.probe == self.regulated_probe and entry.sensor is not None:
                for binding in self.sensors.values():
                    if binding.registry == entry.sensor:
                        return binding
        return None

    def explain(self, report: Any) -> list[str]:
        """Render a ``PreflightReport`` in the operator's vocabulary.

        **Including the findings that carry no controller.** Four producers use
        ``controller="-"``: ``authority.window`` and ``runscope.no_journal`` (severity
        **refuse**), ``knob.unused`` and ``lint.no_host``. A lookup on
        ``origin["controllers.<id>"]`` alone could never attribute a refusal about
        a knob or a writer window to ``controllers.<id>.knob`` or ``guardrails[i]``,
        even though :attr:`origin` holds exactly that. When the controller is absent, the
        symbols the *detail* names are looked up instead; the compiler invented
        every one of them, so it knows which recipe key each came from.
        """
        lines: list[str] = []
        for finding in getattr(report, "findings", ()):
            where = self.origin.get(f"controllers.{finding.controller}")
            if where is None and finding.controller in ("-", ""):
                where = self._origin_in(str(finding.detail))
            location = where or (
                finding.controller if finding.controller not in ("-", "") else "<recipe>"
            )
            lines.append(
                f"[{finding.severity}] {location} ({finding.code}): {finding.detail}"
            )
        return lines

    def _origin_in(self, detail: str) -> str | None:
        """The appliance key for the longest emitted symbol this text names."""
        best: tuple[int, str] | None = None
        for emitted, appliance in self.origin.items():
            symbol = emitted.split(".", 1)[-1]
            if symbol and symbol in detail and (best is None or len(symbol) > best[0]):
                best = (len(symbol), appliance)
        return best[1] if best else None


def compile_recipe(
    recipe: ApplianceRecipe,
    *,
    calibration: Mapping[str, float] | None = None,
    identified_gains: Mapping[str, Mapping[str, float]] | None = None,
) -> CompiledRecipe:
    """Compile one appliance recipe. Raises :class:`CompileError` with a field path."""
    _refuse_active_without_leverage(recipe)
    _refuse_invalid_distillation_channel(recipe)
    _refuse_unwritten_system_prompt(recipe)
    _refuse_unscored_prompts(recipe)
    if recipe.budget.steps is None:
        # parse_recipe compiles budget.epochs to steps as the document is read; a recipe built
        # some other way has no step count to hand the contract.
        raise CompileError(
            "budget.epochs: not yet compiled to a step count; load the recipe from its file "
            "(actuator run, actuator validate), which counts the dataset's rows, or declare "
            "budget.steps"
        )
    problem = trainer_args_problem(recipe)
    if problem is not None:
        raise CompileError(problem)

    calibration = dict(calibration or {})
    identified_gains = {str(k): dict(v) for k, v in dict(identified_gains or {}).items()}
    probe_names = {p.probe for p in recipe.preserve}
    unknown = sorted(set(calibration) - probe_names)
    if unknown:
        raise CompileError(
            f"a calibration was supplied for {unknown}, which no preserve entry "
            f"declares (declared: {sorted(probe_names)}). Each setpoint is resolved from "
            f"the reference measured on its own probe, so a calibration is accepted only "
            f"for a probe that a preserve entry declares."
        )

    unknown_gain_targets = sorted(set(identified_gains) - set(recipe.controllers))
    if unknown_gain_targets:
        raise CompileError(
            f"identified gains name controller(s) {unknown_gain_targets}, but the recipe "
            f"declares {sorted(recipe.controllers)}. A plant result may only configure "
            f"the loop whose declared knob produced its excitation."
        )
    for cid, gains in identified_gains.items():
        where = f"identified_gains.{cid}"
        if set(gains) != {"k_p", "k_i"}:
            raise CompileError(
                f"{where}: expected exactly ['k_i', 'k_p'], got {sorted(gains)}. "
                f"Gain provenance is runtime-owned and cannot be supplied through "
                f"this calibration value."
            )
        spec = recipe.controllers[cid]
        if spec.gains is not None:
            raise CompileError(
                f"{where}: the recipe already declares controllers.{cid}.gains. A "
                f"controller has one gain source; an identified result cannot silently "
                f"replace an operator override."
            )
        k_p, k_i = float(gains["k_p"]), float(gains["k_i"])
        if spec.law != "pi" or not (math.isfinite(k_p) and math.isfinite(k_i)):
            raise CompileError(
                f"{where}: the shipped RLS+SIMC path authorizes finite PI gains, got "
                f"law={spec.law!r}, k_p={k_p!r}, k_i={k_i!r}."
            )
        if k_p < 0.0 or k_i <= 0.0:
            raise CompileError(
                f"{where}: SIMC must produce k_p >= 0 and k_i > 0 for a law named "
                f"'pi', got k_p={k_p}, k_i={k_i}."
            )

    config: dict[str, Any] = {
        # The AHC graph alone is not the full appliance configuration: model,
        # dataset, transformation and the actual document path would otherwise
        # vanish before the contract computes its config hash. Retain the strict,
        # validated source shape as inert provenance; the loader does not execute
        # from this copy.
        "appliance": recipe.model_dump(mode="json"),
        "run": {
            "id": recipe.run.id,
            "seed": recipe.run.seed,
            # The recipe-level envelope of the declared (pressure, property)
            # pairs, not the transform's sensor-less fallback: the contract door
            # consumes one scalar and this is the value the per-loop gates above
            # were enforced against (the derivation lives on the model that holds
            # both halves).
            "objective_leverage": recipe.objective_leverage,
        },
        "budget": {"total_optimizer_steps": recipe.budget.steps},
        # DERIVED from the sensor's own warm-up, not a second constant that
        # happens to sit beside it. `GradNormTracker` emits `nan` for its first
        # `warmup_steps` readings (it is collecting raw norms to seed the mean),
        # a `nan` input HOLDS the stage rather than breaching it, and the kernel
        # escalates to a live, non-shadowable halt after `max_consecutive_holds`
        # consecutive holds. Were both 25, `spike_zscore` and `two_tier_restart`
        # would halt every healthy run of 25 steps or more at step 24,
        # one step before the sensor arms: two numbers that have to differ.
        "non_finite": {"max_consecutive_holds": _hold_budget(recipe)},
        "signals": {},
        "knobs": {},
        "controllers": {},
    }
    if recipe.cost_ceiling is not None:
        # The compiled document carries a declared ceiling as `as_dict()`, so the
        # derived `max_hourly_usd` and `shutdown_minutes` ride along from the one
        # derivation in cloud.cost. Nothing in this tree reads them back: compute
        # is local and nothing here spends. ABSENT when undeclared: absence is a
        # refusal to spend, never a null that reads as "unlimited".
        config["cost_ceiling"] = recipe.cost_ceiling.as_dict()
    origin: dict[str, str] = {}
    sensors: dict[str, SensorBinding] = {}

    # Order matters and is load-bearing. The guardrail presets are the *base*: they
    # are shipped, self-consistent fragments, and a preset that declares
    # `probe/drift` has already decided that signal's reduce mode and qualification
    # flag. Emitting the compiled signals first would make the two declarations
    # collide on a key the compiler had added, and `apply_presets` would refuse the
    # merge. So presets land first and the compiled signals *enrich* them.
    _refuse_unknown_probe_packs(recipe)
    config = _emit_guardrails(recipe, config, origin)
    _emit_signals(recipe, config, origin, sensors)
    unresolved, ungained, gains, notes = _emit_controllers(
        recipe, config, origin, calibration, identified_gains
    )
    config = _emit_runtime_packs(recipe, config, origin)
    # After the controllers are emitted, so the enumeration sees composed
    # selector children as well as top-level loops.
    steered, regulated_probe = _resolve_steering(recipe, config, sensors)
    unresolved = _pending_setpoints(recipe, config, unresolved, calibration)

    # Everything the backend cannot supply is refused HERE -- at compile, which is
    # what `actuator validate` runs and what `actuator run` runs before it spends
    # anything: not inside `attach` after a model load, a probe-generation pass and
    # a reference-cache write.
    _refuse_unmatched_capabilities(recipe, config, origin, regulated=regulated_probe)

    return CompiledRecipe(
        config=config,
        origin=origin,
        recipe=recipe,
        sensors=sensors,
        probes=tuple(p.probe for p in recipe.preserve),
        invariants=tuple(p.probe for p in recipe.preserve if p.setpoint.is_invariant),
        steered=steered,
        regulated_probe=regulated_probe,
        unresolved=unresolved,
        ungained=ungained,
        gains=gains,
        notes=notes,
    )


def _emit_runtime_packs(
    recipe: ApplianceRecipe,
    config: dict[str, Any],
    origin: dict[str, str],
) -> dict[str, Any]:
    """Lower Pack selectors through the contract's one Pack-to-AHC boundary."""
    if not recipe.packs:
        return config

    selectors: dict[str, dict[str, Any]] = {}
    for controller_id, spec in recipe.packs.items():
        row: dict[str, Any] = {"name": spec.name}
        for field_name in ("law", "mode", "setpoint", "phases"):
            value = getattr(spec, field_name)
            if value is not None:
                row[field_name] = list(value) if field_name == "phases" else value
        if spec.channels:
            row["channels"] = list(spec.channels)
        if spec.cadence is not None:
            row["subscribe"] = {"cadence": spec.cadence}
        selectors[controller_id] = row

    before_controllers = set(config.get("controllers", {}))
    before_signals = set(config.get("signals", {}))
    before_knobs = set(config.get("knobs", {}))
    try:
        from actuator.contract.loader import expand_runtime_packs

        lowered = expand_runtime_packs({**config, "packs": selectors})
    except ActuatorRefusal as exc:
        raise CompileError(f"packs: {exc}") from None

    new_controllers = set(lowered.get("controllers", {})) - before_controllers

    def owner(controller_id: str) -> str:
        matches = [
            selector_id
            for selector_id in recipe.packs
            if controller_id == selector_id or controller_id.startswith(f"{selector_id}.")
        ]
        return max(matches, key=len) if matches else controller_id

    for controller_id in new_controllers:
        origin[f"controllers.{controller_id}"] = f"packs.{owner(controller_id)}"

    for knob in set(lowered.get("knobs", {})) - before_knobs:
        writers = dict(lowered["knobs"][knob]).get("writers", ())
        writer = str(dict(writers[0]).get("controller", "")) if writers else ""
        origin[f"knobs.{knob}"] = f"packs.{owner(writer)}"

    for controller_id in new_controllers:
        block = dict(lowered["controllers"][controller_id])
        for signal in block.get("signals", ()):
            if signal not in before_signals:
                origin[f"signals.{signal}"] = f"packs.{owner(controller_id)}"

    _refuse_unleveraged_active_packs(
        recipe,
        {
            controller_id: dict(lowered["controllers"][controller_id])
            for controller_id in new_controllers
        },
        owner,
    )

    non_finite = dict(lowered.get("non_finite", {}))
    non_finite["max_consecutive_holds"] = _hold_budget_for_wires(
        lowered.get("signals", {}),
        default=int(non_finite.get("max_consecutive_holds", 25)),
    )
    lowered["non_finite"] = non_finite
    return lowered


def _refuse_unleveraged_active_packs(
    recipe: ApplianceRecipe,
    pack_controllers: Mapping[str, Mapping[str, Any]],
    owner: Any,
) -> None:
    """An active Pack loop must steer a declared pair the envelope classifies adversarial.

    The pair law is keyed on what the recipe **declares**: an active Pack
    controller is admitted only when a wire it reads belongs to a sensored
    ``preserve`` entry whose (transform, property) pair classifies adversarial.
    A Pack steering a property the operator never declared preserving — or one
    the envelope does not classify adversarial — is refused, never allowed (the
    direction fails closed).
    """
    kind = recipe.transform.kind
    adversarial_wires = {
        SENSOR_GRAMMAR[entry.sensor].wire: entry.sensor
        for entry in recipe.preserve
        if entry.sensor is not None and leverage_of(kind, entry.sensor) == "adversarial"
    }
    problems: list[str] = []
    for controller_id in sorted(pack_controllers):
        block = pack_controllers[controller_id]
        if block.get("mode") != "active":
            continue
        reads = tuple(block.get("signals", ()))
        if any(wire in adversarial_wires for wire in reads):
            continue
        declared = sorted(adversarial_wires) or "none"
        problems.append(
            f"packs.{owner(controller_id)}.mode: active Pack feedback is refused — "
            f"it reads {list(reads) or 'no signals'}, and no sensored preserve "
            f"entry on transform.kind {kind!r} declares genuine objective/property "
            f"tension on those wires (declared adversarial pairs: {declared}). "
            "An installed Pack does not bypass the leverage envelope, which "
            "refuses active feedback on every pair it does not classify "
            "adversarial. Use shadow to measure or guard for safety responses."
        )
    if problems:
        raise CompileError("\n".join(problems))


# ---------------------------------------------------------------------------
# The host contract's rule, applied to the appliance: declared requirements vs declared caps
# ---------------------------------------------------------------------------


def _no_leverage_reason(kind: str, sensor: str) -> str:
    """WHY this declared (pressure, property) pair refuses active feedback.

    Each pair states its own mechanism, and none borrows another pair's reason.
    """
    property_class = leverage_property_class(sensor)
    if kind == "distill":
        return (
            "CE on instruction data and KL from an aligned teacher push the same "
            "gradient direction, so the mixing weight has nothing to trade."
        )
    if kind == "sft" and property_class == "reference_fidelity":
        return (
            "under SFT, drift from the reference can settle at a low level while "
            "capability keeps degrading, so a loop steering on reference fidelity "
            "has nothing to track — a sensor-selection problem, not leverage. "
            "Steering on task capability (a cascade on the task probe's loss) is the pair "
            "this envelope admits: declare sensor 'probe.loss', the model's own loss on "
            "the probe pack's prompts, which the anchor tier measures on an SFT run that "
            "trains a LoRA adapter (recipes/examples/anchored-sft-loss.yaml). Its other "
            "sensor, 'probe.task', is CLASSIFICATION-ONLY for a recipe `actuator run` "
            "trains: it rides the wire 'probe/quality', which the built-in trainer cannot "
            "produce during a run (scoring a probe pack means generating completions, and "
            "the slow task metric is never a fast PV)."
        )
    return (
        f"feedback leverage of a {kind!r} pressure against the property {sensor!r} "
        "measures is not established, and where leverage is not established the "
        "envelope refuses active feedback rather than guessing."
    )


def _refuse_active_without_leverage(recipe: ApplianceRecipe) -> None:
    """Pairs the envelope does not classify adversarial may observe; feedback may not act.

    Keyed on the declared **(training pressure, preserved property) pair**, not on
    the transform kind alone. Each active
    controller is checked against the preserve entry it regulates.
    """
    kind = recipe.transform.kind
    problems: list[str] = []
    for cid, spec in recipe.controllers.items():
        if spec.mode != "active":
            continue
        entry, _index = _linked_entry(recipe, cid, spec)
        sensor = entry.sensor
        assert sensor is not None  # _linked_entry only returns sensored entries
        if leverage_of(kind, sensor) == "adversarial":
            continue
        problems.append(
            f"controllers.{cid}.mode: active feedback is refused for the declared "
            f"pair (transform.kind {kind!r}, sensor {sensor!r}), classified as an "
            f"aligned objective/property pairing: {_no_leverage_reason(kind, sensor)}"
        )
    if problems:
        raise CompileError(
            "\n".join(problems)
            + "\nUse 'shadow' to measure or 'guard' for safety responses; active "
            "mode is available only to a declared pair the envelope classifies "
            "adversarial, and still remains subject to sensor qualification and "
            "plant-ID authorization."
        )


def _refuse_invalid_distillation_channel(recipe: ApplianceRecipe) -> None:
    """A distillation transform has one explicit, nonnegative loss channel.

    ``distill weight`` is a member of the universal scalar loss channel, and the
    weight itself is an output: recipes expose bounds, never an operating point.
    The controller's explicitly declared bounds
    therefore are the distillation-weight declaration; the lower bound is the
    physical knob's initial readback, exactly as for ``anchor.lambda``. With control
    omitted (or guardrails alone) the weight is the fixed ``training.distill_weight``
    instead; the schema refuses declaring both, so there is one source either way.
    """
    if recipe.transform.kind != "distill" or recipe.trainer_settings.distill_on_policy:
        return  # on-policy: TRL's divergence alone, no weight (the schema refuses one beside it)
    writers = [
        (cid, spec)
        for cid, spec in recipe.controllers.items()
        if spec.knob == "distill.weight"
    ]
    if not writers:
        if recipe.trainer_settings.distill_weight is not None:
            return
        raise CompileError(
            "transform.kind 'distill' needs its teacher-fidelity weight: a fixed "
            "training.distill_weight, or exactly one controller whose knob is "
            "'distill.weight' with explicit bounds. Without either this would be an "
            "SFT run wearing a distillation label."
        )
    if len(writers) > 1:
        raise CompileError(
            "controllers: transform.kind 'distill' declares multiple writers for "
            f"'distill.weight': {[cid for cid, _ in writers]}. One scalar has one "
            "owner; no multi-writer arbitration is implied."
        )
    cid, spec = writers[0]
    if "bounds" not in spec.model_fields_set:
        raise CompileError(
            f"controllers.{cid}.bounds: distill.weight needs explicit weight bounds. "
            "The schema default belongs to generic controllers; treating it as a "
            "declared distillation weight would invent the scientific operating "
            "envelope."
        )
    if spec.bounds[0] < 0.0:
        raise CompileError(
            f"controllers.{cid}.bounds: distill.weight must be nonnegative, got "
            f"{list(spec.bounds)}. A negative coefficient rewards divergence from "
            "the frozen teacher and is not knowledge distillation."
        )


def _refuse_unwritten_system_prompt(recipe: ApplianceRecipe) -> None:
    """``transform.system_prompt`` is written into the rows by the data step, which records it
    in ``split.json``, and nothing downstream adds it again; on rows it did
    not write, the key would be accepted and trained without."""
    wanted = recipe.transform.system_prompt
    if wanted is None:
        return
    from actuator.data.rows import split_parts

    parts = split_parts(recipe.transform.dataset or "")
    recorded = None
    if parts is not None:
        try:
            record = json.loads((parts["train"].parent / "split.json").read_text(encoding="utf-8"))
            recorded = record.get("system_prompt") if isinstance(record, dict) else None
        except (OSError, ValueError):
            recorded = None
    if recorded != wanted:
        raise CompileError(
            "transform.system_prompt: the system prompt is written into the rows when `actuator "
            "train` splits them, and transform.dataset is not a split written with this one, so "
            "the run would train without it. Train with `actuator train DATA --system-prompt "
            "TEXT`, or drop the key"
        )


def _refuse_unscored_prompts(recipe: ApplianceRecipe) -> None:
    """On-policy distillation judged on ``heldout`` over prompts without answers needs
    ``transform.reward``: the held-out check scores those rows' answers by a reward
    (``eval.heldout.METRICS``), as GRPO's, and the trainer reads none. Refused here, before the
    untouched model answers the unseen rows; the rows are read as the gate reads them
    (``eval.heldout.unseen``)."""
    if (
        recipe.transform.kind != "distill"
        or not recipe.trainer_settings.distill_on_policy
        or recipe.transform.reward is not None
        or HELDOUT not in {entry.probe for entry in recipe.preserve}
    ):
        return
    from actuator.eval.heldout import METRICS, unseen

    found = unseen(recipe.transform.dataset)  # None: not a split, which flows refuses
    if found is None or METRICS[found[0]] != "reward":
        return
    raise CompileError(
        "transform.reward: your unseen rows are prompts without answers, and the check of "
        "on-policy distillation on them (heldout) scores the trained model's answers with a "
        "reward, which this recipe does not name. Add a reward (--reward with actuator train, "
        "or transform.reward: a probe pack, trl:accuracy_reward or file.py:function), or give "
        "rows with answers (prompts with completions), which the check scores by how likely the "
        "model finds each answer",
        code="reward_needed",
        facts={"key": "transform.reward"},
        remedies=({"choose": "reward"}, {"choose": "data"}),
    )


def _refuse_unknown_probe_packs(recipe: ApplianceRecipe) -> None:
    """``preserve[i].probe`` must name ``heldout``, ``lm-eval:<task>`` (the grammar of
    :mod:`actuator.eval.spec`, which scores them) or a pack that exists, and
    ``transform.reward`` must parse (``actuator.probes.reward.spec_problem``, whose sentence
    names the key).

    Unchecked, ``probe: no-such-pack`` would validate clean and be reported as a
    ship-gate invariant, and the ``KeyError`` would arrive from
    ``probes/__init__.py`` at run time, as a traceback, after the flow had started.
    """
    from actuator.probes import PACK_NAMES

    for index, entry in enumerate(recipe.preserve):
        where = f"preserve[{index}].probe"
        if entry.probe == HELDOUT or entry.probe.startswith(LM_EVAL):
            if entry.probe == LM_EVAL:
                raise CompileError(
                    f"{where}: {LM_EVAL} names no task; write {LM_EVAL}<task>, a task "
                    f"lm-evaluation-harness lists (for example {LM_EVAL}gsm8k)."
                )
            if entry.sensor is not None:
                raise CompileError(
                    f"preserve[{index}].sensor: a sensor steers on a probe pack's prompts "
                    f"while the run trains, and {entry.probe!r} is scored at the ends of the "
                    f"run only. Put the sensor on a pack's entry, or drop it."
                )
            continue
        if entry.probe not in PACK_NAMES:
            raise CompileError(
                f"{where}: unknown evaluation {entry.probe!r}. Write {HELDOUT} (your own "
                f"unseen rows), {LM_EVAL}<task>, or a shipped pack: {list(PACK_NAMES)}. "
                f"What does not exist cannot be scored, so a property declared against it is "
                f"a property nobody is preserving."
            )
    reward = recipe.transform.reward
    if reward is not None:
        from actuator.probes.reward import spec_problem

        problem = spec_problem(reward)
        if problem is not None:
            raise CompileError(problem)


_BY_TRAINING = (
    "learning_rate", "max_length", "per_device_train_batch_size", "gradient_accumulation_steps",
    "beta", "packing", "optim", "gradient_checkpointing", "use_liger_kernel",
    "activation_offloading", "padding_free", "assistant_only_loss", "weight_decay",
    "lr_scheduler_type", "use_vllm", "vllm_mode",
)
OWNED_TRAINER_ARGS: dict[str, str] = {
    **{name: f"training.{name}" for name in _BY_TRAINING},
    **{
        name: f"training.{name}"
        for name in ("save_steps", "save_total_limit", "resume_from_checkpoint", "report_to")
    },
    "chat_template_path": "training.chat_template",
    "max_completion_length": "training.max_length (the longest generated completion)",
    "reward_weights": "transform.reward (each entry's =weight)",
    "warmup_steps": "training.warmup_ratio",
    "warmup_ratio": "training.warmup_ratio",
    "max_steps": "budget.steps",
    "num_train_epochs": "budget.epochs",
    "seed": "run.seed",
    "output_dir": "report (Actuator keeps the run's files in the report directory)",
    "use_cpu": "training.device",
    "dataloader_pin_memory": "training.device",
    "bf16": "training.dtype",
    "fp16": "training.dtype",
    "liger_kernel_config": (
        "training.use_liger_kernel (the actuator and unsloth engines set which of Liger's "
        "kernels it applies)"
    ),
    "save_strategy": "training.save_steps and training.select_best",
    **dict.fromkeys(
        ("eval_strategy", "eval_steps", "load_best_model_at_end", "metric_for_best_model",
         "greater_is_better"),
        "training.select_best (Actuator evaluates only to keep the best checkpoint)",
    ),
    **dict.fromkeys(
        ("logging_steps", "logging_strategy", "logging_first_step", "disable_tqdm"),
        "Actuator's progress log (metrics.jsonl and the live progress line)",
    ),
}
"""The TRL config fields a recipe already sets, each with the recipe key that sets it: the
keys the appliance's trainer arguments write (``adapters/trl/appliance.trainer_arguments`` and
each method's builder), so ``trainer_args`` never overrides one. ``beta`` is owned only where
``training.beta`` exists (:data:`actuator.recipes.schema._BETA_KINDS`): on-policy
distillation's ``DistillationConfig.beta`` (its divergence) is passed through."""

_LOADED_BY_ACTUATOR = ("model_init_kwargs", "trust_remote_code")
"""TRL config fields read only when TRL loads the model from its name: Actuator hands the
trainer a loaded model (``model``, ``quantization``, ``training.dtype``, ``model_args``), so
they would do nothing there; ``model_args`` is where they go."""

_OWNED_ON_KIND: dict[str, dict[str, str]] = {
    # The distillation tier builds SFTConfig with loss_type="nll" and Liger off, because its KL
    # reads the student's ordinary logits (adapters/trl/appliance.py _distill).
    "distill": {"loss_type": "transform.kind: distill (its KL needs TRL's plain nll loss)"},
}
_OWNED_ON_POLICY: dict[str, str] = {
    # DistillationConfig's own fields that the on-policy builder sets from the recipe
    # (adapters/trl/methods.py); it has no loss_type.
    "temperature": "transform.temperature",
    "teacher_model_name_or_path": "transform.teacher_model",
    "teacher_model_revision": "transform.teacher_model (its @revision)",
}


def trainer_args_problem(
    recipe: ApplianceRecipe,
    fields: Collection[str] | None = None,
    *,
    config: str = "the TRL config",
) -> str | None:
    """Why ``recipe.trainer_args`` cannot be passed to the TRL config, or ``None``.

    Always: a key the recipe already sets is refused, naming the recipe key that sets it
    (:data:`OWNED_TRAINER_ARGS`), and the model-loading keys TRL reads only when it loads the
    model itself (``model_init_kwargs``, ``trust_remote_code``). With ``fields``, the
    installed config's field names (``{f.name for f in dataclasses.fields(SFTConfig)}``;
    ``config`` names that class): a name it does not have is refused with the closest ones it
    does (``difflib.get_close_matches``). ``compile_recipe`` checks ownership (the recipe tier
    imports no TRL); the TRL adapter checks the names against the installed config before
    anything is spent."""
    if recipe.transform.kind == "distill" and recipe.trainer_settings.distill_on_policy:
        owned = {**OWNED_TRAINER_ARGS, **_OWNED_ON_POLICY}
    else:
        owned = {**OWNED_TRAINER_ARGS, **_OWNED_ON_KIND.get(recipe.transform.kind, {})}
    if recipe.transform.kind not in _BETA_KINDS:
        del owned["beta"]  # no training.beta here, so the config's own beta is the user's
    problems = [
        f"trainer_args.{key}: set by {owned[key]}; set it there (each setting has one home in "
        f"a recipe)"
        for key in recipe.trainer_args
        if key in owned
    ]
    problems += [
        f"trainer_args.{key}: would have no effect, because Actuator loads the model itself "
        f"(from model:, quantization: and training.dtype) and hands TRL the loaded model; "
        f"model_args takes the arguments of the model's loading"
        for key in recipe.trainer_args
        if key in _LOADED_BY_ACTUATOR
    ]
    if fields is not None:
        known = set(fields)
        for key in recipe.trainer_args:
            if key in owned or key in known or key in _LOADED_BY_ACTUATOR:
                continue
            close = difflib.get_close_matches(key, sorted(known), n=3)
            hint = f"; did you mean {' or '.join(close)}?" if close else ""
            problems.append(f"trainer_args.{key}: {config} has no setting of that name{hint}")
    return "; ".join(problems) or None


def _refuse_unmatched_capabilities(
    recipe: ApplianceRecipe,
    config: Mapping[str, Any],
    origin: Mapping[str, str],
    *,
    regulated: str | None = None,
) -> None:
    """Match every emitted requirement against what the backend declares.

    The host contract's rule (hosts declare capabilities, controllers declare
    requirements, and preflight matches the two), applied one layer up, where the origin
    map still exists and the operator's own key can be named. Three requirements are
    checkable from the document alone: which **signals** a run must supply, which
    **verbs** a controller escalates to, and which **knobs** bind on this
    transform. Every refusal here names the appliance key that caused it and is
    reached identically by ``validate`` and by ``run``.

    **Every blocker at once, not the first one.** ``probe_cliff`` needs a
    rollback-declaring host and the unsupplied ``probe/quality`` signal; naming
    only one would point the operator at the wrong thing. Fixing one and
    re-running to discover the next is the loop a strict loader exists to
    remove, and ``RecipeValidationError`` already reports a whole document's
    problems in one pass.
    """
    from actuator.recipes.backends import ANCHOR_TRANSFORMS, BACKENDS, verbs_of

    backend = BACKENDS.get(recipe.transform.backend)
    if backend is None:
        # NOT a silent skip. Adding a backend to the schema's Literal and to
        # compile's allowlist without a BACKENDS row would make every requirement
        # pass unchecked -- a false ACCEPT by omission, on the mechanism whose
        # whole purpose is to prevent them.
        raise CompileError(
            f"transform.backend: {recipe.transform.backend!r} has no capability "
            f"row in actuator.recipes.backends, so nothing this recipe declares "
            f"could be matched against it. Declared backends: {sorted(BACKENDS)}. "
            f"Accepting the recipe here would be a pass granted by an absent check."
        )
    transform = recipe.transform.kind
    problems: list[str] = []

    for cid, block in dict(config.get("controllers", {})).items():
        if backend.name != "trl" or not (
            block.get("kind") == "pi"
            and block.get("measurement") == "signal:stability/grad_zscore"
            and block.get("knob") == "optim.max_grad_norm"
        ):
            continue
        where = origin.get(f"controllers.{cid}", f"controllers.{cid}")
        problems.append(
            f"{where}: controller {cid!r} is a gradient-spike clip steering PI, "
            f"but the built-in trainer cannot supply qualified correlation "
            f"evidence for stability/grad_zscore or promote that PI to active after "
            f"that evidence is validated. A preset name is not a safety boundary: "
            f"the shipped signal is unqualified and the PI remains at guard, so its "
            f"writes cannot actuate; accepting this recipe would reduce the advertised "
            f"clip-tighten -> halt ladder to a halt-only guardrail. Use the lower-level "
            f"contract only after supplying genuine qualification evidence and explicit "
            f"active mode, or drop the preset."
        )

    # The anchor tier's reference differs by method, and so does what it refuses: the
    # anchored DPO trainer trains full weights against the reference model the run loads,
    # snapshotted when it is built; the anchored SFT trainer trains a LoRA adapter against
    # the same model with the adapter disabled, snapshotted at its first measurement
    # through the model the readings use (actuator.adapters.trl.trainers).
    needs = backend.anchor_tier_needs(config) if transform in ANCHOR_TRANSFORMS else []
    if needs and transform == "dpo" and recipe.lora is not None:
        problems.append(
            f"lora: {', '.join(needs)} need the DPO anchor tier, which trains the "
            f"full-weight policy against its frozen reference; LoRA applies to TRL's own "
            f"DPOTrainer, a DPO run whose loops need no anchor tier"
        )
    if needs and transform == "sft" and recipe.lora is None:
        problems.append(
            f"lora: {', '.join(needs)} need the SFT anchor tier, which takes its frozen "
            f"reference from the model itself with its LoRA adapter disabled, as TRL takes "
            f"an adapter's reference, and full-weight SFT has no frozen copy of the model to "
            f"compare against. Add lora: {{}} (every default), or drop them: SFT with "
            f"guardrails alone, or with control omitted, needs none"
        )
    if needs and transform == "dpo" and getattr(recipe.training, "use_liger_kernel", False):
        problems.append(
            f"training.use_liger_kernel: {', '.join(needs)} need the DPO anchor tier, whose "
            f"frozen reference is taken on stock kernels when the trainer is built "
            f"(ActuatorDPOTrainer.__init__), while transformers applies Liger "
            f"inside train() (trainer.py:1391-1392): every drift reading would compare "
            f"Liger's kernels with stock ones, a floor at step 0 where the tier requires zero"
        )
    if needs and regulated is None:
        # The anchor tier is built from the pack a loop regulates, so
        # without one these could only reach a trainer that does not supply them.
        method = transform.upper()
        example = "anchored-dpo.yaml" if transform == "dpo" else "anchored-sft-loss.yaml"
        problems.append(
            f"{', '.join(dict.fromkeys(origin.get(key, key) for key in needs))}: "
            f"{', '.join(key.split('.', 1)[1] for key in needs)} "
            f"{'is' if len(needs) == 1 else 'are'} supplied by the {method} anchor tier, "
            f"which anchors on the probe pack a controller regulates through a "
            f"frozen-probe sensor (probe.drift or probe.loss), and no controller here "
            f"regulates one. Declare that loop (recipes/examples/{example}), or drop "
            f"them: {method} with guardrails alone, or with control omitted, needs none."
        )

    if transform == "distill" and "probe/kl" in config.get("signals", {}) and regulated is None:
        # `_distill` builds the frozen probes only for a pack a loop regulates.
        problems.append(
            f"{origin.get('signals.probe/kl', 'signals.probe/kl')}: probe.kl on 'distill' "
            "is KL to the teacher on the frozen probes of the pack a controller regulates, "
            "and no controller here regulates one, so nothing would measure it. Declare "
            "that loop, or drop the sensor."
        )

    for wire in sorted(config.get("signals", {})):
        where = origin.get(f"signals.{wire}", "<recipe>")
        why = backend.why_not(wire, transform=transform)
        if why:
            problems.append(
                f"{where}: declares the signal {wire!r}, which {backend.name!r} "
                f"cannot supply — {why}."
            )
            continue
        producer = backend.producers[wire]
        if producer.needs_actuator_clip and recipe.transform.grad_clip != "actuator":
            problems.append(
                f"{where}: {wire!r} is a gradient-magnitude reading and this recipe "
                f"leaves the clip with the trainer (transform.grad_clip: "
                f"{recipe.transform.grad_clip!r}). transformers clips at "
                f"trainer.py:1780-1781 and only then fires on_pre_optimizer_step "
                f"(:1784), the one event a callback can still read .grad at — so "
                f"every reading of {wire!r} would equal min(raw, max_grad_norm) and "
                f"the spike this guardrail exists to catch cannot appear in its own "
                f"input. Set transform.grad_clip: actuator to hand the enforcement "
                f"point to Actuator (your bound is adopted unchanged), or drop the "
                f"guardrail."
            )

    for cid, block in dict(config.get("controllers", {})).items():
        where = origin.get(f"controllers.{cid}", f"controllers.{cid}")
        missing = sorted(verbs_of(block) - backend.verbs)
        if missing:
            backend_detail = (
                " transformers has no in-place rewind, so the TRL adapter declares "
                "'rollback' only with a supervisor attached — save, stop, relaunch "
                "from the chosen checkpoint — and `actuator run` does not run one."
                if backend.name == "trl"
                else ""
            )
            problems.append(
                f"{where}: controller {cid!r} escalates to {missing}, which "
                f"{backend.name!r} does not declare as `actuator run` runs it "
                f"(declared: {sorted(backend.verbs)}).{backend_detail} A guardrail whose "
                f"escalation cannot be honoured is a guardrail on the receipt with "
                f"nothing behind it."
            )

    for knob in sorted(config.get("knobs", {})):
        where = origin.get(f"knobs.{knob}", "<recipe>")
        binding = backend.knobs.get(knob)
        if binding is None:
            problems.append(
                f"{where}: {knob!r} is not an actuatable knob on {backend.name!r}. "
                f"Shipped bindings: {sorted(backend.knobs)}. A knob the host cannot "
                f"write must not be declared, or preflight would match against a lie."
            )
        elif transform not in binding.transforms:
            problems.append(
                f"{where}: {knob!r} binds on transform.kind "
                f"{sorted(binding.transforms)} and this recipe declares "
                f"{transform!r} ({knob}: {binding.note})."
            )
        elif not binding.usable:
            # The row exists and the transform matches, and the write would still
            # mean nothing. A table that could only say "this name has a branch on
            # the host" would let `optim.lr` through validate and crash the run.
            problems.append(
                f"{where}: {knob!r} is declared on {backend.name!r} and cannot be "
                f"actuated in this build. {binding.note}"
            )

    if problems:
        raise CompileError(
            f"this recipe declares {len(problems)} requirement(s) that "
            f"{backend.name!r} cannot meet:\n"
            + "\n".join(f"  {p}" for p in problems)
            + "\nNothing was run."
        )


# ---------------------------------------------------------------------------
# The ship-gate's held-out clause, as a compile-time check
# ---------------------------------------------------------------------------


def _resolve_steering(
    recipe: ApplianceRecipe, config: Mapping[str, Any], sensors: Mapping[str, Any]
) -> tuple[tuple[str, ...], str | None]:
    """Which packs are steered against, and which one the anchor anchors on.

    Returns ``(steered probes, regulated probe)``. **One derivation, over the
    ASSEMBLED controllers**, because that is the population that actually runs.

    Export is blocked if declared invariants (e.g. tool-calling/JSON format
    adherence **on held-out prompts**) silently broke. The anchor's probes come
    from the pack the controller regulates, deliberately, so that the property
    measured and the property preserved are the same prompts. That is right for
    a *target* and unsound for an *invariant*: the gate would certify on prompts
    the controller optimised drift against — the evaluator would be the actor,
    reached through the evidence instead of the rule.

    **The check walks the assembled loops, not ``recipe.controllers``**, so a
    loop supplied by a guardrail preset is checked too: ``entropy_floor``'s
    ``anchor_track`` child reads ``signal:probe/drift`` and drives
    ``anchor.lambda``. The same pass resolves the anchor's pack, so the compiler
    and the builder cannot disagree about which controllers exist.
    """
    by_probe = {entry.probe: (i, entry) for i, entry in enumerate(recipe.preserve)}
    by_wire: dict[str, tuple[int, PreserveEntry]] = {}
    for index, entry in enumerate(recipe.preserve):
        if entry.sensor is not None:
            # No `setdefault`: `_emit_signals` refuses two entries on one wire, so
            # this mapping is total and unambiguous rather than first-wins.
            by_wire[SENSOR_GRAMMAR[entry.sensor].wire] = (index, entry)

    steered: list[str] = []
    regulated: str | None = None
    for cid, block, parent in _assembled_loops(config):
        measurement = str(block.get("measurement") or "")
        if not measurement.startswith("signal:"):
            continue
        # The RECORDED linkage first -- it is the one that honoured
        # `controllers.<id>.preserve`. The wire is the fallback, and only for
        # preset-supplied loops, which have no operator statement to honour.
        recorded = block.get("regulates")
        found = by_probe.get(str(recorded)) if recorded else by_wire.get(
            measurement.split(":", 1)[1]
        )
        if found is None:
            continue
        index, entry = found
        if entry.probe not in steered:
            steered.append(entry.probe)
        if regulated is None and entry.sensor in _ANCHOR_TIER_SENSORS:
            regulated = entry.probe
        if not entry.setpoint.is_invariant:
            continue
        where = f"controllers.{cid}" if parent is None else f"guardrails (via {parent}.{cid})"
        raise CompileError(
            f"preserve[{index}] declares {entry.probe!r} as a ship-gate invariant "
            f"(setpoint 'no-regression') AND as the fast PV that {where} steers on "
            f"(sensor {entry.sensor!r}). The ship-gate certifies on held-out prompts, and "
            f"these are not held out: the anchor's probes come from the pack the "
            f"controller regulates, so the gate would certify the run on prompts "
            f"the controller optimised against. Split them -- keep the invariant on "
            f"a pack nothing steers, and put the sensor on the pack this loop is "
            f"meant to hold."
        )
    return tuple(steered), regulated


def _pending_setpoints(
    recipe: ApplianceRecipe,
    config: Mapping[str, Any],
    declared: tuple[str, ...],
    calibration: Mapping[str, float],
) -> tuple[str, ...]:
    """Every loop whose setpoint still needs a measured reference — **all** of them.

    ``_emit_controllers`` collects only from ``recipe.controllers``; without this
    walk over the assembled loops a preset-supplied loop's pending setpoint would
    be invisible: ``calibrate`` would report that nothing needed resolving about a
    recipe that declared one, WARM and
    SETPOINT_CAL would never run, ``_stand_down_unresolved`` could never fire, and
    the loop would steer against the placeholder scales ``presets.py`` labels as
    such in its own note — a setpoint from nowhere, printed as real.
    """
    pending = list(declared)
    for cid, block, _parent in _assembled_loops(config):
        if cid in pending:
            continue
        probe = block.get("regulates")
        if probe is None:
            # A preset-supplied loop carries no recorded linkage; find its entry
            # by wire, which `_emit_signals` has made unambiguous.
            measurement = str(block.get("measurement") or "")
            if not measurement.startswith("signal:"):
                continue
            wire = measurement.split(":", 1)[1]
            match = [
                p
                for p in recipe.preserve
                if p.sensor is not None and SENSOR_GRAMMAR[p.sensor].wire == wire
            ]
            if not match:
                continue
            entry = match[0]
        else:
            entry = next(p for p in recipe.preserve if p.probe == probe)
        if entry.setpoint.kind != "relative":
            continue
        # REPLACE the preset's placeholder, which is what the preset asks for in
        # its own note: *"PLACEHOLDER SCALES, not measured defaults -- entropy
        # floors are model- and tokenizer-specific and the SETPOINT_CAL step
        # is where a real one comes from."* Reporting the loop as pending without
        # rewriting its setpoint would leave SETPOINT_CAL with nothing to write
        # into, and the loop would steer at the placeholder anyway.
        setpoint, still_pending = _resolve_setpoint(
            entry, calibration, f"guardrails (via {cid})"
        )
        block["setpoint"] = setpoint
        if still_pending:
            pending.append(cid)
    return tuple(pending)


def _assembled_loops(
    config: Mapping[str, Any],
) -> list[tuple[str, dict[str, Any], str | None]]:
    """The same enumeration as :meth:`CompiledRecipe.loops`, on **live** blocks.

    The dataclass method hands out copies, because a frozen ``CompiledRecipe``
    that lets a reader edit the config it is holding is not frozen. This one does
    not copy, so a caller that **owns** the config — it deep-copied it first — can
    edit through it. ``_stand_down_unresolved`` is that caller and is the reason
    the distinction exists rather than being a preference.
    """
    out: list[tuple[str, dict[str, Any], str | None]] = []
    for cid, block in dict(config.get("controllers", {})).items():
        out.append((cid, block, None))
        for child_id, child in dict(block.get("children", {})).items():
            out.append((child_id, child, cid))
    return out


# ---------------------------------------------------------------------------
# signals
# ---------------------------------------------------------------------------


def _emit_signals(
    recipe: ApplianceRecipe,
    config: dict[str, Any],
    origin: dict[str, str],
    sensors: dict[str, SensorBinding],
) -> None:
    _seen_on_wire: dict[str, list[int]] = {}
    for index, entry in enumerate(recipe.preserve):
        if entry.sensor is None:
            continue
        binding = SENSOR_GRAMMAR[entry.sensor]
        where = f"preserve[{index}].sensor"
        existing = sensors.get(binding.wire)
        if existing is not None and existing.registry == binding.registry:
            # ONE WIRE, ONE PRESERVE ENTRY. The variant collision below is
            # refused and so is the *same-sensor* duplicate: it would leave "which
            # entry does this loop regulate" genuinely ambiguous -- and two
            # derivations of it could disagree, so the held-out check would run
            # on an entry no controller regulates.
            #
            # This is compile's rule and not the schema's: whether two entries can
            # coexist is a fact about the WIRE namespace, which SENSOR_GRAMMAR
            # defines and this function already owns (the variant check below is
            # the same rule). Putting half of it in the schema would be a second
            # derivation, one layer up.
            first = _seen_on_wire[binding.wire][0]
            raise CompileError(
                f"{where}: preserve[{first}] already declares {entry.sensor!r}, and "
                f"one wire signal ({binding.wire!r}) carries one reading. Two "
                f"entries on it leave 'which property does this loop regulate' "
                f"ambiguous, and a controller naming either would be steering a "
                f"number the other entry's setpoint is also being judged against."
            )
        if existing is not None and existing.registry != binding.registry:
            raise CompileError(
                f"{where}: {entry.sensor!r} and {existing.registry!r} are two variants "
                f"of one wire signal ({binding.wire!r}). A run can only measure it one "
                f"way, and letting the later declaration win would silently change what "
                f"the earlier preserve entry is regulating."
            )
        sensors[binding.wire] = binding
        _seen_on_wire.setdefault(binding.wire, []).append(index)
        # A guardrail preset may already have declared this signal. Its
        # declaration wins on reduce mode, and on `qualified` UNLESS the recipe
        # supplies qualification evidence for this entry -- `_signal()` in
        # presets.py explains at length why a guardrail's own input is
        # deliberately left unqualified, and a declared
        # `preserve[].qualification` is the operator producing exactly the
        # evidence that assumption lacked (the block below raises it).
        # What the recipe always adds is the variant, the half of the
        # frozen naming grammar the wire name cannot carry.
        spec = dict(
            config["signals"].get(
                binding.wire,
                {"mode": "host", "reduce": "mean", "unit": binding.unit, "qualified": False},
            )
        )
        spec["variant"] = binding.variant
        declared_qualification = entry.qualification
        if declared_qualification is not None:
            # The recipe carries the gate's EVIDENCE, never its verdict: the
            # declared artifact is re-verified (innovations + plant binding) by
            # refuse_before_spending and again at host preflight, so a foreign
            # or vacuous artifact refuses before compute.
            # A pinned declaration is dumped to a plain mapping: the gate reads
            # a JSON-shaped document, and a pydantic model arriving there is
            # neither a string nor a Mapping, so it would fall through the
            # reference forms and be refused as a malformed INLINE declaration —
            # a refusal naming the wrong thing.
            spec["qualified"] = True
            spec["qualification"] = {
                "samples": (
                    declared_qualification
                    if isinstance(declared_qualification, str)
                    else declared_qualification.model_dump(mode="json")
                )
            }
        config["signals"][binding.wire] = spec
        origin[f"signals.{binding.wire}"] = where


# ---------------------------------------------------------------------------
# guardrails
# ---------------------------------------------------------------------------


def _emit_guardrails(
    recipe: ApplianceRecipe, config: dict[str, Any], origin: dict[str, str]
) -> dict[str, Any]:
    # Shipped presets first, then the registry — `_resolved_guardrails`
    # is the one resolution point (shared with `_hold_budget`), so a pip-installed
    # controller-preset pack is nameable here with no second lookup path to drift.
    resolved: dict[str, Preset] = _resolved_guardrails(recipe)
    before = set(config["controllers"])
    merged = apply_presets(config, list(recipe.guardrails), resolved=resolved)
    for index, name in enumerate(recipe.guardrails):
        for cid in resolved[name].controllers:
            if cid not in before:
                origin[f"controllers.{cid}"] = f"guardrails[{index}]"
        for signal in resolved[name].signals:
            origin.setdefault(f"signals.{signal}", f"guardrails[{index}]")
        for knob in resolved[name].knobs:
            origin.setdefault(f"knobs.{knob}", f"guardrails[{index}]")
    return merged


# ---------------------------------------------------------------------------
# controllers
# ---------------------------------------------------------------------------


def _emit_controllers(
    recipe: ApplianceRecipe,
    config: dict[str, Any],
    origin: dict[str, str],
    calibration: Mapping[str, float],
    identified_gains: Mapping[str, Mapping[str, float]],
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, dict[str, Any]], tuple[str, ...]]:
    unresolved: list[str] = []
    ungained: list[str] = []
    gain_record: dict[str, dict[str, Any]] = {}
    notes: list[str] = []
    for cid, spec in recipe.controllers.items():
        where = f"controllers.{cid}"
        entry, index = _linked_entry(recipe, cid, spec)
        binding = SENSOR_GRAMMAR[entry.sensor]  # type: ignore[index]
        slot = selector_slot_for(config, cid, spec, binding.wire)
        if slot is None:
            _check_knob_is_unclaimed(config, origin, cid, spec)

        setpoint, pending = _resolve_setpoint(entry, calibration, where)
        if pending:
            unresolved.append(cid)
            notes.append(
                f"{where}: setpoint {entry.setpoint.text!r} is pending SETPOINT_CAL "
                f"against probe {entry.probe!r}"
            )

        # Gains are plant-identified, never transferred (plant-ID gate before
        # active mode). A literal fallback constant would be a transferred
        # gain, so an undeclared loop first compiles to the kernel's own DISABLED
        # controller (`PIController.enabled` is false at k_p == k_i == 0). The only
        # runtime-owned route back in is `identified_gains`, populated after the
        # appliance's bounded PRBS -> RLS -> SIMC pass records AUTHORIZE. An
        # operator declaration remains an override with distinct provenance.
        identified = identified_gains.get(cid)
        if spec.gains is None and identified is None:
            k_p, k_i, source = 0.0, 0.0, "none — not identified, not declared"
            ungained.append(cid)
            notes.append(
                f"{where}.gains: not declared; the controller compiles disabled until "
                f"calibrate runs bounded PRBS -> RLS -> SIMC and the AUTHORIZE gate."
            )
        elif identified is not None:
            k_p = float(identified["k_p"])
            k_i = float(identified["k_i"])
            source = "plant-identified (PRBS + RLS + SIMC; AUTHORIZE)"
            notes.append(
                f"{where}.gains: supplied by this run's bounded PRBS -> RLS -> SIMC "
                f"calibration after the AUTHORIZE plant-ID gate passed."
            )
        else:
            assert spec.gains is not None
            k_p, k_i, source = spec.gains.k_p, spec.gains.k_i, "operator-supplied"
        gain_record[cid] = {"k_p": k_p, "k_i": k_i, "source": source, "law": spec.law}
        lo, hi = spec.bounds
        block = {
            # The declared law selects the stage kind through `_LAW_KINDS`, a table
            # rather than a constant so `law` is genuinely read: a controller's `pi`
            # and `p` both select the kernel's PI stage (the other laws are Pack
            # laws, chosen under `packs:`), and a literal would leave `law` unread.
            "kind": _LAW_KINDS[spec.law],
            "mode": spec.mode,
            "measurement": f"signal:{binding.wire}",
            "knob": spec.knob,
            "k_p": k_p,
            "k_i": k_i,
            "bounds": [lo, hi],
            "slew": (hi - lo) / 20.0,
            # This codebase's convention, stated at ``ResolvedSetpoint.error``, is
            # error = measurement - value, so a *direct*-acting controller raises
            # its output as the PV rises -- which is what a preservation loop needs,
            # since raising the penalty is how drift comes down. Inverted from
            # common process-control naming, on purpose.
            "action": "direct",
            "setpoint": setpoint,
            # The one user-declared cadence: this loop's
            # measurement is what a cadence buys more of, so its rate is the
            # operator's to declare.
            "subscribe": {"cadence": spec.cadence},
            # THE linkage, recorded on the loop that owns it. `_linked_entry`
            # honours `controllers.<id>.preserve`; a per-wire re-derivation
            # elsewhere could not, and the two would disagree whenever an operator
            # named an entry that is not first on its wire.
            "regulates": entry.probe,
        }
        if slot is None:
            config["controllers"][cid] = block
            writer: dict[str, Any] = {"controller": cid}
            config["knobs"].setdefault(
                spec.knob,
                {
                    "min": lo,
                    "max": hi,
                    "max_delta": (hi - lo) / 20.0,
                    "default": lo,
                    "writers": [writer],
                },
            )
        else:
            # Composition, not collision: this loop becomes the override
            # selector's child. `kind`, `mode` and `knob` are the SELECTOR's --
            # it owns the knob, it decides the arbitration, and a child carrying
            # a second mode would be a second answer to "is this loop allowed to
            # act". Everything the operator actually declared about the loop
            # (law, gains, bounds, slew, action, setpoint) rides across.
            selector_id, child_slot = slot
            selector = config["controllers"][selector_id]
            selector["children"] = dict(selector.get("children", {}))
            selector_subscription = dict(selector.get("subscribe") or {})
            selector_cadence = str(selector_subscription.get("cadence", "1step"))
            if spec.cadence != selector_cadence:
                raise CompileError(
                    f"{where}.cadence is {spec.cadence!r}, but the override selector "
                    f"{selector_id!r} owns cadence {selector_cadence!r}. A selector's "
                    f"children are evaluated on its tick; a child cadence would be "
                    f"ignored. Match {where}.cadence to {selector_cadence!r}, or drop "
                    f"the selector preset."
                )
            for existing_id, existing_child in selector["children"].items():
                child_subscription = dict(existing_child.get("subscribe") or {})
                child_cadence = str(child_subscription.get("cadence", "1step"))
                if child_cadence != selector_cadence:
                    raise CompileError(
                        f"{where}.cadence cannot compose with selector {selector_id!r}: "
                        f"its existing child {existing_id!r} declares cadence "
                        f"{child_cadence!r}, but the selector owns {selector_cadence!r}. "
                        f"The preset is internally inconsistent; no child subscription "
                        f"may be emitted and ignored."
                    )
            selector_subscription["cadence"] = selector_cadence
            selector["subscribe"] = selector_subscription

            # One actuator has one physical envelope. The operator's bounds are
            # the only envelope the appliance schema lets them declare, so they
            # replace the preset placeholder on the KnobSpec and every selector
            # child. The default follows the ordinary-controller derivation: the
            # declared lower bound, never a preset operating point outside the
            # operator's envelope.
            slew = (hi - lo) / 20.0
            physical_knob = config["knobs"].get(spec.knob)
            if not isinstance(physical_knob, dict):
                raise CompileError(
                    f"{where}.bounds cannot configure selector {selector_id!r}: "
                    f"its physical knob {spec.knob!r} has no mutable KnobSpec."
                )
            physical_knob.update(
                {"min": lo, "max": hi, "max_delta": slew, "default": lo}
            )

            selector["children"].pop(child_slot, None)
            selector["children"][cid] = {
                k: v
                for k, v in block.items()
                if k not in ("kind", "mode", "knob", "subscribe")
            }
            for child in selector["children"].values():
                child["bounds"] = [lo, hi]
                child["slew"] = slew
                child.pop("subscribe", None)
            notes.append(
                f"{where}: composed as a child of the override selector "
                f"{selector_id!r}, replacing its placeholder {child_slot!r} slot. "
                f"The entropy_floor preset relaxes an anchoring loop rather than "
                f"competing with one for {spec.knob!r}, so the selector owns the "
                f"knob and this loop is one of its two inputs."
            )
        origin[where] = where
        origin[f"knobs.{spec.knob}"] = f"{where}.knob"
        origin[f"signals.{binding.wire}"] = f"preserve[{index}].sensor"
    return tuple(unresolved), tuple(ungained), gain_record, tuple(notes)


def _linked_entry(
    recipe: ApplianceRecipe, cid: str, spec: ControllerSpec
) -> tuple[PreserveEntry, int]:
    """Which ``preserve`` entry this controller regulates."""
    where = f"controllers.{cid}"
    candidates = [(i, p) for i, p in enumerate(recipe.preserve) if p.sensor is not None]
    if spec.preserve is not None:
        for i, p in candidates:
            if p.probe == spec.preserve:
                return p, i
        named = [p.probe for _, p in candidates]
        raise CompileError(
            f"{where}.preserve names {spec.preserve!r}, which is not a preserve entry "
            f"with a sensor. Entries a controller can regulate: {named or 'none'}. An "
            f"entry with no 'sensor' is measured at the ends of the run and cannot be "
            f"a fast PV."
        )
    if not candidates:
        raise CompileError(
            f"{where} declares a control loop but no preserve entry declares a "
            f"'sensor', so there is no fast PV for it to regulate. Add a sensor to the "
            f"preserve entry this controller is meant to hold, or remove the controller."
        )
    if len(candidates) > 1:
        raise CompileError(
            f"{where}.preserve is not declared and {len(candidates)} preserve entries "
            f"carry a sensor ({[p.probe for _, p in candidates]}), so which property "
            f"this loop regulates is ambiguous. Name it: preserve: <probe>. Choosing "
            f"for you would be this compiler taking a control decision silently."
        )
    return candidates[0][1], candidates[0][0]


def selector_slot_for(
    config: Mapping[str, Any], cid: str, spec: ControllerSpec, wire: str
) -> tuple[str, str] | None:
    """``(selector id, child slot)`` when this loop **composes** instead of colliding.

    ``entropy_floor`` is *"override-select to relax anchoring on mode
    collapse"* — so the anchoring loop is not a rival for ``anchor.lambda``, it is
    the thing being relaxed, and the preset ships a placeholder child for it
    whose own note says the scales are *"PLACEHOLDER SCALES, not measured
    defaults ... the SETPOINT_CAL step is where a real one comes from"*.

    The single-writer rule is correct about two *rival* writers and wrong about
    these two: they are one selector with two inputs, which is precisely the
    industrial override-control shape ``actuator.core.select`` ports. So a recipe
    may declare ``entropy_floor`` beside ``controllers.anchor`` and compile.

    Composition is offered only when the match is exact — a **selector**, on the
    **same knob**, with a child whose **measurement is this controller's own wire**
    — so anything ambiguous still lands on the single-writer refusal below.
    """
    for selector_id, block in dict(config.get("controllers", {})).items():
        if dict(block).get("kind") != "selector" or dict(block).get("knob") != spec.knob:
            continue
        for slot, child in dict(block.get("children", {})).items():
            if dict(child).get("measurement") == f"signal:{wire}":
                return selector_id, slot
    return None


def _check_knob_is_unclaimed(
    config: Mapping[str, Any], origin: Mapping[str, str], cid: str, spec: ControllerSpec
) -> None:
    """Single-writer, reported as the two recipe keys that collided."""
    existing = dict(config["knobs"]).get(spec.knob)
    if existing is None:
        return
    writers = [str(w.get("controller")) for w in existing.get("writers", ())]
    raise CompileError(
        f"controllers.{cid} drives {spec.knob!r}, which is already claimed by "
        f"{writers} (from {origin.get(f'knobs.{spec.knob}', 'another declaration')}). "
        f"Every actuated scalar has exactly one owner; two controllers "
        f"fighting over one knob is the ambiguity the single-writer rule exists to "
        f"prevent. Drop one, or give them different knobs."
    )


def _resolve_setpoint(
    entry: PreserveEntry, calibration: Mapping[str, float], where: str
) -> tuple[dict[str, Any], bool]:
    """A setpoint resolved exactly once by the runtime, as one branch.

    Returns the emitted setpoint block and whether it is still a placeholder.
    """
    sp = entry.setpoint
    if sp.kind == "absolute":
        return {"kind": "absolute", "value": float(sp.value or 0.0)}, False
    if sp.kind == "band":
        return {"kind": "band", "lo": float(sp.lo or 0.0), "hi": float(sp.hi or 0.0)}, False
    reference = calibration.get(entry.probe)
    if reference is None:
        # Structurally valid so the recipe can still be preflighted with no plant --
        # a capability match, an authority check and the qualification cap do not depend on
        # the number. It is reported as unresolved rather than presented as a target,
        # because a placeholder that looks like a setpoint is how a run ends up
        # steering at a number nobody measured.
        return {"kind": "absolute", "value": 0.0}, True
    return {"kind": "absolute", "value": float(reference) * (1.0 + sp.alpha)}, False


def deep_copy_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """A detached copy, for callers that mutate before building."""
    return copy.deepcopy(dict(config))
