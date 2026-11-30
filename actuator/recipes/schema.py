"""The appliance recipe, as validated pydantic models.

The config system is pydantic-validated YAML/TOML in prime-rl's config-package
style: pydantic models validate a recipe, key by key, when it is read. This is that
surface.

**Two recipe surfaces, and this is the outer one.** ``actuator.contract.loader``
already consumes an *AHC recipe* — ``run``/``budget``/``signals``/``knobs``/
``controllers``, the wiring a host is preflighted against. What an operator
writes is a different, smaller document: a model, a transformation, a list of
properties that must survive. :mod:`actuator.recipes.compile` turns the second
into the first. Nothing here re-implements the contract; the appliance is an AHC
host like any other, and keeping the two layers apart is what makes
that literally true rather than aspirational.

**Strictness is the product, not hygiene.** ``extra="forbid"`` everywhere: a
recipe key that is silently ignored is a setting its author believes is switched
on. Every refusal names the field path the author typed — ``preserve[0].sensor``,
never ``controllers.anchor_pi`` — because a refusal naming a symbol the operator
never wrote is a refusal they cannot act on.

**Two grammars are frozen here.**

*Setpoints* (``within 3% of baseline`` and ``no-regression``, written as
prose). The accepted forms are a closed list; anything else is refused with the
list attached. Only ``no-regression`` is an **invariant**, and invariants are what
the ship-gate blocks an export on.

*Sensors.* A recipe writes ``probe.drift/mse``; the signal on the wire is
``probe/drift``. That collision is settled here, and it is frozen as **two
namespaces with one mapping table** (:data:`SENSOR_GRAMMAR`) rather than one
namespace with two spellings: recipes read the registry name, the wire keeps its
name and gains a ``variant``, and both are printed on the receipt. A recipe that
reaches for the wire name is refused and shown the registry name.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

import tomllib
import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

from actuator.cloud.cost import CostCeiling
from actuator.errors import ActuatorRefusal
from actuator.eval.runtime import RuntimeProfile

__all__ = [
    "APPLIANCE_DPO_BETA",
    "APPLIANCE_GRADIENT_ACCUMULATION_STEPS",
    "APPLIANCE_LEARNING_RATE",
    "APPLIANCE_MAX_LENGTH",
    "APPLIANCE_PER_DEVICE_TRAIN_BATCH_SIZE",
    "ASYNC_IMPORTANCE_SAMPLING_MODE",
    "DENSE_UNSCALED_MODEL_TYPES",
    "ENGINE_KINDS",
    "FAST_PATH_PARTS",
    "GRPO_NUM_GENERATIONS",
    "GRPO_NUM_ITERATIONS",
    "HARBOR",
    "LORA_DEFAULTS_WHY",
    "MLX_REFUSED",
    "OWNED_ENGINE_ARGS",
    "OWNED_LORA_ARGS",
    "OWNED_MODEL_ARGS",
    "PAIR_LEVERAGE",
    "SCHEDULE_DEFAULTS",
    "SENSOR_GRAMMAR",
    "SETPOINT_GRAMMAR",
    "SFT_LORA_DEFAULTS",
    "TOGGLE_KINDS",
    "ApplianceRecipe",
    "BudgetSection",
    "ControllerSpec",
    "FieldProblem",
    "Gains",
    "LoRASettings",
    "MergeBack",
    "NamedRecipes",
    "PreserveEntry",
    "ProbeScores",
    "QualificationPin",
    "RecipeValidationError",
    "RunSection",
    "RuntimePackSpec",
    "SensorBinding",
    "SetpointExpr",
    "TrainingSettings",
    "TransformSection",
    "hub_source",
    "leverage_of",
    "leverage_property_class",
    "load_recipe",
    "parse_recipe",
    "steps_for_epochs",
    "training_defaults",
]


# ---------------------------------------------------------------------------
# The frozen sensor grammar
# ---------------------------------------------------------------------------


class SensorBinding(BaseModel):
    """One registry sensor name, and the wire signal it reads."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    registry: str
    """What a recipe writes, in the pack grammar: ``probe.drift/mse``."""

    wire: str
    """What the AHC recipe, the host and the audit call it: ``probe/drift``."""

    variant: str = ""
    """The part of the registry name the wire name does not carry (``mse``).

    Carried onto the compiled signal spec and printed on the receipt beside the
    wire name, so a reader can get back to the string the operator typed.
    """

    unit: str = ""


SENSOR_GRAMMAR: dict[str, SensorBinding] = {
    b.registry: b
    for b in (
        SensorBinding(
            registry="probe.drift/mse",
            wire="probe/drift",
            variant="mse",
            unit="drift (lower is better)",
        ),
        SensorBinding(
            registry="probe.drift/cosine",
            wire="probe/drift",
            variant="cosine",
            unit="drift (lower is better)",
        ),
        SensorBinding(registry="probe.kl", wire="probe/kl", unit="nats"),
        SensorBinding(
            registry="probe.task",
            wire="probe/quality",
            unit="capability loss (lower is better)",
        ),
        SensorBinding(registry="probe.loss", wire="probe/loss", unit="nats"),
        SensorBinding(registry="entropy", wire="policy/entropy", unit="nats"),
        SensorBinding(registry="stability.grad_zscore", wire="stability/grad_zscore", unit="z"),
        SensorBinding(registry="stability.non_finite", wire="stability/non_finite", unit="bool"),
        SensorBinding(
            registry="envelope", wire="envelope/deviation", unit="band half-widths"
        ),
        SensorBinding(
            registry="slice",
            wire="slice/gap",
            unit="overall accuracy - worst-group accuracy",
        ),
        SensorBinding(registry="mismatch", wire="mismatch/kl", unit="nats"),
    )
}
"""Registry name -> wire signal. **The frozen mapping**, closed on purpose.

``slice`` and ``mismatch`` are separately named because mismatch is the third KL,
not preservation KL, and a fairness gap is not a task score. The appliance
capability table still refuses either unless its host declares the required
prediction/group or trainer/inference-logit source; the standalone sensor packs
do not manufacture those inputs.
"""


# ---------------------------------------------------------------------------
# The frozen setpoint grammar
# ---------------------------------------------------------------------------

SETPOINT_GRAMMAR = (
    "no-regression",
    "within <N>% of reference",
    "within <N>% of baseline",
    "{kind: absolute, value: <float>}",
    "{kind: relative, alpha: <float>}",
    "{kind: band, lo: <float>, hi: <float>}",
)

# ``reference`` is the canonical spelling (the original model's measurement is
# "the reference"); ``baseline`` is accepted too and parses to the identical
# setpoint.
_WITHIN = re.compile(r"^within\s+(\d+(?:\.\d+)?)%\s+of\s+(?:reference|baseline)$")

_MAPPING_KEYS: dict[str, tuple[str, ...]] = {
    "absolute": ("value",),
    "relative": ("alpha",),
    "band": ("lo", "hi"),
}
"""Which keys each mapping setpoint form may carry, beside ``kind``.

Closed, and checked *before* anything is read off the mapping.
``SetpointExpr._parse_mapping`` constructs the model explicitly from named keys,
so pydantic's ``extra="forbid"`` never sees the operator's dict and an unknown
key would be silently dropped. That is worse than a no-op here than elsewhere:
``SetpointExpr.text`` echoes ``repr(declared)`` onto the receipt, so a dropped
``alpha: 99`` would be *printed* as what the operator declared, beside a compiled
setpoint honouring only ``value`` — a tolerance on the audit artifact that is in
force nowhere."""


class SetpointExpr(BaseModel):
    """A declared setpoint, in the closed grammar of :data:`SETPOINT_GRAMMAR`.

    The grammar supports absolute, relative, band, and no-regression declarations;
    a path-loaded calibrated setpoint is not in the recipe grammar. This is the
    *declaration*; :mod:`actuator.recipes.flows` resolves it once, at SETPOINT_CAL,
    against a measured reference. The contract loader
    refuses a ``relative`` setpoint outright (``loader._setpoint``) precisely so
    the resolution cannot happen by accident somewhere else.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["no_regression", "relative", "absolute", "band"]
    text: str
    """Exactly what the operator wrote. The receipt echoes this, not our
    normalisation of it — a reader comparing a receipt against the recipe that
    produced it should not have to reverse a parse."""

    alpha: float = 0.0
    value: float | None = None
    lo: float | None = None
    hi: float | None = None

    @property
    def is_invariant(self) -> bool:
        """Whether the ship-gate blocks an export on this one.

        Export is blocked if declared invariants (e.g. tool-calling/JSON format
        adherence on held-out prompts) silently broke, regardless of headline
        metrics. ``no-regression`` is how a recipe declares one; a
        tolerance band is a target, and missing a target is a result the receipt
        reports rather than a reason to block a ship.
        """
        return self.kind == "no_regression"

    @classmethod
    def parse(cls, declared: Any, where: str) -> SetpointExpr:
        """Parse one declaration, or raise ``ValueError`` showing the grammar."""
        if isinstance(declared, SetpointExpr):
            return declared
        if isinstance(declared, str):
            return cls._parse_text(declared, where)
        if isinstance(declared, Mapping):
            return cls._parse_mapping(dict(declared), where)
        raise ValueError(cls._refusal(declared, where))

    @classmethod
    def _parse_text(cls, declared: str, where: str) -> SetpointExpr:
        text = declared.strip()
        if text == "no-regression":
            return cls(kind="no_regression", text=text, alpha=0.0)
        match = _WITHIN.match(text)
        if match:
            return cls(kind="relative", text=text, alpha=float(match.group(1)) / 100.0)
        raise ValueError(cls._refusal(declared, where))

    @classmethod
    def _parse_mapping(cls, declared: dict[str, Any], where: str) -> SetpointExpr:
        kind = declared.get("kind")
        allowed = _MAPPING_KEYS.get(str(kind))
        if allowed is not None:
            unknown = sorted(set(declared) - {"kind", *allowed})
            if unknown:
                raise ValueError(
                    f"{where}: a {kind!r} setpoint does not take {unknown}. Recipes "
                    f"are validated strictly at every depth: a key that is quietly "
                    f"ignored is a setting its author believes is switched on, and "
                    f"this one would also be echoed onto the receipt as what the "
                    f"operator declared. A {kind!r} setpoint takes {list(allowed)}."
                )
        text = repr(declared)
        try:
            if kind == "absolute":
                return cls(kind="absolute", text=text, value=float(declared["value"]))
            if kind == "relative":
                return cls(kind="relative", text=text, alpha=float(declared["alpha"]))
            if kind == "band":
                lo, hi = float(declared["lo"]), float(declared["hi"])
                if not lo < hi:
                    raise ValueError(
                        f"{where}: a band setpoint needs lo < hi, got lo={lo}, hi={hi}. "
                        f"A band whose edges are inverted or equal has no interior, so "
                        f"deadband regulation would steer to a "
                        f"point while calling itself a band."
                    )
                return cls(kind="band", text=text, lo=lo, hi=hi)
        except KeyError as exc:
            raise ValueError(
                f"{where}: a {kind!r} setpoint is missing {exc.args[0]!r}. "
                f"The shipped grammar is: {list(SETPOINT_GRAMMAR)}"
            ) from None
        raise ValueError(cls._refusal(declared, where))

    @staticmethod
    def _refusal(declared: Any, where: str) -> str:
        return (
            f"{where}: {declared!r} is not a setpoint this loader can resolve. The "
            f"grammar is closed on purpose — a setpoint nobody can resolve is a "
            f"property nobody is preserving. Shipped forms: {list(SETPOINT_GRAMMAR)}"
        )


# ---------------------------------------------------------------------------
# The recipe
# ---------------------------------------------------------------------------


class _Strict(BaseModel):
    # Attribute docstrings are the fields' descriptions (pydantic 2.7+), so the named
    # recipes' CLI flags, web form fields and docs table read them from here.
    model_config = ConfigDict(extra="forbid", frozen=True, use_attribute_docstrings=True)


class RunSection(_Strict):
    id: str = Field(min_length=1, default="run")
    """A name for this run, used in the audit key and on the receipt.

    Defaults to the last path component of ``report:`` —
    ``receipts/align-no-tax/`` becomes ``align-no-tax`` — because that is a name
    the operator already chose rather than one this loader invented."""

    seed: int = 0
    """Every stochastic surface of a run derives from this one integer: Python,
    the probe sample order, and the trainer's own seeding. A run whose seed is
    implicit is a run whose receipt cannot be reproduced."""


REFERENCE_FIDELITY_SENSORS: frozenset[str] = frozenset(
    {"probe.drift/mse", "probe.drift/cosine", "probe.kl"}
)
"""The L_anchor family: fidelity of the training model to its frozen reference."""

TASK_CAPABILITY_SENSORS: frozenset[str] = frozenset({"probe.task", "probe.loss"})
"""The probe-loss family: capability on a frozen task probe, as its score (``probe.task``, wire
``probe/quality``) or as the model's own next-token loss on it (``probe.loss``, wire
``probe/loss``)."""


def leverage_property_class(sensor: str) -> str:
    """The preserved-property class one registry sensor measures.

    ``reference_fidelity`` and ``task_capability`` are the two classes the envelope
    (:data:`PAIR_LEVERAGE`) classifies; every other shipped sensor is ``undemonstrated``:
    feedback leverage against it is not established, so active feedback on it is refused.
    """
    if sensor in REFERENCE_FIDELITY_SENSORS:
        return "reference_fidelity"
    if sensor in TASK_CAPABILITY_SENSORS:
        return "task_capability"
    return "undemonstrated"


PAIR_LEVERAGE: dict[tuple[str, str], Literal["aligned", "adversarial"]] = {
    ("sft", "reference_fidelity"): "aligned",
    ("sft", "task_capability"): "adversarial",
    ("dpo", "reference_fidelity"): "adversarial",
    ("dpo", "task_capability"): "adversarial",
    ("distill", "reference_fidelity"): "aligned",
    ("distill", "task_capability"): "aligned",
}
"""The operating envelope, keyed on the **(training pressure, preserved property)
pair**, not the transform kind alone. ``adversarial`` means the pressure and the
property are in genuine tension, so feedback has something to trade there;
``aligned`` means they push the same gradient direction, or feedback leverage on
the pair is not established. Active feedback is refused on every ``aligned`` pair,
and a pair absent from this table is ``aligned`` by construction (fail closed). An
``adversarial`` cell admits feedback, still behind sensor qualification and plant
identification; that the feedback does better there than a fixed setting is not
established on this code: qualify it on your own runs.

Each cell's mechanism:

* **Distillation, both rows ``aligned``**: CE on instruction data and KL from an
  aligned teacher push the same gradient direction, so the shipped
  ``distill.weight`` loop that mixes them has nothing to trade.
* **SFT × reference fidelity, ``aligned``**: under SFT, drift from the reference
  can settle at a low level while capability keeps degrading, so a single loop on
  drift has nothing to track. That is a sensor-selection problem, not leverage:
  the sensor that sees the damage is a task probe, the next cell.
* **SFT × task capability, ``adversarial``**: SFT can degrade capability on a
  frozen task probe while drift plateaus, and a cascade on the task probe's loss steers on
  that tension. The declared pair is how a recipe declares the tension.

  **Where this cell is live, stated where the claim is made**: the property class
  keys on the ``probe.task`` and ``probe.loss`` sensors. ``probe.loss`` is the fast
  frozen-probe cross-entropy, read off the frozen-probe forward of the anchor tier,
  which an SFT recipe that trains a LoRA adapter runs (``ActuatorSFTTrainer``), so
  an appliance recipe reaches the cell through it. ``probe.task``'s wire
  ``probe/quality`` is listed ``unproducible`` on the shipped backend
  (:mod:`actuator.recipes.backends`) because scoring a probe pack means generating
  completions and the slow task metric is never a fast PV, so an ``sft`` recipe
  naming it refuses at compile on backend capability, before this table is
  consulted; that sensor is live only at the **contract door**, where a host
  declares its signals, their qualification and ``run.objective_leverage``.
* **DPO × reference fidelity, ``adversarial``**: the reward wants to move
  representations and the anchor wants to preserve them — genuine tension.
  **DPO × task capability, ``adversarial``**: preference optimization can degrade
  task capability (the alignment tax). ``probe.loss`` reaches this cell from a
  recipe: the anchored DPO trainer's frozen-probe forward produces it.
"""


def leverage_of(kind: str, sensor: str | None) -> Literal["aligned", "adversarial"]:
    """Classify one declared (transform pressure, preserved property) pair.

    ``sensor`` is a registry name from :data:`SENSOR_GRAMMAR`; ``None`` — no
    fast PV declared, so no feedback pair exists — classifies as the transform's
    shipped preservation channel (reference fidelity).
    Unknown pairs are ``aligned``: where leverage is not established, active feedback
    is refused, never allowed.
    """
    prop = "reference_fidelity" if sensor is None else leverage_property_class(sensor)
    return PAIR_LEVERAGE.get((kind, prop), "aligned")


class MergeBack(_Strict):
    """``transform.merge_back``: the trained model blended back toward the original before the
    gate scores it (mergekit, through ``actuator.doors.mergekit.merge_onto``)."""

    method: Literal["linear", "slerp", "ties", "dare_ties"]
    """mergekit's merge method for the blend."""
    weight: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    """How far the blend goes, from 0 to 1 (mergekit's ``weight``, or ``t`` for ``slerp``)."""


HARBOR = "harbor:"
"""The prefix of a container task set, in ``transform.environment`` and in a data source."""


class TransformSection(_Strict):
    kind: Literal["sft", "dpo", "distill", "kto", "orpo", "grpo", "reward"]
    """The fine-tune (SFT), align (DPO) and distill transformations, and four more
    TRL methods.

    ``distill`` uses a frozen, explicitly identified teacher: by default it folds labels-masked
    KL into the stock SFT loss; with ``training.distill_on_policy`` it is TRL's own
    ``DistillationTrainer`` (the student samples, the teacher scores its tokens).

    ``kto``, ``orpo``, ``grpo`` and ``reward`` are TRL's own trainers, unmodified
    (``actuator.adapters.trl.methods``): KTO on rows labelled desirable or not
    (``{prompt, completion, label}``; ``{prompt, chosen, rejected}`` rows are
    unpaired and shuffled), ORPO on preference pairs with no reference model, GRPO
    on ``prompt`` rows scored by :attr:`reward`, and ``reward`` a reward model (TRL's
    ``RewardTrainer``, one score per answer) trained on preference pairs."""

    reward: str | None = Field(default=None, min_length=1)
    """What scores GRPO's completions: a probe pack's rubric (``PACK``), one of TRL's reward
    functions (``trl:accuracy_reward``), your own (``file.py:function``, called the way TRL
    calls a reward function), or a reward model (``rm:<id>@<revision>``, a sequence classifier
    scoring each completion). Several, comma-separated, each with an optional ``=weight``.

    Required on ``grpo`` (``actuator train`` picks one from the data's columns when none is
    given), but beside a container task set (``transform.environment: harbor:<task set>``),
    whose tasks' own tests are the reward and which takes none. On ``distill`` with
    ``training.distill_on_policy`` it is read by the held-out check alone, which scores the
    answers to prompts without answers by it, as GRPO's; the trainer trains toward the teacher,
    never this. Refused everywhere else. Each ``transform.dataset``
    row carries what its scorer reads: ``check`` for ``format_adherence``, ``answer`` for the
    exact-match rubrics, ``solution`` for ``trl:accuracy_reward`` (``--columns`` maps a column
    of yours to any of the three). Checked before anything is spent
    (``actuator.probes.reward.spec_problem``)."""

    tools: str | None = Field(default=None, min_length=1)
    """Functions GRPO's model may call while it answers (TRL's ``tools=``):
    ``file.py:function``, several comma-separated. GRPO only."""

    environment: str | None = Field(default=None, min_length=1)
    """A multi-turn environment GRPO's model answers in (TRL's ``environment_factory=``):
    ``file.py:factory``, or ``harbor:<task set>``, a container task set: a Hub dataset id,
    optionally ``@<revision>``, or a folder of tasks on this machine, each task a folder with an
    instruction, a container and tests (TRL's ``HarborSpec``,
    ``trl/experimental/harbor/_spec.py:114-147``). A task set's tasks are the data, its containers
    the environment and its tests the reward, so no ``transform.reward`` is declared beside it;
    ``actuator train harbor:<task set>`` splits its tasks and writes the recipe. GRPO only."""

    system_prompt: str | None = Field(default=None, min_length=1)
    """A system turn written into every row of the data step's split that has none, so
    training, the gate and the export see the same framing. ``actuator train`` writes it into
    the split (``split.json`` records it); a recipe naming one runs only on a split that
    records the same text."""

    merge_back: MergeBack | None = None
    """Blend the trained model back toward the original before the gate scores it
    (``{method, weight}``); the gate then judges the blend and the receipt names it. Not on
    ``reward``, whose model is a scorer, not a language model."""

    teacher_model: str | None = Field(default=None, min_length=1)
    """Frozen teacher model id or local path for ``distill``.

    Required and explicit on distillation recipes, refused everywhere else. The
    student model is the recipe's top-level ``model``; keeping the teacher here
    makes the two identities separately hash-linked into compiled provenance and
    the receipt.
    """

    temperature: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    """Soft-target temperature for ``distill``, required and explicit.

    The one masked-KL kernel refuses to guess this choice because its value changes
    both the softened distribution and the classical ``T**2`` loss scaling.
    """

    dataset: str | None = Field(default=None, min_length=1)
    """A Hub dataset id *or* a path to a local JSONL file. The shipped example
    recipes use local files so the demo runs offline inside its time budget. ``actuator
    train`` reads a Hub dataset as ``owner/name[/config[/split]][@revision]`` and writes the
    local split it trains on here; given several datasets (``--mix-weights``), it writes one
    mixed split, each source split and checked first, and ``split.json`` records the mix."""

    backend: Literal["trl"] = "trl"
    """The local TRL appliance: the product depends on no third-party training API."""

    grad_clip: Literal["trainer", "actuator"] = "trainer"
    """Who owns gradient clipping — and therefore whether a gradient-magnitude
    guardrail can see the thing it exists to catch.

    ``trainer`` (the default) leaves transformers' fixed ``max_grad_norm`` in
    place. transformers clips at ``trainer.py:1780-1781`` and only *then* fires
    ``on_pre_optimizer_step`` (``:1784``), the one event where a callback can
    still reach ``.grad`` — so every reading of ``stability/grad_zscore`` equals
    ``min(raw, max_grad_norm)`` and the spike ``spike_zscore`` watches for cannot
    occur in its own input.

    ``actuator`` hands the enforcement point to the callback: ``TRLHost`` adopts
    the trainer's ``max_grad_norm`` as its own bound, sets the trainer's to 0, and
    clips **after** sensing. Nothing about the bound changes; what changes is who
    applies it and where in the step.

    **This key is how a recipe reaches it.** ``attach()`` takes ``grad_clip=``,
    and without this key ``spike_zscore`` and ``two_tier_restart`` would be
    structurally unreachable from any recipe: they would validate clean and then
    die in ``attach`` with a message naming a Python argument the operator had no
    way to supply. Defaulting to ``trainer`` keeps
    the appliance from silently taking a training decision — the recipe asks for
    the hand-over, and a recipe that senses the gradient domain without asking is
    refused at compile with this field named."""

    @field_validator("teacher_model")
    @classmethod
    def _teacher_identity_is_not_whitespace(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            raise ValueError(
                "transform.teacher_model must be a non-empty model identity or "
                "local path, not whitespace"
            )
        return v

    @model_validator(mode="after")
    def _transform_keys_belong_to_their_transform(self) -> TransformSection:
        """Transformation-specific keys exist only on their own transforms.

        Checked against ``model_fields_set`` rather than against the values, so a
        default that happens to equal what was typed is still refused: an ignored
        key is a setting its author believes is switched on.
        """
        if self.dataset is None:
            raise ValueError("transform.dataset is required on backend: trl")

        # A container task set is rewarded by its tasks' own tests (TRL's HarborSpec.reward_funcs,
        # trl/experimental/harbor/_spec.py:213-216), so it takes no other reward.
        tasks = self.environment is not None and self.environment.startswith(HARBOR)
        if self.kind == "grpo" and self.reward is None and not tasks:
            raise _RewardNeeded(
                "transform.reward is required on transform.kind: grpo. GRPO learns from a reward, "
                "and `actuator run` will not choose what is rewarded (`actuator train` picks one "
                "from your data's columns); a container task set (transform.environment: "
                "harbor:<task set>) is rewarded by its tasks' own tests instead."
            )
        if tasks and "reward" in self.model_fields_set:
            raise ValueError(
                f"transform.reward beside transform.environment: {self.environment}: a container "
                f"task set is rewarded by its tasks' own tests, so this recipe names no other "
                f"reward. Drop transform.reward."
            )
        # On distillation it is admitted with training.distill_on_policy alone, which the
        # recipe checks (_training_settings_are_meaningful); the trainer never reads it there.
        if self.kind not in ("grpo", "distill") and "reward" in self.model_fields_set:
            raise ValueError(
                f"transform.reward is only meaningful on transform.kind: grpo (and on on-policy "
                f"distillation, where it scores the held-out check), and this recipe declares "
                f"{self.kind!r}. No reward is computed here."
            )
        for key in ("tools", "environment"):
            if self.kind != "grpo" and key in self.model_fields_set:
                raise ValueError(
                    f"transform.{key} is only meaningful on transform.kind: grpo (TRL's "
                    f"GRPOTrainer calls them while the model answers), and this recipe declares "
                    f"{self.kind!r}."
                )
        if self.kind == "reward" and self.merge_back is not None:
            raise ValueError(
                "transform.merge_back blends a language model back toward the original, and a "
                "reward model is a scorer: drop merge_back"
            )
        distill_declared = self.model_fields_set & {"teacher_model", "temperature"}
        if self.kind == "distill":
            missing = [
                field
                for field, value in (
                    ("teacher_model", self.teacher_model),
                    ("temperature", self.temperature),
                )
                if value is None
            ]
            if missing:
                fields = ", ".join(f"transform.{field}" for field in missing)
                raise ValueError(
                    f"{fields} required for transform.kind: distill. `actuator run` "
                    "will not infer which model is the frozen teacher or which "
                    "soft-target temperature defines its KL."
                )
            return self
        if distill_declared:
            field = min(distill_declared)
            raise ValueError(
                f"transform.{field} is only meaningful on transform.kind: distill, "
                f"and this recipe declares {self.kind!r}. Nothing here would apply "
                "that transformation, so the key would be carried into the receipt "
                "as a distillation that did not happen."
            )
        return self

    @property
    def objective_leverage(self) -> Literal["aligned", "adversarial"]:
        """The sensor-less fallback: this pressure against its shipped channel.

        A ``TransformSection`` holds only the *pressure* half of the pair, so
        classifying against the transform's shipped preservation channel
        (reference fidelity) is the honest most it can say. The recipe's
        declared **envelope** lives on
        :attr:`ApplianceRecipe.objective_leverage`, which is the one model that
        holds both halves.

        Nothing is stamped into this model. Derived state whose lifetime the
        deriving model does not own goes wrong: written into a ``PrivateAttr``
        here, two ``ApplianceRecipe`` instances built from one
        ``TransformSection`` instance would share the stamp, so the second
        construction would silently re-classify the first, and
        ``model_copy(update={"preserve": ...})`` would keep the stale value. A
        computed property has no lifetime to get wrong.
        """
        return leverage_of(self.kind, None)


class BudgetSection(_Strict):
    # The contract's StepBudget is the single frozen accounting: a recipe states its length as steps
    # or as epochs, and epochs become one fixed step count when the recipe is read (never a
    # budget that moves while the run trains).
    steps: int | None = Field(default=None, gt=0)
    """Optimizer steps the run trains for. A recipe states its length as steps or as epochs,
    never both."""
    epochs: int | None = Field(default=None, gt=0)
    """Passes over the training rows. Compiled to a fixed step count from the row count:
    ceil(rows / (batch size × accumulation × processes)) × epochs, counting the rows TRL's
    trainer iterates (GRPO: each prompt's completions, whole generation batches only; KTO: a
    preference pair as two rows). ``actuator train`` writes the step count with that
    arithmetic; a recipe run as written compiles it when it is read, from its local dataset
    file. Not beside ``training.packing``, whose pass length depends on the rows' tokens."""

    @model_validator(mode="after")
    def _one_length(self) -> BudgetSection:
        if (self.steps is None) == (self.epochs is None):
            raise ValueError(
                "declare the run's length once: budget.steps (optimizer steps) or "
                "budget.epochs (passes over the training rows), not both and not neither"
            )
        return self


class QualificationPin(_Strict):
    """A qualification-samples artifact pinned by content.

    Same shape and digest spelling as :class:`actuator.recipes.native.PinnedPath`,
    which is what :mod:`actuator.contract.qualify` verifies: one pin format
    travels the whole product, so the digest an operator writes here is a copy of
    the one the producing run's receipt already printed. ``extra="forbid"``
    refuses an unknown key by name — a misspelled ``sha_256`` would otherwise
    silently demote a pin back to a bare path, which is worse than no pin because
    the author believes the bytes are verified.
    """

    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")


class PreserveEntry(_Strict):
    probe: str = Field(min_length=1)
    """What the original and trained models are compared on: ``heldout`` (the unseen rows the
    data step held back from your own data), ``lm-eval:<task>`` (a benchmark task from
    lm-evaluation-harness), or a probe pack's name. Only a pack can carry a ``sensor``."""
    setpoint: SetpointExpr
    sensor: str | None = None
    """The fast PV, in registry grammar. ``None`` means this property is measured
    at the ends of the run and never steers anything — which is exactly what an
    invariant fed to the ship-gate is."""

    qualification: str | QualificationPin | None = None
    """A qualification-samples artifact (actuator.qualification-samples/v1)
    produced by a sampling run ON THIS RECIPE'S MODEL. Compile threads it into the
    sensor's signal block as the gate's EVIDENCE, never its verdict:
    ``refuse_before_spending`` re-runs the correlation gate on the samples'
    innovations with ``expected_plant=recipe.model``, so a foreign, absent, or
    vacuous artifact refuses before a byte of compute. This is the recipe half of
    the guard→active door.

    Two declared forms, and the difference is what the gate can promise
    (:func:`actuator.contract.qualify.validate_declared_qualification`)::

        qualification: reports/prior-guard-run/qualification-samples.json

    a bare path: the gate digests the bytes it read and **records** that digest
    on the verdict, but verifies nothing, because nothing was declared to verify
    against. Or — **the form the guard→active promotion walkthrough teaches** —
    the same artifact pinned by content::

        qualification:
          path: reports/prior-guard-run/qualification-samples.json
          sha256: sha256:<the digest the producing run's receipt printed>

    which the gate re-derives and **refuses on mismatch**. A path is a location;
    a pin is an identity, and this is the evidence that lifts the qualification
    guard cap — the highest-consequence permission in the product.
    """

    @field_validator("setpoint", mode="before")
    @classmethod
    def _parse_setpoint(cls, v: Any) -> SetpointExpr:
        return SetpointExpr.parse(v, "setpoint")

    @field_validator("qualification", mode="before")
    @classmethod
    def _parse_qualification(cls, value: Any) -> Any:
        """Two declared forms, ONE refusal that names the key the author typed.

        The same shape as ``_parse_setpoint`` above, for the same reason: an
        untagged union reports *every* branch, so a mapping with a typo'd digest
        key would produce "Input should be a valid string" beside the real finding —
        a refusal pointing at a mistake the author did not make, which is
        precisely what this module's strictness exists to avoid. The pinned
        form's shape rules stay in :class:`QualificationPin` (one source of
        truth) and its problems are re-worded through this module's own
        :func:`_problems`, so the wording matches every other recipe refusal.
        """
        if value is None or isinstance(value, (str, QualificationPin)):
            return value
        if isinstance(value, Mapping):
            try:
                return QualificationPin.model_validate(dict(value))
            except ValidationError as exc:
                raise ValueError(
                    "the pinned form is {path, sha256} — the pin shape the rest "
                    "of the product uses, with the digest spelling the producing "
                    "run's receipt prints. A pin the gate cannot read is worse "
                    "than a bare path, because its author believes the bytes are "
                    "verified: "
                    + "; ".join(f"{p.path}: {p.message}" for p in _problems(exc))
                ) from None
        # ValueError, never TypeError: pydantic turns a ValueError raised in a
        # validator into a named field problem and lets anything else propagate,
        # and an operator's mis-typed key escaping as a TypeError would print
        # "INTERNAL ERROR ... a defect in Actuator" for their typo.
        raise ValueError(
            f"names a qualification-samples artifact: either its path as a "
            f"string, or the pinned form {{path, sha256}} that the gate verifies "
            f"against the bytes on disk. Got {value!r}."
        )

    @field_validator("sensor")
    @classmethod
    def _known_sensor(cls, v: str | None) -> str | None:
        if v is None or v in SENSOR_GRAMMAR:
            return v
        raise ValueError(
            f"{v!r} is not a shipped sensor. Recipes name sensors in the "
            f"registry grammar, which is not the wire name the audit uses: write "
            f"'probe.drift/mse', not 'probe/drift'. Shipped: {sorted(SENSOR_GRAMMAR)}"
        )


class Gains(_Strict):
    """Gains are auto-tuned (RLS+SIMC); overridable, never required.

    Omitting this object selects bounded appliance calibration: PRBS excitation,
    RLS/FOPDT identification and SIMC synthesis, promoted only after the
    AUTHORIZE plant-ID gate. Declaring it is the explicit operator override, and
    the receipt says *"operator-supplied"* beside the numbers rather than letting
    them read as identified.

    ``k_i`` has **no default**: ``0.0`` would make every recipe that names a law
    and leaves the integrator off a P controller labelled ``pi``.
    """

    k_p: float
    k_i: float
    # There is deliberately no k_d, and `extra="forbid"` makes declaring one an
    # error rather than a no-op. A hard rule of the project.


class ControllerSpec(_Strict):
    law: Literal["pi", "p"] = "pi"
    """The control law, and the name has to match the gains.

    ``pi`` with ``k_i == 0`` is a proportional loop wearing PI's name: it cannot
    remove steady-state offset, so a preservation loop configured that way sits
    permanently off its setpoint while ``validate`` prints ``pi`` and the receipt
    prints ``pi``. Both spellings ship and the mismatch is refused in either
    direction — a third option, where the label and the arithmetic disagree, is
    the one thing not on offer."""
    mode: Literal["off", "shadow", "guard", "active"] = "shadow"
    """Defaults to ``shadow``, never higher. Active mode is refused on
    unqualified sensors and un-identified plants; a default of ``guard`` would be
    the product making an operator's decision quietly."""

    knob: str = "anchor.lambda"
    preserve: str | None = None
    """Which ``preserve`` entry this controller regulates, by probe name. ``None``
    resolves to the sole entry that declares a sensor; two candidates is an
    ambiguity the compiler refuses rather than picks."""

    gains: Gains | None = None
    model_tolerance: float | None = Field(
        default=None, strict=True, gt=0.0, allow_inf_nan=False
    )
    """Maximum one-step PV prediction error for replay certification: an identified
    plant model authorizes actuation only once it predicts every recorded transition
    within it.

    A property of the measured plant, not a universal library constant, so a
    qualification run (``--qualify-every N``) measures it: its
    ``qualification-samples.json`` holds one for each loop (``model_tolerance``, by
    controller id). Undeclared here, an ``active`` loop whose gains the appliance
    identifies takes it from the qualification file of the ``preserve`` entry it
    regulates; declared, this value governs. With neither, ``refuse_before_spending``,
    which reads that file, refuses the run before anything is spent; the document alone
    cannot say what the file holds. Refused beside operator-supplied gains, because no
    identified model is authorizing that override.
    """
    bounds: tuple[float, float] = (0.0, 5.0)
    """λ is an output — recipes expose bounds, never operating
    points. This is the operating envelope for the knob this controller drives,
    and it is the only quantity about the actuated scalar a recipe may state."""

    cadence: str = "1step"
    """How often this loop's subscription fires — the contract's ``subscribe.cadence``,
    surfaced as a recipe key (the preservation loop's
    measurement is the thing a cadence buys more of, so its rate is the
    operator's to declare). Validated against the contract's own
    grammar — one derivation, in ``contract.events.Cadence`` — so a cadence the
    kernel would refuse is refused here, naming the recipe key. Note the
    patience arithmetic (``contract/events.py``): cadence MULTIPLIES patience,
    so ``10step`` with ``patience: 3`` is thirty steps to the first actuation."""

    @field_validator("cadence")
    @classmethod
    def _cadence_parses(cls, v: str) -> str:
        from actuator.contract.events import Cadence

        try:
            Cadence.parse(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(str(exc)) from None
        return v

    @field_validator("bounds")
    @classmethod
    def _ordered(cls, v: tuple[float, float]) -> tuple[float, float]:
        if not v[0] < v[1]:
            raise ValueError(
                f"bounds must be [min, max] with min < max, got {list(v)}. An empty "
                f"or inverted envelope leaves the controller with nowhere to move."
            )
        return v

    @model_validator(mode="after")
    def _law_matches_its_gains(self) -> ControllerSpec:
        if self.gains is not None and self.model_tolerance is not None:
            raise ValueError(
                "model_tolerance applies only to an RLS-identified plant model; "
                "controllers with operator-supplied gains have no such model to "
                "replay-certify"
            )
        if self.gains is None:
            return self
        if self.law == "pi" and self.gains.k_i == 0.0:
            raise ValueError(
                "gains.k_i is 0.0 under law 'pi', which is a proportional "
                "controller with PI's name on it. The argument for PI-not-PID "
                "rests on the integrator, and a loop without one cannot remove "
                "steady-state offset -- a preservation loop configured this way sits "
                "permanently off its setpoint while every operator-visible surface "
                "prints 'pi'. Either give it an integrator, or declare law: p."
            )
        if self.law == "p" and self.gains.k_i != 0.0:
            raise ValueError(
                f"gains.k_i is {self.gains.k_i} under law 'p'. A proportional law "
                f"does not have an integrator; declare law: pi if you want the term "
                f"to act, so the receipt and the arithmetic agree."
            )
        return self


class RuntimePackSpec(_Strict):
    """Select one installed runtime Pack; the contract owns its lowering.

    The appliance surface intentionally exposes only wiring choices that the
    Pack declaration can determine without inventing a plant model.  Gains and
    physical knob definitions are absent: those remain Pack declarations and
    active feedback still requires the native plant-identification gate.
    """

    name: str = Field(min_length=1)
    law: str | None = Field(default=None, min_length=1)
    mode: Literal["off", "shadow", "guard", "active"] | None = None
    setpoint: float | None = None
    cadence: str | None = None
    phases: tuple[str, ...] | None = None
    channels: tuple[str, ...] = ()

    @field_validator("setpoint")
    @classmethod
    def _finite_setpoint(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("setpoint must be finite")
        return value

    @field_validator("cadence")
    @classmethod
    def _cadence_parses(cls, value: str | None) -> str | None:
        if value is None:
            return None
        from actuator.contract.events import Cadence

        try:
            Cadence.parse(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(str(exc)) from None
        return value

    @field_validator("phases", "channels")
    @classmethod
    def _names_are_explicit_and_unique(
        cls, values: tuple[str, ...] | None
    ) -> tuple[str, ...] | None:
        if values is None:
            return None
        if any(not value for value in values) or len(set(values)) != len(values):
            raise ValueError("names must be unique and non-empty")
        return values


# The TRL appliance's fixed training settings for a recipe that declares none of them in
# ``training:`` (or ``sft:``, which takes the same four). One home:
# ``adapters/trl`` trains with them through ``ApplianceRecipe.trainer_settings``. Shipped
# fixture values sized for the 2.4M-parameter test model, not tuned: on a real model they
# are not a default anybody should train with. ``actuator train`` writes the
# published defaults of :func:`training_defaults` into the recipes it writes; a
# hand-written recipe that declares none still trains at these values.
APPLIANCE_MAX_LENGTH = 64
APPLIANCE_LEARNING_RATE = 5e-4
APPLIANCE_PER_DEVICE_TRAIN_BATCH_SIZE = 2
APPLIANCE_GRADIENT_ACCUMULATION_STEPS = 1
APPLIANCE_DPO_BETA = 0.1

_BETA_KINDS = ("dpo", "kto", "orpo", "grpo")
_LORA_KINDS = ("sft", "dpo", "kto", "orpo", "grpo", "reward")


def _names(value: Any) -> Any:
    """``trackio`` or ``trackio,tensorboard`` as a list of names (transformers' ``report_to``
    takes a string as well as a list); anything else as given, for the field to check."""
    if isinstance(value, str):
        return [name.strip() for name in value.split(",") if name.strip()]
    return value


class TrainingSettings(_Strict):
    """``training:``, the trainer's own settings for every method.

    Most keys are TRL config fields of the same name (``packing``, ``padding_free``,
    ``activation_offloading``, ``assistant_only_loss``, ``use_vllm`` and ``vllm_mode`` are
    TRL's; ``optim``, ``gradient_checkpointing``, ``use_liger_kernel``, ``weight_decay`` and
    ``lr_scheduler_type`` are transformers' ``TrainingArguments``', so every method has them);
    ``warmup_ratio`` is transformers' ``warmup_steps`` given as a ratio, ``select_best`` its
    ``load_best_model_at_end``, ``early_stopping_patience`` its ``EarlyStoppingCallback``'s,
    ``save_steps``, ``save_total_limit``, ``resume_from_checkpoint`` and ``report_to`` its own;
    ``qat_scheme`` is Unsloth's, ``chat_template`` TRL's ``clone_chat_template``,
    ``enable_thinking`` the chat template's switch; ``engine``, ``expandable_segments``,
    ``device``, ``dtype``, ``distill_weight`` and ``distill_on_policy`` are the appliance's own.
    An undeclared size or rate falls back to the appliance's fixture value (``APPLIANCE_*``), an
    undeclared toggle to the trainer's own default. ``beta`` is the method's own coefficient
    (DPO, KTO, ORPO, GRPO) and the trainer's default when undeclared; ``distill_weight`` is the
    appliance's own teacher-fidelity weight. On GRPO, ``max_length`` bounds each sampled completion
    (``max_completion_length``). A coefficient a controller writes (``loss.beta``,
    ``distill.weight``) is the controller's output, so declaring both is refused. A toggle
    a method's trainer does not take is refused (:data:`TOGGLE_KINDS`). Lax, as the rest
    of the recipe is: YAML 1.1 reads ``2e-4`` as a string, and a strict float would refuse
    the value an author typed.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    learning_rate: float | None = Field(default=None, ge=0)
    """The optimizer's learning rate (transformers' ``learning_rate``). ``actuator train``
    writes TRL's default for the method (for a reward model, TRL's reward example's), ten
    times it under LoRA (for DPO under LoRA, Unsloth's 5e-5); undeclared, a built-in test value
    (5e-4). 0 leaves the weights as they were (a neutral run)."""
    max_length: int | None = Field(default=None, gt=0)
    """Tokens per example; a longer one is truncated. Beside ``padding_free`` without
    ``packing``: on the ``actuator`` engine, undeclared, nothing is truncated; on the ``trl`` and
    ``unsloth`` engines TRL applies none, so a declared one is refused there. On GRPO, the longest
    sampled completion (TRL's ``max_completion_length``)."""
    per_device_train_batch_size: int | None = Field(default=None, gt=0)
    """Examples per device in each forward pass (transformers'
    ``per_device_train_batch_size``)."""
    gradient_accumulation_steps: int | None = Field(default=None, gt=0)
    """Forward passes accumulated into one optimizer step (transformers'
    ``gradient_accumulation_steps``)."""
    beta: float | None = Field(default=None, ge=0)
    """The method's own coefficient (DPO, KTO, ORPO, GRPO): undeclared, the trainer's
    default; refused beside a controller that writes ``loss.beta``."""
    distill_weight: float | None = Field(default=None, ge=0)
    """The fixed weight of the teacher-fidelity KL on ``distill``, for a run with no
    controller on ``distill.weight``."""
    packing: bool = False
    """TRL's ``SFTConfig.packing`` (several examples per sequence); ``sft`` only."""
    optim: str | None = Field(default=None, min_length=1)
    """transformers' optimizer name (``adamw_torch_fused``, its default; ``adamw_8bit``,
    ``paged_adamw_8bit``: bitsandbytes' 8-bit state, paged to CPU memory under pressure).
    Checked against transformers' own list where it is installed, before anything is
    spent."""
    gradient_checkpointing: bool | None = None
    """Recompute activations in the backward pass instead of keeping them; undeclared, TRL's
    default, which is on (TRL 1.14.2 ``_BaseConfig``, ``base_config.py:61``)."""
    activation_offloading: bool = False
    """TRL's activation offloading: the activations saved for the backward pass wait in
    CPU memory (``trl/models/activation_offloading.py``, on CUDA streams). Refused before
    anything is spent while the installed TRL is below 1.14.0: a stream race there corrupts
    the gradients (fixed by TRL PR #7195)."""
    padding_free: bool = False
    """Padding-free batching (TRL's ``SFTConfig.padding_free``): each batch's rows joined into
    one sequence, so no padded position is computed; ``sft`` only. On the ``actuator`` engine it
    is for the model families the engine has its attention function for (refused for another,
    before anything is spent; the receipt names, part by part, what ran and why not): in any
    ``dtype``, each
    row attends only to its own tokens and is first truncated to a declared ``max_length``
    (undeclared, nothing is truncated). On the ``trl`` engine the model loads with a
    FlashAttention kernel for it, the attention TRL requires. On ``trl`` and ``unsloth``, without
    ``packing`` the trainer runs TRL's own route, ``max_length=None``: TRL 1.14.2 refuses
    padding-free beside a ``max_length`` without packing (``sft_trainer.py:1286-1291``) and
    truncates on that length alone (``:1669``), so a declared ``max_length`` is refused beside
    it, and on ``trl`` rows longer than the model's context are the user's to truncate. With
    ``packing``, TRL's bfd packing is itself padding-free and keeps the length; on the ``trl``
    engine the key then loads the FlashAttention kernel."""
    use_liger_kernel: bool = False
    """Liger's Triton kernels, and a loss that never materializes the logits: Liger's fused
    cross-entropy on SFT on the ``trl`` engine, TRL's chunked log-probabilities on DPO and GRPO
    (TRL 1.14). transformers patches the model inside ``train()``; ORPO gets the kernels only. On
    ``training.engine: actuator`` SFT takes Liger's layer kernels when the trainer is built and
    never Liger's loss: the loss is the engine's ``fused_loss`` or the one TRL's ``loss_type``
    names (its default, chunked cross-entropy, does not materialize the logits either). With this
    switch on, DPO's per-token log-probabilities are the engine's ``fused_loss`` where it runs and
    TRL's chunked route where it does not. On every method a Liger kernel stays off where one of
    the engine's parts replaced what it patches: its RMSNorm where ``engine_args.fused_norm``
    runs, its SwiGLU or GeGLU where ``fused_lora`` fused the model's MLPs, and, on DPO, its rotary
    kernel where ``compile_layers`` runs."""
    engine: Literal["actuator", "trl", "unsloth", "mlx"] | None = None
    """Which engine trains the model. ``actuator``: Actuator's own, what ``actuator train`` writes
    on an NVIDIA GPU: transformers loads the model, PEFT holds the adapter and TRL's trainer for
    the method trains it, with Actuator's fast path, each part a switch in ``engine_args``; it
    trains every method ``trl`` trains and takes what ``trl`` takes, but ``training.padding_free``
    only for a model family the engine has its attention function for, and
    ``model_args.attn_implementation`` only beside ``engine_args: {fast_attention: false}``; each
    part runs on the model families the engine has it for, and the receipt names, part by part,
    what ran and why not. ``trl``: TRL as it is, the
    reference, and what undeclared means.
    ``unsloth``: Unsloth's kernels under TRL's own trainers (CUDA GPUs, each holding the whole
    model; SFT, DPO, GRPO, KTO, ORPO or a reward model on a LoRA adapter, guardrails but no
    controller), written only where you choose it. ``mlx``: mlx-lm on an Apple Silicon Mac (SFT,
    and DPO, ORPO and GRPO through mlx-lm-lora, on a LoRA adapter, nothing attached). Whether
    this machine can run it is checked before anything is spent."""
    use_vllm: bool | None = None
    """Completions are sampled with vLLM, much faster than with the model being trained (TRL's
    ``use_vllm``): GRPO, and distillation with ``distill_on_policy``. CUDA with vLLM installed,
    checked before anything is spent."""
    vllm_mode: Literal["colocate", "server", "async"] | None = None
    """Where vLLM runs: ``colocate`` on the training GPU, sharing its memory, or
    ``server`` (``trl vllm-serve`` on the last GPU while the others train; Actuator starts and
    stops it). ``async``, GRPO only, in one training process: the server as in ``server`` (two
    GPUs in all), generating the next batch while the current one trains, the overlap Axolotl's
    asynchronous GRPO runs when asked for (``async_prefetch``); TRL's correction for completions
    sampled by weights one step behind stays on (``vllm_importance_sampling_correction``,
    ``grpo_config.py:920-921``), in its ``token_truncate`` mode, Axolotl's for this overlap,
    unless ``trainer_args.vllm_importance_sampling_mode`` names another; no
    ``transform.environment`` is played. Only with
    ``use_vllm``; undeclared, TRL's default (``colocate``), which ``actuator train`` keeps unless
    you type ``--vllm-mode``, but for GRPO under ``--gpus 2``, where it writes ``async`` (the
    fastest of the three on two GPUs as measured) where one GPU holds the training."""
    assistant_only_loss: bool | None = None
    """Train on the assistant's turns of conversation rows only, not on the user's (TRL's
    ``SFTConfig.assistant_only_loss``). Undeclared, it is on for conversation rows wherever TRL
    has a training chat template for the model and off otherwise, as Axolotl and Unsloth do,
    and the receipt records which; ``true`` requires it (refused before anything is spent where
    TRL cannot); ``false`` trains on every token. Prompt-completion rows train on the completion
    only either way (TRL's ``completion_only_loss``); framed as a user and an assistant turn for a
    model with a chat template, they count as conversation rows, so the receipt records
    assistant-only training as on, for the same tokens. SFT only."""
    warmup_ratio: float | None = Field(default=None, ge=0, lt=1)
    """The fraction of the run's steps over which the learning rate rises from zero to its
    value (transformers' ``warmup_steps`` given as a ratio), from 0 up to but not including 1."""
    weight_decay: float | None = Field(default=None, ge=0)
    """How strongly each step pulls the trained weights toward zero, a guard against
    overfitting (transformers' ``weight_decay``)."""
    lr_scheduler_type: str | None = Field(default=None, min_length=1)
    """How the learning rate moves after the warmup: ``linear`` decays it to zero, ``cosine``
    along a cosine, ``constant`` holds it (transformers' ``lr_scheduler_type``; the installed
    transformers' list is checked before anything is spent)."""
    select_best: bool | None = None
    """Score the development rows each epoch and keep the checkpoint that scored best rather
    than the last (transformers' ``load_best_model_at_end``: the evaluation loss on SFT and
    DPO, the mean reward on GRPO), on the data step's split."""
    early_stopping_patience: int | None = Field(default=None, gt=0)
    """Stop when the development rows' score has not improved for this many evaluations
    (transformers' ``EarlyStoppingCallback``); the run keeps its step budget as the most it
    trains. Needs ``select_best``, which scores them."""
    save_steps: int | None = Field(default=None, gt=0)
    """Save a checkpoint every this many optimizer steps, into the run's ``checkpoints/``, so
    a stopped run can resume (transformers' ``save_steps``). Undeclared, none is kept but
    ``select_best``'s."""
    save_total_limit: int | None = Field(default=None, gt=0)
    """Keep only this many of ``save_steps``' checkpoints, the newest (transformers'
    ``save_total_limit``)."""
    resume_from_checkpoint: str | None = Field(default=None, min_length=1)
    """A checkpoint directory to continue training from (transformers'
    ``train(resume_from_checkpoint=...)``); ``actuator resume`` writes it."""
    report_to: Annotated[tuple[str, ...], BeforeValidator(_names)] = ()
    """Where the run's metrics are also sent, by transformers' integration names
    (``trackio``, ``tensorboard``, ``wandb``, ...; one name, several comma-separated, or a
    list, as transformers' own ``report_to`` takes them). Undeclared, nowhere: nothing leaves
    this computer."""
    qat_scheme: str | None = Field(default=None, min_length=1)
    """Quantization-aware training: train the adapter on a base that simulates the quantized
    format it will be exported in, by Unsloth's scheme names (``int4``, ``int8-int4``,
    ``fp8-int4``, ``fp8-fp8``, ...), one vocabulary on the ``actuator``, ``trl`` and ``unsloth``
    engines (torchao on ``actuator`` and ``trl``).
    Checked against the engine before anything is spent."""
    distill_on_policy: bool = False
    """Distillation on the student's own answers: the student samples, the teacher scores its
    tokens (TRL's ``DistillationTrainer``, generalized JSD). Distillation only; it has no
    ``distill_weight`` (its loss is the divergence alone)."""
    chat_template: str | None = Field(default=None, min_length=1)
    """A model id or path whose chat template is copied onto the trained model's tokenizer
    (TRL's ``clone_chat_template``), for a base model with none; the gate and the export use
    it too."""
    enable_thinking: bool | None = None
    """Switch a reasoning model's thinking on or off where its chat template has the switch
    (``enable_thinking``); undeclared, the template's own default."""
    expandable_segments: bool | None = None
    """Let PyTorch's CUDA memory allocator grow its blocks instead of fragmenting memory
    (``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True``, as Axolotl's CLI and Unsloth set it).
    CUDA only."""
    device: Literal["cpu", "mps", "cuda"] | None = None
    """The device to train on (``cpu``, ``mps`` for an Apple Silicon GPU, ``cuda``), declared
    together with ``dtype``. Undeclared, CUDA when present, else the CPU; ``sft.device`` is also
    accepted."""
    dtype: Literal["float32", "float16", "bfloat16"] | None = None
    """The precision the weights train in (``float32``, ``float16``, ``bfloat16``), without
    the trainer's automatic mixed precision; declared together with ``device``. ``sft.dtype``
    is also accepted."""


DENSE_UNSCALED_MODEL_TYPES = frozenset({"llama", "mistral", "qwen2", "qwen3", "qwen3_5_text"})
"""The model types for which TRL 1.14.2's chunked log-probabilities and the fused held-out scorer
compute the model's own logits exactly: dense, so TRL's chunked DPO
never meets the Mixture-of-Experts auxiliary loss it refuses (``dpo_trainer.py:910-916``), and
with nothing applied after the head, so the projection is the logits. Each is the model type of
the text decoder, the key a family is known by however its checkpoint loads (a configuration's
``get_text_config()``; a ``config.json`` read as a mapping, its ``text_config`` section where it
has one). transformers 5.15: ``model_type`` "llama", "mistral", "qwen2", "qwen3" and
"qwen3_5_text" (``configuration_llama.py:46``, ``configuration_mistral.py:45``,
``configuration_qwen2.py:42``, ``configuration_qwen3.py:41``, ``configuration_qwen3_5.py:56``);
none of the five configs has ``output_router_logits`` or a post-head scaling field (Qwen3.5's
text config declares no experts, ``configuration_qwen3_5.py:80-106``), and each
CausalLM returns ``self.lm_head(hidden_states)`` as its logits (``modeling_llama.py:480``,
``modeling_mistral.py:453``, ``modeling_qwen2.py:465``, ``modeling_qwen3.py:495``,
``modeling_qwen3_5.py:1637``, and Qwen3.5's image-text class at ``:1780``). Not by type alone:
``gemma4_text``, whose configuration may soft-cap the logits after the head
(``final_logit_softcapping``, ``configuration_gemma4.py:173``, applied at
``modeling_gemma4.py:1877-1880``), and ``gpt_oss``, a Mixture-of-Experts model whose router loss
is on by its configuration (``router_aux_loss_coef``, ``configuration_gpt_oss.py:61``, added at
``modeling_gpt_oss.py:663-672``). All five are in liger-kernel's ``MODEL_TYPE_TO_APPLY_LIGER_FN``
as the Linux install resolves it (``monkey_patch.py:3783``; ``:3797``, ``:3805``, ``:3812``,
``:3813``, ``:3821``). Of the models ``actuator/ui/models.json`` lists, the Qwen2.5 ones are
"qwen2" and Qwen3.5 4B's text decoder is "qwen3_5_text", both among these; Gemma 4 E2B's is
"gemma4_text", and its ``config.json`` at the listed revision soft-caps the logits
(``text_config.final_logit_softcapping`` 30.0), so it is not. ``actuator train`` writes
``training.use_liger_kernel`` for DPO and GRPO only for these, TRL's own default
(off) and Axolotl's opt-in (``dpo_use_liger_kernel``) elsewhere; ``adapters/trl/measure`` fuses
the held-out scorer only for these."""

ENGINE_KINDS: dict[str, tuple[tuple[str, ...], str]] = {
    # Unsloth 2026.10.8 patches every TRL trainer it finds: each `trl.trainer.*_trainer` module
    # (TRL 1.14.2's kto_trainer and reward_trainer among them) and the experimental ones, orpo
    # among them, and loads a sequence classifier for a reward model, so KTO, ORPO and reward
    # models train on it.
    # Distillation stays on TRL: the engine is refused beside it.
    "unsloth": (
        ("sft", "dpo", "grpo", "kto", "orpo", "reward"),
        (
            "the unsloth engine trains SFT, DPO, GRPO, KTO, ORPO and reward models; "
            "distillation trains on TRL"
        ),
    ),
    # mlx-lm's LoRA SFT; DPO, ORPO and GRPO through mlx-lm-lora.
    "mlx": (
        ("sft", "dpo", "orpo", "grpo"),
        (
            "the mlx engine trains SFT with mlx-lm and DPO, ORPO and GRPO with mlx-lm-lora; KTO, "
            "reward models and distillation train with PyTorch"
        ),
    ),
}
"""``training.engine`` -> (the methods it trains, why the others do not); ``trl`` and
``actuator`` train all."""

FAST_PATH_PARTS = (
    "fused_lora",
    "fast_attention",
    "fused_nf4",
    "fused_norm",
    "fused_loss",
    "compile_layers",
    "lean_step",
)
"""The parts of the ``actuator`` engine's fast path: each a boolean key of ``engine_args`` beside
``training.engine: actuator``, on when absent (``ApplianceRecipe.engine_args`` says what each
does)."""

MLX_REFUSED = (
    "select_best",
    "optim",
    "packing",
    "padding_free",
    "use_liger_kernel",
    "activation_offloading",
    "expandable_segments",
    "device",
    "dtype",
    "early_stopping_patience",
    "save_steps",
    "save_total_limit",
    "resume_from_checkpoint",
    "report_to",
    "qat_scheme",
    "chat_template",
    "enable_thinking",
    "use_vllm",
    "vllm_mode",
)
"""``training:`` keys mlx-lm's LoRA training has no counterpart for, refused beside
``engine: mlx``: its own
optimizer and loop, no packing or padding-free batching, CUDA-only levers, Apple's GPU in the
model's precision; and the run-hygiene, tracking, QAT and template keys, which the TRL and
Unsloth engines apply, and vLLM (mlx-lm-lora's GRPO samples with mlx-lm).
It honours the rate, length, batch, accumulation, warmup, decay, scheduler, gradient
checkpointing and ``assistant_only_loss`` (as mlx-lm's ``mask_prompt``)."""

GRPO_NUM_GENERATIONS = 8
"""TRL 1.14.2's ``GRPOConfig.num_generations`` default (``grpo_config.py:479-480``): each
prompt is sampled this many times, so one epoch of GRPO is this many rows per prompt
(``RepeatSampler``'s ``mini_repeat_count``, ``grpo_trainer.py:1270-1277``)."""
GRPO_NUM_ITERATIONS = 1
"""TRL 1.14.2's ``GRPOConfig.num_iterations`` default (``grpo_config.py:684-687``): the updates
each generation batch is reused for (``RepeatSampler``'s ``repeat_count``)."""


def steps_for_epochs(
    rows: int,
    epochs: int,
    *,
    kind: str,
    batch: int,
    accumulation: int,
    processes: int = 1,
    shape: str | None = None,
    trainer_args: Mapping[str, Any] | None = None,
) -> tuple[int, str]:
    """``budget.epochs`` as one fixed step count, and the arithmetic in words for a comment:
    the optimizer steps TRL's trainer takes over that many passes.

    One optimizer step consumes ``batch × accumulation × processes`` rows (transformers counts
    ``ceil`` of them per pass). KTO trains a preference pair as two unpaired rows
    (``trl.data_utils.unpair_preference_dataset``, which ``adapters/trl/methods.py`` applies).
    GRPO samples each prompt ``num_generations`` times, keeps whole generation batches only and
    reuses each for ``num_iterations`` updates (TRL 1.14.2's ``RepeatSampler``,
    ``trainer/utils.py``, drops a partial last batch); both are read from ``trainer_args`` where
    set, else TRL's defaults (:data:`GRPO_NUM_GENERATIONS`, :data:`GRPO_NUM_ITERATIONS`)."""
    per_step = batch * accumulation * processes
    where = f"({batch} per device × {accumulation} accumulation × {processes} process(es))"
    if kind == "grpo":
        generations = _count(trainer_args, "num_generations", GRPO_NUM_GENERATIONS)
        iterations = _count(trainer_args, "num_iterations", GRPO_NUM_ITERATIONS)
        seen = rows * generations
        per_pass = seen // per_step * iterations
        if per_pass < 1:
            raise ActuatorRefusal(
                f"One pass over {rows} prompts fills no whole batch of completions: GRPO "
                f"samples {generations} completions per prompt and trains on {per_step} at a "
                f"time (batch × accumulation × processes), so it needs at least "
                f"{math.ceil(per_step / generations)} prompts. Add prompts, or lower "
                f"training.per_device_train_batch_size."
            )
        counted = f"{rows} prompts × {generations} completions each (GRPO's num_generations)"
        formula = f"floor({seen} / {where}) × {iterations} iteration(s)"
    else:
        seen = rows * 2 if kind == "kto" and shape == "preference" else rows
        per_pass = math.ceil(seen / per_step)
        counted = (
            f"{rows} preference pairs, unpaired into {seen} rows (KTO)"
            if seen != rows
            else f"{rows} training rows"
        )
        formula = f"ceil({seen} / {where})"
    steps = per_pass * epochs
    return steps, f"{epochs} epoch(s) over {counted}: {formula} × {epochs} = {steps} steps"


def _count(trainer_args: Mapping[str, Any] | None, key: str, default: int) -> int:
    """A positive whole ``trainer_args`` value, else ``default`` (a bad value is TRL's config's
    to refuse, before anything is spent)."""
    value = (trainer_args or {}).get(key)
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return default


TOGGLE_KINDS: dict[str, tuple[tuple[str, ...], str]] = {
    # SFTConfig.padding_free (sft_config.py:239). DPOConfig declares one (dpo_config.py:209)
    # but DPOTrainer switches it off with a warning (dpo_trainer.py:718-725); KTOConfig,
    # ORPOConfig and GRPOConfig have none; the distillation tier packs nothing, as with
    # `packing`.
    "padding_free": (
        ("sft",),
        "TRL 1.14.2 batches padding-free on SFT only (its DPOTrainer switches the flag off)",
    ),
    # SFTConfig (sft_config.py:294, the config the distill tier trains with), DPOConfig
    # (dpo_config.py:316), KTOConfig (kto_config.py:222). ORPOConfig and GRPOConfig have no
    # such field.
    "activation_offloading": (
        ("sft", "distill", "dpo", "kto"),
        "TRL 1.14.2's ORPOConfig and GRPOConfig have no activation_offloading",
    ),
    # TrainingArguments.use_liger_kernel, on every config. Not: distill (its KL reads the
    # student's logits, which Liger's fused loss never materializes). kto: in TRL 1.9.2,
    # under LoRA TRL sets ref_model None (kto_trainer.py:912-917) and builds the fused loss with
    # use_ref_model=False (:978), so Liger discards the reference it is passed
    # (liger-kernel 0.8.4 chunked_loss/fused_linear_unpaired_preference.py:207-218) and
    # trains on raw log-probabilities (kto_loss.py:55-58), not KTO. The DPO anchor tier, whose
    # reference is snapshotted on stock kernels before transformers applies Liger inside
    # train() (trainer.py:1391-1392), is refused at compile (compile.py, beside the lora:
    # refusal); the SFT anchor tier's reference, the model with its LoRA adapter disabled,
    # runs through the same kernels as the readings. TRL 1.14 scores KTO's reference with
    # the adapter disabled on the Liger path too
    # (kto_trainer.py:1519-1547); kto stays refused until that is verified.
    "use_liger_kernel": (
        ("sft", "dpo", "orpo", "grpo"),
        (
            "distillation's KL needs the student's logits, which Liger's fused loss never "
            "materializes; KTO is refused until verified on TRL 1.14: on TRL "
            "1.9.2 its fused loss dropped the reference under LoRA (kto_trainer.py:917, "
            ":978), and 1.14 scores the reference with the adapter disabled on the Liger "
            "path (kto_trainer.py:1519-1547), not yet verified here"
        ),
    ),
    # SFTConfig.assistant_only_loss (sft_config.py:271); the distillation tier's loss is its
    # own, and the preference and RL configs have none.
    "assistant_only_loss": (("sft",), "TRL 1.14.2's assistant_only_loss is an SFTConfig field"),
    # GRPOConfig.use_vllm and vllm_mode (grpo_config.py:582-596) and DistillationConfig's
    # (distillation_config.py:296-303): the methods that generate while they train. On distill,
    # only with distill_on_policy (the off-policy tier generates nothing), checked below.
    "use_vllm": (
        ("grpo", "distill"),
        "only GRPO and on-policy distillation generate completions while they train",
    ),
    "vllm_mode": (
        ("grpo", "distill"),
        "only GRPO and on-policy distillation generate completions while they train",
    ),
    # The builders that pass the development rows as eval_dataset: SFT and DPO (adapters/trl/
    # appliance.py `_sft` and `_dpo`, through `dev_dataset_for`), GRPO (its builder in
    # adapters/trl/methods.py, ranking on the development rows' mean reward, `best_metric`).
    # This row is the rule's one home; the appliance keeps no list of its own.
    "select_best": (
        ("sft", "dpo", "grpo"),
        (
            "keeping the best checkpoint on the development rows is built for SFT, DPO and "
            "GRPO, whose trainers here evaluate them; the other methods keep their last step"
        ),
    ),
}
"""``training:`` toggle -> (the methods whose trainers take it, why the others do not), read
from the installed TRL 1.14.2 at the lines in each row's comment. ``optim`` and
``gradient_checkpointing`` are on every method's config and are not listed."""


_COEFFICIENTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "beta": ("loss.beta", _BETA_KINDS),
    "distill_weight": ("distill.weight", ("distill",)),
}
"""``training:`` coefficient -> (the knob a controller would write it through, the kinds
that have it)."""


class LoRASettings(_Strict):
    """``lora:``, a PEFT LoRA adapter trained in place of the full weights (TRL's ``peft_config``).

    ``lora: {}`` takes every default; :data:`LORA_DEFAULTS_WHY` gives each one's source. The
    export merges the adapter into the weights it trained (PEFT's ``merge_and_unload``), so
    the artifact is the model the ship-gate scored.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    r: int = Field(default=32, gt=0)
    """The adapter's rank (PEFT's ``r``): larger trains more parameters and takes more memory."""
    alpha: float = Field(default=32.0, gt=0)
    """The adapter's scale (PEFT's ``lora_alpha``); its update is weighted by alpha / rank."""
    dropout: float = Field(default=0.0, ge=0, lt=1)
    """The share of the adapter's inputs dropped while it trains (PEFT's ``lora_dropout``),
    from 0 up to but not including 1."""
    targets: Literal["all-linear"] | tuple[str, ...] = "all-linear"
    """Which layers carry an adapter (PEFT's ``target_modules``): ``all-linear`` (every linear
    layer but the output head), or a list of module names such as ``[q_proj, v_proj]``."""


LORA_DEFAULTS_WHY: dict[str, str] = {
    "r": "the study's own library default rank (tinker_cookbook/supervised/train.py:126); "
    "LoRA Without Regret finds rank 1 already matches full fine-tuning for RL",
    "alpha": "LoRA Without Regret: alpha 32 with 1/r scaling, which makes the best learning "
    "rate nearly independent of rank",
    "dropout": "PEFT LoraConfig's default",
    "targets": "LoRA Without Regret: every layer, MLP especially; attention-only LoRA trails "
    "(PEFT's all-linear: every linear layer but the output head)",
}


_FULL_RATE: dict[str, tuple[float, str]] = {
    **dict.fromkeys(("sft", "distill"), (2e-5, "SFTConfig")),
    **{kind: (1e-6, f"{kind.upper()}Config") for kind in _BETA_KINDS},
    # TRL's reward example (v0.23.0 examples/scripts/reward_modeling.py:23-52), not RewardConfig's
    # 1e-4 (reward_config.py:97-99); _RATE_SOURCE says why
    "reward": (1e-5, "RewardConfig"),
    "distill_on_policy": (1e-6, "DistillationConfig"),  # distillation_config.py:171-173
}
"""TRL 1.14.2's own ``learning_rate`` default per method's config class (read from the
installed dataclasses; the distillation tier trains with ``SFTConfig``, on-policy distillation
with ``DistillationConfig``), except the reward model's (:data:`_RATE_SOURCE`)."""

_INHERITED = (
    "transformers 5.15.1's TrainingArguments default (training_args.py:767, :839-840), which "
    "TRL 1.14.2's {config} inherits"
)
"""Where the generic 8 per device × 1 accumulation comes from: no TRL 1.14.2 config sets
``per_device_train_batch_size`` or ``gradient_accumulation_steps`` of its own (read: none of
``trl/trainer/*_config.py`` or ``trl/experimental/orpo/orpo_config.py`` declares either), so
each inherits ``TrainingArguments``'."""

_PAIRED_BATCH_KINDS = ("dpo", "orpo", "kto", "reward")
"""The methods whose default is 2 per device × 4 accumulation (:data:`_PAIRED_BATCH_WHY`)."""
_PAIRED_BATCH_WHY = (
    "the preference and reward-model practice: Axolotl's DPO, ORPO and reward-model examples "
    "(0ffa4cc; examples/llama-3/instruct-dpo-lora-8b.yml:55-56, "
    "examples/mistral/orpo/mistral-qlora-orpo.yml:49-50, examples/qwen2/dpo.yaml:38-39, "
    "examples/qwen2/reward-model.yaml:29-30: micro_batch_size 2, gradient_accumulation_steps 4) "
    "and Unsloth Studio's default (batch size 2, gradient accumulation steps 4); a preference "
    "row is two sequences, so 2 rows are LoRA SFT's 4 sequences at a time, and LoRA DPO of "
    "Qwen/Qwen2.5-14B-Instruct sharded with FSDP2 over two RTX 3090s (24 GB each) ran out of "
    "GPU memory at 8 per device (one run) and trained at 2 (two runs)"
)
"""Why DPO, ORPO, KTO and reward models default to 2 per device."""

_RATE_SOURCE: dict[str, str] = {
    "reward": (
        "TRL's reward example (v0.23.0 examples/scripts/reward_modeling.py:23-52; TRL 1.14.2's "
        "RewardConfig default 0.0001, times 10, diverged in one 512-step LoRA run of "
        "Qwen/Qwen2.5-7B-Instruct on an RTX PRO 6000)"
    ),
}
"""The source of a full-parameter rate in :data:`_FULL_RATE` that is not TRL 1.14.2's config
default. The reward model's: RewardConfig's 1e-4 times 10 diverged in one 512-step LoRA run
of Qwen/Qwen2.5-7B-Instruct on an RTX PRO 6000 (held-out pairwise accuracy 0.395 -> 0 on 200
pairs); TRL's last reward example trains full weights at 1e-5 and LoRA at 1e-4."""

_LORA_RATE: dict[str, tuple[float, str]] = {
    "dpo": (
        5e-5,
        (
            "Unsloth's DPO rate: Unsloth 2026.11.9 gives every TRL trainer it runs learning_rate "
            "5e-05 (unsloth/models/rl.py:3492-3501), and its Gemma 4 DPO notebook trains at it for "
            "60 steps, noting \"Reduce to 5e-6 for long training runs\" (unslothai/notebooks "
            "22798df, python_scripts/Gemma4_(E4B)-DPO.py:210-211), and its Zephyr DPO notebook "
            "trains three epochs at 5e-6 (Zephyr_(7B)-DPO.py:356-357); TRL 1.14.2's DPOConfig "
            "1e-6 (dpo_config.py:155-157) times 10 for LoRA is 1e-5, at which one pass of LoRA "
            "DPO of Qwen/Qwen2.5-7B-Instruct on UltraFeedback pairs, on one RTX PRO 6000 GPU, "
            "left the held-out preference accuracy where it was (three runs), and Unsloth's DPO, "
            "at 5e-5 for TRL's three passes, raised it on every run"
        ),
    ),
}
"""A LoRA learning rate that replaces the general rule (the full-parameter rate times 10):
DPO's, Unsloth's own (``unsloth/models/rl.py:3492-3501``, Unsloth 2026.11.9, read in the
installed wheel; the regenerated ``DPOConfig`` its DPO trains with, and its Gemma 4 DPO
notebook's). Full-parameter DPO keeps TRL's 1e-6."""


def training_defaults(
    kind: str, *, lora: bool, on_policy: bool = False
) -> dict[str, tuple[Any, str]]:
    """The published defaults for one method: ``{recipe key: (value, why)}``; ``on_policy``:
    distillation with ``training.distill_on_policy``.

    For ``actuator train`` to write into a recipe with each reason beside it, so the run
    trains on exactly the printed values. Full-parameter values are TRL's own defaults for
    the method (the reward model's rate: :data:`_RATE_SOURCE`); under LoRA the learning rate
    is ten times the full-parameter rate, the "LoRA Without Regret" rule ("the optimal LR for
    LoRA is consistently 10x the one used for FullFT in the same application"; fitted 9.8,
    about 15x anecdotally under ~100 steps), which its authors' library also returns
    (tinker-cookbook 0.6.1 ``hyperparam_utils.py:66``, ``get_lora_lr_over_full_finetune_lr``),
    but for DPO's, Unsloth's own (:data:`_LORA_RATE`). Warmup, weight decay and scheduler are Unsloth's
    defaults (:data:`SCHEDULE_DEFAULTS`). The batch is transformers' generic 8 per device × 1
    accumulation, which every TRL config inherits (:data:`_INHERITED`), except: DPO, ORPO, KTO
    and reward models train 2 per device with accumulation 4, Axolotl's and Unsloth Studio's
    practice for these methods (:data:`_PAIRED_BATCH_WHY`);
    distillation at batch 1 with accumulation 8, the convention for a loss over both models' full
    logits; LoRA SFT at 4 (:data:`SFT_LORA_DEFAULTS`). Each keeps 8 rows per
    optimizer step but LoRA SFT's 4. ``actuator train`` then lowers a batch it chose where the
    memory estimate says it does not fit (``train._fit_memory``).
    """
    lora = lora and kind in _LORA_KINDS  # the others train their full weights
    on_policy = on_policy and kind == "distill"
    rate, config = _FULL_RATE["distill_on_policy" if on_policy else kind]
    trl = f"TRL 1.14.2's {config} default"
    source = _RATE_SOURCE.get(kind, trl)  # the learning rate's; every other key cites trl
    out: dict[str, tuple[Any, str]] = {
        "training.learning_rate": (
            _LORA_RATE[kind]
            if lora and kind in _LORA_RATE
            else (
                float(f"{rate * 10:g}"),
                (
                    f"{source} {rate:g} for full fine-tuning, times 10 for LoRA (LoRA Without "
                    f"Regret, Thinking Machines, 2025-09-29)"
                ),
            )
            if lora
            else (rate, f"{source}, full fine-tuning")
        ),
        "training.max_length": (
            (512, f"{trl} max_completion_length: the longest sampled completion")
            if kind == "grpo" or on_policy
            else (1024, f"{trl}: tokens per example; a longer one is truncated")
        ),
        "training.per_device_train_batch_size": (8, f"{_INHERITED.format(config=config)}"),
        "training.gradient_accumulation_steps": (1, f"{_INHERITED.format(config=config)}"),
    }
    if kind in _PAIRED_BATCH_KINDS:  # 8 rows per step, 2 at a time
        out["training.per_device_train_batch_size"] = (2, _PAIRED_BATCH_WHY)
        out["training.gradient_accumulation_steps"] = (
            4,
            (
                f"keeps the 8 rows per optimizer step of {_INHERITED.format(config=config)} "
                f"(8 per device × 1), so the learning rate and the step count stay those of "
                f"batch 8"
            ),
        )
    if kind == "distill":  # its KL holds both models' full logits
        out["training.per_device_train_batch_size"] = (
            1,
            (
                "the convention for distillation whose loss holds the student's and the "
                "teacher's full-vocabulary logits, about 40 bytes per batch × length × vocabulary "
                "entry against SFT's 8-14: "
                "TRL 1.14.2's GKD trainer trains a 0.5B student on a 1.5B teacher at "
                "per_device_train_batch_size=1 (docs/source/gkd_trainer.md:71), Unsloth's "
                "knowledge-distillation notebook at 1 (unslothai/notebooks "
                "Qwen3_(0.6B)-Knowledge_Distillation.py:365), Axolotl's at micro_batch_size 1 "
                "(v0.21.0 tests/e2e/integrations/test_kd.py:56)"
            ),
        )
        out["training.gradient_accumulation_steps"] = (
            8,
            (
                f"keeps the effective batch of {_INHERITED.format(config=config)} (8 per device "
                f"× 1) at batch 1, so the learning rate and the step count stay those of batch 8"
            ),
        )
    if kind in _BETA_KINDS:
        out["training.beta"] = (0.0 if kind == "grpo" else 0.1, f"{trl}")
    if lora:
        for key, why in LORA_DEFAULTS_WHY.items():
            out[f"lora.{key}"] = (LoRASettings.model_fields[key].default, why)
    out.update(SCHEDULE_DEFAULTS)
    if kind == "sft" and lora:  # LoRA and QLoRA (SFT_LORA_DEFAULTS says why)
        out.update(SFT_LORA_DEFAULTS)
    return out


_AXOLOTL = "Axolotl v0.21.0's LoRA quick start (examples/llama-3/lora-1b.yml"
_IFEVAL_GAIN = (
    "measured on LoRA SFT of Qwen/Qwen2.5-7B-Instruct on 2,000 conversations from "
    "HuggingFaceH4/no_robots, three seeds each on an RTX PRO 6000: +2.09 IFEval points "
    "[+0.31, +3.88] over the general defaults at equal held-out NLL"
)
SFT_LORA_DEFAULTS: dict[str, tuple[Any, str]] = {
    "lora.r": (16, f"{_AXOLOTL}:20, lora_r: 16); {_IFEVAL_GAIN}"),
    "lora.dropout": (
        0.05,
        (
            f"Axolotl v0.21.0's LoRA quick start sets lora_dropout: 0.05; the fused LoRA layers "
            f"of Actuator's own engine (engine_args.fused_lora) take this dropout and apply it "
            f"inside them; {_IFEVAL_GAIN}"
        ),
    ),
    "training.per_device_train_batch_size": (
        4,
        (
            f"{_AXOLOTL}:38-39, micro_batch_size 2 × gradient_accumulation_steps 2: the same "
            f"4 rows per optimizer step); {_IFEVAL_GAIN}"
        ),
    ),
    "training.max_length": (
        2048,
        (
            f"{_AXOLOTL}:15, sequence_len: 2048): tokens per example, a longer one is "
            f"truncated; {_IFEVAL_GAIN}"
        ),
    ),
    "training.lr_scheduler_type": (
        "cosine",
        f"{_AXOLOTL}:43, lr_scheduler: cosine); {_IFEVAL_GAIN}",
    ),
    "training.weight_decay": (0.0, f"{_AXOLOTL}:60, weight_decay: 0.0); {_IFEVAL_GAIN}"),
}
"""SFT's LoRA defaults that replace the general ones in :func:`training_defaults`: Axolotl
v0.21.0's LoRA quick start (``examples/llama-3/lora-1b.yml``, sha256 ``e2ff7449…``, read at the
tag), adopted for SFT only, the one method the comparison each reason states covers. Its
alpha 32 (``:21``), every linear layer (``:23-30``), learning rate 2e-4 (``:44``) and warmup
ratio 0.1 (``:57``) are already Actuator's; its 8-bit AdamW (``:42``), held-out tenth
(``:9``) and packing (``:16``) are not copied. A hand-written recipe takes ``LoRASettings``'
own field defaults, not this set."""


_UNSLOTH = "Unsloth 2026.10.8's default for every TRL trainer it runs"
SCHEDULE_DEFAULTS: dict[str, tuple[Any, str]] = {
    # One published default set, Unsloth 2026.10.8's own, so the three values agree with each
    # other and with the engine.
    "training.warmup_ratio": (
        0.1,
        (
            f"{_UNSLOTH} (warmup over 0.1 of the steps); its "
            f"LoRA guide recommends 5-10% of the steps"
        ),
    ),
    "training.weight_decay": (
        0.001,
        f"{_UNSLOTH}: a small decay, a light guard against overfitting",
    ),
    "training.lr_scheduler_type": (
        "linear",
        (
            f"transformers' default (training_args.py:778), which {_UNSLOTH} keeps "
            f"(it sets no scheduler of its own); its LoRA guide recommends "
            f"linear or cosine"
        ),
    ),
}
"""Warmup, weight decay and scheduler, ``{recipe key: (value, why)}``: what ``actuator train``
writes for every method and engine (the mlx engine maps them onto mlx-lm's own schedule)."""


class SFTSettings(_Strict):
    """Native TRL settings for SFT: the device and dtype it trains in.

    Its four training keys (``max_length``, ``learning_rate``, ``per_device_train_batch_size``,
    ``gradient_accumulation_steps``) are ``training:``'s, also accepted here; a key may be
    declared in one of the two blocks, never both. Lax for the reason
    :class:`TrainingSettings` is.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    max_length: int | None = Field(default=None, gt=0)
    learning_rate: float | None = Field(default=None, ge=0)
    per_device_train_batch_size: int | None = Field(default=None, gt=0)
    gradient_accumulation_steps: int | None = Field(default=None, gt=0)
    device: Literal["cpu", "mps", "cuda"]
    dtype: Literal["float32", "float16", "bfloat16"]


class ProbeScores(_Strict):
    """``probe_scores:``, probe scores taken during the run.

    ``cadence`` is how often, in optimizer steps (``"10step"``). ``items`` names, per
    preserve pack, the item indices to score; absent, every preserve pack is scored on
    every item. The appliance writes one row per pack per scoring to
    ``probe-scores.jsonl``; the receipt is unchanged. ``actuator search`` writes
    ``items`` into each trial's recipe so a trial scores only its development items.
    """

    cadence: str
    items: dict[str, tuple[Annotated[int, Field(ge=0)], ...]] | None = None

    @field_validator("cadence")
    @classmethod
    def _steps_only(cls, v: str) -> str:
        from actuator.contract.events import Cadence

        try:
            cadence = Cadence.parse(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(str(exc)) from None
        if cadence.unit != "step":
            raise ValueError(f"{v!r}: probe scores are taken at optimizer steps; write '<N>step'")
        return v

    @property
    def every(self) -> int:
        """The cadence in optimizer steps."""
        from actuator.contract.events import Cadence

        return Cadence.parse(self.cadence).n


class NamedRecipes(_Strict):
    """``named_recipes:``, how ``actuator train`` composed the document: the named
    recipes in the order applied (``actuator/recipes/named``), then the keys the user typed,
    each replacing the composition's value. A record of the composition, like Hydra's
    ``overrides.yaml``; the receipt copies it to ``run.named_recipes``."""

    names: tuple[str, ...] = Field(min_length=1)
    overrides: dict[str, bool | int | float | str | tuple[str, ...] | dict[str, Any] | None] = (
        Field(default_factory=dict)
    )
    chosen: dict[str, str] = Field(default_factory=dict)
    """Keys ``actuator train`` chose from your data where you typed none, each with its value
    and why (``transform.reward``, picked from the rows' columns)."""


_SET_BY_LORA = {
    "r": "lora.r",
    "lora_alpha": "lora.alpha",
    "lora_dropout": "lora.dropout",
    "target_modules": "lora.targets",
}
OWNED_LORA_ARGS: dict[str, str] = {
    **_SET_BY_LORA,
    "task_type": "transform.kind (a language model, or a sequence classifier for reward)",
}
"""``lora_args`` keys the recipe already sets, each with the key that sets it: what
``methods.peft_config_for`` passes PEFT's ``LoraConfig``."""

_LOADED_IN_PLACE = "training.device (Actuator places the model on the device it trains on)"
OWNED_MODEL_ARGS: dict[str, str] = {
    "pretrained_model_name_or_path": "model",
    "revision": "model (its @revision)",
    "dtype": "training.dtype",
    "torch_dtype": "training.dtype",
    "quantization_config": "quantization",
    "load_in_4bit": "quantization",
    "load_in_8bit": "quantization",
    "device_map": _LOADED_IN_PLACE,
    "max_memory": _LOADED_IN_PLACE,
}
"""``model_args`` keys Actuator passes transformers' ``from_pretrained`` itself
(``adapters/trl/appliance.build_trainer``, ``_model_options``), each with the key that sets it;
``attn_implementation`` too: beside ``training.engine: actuator`` while its ``fast_attention`` part
is on (Actuator's attention function), and on the other engines beside
``training.padding_free``, which loads FlashAttention."""

OWNED_ENGINE_ARGS: dict[str, str] = {
    **_SET_BY_LORA,
    "model_name": "model",
    "revision": "model (its @revision)",
    "dtype": "training.dtype",
    "load_in_4bit": "quantization",
    "load_in_8bit": "quantization",
    "load_in_16bit": "quantization",
    "full_finetuning": "lora (the unsloth engine trains a LoRA adapter)",
    "use_exact_model_name": "model (Actuator loads exactly the model it names)",
    "fix_tokenizer": "the tokenizer Actuator loads, as on the actuator and trl engines",
    "device_map": _LOADED_IN_PLACE,
    "use_gradient_checkpointing": "training.gradient_checkpointing",
    "random_state": "run.seed",
    "fast_inference": "training.use_vllm",
    "max_seq_length": "training.max_length",
    "num_labels": "transform.kind: reward (one score per row)",
    "max_lora_rank": "lora.r",
    "gpu_memory_utilization": "trainer_args.vllm_gpu_memory_utilization",
    "qat_scheme": "training.qat_scheme",
    "bias": "lora_args.bias (PEFT's name, which reaches Unsloth's get_peft_model too)",
}
"""``engine_args`` keys Actuator passes Unsloth's ``FastLanguageModel.from_pretrained`` and
``get_peft_model`` itself (``adapters/trl/unsloth.load``), each with the key that sets it;
``max_seq_length`` only where it is passed (SFT, DPO, KTO, ORPO and reward models, without
padding-free batching), and
``num_labels`` only for a reward model (``adapters/trl/unsloth._arguments``)."""


class ApplianceRecipe(_Strict):
    """The appliance recipe document.

    **``run`` is optional and ``budget`` is not, and the asymmetry is the point.**
    The declared surface (``model / transform / preserve / controllers / packs /
    guardrails / compute / report``) names neither. ``run`` has a derivation
    nobody has to invent — ``run.id`` from the ``report:`` path the operator
    already chose, ``run.seed`` from the documented default of 0 — so it is
    optional. ``budget.steps`` has none: a step count cannot be read off this
    document, and a default would be a number from nowhere steering a real run's
    length, which is the class of thing this repo refuses.
    """

    run: RunSection = Field(default_factory=RunSection)
    model: str = Field(min_length=1)
    """A local path, or a Hub id pinned as ``owner/repo@revision`` — see
    :func:`hub_source` for why an unpinned Hub id is an identity hazard."""
    tokenizer: str | None = None
    sft: SFTSettings | None = None
    training: TrainingSettings | None = None
    lora: LoRASettings | None = None
    quantization: Literal["nf4", "affine4"] | None = None
    """The base model held in 4 bits while a ``lora:`` adapter trains on it (QLoRA), a toggle.
    ``nf4``: 4-bit NormalFloat through transformers' ``BitsAndBytesConfig`` with double
    quantization, computing in ``training.dtype`` (or ``sft.dtype``) else bfloat16; CUDA and
    bitsandbytes only.
    ``affine4``: mlx-lm's 4-bit affine quantization (``--quantize --q-bits 4 --q-mode
    affine``), beside ``training.engine: mlx`` only. The export merges the adapter
    into the unquantized base. This changes only the memory the base takes while the
    adapter trains. A model-load option,
    not a trainer argument, so it sits here rather than in ``training:``. Refused where this
    machine cannot run it, before anything is spent."""
    evaluation: RuntimeProfile | None = None
    probe_scores: ProbeScores | None = None
    named_recipes: NamedRecipes | None = None
    """Written by ``actuator train``: the named recipes and the typed keys that composed this
    document. A record, copied to the receipt; the keys themselves are in the document."""
    trainer_args: dict[str, Any] = Field(default_factory=dict)
    """Any other setting of the installed TRL config for this recipe's method, passed to it as
    written: ``SFTConfig`` (SFT and distillation), ``DPOConfig``, ``KTOConfig``, ``ORPOConfig``
    or ``GRPOConfig``; for example DPO's ``loss_type: ipo`` or GRPO's ``num_generations``. A
    name the config does not have is refused with the closest names it does, and a setting a
    recipe key already makes is refused naming that key. Not on the mlx engine."""
    lora_args: dict[str, Any] = Field(default_factory=dict)
    """Any other setting of PEFT's ``LoraConfig`` for the adapter, passed as written: for
    example ``use_dora: true``, ``use_rslora: true``, ``init_lora_weights: pissa`` or
    ``modules_to_save``. A name ``LoraConfig`` does not have is refused with the closest names it
    does, and one ``lora:`` sets (``r``, ``lora_alpha``, ``lora_dropout``, ``target_modules``) is
    refused naming that key. Needs ``lora:``; not on the mlx engine."""
    model_args: dict[str, Any] = Field(default_factory=dict)
    """Any other argument of transformers' ``from_pretrained`` for the model, passed as written,
    as TRL's ``model_init_kwargs`` is: for example ``attn_implementation``, ``rope_scaling`` or
    ``trust_remote_code``. One Actuator sets (the dtype, the revision, the quantization, the
    device placement) is refused naming the key that sets it. Not on the mlx engine."""
    engine_args: dict[str, Any] = Field(default_factory=dict)
    """The engine's own switches. Beside ``training.engine: actuator``, the parts of its fast
    path, each true or false, on when absent: ``fused_lora`` (one hand-written forward and
    backward for each LoRA MLP and each LoRA attention projection), ``fast_attention``
    (Actuator's attention function: torch's variable-length kernel for padding-free rows where
    the model and the run allow it, transformers' block-diagonal mask for the others, the
    receipt's ``varlen_why_not`` saying why; no padding mask on right-padded rows),
    ``fused_nf4`` (the 4-bit base weight decoded in one kernel launch for a forward that needs
    a gradient, and its backward, outside a compiled region; inside one, bitsandbytes decodes
    it), ``fused_norm`` (the final norm and each decoder layer's norms in one kernel launch
    forward and one backward in training mode, in place of transformers' or Liger's; in
    evaluation mode and inside a compiled region, transformers' own),
    ``fused_loss`` (SFT's cross-entropy, and DPO's per-token log-probabilities on TRL's chunked
    route, which ``training.use_liger_kernel`` selects, each with its gradient with respect to
    the hidden states computed together in the forward, up to 512 tokens at a time, in place
    of TRL's chunked cross-entropy and chunked log-probabilities, for a model whose output head
    does not train), ``compile_layers`` (one compiled region per decoder layer, installed where
    a training batch can hold more than one row and Liger's rotary kernel is not in the layers,
    which on DPO the engine takes off for the regions unless the layers are checkpointed and their
    MLPs fused) and ``lean_step``
    (no metric work, host synchronisation or module walk inside a micro-batch, and, from the
    first step until training ends, no garbage-collection scan of the objects alive then);
    ``{fused_lora: false}`` switches one off. Each part runs on the model families the engine has
    it for, and the run's receipt names, part by part, what ran and why not. Beside
    ``training.engine: unsloth``, any other argument of Unsloth's
    ``FastLanguageModel.from_pretrained`` or ``get_peft_model``, passed as written (for example
    ``load_in_fp8``, ``float8_kv_cache`` or ``unsloth_tiled_mlp``); one Actuator passes is
    refused naming the key that sets it, and ``modules_to_save``, ``trainable_token_indices``
    and ``target_parameters`` belong in ``lora_args``, which both engines read."""

    @field_validator("evaluation", mode="before")
    @classmethod
    def _evaluation_from_document(cls, value):
        if value is None or isinstance(value, RuntimeProfile):
            return value
        try:
            return RuntimeProfile(**value)
        except TypeError as exc:
            raise ValueError(str(exc)) from exc

    @model_validator(mode="after")
    def _native_settings(self):
        if self.sft is not None and (self.transform.kind != "sft" or self.transform.backend != "trl"):
            raise ValueError("sft settings require a TRL SFT transform")
        if self.evaluation is not None and self.transform.backend != "trl":
            raise ValueError("evaluation profile requires the local TRL backend")
        self._training_settings_are_meaningful()
        self._passthroughs_are_meaningful()
        if self.probe_scores is not None:
            if self.transform.backend != "trl":
                raise ValueError("probe_scores requires the local TRL backend")
            unknown = set(self.probe_scores.items or ()) - {p.probe for p in self.preserve}
            if unknown:
                raise ValueError(
                    f"probe_scores.items names {sorted(unknown)}, which no preserve entry "
                    f"declares; the run scores only the packs it preserves"
                )
        return self

    def _training_settings_are_meaningful(self) -> None:
        """Each training key reaches the trainer, from one block; nothing is accepted and ignored."""
        kind = self.transform.kind
        if (self.training or self.lora) is not None and self.transform.backend != "trl":
            raise ValueError("training and lora settings require the local TRL backend")
        if self.training is not None and self.sft is not None:
            twice = self.training.model_fields_set & self.sft.model_fields_set
            if twice:
                raise ValueError(
                    f"{sorted(twice)} declared in both sft: and training:; sft:'s training "
                    f"keys are training:'s as well, so declare each once"
                )
        if self.training is not None and (self.training.device is None) != (
            self.training.dtype is None
        ):
            raise ValueError(
                "training.device and training.dtype declare one lane together (the device, and "
                "the precision it trains in without automatic mixed precision): declare both, "
                "or neither"
            )
        if kind != "sft" and "packing" in getattr(self.training, "model_fields_set", ()):
            raise ValueError(f"training.packing: only SFT packs examples; this is {kind!r}")
        if self.budget.epochs is not None and getattr(self.training, "packing", False):
            raise ValueError(
                "budget.epochs beside training.packing: packing joins several rows into one "
                "sequence, so the steps one pass takes depend on the rows' token lengths, which "
                "only the model's tokenizer counts, and a run's step count is fixed before it "
                "starts. State the length as budget.steps"
            )
        for key, (kinds, why) in TOGGLE_KINDS.items():
            if kind not in kinds and key in getattr(self.training, "model_fields_set", ()):
                raise ValueError(f"training.{key}: not on {kind!r}; {why}")
        settings = self.trainer_settings
        if settings.vllm_mode is not None and not settings.use_vllm:
            raise ValueError(
                f"training.vllm_mode: {settings.vllm_mode} says where vLLM runs, and "
                f"training.use_vllm is not on, so nothing would run there: switch "
                f"training.use_vllm on, or drop the mode"
            )
        if settings.vllm_mode == "async" and kind != "grpo":
            raise ValueError(
                f"training.vllm_mode: async generates GRPO's next batch while the current one "
                f"trains, and this recipe trains {kind!r}: use training.vllm_mode: server, which "
                f"gives vLLM a GPU of its own, or colocate"
            )
        if settings.vllm_mode == "async" and self.transform.environment is not None:
            raise ValueError(
                "training.vllm_mode: async beside transform.environment: TRL plays a batch's "
                "episodes on pooled environment instances it resets as it generates that batch "
                "(grpo_trainer.py:2447-2460), which a next batch generated ahead would share. Use "
                "training.vllm_mode: server"
            )
        correction = "vllm_importance_sampling_correction"
        if settings.vllm_mode == "async" and not self.trainer_args.get(correction, True):
            raise ValueError(
                f"training.vllm_mode: async beside trainer_args.{correction}: "
                f"{self.trainer_args[correction]!r}: async trains on completions sampled by "
                f"weights one step behind, and that correction is what accounts for them. Drop "
                f"the setting, or use training.vllm_mode: server"
            )
        declared = getattr(self.training, "model_fields_set", set())
        if "distill_on_policy" in declared and kind != "distill":
            raise ValueError(
                f"training.distill_on_policy: not on {kind!r}; it is how distillation trains"
            )
        if kind == "distill" and not settings.distill_on_policy and declared & {
            "use_vllm",
            "vllm_mode",
        }:
            raise ValueError(
                "training.use_vllm on distillation samples the student's own answers, which only "
                "training.distill_on_policy does (the default tier trains on your rows' answers): "
                "switch training.distill_on_policy on, or drop use_vllm"
            )
        if (
            kind == "distill"
            and not settings.distill_on_policy
            and "reward" in self.transform.model_fields_set
        ):
            raise ValueError(
                "transform.reward on distillation scores the answers the student writes to "
                "prompts without answers, which only training.distill_on_policy trains on (the "
                "default tier trains on your rows' answers): switch training.distill_on_policy "
                "on, or drop transform.reward"
            )
        if settings.distill_on_policy:
            if "activation_offloading" in declared:
                raise ValueError(
                    "training.activation_offloading beside training.distill_on_policy: TRL "
                    "1.14.2's DistillationConfig is a TrainingArguments with no such setting "
                    "(trl/trainer/base_config.py:21), so the run could not start. Drop it"
                )
            if settings.distill_weight is not None:
                raise ValueError(
                    "training.distill_weight beside training.distill_on_policy: TRL's "
                    "DistillationTrainer's loss is the divergence from the teacher alone, with no "
                    "supervised term to weigh it against, so the weight would be accepted and "
                    "ignored. Drop training.distill_weight"
                )
            if any(spec.knob == "distill.weight" for spec in self.controllers.values()):
                raise ValueError(
                    "a controller on distill.weight beside training.distill_on_policy: on-policy "
                    "distillation has no weight to steer (its loss is the divergence alone). "
                    "Drop the controller, or train off-policy"
                )
        if settings.early_stopping_patience is not None and not settings.select_best:
            raise ValueError(
                "training.early_stopping_patience stops when the development rows' score stops "
                "improving, and training.select_best is what scores them: switch it on, or drop "
                "the patience"
            )
        if settings.save_total_limit is not None and settings.save_steps is None:
            raise ValueError(
                "training.save_total_limit keeps the newest of the checkpoints training.save_steps "
                "writes, and no training.save_steps is set: set it, or drop the limit"
            )
        if self.quantization == "affine4" and settings.engine != "mlx":
            raise ValueError(
                "quantization: affine4 is mlx-lm's 4-bit format, which only the mlx engine "
                "trains on (training.engine: mlx, on an Apple Silicon Mac); on an NVIDIA GPU use "
                "quantization: nf4"
            )
        self._engine_is_meaningful(settings)
        if settings.select_best and (self.controllers or self.packs):
            raise ValueError(
                "training.select_best beside a controller: keeping the best checkpoint "
                "replaces the weights the controller steered with an earlier step's, so the "
                "receipt would describe control of a model that is not the one exported. "
                "Drop one of them (guardrails alone are fine)"
            )
        if settings.expandable_segments and settings.device not in (None, "cuda"):
            raise ValueError(
                f"training.expandable_segments is a setting of PyTorch's CUDA memory "
                f"allocator, and this run trains on {settings.device!r}: switch it off"
            )
        # Not on the actuator engine, which loads no FlashAttention: a float32 padding-free batch
        # takes transformers' own block-diagonal mask there, exact in any dtype.
        if (
            settings.padding_free
            and settings.dtype == "float32"
            and settings.engine != "actuator"
        ):
            where = "sft.dtype" if self.sft is not None else "training.dtype"
            raise ValueError(
                f"training.padding_free beside {where}: float32: the explicit-dtype lane "
                "trains without autocast, transformers keeps a float32 model's attention in "
                "float32 (integrations/flash_attention.py:12-23), and FlashAttention takes "
                "float16 or bfloat16 only"
            )
        if (
            self.training is not None
            and self.training.padding_free
            and not self.training.packing
            and settings.engine != "actuator"  # which truncates every row to the length first
        ):
            # A length the author set (the default is None, so a value is a declaration), in
            # either spelling; an explicit null declares none and is the route itself.
            declared = [
                f"{name}.max_length"
                for name, block in (("training", self.training), ("sft", self.sft))
                if getattr(block, "max_length", None) is not None
            ]
            if declared:
                raise ValueError(
                    f"{declared[0]} beside training.padding_free without training.packing: TRL "
                    f"1.14.2 applies no length on that route (it truncates only on its own "
                    f"max_length, sft_trainer.py:1669-1684, which it refuses beside padding-free "
                    f"without packing, :1286-1291; its tokenizer call truncates nothing, "
                    f"trl/data_utils.py:433), so the length would be accepted and ignored. Drop "
                    f"the length (rows longer than the model's context are then yours to "
                    f"truncate), turn packing on (training.packing: true), which keeps it, or "
                    f"train on training.engine: actuator, which truncates every row to it first, "
                    f"for a model family the engine has its attention function for"
                )
        if self.quantization is not None and self.lora is None:
            raise ValueError(
                f"quantization: {self.quantization} holds the base in 4 bits while a lora: "
                f"adapter trains on it (lora: {{}} takes every default; {_LORA_KINDS} take "
                f"one). transformers refuses the rest: 'You cannot perform fine-tuning on "
                f"purely quantized models' (trainer_utils.py:130-136)"
            )
        for key, (knob, kinds) in _COEFFICIENTS.items():
            if self.training is None or getattr(self.training, key) is None:
                continue
            if kind not in kinds:
                raise ValueError(f"training.{key}: {kind!r} has none; it applies to {kinds}")
            if any(spec.knob == knob for spec in self.controllers.values()):
                raise ValueError(
                    f"training.{key} is declared and a controller writes {knob}: the "
                    f"controller's output is that coefficient, and a recipe states its "
                    f"bounds, never an operating point"
                )
        if self.lora is not None and kind not in _LORA_KINDS:
            raise ValueError(
                f"lora: this build applies LoRA to {_LORA_KINDS}; distillation is not "
                f"wired for it"
            )
        # GRPO's group size (TRL's generation batch, batch × accumulation × processes, a
        # multiple of num_generations, grpo_config.py:1118) needs the process count, so it is
        # checked before spending with it (adapters/trl/methods.group_size_problem), not here.
        if kind == "kto" and settings.per_device_train_batch_size < 2:
            raise ValueError(
                f"KTO's per_device_train_batch_size is {settings.per_device_train_batch_size}; "
                f"TRL needs at least 2 (KTO's KL term pairs rows within a batch)"
            )

    def _engine_is_meaningful(self, settings: TrainingSettings) -> None:
        """``training.engine``: the methods each engine trains, and what can attach to it.
        ``trl`` and ``actuator`` train every method and pass every check here. What the actuator
        engine refuses that ``trl`` takes is checked elsewhere: ``model_args.attn_implementation``
        beside ``fast_attention`` (:meth:`_passthroughs_are_meaningful`) and
        ``training.padding_free`` for a model or machine its attention function does not cover
        (``appliance.padding_free_unavailable``, before anything is spent)."""
        engine, kind = settings.engine, self.transform.kind
        if engine in (None, "trl", "actuator"):
            return
        kinds, why = ENGINE_KINDS[engine]
        if kind not in kinds:
            raise ValueError(
                f"training.engine: {engine} does not train {kind!r}; {why}. Use "
                f"training.engine: trl"
            )
        if self.lora is None:
            raise ValueError(
                f"training.engine: {engine} trains a LoRA adapter, and this recipe declares "
                f"none: add lora: {{}} (every default), or use training.engine: trl for full "
                f"fine-tuning"
            )
        if engine == "unsloth" and (self.controllers or self.packs):
            raise ValueError(
                "training.engine: unsloth beside a controller: Unsloth replaces parts of TRL's "
                "loss with its own compiled code, where a controller's writes to TRL's "
                "coefficients are not guaranteed to land; "
                "guardrails are fine. Use "
                "training.engine: trl for control"
            )
        if engine == "mlx":
            declared = getattr(self.training, "model_fields_set", set())
            attached = [f"training.{key}" for key in MLX_REFUSED if key in declared] + [
                name
                for name, present in (
                    ("guardrails", self.guardrails),
                    ("controllers", self.controllers),
                    ("packs", self.packs),
                    ("quantization: nf4", self.quantization == "nf4"),
                    ("sft", self.sft),
                    ("probe_scores", self.probe_scores),
                    ("trainer_args", self.trainer_args),
                    ("lora_args", self.lora_args),
                    ("model_args", self.model_args),
                    ("tokenizer", self.tokenizer not in (None, self.model)),
                    ("lora.targets", self.lora.targets != "all-linear"),
                )
                if present
            ]
            if attached:
                raise ValueError(
                    f"training.engine: mlx beside {', '.join(attached)}: mlx-lm trains a LoRA "
                    f"adapter on every linear layer of the model (held in 4 bits only as "
                    f"quantization: affine4), in its own loop "
                    f"outside TRL, where no guardrail, controller, callback or TRL setting "
                    f"attaches, on this Mac's GPU in the model's own precision, with the "
                    f"model's own tokenizer. Drop {', '.join(attached)}, or use "
                    f"training.engine: trl"
                )

    def _passthroughs_are_meaningful(self) -> None:
        """``lora_args``, ``model_args`` and ``engine_args``: each reaches its library, and none
        sets what a recipe key already sets. Whether the library has each
        name is checked in the adapter tier, which imports it (``methods.lora_args_problem``,
        ``appliance.passthrough_problem``), before anything is spent."""
        settings = self.trainer_settings
        if self.lora_args and self.lora is None:
            raise ValueError(
                "lora_args sets PEFT's LoraConfig for a LoRA adapter, and this recipe trains "
                "none: add lora: {} (every default), or drop lora_args"
            )
        engine = settings.engine or "trl"
        if self.engine_args and engine not in ("actuator", "unsloth"):
            raise ValueError(
                f"engine_args holds an engine's own switches (the actuator engine's fast-path "
                f"parts, the unsloth engine's loader arguments), and training.engine is "
                f"{engine}, which reads none: set training.engine: actuator or unsloth, or drop "
                f"engine_args"
            )
        if engine == "actuator":
            wrong = [
                f"engine_args.{key}: {value!r}"
                for key, value in self.engine_args.items()
                if key not in FAST_PATH_PARTS or not isinstance(value, bool)
            ]
            if wrong:
                raise ValueError(
                    f"{', '.join(wrong)}: beside training.engine: actuator, engine_args takes the "
                    f"parts of its fast path, each true or false: {', '.join(FAST_PATH_PARTS)}"
                )
        owned_model = dict(OWNED_MODEL_ARGS)
        if engine == "actuator":
            if self.engine_args.get("fast_attention", True):
                owned_model["attn_implementation"] = (
                    "engine_args.fast_attention (Actuator's attention function; engine_args: "
                    "{fast_attention: false} leaves the attention to model_args)"
                )
        elif settings.padding_free:
            owned_model["attn_implementation"] = (
                "training.padding_free (it loads the FlashAttention kernel it needs)"
            )
        owned_engine = dict(OWNED_ENGINE_ARGS)
        # Owned only where Actuator passes it, the conditions of `_arguments` in
        # adapters/trl/unsloth.py: max_seq_length
        # on SFT, DPO, KTO, ORPO and reward models without padding-free batching, where TRL
        # bounds the whole row; elsewhere (GRPO, where training.max_length bounds the
        # completion; padding-free SFT) engine_args may set it. num_labels for a reward model.
        kind = self.transform.kind
        if kind not in ("sft", "dpo", "kto", "orpo", "reward") or (
            settings.padding_free and not settings.packing
        ):
            del owned_engine["max_seq_length"]
        if kind != "reward":
            del owned_engine["num_labels"]
        problems = [
            f"{block}.{key}: set by {owned[key]}; set it there (each setting has one home in a "
            f"recipe)"
            for block, values, owned in (
                ("lora_args", self.lora_args, OWNED_LORA_ARGS),
                ("model_args", self.model_args, owned_model),
                ("engine_args", self.engine_args, owned_engine),
            )
            for key in values
            if key in owned
        ]
        if problems:
            raise ValueError("; ".join(problems))

    @property
    def trainer_settings(self) -> TrainingSettings:
        """What the trainer is built with: ``training:``, else ``sft:``'s keys (its
        device and dtype lane included), else the appliance's fixture values (``APPLIANCE_*``).
        Coefficients stay as declared."""
        values: dict[str, Any] = {
            "learning_rate": APPLIANCE_LEARNING_RATE,
            "max_length": APPLIANCE_MAX_LENGTH,
            "per_device_train_batch_size": APPLIANCE_PER_DEVICE_TRAIN_BATCH_SIZE,
            "gradient_accumulation_steps": APPLIANCE_GRADIENT_ACCUMULATION_STEPS,
        }
        if self.sft is not None:
            accepted = set(values) | {"device", "dtype"}
            values.update(self.sft.model_dump(include=accepted, exclude_none=True))
        if self.training is not None:
            values.update(self.training.model_dump(exclude_none=True))
        return TrainingSettings(**values)

    @property
    def objective_leverage(self) -> Literal["aligned", "adversarial"]:
        """The run's non-configurable leverage class: the envelope of its pairs.

        The pair law needs both halves — ``transform`` (the pressure) and the
        sensored ``preserve`` entries (the properties) — and this model is the
        only place both exist, so the envelope is **derived here on read**.
        ``adversarial`` iff any declared pair classifies adversarial
        (:func:`leverage_of`, ANY-rule: after compile's per-loop enforcement any
        surviving ACTIVE loop holds an adversarial pair); with no sensored entry
        no feedback pair is declared and the value is the transform-channel
        fallback :attr:`TransformSection.objective_leverage`.

        Derived, not stored: stamped into the ``transform`` sub-model at
        validation time, the classification would be mutable shared state, and
        two recipes built from one ``TransformSection`` instance would
        re-classify each other. Every consumer reads one derivation by reading
        this property.

        Non-configurable: ``extra="forbid"`` refuses an ``objective_leverage``
        key on the document, at recipe level and on ``transform`` alike, so the
        declared (transform, preserve) pair remains an author's only authority
        over the classification.
        """
        sensored = [entry.sensor for entry in self.preserve if entry.sensor is not None]
        if not sensored:
            return self.transform.objective_leverage
        return (
            "adversarial"
            if any(
                leverage_of(self.transform.kind, sensor) == "adversarial"
                for sensor in sensored
            )
            else "aligned"
        )

    transform: TransformSection
    budget: BudgetSection
    preserve: tuple[PreserveEntry, ...] = Field(min_length=1)
    controllers: dict[str, ControllerSpec] = Field(default_factory=dict)
    packs: dict[str, RuntimePackSpec] = Field(default_factory=dict)
    guardrails: tuple[str, ...] = ()
    compute: Literal["local"] = "local"
    """Where a run executes: the machine it was invoked on."""

    cost_ceiling: CostCeiling | None = None

    @field_validator("cost_ceiling", mode="before")
    @classmethod
    def _ceiling_from_document(cls, v: Any) -> Any:
        # Through `CostCeiling.from_document`, the ONE document boundary: pydantic
        # would lax-coerce `max_usd: true` to 1.0 before `__post_init__` could
        # refuse the bool, so the raw mapping is checked before coercion.
        if v is None or isinstance(v, CostCeiling):
            return v
        return CostCeiling.from_document(v)
    """What the work is authorized to cost, and for how long. **Optional, with
    no default, and its absence is a refusal rather than a budget** (cost ceilings
    deny by default: no spend without an explicit ceiling).

    The field type is the stdlib dataclass :class:`actuator.cloud.cost.CostCeiling`
    itself, not a pydantic restatement of its shape — one definition of what a
    ceiling is, validated here, so a recipe's declared bound is a recorded fact.

    ``compute`` takes only ``local``, and a local run needs none, which is why this
    is optional: a run on the machine the operator is sitting at spends their
    electricity and nobody else's. Nothing in this tree spends against a declared
    ceiling: it is validated here and carried in the compiled recipe.
    """

    report: str = Field(min_length=1)
    source: str = "<recipe>"
    """The document this was read from, carried so every downstream refusal can
    name it. In a directory of recipes an error with no document name is a search.

    **Set by the loader, never by the operator** — :func:`parse_recipe` refuses a
    document that declares it. As an ordinary field with a ``setdefault``, a
    ``source:`` line in the YAML would *win* over the path the file was actually
    read from, and that string would land in ``receipt.json`` under ``run.source``
    and on the rendered receipt's ``recipe`` line. Every other claim in a receipt is
    hash-linked precisely so it can be checked against the bytes behind it; a
    self-declared provenance that silently overrides the fact is the one field
    that could make the rest of the document describe the wrong run."""

    _source_sha256: str | None = PrivateAttr(default=None)
    _original_sources: dict[str, dict[str, str]] = PrivateAttr(default_factory=dict)

    @property
    def source_sha256(self) -> str | None:
        """``sha256:<hex>`` of the bytes :func:`load_recipe` parsed (``None`` for a
        document parsed from memory). Taken where the bytes are read, so a recipe
        edited while its run trains is still recorded as the bytes that ran."""
        return self._source_sha256

    @property
    def original_sources(self) -> Mapping[str, Mapping[str, str]]:
        """Runtime binding of the original model, tokenizer, optional chat template and teacher.

        The recipe document remains exactly what the operator wrote. Preparation records the
        stable source identity here and uses a copied recipe with effective Hub revisions for
        the run; the record is then carried to the training subprocess and receipt. Keeping it
        private prevents a runtime fact from becoming a second recipe grammar.
        """
        return {role: dict(record) for role, record in self._original_sources.items()}

    def bind_original_sources(
        self, sources: Mapping[str, Mapping[str, str]]
    ) -> ApplianceRecipe:
        """Return this recipe bound to a preparation-produced source record.

        The declarations in ``sources`` must match this recipe. This check makes the subprocess
        handoff fail rather than applying a stale record from another recipe. Only the copied
        runtime model changes; :attr:`source_sha256` continues to identify the original recipe
        bytes.
        """
        expected = {
            "model": self.model,
            "tokenizer": self.tokenizer or self.model,
            **(
                {"chat_template": self.trainer_settings.chat_template}
                if self.trainer_settings.chat_template is not None
                else {}
            ),
            **(
                {"teacher": self.transform.teacher_model}
                if self.transform.teacher_model is not None
                else {}
            ),
        }
        if set(sources) != set(expected):
            raise ValueError(
                "original-source handoff has roles "
                f"{sorted(sources)}, expected {sorted(expected)}"
            )
        normalized: dict[str, dict[str, str]] = {}
        for role, declared in expected.items():
            record = dict(sources[role])
            required = {"declared", "effective", "identity", "kind"}
            missing = required - set(record)
            if missing or record.get("declared") != declared:
                detail = f"missing {sorted(missing)}" if missing else "declared locator differs"
                raise ValueError(f"original-source handoff for {role} is invalid: {detail}")
            if not all(isinstance(value, str) and value for value in record.values()):
                raise ValueError(
                    f"original-source handoff for {role} contains an empty or non-text value"
                )
            normalized[role] = record

        updates: dict[str, Any] = {"model": normalized["model"]["effective"]}
        if self.tokenizer is not None:
            updates["tokenizer"] = normalized["tokenizer"]["effective"]
        template = self.trainer_settings.chat_template
        if template is not None:
            if self.training is None:  # the field belongs only to TrainingSettings
                raise ValueError("chat-template source exists without a training block")
            updates["training"] = self.training.model_copy(
                update={"chat_template": normalized["chat_template"]["effective"]}
            )
        if self.transform.kind == "distill":
            updates["transform"] = self.transform.model_copy(
                update={"teacher_model": normalized["teacher"]["effective"]}
            )
        bound = self.model_copy(update=updates)
        bound._source_sha256 = self._source_sha256
        bound._original_sources = normalized
        return bound


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class FieldProblem(BaseModel):
    """One refusal, bound to the field path the operator actually typed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    message: str


class RecipeValidationError(ActuatorRefusal, ValueError):
    """The recipe is not valid, and every problem is named at its field path.

    A ``ValueError`` on purpose: the CLI catches one family and renders it as an
    error message. A pydantic ``ValidationError`` escaping to a terminal is the
    traceback ``actuator run`` exists not to print. ``code``, ``facts`` and ``remedies``
    are the refusal's record's (``errors.refusal_record``).
    """

    def __init__(
        self,
        source: str,
        problems: tuple[FieldProblem, ...],
        *,
        code: str | None = None,
        facts: Mapping[str, Any] | None = None,
        remedies: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        self.source = source
        self.problems = problems
        lines = [f"{source}: {len(problems)} problem(s)"]
        lines += [f"  {p.path}: {p.message}" for p in problems]
        super().__init__("\n".join(lines), code=code, facts=facts, remedies=remedies)


class _RewardNeeded(ValueError):
    """``transform.reward`` missing where GRPO learns from one: a ``ValueError``, as a validator
    raises one (its text pydantic's ``Value error, ...``), which :func:`parse_recipe` finds in the
    error's context (``ctx["error"]``, as ``recipes/search.py`` reads it) to give the refusal the
    code ``reward_needed``."""


def hub_source(spec: str) -> tuple[str, str | None]:
    """Split ``repo@revision`` into what to load and the exact revision to load.

    An unpinned Hub id resolves to whatever ``refs/main`` says on the day of the
    run — a path is a location, not an identity: when upstream moves a model's
    ``main``, one online run updates the cache, and every receipt written before it
    silently stops being reproducible. Recipes therefore pin: ``owner/repo@<revision>``. The split
    is on the ``@``. That syntax is ours, so an ``@`` with nothing on one side, or a second
    ``@``, is refused here; whether the name and the revision are ones the Hub takes
    (``refs/pr/1`` is a branch) is the Hub's own check, which its library makes when called.
    ``None`` means the caller's default — honest for local paths, drift-prone for Hub ids.

    **An existing local path is returned verbatim.** Hub ids never
    contain ``@``, but local directories do: split, ``models/run@2`` would become
    ``models/run``, which loads a *different* model in silence — the exact
    wrong-bytes failure this function exists to prevent, inverted. The filesystem
    is the authority on whether a spec names a local artifact, so it is asked
    first; a spec shaped like a path (``flows.looks_like_local_dataset_path``) is never split.
    """
    from actuator.recipes.flows import looks_like_local_dataset_path  # flows imports this module

    if Path(spec).expanduser().exists() or looks_like_local_dataset_path(spec):
        return spec, None
    name, at, revision = spec.rpartition("@")
    if at and (not name or not revision or "@" in name):
        raise ActuatorRefusal(
            f"{spec!r} is neither a folder on this computer nor name@revision, with one @ and "
            f"something on each side of it. Give it as owner/name@<revision>, owner/name, or a "
            f"folder's full path."
        )
    return (name, revision) if at else (spec, None)


def _path_of(loc: tuple[Any, ...]) -> str:
    """pydantic's ``loc`` tuple -> ``preserve[0].sensor``."""
    out = ""
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        else:
            out += f".{part}" if out else str(part)
    return out or "<document>"


def _problems(exc: ValidationError) -> tuple[FieldProblem, ...]:
    raw = list(exc.errors())
    paths = [_path_of(tuple(e.get("loc", ()))) for e in raw]
    out: list[FieldProblem] = []
    for err, path in zip(raw, paths):
        kind = err.get("type", "")
        message = err.get("msg", "invalid value")
        if kind == "too_short" and any(
            other != path and other.startswith(path) for other in paths
        ):
            # An artefact, not a problem. pydantic drops an element that failed
            # validation and *then* applies the container's min_length, so one bad
            # `preserve` entry would report both "setpoint is not in the grammar" and
            # "preserve must have at least 1 item". The second sends the reader to
            # a key that is not wrong, and one mistake has to produce one problem
            # or a strict loader is the thing people route around.
            continue
        if kind == "extra_forbidden":
            message = (
                "unknown key. Recipes are validated strictly: a key that is quietly "
                "ignored is a setting its author believes is switched on."
            )
        elif kind == "missing":
            message = "missing required key"
        elif kind.startswith("literal_error"):
            message = f"{message} (the vocabulary is closed)"
        out.append(FieldProblem(path=path, message=message))
    return tuple(out)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def parse_recipe(
    document: Mapping[str, Any], *, source: str = "<recipe>", processes: int | None = None
) -> ApplianceRecipe:
    """Validate one already-deserialized document; ``processes`` is :func:`load_recipe`'s."""
    payload = dict(document)
    if "source" in payload:
        raise RecipeValidationError(
            source,
            (
                FieldProblem(
                    path="source",
                    message=(
                        "is recorded by whatever read this document, and cannot be "
                        "declared in it. The receipt's provenance is the one field a "
                        "reader has no other way to check, so a recipe that names its "
                        "own origin could make an otherwise hash-linked document "
                        "describe a different run."
                    ),
                ),
            ),
        )
    payload["source"] = source
    try:
        recipe = ApplianceRecipe(**payload)
    except ValidationError as exc:
        problems = _problems(exc)
        # The missing reward's code where it is the one problem (the refusal's record).
        needed = len(problems) == 1 and any(
            isinstance(error.get("ctx", {}).get("error"), _RewardNeeded) for error in exc.errors()
        )
        if needed:
            raise RecipeValidationError(
                source,
                problems,
                code="reward_needed",
                facts={"key": "transform.reward"},
                remedies=({"choose": "reward"},),
            ) from None
        raise RecipeValidationError(source, problems) from None
    if recipe.trainer_settings.vllm_mode == "async":
        recipe = _with_async_settled(recipe, source, processes)
    if recipe.budget.steps is None:
        recipe = _with_epochs_compiled(recipe, source, processes)
    if "run" in payload and "id" in dict(payload["run"] or {}):
        return recipe
    return recipe.model_copy(update={"run": recipe.run.model_copy(update={"id": _run_id(recipe)})})


ASYNC_IMPORTANCE_SAMPLING_MODE = "token_truncate"
"""The ``vllm_importance_sampling_mode`` a ``training.vllm_mode: async`` run trains with unless
``trainer_args`` sets one: each token's ratio clipped, as Axolotl's asynchronous GRPO trainer
defaults (its ``async_trainer.py:171-172``), one of TRL 1.14.2's modes (``grpo_config.py:326-336``).
TRL's own default, ``sequence_mask`` (``:929-930``), drops a whole sequence whose ratio passes its
bound (3.0), which completions sampled by weights one step behind make more frequent."""


def _with_async_settled(
    recipe: ApplianceRecipe, source: str, processes: int | None
) -> ApplianceRecipe:
    """A ``training.vllm_mode: async`` recipe with its one process checked and its importance
    sampling settled as it is read: the processes are ``processes`` when given (the launching
    parent's ``--gpus``), else the launcher's ``WORLD_SIZE`` (1 without one), and an undeclared
    ``trainer_args.vllm_importance_sampling_mode`` is :data:`ASYNC_IMPORTANCE_SAMPLING_MODE`, so the
    compiled configuration and the trainer read the mode that runs."""
    count = processes if processes is not None else int(os.environ.get("WORLD_SIZE", "1"))
    if count > 1:
        raise RecipeValidationError(
            source,
            (
                FieldProblem(
                    path="training.vllm_mode",
                    message=(
                        f"async trains in one process, with vLLM's server on a GPU of its own (two "
                        f"GPUs in all), and this run starts {count} training processes: TRL's "
                        f"generation runs collectives on their process group, which a batch "
                        f"generated in the background cannot share. Use --gpus 1, or "
                        f"training.vllm_mode: server"
                    ),
                ),
            ),
        )
    mode = "vllm_importance_sampling_mode"
    if mode in recipe.trainer_args:
        return recipe
    arguments = {**recipe.trainer_args, mode: ASYNC_IMPORTANCE_SAMPLING_MODE}
    return recipe.model_copy(update={"trainer_args": arguments})


def _with_epochs_compiled(
    recipe: ApplianceRecipe, source: str, processes: int | None = None
) -> ApplianceRecipe:
    """``budget.epochs`` compiled to ``budget.steps`` once, as the recipe is read, from the row
    count of its local dataset file (:func:`steps_for_epochs`); the processes are ``processes``
    when given (the launching parent's ``--gpus``, which has no ``WORLD_SIZE`` of its own while
    its ranks train), else the launcher's ``WORLD_SIZE`` (1 without one). Every reader of the
    recipe sees the one fixed count."""
    from actuator.data.rows import DataRefusal, validate

    spec = str(recipe.transform.dataset)
    path = Path(spec).expanduser()

    def refuse(message: str) -> RecipeValidationError:
        return RecipeValidationError(source, (FieldProblem(path="budget.epochs", message=message),))

    if not path.is_file():
        raise refuse(
            f"counts the rows of a local dataset file to fix the run's step count, and "
            f"transform.dataset {spec!r} is not a file here (a Hub dataset, or a missing path). "
            f"Declare budget.steps instead, or train with `actuator train`, which downloads a "
            f"Hub dataset and writes the step count"
        )
    try:
        rows = validate(path)
    except DataRefusal as exc:
        raise refuse(f"counts the rows of transform.dataset, which cannot be read: {exc}") from None
    settings = recipe.trainer_settings
    if processes is None:
        processes = int(os.environ.get("WORLD_SIZE", "1"))
    try:
        steps, _ = steps_for_epochs(
            len(rows.rows),
            int(recipe.budget.epochs or 0),
            kind=recipe.transform.kind,
            batch=int(settings.per_device_train_batch_size or 1),
            accumulation=int(settings.gradient_accumulation_steps or 1),
            processes=processes,
            shape=rows.shape,
            trainer_args=recipe.trainer_args,
        )
    except ActuatorRefusal as exc:
        raise refuse(str(exc)) from None
    return recipe.model_copy(update={"budget": recipe.budget.model_copy(update={"steps": steps})})


def _run_id(recipe: ApplianceRecipe) -> str:
    """``report: receipts/align-no-tax/`` -> ``align-no-tax``.

    A derivation, not a default: the operator named the report directory and this
    reads that name back. Falling through to ``"run"`` only when ``report`` is a
    bare separator, which ``min_length=1`` already makes rare.
    """
    stem = PurePosixPath(str(recipe.report).rstrip("/")).name
    return stem or "run"


def load_recipe(path: str | Path, *, processes: int | None = None) -> ApplianceRecipe:
    """Read and validate a YAML or TOML recipe through the same strict model. ``processes``, when
    given, is the run's process count, in place of ``WORLD_SIZE``, for compiling ``budget.epochs``
    to steps and for refusing ``training.vllm_mode: async`` on more than one process: the
    launching parent of a ``--gpus N`` run passes N, so the receipt it writes holds the steps its
    ranks train; ``None`` reads ``WORLD_SIZE``, 1 without one."""
    p = Path(path)
    source = str(p)
    try:
        data = p.read_bytes()
        text = data.decode()
    except OSError as exc:
        raise RecipeValidationError(
            source, (FieldProblem(path="<file>", message=f"cannot be read: {exc.strerror}"),)
        ) from None
    except UnicodeDecodeError as exc:
        raise RecipeValidationError(
            source, (FieldProblem(path="<file>", message=f"is not UTF-8 text: {exc}"),)
        ) from None
    if p.suffix.lower() == ".toml":
        try:
            document = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            detail = str(exc).replace("\n", " ")
            raise RecipeValidationError(
                source,
                (FieldProblem(path="<toml>", message=f"is not valid TOML: {detail}"),),
            ) from None
        grammar = "TOML"
    else:
        try:
            document = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            detail = str(exc).replace("\n", " ")
            raise RecipeValidationError(
                source,
                (FieldProblem(path="<yaml>", message=f"is not valid YAML: {detail}"),),
            ) from None
        grammar = "YAML"
    if not isinstance(document, Mapping):
        raise RecipeValidationError(
            source,
            (
                FieldProblem(
                    path="<document>",
                    message=(
                        f"is a {type(document).__name__}, not a mapping. A recipe is a "
                        f"{grammar} mapping of recipe keys."
                    ),
                ),
            ),
        )
    recipe = parse_recipe(document, source=source, processes=processes)
    recipe._source_sha256 = "sha256:" + hashlib.sha256(data).hexdigest()
    return recipe
