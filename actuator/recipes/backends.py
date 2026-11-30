"""What each backend can actually produce, declared where a recipe is compiled.

**Why at compile time.** A recipe this backend cannot run is refused by
``actuator validate``, not inside ``attach`` with a traceback *after* the operator
has paid for a model load, a probe-generation pass and a reference-cache write.
Nothing may pass validate and then fail in run for a reason the document already
contained.

**Why a declared table rather than a live host.** ``actuator validate`` must reach
a verdict on a machine with no trainer stack (a subprocess test asserts torch is
absent from ``sys.modules``), so it cannot construct a ``TRLHost`` — that needs a
trainer, which needs a model. What it *can* do is match the recipe against what
the backend **declares**, which is exactly the host contract's rule: hosts
declare capabilities, controllers declare requirements, and preflight matches
the two. So the declarations live here, in stdlib.
``tests/adapters/test_backend_table.py`` checks the verbs and knobs against a live
``TRLHost``'s ``capabilities()`` under ``-m trl``, because a declaration nobody
checks is the lie preflight would then match against. The producible-signal set is
kept in step by hand with what a run supplies (``flows.APPLIANCE_PRODUCERS`` and the
gradient-domain signals ``attach`` wires itself): a signal declared here that
neither supplies passes validate and is refused when ``attach`` builds the run,
with a ``ValueError`` saying nothing supplies it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ANCHOR_TRANSFORMS",
    "BACKENDS",
    "TRL",
    "BackendCapabilities",
    "KnobBinding",
    "SignalProducer",
]

ANCHOR_TRANSFORMS: frozenset[str] = frozenset({"dpo", "sft"})
"""The ``transform.kind`` values the anchor tier runs on: the anchored trainers of
``actuator.adapters.trl.trainers``, ``ActuatorDPOTrainer`` (on full weights, against the
reference model the run loads) and ``ActuatorSFTTrainer`` (on a LoRA adapter, against the
same model with the adapter disabled)."""


@dataclass(frozen=True)
class SignalProducer:
    """One wire signal this backend can supply, and what it needs to do it."""

    needs_anchor: bool = False
    """True when the reading comes off the anchor tier's probe forward, which only the
    anchored trainers run — so it exists on a transform of :data:`ANCHOR_TRANSFORMS` and
    nowhere else in this build."""

    needs_actuator_clip: bool = False
    """True for gradient-magnitude readings. transformers clips at
    ``trainer.py:1780-1781`` and only then fires ``on_pre_optimizer_step``
    (``:1784``), the one event a callback can still reach ``.grad`` at — so with a
    fixed ``max_grad_norm`` every reading equals ``min(raw, bound)`` and the spike
    a guardrail exists to catch cannot appear in its own input."""

    needs_teacher_kl_tier: bool = False
    """True when the reading comes off a tier with a frozen reference/teacher.

    ``distill`` compares against the explicitly identified frozen teacher through
    the one masked-KL kernel, and no other transform has such a pair.
    """

    note: str = ""


@dataclass(frozen=True)
class KnobBinding:
    """One actuatable scalar, and what has to be true for a write to it to land.

    A ``frozenset`` of transform kinds is not enough, and ``optim.lr`` is why.
    ``{"sft", "dpo"}`` is true about the only thing such a set can express — the
    host does have a branch for that name — and says nothing about the two things
    that decide whether actuating it means anything: whether the accessor works
    **at the moment the kernel first reads it**, and whether a write **survives
    the step**. A capability table that cannot state those cannot prevent the
    class of defect it exists to prevent, so it states them.
    """

    name: str
    transforms: frozenset[str]
    """The ``transform.kind`` values this knob binds on."""

    readable_before_train: bool = True
    """Whether the accessor's getter works before ``train()`` builds the optimizer.

    The kernel reads every declared knob back for ``state_dict()`` while
    transformers is still constructing ``TrainerState``, which is **before**
    ``create_optimizer``. A getter that needs the optimizer raises there."""

    needs_anchor: bool = False
    """True when the knob is the anchor tier's own state (``anchor.lambda``), which
    only the anchored trainers hold."""

    survives_the_step: bool = True
    """Whether a staged write is still in force at the next micro-batch.

    False where the trainer's own machinery overwrites it — an LR schedule
    stepping after the control point. The kernel would record the write as
    applied and the plant would not keep it: an actuator that reports success
    while doing nothing."""

    note: str = ""

    @property
    def usable(self) -> bool:
        return self.readable_before_train and self.survives_the_step


@dataclass(frozen=True)
class BackendCapabilities:
    """What ``actuator run`` can assemble on this backend, as a declaration."""

    name: str
    producers: dict[str, SignalProducer]
    verbs: frozenset[str]
    """Verbs the host declares **as the appliance configures it**. The TRL host
    declares ``rollback`` only with a supervisor attached (cooperative restart via
    save-stop-relaunch, because transformers has no in-place rewind), and the
    appliance runs no supervisor — so a preset escalating to ``rollback`` is
    refused here rather than at preflight, after a reference measurement has
    already been paid for."""

    knobs: dict[str, KnobBinding]
    """Knob name -> what has to be true for a write to it to mean anything."""

    unproducible: dict[str, str] = field(default_factory=dict)
    """Wire signal -> why nothing here supplies it. Carried so a refusal can say
    what is missing instead of only that something is."""

    def anchor_tier_needs(self, config: Mapping[str, Any]) -> list[str]:
        """The compiled declarations only the anchor tier supplies, as config keys.

        The anchored trainers produce the frozen-probe readings (``needs_anchor``
        signals) and hold ``anchor.lambda``; each is built from the probe pack a loop
        regulates. A DPO or SFT config needing none of these trains on TRL's own
        ``DPOTrainer`` or ``SFTTrainer``.
        """
        return [
            *(f"signals.{w}" for w in sorted(config.get("signals", {}))
              if (p := self.producers.get(w)) is not None and p.needs_anchor),
            *(f"knobs.{k}" for k in sorted(config.get("knobs", {}))
              if (b := self.knobs.get(k)) is not None and b.needs_anchor),
        ]

    def can_produce(self, wire: str, *, transform: str) -> bool:
        return not self.why_not(wire, transform=transform)

    def why_not(self, wire: str, *, transform: str) -> str:
        """Why this backend cannot supply ``wire``, or ``""`` if it can."""
        producer = self.producers.get(wire)
        if producer is None:
            return self.unproducible.get(
                wire, f"no backend in this build produces {wire!r} during a run"
            )
        if producer.needs_anchor and transform not in ANCHOR_TRANSFORMS:
            return (
                f"{wire!r} is read off the anchor tier's probe forward, which only the "
                f"anchored DPO and SFT trainers run. transform.kind is {transform!r}; the "
                f"anchor ships on 'dpo' and 'sft' only"
            )
        if producer.needs_teacher_kl_tier and transform != "distill":
            return (
                f"{wire!r} is KL to a frozen reference on frozen probes, read off "
                f"the distillation tier's probe forward (the declared teacher). "
                f"transform.kind is {transform!r}, so there is no declared frozen "
                f"model for it to be a divergence from"
            )
        return ""


TRL = BackendCapabilities(
    name="trl",
    producers={
        # attach() self-wires these from the gradient domain (GRAD_SENSOR_KINDS).
        "stability/non_finite": SignalProducer(
            note="NonFiniteSensor at on_pre_optimizer_step",
        ),
        "stability/grad_zscore": SignalProducer(
            needs_actuator_clip=True,
            note="GradNormSensor at on_pre_optimizer_step",
        ),
        "stability/grad_norm": SignalProducer(
            needs_actuator_clip=True,
            note="the raw gradient-norm probe",
        ),
        # Supplied by actuator.recipes.flows._host_signals.
        "probe/drift": SignalProducer(
            needs_anchor=True,
            note="hidden-state drift over the anchor probes, inside compute_loss",
        ),
        "policy/entropy": SignalProducer(
            needs_anchor=True,
            note="PolicyEntropySensor over the SAME anchor forward's logits",
        ),
        "probe/loss": SignalProducer(
            needs_anchor=True,
            note="ProbeLossSensor over the SAME anchor forward's logits",
        ),
        "cost/budget_fraction": SignalProducer(
            note="(step + 1) / the StepBudget of the assembly being run — the "
            "contract's single frozen accounting, never a local step count",
        ),
        # The masked-KL kernel, wired to the distillation tier: the `mask_policy`
        # the probe pack declares selects the positions the divergence is
        # computed over.
        "probe/kl": SignalProducer(
            needs_teacher_kl_tier=True,
            note="masked KL(reference || policy) over the distillation tier's frozen "
            "probes, under the probe pack's own mask_policy",
        ),
    },
    unproducible={
        "envelope/deviation": (
            "the explicit scale-law prior and band arithmetic ship, but this "
            "recipe declares neither fitted coefficients, their source, "
            "a reinforcement-compute trajectory, nor the raw reward/loss signal to "
            "compare with it. A prior with guessed coefficients or a static WARM "
            "band would be fabricated evidence, so the contract-only envelope pack "
            "is refused here until those inputs are declared by a host"
        ),
        "probe/quality": (
            "the built-in trainer produces no 'probe/quality' during a run. Scoring a "
            "probe pack means generating completions, and the slow task metric is "
            "never a fast PV -- a per-control-point "
            "capability score would be exactly that. It is measured at the ends of "
            "the run instead, which is what a preserve entry with no 'sensor:' is"
        ),
        "slice/gap": (
            "the slice sensor ships as a contract pack, but the built-in trainer has "
            "no declared per-example group labels paired with deterministic "
            "predictions. A group cannot be inferred from a probe id or model "
            "output, so this backend refuses instead of reporting an unlabeled "
            "overall score as a fairness gap"
        ),
        "mismatch/kl": (
            "the trainer-vs-inference mismatch sensor ships as a contract pack, "
            "but the built-in trainer has no separately declared inference runtime "
            "producing logits on the same frozen tokens. Reusing the trainer's own "
            "logits would force this third KL to zero and falsely certify parity"
        ),
    },
    # The TRL host declares HALT, SAVE_CHECKPOINT and REQUEST_EVAL unconditionally
    # (TRLHost.capabilities); ROLLBACK only with supervisor=True, and the appliance does
    # not run one. skip_step/skip_batch are not declared at all: on_step_end fires
    # after optimizer.step(), so the step being skipped has already happened.
    verbs=frozenset({"halt", "save_checkpoint", "request_eval"}),
    knobs={
        "anchor.lambda": KnobBinding(
            name="anchor.lambda",
            transforms=ANCHOR_TRANSFORMS,
            needs_anchor=True,
            note="the anchor tier's own state; read and written by this adapter",
        ),
        "optim.max_grad_norm": KnobBinding(
            name="optim.max_grad_norm",
            transforms=frozenset({"sft", "dpo", "distill"}),
            note="args.max_grad_norm, or GradClip.max_norm under grad_clip=actuator",
        ),
        "distill.weight": KnobBinding(
            name="distill.weight",
            transforms=frozenset({"distill"}),
            note="the teacher-fidelity KL coefficient on ActuatorDistillTrainer; "
            "read by the next compute_loss and checkpointed through the contract",
        ),
        "loss.beta": KnobBinding(
            name="loss.beta",
            transforms=frozenset({"dpo"}),
            note="DPOTrainer.beta (dpo_trainer.py:777), read fresh at :1483",
        ),
        "optim.lr": KnobBinding(
            name="optim.lr",
            transforms=frozenset({"sft", "dpo"}),
            readable_before_train=False,
            survives_the_step=False,
            note=(
                "REFUSED, and the row is kept rather than deleted so the refusal can "
                "say why. Two independent reasons. (1) The accessor reads "
                "trainer.optimizer.param_groups, and trainer.optimizer is None until "
                "Trainer.create_optimizer runs INSIDE train() -- while the kernel "
                "reads every knob back for state_dict() before that, through "
                "TrainerState(stateful_callbacks=...) at trainer.py:1553, so the read "
                "raises AttributeError after the reference measurement is paid for. "
                "(2) The trainer's learning-rate schedule (training.lr_scheduler_type; "
                "linear when undeclared) steps after the control point, and a schedule "
                "that sets the LR from its own formula, as linear does, overwrites an "
                "actuated LR on the next step."
            ),
        ),
    },
)


BACKENDS: dict[str, BackendCapabilities] = {"trl": TRL}
"""The backend ``actuator run`` assembles."""


def verbs_of(block: Any) -> frozenset[str]:
    """The verbs one compiled controller block declares, selector children included."""
    verbs = {str(v) for v in dict(block).get("verbs", ())}
    for child in dict(block).get("children", {}).values():
        verbs |= verbs_of(child)
    return frozenset(verbs)
