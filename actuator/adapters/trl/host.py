"""``TRLHost`` — the AHC host adapter for HuggingFace TRL / transformers.

This is the object that *declares what TRL can actually do*;
:mod:`actuator.adapters.trl.callback` is the transport that fires the control point
inside the training loop.

**The capability declaration is the honest part of this adapter, so read it
first.** The AHC exists so hosts never lie about their abilities, and TRL cannot
do several things the contract can express:

============================  ===============================================
``halt``                      **declared** — ``control.should_training_stop``,
                              checked immediately after ``on_step_end``
``save_checkpoint``           **declared** — ``control.should_save``, consumed by
                              ``_maybe_log_save_evaluate`` in the same step
``request_eval``              **declared, async** — ``control.should_evaluate``;
                              the value arrives at ``on_evaluate``
``rollback``                  **conditional** — only when a supervisor is
                              attached (see below)
``skip_step`` / ``skip_batch``  **NOT declared** — there is no callback event
                              between ``compute_loss`` and ``backward``, and
                              ``on_step_end`` fires *after* ``optimizer.step()``.
                              By the time Actuator is asked, the step has already
                              happened. Declaring these would be a lie that
                              preflight would then happily match against.
``pause_subprocess``          **NOT declared** — no such facility exists here
============================  ===============================================

**Rollback.** transformers has no supported way to rewind a live ``train()``, and
an in-place DeepSpeed engine reload is unvalidated. On CPU the honest mechanism is
*cooperative restart*: force a save, stop training, and let a supervisor relaunch
from the chosen checkpoint. So
``rollback`` is declared **only** when a supervisor is present
(``supervisor=True``). Without one, a recipe whose guardrail escalates to
``rollback`` is **refused at preflight** rather than silently degraded — which is
the entire point of capability declaration.

**One thing this adapter forces, loudly** — a verified failure mode:
``restore_callback_states_from_checkpoint=True``. Its default is ``False``, which
silently drops controller state on resume. Liger stays as the
trainer was built: TRL 1.14's DPO runs the same ``_compute_loss`` under Liger, which
reads ``trainer.beta``, so a ``loss.beta`` write under Liger reaches the loss.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.adapters.trl._seams import check_seams
from actuator.adapters.trl.readback import per_device_batch
from actuator.contract import (
    CheckpointStore,
    ControlOutcome,
    HostCapabilities,
    KnobSpec,
    LatencyClass,
    SignalFrame,
    SignalSpec,
    VerbKind,
    identity_broadcast,
    reconcile_steps,
)
from actuator.contract.events import EventType

logger = logging.getLogger(__name__)

__all__ = [
    "RAW_GRAD_NORM_SIGNALS",
    "GradClip",
    "GradientInterlock",
    "TRLHost",
    "TRLRunResult",
]

DECISION_RANK = 0
"""The rank that decides and writes: accelerate's main process (``is_main_process`` is
``process_index == 0``). On one process it is the only rank."""

RAW_GRAD_NORM_SIGNALS = frozenset({"stability/grad_zscore", "stability/grad_norm"})
"""Signals whose value **is** a gradient-norm magnitude, so a clip in front of
them changes the reading rather than the plant.

``stability/non_finite`` is deliberately absent: clipping a NaN gradient scales
every element by ``max_norm / (nan + eps)``, which is still NaN, so the
finiteness predicate survives a clip and needs no ownership dance.
"""


@dataclass
class GradClip:
    """Who clips the gradients, and at what bound.

    Actuator splits ZClip into *sensor* and *actuator*. transformers fuses them at
    the wrong point in the step: it clips at ``trainer.py:1780-1781`` and only
    *then* fires ``on_pre_optimizer_step`` (``:1784``), the sole event at which a
    callback can still reach ``.grad``. So with a non-zero ``max_grad_norm`` every
    reading the sensor can take is ``min(raw, max_grad_norm)`` — the spike a
    grad-norm z-score exists to detect is arithmetically unreachable.

    There is no seam that recovers rawness on the sensing side: no callback event
    exists between backward and the clip, and the pre-clip norm that
    ``Trainer._clip_grad_norm`` returns (``trainer.py:2535-2539``) is a local that
    reaches a callback only through ``on_log``, at *logging* cadence. The clip has
    to move instead.

    ``owner="actuator"`` moves it: :meth:`TRLHost.attach` adopts the user's
    ``max_grad_norm`` as :attr:`max_norm`, sets ``args.max_grad_norm = 0.0`` so
    ``trainer.py:1780``'s guard is false, and
    :meth:`~actuator.adapters.trl.callback.ActuatorCallback.on_pre_optimizer_step`
    reads the raw norm and *then* clips.

    **The bound is preserved exactly on the configurations this adapter allows,
    and those are checked rather than assumed.** HF clips through
    ``accelerator.clip_grad_norm_`` (``trainer.py:2539``), which unscales an AMP
    ``GradScaler`` first and dispatches FSDP/DeepSpeed/XLA to their own
    implementations. Actuator routes through the same call, and
    :meth:`TRLHost._refuse_unverified_clip_context` refuses ``grad_clip="actuator"``
    outright where equivalence cannot be established at this seam. Without that,
    fp16 would silently clip *scaled* gradients — an effective bound of
    ``max_norm / loss_scale``, about ``1.5e-5`` at a typical scale of 2**16, with
    the receipt still printing ``bound=1.000``.
    """

    owner: str = "trainer"
    """``"trainer"`` (transformers clips, the default) or ``"actuator"``."""

    max_norm: float = 0.0
    """The bound in force. ``0.0`` disables clipping, matching transformers'
    own convention at ``trainer.py:1780``."""

    last_raw_norm: float = float("nan")
    """The most recent **pre-clip** global norm. ``nan`` until the first step —
    never ``0.0``, which would read as a healthy tiny gradient."""

    last_applied_norm: float = float("nan")
    clips: int = 0

    norm_type: float = 2.0
    """Declared, not inherited. HF's path, ``torch.nn.utils.clip_grad_norm_`` and
    the sensor's own reduction each default to 2 independently; pinning it here
    means the hand-over cannot silently become an apples-to-oranges comparison
    because one of those three defaults moved."""

    applied_through: str = ""
    """Which call actually clipped, recorded on the receipt so the AMP/FSDP
    question is answerable from the record rather than from this docstring."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "owner": self.owner,
            "max_norm": self.max_norm,
            "norm_type": self.norm_type,
            "last_raw_norm": self.last_raw_norm,
            "last_applied_norm": self.last_applied_norm,
            "clips": self.clips,
            "applied_through": self.applied_through,
        }


@dataclass
class GradientInterlock:
    """Prevention: the poisoned step is stopped from applying, not just recorded.

    What ``--guard`` actually buys has to be true, and a halt alone does not
    protect the model: without this interlock the armed demo halts with an
    accurate record and **27 of 27 parameter tensors non-finite**, because
    ``on_step_end`` fires *after* ``optimizer.step()``, so the ladder's decision
    arrives one step too late for the step that caused it.

    The seam allows exactly one intervention, and it is not skipping the step:
    ``trainer.py:1784`` fires ``on_pre_optimizer_step`` and ``:1785`` is
    ``self.optimizer.step()``, unconditional, with no callback and no control
    flag in between (the same fact that makes ``skip_step`` undeclarable). The
    gradients, however, are still reachable — so they are zeroed, and **the
    breaching update never reaches the weights**.

    **The optimizer still steps, and the weights still move.** Calling that "a
    no-op" would be the same shape of overclaim this interlock exists to correct.
    With zeroed gradients AdamW's update comes from state that already existed —
    momentum buffers from earlier, healthy steps, plus decoupled weight decay — so
    the parameters change by a finite, bounded amount derived from nothing the
    fault contributed. What is prevented is the poisoned update, not motion. The receipt's wording is the accurate one and the
    docstrings follow it: *"NOT applied - N gradient tensor(s) zeroed before
    optimizer.step()"*.

    **Scope, stated so the receipt's claim stays narrow.** This neutralises
    *non-finite* gradients only. A gradient-norm *spike* already has a prevention
    path — the actuator-owned clip in :class:`GradClip`, applied at this same
    event — and zeroing a large-but-finite gradient would be a control decision
    nobody declared. It is armed only when a binding at ``guard`` or ``active``
    observes the non-finite signal, so a shadowed run still shows the real
    counterfactual: the damage happens, and the receipt says so.

    **Corollary, disclosed rather than fixed.** The interlock's
    condition is the sensor's *finiteness verdict*; the guardrail's condition is
    whatever predicate the recipe declared over the same signal. For the shipped
    ``nan_halt`` those coincide — a boolean against ``absolute_threshold(0.5,
    above)``. They are not required to. A recipe declaring, say,
    ``absolute_threshold(5.0)`` over ``stability/non_finite`` would get
    **prevention without a halt**: the interlock neutralises every non-finite step
    while the ladder never breaches, and the run continues, protected but not
    stopped. That is a defensible outcome and an undeclared one, so it is stated
    here. Aligning the interlock to the declared predicate would mean evaluating
    that predicate a second time — the two-derivations trap — which is why the
    divergence is disclosed instead of closed.
    """

    watch: frozenset[str] = frozenset()
    """The gradient-domain non-finite signals this run actually wired. Set by
    :func:`~actuator.adapters.trl.attach.attach`; empty means there is nothing to
    protect and the interlock is inert."""

    armed: bool = False
    """Derived from the **assembled bindings** by :meth:`refresh`, never from the
    recipe text — a declared mode is a request and the binding is the verdict."""

    signal: str = ""
    """Which declared signal armed it, for the record."""

    def refresh(self, bindings: Any) -> None:
        """Re-derive arming from the live bindings.

        Called at attach *and* on every control point, because the ladder moves at
        run time: an operator promotion (shadow -> guard) or a run-state journal
        restoring one has to engage prevention from that step on, and a snapshot
        taken at attach would leave a promoted guardrail recording breaches it
        believed it was preventing.
        """
        for binding in bindings or ():
            if str(getattr(binding, "mode", "")) not in ("guard", "active"):
                continue
            # ``ControllerBinding.subscription`` is a required field (the dataclass in
            # ``actuator.contract.host``), which is not a defence: this runs on **every
            # control point** against whatever object a caller put on the session,
            # and an AttributeError from inside a training loop is the worst place
            # to learn that a binding was hand-built. Absent inputs simply cannot
            # arm anything, so they are skipped.
            subscription = getattr(binding, "subscription", None)
            for spec in getattr(subscription, "inputs", ()) or ():
                if getattr(spec, "name", None) in self.watch:
                    self.armed = True
                    self.signal = spec.name
                    return
        self.armed = False

    breaches: int = 0
    """Steps at which the gradients were observed non-finite. Counted whether or
    not the interlock is armed, because a shadowed run has to be able to say what
    it *did not* prevent."""

    prevented: int = 0
    """Steps at which those gradients were neutralised before ``optimizer.step()``."""

    steps: tuple[int, ...] = ()
    tensors_zeroed: int = 0

    def observe(self, *, step: int, prevented_tensors: int | None) -> None:
        """Record one non-finite step, and whether it was neutralised."""
        self.breaches += 1
        self.steps = (*self.steps, int(step))
        if prevented_tensors is not None:
            self.prevented += 1
            self.tensors_zeroed += int(prevented_tensors)

    @property
    def breaching_update_applied(self) -> bool | None:
        """Did the breaching update reach the weights?

        ``None`` when nothing breached — the question has no answer on a clean
        run, and answering it anyway is how a receipt starts making claims about
        events that did not happen. Otherwise ``False`` only if **every** breach
        was neutralised: one that got through is enough to make the honest answer
        "yes".
        """
        if self.breaches == 0:
            return None
        return self.prevented < self.breaches

    def as_dict(self) -> dict[str, Any]:
        return {
            "armed": self.armed,
            "signal": self.signal,
            "breaches": self.breaches,
            "prevented": self.prevented,
            "steps": list(self.steps),
            "tensors_zeroed": self.tensors_zeroed,
            "breaching_update_applied": self.breaching_update_applied,
        }


@dataclass
class TRLRunResult:
    """The shape ``HostDriver.advance`` returns, mirroring the reference host."""

    steps: int
    status: str
    halted_at: int | None = None
    verbs: list[str] = field(default_factory=list)
    rollbacks: list[dict] = field(default_factory=list)
    checkpoints: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    batch_restarts: list[dict] = field(default_factory=list)
    """Each time transformers' batch search ran the training loop again on a smaller batch
    (``callback.ActuatorCallback.on_train_begin``)."""


class TRLHost:
    """A TRL ``Trainer`` presented to the kernel as an AHC host.

    The kernel never touches the trainer: it reads declared signals off a frame
    and writes declared knobs through accessors this class binds. That is what
    makes the same ``KnobSpec`` machinery work for an FOPDT simulator and for a
    live DPO run.
    """

    def __init__(
        self,
        *,
        trainer: Any = None,
        signals: Mapping[str, Callable[[TRLHost, int], float]] | None = None,
        signal_specs: Sequence[SignalSpec] = (),
        checkpoint_dir: str | Path | None = None,
        host_id: str = "trl",
        supervisor: bool = False,
        grad_clip: str = "trainer",
    ) -> None:
        if grad_clip not in ("trainer", "actuator"):
            raise ValueError(
                f"grad_clip must be 'trainer' or 'actuator', got {grad_clip!r}. Who "
                f"clips the gradients decides whether the grad-norm sensor reads a "
                f"raw or a bounded number, so it is declared, never inferred."
            )
        self.grad_clip = GradClip(owner=grad_clip)
        self.sensor_values: dict[str, float] = {}
        """``signal name -> the value its sensor took at ``on_pre_optimizer_step``.

        The carry between the only event that can read gradients and the control
        point that builds the frame. Read by the closures ``attach`` installs.
        """

        self.sensor_meta: dict[str, Mapping[str, Any]] = {}
        """The matching ``Measurement.meta``. Surfaced in the receipt, where a
        wiring diagnostic (an unarmed z-score tracker, a non-finite reading) has to
        be visible or it is not a diagnostic."""

        self.grad_sensors: dict[str, tuple[str, Any]] = {}
        self.interlock = GradientInterlock()
        """Prevention for gradient-domain faults. Armed from the *assembled*
        bindings by :func:`~actuator.adapters.trl.attach.attach`, so a recipe
        cannot arm it by declaring something."""

        self.seam_report = check_seams()
        """The versions this run is actually standing on. Rendered into the
        receipt (``receipt()["seams"]``) so a run records its substrate rather
        than a docstring claiming it does."""

        self.trainer = trainer
        self.signal_fns = dict(signals or {})
        self._signal_specs = tuple(signal_specs)
        self.host_id = host_id
        self.supervisor = bool(supervisor)

        self.store = CheckpointStore(checkpoint_dir) if checkpoint_dir else None
        self._knob_specs: list[KnobSpec] = []
        self._knob_getters: dict[str, Callable[[], float]] = {}
        self.step = 0
        self.world_size = 1
        self.rank = 0
        """The launch as accelerate read it for the attached trainer (:meth:`attach`)."""

        self._t0 = time.monotonic()
        self._latest_good: str | None = None
        self._log_scalars: dict[str, float] = {}
        self._result: TRLRunResult | None = None
        self.loop_origin: tuple[dict, dict | None] | None = None
        """The session's and the gradient sensors' state where the training loop running now
        began, held here because transformers rebuilds the callback on a resume; ``None``
        between loops (``callback.ActuatorCallback``)."""

    # -- trainer attachment -------------------------------------------------

    def attach(self, trainer: Any) -> TRLHost:
        """Bind a constructed trainer and force the one setting that must be on."""
        self.trainer = trainer
        # How many processes train this plant and which one this is, as accelerate read
        # the launcher for the trainer (transformers builds `trainer.accelerator` from it);
        # never parsed here from the environment.
        accelerator = getattr(trainer, "accelerator", None)
        self.world_size = int(getattr(accelerator, "num_processes", 1))
        self.rank = int(getattr(accelerator, "process_index", 0))
        args = trainer.args
        if not getattr(args, "restore_callback_states_from_checkpoint", False):
            logger.warning(
                "forcing restore_callback_states_from_checkpoint=True: its default is "
                "False, which silently drops Actuator's controller state on resume. "
                "Controller state is plant state."
            )
            args.restore_callback_states_from_checkpoint = True
        self._adopt_grad_clip(args)
        return self

    # -- gradient clipping --------------------------------------------------

    def _refuse_unverified_clip_context(self, args: Any) -> None:
        """Refuse ``grad_clip="actuator"`` where the adopted bound would be wrong.

        Adopting the clip means ``args.max_grad_norm = 0.0``, which disables HF's
        own ``accelerator.clip_grad_norm_`` (``trainer.py:2539``) — the call that
        **unscales an AMP ``GradScaler`` before clipping**. Actuator routes its own
        clip through the same accelerate entry point, so on the paths accelerate
        handles the bound is identical. What cannot be established at this seam is
        whether the *sensor* reading is on the same scale: under fp16 the norm read
        at ``on_pre_optimizer_step`` is a scaled norm, so the z-score stream carries
        the ``GradScaler``'s backoff steps as 2x jumps that look exactly like
        gradient spikes, and the receipt's ``last_raw_norm`` is not a gradient norm
        at all.

        Only CPU / single-device / fp32 is verified by measurement. Under fp16 or a
        live ``GradScaler`` the reading is known to be on the wrong scale, so rather
        than print an unqualified *"your bound is preserved exactly"* this refuses
        the run and says which path is measured. Any other configuration (bf16,
        several devices) runs, and the adoption warning names the measured path.
        Silent wrongness is the thing the capability system exists to prevent; a
        refusal that says which measurement is missing is the honest version of the
        same information.
        """
        if self.grad_clip.owner != "actuator":
            return
        scaler = getattr(getattr(self.trainer, "accelerator", None), "scaler", None)
        reasons = []
        if bool(getattr(args, "fp16", False)):
            reasons.append("args.fp16=True")
        if scaler is not None:
            reasons.append(f"a live GradScaler ({type(scaler).__name__})")
        if not reasons:
            return
        raise ValueError(
            f"grad_clip='actuator' is refused under {', '.join(reasons)}. Adopting "
            f"the clip sets args.max_grad_norm=0.0, which turns off the unscale-aware "
            f"clip transformers performs at trainer.py:2539; Actuator clips through "
            f"the same accelerator call, but the gradient norm this adapter *senses* "
            f"at on_pre_optimizer_step is then a loss-scaled norm, and a scaler "
            f"backoff registers in that stream as a 2x spike. Only the "
            f"CPU/single-device/fp32 path is measured, so this configuration is refused "
            f"rather than run on an unverified equivalence. "
            f"Use grad_clip='trainer' with a bf16 or fp32 run, or set "
            f"max_grad_norm=0.0 if you want no clipping at all."
        )

    def _adopt_grad_clip(self, args: Any) -> None:
        """Move the clip behind the sensor when Actuator owns it. See :class:`GradClip`."""
        if self.grad_clip.owner != "actuator":
            return
        self._refuse_unverified_clip_context(args)
        fixed = float(getattr(args, "max_grad_norm", 0.0) or 0.0)
        if fixed > 0.0:
            self.grad_clip.max_norm = fixed
            logger.warning(
                "grad_clip='actuator': adopting max_grad_norm=%s as Actuator's clip "
                "bound and setting args.max_grad_norm=0.0. transformers clips at "
                "trainer.py:1780-1781, *before* on_pre_optimizer_step (:1784) — the "
                "only event where a callback can still reach .grad — so leaving it on "
                "would cap every sensor reading at %s and hide exactly the spikes the "
                "grad-norm sensor exists to detect. Your gradients are still clipped "
                "at %s, through the same accelerator.clip_grad_norm_ transformers "
                "would have used; Actuator applies it after sensing. Verified by "
                "measurement on CPU/single-device/fp32 only — fp16 and a live "
                "GradScaler are refused rather than run (see "
                "_refuse_unverified_clip_context).",
                fixed,
                fixed,
                fixed,
            )
        args.max_grad_norm = 0.0

    def refuse_blind_grad_sensing(self) -> None:
        """Refuse a run whose gradient-norm sensor could only read the clip bound.

        Called from :meth:`advance`, and by the ``attach`` helper before a run
        starts. The check is narrow on purpose: it fires only for signals that
        *are* a gradient-norm magnitude (:data:`RAW_GRAD_NORM_SIGNALS`), because
        a NaN predicate survives a clip and must not be refused for no reason.
        """
        blinded = sorted(RAW_GRAD_NORM_SIGNALS & set(self.signal_fns))
        if not blinded or self.grad_clip.owner == "actuator" or self.trainer is None:
            return
        fixed = float(getattr(self.trainer.args, "max_grad_norm", 0.0) or 0.0)
        if fixed <= 0.0:
            return
        raise ValueError(
            f"this run senses {blinded} while transformers holds a fixed "
            f"max_grad_norm={fixed}. transformers clips at trainer.py:1780-1781, "
            f"before on_pre_optimizer_step (:1784) fires, so every reading would be "
            f"min(raw_norm, {fixed}) and the guardrail would watch a stream in which "
            f"a spike cannot appear. Fix it by constructing the host "
            f"with TRLHost(..., grad_clip='actuator') — Actuator then clips at the "
            f"same bound, after sensing — or by setting max_grad_norm=0.0 if you "
            f"genuinely want no clipping at all."
        )

    # -- knob binding -------------------------------------------------------

    def declare_knob(self, spec: KnobSpec) -> KnobSpec:
        """Bind one declared knob to a live trainer attribute by accessor."""
        get, set_ = self._accessors(spec.name)
        bound = spec.bound(get=get, set=set_)
        self._knob_specs.append(bound)
        self._knob_getters[spec.name] = get
        return bound

    def _accessors(self, name: str) -> tuple[Callable[[], float], Callable[[float], None]]:
        """Map a declared knob name onto the live attribute TRL reads each step.

        Every target here was verified present in TRL 1.9.2 and 1.14.2 and confirmed to be
        read *fresh* on every micro-batch, which is what makes runtime mutation a
        real actuation channel rather than a write into a cached value.
        """
        trainer = self.trainer

        if name == "loss.beta":  # dpo_trainer.py:777, read at :1483 et al.
            # Liger included: since TRL 1.14 its path runs the same `_compute_loss`, which
            # reads `self.beta` (TRL 1.9.2 built a Liger loss holding its own beta).

            def _set_beta(v: float) -> None:
                trainer.beta = float(v)

            return lambda: float(getattr(trainer, "beta", 0.0)), _set_beta
        if name == "loss.entropy_coef":  # grpo_trainer.py:845
            return (
                lambda: float(getattr(trainer, "entropy_coef", 0.0)),
                lambda v: setattr(trainer, "entropy_coef", float(v)),
            )
        if name.startswith("loss.weights."):  # dpo_trainer.py:780
            index = int(name.rsplit(".", 1)[1])

            def _get_w() -> float:
                return float(trainer.loss_weights[index])

            def _set_w(v: float) -> None:
                trainer.loss_weights[index] = float(v)

            return _get_w, _set_w
        if name == "anchor.lambda":  # our own adapter state (anchor tier)
            if trainer is not None and not hasattr(trainer, "actuator_anchor"):
                raise ValueError(
                    "this recipe declares the knob 'anchor.lambda', but the attached "
                    f"{type(trainer).__name__} has no anchor. The anchor tier needs a "
                    "trainer from actuator.adapters.trl.trainers (there is no callback "
                    "event between compute_loss and backward, so an additive "
                    "differentiated term cannot be introduced from the callback tier). "
                    "Refusing here rather than at the first frame, where the same "
                    "mistake surfaces as an AttributeError from inside a training loop."
                )
            return (
                lambda: float(trainer.actuator_anchor.lam),
                lambda v: setattr(trainer.actuator_anchor, "lam", float(v)),
            )
        if name == "distill.weight":
            if trainer is not None and not hasattr(trainer, "actuator_distill"):
                raise ValueError(
                    "this recipe declares the knob 'distill.weight', but the attached "
                    f"{type(trainer).__name__} has no frozen-teacher distillation tier. "
                    "It needs ActuatorDistillTrainer; a callback cannot add a "
                    "differentiated teacher loss between compute_loss and backward."
                )
            return (
                lambda: float(trainer.actuator_distill.weight),
                lambda v: setattr(trainer.actuator_distill, "weight", float(v)),
            )
        if name == "optim.max_grad_norm":  # the spike-guard clip channel
            if self.grad_clip.owner == "actuator":
                # Actuator applies the clip itself, after sensing (:class:`GradClip`).
                # The knob still means "the gradient-norm bound in force"; only who
                # enforces it, and where in the step, differs.
                return (
                    lambda: float(self.grad_clip.max_norm),
                    lambda v: setattr(self.grad_clip, "max_norm", float(v)),
                )
            return (
                lambda: float(trainer.args.max_grad_norm),
                lambda v: setattr(trainer.args, "max_grad_norm", float(v)),
            )
        if name == "optim.lr":
            def _get_lr() -> float:
                groups = trainer.optimizer.param_groups
                return float(groups[0]["lr"])

            def _set_lr(v: float) -> None:
                # Every param group's rate, written in place. transformers steps the LR
                # scheduler after optimizer.step() and before the control point
                # (trainer.py:1785, :1794, on_step_end at :1799), so a write here drives
                # one optimizer step, and a schedule that computes the rate from its own
                # formula then sets it again: torch's LambdaLR sets the base rate times
                # the schedule's factor, and transformers builds its linear, cosine and
                # constant schedules on it. A controller on optim.lr is refused at
                # compile (the optim.lr row of actuator/recipes/backends.py).
                for group in trainer.optimizer.param_groups:
                    group["lr"] = float(v)

            return _get_lr, _set_lr

        raise ValueError(
            f"knob {name!r} has no binding on this host. Declared bindings are "
            f"loss.beta, loss.entropy_coef, loss.weights.<i>, anchor.lambda, "
            f"distill.weight, optim.max_grad_norm, optim.lr — a knob the host cannot "
            f"actually write "
            f"must not be declared, or preflight would match against a lie."
        )

    def knob_specs(self) -> tuple[KnobSpec, ...]:
        return tuple(self._knob_specs)

    def knob_value(self, name: str) -> float:
        getter = self._knob_getters.get(name)
        return float(getter()) if getter is not None else 0.0

    # -- capabilities -------------------------------------------------------

    def capabilities(self) -> HostCapabilities:
        verbs = {
            VerbKind.HALT: LatencyClass.NEXT_STEP,
            VerbKind.SAVE_CHECKPOINT: LatencyClass.SYNC_THIS_STEP,
            VerbKind.REQUEST_EVAL: LatencyClass.ASYNC,
        }
        if self.supervisor:
            # Cooperative restart: save, stop, relaunch from the chosen checkpoint.
            verbs[VerbKind.ROLLBACK] = LatencyClass.ASYNC
        return HostCapabilities(
            host_id=self.host_id,
            events=frozenset(
                {
                    EventType.RUN_START,
                    EventType.STEP,
                    EventType.RUN_END,
                    EventType.LOSS_READY,
                    EventType.EVAL_REPORT,
                    EventType.CKPT_SAVED,
                    EventType.PHASE_CHANGE,
                }
            ),
            verbs=verbs,
            signals=self._signal_specs,
            knobs=tuple(self._knob_specs),
            checkpoint="bundled" if self.store is not None else "none",
            run_dir=str(self.store.root) if self.store is not None else self._output_dir(),
            counters=frozenset(self._counters_available()),
            world_size=self.world_size,
            decision_rank=DECISION_RANK,
            transport="T1",
        )

    # -- ranks --------------------------------------------------------------

    @property
    def broadcast(self) -> Callable[..., dict]:
        """The session's decision transport (``ActuatorSession(broadcast=)``).

        The contract's identity on one process. On several, the decision rank's package
        reaches every rank by torch's ``broadcast_object_list`` and then accelerate's
        barrier; every rank, the decision rank included, then
        applies exactly that package.
        """
        return identity_broadcast if self.world_size == 1 else self._broadcast_decision

    def _broadcast_decision(self, package: Any, *, decision_rank: int = DECISION_RANK) -> dict:
        import torch.distributed as dist

        box = [package if self.rank == decision_rank else None]
        dist.broadcast_object_list(box, src=decision_rank)
        self.trainer.accelerator.wait_for_everyone()
        return box[0]

    def reduced_observation(self, session: Any, step: int) -> dict[str, float]:
        """This step's host-signal readings, each reduced across the ranks by the mode its
        signal declares (``SignalSpec.reduce``), so the frame the decision rank builds
        describes the whole plant rather than one rank's share of it. Every rank calls it:
        the gather is a collective. The identity on one process, and when no host signal
        is declared."""
        readings = self.observe(step)
        if self.world_size == 1 or not readings:
            return readings
        import torch.distributed as dist

        ranks: list[Any] = [None] * self.world_size
        dist.all_gather_object(ranks, readings)
        return {
            name: _reduce(
                [r[name] for r in ranks],
                session.signals.spec(name).reduce,
                decision=ranks[session.decision_rank][name],
            )
            for name in readings
        }

    def control_point(self, session: Any, step: int, phase: str | None) -> ControlOutcome:
        """This rank's part of one control point: the decision rank senses the reduced
        plant, decides and broadcasts; every other rank applies the package it receives
        through the follower entry point (``ActuatorSession.apply_package``). On one
        process this is the session's own control point."""
        readings = self.reduced_observation(session, step)
        if self.rank == session.decision_rank:
            return session.control_point(self._frame(session, step, phase, readings))
        return session.apply_package(session.broadcast(None, decision_rank=session.decision_rank))

    def _output_dir(self) -> str | None:
        trainer = self.trainer
        return str(trainer.args.output_dir) if trainer is not None else None

    def _counters_available(self) -> set[str]:
        """Only what this host genuinely puts on a frame.

        ``tokens`` is conditional: transformers 5.15 made
        ``include_num_input_tokens_seen`` a ``str|bool`` defaulting to ``"no"``, so
        ``state.num_input_tokens_seen`` stays at zero unless it is turned on. A
        ``cadence: "2048token"`` against a counter that never advances is not a
        cadence, and preflight refuses it rather than reinterpreting it as steps.
        """
        available = {"samples", "wall_s"}
        trainer = self.trainer
        if trainer is not None:
            include = getattr(trainer.args, "include_num_input_tokens_seen", "no")
            if include not in ("no", False):
                available.add("tokens")
        return available

    def counters_per_step(self) -> Mapping[str, float]:
        trainer = self.trainer
        if trainer is None:
            return {"samples": 1.0, "wall_s": 0.0}
        args = trainer.args
        samples = float(
            per_device_batch(trainer)  # the batch search's, where it lowered the batch
            * max(1, args.gradient_accumulation_steps)
            * max(1, getattr(args, "world_size", 1) or 1)
        )
        out: dict[str, float] = {"samples": samples, "wall_s": 0.0}
        if "tokens" in self._counters_available():
            # Padded sequence length is the honest per-step upper bound; the *actual*
            # counter reported on each frame is the trainer's own
            # ``state.num_input_tokens_seen``, so a cadence never drifts from what the
            # host really counted.
            seq_len = float(getattr(args, "max_length", 0) or 0)
            out["tokens"] = samples * seq_len
        return out

    def counters(self, step: int) -> dict[str, float]:
        per_step = self.counters_per_step()
        out = {
            "samples": float(step * per_step.get("samples", 1.0)),
            "wall_s": float(time.monotonic() - self._t0),
        }
        trainer = self.trainer
        if "tokens" in self._counters_available() and trainer is not None:
            out["tokens"] = float(getattr(trainer.state, "num_input_tokens_seen", 0))
        return out

    # -- signals ------------------------------------------------------------

    def observe(self, step: int) -> dict[str, float]:
        """Pull every host-mode signal. Sensors are registered as callables."""
        return {name: float(fn(self, step)) for name, fn in self.signal_fns.items()}

    def log_scalars(self) -> Mapping[str, float]:
        """The most recent ``on_log`` payload (TRL's per-component metrics)."""
        return dict(self._log_scalars)

    def build_frame(self, session: Any, step: int, phase: str | None) -> SignalFrame:
        return self._frame(session, step, phase, self.reduced_observation(session, step))

    def _frame(
        self, session: Any, step: int, phase: str | None, readings: Mapping[str, float]
    ) -> SignalFrame:
        return session.signals.build_frame(
            run_id=session.run_id,
            branch_id=session.audit.branch_id,
            step=step,
            host_signals=dict(readings),
            knobs={name: self.knob_value(name) for name in self._knob_getters},
            counters=self.counters(step),
            phase=phase,
            pull_context=self,
        )

    # -- checkpoints --------------------------------------------------------

    def save_plant_checkpoint(self, tag: str, step: int) -> str:
        """Actuator never calls ``save`` itself (tenet: the host owns the plant).

        The callback raises ``control.should_save`` and transformers writes the
        checkpoint; this records the id the trainer minted so the manifest and the
        artifact cannot disagree.
        """
        ckpt_id = f"checkpoint-{step}"
        self._latest_good = ckpt_id
        return ckpt_id

    def restore_plant_checkpoint(self, ckpt_id: str) -> None:
        if not self.supervisor:
            raise NotImplementedError(
                "in-place rollback is not supported on this host: transformers has no "
                "public API that rewinds a live train(), and the DeepSpeed engine-reload "
                "path is unvalidated. Attach a "
                "supervisor for cooperative restart, or run without the rollback verb "
                "(this host does not declare it, so preflight refuses it up front)."
            )
        self.restart_from = ckpt_id
        """The resume point handed to the supervisor. Rendered into the receipt
        (``receipt()["restart_from"]``): a cooperative restart whose chosen
        checkpoint appears nowhere in the record is a rollback nobody can audit."""

    def plant_step_of(self, ckpt_id: str) -> int | None:
        try:
            return int(str(ckpt_id).rsplit("-", 1)[1])
        except (IndexError, ValueError):
            return None

    def resolve_ckpt(self, name: str) -> str:
        if name in ("latest_good", "latest"):
            if not self._latest_good:
                raise KeyError("no checkpoint has been saved yet; nothing to roll back to")
            return self._latest_good
        return name

    # -- HostDriver ---------------------------------------------------------

    def advance(
        self, session: Any, *, steps: int | None = None, start_step: int = 0
    ) -> TRLRunResult:
        """Drive the plant: this is ``trainer.train()``.

        ``steps`` is reconciled against the contract's StepBudget *before* the
        trainer is configured, so a host that would have run a different number of
        optimizer steps than the recipe's phase boundaries assume is refused rather
        than silently mis-phased.

        ``train()`` takes the arguments the appliance stamped on the trainer
        (``actuator_train_kwargs``, ``appliance.train_kwargs``: a resumed run's
        ``resume_from_checkpoint``, which transformers reads from ``train()`` only,
        ``training_args.py:744-747``); a trainer built elsewhere has none.
        """
        if self.trainer is None:
            raise RuntimeError("no trainer attached; call TRLHost.attach(trainer) first")
        self.refuse_blind_grad_sensing()
        steps = reconcile_steps(
            getattr(session, "budget", None), steps=steps, start_step=start_step
        )
        resolved = start_step + steps
        previous = int(getattr(self.trainer.args, "max_steps", -1) or -1)
        if previous > 0 and previous != resolved:
            # The contract winning is correct — one StepBudget derivation lives in
            # the contract precisely so phases, cadences and cost ceilings cannot
            # disagree. Doing it *silently* is not: this adapter warns loudly for
            # restore_callback_states_from_checkpoint, and doubling somebody's
            # training run deserves the same sentence. Without it, max_steps=10
            # becomes 20 with no word.
            logger.warning(
                "the recipe's StepBudget overrides this trainer's max_steps: %d -> %d. "
                "The contract keeps one step-budget derivation so phase "
                "boundaries, cadences and cost ceilings cannot disagree. "
                "Change budget.total_optimizer_steps if the "
                "trainer's number was the intended one.",
                previous,
                resolved,
            )
        self.trainer.args.max_steps = resolved
        result = TRLRunResult(steps=0, status="completed")
        self._result = result
        self.loop_origin = None  # a loop this session never began is not restarted
        self.trainer.train(**getattr(self.trainer, "actuator_train_kwargs", {}))
        return result

    def step_once(self, session: Any, step: int, phase: str | None) -> ControlOutcome:
        """One control point with no trainer around it: :class:`HostDriver`'s tick-by-tick
        method."""
        self.step = step
        frame = self.build_frame(session, step, phase)
        outcome = session.control_point(frame)
        self.apply_outcome(session, outcome)
        return outcome

    def apply_outcome(self, session: Any, outcome: ControlOutcome, control: Any = None) -> bool:
        """Apply the staged verbs. Returns True when the run must stop.

        ``control`` is TRL's ``TrainerControl``; it is absent when a caller drives a
        bare control point (:meth:`step_once`), in which case the verbs are still confirmed
        and recorded — the audit must not depend on who is driving.
        """
        self.step = int(outcome.step)
        halt = False
        result = self._result
        for v in outcome.verbs:
            if v.kind == VerbKind.HALT:
                halt = True
                if control is not None:
                    control.should_training_stop = True
                session.confirm_verb(v, applied_at_step=outcome.step)
            elif v.kind == VerbKind.SAVE_CHECKPOINT:
                ckpt_id = self.save_plant_checkpoint(
                    str(v.param_dict.get("tag", "tag")), outcome.step
                )
                if control is not None:
                    control.should_save = True
                if result is not None:
                    result.checkpoints.append(ckpt_id)
                session.confirm_verb(
                    v, applied_at_step=outcome.step, payload={"ckpt_id": ckpt_id}
                )
            elif v.kind == VerbKind.REQUEST_EVAL:
                if control is not None:
                    control.should_evaluate = True
                # Async by declaration: nothing confirms the eval actually ran until
                # on_evaluate fires, so the confirmation is 'inferred'.
                session.confirm_verb(v, applied_at_step=outcome.step, confirmed="inferred")
            elif v.kind == VerbKind.ROLLBACK:
                halt = self._cooperative_rollback(session, v, control) or halt
        if result is not None:
            result.verbs.extend(x.kind for x in outcome.verbs)
        return halt

    def _cooperative_rollback(self, session: Any, v: Any, control: Any) -> bool:
        """Save, stop, and hand the resume point to the supervisor."""
        if not self.supervisor:  # pragma: no cover - preflight refuses it first
            session.confirm_verb(v, ok=False, error="this host does not support rollback")
            return False
        try:
            ckpt_id = self.resolve_ckpt(str(v.param_dict.get("ckpt", "latest_good")))
        except KeyError as exc:
            session.confirm_verb(v, ok=False, error=str(exc))
            return False
        if control is not None:
            control.should_save = True
            control.should_training_stop = True
        payload = {"ckpt_id": ckpt_id, "mode": "cooperative_restart", "from_step": self.step}
        if self._result is not None:
            self._result.rollbacks.append(payload)
        session.confirm_verb(v, applied_at_step=self.step, confirmed="inferred", payload=payload)
        return True


def _reduce(values: Sequence[float], mode: str, *, decision: float) -> float:
    """One signal's per-rank readings reduced by its declared mode (``REDUCE_MODES``).

    ``rank0`` is the decision rank's own reading. A reading some rank could not take
    (``nan``) leaves the whole plant unmeasured rather than averaged or maxed away, the
    way one non-finite gradient makes the global norm non-finite."""
    if mode == "rank0":
        return float(decision)
    if any(math.isnan(v) for v in values):
        return float("nan")
    if mode == "mean":
        return math.fsum(values) / len(values)
    if mode == "sum":
        return math.fsum(values)
    return float(max(values) if mode == "max" else min(values))
