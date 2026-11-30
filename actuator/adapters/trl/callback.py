"""``ActuatorCallback`` — the zero-code-change tier, and the T1 transport.

This is the whole adapter for *stock* trainers: construct it, pass it to any
``Trainer``/``DPOTrainer``/``SFTTrainer``, and the run is under contract. The
anchor-loss tier additionally needs a thin subclass (there is no callback event
between ``compute_loss`` and ``backward``, so an additive differentiable term is
impossible from here); everything else — coefficient actuation,
sensing, guardrails, HALT, checkpointed controller state — works with no
modification to TRL at all.

**Why ``on_step_end`` is the control point.** Verified against the installed
transformers 5.15.0: the call sits inside ``if do_sync_step:``, after
grad-clip -> ``optimizer.step()`` -> ``lr_scheduler.step()`` -> ``zero_grad()`` ->
``global_step += 1``, and is immediately followed by ``_maybe_log_save_evaluate``.
So it fires **exactly once per optimizer step** (never per micro-batch — per-micro-batch
controller polling is ruled out by design), and the control flags it sets are consumed in
the same step.

**Where the sensors are read.** Not at ``on_step_end``: by then ``zero_grad()``
has run and there are no gradients left. Gradient-domain sensing happens at
``on_pre_optimizer_step``, which is after clipping and before the step. That
placement is not a compromise: it senses the post-actuation plant where it matters
(ZClip updates its statistics with the clipped value).

**Why loss NaN is not read from the log stream.** transformers'
``logging_nan_inf_filter`` defaults to ``True`` and replaces a NaN/Inf loss with
the running average *before* it is logged, so a NaN guardrail reading logged loss
is structurally blind. The non-finite predicate reads the gradient domain.
"""

from __future__ import annotations

import copy
import logging
import weakref
from collections.abc import Mapping
from typing import Any

from transformers import TrainerCallback
from transformers.trainer_callback import ExportableState

from actuator.adapters.trl.readback import per_device_batch
from actuator.contract import EventType
from actuator.errors import ActuatorRefusal

logger = logging.getLogger(__name__)

__all__ = ["ActuatorCallback", "register_run", "unregister_run"]


_LIVE_RUNS: dict[str, tuple[Any, Any]] = {}
"""``run_key -> (session, host)`` of each run that is live: from :func:`register_run` to
:func:`unregister_run`. A callback reads it for whether its run is still live, and, where it was
made before its session (``conformance.py``), for the run itself (:meth:`ActuatorCallback._run`)."""


class ResumeError(ActuatorRefusal, RuntimeError):
    """A checkpoint's control state does not match the run that resumes it."""


def register_run(run_key: str, session: Any, host: Any) -> None:
    """Make a run live."""
    _LIVE_RUNS[run_key] = (session, host)


def unregister_run(run_key: str) -> None:
    _LIVE_RUNS.pop(run_key, None)


def _trackers_of(host: Any) -> dict[str, Any]:
    """``signal name -> tracker`` for every gradient sensor that carries state."""
    out: dict[str, Any] = {}
    for name, (_kind, sensor) in dict(getattr(host, "grad_sensors", None) or {}).items():
        tracker = getattr(sensor, "tracker", None)
        if tracker is not None and hasattr(tracker, "state_dict"):
            out[name] = tracker
    return out


def _grad_sensor_state(host: Any) -> dict[str, Any] | None:
    if host is None:
        return None
    state = {name: t.state_dict() for name, t in _trackers_of(host).items()}
    return state or None


def _restore_grad_sensor_state(host: Any, state: Mapping[str, Any]) -> None:
    """Load checkpointed tracker state back onto the live sensors.

    A signal in the checkpoint that this run does not declare is a **refusal**,
    not a warning: it means the resumed recipe senses something different from
    the one that was saved, and silently carrying on is how a run ends up
    protected by a guardrail nobody wired. The reverse (a declared sensor with no
    saved state) is legitimate — it is a sensor added at resume — and starts cold.
    """
    trackers = _trackers_of(host)
    unknown = sorted(set(state) - set(trackers))
    if unknown:
        raise ResumeError(
            f"the run that wrote this checkpoint watched {', '.join(unknown)} and this one does "
            f"not. Put the recipe's guardrails and sensors back as they were, or start from the "
            f"beginning, without the checkpoint. Nothing was trained."
        )
    for name, tracker in trackers.items():
        if name in state:
            tracker.load_state_dict(state[name])
    logger.info("restored grad-sensor state for %s from trainer_state.json", sorted(state))


class ActuatorCallback(TrainerCallback, ExportableState):
    """Hosts the AHC T1 transport inside a TRL training loop.

    Controller state rides ``trainer_state.json`` via ``ExportableState``, because
    controller state is plant state, a rule of the host contract. Practice
    in the ecosystem is mixed: veRL's ``AdaptiveKLController`` is not checkpointed,
    so its coefficient silently resets on resume, while TRL 1.8.0 and later
    (verified 1.8.0, 1.9.2 and 1.14.2) checkpoint the GRPO adaptive-entropy coefficient as
    a sidecar file, ``entropy_ctrl_state.json``, written after the HF checkpoint and
    loaded only if present (TRL 1.14.2 ``trainer/grpo_trainer.py:3454-3475``). The
    remaining difference is the pairing: Actuator refuses a checkpoint whose
    controller state does not match it instead of resuming without it.
    ``restore_callback_states_from_checkpoint`` is forced on by
    :meth:`TRLHost.attach` because its default (``False``) drops that state without
    a word.
    """

    def __init__(self, run_key: str) -> None:
        # The signature is exactly what ``type(cb)(**state["args"])`` can call, and
        # nothing else: one JSON-able string, the run's key (a rebuilt object's is the one
        # its checkpoint carries).
        self.run_key = run_key
        self.kernel_state: dict[str, Any] | None = None
        self.written_at: int | None = None
        """The trainer's step at which :meth:`state` wrote ``kernel_state``."""
        self.grad_sensor_state: dict[str, Any] | None = None
        """``signal name -> GradNormTracker.state_dict()``, set by transformers'
        ``setattr`` loop on resume and consumed in :meth:`on_train_begin`."""

        self._started = False
        self._grad_probe: Any = None

    # -- resolution --------------------------------------------------------

    _made_for: Any = None
    """A weak reference to the host of the one run this callback drives (:func:`callback_for`);
    ``None`` where the run is the one registered under its key."""

    def _run(self) -> tuple[Any, Any] | None:
        """``(session, host)`` of this callback's run while it is live."""
        if self._made_for is None:
            return _LIVE_RUNS.get(self.run_key)
        return next((run for run in _LIVE_RUNS.values() if run[1] is self._made_for()), None)

    def _live(self) -> tuple[Any, Any]:
        run = self._run()
        if run is None:
            raise RuntimeError(
                f"the run this callback drives is not live (its key: {self.run_key!r}): it was "
                f"closed, another run was registered under its key, or it never was registered. "
                f"Attach each run to a trainer of its own, or remove this callback from the trainer."
            )
        return run

    @property
    def session(self) -> Any:
        return self._live()[0]

    @property
    def host(self) -> Any:
        return self._live()[1]

    # -- ExportableState ---------------------------------------------------

    def state(self) -> dict:
        """``{"args": ..., "attributes": ...}`` — the contract transformers enforces.

        Everything in ``attributes`` must survive ``json.dump`` into
        ``trainer_state.json`` and come back through ``setattr``. The kernel's own
        ``state_dict()`` is JSON by construction, which is what makes this
        work without a pickle.

        **Sensor state rides here too, and that is not optional.** The grad-norm
        z-score tracker holds the EMA mean/variance, the warm-up buffer, the
        ``armed`` flag, the latch and the strike counter. Left out of this dict, a
        resumed run restarts the spike detector at ``seen=0``, unarmed, with an
        empty warm-up window: the guardrail is **silently disabled for a full
        warm-up after every resume**, on exactly the long runs where resumes and
        spikes both live. That is the ecosystem failure Actuator fixes (veRL's
        adaptive KL resetting on resume), so reproducing it inside Actuator would
        be the worst available bug. The tracker lives on the host rather than in the
        session because it is a *sensor*; the object transformers rebuilds reaches it
        through its run (:func:`callback_for`).
        """
        session, host = self._run() or (None, None)
        kernel_state = session.state_dict() if session is not None else self.kernel_state
        trainer = getattr(host, "trainer", None)
        return {
            "args": {"run_key": self.run_key},
            "attributes": {
                "kernel_state": kernel_state,
                "written_at": self.written_at if trainer is None else trainer.state.global_step,
                "grad_sensor_state": _grad_sensor_state(host) or self.grad_sensor_state,
            },
        }

    # -- lifecycle ---------------------------------------------------------

    def on_train_begin(self, args, state, control, **kwargs):
        session, host = self._live()
        # transformers indexes each of these at every save (trainer.py:3123-3129); a checkpoint
        # written without one has no entry for it, so it gets a fresh run's (:1553-1557).
        for callback in (*host.trainer.callback_handler.callbacks, control):
            if isinstance(callback, ExportableState):
                state.stateful_callbacks.setdefault(type(callback).__name__, callback.state())
        if host.loop_origin is not None:
            # The loop before this one never reached its end: transformers' batch search
            # (trainer_args.auto_find_batch_size) ran out of memory and runs the loop again on
            # a smaller batch, its step count started again (transformers 5.15.1
            # trainer.py:1443-1444, :1466-1468, :1553-1559).
            self._restart(session, host, state)
            return control
        if self.kernel_state is not None and not self._started:
            # A resumed run: transformers rebuilt this object and setattr'd the
            # state before train() started. Restoring here rather than in __init__
            # keeps the two paths (fresh, resumed) on one code path.
            # An entry whose callback a trainer does not have is written again as it was
            # (trainer.py:3122-3133); how far control had got at a save says nothing of it.
            if self.written_at not in (None, state.global_step):
                raise ResumeError(
                    f"this checkpoint is of step {state.global_step} and its control state was "
                    f"written at step {self.written_at}. Resume it with control omitted (in a "
                    f"recipe, no `guardrails`, `controllers` or `packs`), or start from the "
                    f"beginning, without the checkpoint. Nothing was trained."
                )
            try:
                session.load_state_dict(self.kernel_state)
                logger.info("restored Actuator controller state from trainer_state.json")
            except (ValueError, KeyError) as exc:
                raise ResumeError(
                    f"this run's control is not the one that wrote the checkpoint: {exc}. Put the "
                    f"recipe's guardrails and controllers back as they were, or start from the "
                    f"beginning, without the checkpoint. Nothing was trained."
                ) from exc
        if self.grad_sensor_state and not self._started:
            _restore_grad_sensor_state(self.host, self.grad_sensor_state)
        session.adopt_run_state()
        if not self._started:
            session.run_start(step=int(state.global_step))
            self._started = True
        host.loop_origin = copy.deepcopy((session.state_dict(), _grad_sensor_state(host)))
        return control

    def _restart(self, session: Any, host: Any, state: Any) -> None:
        """The training loop begun again by the batch search, met as the contract meets a
        rollback (``contract.checkpoint.rollback``): the session and the gradient sensors return
        to their state where the first loop began, the audit continues on a forked branch (the
        step legitimately rewinds across a fork, ``contract.events.ordering_violations``), and
        a ``batch.restart`` note and the result record it. So every guard and controller sees
        each step of the new loop: a gate refuses every step at or below the last it was offered
        (``contract.events``' ``offer``), and the restored state holds the origin's. The
        gradient sensors return with the session, as a resume restores the two together, so
        neither carries statistics of the larger batch; the weights keep the steps the first
        loop took, as transformers keeps them."""
        kernel, sensors = host.loop_origin
        session.load_state_dict(kernel, preserve_audit=True)
        for name, tracker in _trackers_of(host).items():
            if sensors and name in sensors:
                tracker.load_state_dict(sensors[name])
        step = int(state.global_step)
        parent = session.audit.branch_id
        branch = session.audit.fork("batch.restart", step=step)
        session.bus.branch_id = branch
        payload = {
            "to_step": step,
            "per_device_train_batch_size": per_device_batch(host.trainer),
            "branch_id": branch,
            "parent_branch": parent,
        }
        session.audit.note("batch.restart", payload, step=step)
        session.journal_run_state(durable=True)
        result = getattr(host, "_result", None)
        if result is not None:
            result.batch_restarts.append(payload)
        self._started = True

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        """Sense, prevent, actuate — in that order, before the step applies.

        This is the only event where ``.grad`` still exists, and transformers has
        already clipped by the time it fires (``trainer.py:1780-1781`` then
        ``:1784``). When the host owns the clip
        (:class:`~actuator.adapters.trl.host.GradClip`) transformers' bound is
        ``0.0``, so everything read here is **raw**, and the clip is applied
        afterwards — sense, then actuate, in that order, on the same gradients.

        **It is also the last moment at which a step can be stopped from
        happening.** ``self.optimizer.step()`` is the very next statement
        (``trainer.py:1785``), unconditional: no callback event and no control
        flag sits between the two, so a guardrail consulted at ``on_step_end``
        can only ever stop the *next* step. Prevention therefore lives here, as
        :class:`~actuator.adapters.trl.host.GradientInterlock` — the poisoned
        gradients are neutralised so the breaching update cannot land, and the
        ladder still decides, once, at the control point.
        """
        model = kwargs.get("model")
        if model is None:
            return control
        host = self.host
        step = int(state.global_step)

        self._grad_probe = _probe_gradients(model)
        self._read_sensors(host, model, step)
        interlock = getattr(host, "interlock", None)
        if interlock is not None and interlock.watch:
            # Re-derived every step: a promotion (shadow -> guard) mid-run has to
            # engage prevention from that step on, not from the next attach.
            interlock.refresh(getattr(self.session, "bindings", ()))
        _apply_interlock(interlock, model, self._grad_probe, step)
        _apply_grad_clip(
            getattr(host, "grad_clip", None),
            model,
            self._grad_probe,
            accelerator=getattr(host.trainer, "accelerator", None),
        )
        return control

    def _read_sensors(self, host: Any, model: Any, step: int) -> None:
        """Run the gradient-domain sensors the host wired, here and nowhere else.

        At ``on_step_end`` — where the frame is built — ``zero_grad()`` has already
        run, so a sensor asked for its reading there would find nothing. The value
        is taken now and carried to the control point in ``host.sensor_values``;
        the frame stamps it with the step it was measured in, which is the same
        step, so no staleness is invented.
        """
        sensors = getattr(host, "grad_sensors", None)
        if not sensors:
            return
        from actuator.sensors.stability import GradNormContext, NonFiniteContext

        walk = self._grad_probe
        raw = float(walk.grad_norm)
        for name, (kind, sensor) in sensors.items():
            if kind == "grad_norm":
                host.sensor_values[name] = raw
                # ``non_finite``/``unmeasurable`` are in the receipt's diagnostic
                # filter; ``domain``/``clipped`` are not, so without these flags the
                # raw kind would render an empty diagnostic row no matter what it saw.
                meta: dict[str, Any] = {"domain": "gradient", "clipped": False}
                if walk.non_finite:
                    meta["non_finite"] = True
                    meta["cause"] = walk.cause
                if walk.unmeasurable:
                    meta["unmeasurable"] = True
                host.sensor_meta[name] = meta
                continue
            if kind == "grad_zscore":
                # ``raw`` is nan whenever the walk was non-finite, so the tracker's
                # non-finite branch (statistics untouched, strikes reset, latch
                # preserved) is reachable through this adapter.
                ctx: Any = GradNormContext(grad_norm=raw)
            elif kind == "non_finite":
                # The walk that already happened, not a second pass over every
                # parameter: one fact, one reduction, one device->host sync.
                ctx = NonFiniteContext(walk=walk)
            else:  # pragma: no cover - guarded where the sensors are registered
                raise ValueError(f"unknown gradient sensor kind {kind!r}")
            measurement = sensor.measure(ctx, step)
            host.sensor_values[name] = float(measurement.value)
            host.sensor_meta[name] = dict(measurement.meta)

    def on_step_end(self, args, state, control, **kwargs):
        """The control point. Exactly one per optimizer step."""
        session = self.session
        host = self.host
        # ``global_step`` is incremented *before* this event fires (trainer.py:1797;
        # :1798 is the epoch assignment, and the event itself is :1799),
        # so at the end of the first optimizer step it already reads 1. The contract's
        # ``step`` is the index of the step that just completed: the conformance battery
        # asserts STEP indices advance by exactly one within a branch
        # (``ordering_violations``), and ``tests/adapters/test_trl_adapter.py`` asserts
        # each step's phase is the 0-based budget's. Reporting ``global_step`` directly
        # would make the TRL host 1-based and land every phase boundary one step late.
        step = int(state.global_step) - 1
        host.step = step
        phase = session.phases.step(step) if getattr(session, "phases", None) else None

        # Decided once, on the decision rank; every rank applies the same package here,
        # verbs included, so a halt stops every rank at the same step (TRLHost.control_point).
        outcome = host.control_point(session, step, phase)
        host.apply_outcome(session, outcome, control=control)

        result = getattr(host, "_result", None)
        if result is not None:
            result.steps += 1
            result.trace.append(
                {
                    "step": step,
                    "phase": phase,
                    "knobs": {n: host.knob_value(n) for n in host._knob_getters},
                    "verbs": [v.kind for v in outcome.verbs],
                }
            )
            if outcome.halt:
                # ``outcome.halt``, never ``control.should_training_stop``. That flag
                # is *also* raised by transformers' own DefaultFlowCallback when
                # ``global_step >= max_steps`` (trainer_callback.py:592-593), so
                # reading it here would make every run that simply reached the end of
                # its budget report ``status: halted`` — a receipt claiming a guardrail
                # stopped a run that finished cleanly.
                result.status = "halted"
                result.halted_at = step
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        """TRL's per-component metrics land here (rewards, margins, KL, entropy)."""
        if logs:
            self.host._log_scalars.update(
                {k: float(v) for k, v in logs.items() if isinstance(v, (int, float))}
            )
            self.session.bus.publish(
                EventType.LOSS_READY, step=int(state.global_step), payload=dict(logs)
            )
        return control

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """An async probe landing. Stamped with the step it was measured at."""
        if metrics:
            step = int(state.global_step)
            for key, value in metrics.items():
                name = f"eval/{key}" if not key.startswith("eval") else key
                if name in self.session.signals.names and isinstance(value, (int, float)):
                    self.session.report_signal(name, float(value), step)
        return control

    def on_save(self, args, state, control, **kwargs):
        step = int(state.global_step)
        ckpt_id = f"checkpoint-{step}"
        self.host._latest_good = ckpt_id
        self.session.bus.publish(
            EventType.CKPT_SAVED,
            step=step,
            payload={"ckpt_id": ckpt_id, "step": step, "controller_state_ref": "bundled"},
        )
        return control

    def on_train_end(self, args, state, control, **kwargs):
        session = self.session
        host = self.host
        result = getattr(host, "_result", None)
        status = result.status if result is not None else "completed"
        session.run_end(step=int(state.global_step), status=status)
        host.loop_origin = None
        return control


def callback_for(host: Any) -> type[ActuatorCallback]:
    """The class of the callback that drives ``host``'s run and no other.

    One class for each run, because on resume transformers drops the callback it finds and builds
    its replacement as ``type(callback)(**args)`` from the JSON ``args`` the checkpoint holds
    (``trainer.py:3753-3765``): the class is the one thing of the run that reaches the new object.
    The name is :class:`ActuatorCallback`'s, by which transformers finds the saved state."""
    return type(ActuatorCallback.__name__, (ActuatorCallback,), {"_made_for": weakref.ref(host)})


def _probe_gradients(model: Any) -> Any:
    """One :func:`~actuator.sensors.stability.walk_gradients` over the model.

    Computed here rather than taken from ``logs["grad_norm"]`` because that only
    reaches a callback on the *logging* cadence (every ``logging_steps``), while a
    stability sensor needs a reading on every optimizer step.

    The walk itself lives in the sensor package because both gradient-domain
    sensors consume it and it must produce **one** fact about finiteness, from the
    same reduction as the norm: a norm accumulated while *skipping* non-finite
    tensors would hand the sensors a finite partial norm during a NaN event and
    make the tracker's non-finite branch unreachable. See
    ``actuator.sensors.stability``.

    **Saturation caveat.** ``on_pre_optimizer_step`` fires *after*
    transformers has already clipped (``trainer.py:1780`` clip, ``:1784`` event), so
    this reads the **post-clip** norm. That is the post-actuation plant, which is
    what ZClip senses (it updates its statistics with the clipped value) — but it
    also means that with a binding ``max_grad_norm`` the reading saturates at
    exactly that bound and is blind to spikes.

    So a run that senses a gradient-norm magnitude lets Actuator own the clip
    (``grad_clip="actuator"``: :meth:`TRLHost.attach` adopts the bound and sets
    ``max_grad_norm=0``), and :meth:`TRLHost.refuse_blind_grad_sensing` refuses one
    that leaves transformers' fixed clip in front of the sensor.
    """
    from actuator.sensors.stability import walk_gradients

    return walk_gradients(model.parameters())


def _apply_interlock(interlock: Any, model: Any, walk: Any, step: int) -> None:
    """Neutralise poisoned gradients **before** the optimizer consumes them.

    The prevention half of the guard path, and the reason ``--guard`` is worth
    more than a receipt. ``on_step_end`` — where the ladder decides — runs *after*
    ``optimizer.step()``, so a halt decided there cannot un-apply the update that
    just landed: without the interlock an armed ``nan_halt`` run finishes with
    **27 of 27 parameter tensors NaN**.

    There is no seam that skips the step. ``trainer.py:1784`` fires this event and
    ``:1785`` is ``self.optimizer.step()``, unconditional and with no flag in
    between — which is exactly why ``skip_step`` is not a declared verb. What
    *is* reachable is the gradients themselves, so the interlock zeroes them. The
    optimizer then steps on state that already existed (momentum, weight decay)
    rather than on the fault: the weights **do** move, by a finite bounded amount
    (measured on the demo fixture by instrumenting the armed run itself: **23 of its 27 parameter tensors move across the neutralised step, by at most 3.906e-03**, and all 27 stay finite), and the poisoned update is what does not land. See :class:`GradientInterlock`
    for the measurement — "a no-op" would be the wrong word and is not used.

    **One derivation, not two.** This does not re-decide the guardrail's
    question. Its condition is the sensor's own finiteness verdict — the same
    :class:`~actuator.sensors.stability.GradWalk` the guardrail's input was read
    from — and it fires only while a binding at ``guard`` or ``active`` observes
    that signal. Shadow keeps the counterfactual intact and the damage real,
    which is what makes the two demo variants differ by something other than
    narration.
    """
    if interlock is None or walk is None:
        return
    if not walk.non_finite or walk.unmeasurable:
        # ``unmeasurable`` means there were no gradients to neutralise. Zeroing
        # nothing and calling it prevention would be the emptiest kind of receipt.
        return
    if not interlock.armed:
        # Observed and counted, deliberately not acted on. This is what makes the
        # shadow receipt able to say the breaching update *was* applied.
        interlock.observe(step=step, prevented_tensors=None)
        return
    import torch

    with torch.no_grad():
        neutralised = 0
        for param in model.parameters():
            if param.grad is not None:
                param.grad.zero_()
                neutralised += 1
    interlock.observe(step=step, prevented_tensors=neutralised)
    logger.warning(
        "gradient interlock: %d non-finite gradient tensor(s) at step %d were zeroed "
        "before optimizer.step(); the breaching update was not applied to the weights",
        walk.n_non_finite,
        step,
    )


def _apply_grad_clip(clip: Any, model: Any, walk: Any, accelerator: Any = None) -> None:
    """Clip to ``clip.max_norm`` — the actuator half of the ZClip split.

    A no-op unless the host declared ``grad_clip='actuator'``, in which case
    :meth:`TRLHost.attach` has already set ``args.max_grad_norm = 0.0`` so this is
    the *only* clip in the step. Runs after the sensors above, so the reading they
    took is the pre-clip norm and the gradients the optimizer sees are the
    post-clip ones.

    **Routed through ``accelerator.clip_grad_norm_`` when the seam offers it.**
    That is the call HF itself makes (``trainer.py:2539``), and it is not a
    synonym for ``torch.nn.utils.clip_grad_norm_``: it unscales an AMP
    ``GradScaler`` first, dispatches FSDP to the sharded-aware
    ``model.clip_grad_norm_``, and returns DeepSpeed's own global norm. Calling
    the torch function directly is identical on the measured CPU/single-device/fp32
    path and **wrong** everywhere else — under fp16 it would clip *scaled*
    gradients, making the effective bound ``max_norm / loss_scale``. The
    configurations where the accelerate path cannot be proven equivalent are
    refused at preflight instead (``TRLHost._refuse_unverified_clip_context``).
    """
    if clip is None or clip.owner != "actuator" or clip.max_norm <= 0.0:
        return
    import math

    import torch

    raw = float(walk.grad_norm) if walk is not None else float("nan")
    if accelerator is not None and hasattr(accelerator, "clip_grad_norm_"):
        accelerator.clip_grad_norm_(model.parameters(), clip.max_norm)
        clip.applied_through = "accelerator.clip_grad_norm_"
    else:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip.max_norm)
        clip.applied_through = "torch.nn.utils.clip_grad_norm_"
    clip.last_raw_norm = raw
    # ``min`` rather than a second pass over the gradients: the post-clip norm of
    # ``clip_grad_norm_`` is exactly this by construction, and re-walking every
    # parameter to rediscover a number we already know is a per-step cost for no
    # information. A non-finite raw norm is carried through unchanged rather than
    # collapsed to the bound, because "we could not measure it" and "we measured it
    # and clipped it" are different facts.
    clip.last_applied_norm = raw if math.isnan(raw) else min(raw, clip.max_norm)
    if raw > clip.max_norm:
        clip.clips += 1


def grad_probe_of(host: Any) -> Any:
    """The last :class:`~actuator.sensors.stability.GradWalk`, off the live callback.

    ``None`` when no walk has happened yet — never a zero-valued stand-in, for the
    same reason the walk itself never reports ``0.0`` for an unmeasured norm.
    """
    for cb in getattr(host.trainer, "callback_handler", None).callbacks:
        if isinstance(cb, ActuatorCallback):
            return cb._grad_probe
    return None
