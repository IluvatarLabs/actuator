"""``lean_step``: inside a micro-batch, only the work the gradient needs.

transformers 5.15.1 and TRL 1.14.2 do work in every micro-batch of an ``SFTTrainer`` or a
``DPOTrainer`` that the gradient does not depend on, and some of it stops the host until the device
has finished everything queued before it, so the next kernels are issued late:

- ``Trainer.training_step`` calls ``model.train()`` (``trainer.py:1921``), a recursive call into
  every module of the model that sets a flag already set.
- After it, the floating-point-operations estimate (``trainer.py:1775``) asks the model for its
  parameter count (``trainer.py:3941-3944``), and ``num_parameters`` walks the module tree twice
  (``modeling_utils.py:1042-1052``) for a number that does not change while it trains.
- TRL's ``SFTTrainer.compute_loss`` reads its metrics back to the host as it computes them
  (``sft_trainer.py:1847-1925``). On its default loss, ``chunked_nll``, that is the entropy
  (``:1855``), the token count (``:1898``, or ``:1900-1901`` on a padding-free batch, which first
  copies the count to the device with a blocking ``torch.tensor(..., device=...)``) and the token
  accuracy (``:1909``); its other loss routes read at ``:1887``, ``:1890`` and ``:1913``.
- Once per optimizer step, clipping and the gradient norm (``trainer.py:2535-2550``) and
  ``model.zero_grad()`` (``trainer.py:1796``) reach the parameters through ``model.parameters()``,
  one more walk of every module each.

:func:`install` changes the trainer it is given so that:

- ``SFTTrainer``'s metrics are computed on the device by the same operations and kept there until
  something reads them: TRL's ``log``, and its ``compute_loss`` in evaluation, which reads the running
  token total. Each value TRL logs is the one it logs without this part
  (:meth:`_LeanSFT.compute_loss` says so key by key).
- ``train()`` and ``eval()`` on the model the trainer steps skip the walk when every module already
  has the mode asked for, which is read from a flat tuple of the modules; otherwise they walk as
  torch's ``Module.train`` does. Reading every module's flag, not the outermost one's, is what keeps
  this exact under DDP: evaluation calls ``eval()`` on the model inside the DDP wrapper
  (``trainer.py:2674``, ``:2713-2714``), which leaves the wrapper's own flag set.
- Clipping, the gradient norm and ``model.zero_grad()`` go through a flat tuple of the parameters in
  ``model.parameters()``' order. torch clips and zeroes only the parameters that hold a gradient,
  the ones that train (torch 2.13.0 ``nn/utils/clip_grad.py:229``, ``nn/modules/module.py:2966-2975``),
  in the order it is given them, so the norm, the scaling and the zeroing are the same as through
  ``model.parameters()``, bit for bit.
- The floating-point-operations estimate uses the parameter count, computed once.
- Python's cyclic garbage collector leaves alone every object alive when the training loop takes its
  first step: the heap is collected and then frozen (``gc.collect``, ``gc.freeze``), and it is
  unfrozen when ``train()`` returns or raises. The model, the modules and the libraries live
  through the whole run, and a full collection walks every container of them each time it runs,
  so a collection that skips them is the same collection, of the objects the step itself makes.

The tuples and the count belong to the model they were built from and are rebuilt at their next use
whenever a module or a parameter has been registered on any module of the process since (torch's
global registration hooks), so a module added to the model is never missed.

What it leaves as it is: DPO's metrics, the ``.item()`` calls inside TRL's DPO loss function
between its loss terms (``dpo_trainer.py:1637-1711``), since reading them later means replacing
that function; the loss itself, so where ``fused_loss`` (:mod:`.loss`, which reads nothing on the
host) does not stand in for it, ``chunked_nll`` still reads its number of chunks on the host
inside the model's forward (``sft_trainer.py:205-209``); the anchor of the anchored trainers,
which measures inside each micro-batch what its controller reads at the control point, and on
``ActuatorSFTTrainer`` TRL's SFT metrics too, since :meth:`_LeanSFT.compute_loss` calls
transformers' loss past ``SFTTrainer``'s and so past the anchor's term; the token
count of ``include_num_input_tokens_seen``
(``trainer.py:1776``, off unless a recipe turns it on), which Actuator's ``tokens`` counter reads at
every control point. The NaN test on each micro-batch's loss is a trainer argument
(``fastpath.lean_step_arguments``).

How the heap is frozen and thawed. ``gc.freeze`` moves every object the collector tracks to a
permanent generation it never visits (Python's ``gc`` module), so objects made from then on are
collected as before. It runs once per ``train()``, at its first training step, when the model, the
optimizer, the dataloader and everything the run built exist; ``train()`` unfreezes in its
``finally``, so a run that fails, is stopped or is refused leaves nothing frozen, and the collection
``main`` makes before it exits can free the trainer. Unfreezing is global: it also takes back what
was frozen before (Python has a few objects frozen once it has started), and a ``train()`` running
inside another ``train()`` thaws the outer one's heap when it ends (the outer one then runs with
Python's ordinary collections); trainings that follow one another freeze again each.

How it attaches. The trainer's class is replaced by a subclass made for it, the way torch's
``nn.utils.parametrize`` gives a module a class with one more property; it keeps the class's name,
so ``type(trainer).__name__`` reads as before. transformers and TRL call ``training_step``,
``compute_loss``, ``log``, ``floating_point_ops``, ``_clip_grad_norm`` and ``_get_grad_norm`` by
name on the trainer, so these overrides run, each calling TRL's and transformers' own through
``super()``. ``model.zero_grad()`` is called on the model inside the training loop rather than
through a trainer method, so ``train`` and ``zero_grad`` are also set as attributes of the one model
object ``training_step`` is handed (the PEFT model on one process, the DDP wrapper accelerate builds
inside ``train()`` on several), and removed when ``train()`` returns or raises. Nothing on a
model's class changes. A checkpoint holds state dicts and ``trainer_state.json``, neither of which
carries any of this, and a resumed run is built and installed afresh.
"""

from __future__ import annotations

import gc
import warnings
from typing import Any

from actuator.errors import ActuatorDefect

__all__ = ["install"]

_REGISTERED = [0]
"""How many modules and parameters have been registered on any module of this process since
:func:`install` first ran, counted by torch's global registration hooks."""

_HOOKS: list[Any] = []
"""The handles of the two registration hooks, which are registered once per process."""

_SUBCLASSES: dict[tuple[type, type], type] = {}
"""The subclass made for each trainer class and the overrides put in front of it (this part's,
and ``fused_loss``'s on DPO), made once per process."""


def _registered(*_: Any) -> None:
    """torch's registration hook: count, and leave the module or parameter as it is."""
    _REGISTERED[0] += 1


def _count_registrations() -> None:
    if _HOOKS:
        return
    from torch.nn.modules.module import (
        register_module_module_registration_hook,
        register_module_parameter_registration_hook,
    )

    _HOOKS.append(register_module_module_registration_hook(_registered))
    _HOOKS.append(register_module_parameter_registration_hook(_registered))


class _Walks:
    """What the overrides read instead of walking the model, and what is attached to the model."""

    def __init__(self) -> None:
        self.model: Any = None
        self.seen = -1
        self.modules: tuple[Any, ...] = ()
        self.parameters: tuple[Any, ...] = ()
        self.counted: tuple[Any, int, int | None] | None = None
        self.attached: Any = None
        self.methods: tuple[Any, ...] = ()
        self.frozen = False
        self.pending: list[list[tuple[str, Any]]] = []
        """``SFTTrainer``'s metrics not read yet: per micro-batch, ``(key, tensor)`` in the order
        TRL records them, at most four scalars. They are read at every log row, and Actuator's
        trainers log every ten optimizer steps."""

    def of(self, model: Any) -> _Walks:
        """``model``'s modules and parameters as flat tuples, in ``modules()``' and
        ``parameters()``' order, rebuilt for another model or after a registration."""
        if model is not self.model or self.seen != _REGISTERED[0]:
            self.model, self.seen = model, _REGISTERED[0]
            self.modules = tuple(model.modules())
            self.parameters = tuple(model.parameters())
        return self

    def parameter_count(self, model: Any) -> int | None:
        """``model.num_parameters(exclude_embeddings=True)``, as transformers' estimate asks for it
        (``None`` for a model without it), recomputed for another model or after a registration."""
        counted = self.counted
        if counted is None or counted[0] is not model or counted[1] != _REGISTERED[0]:
            count = (
                model.num_parameters(exclude_embeddings=True)
                if hasattr(model, "num_parameters")
                else None
            )
            counted = self.counted = (model, _REGISTERED[0], count)
        return counted[2]

    def attach(self, model: Any) -> None:
        """Set ``train`` and ``zero_grad`` on ``model``, the object the training loop steps."""
        if model is self.attached:
            return
        self.detach()
        walks, owner = self, type(model)

        def train(mode: bool = True) -> Any:
            # torch's Module.train, without the walk when it would change no module's flag.
            if mode is True or mode is False:
                modules = walks.of(model).modules
                if all(m.training for m in modules) if mode else not any(
                    m.training for m in modules
                ):
                    return model
            return owner.train(model, mode)

        def zero_grad(set_to_none: bool = True) -> None:
            # torch's Module.zero_grad, over the flat tuple of the parameters.
            if set_to_none is not True:
                owner.zero_grad(model, set_to_none)
                return
            for parameter in walks.of(model).parameters:
                if parameter.grad is not None:
                    parameter.grad = None

        model.train, model.zero_grad = train, zero_grad
        self.attached, self.methods = model, (train, zero_grad)

    def freeze(self) -> None:
        """At the first training step: collect, then freeze what is alive; once per ``train()``.
        Marked first, so that an interrupt in between still has :meth:`thaw` unfreeze."""
        if self.frozen:
            return
        self.frozen = True
        gc.collect()
        gc.freeze()

    def thaw(self) -> None:
        """Undo :meth:`freeze`, whatever the run did. ``gc.unfreeze`` takes back every frozen object,
        what was frozen before among them, so none is left frozen (not the few there were) and a
        full collection can free anything that only it can."""
        if self.frozen:
            gc.unfreeze()
            self.frozen = False

    def detach(self) -> None:
        """Remove what :meth:`attach` set, and only that."""
        model, methods = self.attached, self.methods
        self.attached, self.methods = None, ()
        if model is None:
            return
        for name, method in zip(("train", "zero_grad"), methods):
            if vars(model).get(name) is method:
                delattr(model, name)


class _LeanStep:
    """The overrides on every trainer class this part covers."""

    _actuator_lean_step: _Walks

    def train(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return super().train(*args, **kwargs)
        finally:
            self._actuator_lean_step.thaw()
            self._actuator_lean_step.detach()

    def training_step(self, model: Any, inputs: Any, num_items_in_batch: Any = None) -> Any:
        self._actuator_lean_step.attach(model)
        self._actuator_lean_step.freeze()
        return super().training_step(model, inputs, num_items_in_batch)

    def floating_point_ops(self, inputs: Any) -> int:
        """transformers' estimate, six times the input tokens times the parameter count
        (``trainer.py:3941-3945``), with the count computed once."""
        main_input = getattr(self.model, "main_input_name", "input_ids")
        if main_input not in inputs:
            return 0
        count = self._actuator_lean_step.parameter_count(self.model)
        return 0 if count is None else 6 * inputs[main_input].numel() * count

    def _clip_grad_norm(self, model: Any) -> Any:
        # accelerate's clip (it unscales an fp16 loss scale first), at the bound in force now:
        # Actuator's optim.max_grad_norm knob writes args.max_grad_norm between steps.
        parameters = self._actuator_lean_step.of(model).parameters
        return self.accelerator.clip_grad_norm_(parameters, self.args.max_grad_norm)

    def _get_grad_norm(self, model: Any, grad_norm: Any = None) -> Any:
        # With no clip in force (max_grad_norm 0, as when Actuator owns the clip) transformers
        # measures the norm through the same call with an infinite bound.
        if grad_norm is None:
            parameters = self._actuator_lean_step.of(model).parameters
            grad_norm = self.accelerator.clip_grad_norm_(parameters, float("inf"))
        return super()._get_grad_norm(model, grad_norm=grad_norm)


def _ratio(numerator: Any, denominator: Any) -> Any:
    """``numerator / denominator``, and 0 where nothing was counted, as a tensor on the device."""
    import torch

    return torch.where(denominator > 0, numerator / denominator, 0.0)


class _LeanSFT(_LeanStep):
    """``SFTTrainer``'s metrics read once per log instead of once each in every micro-batch."""

    def compute_loss(
        self,
        model: Any,
        inputs: Any,
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        """In training, the loss transformers' ``compute_loss`` returns for the inputs TRL's would
        give it (``sft_trainer.py:1797-1832``), and TRL's metrics recorded on the device; in
        evaluation, TRL's own ``compute_loss``, once the metrics recorded in training are read.

        What each key TRL's SFT trainer logs holds, without this part and with it:

        - ``loss``: the mean of the losses ``training_step`` returned since the last log row
          (``trainer.py:2092-2097``); ``training_step`` and the loss tensor are transformers' and
          the same. (``logging_nan_inf_filter`` decides whether a non-finite micro-batch loss is
          replaced in that sum; see ``fastpath.lean_step_arguments``.)
        - ``grad_norm``, ``learning_rate``, ``epoch``: transformers', over the same gradients.
        - ``entropy`` and ``mean_token_accuracy``: the mean, over the micro-batches since the last
          log row, of each micro-batch's mean token entropy and next-token accuracy, summed over the
          processes and 0 where no token counted (``sft_trainer.py:1847-1920``); on
          ``chunked_nll`` from the counts the model's forward returns, TRL's chunked forward's or
          ``fused_loss``'s in its place (:mod:`.loss`), which counts them alike. The same quotients
          of the same tensors, now divided on the device and read at the log, which averages them
          in the same order (``sft_trainer.py:1939-1950``).
        - ``num_tokens``: the running total of the tokens trained, the attention mask's sum or the
          length of a padding-free row, summed over the processes. The same counts, added to
          TRL's total in the same order when read; the padding-free count is made on the device
          by ``torch.full`` instead of a blocking copy from the host.
        - ``aux_loss`` (mixture-of-experts models): the same mean, read at the log.
        - The ``eval_`` keys: TRL's own ``compute_loss`` computes them, unchanged.
        """
        if not self.model.training:
            self._actuator_read_metrics()
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        from trl import SFTTrainer

        args = self.args
        inputs.pop("_prediction_loss_only", None)
        # Kept here: transformers' compute_loss takes "labels" out of the inputs when a loss
        # function is set (the dft loss).
        labels = None if "shift_labels" in inputs else inputs["labels"]
        inputs["use_cache"] = False
        if self.aux_loss_enabled:
            inputs["output_router_logits"] = True
        if args.use_liger_kernel:
            inputs["skip_logits"] = True
            inputs["return_token_accuracy"] = True
            inputs["use_token_scaling"] = args.loss_type == "dft"
        loss, outputs = super(SFTTrainer, self).compute_loss(
            model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
        )
        aux = getattr(outputs, "aux_loss", None)
        if (
            self.aux_loss_enabled
            and aux is not None
            and num_items_in_batch is not None
            and self.model_accepts_loss_kwargs
            and self.label_smoother is None
            and self.compute_loss_func is None
        ):
            # A mixture of experts' router loss, weighted as Unsloth weights it (unsloth_zoo
            # 2026.11.8 fused_losses/aux_loss.py:17-19, :45-66): the model's forward (transformers
            # 5.15.1 modeling_gpt_oss.py:663-672; TRL's chunked one, sft_trainer.py:342-367) adds
            # coef x aux, a mean over this micro-batch, in full to a loss whose cross-entropy is
            # divided by the step's token count, and transformers divides neither by the
            # accumulation (trainer.py:1952-1954), so a step of G micro-batches carried the router
            # loss G times. Each micro-batch's now carries its share of the step's scored tokens,
            # counted by transformers' own rule for num_items_in_batch (trainer.py:2170-2178:
            # shift_labels, else labels[..., 1:] where the loss shifts them, not -100), and scaled
            # as transformers scaled the loss across processes (:2040-2050). One micro-batch on one
            # process: a share of 1, nothing changes.
            import torch

            counted = inputs.get("shift_labels")
            if counted is None:
                counted = labels[..., 1:] if self._loss_shifts_labels else labels
            local = counted.ne(-100).sum().float()
            total = torch.as_tensor(num_items_in_batch, device=local.device).reshape(-1)[0].float()
            share = torch.where(total > 0, local / total.clamp_min(1), torch.ones_like(local))
            scale = 1
            if args.average_tokens_across_devices:
                scale = self.accelerator.num_processes
                if (pc := getattr(self.accelerator, "parallelism_config", None)) is not None:
                    scale //= pc.tp_size
                scale = scale if args.n_gpu <= 1 else args.n_gpu
            unweighted = scale * self.router_aux_loss_coef * aux.float() * (1 - share)
            loss = loss - unweighted.to(loss.dtype)
        self._actuator_lean_step.pending.append(self._actuator_metrics(inputs, labels, outputs))
        return (loss, outputs) if return_outputs else loss

    def _actuator_metrics(self, inputs: Any, labels: Any, outputs: Any) -> list[tuple[str, Any]]:
        """One micro-batch's metrics as ``(key, tensor)`` in the order TRL records them, each a
        scalar tensor on the device that holds no autograd graph."""
        import torch

        gather = self.accelerator.gather_for_metrics
        chunked = self.args.loss_type == "chunked_nll"
        kernel_loss = self.args.use_liger_kernel
        found: list[tuple[str, Any]] = []
        with torch.no_grad():
            if chunked:
                # The chunked loss counts the entropy, the correct tokens and the tokens itself.
                counted = gather(outputs.num_valid_tokens).sum()
                found.append(("entropy", _ratio(gather(outputs.entropy_sum).sum(), counted)))
            elif not kernel_loss:
                from trl.trainer.utils import entropy_from_logits

                if "shift_labels" in inputs:
                    logits, target = outputs.logits, inputs["shift_labels"]
                else:
                    logits, target = outputs.logits[..., :-1, :], labels[..., 1:]
                scored = target != -100
                entropy = (entropy_from_logits(logits) * scored).sum()
                right = ((logits.argmax(dim=-1) == target) & scored).sum()
                total = gather(scored.sum()).sum()
                found.append(("entropy", _ratio(gather(entropy).sum(), total)))
                found.append(("mean_token_accuracy", _ratio(gather(right).sum(), total)))
            found.append(("num_tokens", self._actuator_token_count(inputs)))
            if chunked:
                right = gather(outputs.num_correct_tokens).sum()
                found.append(("mean_token_accuracy", _ratio(right, counted)))
            elif kernel_loss:
                accuracy = getattr(outputs, "token_accuracy", None)
                if accuracy is None:
                    warnings.warn(
                        "use_liger_kernel is on but the model's loss returned no token accuracy, "
                        "so mean_token_accuracy is not logged",
                        stacklevel=2,
                    )
                else:
                    found.append(("mean_token_accuracy", gather(accuracy).mean()))
            if self.aux_loss_enabled:
                found.append(("aux_loss", gather(outputs.aux_loss).mean()))
        return found

    def _actuator_token_count(self, inputs: Any) -> Any:
        import torch

        if "attention_mask" in inputs:
            local = inputs["attention_mask"].sum()
        elif "position_ids" in inputs:
            ids = inputs["position_ids"]
            # A fill on the device: torch.tensor(..., device=...) copies from the host and waits.
            local = torch.full((), ids.size(1), dtype=torch.int64, device=ids.device)
        else:
            raise ValueError(
                "a training batch has neither attention_mask nor position_ids, so its tokens "
                "cannot be counted"
            )
        return self.accelerator.gather_for_metrics(local).sum()

    def _actuator_read_metrics(self) -> None:
        """Read the recorded metrics into TRL's own bookkeeping, as TRL would have written them in
        each micro-batch: the values appended to ``_metrics["train"]`` in order, the token counts
        added to ``_total_train_tokens``."""
        walks = self._actuator_lean_step
        pending, walks.pending = walks.pending, []
        metrics = self._metrics["train"]
        for record in pending:
            for key, value in record:
                number = value.item()
                if key == "num_tokens":
                    self._total_train_tokens += number // self._tp_size
                    metrics[key] = [self._total_train_tokens]
                else:
                    metrics[key].append(number)

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        self._actuator_read_metrics()
        super().log(logs, start_time)


def _not_installed(trainer: Any, why: str) -> dict[str, Any]:
    return {"active": False, "modules": 0, "why_not": why, "trainer": type(trainer).__name__}


def _subclass(cls: type, overrides: type) -> type:
    """``cls`` with ``overrides`` in front of it, under ``cls``'s own name."""
    made = _SUBCLASSES.get((cls, overrides))
    if made is None:
        made = type(
            cls.__name__,
            (overrides, cls),
            {"__module__": cls.__module__, "__qualname__": cls.__qualname__, "__doc__": cls.__doc__},
        )
        _SUBCLASSES[(cls, overrides)] = made
    return made


def install(trainer: Any) -> dict[str, Any]:
    """Install ``lean_step`` on ``trainer``, once it is built and before it trains.

    Active on TRL's ``SFTTrainer`` (the metrics, the walks and the parameter count) and on TRL's
    ``DPOTrainer`` and the two anchored trainers, ``ActuatorDPOTrainer`` and
    ``ActuatorSFTTrainer`` (the walks and the parameter count; their metrics are TRL's: the
    metrics route, :meth:`_LeanSFT.compute_loss`, calls transformers' loss past
    ``SFTTrainer``'s, which would leave the anchor's term out of the loss). Any other trainer
    class, its subclasses included (``ActuatorDistillTrainer`` is one of ``SFTTrainer``'s), is
    left as it is and reported inactive with the reason: this part was written against the steps
    of these four classes and reproduces no other's. An SFT model with
    a prompt-learning adapter is left as it is too: TRL computes its metrics on a route this part
    does not reproduce, and the appliance builds LoRA adapters only.

    The report's ``modules`` is the number of modules of the trainer's model, which
    ``model.train()`` no longer walks in each micro-batch; ``trainer`` the class's name;
    ``metrics_read_at_log`` whether the SFT metrics wait for the log. Installing twice on one
    trainer is a defect of the caller.
    """
    if isinstance(trainer, _LeanStep):
        raise ActuatorDefect(
            "lean_step was installed twice on one trainer; the fast path installs each part once"
        )
    from trl import DPOTrainer, SFTTrainer

    cls = type(trainer)
    if cls is SFTTrainer:
        if trainer.num_virtual_tokens:
            return _not_installed(
                trainer,
                "the model's adapter is a prompt-learning one, whose metrics TRL computes on a "
                "route lean_step does not reproduce, so TRL's own step runs",
            )
        overrides: type = _LeanSFT
    elif cls is DPOTrainer:
        overrides = _LeanStep
    else:
        return _not_installed(
            trainer,
            f"lean_step covers TRL's SFTTrainer and DPOTrainer; {cls.__name__} keeps its own "
            f"training step",
        )
    _count_registrations()
    modules = sum(1 for _ in trainer.model.modules())
    trainer._actuator_lean_step = _Walks()
    trainer.__class__ = _subclass(cls, overrides)
    return {
        "active": True,
        "modules": modules,
        "why_not": None,
        "trainer": cls.__name__,
        "metrics_read_at_log": overrides is _LeanSFT,
    }
