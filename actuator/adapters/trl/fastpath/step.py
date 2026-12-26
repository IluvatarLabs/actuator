"""``lean_step``: a training step that never waits for the GPU and walks the model's modules once."""

from __future__ import annotations

import contextlib
import functools
import gc
from collections.abc import Iterator
from typing import Any

import torch

from actuator.adapters.trl.fastpath._patch import Patches, inactive
from actuator.control.safety import _unwrap_model
from actuator.errors import ActuatorDefect

_REGISTERED = [0]


def _ratio(numerator: Any, denominator: Any) -> Any:
    return torch.where(denominator > 0, numerator.to(torch.float32) / denominator, 0.0)


def _registered(*_: Any) -> None:
    _REGISTERED[0] += 1


@functools.cache
def _count_registrations() -> None:
    from torch.nn.modules import module

    module.register_module_module_registration_hook(_registered)
    module.register_module_parameter_registration_hook(_registered)


class _Parts:
    """The modules and parameters of a model as they were when it was walked."""

    def __init__(self, model: Any) -> None:
        self.registered = _REGISTERED[0]
        self.model = model
        self.modules = tuple(model.modules())
        self.parameters = tuple(type(model).parameters(model))

    @functools.cached_property
    def adapters(self) -> tuple[Any, ...]:
        from peft.tuners.tuners_utils import BaseTunerLayer
        from peft.utils.other import AuxiliaryTrainingWrapper

        kinds = (BaseTunerLayer, AuxiliaryTrainingWrapper)
        return tuple(module for module in self.modules if isinstance(module, kinds))

    @functools.cached_property
    def size(self) -> int:
        """transformers' parameter count for its estimate of floating-point operations."""
        count = getattr(_unwrap_model(self.model), "num_parameters", None)
        return 0 if count is None else count(exclude_embeddings=True)


class _Walks:
    """The parts of each model, walked again only once a module or parameter has been registered."""

    def __init__(self) -> None:
        self.pending: list[list[tuple[str, Any]]] = []
        self._parts: dict[Any, _Parts] = {}
        self._attached: Any = None
        self._patches = Patches()

    def of(self, model: Any) -> _Parts:
        parts = self._parts.get(model)
        if parts is None or parts.registered != _REGISTERED[0]:
            parts = self._parts[model] = _Parts(model)
        return parts

    def begin(self, model: Any) -> None:
        """Answer ``model``'s ``parameters`` and ``train`` from its parts, and pause the collector."""
        if self._attached is model:
            return
        if self._attached is None:
            gc.collect()
            gc.freeze()
        self._patches.undo()
        own = type(model)

        def parameters(recurse: bool = True) -> Iterator[Any]:
            return iter(self.of(model).parameters) if recurse else own.parameters(model, recurse)

        def train(mode: bool = True) -> Any:
            done = all(module.training == mode for module in self.of(model).modules)
            return model if done else own.train(model, mode)

        def zero_grad(set_to_none: bool = True) -> None:
            if set_to_none is not True:
                own.zero_grad(model, set_to_none)
                return
            for p in self.of(model).parameters:
                if p.grad is not None:
                    p.grad = None

        self._patches.set(model, "parameters", parameters)
        self._patches.set(model, "train", train)
        self._patches.set(model, "zero_grad", zero_grad)
        self._attached = model

    def end(self) -> None:
        self.pending.clear()
        self._patches.undo()
        if self._attached is not None:
            gc.unfreeze()
            self._attached = None

    @contextlib.contextmanager
    def without_adapters(self, model: Any) -> Iterator[None]:
        """PEFT's ``disable_adapter`` without its walks and without touching ``requires_grad``."""
        from peft.tuners.tuners_utils import BaseTuner

        prompts = ("is_prompt_learning", "is_adaption_prompt")
        configs = model.peft_config.values()
        if (
            type(model.base_model).disable_adapter_layers is not BaseTuner.disable_adapter_layers
            or model._adapters_disabled
            or any(getattr(config, name) for config in configs for name in prompts)
        ):
            with model.disable_adapter():
                yield
            return
        patches = Patches()
        patches.set(model, "_adapters_disabled", True)
        for layer in self.of(model).adapters:
            patches.set(layer, "_disable_adapters", True)
        try:
            yield
        finally:
            patches.undo()


class _Later:
    """A metric still on the GPU: TRL's arithmetic runs there, and ``item`` waits for the next log."""

    def __init__(self, value: Any) -> None:
        self.value = value

    def item(self) -> _Later:
        return self

    def sum(self) -> _Later:
        return _Later(self.value.sum())

    def mean(self) -> _Later:
        return _Later(self.value.mean())

    def __gt__(self, _other: float) -> bool:
        # TRL asks whether a count is positive before it divides; dividing by none gives 0 here.
        return True

    def __truediv__(self, count: _Later) -> _Later:
        return _Later(torch.where(count.value > 0, self.value / count.value, 0.0))

    def __floordiv__(self, by: int) -> _Later:
        return _Later(self.value // by)

    def __add__(self, other: Any) -> _Later:
        return _Later(self.value + (other.value if isinstance(other, _Later) else other))

    __radd__ = __add__


class _MetricsLater:
    """The trainer's accelerator, except that what it gathers for a metric is not waited for."""

    def __init__(self, accelerator: Any) -> None:
        self._accelerator = accelerator

    def __getattr__(self, name: str) -> Any:
        return getattr(self._accelerator, name)

    def gather(self, tensor: Any) -> _Later:
        return _Later(self._accelerator.gather(tensor.detach()))

    def gather_for_metrics(self, tensor: Any) -> _Later:
        return _Later(self._accelerator.gather_for_metrics(tensor.detach()))


class _LeanStep:
    _actuator_lean_step: _Walks

    def train(self, *args: Any, **kwargs: Any) -> Any:
        from actuator.adapters.trl.fastpath import checkpoint

        try:
            result = super().train(*args, **kwargs)
            self._actuator_read_metrics()
            return result
        finally:
            self._actuator_lean_step.end()
            checkpoint.clear_staging()

    def training_step(self, model: Any, inputs: Any, num_items_in_batch: Any = None) -> Any:
        self._actuator_lean_step.begin(model)
        return super().training_step(model, inputs, num_items_in_batch)

    def floating_point_ops(self, inputs: Any) -> int:
        name = getattr(_unwrap_model(self.model), "main_input_name", "input_ids")
        tokens = inputs[name].numel() if name in inputs else 0
        return 6 * tokens * self._actuator_lean_step.of(self.model).size

    def _actuator_token_count(self, inputs: Any) -> Any:
        """The batch's tokens on every card, filled on-device without a host-to-device sync."""
        if "attention_mask" in inputs:
            local = inputs["attention_mask"].sum()
        elif "position_ids" in inputs:
            ids = inputs["position_ids"]
            local = torch.full((), ids.numel(), dtype=torch.int64, device=ids.device)
        else:
            raise ValueError("training batch has neither attention_mask nor position_ids")
        return self.accelerator.gather_for_metrics(local).sum()

    def _actuator_read_metrics(self) -> None:
        """Bring every metric still on the GPU to the host in one copy."""
        metrics = self._metrics["train"]
        walks = self._actuator_lean_step
        for key, value in (pair for row in walks.pending for pair in row):
            if key == "num_tokens":
                self._total_train_tokens += _Later(value) // self._tp_size
                metrics[key] = [self._total_train_tokens]
            else:
                metrics[key].append(_Later(value))
        walks.pending.clear()
        waiting = [
            (values, at)
            for values in metrics.values()
            for at, value in enumerate(values)
            if isinstance(value, _Later)
        ]
        if not waiting:
            return
        device = waiting[0][0][waiting[0][1]].value.device
        device = "cpu" if device.type == "mps" else device  # Apple's GPUs have no float64
        values = [values[at].value.to(device).to(torch.float64) for values, at in waiting]
        for (values, at), number in zip(waiting, torch.stack(values).tolist(), strict=True):
            values[at] = number
        if isinstance(self._total_train_tokens, _Later):
            self._total_train_tokens = int(metrics["num_tokens"][-1])
            metrics["num_tokens"] = [self._total_train_tokens]

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        self._actuator_read_metrics()
        super().log(logs, start_time)


class _LeanSFT(_LeanStep):
    def compute_loss(
        self, model: Any, inputs: Any, return_outputs: bool = False, num_items_in_batch: Any = None
    ) -> Any:
        pc = getattr(self.accelerator, "parallelism_config", None)
        if (
            not model.training
            or return_outputs
            or (pc is not None and pc.sp_backend == "deepspeed" and pc.sp_enabled)
            or self.compute_loss_func is not None
            or (self.label_smoother is not None and self.args.loss_type == "nll")
        ):
            self._actuator_read_metrics()
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )
        inputs["use_cache"] = False
        aux_on = getattr(self, "aux_loss_enabled", False)
        if aux_on:
            inputs["output_router_logits"] = True
        outputs = model(**inputs, fused_lm_head=True)
        aux = getattr(outputs, "aux_loss", None)
        if getattr(outputs, "log_probs", None) is None:
            loss = outputs.loss
        else:
            per_token = -outputs.log_probs
            if self.args.loss_type == "dft":
                per_token = per_token * outputs.log_probs.exp().detach()
            tokens = outputs.label_mask.sum() if num_items_in_batch is None else num_items_in_batch
            divisor = tokens.clamp(min=1) if isinstance(tokens, torch.Tensor) else max(1, tokens)
            loss = per_token.sum() / divisor
            if self.args.average_tokens_across_devices and num_items_in_batch is not None:
                loss = loss * (self.accelerator.num_processes // self.get_tp_size())
            if aux_on and aux is not None:
                steps = (
                    self.current_gradient_accumulation_steps
                    if num_items_in_batch is not None
                    else 1
                )
                loss = loss + self.router_aux_loss_coef * aux / steps
        gather = self.accelerator.gather_for_metrics
        found: list[tuple[str, Any]] = []
        with torch.no_grad():
            if getattr(outputs, "label_mask", None) is not None:
                valid = gather(outputs.label_mask.sum()).sum()
                found += [
                    ("entropy", _ratio(gather(outputs.entropy.detach().sum()).sum(), valid)),
                    ("mean_token_accuracy", _ratio(gather(outputs.is_top1.sum()).sum(), valid)),
                ]
            found.append(("num_tokens", self._actuator_token_count(inputs)))
            if aux_on and aux is not None:
                found.append(("aux_loss", gather(aux.detach()).mean()))
        self._actuator_lean_step.pending.append(found)
        return loss


class _LeanDPO(_LeanStep):
    def _compute_loss(self, *args: Any, **kwargs: Any) -> Any:
        from trl.trainer import dpo_trainer

        walks = self._actuator_lean_step
        use_adapter = dpo_trainer.use_adapter

        def reference(model: Any, adapter_name: str | None) -> Any:
            if adapter_name is None:
                return walks.without_adapters(model)
            return use_adapter(model, adapter_name)

        def checkpointing_stays(*_: Any) -> Any:
            return contextlib.nullcontext()

        patches = Patches()
        if self.model.training:
            patches.set(self, "accelerator", _MetricsLater(self.accelerator))
        else:
            self._actuator_read_metrics()
        patches.set(dpo_trainer, "use_adapter", reference)
        if self.actuator_fast_path["checkpoint"]["active"] or not self.args.gradient_checkpointing:
            patches.set(dpo_trainer, "disable_gradient_checkpointing", checkpointing_stays)
        try:
            return super()._compute_loss(*args, **kwargs)
        finally:
            patches.undo()


@functools.cache
def _subclass(cls: type, overrides: type) -> type:
    facts = {"__module__": cls.__module__, "__qualname__": cls.__qualname__, "__doc__": cls.__doc__}
    return type(cls.__name__, (overrides, cls), facts)


def install(trainer: Any) -> dict[str, Any]:
    """Install ``lean_step`` on ``trainer`` (SFTTrainer / DPOTrainer and ActGRA subclasses)."""
    if isinstance(trainer, _LeanStep):
        raise ActuatorDefect("lean_step was installed twice on one trainer")
    from trl import DPOTrainer, SFTTrainer

    cls = type(trainer)
    lean = {SFTTrainer: _LeanSFT, DPOTrainer: _LeanDPO}
    overrides = lean.get(getattr(cls, "_actuator_actgra_base", cls))
    if overrides is None:
        why = f"lean_step covers SFTTrainer and DPOTrainer, not {cls.__name__}"
        return inactive(why, trainer=cls.__name__)
    _count_registrations()
    trainer._actuator_lean_step = _Walks()
    trainer.__class__ = _subclass(cls, overrides)
    modules = len(trainer._actuator_lean_step.of(trainer.model).modules)
    report = {"active": True, "modules": modules, "why_not": None}
    return {**report, "trainer": cls.__name__, "metrics_read_at_log": True}
