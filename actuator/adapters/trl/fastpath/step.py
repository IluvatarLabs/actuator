"""``lean_step``: inside a micro-batch, only the work the gradient needs.

transformers 5 and TRL 1.19 do work in every micro-batch of an ``SFTTrainer`` or a
``DPOTrainer`` that the gradient does not depend on, and some of it stops the host until the
device has finished everything queued before it, so the next kernels are issued late:

- ``Trainer.training_step`` calls ``model.train()``, a recursive walk into every module of the
  model that sets a flag already set.
- After it, the floating-point-operations estimate asks the model for its parameter count, and
  ``num_parameters`` walks the module tree twice for a number that does not change while it
  trains.
- TRL's ``SFTTrainer.compute_loss`` and ``DPOTrainer._compute_loss`` read their metrics back
  to the host with ``.item()`` in every micro-batch (entropy, token count, token accuracy,
  rewards, log-probabilities, mean logits).
- Once per optimizer step, clipping, the gradient norm, and ``model.zero_grad()`` walk the
  module tree via ``model.parameters()``.

:func:`install` changes the trainer it is given so that:

- ``SFTTrainer``'s and ``DPOTrainer``'s metrics are computed on the device by the same
  operations over TRL 1.19's :class:`FusedCausalLMOutput` and kept there until something reads
  them (``log`` or evaluation), then transferred in one batched device-to-host read.
- ``train()`` and ``eval()`` on the model the trainer steps skip the walk when every module
  already has the mode asked for, which is read from a flat tuple of the modules.
- Clipping, the gradient norm, and ``model.zero_grad()`` iterate over a flat tuple of the
  parameters in ``model.parameters()`` order.
- The floating-point-operations estimate uses the parameter count computed once.
- On DPO, reference-model passes skip redundant module-tree walks via cached adapter toggles
  (:meth:`_Walks.fast_disable_adapters`) and gradient-checkpointing bypass checks
  (:func:`_checkpoint_bypasses_no_grad`).
- Python's cyclic garbage collector leaves alone every object alive when the training loop
  takes its first step (``gc.collect`` + ``gc.freeze``), and thaws in ``finally``.

The tuples and the count belong to the model they were built from and are rebuilt at their next
use whenever a module or a parameter has been registered on any module of the process since
(torch's global registration hooks), so a module added to the model is never missed.
"""

from __future__ import annotations

import contextlib
import gc
from collections.abc import Iterator, Sequence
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
        self.adapter_model: Any = None
        self.adapter_seen = -1
        self.adapter_layers: tuple[Any, ...] = ()
        self.ckpt_bypass: tuple[Any, int, bool] | None = None
        self.counted: tuple[Any, int, int | None] | None = None
        self.attached: Any = None
        self.methods: tuple[Any, ...] = ()
        self.frozen = False
        self.pending: list[list[tuple[str, Any]]] = []
        """Trainer metrics not read yet: per micro-batch, ``(key, tensor)`` in the order TRL
        records them. They are read at every log row (and before evaluation)."""

    def of(self, model: Any) -> _Walks:
        """``model``'s modules and parameters as flat tuples, in ``modules()``' and
        ``parameters()``' order, rebuilt for another model or after a registration."""
        if model is not self.model or self.seen != _REGISTERED[0]:
            self.model = model
            self.seen = _REGISTERED[0]
            self.modules = tuple(model.modules())
            self.parameters = tuple(model.parameters())
        return self

    def adapters_of(self, model: Any) -> tuple[Any, ...]:
        """Flat tuple of PEFT adapter/auxiliary-training wrapper layers on ``model``, cached until a
        module or parameter registration invalidates it."""
        if model is not self.adapter_model or self.adapter_seen != _REGISTERED[0]:
            try:
                from peft.tuners.tuners_utils import BaseTunerLayer
                from peft.utils import other as peft_other

                aux_cls = getattr(
                    peft_other,
                    "AuxiliaryTrainingWrapper",
                    getattr(peft_other, "ModulesToSaveWrapper", None),
                )
                types: tuple[type, ...] = (
                    (BaseTunerLayer, aux_cls) if aux_cls is not None else (BaseTunerLayer,)
                )
            except ImportError:
                types = ()
            modules = self.of(model).modules if model is self.model else model.modules()
            self.adapter_model = model
            self.adapter_seen = _REGISTERED[0]
            self.adapter_layers = tuple(
                m for m in modules if isinstance(m, types) and hasattr(m, "_disable_adapters")
            )
        return self.adapter_layers

    def can_fast_disable_adapters(self, model: Any) -> bool:
        """Whether ``model``'s adapters can be toggled via the cached flat layer tuple without
        walking the module tree or calling ``get_model_status()``."""
        try:
            from peft.tuners.tuners_utils import BaseTuner
        except ImportError:
            return False
        base_model = getattr(model, "base_model", None)
        if (
            getattr(type(base_model), "disable_adapter_layers", None)
            is not BaseTuner.disable_adapter_layers
        ):
            return False
        peft_cfg = getattr(model, "peft_config", None)
        if not isinstance(peft_cfg, dict):
            return False
        active_adapters = getattr(model, "active_adapters", None)
        if (
            isinstance(active_adapters, (str, bytes))
            or not isinstance(active_adapters, Sequence)
            or not active_adapters
        ):
            return False
        for name in active_adapters:
            if not isinstance(name, str) or name not in peft_cfg:
                return False
            cfg = peft_cfg[name]
            if getattr(cfg, "is_prompt_learning", False) or getattr(
                cfg, "is_adaption_prompt", False
            ):
                return False
            if getattr(cfg, "bias", "none") != "none":
                return False
        if getattr(model, "_adapters_disabled", False):
            return False
        layers = self.adapters_of(model)
        return bool(layers) and not any(
            getattr(m, "_disable_adapters", False) or getattr(m, "merged", False) for m in layers
        )

    @contextlib.contextmanager
    def fast_disable_adapters(self, model: Any) -> Iterator[None]:
        """Temporarily disable PEFT adapters inside ``torch.no_grad()`` using the cached flat
        tuple of adapter layers instead of walking all model modules three times per micro-batch."""
        layers = self.adapters_of(model)
        try:
            for layer in layers:
                layer._disable_adapters = True
            model._adapters_disabled = True
            yield
        finally:
            for layer in layers:
                layer._disable_adapters = False
            model._adapters_disabled = False

    def parameter_count(self, model: Any) -> int | None:
        """``model.num_parameters(exclude_embeddings=True)``, as transformers' estimate asks for it
        (``None`` for a model without it), recomputed for another model or after a registration."""
        base = _unwrap_model(model)
        counted = self.counted
        if counted is None or counted[0] is not base or counted[1] != _REGISTERED[0]:
            count = (
                base.num_parameters(exclude_embeddings=True)
                if hasattr(base, "num_parameters")
                else None
            )
            counted = self.counted = (base, _REGISTERED[0], count)
        return counted[2]

    def attach(self, model: Any) -> None:
        """Set ``train`` and ``zero_grad`` on ``model``, the object the training loop steps."""
        if model is self.attached:
            return
        self.detach()
        walks = self
        owner = type(model)

        def train(mode: bool = True) -> Any:
            # torch's Module.train, without the walk when it would change no module's flag.
            if mode is True or mode is False:
                modules = walks.of(model).modules
                if (
                    all(m.training for m in modules)
                    if mode
                    else not any(m.training for m in modules)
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

        model.train = train
        model.zero_grad = zero_grad
        self.attached = model
        self.methods = (train, zero_grad)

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
        model = self.attached
        methods = self.methods
        self.attached = None
        self.methods = ()
        if model is None:
            return
        for name, method in zip(("train", "zero_grad"), methods):
            if vars(model).get(name) is method:
                delattr(model, name)


def _unwrap_model(model: Any) -> Any:
    """Unwrap DDP and ``torch.compile`` wrappers via ``._orig_mod`` and ``.module``."""
    current = model
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        inner = getattr(current, "_orig_mod", None)
        if inner is not None and callable(getattr(inner, "parameters", None)):
            current = inner
            continue
        inner = getattr(current, "module", None)
        if inner is not None and callable(getattr(inner, "parameters", None)):
            current = inner
            continue
        break
    return current


def _unwrap_custom_grad_optimizer(trainer: Any) -> Any:
    """Unwrap ``trainer.optimizer`` (including Accelerate wrappers) if it owns custom gradients."""
    opt = getattr(trainer, "optimizer", None)
    seen: set[int] = set()
    while opt is not None and id(opt) not in seen:
        seen.add(id(opt))
        if callable(getattr(opt, "clip_grad_norm_", None)) and callable(
            getattr(opt, "grad_norm", None)
        ):
            return opt
        opt = getattr(opt, "optimizer", None)
    return None


class _LeanStep:
    """The overrides on every trainer class this part covers."""

    _actuator_lean_step: _Walks

    def train(self, *args: Any, **kwargs: Any) -> Any:
        try:
            result = super().train(*args, **kwargs)
            self._actuator_read_metrics()
            return result
        finally:
            self._actuator_lean_step.pending.clear()
            self._actuator_lean_step.thaw()
            self._actuator_lean_step.detach()
            from actuator.adapters.trl.fastpath import checkpoint as fp_ckpt

            fp_ckpt.clear_staging()

    def training_step(self, model: Any, inputs: Any, num_items_in_batch: Any = None) -> Any:
        self._actuator_lean_step.attach(model)
        self._actuator_lean_step.freeze()
        return super().training_step(model, inputs, num_items_in_batch)

    def floating_point_ops(self, inputs: Any) -> int:
        """transformers' estimate, six times the input tokens times the parameter count
        (``trainer.py:3941-3945``), with the count computed once."""
        main_input = getattr(_unwrap_model(self.model), "main_input_name", "input_ids")
        if main_input not in inputs:
            return 0
        count = self._actuator_lean_step.parameter_count(self.model)
        return 0 if count is None else 6 * inputs[main_input].numel() * count

    def _clip_grad_norm(self, model: Any) -> Any:
        custom_opt = _unwrap_custom_grad_optimizer(self)
        if custom_opt is not None:
            max_norm = float(getattr(self.args, "max_grad_norm", 0.0) or 0.0)
            return custom_opt.clip_grad_norm_(max_norm)
        # accelerate's clip (it unscales an fp16 loss scale first), at the bound in force now:
        # Actuator's optim.max_grad_norm knob writes args.max_grad_norm between steps.
        parameters = self._actuator_lean_step.of(model).parameters
        return self.accelerator.clip_grad_norm_(parameters, self.args.max_grad_norm)

    def _get_grad_norm(self, model: Any, grad_norm: Any = None) -> Any:
        # With no clip in force (max_grad_norm 0, as when Actuator owns the clip) transformers
        # measures the norm through the same call with an infinite bound.
        if grad_norm is None:
            custom_opt = _unwrap_custom_grad_optimizer(self)
            if custom_opt is not None:
                grad_norm = custom_opt.grad_norm()
            else:
                parameters = self._actuator_lean_step.of(model).parameters
                grad_norm = self.accelerator.clip_grad_norm_(parameters, float("inf"))
        return super()._get_grad_norm(model, grad_norm=grad_norm)

    def _actuator_read_metrics(self) -> None:
        """Read recorded GPU-scalar metrics into TRL's bookkeeping in one host transfer: the values
        appended to ``_metrics["train"]`` in order, the token counts added to
        ``_total_train_tokens``."""
        walks = self._actuator_lean_step
        pending = walks.pending
        walks.pending = []
        if not pending:
            return
        metrics = self._metrics["train"]
        flat = [item for record in pending for item in record]
        if not flat:
            return
        import torch

        values_raw = [value for _, value in flat]
        can_batch = (
            all(isinstance(v, torch.Tensor) and v.ndim == 0 for v in values_raw)
            and len({v.device for v in values_raw}) == 1
            and values_raw[0].device.type == "cuda"
        )
        if can_batch:
            # float64 represents exact integers up to 2**53 alongside float32 metrics in one transfer.
            numbers = torch.stack([v.detach().to(torch.float64) for v in values_raw]).tolist()
        else:
            numbers = [v.item() if hasattr(v, "item") else v for v in values_raw]
        for (key, _), number in zip(flat, numbers, strict=True):
            if key == "num_tokens":
                self._total_train_tokens += int(number) // self._tp_size
                metrics[key] = [self._total_train_tokens]
            else:
                metrics[key].append(float(number))

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        self._actuator_read_metrics()
        super().log(logs, start_time)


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
        """In training, computes TRL 1.19's fused LM head loss (NLL or DFT) with deferred GPU
        metrics; falls back cleanly to ``SFTTrainer.compute_loss`` in eval, when ``return_outputs``
        is requested, under DeepSpeed sequence parallelism, or with a custom ``compute_loss_func``
        or ``label_smoother``."""
        pc = getattr(self.accelerator, "parallelism_config", None)
        ds_sp = pc is not None and pc.sp_backend == "deepspeed" and pc.sp_enabled
        if (
            not self.model.training
            or return_outputs
            or ds_sp
            or self.compute_loss_func is not None
            or (self.label_smoother is not None and self.args.loss_type == "nll")
        ):
            self._actuator_read_metrics()
            return super().compute_loss(
                model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch
            )

        import torch

        inputs["use_cache"] = False
        if getattr(self, "aux_loss_enabled", False):
            inputs["output_router_logits"] = True

        try:
            outputs = model(**inputs, fused_lm_head=True)
            if getattr(outputs, "log_probs", None) is not None:
                per_token_loss = -outputs.log_probs  # zero on ignored positions
                if self.args.loss_type == "dft":
                    per_token_loss = per_token_loss * outputs.log_probs.exp().detach()
                num_tokens = (
                    outputs.label_mask.sum() if num_items_in_batch is None else num_items_in_batch
                )
                divisor = (
                    num_tokens.clamp(min=1)
                    if isinstance(num_tokens, torch.Tensor)
                    else max(1, num_tokens)
                )
                loss = per_token_loss.sum() / divisor
                weighted_aux_loss = (
                    self.router_aux_loss_coef * outputs.aux_loss
                    if getattr(self, "aux_loss_enabled", False)
                    else None
                )
                if self.args.average_tokens_across_devices and num_items_in_batch is not None:
                    loss = loss * (self.accelerator.num_processes // self.get_tp_size())
                if weighted_aux_loss is not None:
                    steps = (
                        self.current_gradient_accumulation_steps
                        if num_items_in_batch is not None
                        else 1
                    )
                    loss = loss + weighted_aux_loss / steps
            else:
                loss = outputs.loss
        except ValueError as e:
            if (
                "Image features and image tokens do not match" in str(e)
                and self.args.max_length is not None
            ):
                raise ValueError(
                    f"The current `max_length` ({self.args.max_length}) is too short and causes "
                    f"image placeholder tokens in `input_ids` to be truncated, while the "
                    f"corresponding image features remain intact. Please increase `max_length` "
                    f"or set it to `None` to disable truncation."
                ) from e
            raise

        self._actuator_lean_step.pending.append(self._actuator_metrics(inputs, outputs))
        return loss

    def _actuator_metrics(self, inputs: Any, outputs: Any) -> list[tuple[str, Any]]:
        """One micro-batch's metrics as ``(key, tensor)`` in TRL 1.19's order, each a scalar
        tensor on the device holding no autograd graph."""
        import torch

        gather = self.accelerator.gather_for_metrics
        found: list[tuple[str, Any]] = []
        with torch.no_grad():
            if getattr(outputs, "label_mask", None) is not None:
                num_valid = gather(outputs.label_mask.sum()).sum()
                entropy_sum = gather(outputs.entropy.detach().sum()).sum()
                num_correct = gather(outputs.is_top1.sum()).sum()
                found.append(("entropy", _ratio(entropy_sum, num_valid)))
                found.append(("mean_token_accuracy", _ratio(num_correct, num_valid)))
                found.append(("num_tokens", self._actuator_token_count(inputs)))
            elif getattr(outputs, "num_valid_tokens", None) is not None:
                counted = gather(outputs.num_valid_tokens).sum()
                found.append(("entropy", _ratio(gather(outputs.entropy_sum).sum(), counted)))
                found.append(("num_tokens", self._actuator_token_count(inputs)))
                right = gather(outputs.num_correct_tokens).sum()
                found.append(("mean_token_accuracy", _ratio(right, counted)))
            else:
                if getattr(outputs, "logits", None) is not None and (
                    "shift_labels" in inputs or "labels" in inputs
                ):
                    from trl.trainer.utils import entropy_from_logits

                    if "shift_labels" in inputs:
                        logits = outputs.logits
                        target = inputs["shift_labels"]
                    else:
                        logits = outputs.logits[..., :-1, :]
                        target = inputs["labels"][..., 1:]
                    scored = target != -100
                    entropy = (entropy_from_logits(logits) * scored).sum()
                    right = ((logits.argmax(dim=-1) == target) & scored).sum()
                    total = gather(scored.sum()).sum()
                    found.append(("entropy", _ratio(gather(entropy).sum(), total)))
                    found.append(("mean_token_accuracy", _ratio(gather(right).sum(), total)))
                found.append(("num_tokens", self._actuator_token_count(inputs)))
            if (
                getattr(self, "aux_loss_enabled", False)
                and getattr(outputs, "aux_loss", None) is not None
            ):
                found.append(("aux_loss", gather(outputs.aux_loss.detach()).mean()))
        return found

    def _actuator_token_count(self, inputs: Any) -> Any:
        import torch

        if "attention_mask" in inputs:
            local = inputs["attention_mask"].sum()
        elif "position_ids" in inputs:
            ids = inputs["position_ids"]
            # A fill on the device: torch.tensor(..., device=...) copies from the host and waits.
            local = torch.full((), ids.numel(), dtype=torch.int64, device=ids.device)
        else:
            raise ValueError(
                "a training batch has neither attention_mask nor position_ids, so its tokens "
                "cannot be counted"
            )
        return self.accelerator.gather_for_metrics(local).sum()


_LEAN_DPO_LOSS_TYPES = frozenset(
    {
        "sigmoid",
        "hinge",
        "ipo",
        "exo_pair",
        "nca_pair",
        "robust",
        "bco_pair",
        "sppo_hard",
        "apo_zero",
        "apo_down",
        "sft",
        "sigmoid_norm",
    }
)


def _checkpoint_bypasses_no_grad(trainer: Any) -> bool:
    """Whether ``trainer.model``'s gradient checkpointing already short-circuits under
    ``torch.no_grad()`` without emitting reentrant warnings, avoiding two full module-tree walks
    per micro-batch for ``disable_gradient_checkpointing``."""
    model = _unwrap_model(trainer.model)
    if not getattr(model, "is_gradient_checkpointing", False):
        return True
    try:
        from transformers import modeling_utils

        from actuator.adapters.trl.fastpath import checkpoint as fp_ckpt
    except Exception:  # noqa: BLE001
        return False
    gc_kwargs = getattr(getattr(trainer, "args", None), "gradient_checkpointing_kwargs", None)
    if gc_kwargs and (
        (fp_ckpt._TORCH_ONLY & set(gc_kwargs)) or gc_kwargs.get("use_reentrant") is False
    ):
        return False
    fp = getattr(trainer, "actuator_fast_path", {}) or {}
    if modeling_utils.checkpoint is not fp_ckpt.checkpoint or not (
        fp.get("checkpoint", {}).get("active", False)
        or fp.get("compile_layers", {}).get("active", False)
    ):
        return False
    walks = getattr(trainer, "_actuator_lean_step", None)
    cached = getattr(walks, "ckpt_bypass", None) if walks is not None else None
    if cached is not None and cached[0] is model and cached[1] == _REGISTERED[0]:
        return cached[2]
    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except ImportError:
        GradientCheckpointingLayer = ()  # type: ignore[assignment]
    modules = walks.of(model).modules if walks is not None else tuple(model.modules())
    flagged = [m for m in modules if getattr(m, "gradient_checkpointing", False)]
    if not flagged:
        result = False
    else:
        result = True
        found_registered = False
        for m in flagged:
            raw_fn = getattr(m, "_gradient_checkpointing_func", None)
            if (
                raw_fn is not fp_ckpt.checkpoint
                and getattr(raw_fn, "func", None) is not fp_ckpt.checkpoint
            ):
                result = False
                break
            raw_kw = getattr(raw_fn, "keywords", None) or {}
            if fp_ckpt._TORCH_ONLY & set(raw_kw):
                result = False
                break
            if m in fp_ckpt._LAYERS:
                found_registered = True
                continue
            # HF decoder stacks (e.g. Qwen2Model, LlamaModel, Qwen3Model) carry
            # ``gradient_checkpointing = True`` as a container flag while their
            # ``GradientCheckpointingLayer`` children in ``m.layers`` invoke checkpointing.
            sub_layers = getattr(m, "layers", None)
            if (
                not isinstance(m, GradientCheckpointingLayer)
                and isinstance(m, modeling_utils.PreTrainedModel)
                and sub_layers
                and all(
                    isinstance(layer, GradientCheckpointingLayer) and layer in fp_ckpt._LAYERS
                    for layer in sub_layers
                )
            ):
                continue
            result = False
            break
        if not found_registered:
            result = False
    if walks is not None:
        walks.ckpt_bypass = (model, _REGISTERED[0], result)
    return result


class _LeanDPO(_LeanStep):
    """``DPOTrainer`` without per-micro-batch metric syncs or redundant module-tree walks."""

    def _compute_loss(self, model: Any, inputs: Any, return_outputs: bool = False) -> Any:
        if (
            not self.model.training
            or return_outputs
            or self.use_weighting
            or self.f_divergence_type != "reverse_kl"
            or self.precompute_ref_logps
            or not set(self.loss_types) <= _LEAN_DPO_LOSS_TYPES
        ):
            self._actuator_read_metrics()
            return super()._compute_loss(model, inputs, return_outputs=return_outputs)

        import torch
        import torch.nn.functional as F
        from trl.trainer.dpo_trainer import (
            disable_gradient_checkpointing,
            is_peft_model,
            use_adapter,
        )

        device = self.accelerator.device
        _non_model_keys = {"completion_mask", "ref_chosen_logps", "ref_rejected_logps"}
        model_kwargs = {k: v for k, v in inputs.items() if k not in _non_model_keys}
        model_kwargs["use_cache"] = False
        if getattr(self, "aux_loss_enabled", False):
            model_kwargs["output_router_logits"] = True

        completion_mask = inputs["completion_mask"]
        shift_completion_mask = completion_mask[..., 1:]
        labels = inputs["input_ids"].masked_fill(completion_mask == 0, -100)
        outputs = model(**model_kwargs, labels=labels, fused_lm_head=True)
        seq_len = shift_completion_mask.size(1)
        per_token_logps = outputs.log_probs[:, -seq_len:]
        if self.ld_alpha is None:
            logps = per_token_logps.sum(dim=1)
        else:
            comp_pos = shift_completion_mask.cumsum(dim=1)
            comp_lens = shift_completion_mask.sum(dim=1).long()
            chosen_lens, rejected_lens = comp_lens.chunk(2, dim=0)
            shared_lens = torch.minimum(chosen_lens, rejected_lens)
            shared_lens = torch.cat([shared_lens, shared_lens], dim=0).to(device)
            shared_mask = (comp_pos > 0) & (comp_pos <= shared_lens.unsqueeze(1))
            tail_mask = comp_pos > shared_lens.unsqueeze(1)
            logps = (per_token_logps * shared_mask).sum(dim=1) + self.ld_alpha * (
                per_token_logps * tail_mask
            ).sum(dim=1)
        chosen_logps, rejected_logps = logps.chunk(2, dim=0)

        ref_model_kwargs = {k: v for k, v in model_kwargs.items() if k != "output_router_logits"}
        gc_ctx = (
            contextlib.nullcontext()
            if _checkpoint_bypasses_no_grad(self)
            else disable_gradient_checkpointing(self.model, self.args.gradient_checkpointing_kwargs)
        )
        walks = self._actuator_lean_step
        with torch.no_grad(), gc_ctx:
            if is_peft_model(self.model) and self.ref_model is None:
                unwrapped = self.accelerator.unwrap_model(self.model)
                adapter_name = "ref" if "ref" in unwrapped.peft_config else None
                if adapter_name is None and walks.can_fast_disable_adapters(unwrapped):
                    adapter_ctx = walks.fast_disable_adapters(unwrapped)
                else:
                    adapter_ctx = use_adapter(unwrapped, adapter_name=adapter_name)
                with adapter_ctx:
                    ref_outputs = self.model(**ref_model_kwargs, labels=labels, fused_lm_head=True)
            else:
                ref_outputs = self.ref_model(**ref_model_kwargs, labels=labels, fused_lm_head=True)
        ref_per_token_logps = ref_outputs.log_probs[:, -seq_len:]

        if self.ld_alpha is None:
            ref_logps = ref_per_token_logps.sum(dim=1)
        else:
            ref_logps = (ref_per_token_logps * shared_mask).sum(dim=1) + self.ld_alpha * (
                ref_per_token_logps * tail_mask
            ).sum(dim=1)
        ref_chosen_logps, ref_rejected_logps = ref_logps.chunk(2, dim=0)

        chosen_logratios = chosen_logps - ref_chosen_logps
        rejected_logratios = rejected_logps - ref_rejected_logps
        chosen_scores = chosen_logratios
        rejected_scores = rejected_logratios
        delta_score = chosen_scores - rejected_scores

        loss: Any = 0.0
        for loss_type, loss_weight in zip(self.loss_types, self.loss_weights, strict=True):
            if loss_type == "sigmoid":
                per_sequence_loss = -F.logsigmoid(self.beta * delta_score)
            elif loss_type == "hinge":
                per_sequence_loss = torch.relu(1 - self.beta * delta_score)
            elif loss_type == "ipo":
                chosen_mask, rejected_mask = completion_mask.chunk(2, dim=0)
                chosen_avg_score = chosen_scores / chosen_mask.sum(dim=1).clamp(min=1.0)
                rejected_avg_score = rejected_scores / rejected_mask.sum(dim=1).clamp(min=1.0)
                per_sequence_loss = (
                    chosen_avg_score - rejected_avg_score - 1 / (2 * self.beta)
                ) ** 2
            elif loss_type == "exo_pair":
                epsilon = torch.tensor(self.label_smoothing, device=device)
                qw = torch.sigmoid(self.beta * delta_score)
                log_qw = F.logsigmoid(self.beta * delta_score)
                log_pw = torch.log1p(-epsilon)
                ql = torch.sigmoid(-self.beta * delta_score)
                log_ql = F.logsigmoid(-self.beta * delta_score)
                log_pl = torch.log(epsilon)
                per_sequence_loss = qw * (log_qw - log_pw) + ql * (log_ql - log_pl)
            elif loss_type == "nca_pair":
                cr = self.beta * chosen_logratios
                rr = self.beta * rejected_logratios
                per_sequence_loss = (
                    -F.logsigmoid(cr) - 0.5 * F.logsigmoid(-cr) - 0.5 * F.logsigmoid(-rr)
                )
            elif loss_type == "robust":
                clean = -(1 - self.label_smoothing) * F.logsigmoid(self.beta * delta_score)
                flipped = -self.label_smoothing * F.logsigmoid(-self.beta * delta_score)
                per_sequence_loss = (clean - flipped) / (1 - 2 * self.label_smoothing)
            elif loss_type == "bco_pair":
                cr = self.beta * chosen_logratios
                rr = self.beta * rejected_logratios
                per_sequence_loss = -F.logsigmoid(cr) - F.logsigmoid(-rr)
            elif loss_type == "sppo_hard":
                per_sequence_loss = (chosen_logratios - 0.5 / self.beta) ** 2 + (
                    rejected_logratios + 0.5 / self.beta
                ) ** 2
            elif loss_type == "apo_zero":
                per_sequence_loss = (
                    1 - torch.sigmoid(self.beta * chosen_logratios)
                ) + torch.sigmoid(self.beta * rejected_logratios)
            elif loss_type == "apo_down":
                per_sequence_loss = torch.sigmoid(self.beta * chosen_logratios) + (
                    1 - torch.sigmoid(self.beta * (chosen_logratios - rejected_logratios))
                )
            elif loss_type == "sft":
                chosen_mask, _ = shift_completion_mask.chunk(2, dim=0)
                chosen_per_token_logps, _ = per_token_logps.chunk(2, dim=0)
                batch_loss = -chosen_per_token_logps[chosen_mask.bool()].mean()
                per_sequence_loss = batch_loss.expand(chosen_per_token_logps.size(0))
            else:  # sigmoid_norm
                chosen_mask, rejected_mask = completion_mask.chunk(2, dim=0)
                chosen_avg_score = chosen_scores / chosen_mask.sum(dim=1).clamp(min=1.0)
                rejected_avg_score = rejected_scores / rejected_mask.sum(dim=1).clamp(min=1.0)
                per_sequence_loss = -F.logsigmoid(
                    self.beta * (chosen_avg_score - rejected_avg_score)
                )
            loss = loss + per_sequence_loss.mean() * loss_weight

        if getattr(self, "aux_loss_enabled", False):
            aux_loss = outputs.aux_loss
            loss = loss + self.router_aux_loss_coef * aux_loss

        gather_m = self.accelerator.gather_for_metrics
        gather = self.accelerator.gather
        with torch.no_grad():
            found: list[tuple[str, Any]] = []
            if getattr(self, "aux_loss_enabled", False):
                found.append(("aux_loss", gather_m(outputs.aux_loss.detach()).mean()))
            per_token_entropy = outputs.entropy[:, -seq_len:].detach()
            entropy_sum = gather_m((per_token_entropy * shift_completion_mask).sum()).sum()
            total_tokens = gather_m(shift_completion_mask.sum()).sum()
            found.append(("entropy", _ratio(entropy_sum, total_tokens)))
            found.append(("num_tokens", gather_m(inputs["attention_mask"].sum()).sum()))
            chosen_mask, rejected_mask = shift_completion_mask.chunk(2, dim=0)
            if outputs.mean_logits is not None:
                chosen_mean_logits, rejected_mean_logits = (
                    outputs.mean_logits[:, -seq_len:].detach().chunk(2, dim=0)
                )
                found.append(
                    (
                        "logits/chosen",
                        _ratio(
                            gather_m((chosen_mean_logits * chosen_mask).sum()).sum(),
                            gather_m(chosen_mask.sum()).sum(),
                        ),
                    )
                )
                found.append(
                    (
                        "logits/rejected",
                        _ratio(
                            gather_m((rejected_mean_logits * rejected_mask).sum()).sum(),
                            gather_m(rejected_mask.sum()).sum(),
                        ),
                    )
                )
            if outputs.is_top1 is not None:
                chosen_is_top1, _ = outputs.is_top1[:, -seq_len:].chunk(2, dim=0)
                found.append(
                    (
                        "mean_token_accuracy",
                        _ratio(
                            gather_m((chosen_is_top1 & chosen_mask.bool()).sum()).sum(),
                            gather_m(chosen_mask.sum()).sum(),
                        ),
                    )
                )
            chosen_rewards = self.beta * chosen_logratios.detach()
            rejected_rewards = self.beta * rejected_logratios.detach()
            agg_chosen_rewards = gather(chosen_rewards)
            agg_rejected_rewards = gather(rejected_rewards)
            found.append(("rewards/chosen", agg_chosen_rewards.mean()))
            found.append(("rewards/rejected", agg_rejected_rewards.mean()))
            found.append(
                ("rewards/accuracies", gather((chosen_rewards > rejected_rewards).float()).mean())
            )
            found.append(("rewards/margins", gather(chosen_rewards - rejected_rewards).mean()))
            found.append(("logps/chosen", gather(chosen_logps.detach()).mean()))
            found.append(("logps/rejected", gather(rejected_logps.detach()).mean()))
        walks.pending.append(found)
        return (loss, outputs) if return_outputs else loss


def _not_installed(trainer: Any, why: str) -> dict[str, Any]:
    return {"active": False, "modules": 0, "why_not": why, "trainer": type(trainer).__name__}


def _subclass(cls: type, overrides: type) -> type:
    """``cls`` with ``overrides`` in front of it, under ``cls``'s own name."""
    made = _SUBCLASSES.get((cls, overrides))
    if made is None:
        made = type(
            cls.__name__,
            (overrides, cls),
            {
                "__module__": cls.__module__,
                "__qualname__": cls.__qualname__,
                "__doc__": cls.__doc__,
            },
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
    base_cls = getattr(cls, "_actuator_actgra_base", cls)
    if base_cls is SFTTrainer:
        if getattr(trainer, "num_virtual_tokens", 0):
            return _not_installed(
                trainer,
                "the model's adapter is a prompt-learning one, whose metrics TRL computes on a "
                "route lean_step does not reproduce, so TRL's own step runs",
            )
        overrides: type = _LeanSFT
    elif base_cls is DPOTrainer:
        overrides = _LeanDPO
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
        "metrics_read_at_log": overrides in (_LeanSFT, _LeanDPO),
    }
