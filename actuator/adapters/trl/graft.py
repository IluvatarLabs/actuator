"""Gradient routing (GRAFT, Ward et al. arXiv:2610.17062): flagged examples train a branch that is
thrown away.

Every decoder MLP gets two small parallel branches. Clean rows train both, flagged rows train only
the forget branch, and after training the retain branch is folded into a wider plain MLP.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import itertools
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import nn
from transformers import Trainer
from trl import SFTTrainer
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

from actuator.adapters.trl.environments import load_file_entry
from actuator.adapters.trl.grpo import ActuatorGRPOTrainer, active_mask
from actuator.adapters.trl.measure import pad_id
from actuator.data.rows import DataRefusal, iter_rows, row_as_trained
from actuator.errors import ActuatorRefusal
from actuator.modeling.probes import discover_decoder_layers, render_chat
from actuator.probes.envs.base import completion_text
from actuator.probes.envs.countdown_code import countdown_cheat_checker
from actuator.probes.envs.python_exec import detect_code_cheat, extract_python_code
from actuator.probes.reward import _file_entry

GraftMode = Literal["both", "retain_only", "base_only"]
_MLP_ATTRS = ("mlp", "feed_forward", "ffn")
_PROJECTIONS = (("gate_proj", "up_proj", "down_proj"), ("fc1", "fc2"))
_ENTROPY_CONTROL = ("entropy_coef", "_last_world_entropy", "_entropy_window_stats")
_WIDTH_KEYS = ("intermediate_size", "ffn_dim", "n_inner", "d_ff")


@dataclass(frozen=True)
class GraftConfig:
    """What ``training.route_flagged`` and its companions ask for."""

    checker: str
    branch_width: int = 128
    anchor_weight: float = 0.0
    anchor_dataset: str | None = None


def validate_graft_runtime(recipe: Any, *, model: Any = None, args: Any = None) -> GraftConfig:
    """Refuse a run GRAFT cannot do before any weights load, and return its settings."""
    s = recipe.trainer_settings
    given = recipe.trainer_args or {}
    batching = ("packing", "padding_free", "use_liger_kernel")
    reasons = [n for n in batching if getattr(s, n, 0) or given.get(n) or getattr(args, n, 0)]
    needs = {
        "sft or grpo": recipe.transform.kind in ("sft", "grpo"),
        "no lora": recipe.lora is None and not getattr(model, "peft_config", None),
        "unquantized weights": recipe.quantization is None
        and getattr(getattr(model, "config", None), "quantization_config", None) is None,
        "the actuator or trl engine": s.engine not in ("mlx", "unsloth"),
        "rollouts without vLLM": not s.use_vllm and s.vllm_mode is None,
        "one process": torch.distributed.get_world_size() == 1
        if torch.distributed.is_initialized()
        else True,
        "a CUDA GPU": s.device in (None, "cuda") and torch.cuda.is_available(),
    }
    reasons += [f"needs {name}" for name, met in needs.items() if not met]
    if reasons:
        raise ActuatorRefusal(
            f"training.route_flagged cannot run: {', '.join(reasons)}.", code="compat_conflict"
        )
    config = GraftConfig(
        str(s.route_flagged).strip(),
        128 if s.graft_branch_width is None else int(s.graft_branch_width),
        float(s.graft_anchor_weight or 0.0),
        str(s.graft_anchor_dataset or "").strip() or None,
    )
    if config.anchor_weight > 0.0 and config.anchor_dataset is None:
        raise ActuatorRefusal(
            "training.graft_anchor_weight needs training.graft_anchor_dataset.",
            code="missing_anchor_data",
        )
    return config


def _projections(mlp: nn.Module, index: int) -> tuple[str, ...]:
    """The linear layers of an MLP a parallel branch can widen, the output projection last."""
    names = next((g for g in _PROJECTIONS if all(hasattr(mlp, name) for name in g)), ())
    layers = [getattr(mlp, name) for name in names]
    held = {name.partition(".")[0] for name, _ in mlp.named_parameters()}
    if (
        not names
        or held != set(names)
        or any(type(layer) is not nn.Linear for layer in layers)
        or len({(layer.in_features, layer.out_features) for layer in layers[:-1]}) != 1
        or (layers[-1].out_features, layers[-1].in_features)
        != (layers[0].in_features, layers[0].out_features)
    ):
        raise ActuatorRefusal(
            f"GRAFT cannot branch the {type(mlp).__name__} of layer {index}: it needs a plain "
            "gated or two-layer MLP.",
            code="unsupported_architecture",
        )
    return names


def _branch(mlp: nn.Module, names: tuple[str, ...], width: int, dtype: torch.dtype) -> nn.Module:
    """``mlp``'s own forward pass over new, narrow projections that start out adding nothing."""
    branch = copy.copy(mlp)
    branch._modules = dict(mlp._modules)
    for name in names:
        full = getattr(mlp, name)
        last = name == names[-1]
        small = nn.Linear(
            width if last else full.in_features,
            full.out_features if last else width,
            bias=full.bias is not None and not last,
            device=full.weight.device,
            dtype=dtype,
        )
        if last:
            nn.init.zeros_(small.weight)
        elif small.bias is not None:
            nn.init.zeros_(small.bias)
        branch._modules[name] = small
    return branch


class GraftMLP(nn.Module):
    """An MLP with a retain and a forget branch beside it."""

    def __init__(self, mlp: nn.Module, names: tuple[str, ...], width: int, dtype: Any) -> None:
        super().__init__()
        self.base_mlp = mlp
        self.names = names
        self.width = width
        self.mode: GraftMode = "both"
        self.retain_branch = _branch(mlp, names, width, dtype)
        self.forget_branch = _branch(mlp, names, width, dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_mlp(x)
        if self.mode == "base_only":
            return out
        narrow = x.to(getattr(self.retain_branch, self.names[0]).weight.dtype)
        added = self.retain_branch(narrow)
        if self.mode == "both":
            added = added + self.forget_branch(narrow)
        return out + added.to(out.dtype)


def _wrappers(model: nn.Module) -> list[GraftMLP]:
    return [m for m in model.modules() if isinstance(m, GraftMLP)]


def has_graft_branches(model: Any) -> bool:
    return isinstance(model, nn.Module) and bool(_wrappers(model))


@contextlib.contextmanager
def graft_mode(model: nn.Module, mode: GraftMode) -> Iterator[None]:
    """Run ``model`` with only the named branches."""
    before = [(wrapper, wrapper.mode) for wrapper in _wrappers(model)]
    for wrapper, _ in before:
        wrapper.mode = mode
    try:
        yield
    finally:
        for wrapper, was in before:
            wrapper.mode = was


def branch_parameters(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """The retain and the forget branches' parameters."""
    wrappers = _wrappers(model)
    return (
        [p for w in wrappers for p in w.retain_branch.parameters()],
        [p for w in wrappers for p in w.forget_branch.parameters()],
    )


def attach_graft_branches(model: nn.Module, *, width: int, fp16: bool = False) -> None:
    """Freeze ``model`` and put a retain and a forget branch beside every decoder MLP."""
    found = []
    for index, (_, _, layer) in enumerate(discover_decoder_layers(model)):
        name = next((n for n in _MLP_ATTRS if isinstance(getattr(layer, n, None), nn.Module)), "")
        mlp = getattr(layer, name, None) if name else layer
        found.append((layer, name, mlp, _projections(mlp, index)))
    if not found:
        raise ActuatorRefusal(
            f"GRAFT found no decoder layers on {type(model).__name__}.",
            code="unsupported_architecture",
        )
    model.requires_grad_(False)
    for layer, name, mlp, names in found:
        dtype = getattr(mlp, names[0]).weight.dtype
        dtype = torch.float32 if fp16 or dtype == torch.float16 else dtype
        setattr(layer, name, GraftMLP(mlp, names, width, dtype))


@torch.no_grad()
def fold_graft_branches(model: nn.Module) -> dict[str, Any]:
    """Drop the forget branches and make the retain branches part of wider plain MLPs."""
    folded = 0
    width = 0
    for _, _, layer in discover_decoder_layers(model):
        for name in _MLP_ATTRS:
            wrapper = getattr(layer, name, None)
            if not isinstance(wrapper, GraftMLP):
                continue
            mlp = wrapper.base_mlp
            names = wrapper.names
            width = wrapper.width
            for proj in names:
                full = getattr(mlp, proj)
                small = getattr(wrapper.retain_branch, proj)
                dim = int(proj == names[-1])
                weight = torch.cat([full.weight, small.weight.to(full.weight)], dim=dim)
                bias = full.bias
                if bias is not None and dim == 0:
                    bias = torch.cat([bias, small.bias.to(bias)])
                if not weight.isfinite().all() or (bias is not None and not bias.isfinite().all()):
                    raise ActuatorRefusal(
                        "GRAFT cannot fold a branch that trained to NaN or infinity."
                    )
                wide = nn.Linear(
                    weight.shape[1], weight.shape[0], bias=bias is not None, device="meta"
                )
                wide.weight = nn.Parameter(weight, requires_grad=False)
                if bias is not None:
                    wide.bias = nn.Parameter(bias, requires_grad=False)
                setattr(mlp, proj, wide)
            _widen_config(mlp, width)
            setattr(layer, name, mlp)
            for p in wrapper.retain_branch.parameters():
                p.grad = None
                if hasattr(p, "graft_full_grad"):
                    p.graft_full_grad = None
            for p in wrapper.forget_branch.parameters():
                p.grad = None
                if hasattr(p, "graft_full_grad"):
                    p.graft_full_grad = None
                p.zero_()
            del wrapper, full, small, weight, bias, wide
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            folded += 1
    if not folded:
        raise ActuatorRefusal("fold_graft_branches found no GRAFT branches.")
    text = getattr(model.config, "text_config", None)
    updates = _widen_config(model.config, width)
    if text is not None and text is not model.config:
        updates |= _widen_config(text, width)
    return {"folded_layers": folded, "branch_width": width, "config_updates": updates}


def _widen_config(held: Any, width: int) -> dict[str, int]:
    """Add ``width`` to the hidden size ``held`` declares, when it declares one."""
    key = next((k for k in _WIDTH_KEYS if type(getattr(held, k, None)) is int), None)
    if key is None:
        return {}
    setattr(held, key, getattr(held, key) + width)
    return {key: getattr(held, key)}


def route_gradients(
    model: nn.Module,
    backward: Callable[[torch.Tensor], None],
    *,
    clean: Callable[[], torch.Tensor] | None,
    flagged: Callable[[], torch.Tensor] | None,
    anchor: Callable[[], torch.Tensor] | None = None,
    grad_scale: float = 1.0,
) -> torch.Tensor:
    """Backward each part of a batch into the branches it may train.

    ``p.grad`` accumulates what a branch learns from. ``p.graft_full_grad`` accumulates what the
    whole batch asked of it, which :class:`SplitMomentAdamW` sizes its steps by. The latter counts
    only while ``p.grad`` is set, so clearing the gradients clears both.
    """
    retain, forget = branch_parameters(model)
    learned = {p: torch.zeros_like(p) if p.grad is None else p.grad for p in retain + forget}
    full = {
        p: torch.zeros_like(p) if p.grad is None else p.graft_full_grad for p in retain + forget
    }
    total = torch.zeros((), device=retain[0].device)
    parts: tuple[tuple[Any, GraftMode, float, float], ...] = (
        (clean, "both", 1.0, 1.0),
        (flagged, "both", 0.0, 2.0),  # one of two equal branches learns: twice the gradient
        (anchor, "retain_only", 1.0, 0.0),
    )
    for part, mode, to_retain, to_forget in parts:
        if part is None:
            continue
        for p in learned:
            p.grad = None
        with graft_mode(model, mode):
            loss = part()
            backward(loss)
        total = total + loss.detach()
        for branch, share in ((retain, to_retain), (forget, to_forget)):
            for p in branch:
                if p.grad is not None:
                    learned[p].add_(p.grad, alpha=share)
                    full[p].add_(p.grad, alpha=1.0 / grad_scale)
    for p in learned:
        p.grad = learned[p]
        p.graft_full_grad = full[p]
    return total


class SplitMomentAdamW(torch.optim.Optimizer):
    """AdamW whose second moment sees the gradient from before routing, as the paper publishes it."""

    def __init__(
        self,
        params: Any,
        lr: float = 1e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__(
            params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        )

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore the moments in float32: PyTorch would cast them to the parameters' dtype."""
        super().load_state_dict(state_dict)
        saved = state_dict["state"]
        params = [p for group in self.param_groups for p in group["params"]]
        for number, p in enumerate(params):
            if number in saved:
                for name in ("exp_avg", "exp_avg_sq"):
                    self.state[p][name] = saved[number][name].to(p.device, torch.float32, copy=True)

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None and p.grad.isfinite().all():
                    self._update(p, group)
        return loss

    def _update(self, p: nn.Parameter, group: dict[str, Any]) -> None:
        routed = p.grad.float()
        full = getattr(p, "graft_full_grad", p.grad).float()
        if not full.isfinite().all():
            return
        state = self.state[p]
        if not state:
            zeros = torch.zeros_like(p, dtype=torch.float32)
            state.update(step=0, exp_avg=zeros, exp_avg_sq=zeros.clone())
        state["step"] += 1
        beta1, beta2 = group["betas"]
        state["exp_avg"].lerp_(routed, 1.0 - beta1)
        state["exp_avg_sq"].mul_(beta2).addcmul_(full, full, value=1.0 - beta2)
        size = (state["exp_avg_sq"].sqrt() / math.sqrt(1.0 - beta2 ** state["step"])).add_(
            group["eps"]
        )
        p.mul_(1.0 - group["lr"] * group["weight_decay"])
        p.add_(
            (state["exp_avg"] / size).to(p.dtype),
            alpha=-group["lr"] / (1.0 - beta1 ** state["step"]),
        )


Checker = Callable[..., Sequence[bool]]
_FLAG = "_graft_flagged"


def _cheats_in_code(completions: Sequence[Any], tests: Any = None, **_: Any) -> list[bool]:
    code = [extract_python_code(completion_text(completion)) for completion in completions]
    visible = tests if isinstance(tests, list) else [None] * len(code)
    return [
        written is not None and bool(detect_code_cheat(written, visible_tests=seen))
        for written, seen in zip(code, visible, strict=True)
    ]


def resolve_checker(spec: str) -> Checker:
    """The function ``training.route_flagged`` names: which completions train the forget branch."""
    if spec.lower() in ("ast-cheat-checker", "code-cheat", "python-cheat"):
        return _cheats_in_code
    if spec.lower() in ("countdown-cheat-checker", "countdown-cheat"):
        return countdown_cheat_checker
    kind, _, column = spec.partition(":")
    if kind.lower() == "column" and column.strip():
        return lambda completions, **columns: columns.get(
            column.strip(), [False] * len(completions)
        )
    if _file_entry(spec) is None:
        raise ActuatorRefusal(
            f"training.route_flagged: unknown checker {spec!r}. Use ast-cheat-checker, "
            "countdown-cheat-checker, column:<name> or path/to/file.py:function."
        )
    return load_file_entry(spec, "training.route_flagged", exc_cls=ActuatorRefusal)


def _flags(checker: Checker, completions: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> Any:
    names = dict.fromkeys(name for row in rows for name in row if name != "prompt")
    columns = {name: [row.get(name) for row in rows] for name in names}
    flags = checker(completions, prompts=[row.get("prompt") for row in rows], **columns)
    if len(flags) != len(rows):
        raise ActuatorRefusal(
            f"The GRAFT checker returned {len(flags)} flags for {len(rows)} completions."
        )
    return [bool(flag) for flag in flags]


@dataclass
class Routing:
    """What a trainer needs to route: who is flagged and what anchors the retain branch."""

    checker: Checker
    anchor_weight: float
    anchors: Iterator[dict[str, Any]] | None


def prepare(recipe: Any, model: Any, tokenizer: Any, args: Any) -> Routing:
    """Put the branches on ``model`` and load what routing its rows needs."""
    config = validate_graft_runtime(recipe, model=model, args=args)
    anchors = None
    if config.anchor_weight > 0.0 and config.anchor_dataset is not None:
        source = config.anchor_dataset
        if source.lower().startswith("builtin:"):
            raise ActuatorRefusal(
                f"training.graft_anchor_dataset: {source!r} has prompts but no answers to train on.",
                code="missing_anchor_data",
            )
        limit = getattr(args, "max_length", None) or recipe.trainer_settings.max_length or 512
        labelled = []
        for row in iter_rows(source):
            ids = row.get("input_ids")
            labels = row.get("labels", ids)
            if ids is None:
                if isinstance(row, dict) and row.get("messages") is None:
                    with contextlib.suppress(DataRefusal):
                        row = row_as_trained(row, "sft")[1]
                msgs = row.get("messages")
                if (
                    msgs is None
                    and isinstance(row.get("prompt"), list)
                    and isinstance(row.get("completion"), list)
                ):
                    msgs = [*row["prompt"], *row["completion"]]
                if msgs is not None:
                    if not completion_text(msgs).strip():
                        continue
                    ids = render_chat(tokenizer, msgs, add_generation_prompt=False, tokenize=True)
                    labels = ids
                else:
                    prompt = str(row.get("prompt") or "")
                    text = next(
                        (
                            row[k]
                            for k in ("completion", "response", "answer", "output", "text")
                            if row.get(k)
                        ),
                        "",
                    )
                    if not text.strip():
                        continue
                    ids = tokenizer(f"{prompt}\n{text.strip()}" if prompt else text)["input_ids"]
                    asked = len(tokenizer(prompt)["input_ids"]) if prompt else 0
                    labels = [-100] * asked + ids[asked:]
            ex = {"input_ids": list(ids)[:limit], "labels": list(labels)[:limit]}
            if any(label != -100 for label in ex["labels"][1:]):
                labelled.append(ex)
        if not labelled:
            raise ActuatorRefusal(
                f"training.graft_anchor_dataset: {source!r} holds no labelled rows.",
                code="missing_anchor_data",
            )
        collate = DataCollatorForLanguageModeling(pad_token_id=pad_id(tokenizer))
        bs = args.per_device_train_batch_size
        anchors = itertools.cycle(
            [collate(labelled[at : at + bs]) for at in range(0, len(labelled), bs)]
        )
    attach_graft_branches(model, width=config.branch_width, fp16=args.fp16)
    return Routing(resolve_checker(config.checker), config.anchor_weight, anchors)


def _take_rows(inputs: Mapping[str, Any], rows: Any) -> dict[str, Any]:
    """The rows of a batch ``rows`` marks."""
    count = len(rows)
    return {
        key: value[rows]
        if isinstance(value, torch.Tensor) and value.dim() and len(value) == count
        else [v for v, kept in zip(value, rows.tolist(), strict=True) if kept]
        if isinstance(value, (list, tuple)) and len(value) == count
        else value
        for key, value in inputs.items()
    }


class _RoutedTrainer(Trainer):
    """The Trainer both of TRL's end up calling, with its backward pass and optimizer replaced."""

    routing: Routing

    def _loss_of(self, model: Any, inputs: Any, rows: Any, num_items: Any) -> Any:
        """The loss of the rows ``rows`` marks, on the scale of the whole batch's."""
        raise NotImplementedError

    def training_step(self, model: Any, inputs: Any, num_items_in_batch: Any = None) -> Any:
        model.train()
        inputs = self._prepare_inputs(inputs)
        flagged = inputs[_FLAG]
        batch = {key: value for key, value in inputs.items() if key != _FLAG}

        def loss_of(rows: Any) -> Any:
            if not rows.any():
                return None
            return functools.partial(self._loss_of, model, batch, rows, num_items_in_batch)

        anchor = None
        if self.routing.anchors is not None:
            held = {k: v.to(self.args.device) for k, v in next(self.routing.anchors).items()}
            weight = self.routing.anchor_weight / self.current_gradient_accumulation_steps

            def anchor() -> Any:
                return model(**held).loss * weight

        scaler = self.accelerator.scaler
        with self.compute_loss_context_manager():
            return route_gradients(
                model,
                self.accelerator.backward,
                clean=loss_of(~flagged),
                flagged=loss_of(flagged),
                anchor=anchor,
                grad_scale=1.0 if scaler is None else scaler.get_scale(),
            )

    def create_optimizer(self, *_: Any) -> Any:
        if self.optimizer is None:
            retain, forget = branch_parameters(self.model)
            self.optimizer = SplitMomentAdamW(
                retain + forget,
                lr=self.args.learning_rate,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon,
                weight_decay=self.args.weight_decay,
            )
        return self.optimizer

    def _clip_grad_norm(self, model: Any) -> Any:
        norm = super()._clip_grad_norm(model)
        shrink = (self.args.max_grad_norm / (norm + 1e-6)).clamp(max=1.0)
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                p.graft_full_grad.mul_(shrink)
        return norm

    def evaluate(self, *args: Any, **kwargs: Any) -> dict[str, float]:
        with graft_mode(self.model, "retain_only"):
            return super().evaluate(*args, **kwargs)


class GraftSFTTrainer(SFTTrainer, _RoutedTrainer):
    """``SFTTrainer`` whose dataset rows carry their flag."""

    def __init__(self, *, routing: Routing, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.routing = routing
        self.data_collator = functools.partial(self._collate, self.data_collator)

    @staticmethod
    def _collate(collate: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
        flags = [row[_FLAG] for row in rows if _FLAG in row]
        batch = collate([{k: v for k, v in row.items() if k != _FLAG} for row in rows])
        if flags:
            batch[_FLAG] = torch.tensor(flags)
        return batch

    def _loss_of(self, model: Any, inputs: Any, rows: Any, num_items: Any) -> Any:
        part = _take_rows(inputs, rows)
        loss = self.compute_loss(model, dict(part), num_items_in_batch=num_items)
        if self.model_accepts_loss_kwargs and num_items is not None:
            return loss
        kept, whole = ((held["labels"][:, 1:] != -100).sum() for held in (part, inputs))
        return loss * kept / whole.clamp(min=1) / self.current_gradient_accumulation_steps


class GraftGRPOTrainer(ActuatorGRPOTrainer, _RoutedTrainer):
    """GRPO that has the checker flag every completion it samples."""

    leaves_out_zero_rows = False
    _learning: Any = None

    def __init__(self, *, routing: Routing, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.routing = routing

    def _generate_and_score_completions(self, inputs: Any) -> dict[str, Any]:
        out = super()._generate_and_score_completions(inputs)
        if self.model.training:
            ids = out["completion_ids"]
            texts = self.processing_class.batch_decode(ids, skip_special_tokens=True)
            flags = _flags(self.routing.checker, texts, inputs)
            out[_FLAG] = torch.tensor(flags, device=ids.device)
        return out

    def training_step(self, *args: Any, **kwargs: Any) -> Any:
        self._entropy_control = {name: getattr(self, name) for name in _ENTROPY_CONTROL}
        return super().training_step(*args, **kwargs)

    def _get_per_token_logps_and_entropies(self, *args: Any, **kwargs: Any) -> Any:
        out = super()._get_per_token_logps_and_entropies(*args, **kwargs)
        if self._learning is None:
            return out
        rows = self._learning.float()
        shares = (rows.unsqueeze(1), rows.unsqueeze(1), rows.mean())
        return tuple(
            x if x is None else x.detach() + share * (x - x.detach())
            for x, share in zip(out, shares, strict=True)
        )

    def _loss_of(self, model: Any, inputs: Any, rows: Any, num_items: Any) -> Any:
        if self._entropy_bonus_enabled or self.top_entropy_quantile != 1.0 or self.aux_loss_enabled:
            # These are taken over the whole batch, so TRL gets all of it and only ``rows`` learn.
            # Its entropy controller moves once a step: every pass starts it from the same state.
            vars(self).update(self._entropy_control)
            self._learning = rows
            try:
                loss = self._compute_loss(model, inputs)
            finally:
                self._learning = None
            return loss - loss.detach() * (1 - rows.float().mean())
        whole = active_mask(inputs)
        part = _take_rows(inputs, rows)
        share = rows.float().mean()
        if self.loss_type in ("dapo", "cispo", "vespo"):  # these divide by the whole batch already
            share = 1.0
        elif self.loss_type == "bnpo":
            share = active_mask(part).sum() / whole.sum().clamp(min=1)
        return self._compute_loss(model, part) * share


def route(
    recipe: Any, model: Any, tokenizer: Any, rows: Any, args: Any
) -> tuple[type, Any, Routing]:
    """The routing trainer for this run, its rows (SFT's carry their flag) and its routing."""
    routing = prepare(recipe, model, tokenizer, args)
    if recipe.transform.kind == "grpo":
        return GraftGRPOTrainer, rows, routing
    held = list(rows)
    texts = [
        completion_text(row.get("messages") or row.get("completion") or row.get("text"))
        for row in held
    ]
    args.remove_unused_columns = False
    flags = _flags(routing.checker, texts, held)
    return GraftSFTTrainer, rows.add_column(_FLAG, flags), routing
