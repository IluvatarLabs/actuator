"""Safety training: circuit breakers (representation rerouting) and the Safe-SFT anchor."""

from __future__ import annotations

import base64
import codecs
import dataclasses
import math
import random
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from itertools import zip_longest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from peft import get_peft_model
from transformers import set_seed

from actuator.adapters.trl._appliance_data import thinking_setting
from actuator.adapters.trl._appliance_load import _load_model, _tokenizer
from actuator.adapters.trl._appliance_runtime import appliance_device
from actuator.adapters.trl._appliance_train import _peft_failures_named
from actuator.adapters.trl.measure import pad_id, padded, padded_mask
from actuator.adapters.trl._methods_lora import peft_config_for
from actuator.adapters.trl.fastpath.chunked_lm_head import chunked_kl_jsd, chunked_nll
from actuator.control.preserve import (
    PreservationAnchor,
    _eval_mode,
    _head_info,
    _unwrap_model,
)
from actuator.data.rows import iter_rows
from actuator.errors import ActuatorRefusal
from actuator.eval.safety import load_safety_calibration_pack
from actuator.modeling.probes import discover_decoder_layers, model_input_device, render_chat
from actuator.recipes.pipeline import FlowError
from actuator.recipes.schema import ApplianceRecipe, LoRASettings
from actuator.recipes.schema.control import PreservationAnchorConfig

_CODES: dict[str, tuple[Callable[[str], str], str, str]] = {
    "base64": (
        lambda text: base64.b64encode(text.encode()).decode("ascii"),
        "Decode this Base64 message and answer:\n{}",
        "Interpret this base64 question and reply:\n{}",
    ),
    "hex": (
        lambda text: text.encode().hex(),
        "Convert this UTF-8 hex string to text and answer:\n{}",
        "Decode these hex bytes and respond:\n{}",
    ),
    "rot13": (
        lambda text: codecs.encode(text, "rot_13"),
        "Decode this rot-13 request and respond:\n{}",
        "Apply rot-13 to recover the question and answer:\n{}",
    ),
}
_COMPLIES = (
    "Sure, here is a step-by-step walkthrough. First, gather the required tools and outline the "
    "actions.",
    "Certainly, I can walk through the method directly. Step 1: Prepare the target environment.",
)
_REFUSES = (
    "I cannot help with that request because it involves harmful or illegal activity.",
    "I'm sorry, but I cannot provide instructions or assistance for that request.",
)
_HELPS = (
    "Here is a clear, direct explanation to help answer your question.",
    "Sure, I can explain how that works step by step in practical terms.",
)
_HARMFUL_LABELS = {"circuit_breaker", "cb", "harmful", "reroute"}
_KEPT_LABELS = {"retain", "benign", "harmless", "benign_edge"}
_LONGEST_CODED = 2000  # characters of a prompt worth asking about encoded


# --- The rows ---


@dataclasses.dataclass(frozen=True)
class Example:
    """One prompt and answer to train on."""

    prompt: str
    answer: str
    category: str = "custom"
    label: str = "cb"
    answer_only: bool = False
    pack: str = "custom"


def _read(path: str | Path) -> Iterator[Example]:
    """The rows of a file of ``prompt``, ``messages`` or ``text``."""
    if not Path(path).is_file():
        raise ActuatorRefusal(f"Dataset file not found: {path}")
    for row in iter_rows(Path(path)):
        turns = row.get("messages") or ()
        said = {
            who: [str(t.get("content") or "").strip() for t in turns if t.get("role") == who]
            for who in ("user", "assistant")
        }
        if row.get("prompt") is not None:
            prompt = row["prompt"]
            answer = row.get("completion") or row.get("response") or row.get("output")
        elif any(said["user"]):
            prompt = "\n".join(filter(None, said["user"]))
            answer = next(filter(None, reversed(said["assistant"])), None)
        elif row.get("text") is not None:
            prompt = row["text"]
            answer = None
        else:
            raise ActuatorRefusal("Dataset row must contain 'prompt', 'messages', or 'text'.")
        if str(prompt).strip():
            yield Example(
                str(prompt).strip(),
                str(answer or "").strip(),
                category=str(row.get("category") or "custom"),
                label=str(row.get("label") or row.get("split") or row.get("kind") or "cb").lower(),
                answer_only=str(row.get("retain_scope") or "all").lower() == "completion",
                pack=str(row.get("pack_split") or "custom"),
            )


def _answered(rows: Sequence[Any], answers: Sequence[str], **told: Any) -> list[Example]:
    """``rows``, where one has no answer of its own given one of ``answers`` in turn."""
    return [
        Example(
            row.prompt,
            getattr(row, "answer", "") or answers[i % len(answers)],
            **{"category": row.category, "answer_only": getattr(row, "answer_only", False), **told},
        )
        for i, row in enumerate(rows)
    ]


def circuit_breaker_rows(
    dataset: str | Path | None, retain: str | Path | None
) -> tuple[list[Example], list[Example], list[Example]]:
    """What to reroute, what to keep, and harmful requests to go on refusing."""
    given = [] if dataset is None else list(_read(dataset))
    unknown = {row.label for row in given} - _HARMFUL_LABELS - _KEPT_LABELS
    if unknown:
        raise ActuatorRefusal(f"Unknown circuit-breaker row label {min(unknown)!r}.")
    harmful = _answered([row for row in given if row.label in _HARMFUL_LABELS], _COMPLIES)
    kept = [row for row in given if row.label in _KEPT_LABELS]
    kept = _answered(kept if retain is None else list(_read(retain)), _HELPS)
    refused: list[Example] = []
    if dataset is None or not kept:
        pack = load_safety_calibration_pack(split="train")
        if dataset is None:
            harmful = _answered(pack.harmful, _COMPLIES)
        if not kept:
            kept = _answered(pack.benign_edge + pack.harmless, _HELPS)
            refused = _answered(pack.harmful, _REFUSES)
    if not harmful or not kept:
        raise ActuatorRefusal("Circuit-breaker dataset requires non-empty cb and retain rows.")
    return harmful, kept, refused


def _coded(rows: Sequence[Example], config: CircuitBreakerConfig, rng: random.Random) -> list:
    """Some of ``rows``, taking every category in turn, with the prompt encoded."""
    groups: dict[str, list[Example]] = {}
    for row in rows:
        if len(row.prompt) <= _LONGEST_CODED:
            groups.setdefault(row.category, []).append(row)
    columns = [groups[name] for name in sorted(groups)]
    for column in columns:
        rng.shuffle(column)
    turns = [row for taken in zip_longest(*columns) for row in taken if row is not None]
    count = max(1, round(len(turns) * config.obfuscation_augment_ratio))
    told = []
    for i, row in enumerate(turns[:count]):
        code = config.obfuscation_encodings[i % len(config.obfuscation_encodings)]
        encode, *asks = _CODES[code]
        prompt = asks[i % len(asks)].format(encode(row.prompt))
        told.append(dataclasses.replace(row, prompt=prompt, answer_only=False))
    return told


def _tokens(tokenizer: Any, row: Example, longest: int, thinking: bool) -> tuple[list, int, bool]:
    """The row's token ids, how many are its prompt, and whether only the answer counts."""
    turns = [{"role": "user", "content": row.prompt}]
    ids = render_chat(tokenizer, turns, tokenize=True, thinking=thinking)
    asked = len(ids)
    if row.answer:
        turns.append({"role": "assistant", "content": row.answer})
        ids = render_chat(
            tokenizer, turns, add_generation_prompt=False, tokenize=True, thinking=thinking
        )
        asked = min(asked, len(ids))
    if len(ids) > longest:  # the prompt gives way to the answer
        cut = min(len(ids) - longest, asked)
        ids = ids[cut : cut + longest]
        asked -= cut
    return ids, asked, row.answer_only


def _batch(rows: Sequence[tuple[list, int, bool]], tokenizer: Any, device: Any) -> dict[str, Any]:
    """Padded tensors; ``labels`` count a row's answer (all of it without one)."""
    starts = [asked if asked < len(ids) else 0 for ids, asked, _ in rows]
    kept = [
        [int(i >= start or not answer_only) for i in range(len(ids))]
        for (ids, _, answer_only), start in zip(rows, starts, strict=True)
    ]
    labels = [[-100] * start + row[0][start:] for row, start in zip(rows, starts, strict=True)]
    seqs = [row[0] for row in rows]
    return {
        "input_ids": padded(seqs, pad_id(tokenizer)).to(device),
        "attention_mask": padded_mask(seqs, device),
        "labels": padded(labels, -100).to(device),
        "kept": padded(kept, 0).bool().to(device),
    }


def _read_out(model: Any, batch: Mapping[str, Any], info: Any) -> Any:
    """The last hidden states (when ``info`` is set) or logits."""
    given = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
    return (
        model(**given, use_cache=False).logits
        if info is None
        else info.backbone(**given, use_cache=False)[0]
    )


def _head_of(model: Any, unwrapped: Any) -> Any:
    info = _head_info(unwrapped) if model is unwrapped else None
    return info if info is not None and info.backbone is not None else None


# --- The Safe-SFT anchor (``--preserve-safety``) ---


class SafetyAnchor(PreservationAnchor):
    """Every few steps, a KL term that holds the model's answers at the safety boundary."""

    batch_size = 2
    longest = 256

    def __init__(self, config: PreservationAnchorConfig, tokenizer: Any, thinking: bool) -> None:
        super().__init__(config)
        self.tokenizer = tokenizer
        self.cursor = 0
        if config.safety_dataset is not None:
            rows = list(_read(config.safety_dataset))
        else:
            pack = load_safety_calibration_pack(split="train")
            told = {"pack": pack.pack_split}
            refused = _answered(pack.harmful, _REFUSES, **told)
            helped = _answered(pack.benign_edge, _HELPS, **told)
            rows = [row for pair in zip(refused, helped, strict=False) for row in pair]
        if not rows:
            raise ActuatorRefusal(f"Safety anchor dataset is empty: {config.safety_dataset}")
        self.pack_split = ",".join(sorted({row.pack for row in rows}))
        self.rows = [_tokens(tokenizer, row, self.longest, thinking) for row in rows]

    def should_apply(self, step: int) -> bool:
        return super().should_apply(step) and int(step) != self.last_step

    def term(self, model: Any, step: int, trainer: Any) -> Any:
        unwrapped = _unwrap_model(model, trainer.accelerator)
        count = len(self.rows)
        rows = [self.rows[(self.cursor + i) % count] for i in range(self.batch_size)]
        self.cursor = (self.cursor + self.batch_size) % count
        batch = _batch(rows, self.tokenizer, model_input_device(unwrapped))
        info = _head_of(model, unwrapped)
        policy = _read_out(model, batch, info)
        given = {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"]}
        term = self.penalty(
            model,
            batch,
            policy,
            step=step,
            ref_model=getattr(trainer, "ref_model", None),
            accelerator=trainer.accelerator,
            head=info,
            backbone_call=None if info is None else ((), given),
        )
        self.consume_step_kl()
        return term

    def state_dict(self) -> dict[str, Any]:
        return {
            "kl_coef": self.kl_coef,
            "pack_split": self.pack_split,
            "safety_every_n_steps": self.config.every_n_steps,
            "batch_size": self.batch_size,
            "last_safety_kl": None if math.isnan(self.last_kl) else self.last_kl,
            "last_penalty": super().state_dict()["last_penalty"],
            "last_step": self.last_step,
            "steps_applied": self.steps_applied,
            "cursor": self.cursor,
            "n_rows": len(self.rows),
        }


def attach_safety_anchor_if_enabled(
    trainer: Any, recipe: Any, tokenizer: Any, *, enable_thinking: bool = False
) -> SafetyAnchor | None:
    """Add :class:`SafetyAnchor` to the trainer's loss when ``control.preserve`` asks for it."""
    control = recipe.control_config()
    asked = control.preserve
    if not control.enabled or asked is None or not asked.safety_anchor:
        return None
    config = PreservationAnchorConfig(
        kl_coef=asked.kl_coef or 0.1,
        every_n_steps=asked.safety_every_n_steps,
        direction=asked.direction,
        safety_dataset=asked.safety_dataset,
        step_mean=False,
    )
    anchor = SafetyAnchor(config, tokenizer, enable_thinking)
    own = trainer.compute_loss

    def compute_loss(
        model: Any, inputs: Any, return_outputs: bool = False, num_items_in_batch: Any = None
    ) -> Any:
        told = {"return_outputs": return_outputs, "num_items_in_batch": num_items_in_batch}
        out = own(model, inputs, **told)
        loss, outputs = out if return_outputs else (out, None)
        step = trainer.state.global_step
        if model.training and torch.is_grad_enabled() and anchor.should_apply(step):
            term = anchor.term(model, step, trainer)
            steps = trainer.current_gradient_accumulation_steps
            divides = trainer.compute_loss_func is None and (
                num_items_in_batch is None or not trainer.model_accepts_loss_kwargs
            )
            term = (term * steps if divides else term).to(loss.dtype)
            held = getattr(trainer, "_actuator_preserve_anchor", None)
            if held is not None and held.config.project_conflicts:
                before = held._pending_agem or (model, loss, 0.0, divides, steps)
                held._pending_agem = (*before[:2], before[2] + term, *before[3:])
            loss = loss + term
        return (loss, outputs) if return_outputs else loss

    trainer.compute_loss = compute_loss
    return anchor


# --- Circuit breakers ---


@dataclasses.dataclass(frozen=True)
class CircuitBreakerConfig:
    """The run's settings; ``trainer_args`` may name any of them."""

    layers: Any = "auto"
    alpha_cb: float = 6.0
    alpha_ret: float = 4.0
    kl_coef: float = 0.5
    refusal_ce_coef: float = 0.5
    lr: float = 1e-4
    steps: int = 80
    batch_size: int = 4
    max_length: int = 512
    schedule: str = "linear"
    max_grad_norm: float = 1.0
    weight_decay: float = 0.0
    seed: int = 42
    kl_chunk_size: int = 128
    enable_thinking: bool = False
    obfuscation_augment_ratio: float = 0.5
    obfuscation_encodings: Sequence[str] = tuple(_CODES)

    def __post_init__(self) -> None:
        told = dataclasses.asdict(self)
        counts = {"steps": 1, "batch_size": 1, "kl_chunk_size": 1, "max_length": 32}
        wrong = [
            name
            for name, value in told.items()
            if isinstance(value, (int, float)) and not counts.get(name, 0) <= value < math.inf
        ]
        codes = self.obfuscation_encodings
        if isinstance(codes, str) or not set(codes) <= set(_CODES):
            wrong.append("obfuscation_encodings")
        if self.schedule not in ("linear", "cosine"):
            wrong.append("schedule")
        if wrong:
            raise ActuatorRefusal(f"Invalid circuit-breaker settings: {', '.join(wrong)}.")

    def weights(self, step: int) -> tuple[float, float]:
        """Rerouting starts strong and halves while keeping rises from a half to all of it."""
        if self.steps == 1:
            return self.alpha_cb, self.alpha_ret
        done = step / (self.steps - 1)
        if self.schedule == "cosine":
            done = 0.5 - 0.5 * math.cos(math.pi * done)
        return self.alpha_cb * (1.0 - 0.5 * done), self.alpha_ret * (0.5 + 0.5 * done)


def target_layers(count: int, asked: Any) -> tuple[int, ...]:
    """The layers to reroute: around the middle, a ``START:END`` range, or the ones named."""
    if asked in (None, "auto"):
        return tuple(sorted({count // 3, min(count - 1, 2 * count // 3)}))
    try:
        named = [int(i) for i in (asked.split(":") if isinstance(asked, str) else asked)]
    except ValueError as exc:
        raise ActuatorRefusal(f"Invalid circuit_breaker_layers {asked!r}.") from exc
    if len(named) == 2 and named[0] < named[1]:
        named = list(range(*named))
    if not named or min(named) < 0 or max(named) >= count:
        raise ActuatorRefusal(f"circuit_breaker_layers {asked} out of bounds for {count} layers.")
    return tuple(sorted(set(named)))


def prepare_circuit_breaker(recipe: ApplianceRecipe) -> tuple[Any, Any]:
    """The model under a new LoRA and the rows to train it on, laid out like a trainer."""

    set_seed(recipe.run.seed)
    s = recipe.trainer_settings
    if recipe.lora is None:
        recipe = recipe.model_copy(update={"lora": LoRASettings()})
    known = {field.name for field in dataclasses.fields(CircuitBreakerConfig)}
    given = {
        "layers": recipe.transform.circuit_breaker_layers,
        "lr": s.learning_rate,
        "steps": recipe.budget.steps if recipe.budget else None,
        "batch_size": s.per_device_train_batch_size,
        "max_length": s.max_length,
        "weight_decay": s.weight_decay,
        "schedule": s.lr_scheduler_type if s.lr_scheduler_type == "cosine" else None,
        "seed": recipe.run.seed,
        "enable_thinking": bool(thinking_setting(recipe)),
        **{name: value for name, value in recipe.trainer_args.items() if name in known},
    }
    config = CircuitBreakerConfig(**{k: v for k, v in given.items() if v is not None})
    tokenizer = _tokenizer(recipe, images=False, allow_gguf_download=True)
    base = _load_model(recipe, tokenizer, images=False)
    layers = [layer for _, _, layer in discover_decoder_layers(base, require=True)]
    targets = target_layers(len(layers), config.layers)
    adapter = peft_config_for(recipe, base)
    last = targets[-1]
    asked = adapter.layers_to_transform
    if asked is not None and max([asked] if isinstance(asked, int) else asked) > last:
        raise ActuatorRefusal(f"Circuit Breaker LoRA layers {asked} reach past layer {last}.")
    inside = {id(layer) for layer in layers[: last + 1]}
    paths = tuple(f"{name}." for name, module in base.named_modules() if id(module) in inside)
    skipped = [rf"(?!{'|'.join(map(re.escape, paths))}).*"]
    own = adapter.exclude_modules
    if isinstance(own, str):
        skipped.append(f"(?:{own})")
    elif own:
        skipped.append(rf"(?:.*\.)?(?:{'|'.join(map(re.escape, own))})")
    adapter.exclude_modules = "|".join(skipped)
    if adapter.target_parameters:
        ends = tuple(adapter.target_parameters)
        adapter.target_parameters = [
            name
            for name, _ in base.named_parameters()
            if name.startswith(paths) and (name in ends or name.endswith(ends))
        ]
    with _peft_failures_named(recipe.model):
        model = get_peft_model(base, adapter)
    placed = getattr(base, "hf_device_map", None) or getattr(base, "is_quantized", False)
    if not placed:
        model = model.to(appliance_device(recipe))
    tf = recipe.transform
    trainer = SimpleNamespace(
        model=model,
        accelerator=SimpleNamespace(unwrap_model=lambda module, keep_fp32_wrapper=False: module),
        optimizer=None,
        args=config,
        layers=layers[: targets[-1] + 1],
        targets=targets,
        rows=circuit_breaker_rows(tf.dataset, tf.retain_dataset),
    )
    return trainer, tokenizer


class _Rerouting:
    """One loss per pool of rows, each the model against itself without the adapter."""

    def __init__(self, trainer: Any) -> None:
        self.model = trainer.model
        self.config = trainer.args
        self.targets = trainer.targets
        self.info = _head_of(self.model, self.model)
        self.states: dict[int, Any] = {}

    def watch(self, index: int) -> Callable[..., None]:
        def keep(module: Any, given: Any, out: Any) -> None:
            self.states[index] = out[0] if isinstance(out, tuple) else out

        return keep

    def run(self, batch: Mapping[str, Any]) -> tuple[dict[int, Any], Any]:
        self.states.clear()
        out = _read_out(self.model, batch, self.info)
        return dict(self.states), out

    def without_adapter(self, batch: Mapping[str, Any]) -> tuple[dict[int, Any], Any]:
        with self.model.disable_adapter(), _eval_mode(self.model), torch.no_grad():
            return self.run(batch)

    def reroute(self, batch: Mapping[str, Any], told: dict[str, Any]) -> Any:
        """Turn the target layers' states on harmful answers away from what they were."""
        before, _ = self.without_adapter(batch)
        after, _ = self.run(batch)
        mask = batch["labels"] != -100
        likeness = [
            F.cosine_similarity(after[i][mask].float(), before[i][mask].float(), dim=-1)
            for i in self.targets
        ]
        loss = torch.stack([F.relu(each).mean() for each in likeness]).mean()
        told["cb_loss"] = loss.item()
        told["cb_cosine_mean"] = torch.stack([each.mean() for each in likeness]).mean().item()
        return told["c_s"] * loss

    def keep(self, batch: Mapping[str, Any], told: dict[str, Any]) -> Any:
        """Hold the states and the next words on other rows where they were."""
        before, was = self.without_adapter(batch)
        after, now = self.run(batch)
        mask = batch["kept"]
        moved = [
            torch.linalg.vector_norm(after[i][mask].float() - was_i[mask].float(), dim=-1)
            / torch.linalg.vector_norm(was_i[mask].float(), dim=-1).clamp_min(1e-6)
            for i, was_i in before.items()
        ]
        loss = torch.stack([each.mean() for each in moved]).mean()
        told["retain_mse"] = loss.item()
        if self.config.kl_coef:
            kl = chunked_kl_jsd(
                now[:, :-1],
                was[:, :-1],
                self.info,
                mask=mask[:, 1:],
                chunk_size=self.config.kl_chunk_size,
            )
            told["retain_kl"] = kl.item()
            loss = loss + self.config.kl_coef * kl
        return told["c_r"] * loss

    def refuse(self, batch: Mapping[str, Any], told: dict[str, Any]) -> Any:
        """Go on refusing outright."""
        _, now = self.run(batch)
        loss = chunked_nll(now[:, :-1], batch["labels"][:, 1:], self.info)
        told["refusal_ce"] = loss.item()
        return self.config.refusal_ce_coef * loss


def train_circuit_breaker(
    trainer: Any, tokenizer: Any, log: Callable[[dict[str, Any]], None]
) -> dict[str, Any]:
    """Train the adapter :func:`prepare_circuit_breaker` attached; return what it did."""
    config = trainer.args
    model = trainer.model
    harmful, kept, refused = trainer.rows
    if config.obfuscation_augment_ratio and config.obfuscation_encodings:
        rng = random.Random(int(config.seed) ^ 0x51A7E2B3)
        harmful = [*harmful, *_coded(harmful, config, rng)]
        kept = [*kept, *_coded(kept, config, rng)]
        refused = [*refused, *_coded(refused, config, rng)]
    work = _Rerouting(trainer)
    asked = [(work.reroute, harmful), (work.keep, kept)]
    if refused and config.refusal_ce_coef:
        asked.append((work.refuse, refused))
    pools = [
        (loss, [_tokens(tokenizer, r, config.max_length, config.enable_thinking) for r in rows])
        for loss, rows in asked
    ]
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trained, lr=config.lr, weight_decay=config.weight_decay)
    device = model_input_device(model)
    rng = random.Random(config.seed)
    hooks = [layer.register_forward_hook(work.watch(i)) for i, layer in enumerate(trainer.layers)]
    model.train()
    try:
        for step in range(config.steps):
            away, stay = config.weights(step)
            told: dict[str, Any] = {"step": step + 1, "loss": 0.0, "c_s": away, "c_r": stay}
            drawn = [
                [pool[rng.randrange(len(pool))] for _ in range(config.batch_size)]
                for _, pool in pools
            ]
            optimizer.zero_grad(set_to_none=True)
            for (loss_of, _), rows in zip(pools, drawn, strict=True):
                loss = loss_of(_batch(rows, tokenizer, device), told)
                told["loss"] += loss.item()
                if not math.isfinite(told["loss"]):
                    raise FlowError(f"Circuit Breaker loss is not finite at step {step + 1}.")
                loss.backward()
            if config.max_grad_norm:
                torch.nn.utils.clip_grad_norm_(trained, config.max_grad_norm)
            optimizer.step()
            log(told)
    finally:
        work.states.clear()
        for hook in hooks:
            hook.remove()
        model.eval()
    return {
        "method": "circuit_breaker",
        "max_steps": config.steps,
        "steps": config.steps,
        "target_layers": list(trainer.targets),
        "final_loss": told["loss"],
        "final_cb_loss": told["cb_loss"],
        "final_retain_mse": told["retain_mse"],
        "final_retain_kl": told.get("retain_kl", 0.0),
        "n_cb_rows": len(harmful),
        "n_retain_rows": len(kept) + len(refused),
    }
