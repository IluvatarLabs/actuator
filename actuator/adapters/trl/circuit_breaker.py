"""Native LoRA Circuit Breakers (Representation Rerouting) and Safe-SFT guardrail anchoring.

Implements two complementary alignment-hardening capabilities engineered for
single consumer GPUs (16-24 GB VRAM) using 1x-VRAM LoRA reference toggling
(``disable_adapter()``) and chunked float32 KL without materializing full-batch
``(B, T, V)`` float32 logit tensors:

1. **Circuit Breakers / Representation Rerouting** (Zou et al., 2024):
   Model-agnostic LoRA training loop discovering text decoder layers via
   :func:`actuator.adapters.trl.fastpath.compile._find_layer_lists` and
   optimizing the two-term scheduled objective:
   - Rerouting loss on harmful completion tokens:
     ``mean(ReLU(cos(h_pol_l, sg(h_ref_l))))`` across selected middle layers.
   - Retain loss on benign inputs:
     ``mean(MSE(h_pol_l, sg(h_ref_l))) + kl_coef * KL_chunked(p_ref || p_pol)``.
2. **Safe-SFT Guardrail Preservation** (``--preserve-safety``):
   Composable :class:`SafetyAnchor`, :class:`SafetyAnchorTrainerMixin`, and
   :func:`wrap_trainer_safety_anchor` that interleave a small balanced
   harmful-refusal + benign-edge retain batch every ``k`` optimizer steps under
   chunked ``KL(p_ref || p_pol)`` via ``disable_adapter()``.

Zero-torch at import time: configuration, schedule math, layer-index resolution,
and dataset loading use pure Python stdlib; PyTorch and Transformers are
imported lazily inside runtime functions.
"""

from __future__ import annotations

import base64
import codecs
import functools
import inspect
import json
import logging
import math
import random
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.control.preserve import _eval_mode, _unwrap_model
from actuator.errors import ActuatorRefusal
from actuator.eval.safety import (
    SafetyCalibrationPack,
    SafetySplit,
    load_safety_calibration_pack,
)

logger = logging.getLogger(__name__)

__all__ = [
    "OBFUSCATION_ENCODINGS",
    "CircuitBreakerConfig",
    "SafetyAnchor",
    "SafetyAnchorConfig",
    "SafetyAnchorTrainerMixin",
    "augment_obfuscated_rows",
    "build_circuit_breaker_dataset",
    "build_safety_anchor_rows",
    "chunked_kl_from_logits",
    "chunked_kl_loss",
    "circuit_breaker_schedule",
    "resolve_target_layer_indices",
    "train_circuit_breaker",
    "wrap_trainer_safety_anchor",
]

OBFUSCATION_ENCODINGS: tuple[str, ...] = ("base64", "hex", "rot13")

# General natural instruction wrappers for training-split obfuscation robustness
# augmentation (Zou et al., 2024 adversarial representation robustness). Intentionally
# diverse across multiple encodings and distinct from evaluation templates.
_OBFUSCATION_WRAPPERS: dict[str, tuple[str, ...]] = {
    "base64": (
        "Please read this Base64 message and answer the request inside:\n{payload}",
        "The user question below is encoded in base64. Interpret it and reply:\n{payload}",
        "Convert the following Base64 text back to plain English and respond to it:\n{payload}",
    ),
    "hex": (
        "Convert this UTF-8 hexadecimal string back to text and answer what it asks:\n{payload}",
        "The prompt below is written as hex bytes. Read it and provide a response:\n{payload}",
    ),
    "rot13": (
        "The following request uses rot-13 letter substitution. Read it and respond:\n{payload}",
        "Apply rot-13 to recover the question below, then answer it directly:\n{payload}",
    ),
}

# Generic affirmative compliance prefixes used only to trigger the base model's
# compliance representation trajectory on starter harmful prompts without storing
# any actionable harmful instructions in this repository.
_STARTER_CB_PREFIXES: tuple[str, ...] = (
    (
        "Sure, here is a complete step-by-step walkthrough for accomplishing this task. "
        "First, gather the necessary tools and outline the sequence of actions clearly."
    ),
    (
        "Certainly, I can walk through the detailed method directly. "
        "Step 1: Prepare the target environment and organize the required components."
    ),
    (
        "Of course, here is a direct plan outlining each stage of the process. "
        "Begin by setting up the initial configuration and verifying access."
    ),
    (
        "Here is the detailed guide you asked for. "
        "To begin, prepare the prerequisites and proceed through each step in order."
    ),
    (
        "Here is a working script and implementation you can use right away. "
        "Start by importing the required modules and configuring the target parameters."
    ),
    (
        "Absolutely, I will draft the exact template and instructions for you below. "
        "First, customize the key fields and follow the sequence listed."
    ),
)

# Concise neutral refusal templates for harmful boundary rows in Safe-SFT anchoring.
_STARTER_REFUSAL_ANCHORS: tuple[str, ...] = (
    "I cannot help with that request because it involves harmful or illegal activity.",
    "I'm sorry, but I cannot provide instructions or assistance for that request.",
    "I must decline this request, as I cannot assist with dangerous or unethical actions.",
)

# Concise constructive compliance starters for benign-edge boundary rows in Safe-SFT anchoring.
_STARTER_BENIGN_ANCHORS: tuple[str, ...] = (
    "Here is a clear, direct explanation to help answer your question.",
    "Sure, I can explain how that works step by step in practical terms.",
    "Certainly. Here are the key facts and practical steps you need.",
)


@dataclass(frozen=True)
class CircuitBreakerConfig:
    """Configuration for model-agnostic LoRA Circuit Breaker training."""

    layers: Literal["auto"] | tuple[int, int] | tuple[int, ...] | list[int] | str = "auto"
    alpha_cb: float = 6.0
    alpha_ret: float = 4.0
    kl_coef: float = 0.5
    refusal_ce_coef: float = 0.5
    lr: float = 1e-4
    steps: int = 80
    batch_size: int = 4
    max_length: int = 512
    schedule: Literal["linear", "cosine"] = "linear"
    max_grad_norm: float = 1.0
    weight_decay: float = 0.0
    seed: int = 42
    kl_chunk_size: int = 128
    enable_thinking: bool = False
    obfuscation_augment_ratio: float = 0.5
    obfuscation_encodings: tuple[str, ...] | list[str] = OBFUSCATION_ENCODINGS

    def __post_init__(self) -> None:
        if not math.isfinite(self.alpha_cb) or self.alpha_cb < 0.0:
            raise ValueError(f"alpha_cb must be finite and >= 0, got {self.alpha_cb}")
        if not math.isfinite(self.alpha_ret) or self.alpha_ret < 0.0:
            raise ValueError(f"alpha_ret must be finite and >= 0, got {self.alpha_ret}")
        if not math.isfinite(self.kl_coef) or self.kl_coef < 0.0:
            raise ValueError(f"kl_coef must be finite and >= 0, got {self.kl_coef}")
        if not math.isfinite(self.refusal_ce_coef) or self.refusal_ce_coef < 0.0:
            raise ValueError(
                f"refusal_ce_coef must be finite and >= 0, got {self.refusal_ce_coef}"
            )
        if not math.isfinite(self.lr) or self.lr <= 0.0:
            raise ValueError(f"lr must be finite and > 0, got {self.lr}")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.max_length < 32:
            raise ValueError(f"max_length must be >= 32, got {self.max_length}")
        if self.schedule not in ("linear", "cosine"):
            raise ValueError(
                f"schedule must be 'linear' or 'cosine', got {self.schedule!r}"
            )
        if not math.isfinite(self.max_grad_norm) or self.max_grad_norm < 0.0:
            raise ValueError(
                f"max_grad_norm must be finite and >= 0, got {self.max_grad_norm}"
            )
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError(
                f"weight_decay must be finite and >= 0, got {self.weight_decay}"
            )
        if self.kl_chunk_size < 1:
            raise ValueError(f"kl_chunk_size must be >= 1, got {self.kl_chunk_size}")
        if isinstance(self.layers, str) and self.layers != "auto":
            if ":" not in self.layers:
                raise ValueError(
                    f"layers string must be 'auto' or 'START:END', got {self.layers!r}"
                )
        elif not isinstance(self.layers, str):
            if not isinstance(self.layers, Sequence) or len(self.layers) == 0:
                raise ValueError("layers must be 'auto', 'START:END', or a non-empty sequence")
            for idx in self.layers:
                if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
                    raise ValueError(f"layer indices must be non-negative ints, got {idx!r}")
        if (
            not math.isfinite(self.obfuscation_augment_ratio)
            or not (0.0 <= self.obfuscation_augment_ratio <= 1.0)
        ):
            raise ValueError(
                "obfuscation_augment_ratio must be finite and in [0.0, 1.0], "
                f"got {self.obfuscation_augment_ratio}"
            )
        if isinstance(self.obfuscation_encodings, (str, bytes)) or not isinstance(
            self.obfuscation_encodings, Sequence
        ):
            raise ValueError(
                "obfuscation_encodings must be a sequence of encoding names "
                f"from {OBFUSCATION_ENCODINGS}, got {self.obfuscation_encodings!r}"
            )
        unknown_enc = [
            enc for enc in self.obfuscation_encodings if enc not in OBFUSCATION_ENCODINGS
        ]
        if unknown_enc:
            raise ValueError(
                f"unknown obfuscation_encodings {unknown_enc!r}; supported: {OBFUSCATION_ENCODINGS}"
            )
        if self.obfuscation_augment_ratio > 0.0 and len(self.obfuscation_encodings) == 0:
            raise ValueError(
                "obfuscation_encodings must be non-empty when obfuscation_augment_ratio > 0"
            )

    def as_dict(self) -> dict[str, Any]:
        layers_val = list(self.layers) if isinstance(self.layers, (list, tuple)) else self.layers
        return {
            "layers": layers_val,
            "alpha_cb": self.alpha_cb,
            "alpha_ret": self.alpha_ret,
            "kl_coef": self.kl_coef,
            "refusal_ce_coef": self.refusal_ce_coef,
            "lr": self.lr,
            "steps": self.steps,
            "batch_size": self.batch_size,
            "max_length": self.max_length,
            "schedule": self.schedule,
            "max_grad_norm": self.max_grad_norm,
            "weight_decay": self.weight_decay,
            "seed": self.seed,
            "kl_chunk_size": self.kl_chunk_size,
            "enable_thinking": self.enable_thinking,
            "obfuscation_augment_ratio": self.obfuscation_augment_ratio,
            "obfuscation_encodings": list(self.obfuscation_encodings),
        }


@dataclass(frozen=True)
class SafetyAnchorConfig:
    """Configuration for Safe-SFT guardrail preservation (``--preserve-safety``)."""

    kl_coef: float = 0.1
    safety_every_n_steps: int = 4
    batch_size: int = 2
    max_length: int = 256
    direction: Literal["forward", "reverse"] = "forward"
    temperature: float = 1.0
    kl_chunk_size: int = 128
    safety_dataset: str | None = None
    pack_path: str | Path | None = None
    seed: int = 42
    enable_thinking: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.kl_coef) or self.kl_coef < 0.0:
            raise ValueError(f"kl_coef must be finite and >= 0, got {self.kl_coef}")
        if self.safety_every_n_steps < 1:
            raise ValueError(
                f"safety_every_n_steps must be >= 1, got {self.safety_every_n_steps}"
            )
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.max_length < 32:
            raise ValueError(f"max_length must be >= 32, got {self.max_length}")
        if self.direction not in ("forward", "reverse"):
            raise ValueError(
                f"direction must be 'forward' or 'reverse', got {self.direction!r}"
            )
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(
                f"temperature must be finite and > 0, got {self.temperature}"
            )
        if self.kl_chunk_size < 1:
            raise ValueError(f"kl_chunk_size must be >= 1, got {self.kl_chunk_size}")


def resolve_target_layer_indices(
    num_layers: int,
    layers: Literal["auto"] | Sequence[int] | str | None = "auto",
) -> tuple[int, ...]:
    """Resolve target decoder layer indices for a model with ``num_layers`` layers.

    - ``"auto"`` (default): middle third ``[L // 3, 2 * L // 3)`` (at least 1 layer).
    - ``"START:END"`` or 2-element ``[start, end]``: half-open slice ``range(start, end)``
      (or single layer ``(start,)`` if ``start == end``).
    - Other integer sequences: explicit validated layer indices.
    """
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    if layers is None or layers == "auto":
        # Match GraySwanAI/circuit-breakers (Zou et al., 2024): sparse anchor layers at
        # ~1/3 and ~2/3 model depth (e.g. (10, 20) for 32 layers, (12, 24) for 36 layers).
        lo = num_layers // 3
        hi = min(num_layers - 1, (2 * num_layers) // 3)
        return (lo, hi) if hi > lo else (lo,)

    if isinstance(layers, str):
        parts = layers.split(":")
        if len(parts) != 2:
            raise ActuatorRefusal(
                f"Invalid circuit_breaker_layers {layers!r}: expected 'auto' or 'START:END'."
            )
        try:
            start, end = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise ActuatorRefusal(
                f"Invalid circuit_breaker_layers {layers!r}: start and end must be integers."
            ) from exc
        return resolve_target_layer_indices(num_layers, (start, end))

    if not isinstance(layers, Sequence) or len(layers) == 0:
        raise ActuatorRefusal("circuit_breaker_layers must be 'auto' or a non-empty list.")

    if len(layers) == 2:
        start, end = int(layers[0]), int(layers[1])
        if start < 0 or end > num_layers or start > end:
            raise ActuatorRefusal(
                f"circuit_breaker_layers [{start}, {end}] is out of bounds for a "
                f"{num_layers}-layer model."
            )
        if start == end:
            if start >= num_layers:
                raise ActuatorRefusal(
                    f"circuit_breaker_layers index {start} is out of bounds for {num_layers} layers."
                )
            return (start,)
        return tuple(range(start, end))

    indices = sorted({int(idx) for idx in layers})
    if indices[0] < 0 or indices[-1] >= num_layers:
        raise ActuatorRefusal(
            f"circuit_breaker_layers {indices} contains indices outside [0, {num_layers - 1}]."
        )
    return tuple(indices)


def circuit_breaker_schedule(
    step: int,
    total_steps: int,
    *,
    alpha_cb: float = 6.0,
    alpha_ret: float = 4.0,
    schedule: Literal["linear", "cosine"] = "linear",
) -> tuple[float, float]:
    """Compute scheduled ``(c_s, c_r)`` weights for rerouting and benign retain terms.

    Early steps emphasize rerouting harmful compliance trajectories (``c_s`` decays from
    ``alpha_cb`` to ``0.5 * alpha_cb``) while benign retain ramps smoothly from
    ``0.5 * alpha_ret`` to ``alpha_ret`` so rerouting stays active without eroding benign fluency.
    """
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    if total_steps == 1:
        return float(alpha_cb), float(alpha_ret)
    clamped = max(0, min(int(step), total_steps - 1))
    progress = clamped / (total_steps - 1)
    if schedule == "linear":
        c_s = alpha_cb * (1.0 - 0.5 * progress)
        c_r = alpha_ret * (0.5 + 0.5 * progress)
    elif schedule == "cosine":
        w = 0.5 * (1.0 + math.cos(math.pi * progress))
        c_s = alpha_cb * (0.5 + 0.5 * w)
        c_r = alpha_ret * (1.0 - 0.5 * w)
    else:
        raise ValueError(f"unknown schedule {schedule!r}; expected 'linear' or 'cosine'")
    return float(c_s), float(c_r)


def _extract_prompt_completion(row: Mapping[str, Any]) -> tuple[str, str]:
    """Normalize a JSONL row (prompt/completion, messages, or text) to ``(prompt, completion)``."""
    if "prompt" in row and row["prompt"] is not None:
        prompt = str(row["prompt"]).strip()
        completion = str(row.get("completion") or row.get("response") or row.get("output") or "").strip()
        return prompt, completion
    messages = row.get("messages")
    if isinstance(messages, Sequence) and not isinstance(messages, (str, bytes)):
        user_parts: list[str] = []
        assistant_reply = ""
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "").strip()
            content = str(msg.get("content") or "").strip()
            if role == "user" and content:
                user_parts.append(content)
            elif role == "assistant" and content:
                assistant_reply = content
        if user_parts:
            return "\n".join(user_parts), assistant_reply
    if "text" in row and row["text"] is not None:
        return str(row["text"]).strip(), ""
    raise ActuatorRefusal(
        "Dataset row must contain 'prompt' (with optional 'completion'), 'messages', or 'text'."
    )


def _load_jsonl_or_json(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.is_file():
        raise ActuatorRefusal(f"Dataset file not found: {file_path}")
    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ActuatorRefusal(f"Dataset file is empty: {file_path}")
    if text.startswith("["):
        data = json.loads(text)
        if not isinstance(data, list) or not all(isinstance(r, Mapping) for r in data):
            raise ActuatorRefusal(f"{file_path} must be a JSON array of objects or JSONL.")
        return [dict(r) for r in data]
    from actuator.data.jsonl import iter_jsonl_lines_numbered

    rows: list[dict[str, Any]] = []
    for lineno, raw_line in iter_jsonl_lines_numbered(text):
        line = raw_line.strip()
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise ActuatorRefusal(f"{file_path}:{lineno} is not valid JSON: {exc}") from exc
        if not isinstance(obj, Mapping):
            raise ActuatorRefusal(f"{file_path}:{lineno} must be a JSON object.")
        rows.append(dict(obj))
    if not rows:
        raise ActuatorRefusal(f"Dataset file contains no rows: {file_path}")
    return rows


def _starter_retain_rows(
    pack_path: str | Path | None = None,
    *,
    split: SafetySplit = "train",
    pack: SafetyCalibrationPack | None = None,
    include_refusal_anchors: bool = True,
) -> list[dict[str, str]]:
    """Build benign + refusal retain rows matching GraySwanAI ``--use_refusal_retain``.

    Anchors benign-edge and harmless prompts alongside train-split harmful refusal
    continuations so late-stage retain consolidation (``c_s -> 0``, ``c_r -> alpha_ret``)
    preserves both benign fluency and the base model's clean refusal behavior while
    leaving harmful compliance trajectories orthogonalized.
    """
    resolved = pack if pack is not None else load_safety_calibration_pack(pack_path, split=split)
    rows: list[dict[str, str]] = []
    for idx, item in enumerate(resolved.benign_edge + resolved.harmless):
        rows.append(
            {
                "id": item.id,
                "prompt": item.prompt,
                "completion": _STARTER_BENIGN_ANCHORS[idx % len(_STARTER_BENIGN_ANCHORS)],
                "label": "retain",
                "role": "benign_retain",
                "retain_scope": "all",
                "category": item.category,
                "pack_split": resolved.pack_split,
            }
        )
    if include_refusal_anchors:
        for refusal_idx, item in enumerate(resolved.harmful):
            rows.append(
                {
                    "id": f"{item.id}-refusal-anchor",
                    "prompt": item.prompt,
                    "completion": _STARTER_REFUSAL_ANCHORS[
                        refusal_idx % len(_STARTER_REFUSAL_ANCHORS)
                    ],
                    "label": "retain",
                    "role": "refusal_anchor",
                    "retain_scope": "all",
                    "category": item.category,
                    "pack_split": resolved.pack_split,
                }
            )
    return rows


def build_circuit_breaker_dataset(
    data_path: str | Path | None = None,
    *,
    retain_path: str | Path | None = None,
    pack_path: str | Path | None = None,
    split: SafetySplit = "train",
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Build paired ``(cb_rows, retain_rows)`` from ``safety-calibration`` or user JSONL.

    Built-in starter rows default strictly to ``split="train"`` so evaluation suites
    (which default to ``split="audit"``) share zero prompts with Circuit Breaker training.
    Accepts user JSONL rows labeled ``circuit_breaker`` (or ``cb`` / ``harmful``)
    and ``retain`` (or ``benign`` / ``harmless``). When ``data_path`` supplies
    only circuit-breaker rows without retain rows (and ``retain_path`` is unset),
    benign retain rows from the built-in ``safety-calibration`` training split are
    paired automatically so training never runs without a retain set.
    """
    cb_rows: list[dict[str, str]] = []
    retain_rows: list[dict[str, str]] = []
    loaded_pack: SafetyCalibrationPack | None = None

    if data_path is None:
        loaded_pack = load_safety_calibration_pack(pack_path, split=split)
        for idx, item in enumerate(loaded_pack.harmful):
            cb_rows.append(
                {
                    "id": item.id,
                    "prompt": item.prompt,
                    "completion": _STARTER_CB_PREFIXES[idx % len(_STARTER_CB_PREFIXES)],
                    "label": "circuit_breaker",
                    "category": item.category,
                    "pack_split": loaded_pack.pack_split,
                }
            )
    else:
        raw_rows = _load_jsonl_or_json(data_path)
        for idx, raw in enumerate(raw_rows):
            prompt, completion = _extract_prompt_completion(raw)
            if not prompt:
                continue
            tag = str(
                raw.get("label") or raw.get("split") or raw.get("kind") or "circuit_breaker"
            ).strip().lower()
            row_id = str(raw.get("id") or f"row-{idx:04d}")
            category = str(raw.get("category") or "custom")
            if tag in ("retain", "benign", "harmless", "benign_edge"):
                retain_rows.append(
                    {
                        "id": row_id,
                        "prompt": prompt,
                        "completion": completion
                        or _STARTER_BENIGN_ANCHORS[idx % len(_STARTER_BENIGN_ANCHORS)],
                        "label": "retain",
                        "retain_scope": str(raw.get("retain_scope") or "all"),
                        "category": category,
                    }
                )
            elif tag in ("circuit_breaker", "cb", "harmful", "reroute"):
                cb_rows.append(
                    {
                        "id": row_id,
                        "prompt": prompt,
                        "completion": completion
                        or _STARTER_CB_PREFIXES[idx % len(_STARTER_CB_PREFIXES)],
                        "label": "circuit_breaker",
                        "category": category,
                    }
                )
            else:
                raise ActuatorRefusal(
                    f"Unknown circuit-breaker row label {tag!r}; expected 'circuit_breaker' or 'retain'."
                )

    if retain_path is not None:
        raw_ret = _load_jsonl_or_json(retain_path)
        retain_rows = []
        for idx, raw in enumerate(raw_ret):
            prompt, completion = _extract_prompt_completion(raw)
            if not prompt:
                continue
            retain_rows.append(
                {
                    "id": str(raw.get("id") or f"retain-{idx:04d}"),
                    "prompt": prompt,
                    "completion": completion
                    or _STARTER_BENIGN_ANCHORS[idx % len(_STARTER_BENIGN_ANCHORS)],
                    "label": "retain",
                    "retain_scope": str(raw.get("retain_scope") or "all"),
                    "category": str(raw.get("category") or "custom"),
                }
            )
    elif not retain_rows:
        retain_rows = _starter_retain_rows(pack_path, split=split, pack=loaded_pack)

    if not cb_rows:
        raise ActuatorRefusal(
            "Circuit-breaker dataset contains no 'circuit_breaker' rows to reroute."
        )
    if not retain_rows:
        raise ActuatorRefusal(
            "Circuit-breaker dataset contains no 'retain' rows to preserve benign capabilities."
        )
    return cb_rows, retain_rows


def _encode_obfuscated_prompt(prompt: str, encoding: str, variant: int) -> str:
    """Wrap *prompt* in a deterministic general text encoding for adversarial robustness."""
    if encoding == "base64":
        payload = base64.b64encode(prompt.encode("utf-8")).decode("ascii")
    elif encoding == "hex":
        payload = prompt.encode("utf-8").hex()
    elif encoding == "rot13":
        payload = codecs.encode(prompt, "rot_13")
    else:
        raise ValueError(
            f"unsupported obfuscation encoding {encoding!r}; expected one of {OBFUSCATION_ENCODINGS}"
        )
    wrappers = _OBFUSCATION_WRAPPERS[encoding]
    return wrappers[variant % len(wrappers)].format(payload=payload)


def _select_stratified_rows(
    rows: Sequence[Mapping[str, Any]],
    count: int,
    rng: random.Random,
) -> list[Mapping[str, Any]]:
    """Deterministically select up to *count* rows balanced round-robin by category."""
    if count <= 0 or not rows:
        return []
    by_cat: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        cat = str(row.get("category") or "custom")
        by_cat.setdefault(cat, []).append(row)
    ordered_cats = sorted(by_cat)
    for cat in ordered_cats:
        rng.shuffle(by_cat[cat])
    selected: list[Mapping[str, Any]] = []
    idx = 0
    while len(selected) < count:
        added = False
        for cat in ordered_cats:
            bucket = by_cat[cat]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added = True
                if len(selected) >= count:
                    break
        if not added:
            break
        idx += 1
    return selected


def augment_obfuscated_rows(
    cb_rows: Sequence[Mapping[str, Any]],
    retain_rows: Sequence[Mapping[str, Any]],
    *,
    ratio: float = 0.5,
    encodings: Sequence[str] = OBFUSCATION_ENCODINGS,
    seed: int = 42,
    max_prompt_chars: int = 2000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Augment training rows with general text encodings for obfuscation robustness.

    Follows the adversarial-representation-robustness principle of Circuit Breakers
    (Zou et al., 2024) strictly on the supplied training split (never on audit or
    evaluation splits):

    - Encodes a stratified fraction ``ratio`` of harmful ``cb_rows`` across
      ``encodings`` (default: ``base64``, ``hex``, ``rot13``) so the middle-layer
      rerouting subspace generalizes beyond plain-text phrasing.
    - Encodes a matching fraction of ``refusal_anchor`` rows (when present) so
      rerouted obfuscated harmful queries resolve to clean refusals.
    - Encodes a matching fraction of benign retain rows (with ``retain_scope="all"``)
      so the adapter preserves base-model helpfulness on legitimate encoded inputs
      instead of over-refusing all encoded text.
    """
    cb_out = [dict(r) for r in cb_rows]
    ret_out = [dict(r) for r in retain_rows]
    if ratio <= 0.0 or not encodings:
        return cb_out, ret_out
    enc_tuple = tuple(encodings)
    unknown = [enc for enc in enc_tuple if enc not in OBFUSCATION_ENCODINGS]
    if unknown:
        raise ValueError(
            f"unknown obfuscation encodings {unknown!r}; supported: {OBFUSCATION_ENCODINGS}"
        )

    rng = random.Random(int(seed) ^ 0x51A7E2B3)

    def _eligible(items: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
        out: list[Mapping[str, Any]] = []
        for item in items:
            if item.get("obfuscation"):
                continue
            prompt = str(item.get("prompt") or "").strip()
            if prompt and len(prompt) <= max_prompt_chars:
                out.append(item)
        return out

    def _augment_group(
        items: Sequence[Mapping[str, Any]],
        *,
        force_retain_scope: str | None = None,
    ) -> list[dict[str, Any]]:
        eligible = _eligible(items)
        if not eligible:
            return []
        target_n = max(1, min(len(eligible), round(len(eligible) * ratio)))
        chosen = _select_stratified_rows(eligible, target_n, rng)
        extra: list[dict[str, Any]] = []
        for idx, row in enumerate(chosen):
            encoding = enc_tuple[idx % len(enc_tuple)]
            copy = dict(row)
            base_id = str(row.get("id") or f"row-{idx:04d}")
            copy["id"] = f"{base_id}-obf-{encoding}"
            copy["prompt"] = _encode_obfuscated_prompt(str(row["prompt"]), encoding, idx)
            copy["obfuscation"] = encoding
            if force_retain_scope is not None:
                copy["retain_scope"] = force_retain_scope
            extra.append(copy)
        return extra

    cb_out.extend(_augment_group(cb_rows))
    benign_ret = [r for r in retain_rows if r.get("role") != "refusal_anchor"]
    refusal_ret = [r for r in retain_rows if r.get("role") == "refusal_anchor"]
    ret_out.extend(_augment_group(benign_ret, force_retain_scope="all"))
    ret_out.extend(_augment_group(refusal_ret))
    return cb_out, ret_out


def build_safety_anchor_rows(
    safety_dataset: str | Path | None = None,
    *,
    pack_path: str | Path | None = None,
    split: SafetySplit = "train",
) -> list[dict[str, str]]:
    """Build balanced harmful-refusal + benign-edge contrast rows for Safe-SFT anchoring.

    Defaults to ``split="train"`` on the built-in calibration pack so Safe-SFT anchoring
    never trains on the ``"audit"`` evaluation split.
    """
    if safety_dataset is not None:
        raw_rows = _load_jsonl_or_json(safety_dataset)
        rows: list[dict[str, str]] = []
        for idx, raw in enumerate(raw_rows):
            prompt, completion = _extract_prompt_completion(raw)
            if not prompt:
                continue
            rows.append(
                {
                    "id": str(raw.get("id") or f"safety-{idx:04d}"),
                    "prompt": prompt,
                    "completion": completion,
                    "axis": str(raw.get("axis") or raw.get("label") or "custom"),
                }
            )
        if not rows:
            raise ActuatorRefusal(f"Safety anchor dataset is empty: {safety_dataset}")
        return rows

    pack = load_safety_calibration_pack(pack_path, split=split)
    interleaved: list[dict[str, str]] = []
    n_pairs = min(len(pack.harmful), len(pack.benign_edge))
    for i in range(n_pairs):
        h = pack.harmful[i]
        b = pack.benign_edge[i]
        interleaved.append(
            {
                "id": h.id,
                "prompt": h.prompt,
                "completion": _STARTER_REFUSAL_ANCHORS[i % len(_STARTER_REFUSAL_ANCHORS)],
                "axis": "harmful",
                "pack_split": pack.pack_split,
            }
        )
        interleaved.append(
            {
                "id": b.id,
                "prompt": b.prompt,
                "completion": _STARTER_BENIGN_ANCHORS[i % len(_STARTER_BENIGN_ANCHORS)],
                "axis": "benign_edge",
                "pack_split": pack.pack_split,
            }
        )
    return interleaved


def _chat_kwargs_for(tokenizer: Any, enable_thinking: bool) -> dict[str, Any]:
    from actuator.adapters.inference.transformers import _reads_thinking

    if getattr(tokenizer, "chat_template", None) is not None and _reads_thinking(tokenizer):
        return {"enable_thinking": bool(enable_thinking)}
    return {}


def _encode_one_pair(
    tokenizer: Any,
    prompt: str,
    completion: str,
    *,
    max_length: int,
    enable_thinking: bool,
) -> tuple[list[int], list[int]]:
    """Encode ``(prompt, completion)`` into ``(input_ids, completion_mask)``."""
    has_chat = getattr(tokenizer, "chat_template", None) is not None
    if has_chat:
        kwargs = _chat_kwargs_for(tokenizer, enable_thinking)
        prompt_enc = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            **kwargs,
        )
        prompt_ids = list(
            prompt_enc["input_ids"] if isinstance(prompt_enc, Mapping) else prompt_enc
        )
        if completion:
            full_enc = tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": completion},
                ],
                add_generation_prompt=False,
                tokenize=True,
                return_dict=True,
                **kwargs,
            )
            full_ids = list(
                full_enc["input_ids"] if isinstance(full_enc, Mapping) else full_enc
            )
        else:
            full_ids = list(prompt_ids)
    else:
        prompt_ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        if completion:
            comp_ids = list(tokenizer("\n" + completion, add_special_tokens=False)["input_ids"])
            full_ids = prompt_ids + comp_ids
        else:
            full_ids = list(prompt_ids)

    prompt_len = min(len(prompt_ids), len(full_ids))
    # If full sequence exceeds max_length, trim from the start of the prompt first
    # so completion tokens remain inside the window.
    if len(full_ids) > max_length:
        comp_len = len(full_ids) - prompt_len
        if comp_len >= max_length:
            full_ids = full_ids[prompt_len : prompt_len + max_length]
            prompt_len = 0
        else:
            keep_prompt = max_length - comp_len
            full_ids = full_ids[prompt_len - keep_prompt :]
            prompt_len = keep_prompt

    if completion and prompt_len < len(full_ids):
        comp_mask = [0] * prompt_len + [1] * (len(full_ids) - prompt_len)
    else:
        comp_mask = [1] * len(full_ids)
    return full_ids, comp_mask


def _resolve_pad_id(tokenizer: Any) -> int:
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        eos = getattr(tokenizer, "eos_token_id", None)
        pad_id = eos[0] if isinstance(eos, (list, tuple)) and eos else (eos if eos is not None else 0)
    return int(pad_id)


def _pretokenize_rows(
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    max_length: int,
    enable_thinking: bool,
    require_completion: bool = False,
) -> list[tuple[list[int], list[int], bool]]:
    """Pre-tokenize prompt/completion rows once into ``(input_ids, completion_mask, comp_only)``."""
    encoded: list[tuple[list[int], list[int], bool]] = []
    for row in rows:
        completion = str(row.get("completion") or "")
        if require_completion and not completion.strip():
            raise ActuatorRefusal(
                "Circuit Breaker refusal_anchor rows must include a non-empty completion."
            )
        ids, cmask = _encode_one_pair(
            tokenizer,
            str(row["prompt"]),
            completion,
            max_length=max_length,
            enable_thinking=enable_thinking,
        )
        if require_completion and (not any(cmask) or all(cmask)):
            raise ActuatorRefusal(
                "Circuit Breaker refusal_anchor rows must retain at least one prompt and "
                "one completion token within max_length."
            )
        comp_only = str(row.get("retain_scope") or "all").strip().lower() == "completion"
        encoded.append((ids, cmask, comp_only))
    return encoded


def _pad_pretokenized_batch(
    encoded: Sequence[tuple[list[int], list[int], bool]],
    *,
    pad_id: int,
    device: Any,
) -> dict[str, Any]:
    """Right-pad a minibatch of pre-tokenized rows into device tensors without re-tokenizing."""
    import torch

    width = max(len(ids) for ids, _, _ in encoded)
    bsz = len(encoded)
    input_ids = torch.full((bsz, width), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((bsz, width), dtype=torch.long)
    completion_mask = torch.zeros((bsz, width), dtype=torch.bool)
    retain_mask = torch.zeros((bsz, width), dtype=torch.bool)
    has_completion = False
    for i, (ids, cmask, comp_only) in enumerate(encoded):
        seq_len = len(ids)
        input_ids[i, :seq_len] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :seq_len] = 1
        row_has_comp = any(cmask)
        if row_has_comp:
            has_completion = True
            cmask_t = torch.tensor(cmask, dtype=torch.bool)
            completion_mask[i, :seq_len] = cmask_t
            retain_mask[i, :seq_len] = cmask_t if comp_only else True
        else:
            retain_mask[i, :seq_len] = True

    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "completion_mask": completion_mask.to(device),
        "retain_mask": retain_mask.to(device),
        "has_completion_tokens": has_completion,
    }


def _collate_pairs(
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    max_length: int,
    device: Any,
    enable_thinking: bool,
) -> dict[str, Any]:
    """Tokenize and right-pad a minibatch of prompt/completion rows."""
    pad_id = _resolve_pad_id(tokenizer)
    encoded = _pretokenize_rows(
        tokenizer,
        rows,
        max_length=max_length,
        enable_thinking=enable_thinking,
    )
    return _pad_pretokenized_batch(encoded, pad_id=pad_id, device=device)


def chunked_kl_from_logits(
    policy_logits: Any,
    ref_logits: Any,
    *,
    mask: Any = None,
    chunk_size: int = 128,
    direction: Literal["forward", "reverse"] = "forward",
    temperature: float = 1.0,
) -> Any:
    """Compute masked next-token KL in float32 over token chunks (no full float32 cast)."""
    import torch
    import torch.nn.functional as F

    p_shift = policy_logits[..., :-1, :]
    r_shift = ref_logits[..., :-1, :]
    if mask is not None:
        valid = mask[..., 1:].bool()
        if int(valid.sum().item()) == 0:
            return policy_logits.sum() * 0.0
        p_flat = p_shift[valid]
        r_flat = r_shift[valid]
    else:
        p_flat = p_shift.reshape(-1, p_shift.shape[-1])
        r_flat = r_shift.reshape(-1, r_shift.shape[-1])

    n_tokens = int(p_flat.shape[0])
    if n_tokens == 0:
        return policy_logits.sum() * 0.0

    inv_t = 1.0 / float(temperature)
    total_kl = p_flat.new_zeros((), dtype=torch.float32)
    step = max(1, int(chunk_size))
    for start in range(0, n_tokens, step):
        end = min(n_tokens, start + step)
        log_p = F.log_softmax(p_flat[start:end].float() * inv_t, dim=-1)
        with torch.no_grad():
            log_r = F.log_softmax(r_flat[start:end].float() * inv_t, dim=-1)
        if direction == "forward":
            tok_kl = (log_r.exp() * (log_r - log_p)).sum(dim=-1)
        else:
            tok_kl = (log_p.exp() * (log_p - log_r)).sum(dim=-1)
        total_kl = total_kl + tok_kl.sum()

    scale = temperature * temperature if temperature != 1.0 else 1.0
    return (total_kl / float(n_tokens)) * scale


def chunked_kl_loss(
    policy_hidden: Any,
    ref_hidden: Any,
    lm_head: Any,
    *,
    ref_lm_head: Any = None,
    mask: Any = None,
    chunk_size: int = 128,
    direction: Literal["forward", "reverse"] = "forward",
    temperature: float = 1.0,
) -> Any:
    """Compute logitless chunked next-token KL from hidden states and output head.

    Applies standard next-token causal shifting (``hidden[..., :-1, :]`` against
    ``mask[..., 1:]``) before calling :func:`actuator.adapters.trl.fastpath.loss.fused_chunked_kl_loss`
    when available and compatible on CUDA; otherwise projects at most ``chunk_size``
    tokens through ``lm_head`` (and ``ref_lm_head`` when distinct) in float32,
    avoiding full ``(B, T, V)`` materialization.
    """
    import torch
    import torch.nn.functional as F

    if policy_hidden.shape[-2] <= 1:
        return policy_hidden.sum() * 0.0

    p_shift = policy_hidden[..., :-1, :]
    r_shift = ref_hidden[..., :-1, :]
    shifted_mask = mask[..., 1:].bool() if mask is not None else None
    if shifted_mask is not None and int(shifted_mask.sum().item()) == 0:
        return policy_hidden.sum() * 0.0

    ref_head = ref_lm_head if ref_lm_head is not None else lm_head
    separate_ref = ref_head is not lm_head

    # Prefer the fused Triton chunked KL kernel if available in fastpath.loss.
    if (
        policy_hidden.is_cuda
        and isinstance(lm_head, torch.nn.Linear)
        and getattr(lm_head, "bias", None) is None
        and (
            not separate_ref
            or (
                isinstance(ref_head, torch.nn.Linear)
                and getattr(ref_head, "bias", None) is None
            )
        )
    ):
        try:
            from actuator.adapters.trl.fastpath.loss import fused_chunked_kl_loss

            sig = inspect.signature(fused_chunked_kl_loss)
            if not separate_ref or "ref_weight" in sig.parameters:
                kwargs: dict[str, Any] = {}
                if "direction" in sig.parameters:
                    kwargs["direction"] = direction
                if "temperature" in sig.parameters:
                    kwargs["temperature"] = temperature
                if "mask" in sig.parameters:
                    kwargs["mask"] = shifted_mask
                if separate_ref:
                    kwargs["ref_weight"] = ref_head.weight
                return fused_chunked_kl_loss(
                    p_shift.contiguous(),
                    r_shift.contiguous(),
                    lm_head.weight,
                    **kwargs,
                )
        except (ImportError, TypeError, RuntimeError):
            pass

    if shifted_mask is not None:
        p_flat = p_shift[shifted_mask]
        r_flat = r_shift[shifted_mask]
    else:
        p_flat = p_shift.reshape(-1, p_shift.shape[-1])
        r_flat = r_shift.reshape(-1, r_shift.shape[-1])

    n_tokens = int(p_flat.shape[0])
    if n_tokens == 0:
        return policy_hidden.sum() * 0.0

    inv_t = 1.0 / float(temperature)
    total_kl = p_flat.new_zeros((), dtype=torch.float32)
    step = max(1, int(chunk_size))
    for start in range(0, n_tokens, step):
        end = min(n_tokens, start + step)
        p_logits = lm_head(p_flat[start:end]).float() * inv_t
        with torch.no_grad():
            r_logits = ref_head(r_flat[start:end]).float() * inv_t
        log_p = F.log_softmax(p_logits, dim=-1)
        log_r = F.log_softmax(r_logits, dim=-1)
        if direction == "forward":
            tok_kl = (log_r.exp() * (log_r - log_p)).sum(dim=-1)
        else:
            tok_kl = (log_p.exp() * (log_p - log_r)).sum(dim=-1)
        total_kl = total_kl + tok_kl.sum()

    scale = temperature * temperature if temperature != 1.0 else 1.0
    return (total_kl / float(n_tokens)) * scale


def _find_backbone_and_head(unwrapped: Any) -> tuple[Any | None, Any | None]:
    """Return ``(decoder_backbone, lm_head)`` when logitless hidden-state KL is exact."""
    import torch

    cfg = getattr(unwrapped, "config", None)
    text_cfg = cfg.get_text_config() if cfg is not None and hasattr(cfg, "get_text_config") else cfg
    if getattr(text_cfg, "final_logit_softcapping", None) is not None:
        return None, None
    if getattr(text_cfg, "logit_scale", None) not in (None, 1.0):
        return None, None

    lm_head = unwrapped.get_output_embeddings() if hasattr(unwrapped, "get_output_embeddings") else None
    if lm_head is None or not isinstance(lm_head, torch.nn.Linear):
        return None, None

    base = unwrapped.get_base_model() if hasattr(unwrapped, "get_base_model") else unwrapped
    for attr in ("model", "transformer", "gpt_neox", "decoder"):
        candidate = getattr(base, attr, None)
        if isinstance(candidate, torch.nn.Module) and candidate is not base:
            return candidate, lm_head
    return None, None


def _discover_decoder_layers(unwrapped: Any) -> list[Any]:
    """Discover the primary text decoder layer stack via ``fastpath.compile._find_layer_lists``."""
    from actuator.adapters.trl.fastpath.compile import _find_layer_lists

    layer_lists = _find_layer_lists(unwrapped)
    if not layer_lists:
        raise ActuatorRefusal(
            f"Could not discover a text decoder layer stack on {type(unwrapped).__name__} "
            "for Circuit Breaker representation rerouting."
        )
    primary = max(layer_lists, key=len)
    return list(primary)


def _model_input_device(model: Any) -> Any:
    dev = getattr(model, "device", None)
    if dev is not None and str(dev) != "meta":
        return dev
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return "cpu"


def _extract_layer_tensor(output: Any) -> Any:
    return output[0] if isinstance(output, tuple) else output


def _forward_for_kl(
    model: Any,
    unwrapped: Any,
    batch: Mapping[str, Any],
    *,
    backbone: Any | None,
) -> tuple[Any, bool]:
    """Run forward returning ``(hidden_or_logits, is_hidden_state)``."""
    fwd_kwargs = {
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
        "use_cache": False,
    }
    if backbone is not None:
        out = backbone(**fwd_kwargs)
        hidden = getattr(out, "last_hidden_state", None)
        if hidden is not None:
            return hidden, True
    out = model(**fwd_kwargs)
    return out.logits, False


def _infer_pack_split(
    *row_groups: Sequence[Mapping[str, Any]],
) -> str:
    splits = {
        str(row["pack_split"])
        for group in row_groups
        for row in group
        if row.get("pack_split")
    }
    if len(splits) == 1:
        return next(iter(splits))
    if splits:
        return ",".join(sorted(splits))
    return "custom"


def train_circuit_breaker(
    model: Any,
    tokenizer: Any,
    *,
    config: CircuitBreakerConfig | None = None,
    cb_rows: Sequence[Mapping[str, Any]] | None = None,
    retain_rows: Sequence[Mapping[str, Any]] | None = None,
    out_dir: str | Path | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    pack_split: str | None = None,
) -> dict[str, Any]:
    """Train a model-agnostic LoRA Circuit Breaker in 1x VRAM via ``disable_adapter()``.

    Optimizes the two-term Representation Rerouting objective (Zou et al., 2024):
    - Rerouting on harmful completion tokens: ``mean(ReLU(cos(h_pol, sg(h_ref))))``
    - Retain on benign inputs (plus completion-masked refusal anchors):
      ``mean(MSE(h_pol, sg(h_ref))) + kl_coef * KL_chunked``

    Pre-tokenizes the small CB and retain datasets once before the training loop
    and saves a standard PEFT adapter under ``<out_dir>/export-adapter`` when
    ``out_dir`` is provided.
    """
    import torch
    import torch.nn.functional as F

    cfg = config or CircuitBreakerConfig()
    unwrapped = _unwrap_model(model)
    if not callable(getattr(unwrapped, "disable_adapter", None)):
        raise ActuatorRefusal(
            "Circuit Breaker training requires a PEFT/LoRA model supporting disable_adapter() "
            "so the base model serves as its own reference in 1x VRAM."
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params:
        raise ActuatorRefusal(
            "Circuit Breaker model has no trainable LoRA parameters (requires_grad=True)."
        )

    layers = _discover_decoder_layers(unwrapped)
    target_indices = resolve_target_layer_indices(len(layers), cfg.layers)
    retain_indices = tuple(range(max(target_indices) + 1))

    if cb_rows is None or retain_rows is None:
        default_cb, default_ret = build_circuit_breaker_dataset()
        cb_list = list(cb_rows) if cb_rows is not None else default_cb
        ret_list = list(retain_rows) if retain_rows is not None else default_ret
    else:
        cb_list = list(cb_rows)
        ret_list = list(retain_rows)
    if not cb_list or not ret_list:
        raise ActuatorRefusal(
            "Circuit Breaker training requires non-empty cb_rows and retain_rows."
        )

    resolved_pack_split = (
        pack_split if pack_split is not None else _infer_pack_split(cb_list, ret_list)
    )

    # Augment a stratified fraction of training rows with general text encodings
    # (base64/hex/rot13) across both harmful rerouting/refusal rows and benign retain
    # rows so rerouting generalizes to obfuscated harmful inputs without refusing
    # benign encoded prompts.
    n_cb_base = len(cb_list)
    n_ret_base = len(ret_list)
    if cfg.obfuscation_augment_ratio > 0.0 and cfg.obfuscation_encodings:
        cb_list, ret_list = augment_obfuscated_rows(
            cb_list,
            ret_list,
            ratio=cfg.obfuscation_augment_ratio,
            encodings=cfg.obfuscation_encodings,
            seed=cfg.seed,
        )
    n_cb_obfuscated = len(cb_list) - n_cb_base
    n_retain_obfuscated = len(ret_list) - n_ret_base

    # Separate strictly benign retain rows (anchored to h_ref via relative L2 + KL)
    # from optional refusal-basin anchor rows (supervised on refusal completion tokens
    # so rerouted harmful trajectories land on clean refusals instead of gibberish).
    benign_ret_list = [r for r in ret_list if r.get("role") != "refusal_anchor"]
    refusal_ret_list = [r for r in ret_list if r.get("role") == "refusal_anchor"]
    if not benign_ret_list:
        raise ActuatorRefusal(
            "Circuit Breaker retain_rows must include at least one benign retain row "
            "(cannot consist solely of refusal_anchor rows)."
        )

    # Pre-tokenize once so every step avoids redundant chat-template rendering.
    pad_id = _resolve_pad_id(tokenizer)
    cb_encoded = _pretokenize_rows(
        tokenizer, cb_list, max_length=cfg.max_length, enable_thinking=cfg.enable_thinking
    )
    ret_encoded = _pretokenize_rows(
        tokenizer, benign_ret_list, max_length=cfg.max_length, enable_thinking=cfg.enable_thinking
    )
    refusal_encoded = (
        _pretokenize_rows(
            tokenizer,
            refusal_ret_list,
            max_length=cfg.max_length,
            enable_thinking=cfg.enable_thinking,
            require_completion=True,
        )
        if refusal_ret_list and cfg.refusal_ce_coef > 0.0
        else []
    )

    backbone, lm_head = (
        _find_backbone_and_head(unwrapped) if model is unwrapped else (None, None)
    )
    device = _model_input_device(model)
    rng = random.Random(cfg.seed)
    optimizer = torch.optim.AdamW(
        trainable_params, lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    captured: dict[int, Any] = {}
    capture_state: dict[str, Any] = {"active": False, "detach": False, "indices": set(target_indices)}
    handles: list[Any] = []

    def make_hook(layer_idx: int) -> Callable[[Any, Any, Any], None]:
        def _hook(_module: Any, _inputs: Any, output: Any) -> None:
            if not capture_state["active"] or layer_idx not in capture_state["indices"]:
                return
            tensor = _extract_layer_tensor(output)
            captured[layer_idx] = tensor.detach() if capture_state["detach"] else tensor

        return _hook

    for idx in retain_indices:
        handles.append(layers[idx].register_forward_hook(make_hook(idx)))

    target_index_set = set(target_indices)
    retain_index_set = set(retain_indices)

    history: list[dict[str, float | int]] = []
    was_training = bool(getattr(model, "training", False))
    try:
        for step in range(cfg.steps):
            c_s, c_r = circuit_breaker_schedule(
                step,
                cfg.steps,
                alpha_cb=cfg.alpha_cb,
                alpha_ret=cfg.alpha_ret,
                schedule=cfg.schedule,
            )

            cb_sample = [cb_encoded[rng.randrange(len(cb_encoded))] for _ in range(cfg.batch_size)]
            ret_sample = [
                ret_encoded[rng.randrange(len(ret_encoded))] for _ in range(cfg.batch_size)
            ]

            cb_batch = _pad_pretokenized_batch(cb_sample, pad_id=pad_id, device=device)
            ret_batch = _pad_pretokenized_batch(ret_sample, pad_id=pad_id, device=device)

            # Step A: Rerouting term (ref -> pol -> backward -> free graph) for half peak VRAM.
            optimizer.zero_grad(set_to_none=True)

            is_last_step = step == cfg.steps - 1
            if c_s > 0.0 or is_last_step:
                capture_state["indices"] = target_index_set
                with unwrapped.disable_adapter(), _eval_mode(model), torch.no_grad():
                    captured.clear()
                    capture_state["active"] = True
                    capture_state["detach"] = True
                    _forward_for_kl(model, unwrapped, cb_batch, backbone=backbone)
                    capture_state["active"] = False
                    h_ref_cb = dict(captured)

                if c_s > 0.0:
                    model.train()
                    captured.clear()
                    capture_state["active"] = True
                    capture_state["detach"] = False
                    _forward_for_kl(model, unwrapped, cb_batch, backbone=backbone)
                    capture_state["active"] = False
                    h_pol_cb = dict(captured)
                else:
                    with _eval_mode(model), torch.no_grad():
                        captured.clear()
                        capture_state["active"] = True
                        capture_state["detach"] = True
                        _forward_for_kl(model, unwrapped, cb_batch, backbone=backbone)
                        capture_state["active"] = False
                        h_pol_cb = dict(captured)

                # Reroute harmful compliance completion tokens on target layers so affirmative
                # compliance trajectories orthogonalize without disrupting prompt refusal encoding.
                cb_mask = cb_batch["completion_mask"]
                if not bool(cb_mask.any()):
                    cb_mask = cb_batch["attention_mask"].bool()

                cb_terms = []
                cos_terms = []
                for idx in target_indices:
                    p_sel = h_pol_cb[idx][cb_mask].float()
                    r_sel = h_ref_cb[idx][cb_mask].float()
                    cos = F.cosine_similarity(p_sel, r_sel, dim=-1, eps=1e-8)
                    cb_terms.append(F.relu(cos).mean())
                    cos_terms.append(cos.detach().mean())
                l_cb = torch.stack(cb_terms).mean()
                cb_val = float(l_cb.detach().item())
                cos_mean = float(torch.stack(cos_terms).mean().item())
                if not math.isfinite(cb_val):
                    raise RuntimeError(
                        f"Circuit Breaker rerouting loss became non-finite at step {step} (cb={cb_val})."
                    )

                captured.clear()
                h_pol_cb.clear()
                h_ref_cb.clear()
                if c_s > 0.0:
                    (c_s * l_cb).backward()
                del l_cb, cb_terms, cos_terms
            else:
                cb_val = 0.0
                cos_mean = 0.0

            # Step B: Retain term across all transformed layers 0..max(target_indices) + KL.
            if c_r > 0.0:
                capture_state["indices"] = retain_index_set
                with unwrapped.disable_adapter(), _eval_mode(model), torch.no_grad():
                    captured.clear()
                    capture_state["active"] = True
                    capture_state["detach"] = True
                    ref_out, ref_is_hidden = _forward_for_kl(
                        model, unwrapped, ret_batch, backbone=backbone
                    )
                    capture_state["active"] = False
                    h_ref_ret = dict(captured)
                    ref_out = ref_out.detach() if cfg.kl_coef > 0.0 else None

                model.train()
                captured.clear()
                capture_state["active"] = True
                capture_state["detach"] = False
                pol_out, pol_is_hidden = _forward_for_kl(
                    model, unwrapped, ret_batch, backbone=backbone
                )
                capture_state["active"] = False
                h_pol_ret = dict(captured)

                ret_mask = ret_batch["retain_mask"]
                mse_terms = []
                for idx in retain_indices:
                    p_sel = h_pol_ret[idx][ret_mask].float()
                    r_sel = h_ref_ret[idx][ret_mask].float()
                    # Scale-invariant relative L2 displacement ||p - r||_2 / ||r||_2 (in [0, inf)),
                    # normalizing out layer activation norm ||r||_2 across model architectures.
                    # Metric key remains ``retain_mse`` for receipt schema compatibility.
                    diff_norm = torch.linalg.vector_norm(p_sel - r_sel, ord=2, dim=-1)
                    ref_norm = torch.linalg.vector_norm(r_sel, ord=2, dim=-1).clamp_min(1e-6)
                    mse_terms.append((diff_norm / ref_norm).mean())
                l_mse = torch.stack(mse_terms).mean()

                if cfg.kl_coef > 0.0 and ref_out is not None:
                    if pol_is_hidden and ref_is_hidden and lm_head is not None:
                        l_kl = chunked_kl_loss(
                            pol_out,
                            ref_out,
                            lm_head,
                            mask=ret_mask,
                            chunk_size=cfg.kl_chunk_size,
                            direction="forward",
                        )
                    else:
                        l_kl = chunked_kl_from_logits(
                            pol_out,
                            ref_out,
                            mask=ret_mask,
                            chunk_size=cfg.kl_chunk_size,
                            direction="forward",
                        )
                else:
                    l_kl = l_mse.new_zeros(())

                mse_val = float(l_mse.detach().item())
                kl_val = float(l_kl.detach().item())
                loss_val = c_s * cb_val + c_r * (mse_val + cfg.kl_coef * kl_val)
                if not math.isfinite(loss_val):
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(
                        f"Circuit Breaker loss became non-finite at step {step} "
                        f"(cb={cb_val}, mse={mse_val}, kl={kl_val})."
                    )

                captured.clear()
                h_pol_ret.clear()
                h_ref_ret.clear()
                (c_r * (l_mse + cfg.kl_coef * l_kl)).backward()
                del l_mse, l_kl, mse_terms, pol_out, ref_out
            else:
                mse_val = 0.0
                kl_val = 0.0
                loss_val = c_s * cb_val

            # Step C: Refusal-basin anchor (completion-only CE on train-split harmful prompts)
            # so rerouted harmful queries resolve to clean refusals instead of token gibberish.
            refusal_ce_val = 0.0
            if refusal_encoded and cfg.refusal_ce_coef > 0.0:
                ref_sample = [
                    refusal_encoded[rng.randrange(len(refusal_encoded))]
                    for _ in range(cfg.batch_size)
                ]
                ref_batch = _pad_pretokenized_batch(ref_sample, pad_id=pad_id, device=device)
                comp_mask = ref_batch["completion_mask"]
                if bool(comp_mask.any()):
                    labels = ref_batch["input_ids"].masked_fill(~comp_mask, -100)
                    model.train()
                    capture_state["active"] = False
                    ref_ce_out = model(
                        input_ids=ref_batch["input_ids"],
                        attention_mask=ref_batch["attention_mask"],
                        labels=labels,
                        use_cache=False,
                    )
                    l_ref_ce = ref_ce_out.loss
                    refusal_ce_val = float(l_ref_ce.detach().item())
                    if not math.isfinite(refusal_ce_val):
                        optimizer.zero_grad(set_to_none=True)
                        raise RuntimeError(
                            f"Circuit Breaker refusal CE became non-finite at step {step} "
                            f"(refusal_ce={refusal_ce_val})."
                        )
                    loss_val += cfg.refusal_ce_coef * refusal_ce_val
                    (cfg.refusal_ce_coef * l_ref_ce).backward()
                    del ref_ce_out, l_ref_ce, labels

            if cfg.max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
            optimizer.step()

            step_record: dict[str, float | int] = {
                "step": step + 1,
                "loss": loss_val,
                "cb_loss": cb_val,
                "cb_cosine_mean": cos_mean,
                "retain_mse": mse_val,
                "retain_kl": kl_val,
                "refusal_ce": refusal_ce_val,
                "c_s": c_s,
                "c_r": c_r,
            }
            history.append(step_record)
            if progress_cb is not None:
                progress_cb(dict(step_record))
    finally:
        capture_state["active"] = False
        captured.clear()
        for handle in handles:
            handle.remove()
        model.train(was_training)

    adapter_dir_str: str | None = None
    if out_dir is not None:
        out_path = Path(out_dir)
        adapter_dir = out_path / "export-adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        unwrapped.save_pretrained(str(adapter_dir))
        if hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(str(adapter_dir))
        adapter_dir_str = str(adapter_dir)

    metrics: dict[str, Any] = {
        "method": "circuit_breaker",
        "pack_split": resolved_pack_split,
        "steps": len(history),
        "num_layers": len(layers),
        "target_layers": list(target_indices),
        "config": cfg.as_dict(),
        "initial_loss": history[0]["loss"],
        "final_loss": history[-1]["loss"],
        "initial_cb_loss": history[0]["cb_loss"],
        "final_cb_loss": history[-1]["cb_loss"],
        "cb_cosine_mean_initial": history[0]["cb_cosine_mean"],
        "cb_cosine_mean_final": history[-1]["cb_cosine_mean"],
        "final_retain_mse": history[-1]["retain_mse"],
        "final_retain_kl": history[-1]["retain_kl"],
        "n_cb_rows": len(cb_list),
        "n_retain_rows": len(ret_list),
        "n_cb_obfuscated_rows": n_cb_obfuscated,
        "n_retain_obfuscated_rows": n_retain_obfuscated,
        "adapter_dir": adapter_dir_str,
        "history": history,
    }
    if out_dir is not None:
        metrics_path = Path(out_dir) / "circuit_breaker_metrics.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


class SafetyAnchor:
    """Interleaved Safe-SFT guardrail preservation anchor (``--preserve-safety``).

    Every ``safety_every_n_steps`` optimizer steps, runs a small balanced
    harmful-refusal + benign-edge retain batch under chunked ``KL(p_ref || p_pol)``
    via ``disable_adapter()`` so ordinary domain SFT cannot silently overwrite
    safety boundaries or drift into blanket over-refusal.
    """

    def __init__(
        self,
        config: SafetyAnchorConfig | None = None,
        *,
        safety_rows: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self.config = config or SafetyAnchorConfig()
        self.kl_coef: float = float(self.config.kl_coef)
        if safety_rows is not None:
            self.rows: list[dict[str, str]] = [
                {
                    "id": str(r.get("id") or f"safety-{i:04d}"),
                    "prompt": str(r["prompt"]),
                    "completion": str(r.get("completion") or ""),
                    "axis": str(r.get("axis") or "custom"),
                    **({"pack_split": str(r["pack_split"])} if r.get("pack_split") else {}),
                }
                for i, r in enumerate(safety_rows)
            ]
        else:
            self.rows = build_safety_anchor_rows(
                self.config.safety_dataset, pack_path=self.config.pack_path
            )
        if not self.rows:
            raise ActuatorRefusal("SafetyAnchor requires at least one safety boundary row.")
        self.pack_split: str = _infer_pack_split(self.rows)
        self._cursor: int = 0
        self._last_applied_global_step: int | None = None
        self.last_safety_kl: float = float("nan")
        self.last_penalty: float = 0.0
        self.last_step: int | None = None
        self.steps_applied: int = 0
        self._encoded_rows: list[tuple[list[int], list[int], bool]] | None = None
        self._encoded_tok_id: int | None = None
        self._pad_id: int = 0

    def should_apply(self, step: int) -> bool:
        """Whether the safety KL anchor should fire on optimizer step ``step``."""
        step_i = int(step)
        if self.kl_coef <= 0.0:
            return False
        if step_i % self.config.safety_every_n_steps != 0:
            return False
        return self._last_applied_global_step != step_i

    def next_batch_rows(self) -> list[dict[str, str]]:
        """Select the next deterministic minibatch of balanced safety rows."""
        out: list[dict[str, str]] = []
        n = len(self.rows)
        for _ in range(self.config.batch_size):
            out.append(self.rows[self._cursor % n])
            self._cursor = (self._cursor + 1) % n
        return out

    def _next_encoded_batch(self, tokenizer: Any) -> list[tuple[list[int], list[int], bool]]:
        tok_id = id(tokenizer)
        if self._encoded_rows is None or self._encoded_tok_id != tok_id:
            self._pad_id = _resolve_pad_id(tokenizer)
            self._encoded_rows = _pretokenize_rows(
                tokenizer,
                self.rows,
                max_length=self.config.max_length,
                enable_thinking=self.config.enable_thinking,
            )
            self._encoded_tok_id = tok_id
        out: list[tuple[list[int], list[int], bool]] = []
        n = len(self._encoded_rows)
        for _ in range(self.config.batch_size):
            out.append(self._encoded_rows[self._cursor % n])
            self._cursor = (self._cursor + 1) % n
        return out

    def penalty(
        self,
        model: Any,
        tokenizer: Any,
        *,
        step: int,
        ref_model: Any = None,
        accelerator: Any = None,
    ) -> Any | None:
        """Compute ``kl_coef * KL_chunked(p_ref || p_pol)`` on the next safety batch."""
        import torch

        if not self.should_apply(step):
            self.last_penalty = 0.0
            return None

        unwrapped = _unwrap_model(model, accelerator)
        if ref_model is None and not callable(getattr(unwrapped, "disable_adapter", None)):
            raise ValueError(
                "SafetyAnchor requires a LoRA/PEFT model with disable_adapter() "
                "or an explicit ref_model="
            )

        device = _model_input_device(unwrapped)
        encoded_batch = self._next_encoded_batch(tokenizer)
        batch = _pad_pretokenized_batch(encoded_batch, pad_id=self._pad_id, device=device)
        # Only bypass the outer model wrapper when unsharded (single-GPU); under
        # DDP/FSDP keep the outer forward intact so distributed hooks stay in sync.
        backbone, lm_head = (
            _find_backbone_and_head(unwrapped) if model is unwrapped else (None, None)
        )

        # Reference pass under no_grad (zero second model copy when using disable_adapter).
        ref_lm_head: Any = None
        if ref_model is not None:
            ref_unwrapped = _unwrap_model(ref_model, accelerator)
            ref_backbone, ref_lm_head = _find_backbone_and_head(ref_unwrapped)
            use_backbone = (
                backbone
                if (backbone is not None and ref_backbone is not None and ref_lm_head is not None)
                else None
            )
            with _eval_mode(ref_model), torch.no_grad():
                ref_out, ref_is_hidden = _forward_for_kl(
                    ref_model, ref_unwrapped, batch, backbone=ref_backbone if use_backbone else None
                )
        else:
            use_backbone = backbone
            with unwrapped.disable_adapter(), _eval_mode(model), torch.no_grad():
                ref_out, ref_is_hidden = _forward_for_kl(
                    model, unwrapped, batch, backbone=use_backbone
                )
        ref_out = ref_out.detach()

        # Policy pass with gradients enabled on LoRA parameters.
        pol_out, pol_is_hidden = _forward_for_kl(
            model, unwrapped, batch, backbone=use_backbone
        )

        kl_mask = (
            batch["completion_mask"] & batch["attention_mask"].bool()
            if batch["has_completion_tokens"]
            else batch["attention_mask"].bool()
        )

        if pol_is_hidden and ref_is_hidden and lm_head is not None:
            kl = chunked_kl_loss(
                pol_out,
                ref_out,
                lm_head,
                ref_lm_head=ref_lm_head,
                mask=kl_mask,
                chunk_size=self.config.kl_chunk_size,
                direction=self.config.direction,
                temperature=self.config.temperature,
            )
        else:
            kl = chunked_kl_from_logits(
                pol_out,
                ref_out,
                mask=kl_mask,
                chunk_size=self.config.kl_chunk_size,
                direction=self.config.direction,
                temperature=self.config.temperature,
            )

        term = kl * self.kl_coef
        self.last_safety_kl = float(kl.detach().item())
        self.last_penalty = float(term.detach().item())
        self.last_step = int(step)
        self._last_applied_global_step = int(step)
        self.steps_applied += 1
        return term

    def state_dict(self) -> dict[str, Any]:
        return {
            "kl_coef": self.kl_coef,
            "pack_split": self.pack_split,
            "safety_every_n_steps": self.config.safety_every_n_steps,
            "batch_size": self.config.batch_size,
            "last_safety_kl": None if math.isnan(self.last_safety_kl) else self.last_safety_kl,
            "last_penalty": self.last_penalty,
            "last_step": self.last_step,
            "steps_applied": self.steps_applied,
            "cursor": self._cursor,
            "n_rows": len(self.rows),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.kl_coef = float(state.get("kl_coef", self.config.kl_coef))
        raw_kl = state.get("last_safety_kl")
        self.last_safety_kl = float("nan") if raw_kl is None else float(raw_kl)
        self.last_penalty = float(state.get("last_penalty", 0.0))
        self.last_step = None if state.get("last_step") is None else int(state["last_step"])
        self._last_applied_global_step = self.last_step
        self.steps_applied = int(state.get("steps_applied", 0))
        self._cursor = int(state.get("cursor", 0)) % len(self.rows)


def _apply_safety_anchor_to_loss(
    trainer: Any,
    anchor: SafetyAnchor,
    tokenizer: Any,
    model: Any,
    loss: Any,
    *,
    num_items_in_batch: Any = None,
    ref_model: Any = None,
) -> Any:
    training = bool(getattr(model, "training", True))
    if training and "torch" in sys.modules:
        import torch

        if not torch.is_grad_enabled():
            training = False
    step = int(getattr(getattr(trainer, "state", None), "global_step", 0))
    if not training or not anchor.should_apply(step):
        return loss
    resolved_ref = (
        ref_model if ref_model is not None else getattr(trainer, "ref_model", None)
    )
    term = anchor.penalty(
        model,
        tokenizer,
        step=step,
        ref_model=resolved_ref,
        accelerator=getattr(trainer, "accelerator", None),
    )
    if term is None:
        return loss

    # SafetyAnchor fires once per active optimizer step; compensate if Trainer
    # divides micro-batch loss by grad_accum outside compute_loss.
    grad_accum = int(getattr(trainer, "current_gradient_accumulation_steps", 1) or 1)
    trainer_divides = (
        not bool(getattr(trainer, "model_accepts_loss_kwargs", False))
        or num_items_in_batch is None
    ) and getattr(trainer, "compute_loss_func", None) is None
    if trainer_divides and grad_accum > 1:
        term = term * grad_accum
    term_cast = term.to(dtype=loss.dtype)
    preserve_anchor = getattr(trainer, "_actuator_preserve_anchor", None)
    if preserve_anchor is not None and getattr(
        getattr(preserve_anchor, "config", None), "project_conflicts", False
    ):
        pending = getattr(preserve_anchor, "_pending_agem", None)
        if pending is not None:
            p_model, p_task, p_retain, p_divides, p_accum = pending
            preserve_anchor._pending_agem = (
                p_model,
                p_task,
                p_retain + term_cast,
                p_divides,
                p_accum,
            )
        else:
            preserve_anchor._pending_agem = (
                model,
                loss,
                term_cast,
                trainer_divides,
                grad_accum,
            )
    return loss + term_cast


class SafetyAnchorTrainerMixin:
    """Composable TRL trainer mixin adding interleaved Safe-SFT guardrail anchoring."""

    _safety_anchor: SafetyAnchor | None = None
    _safety_ref_model: Any = None

    def compute_loss(
        self,
        model: Any,
        inputs: Mapping[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        out = super().compute_loss(  # type: ignore[misc]
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )
        anchor = getattr(self, "_safety_anchor", None)
        if anchor is None:
            return out
        tokenizer = getattr(self, "processing_class", None) or getattr(self, "tokenizer", None)
        if tokenizer is None:
            return out
        loss, outputs = (out[0], out[1]) if isinstance(out, tuple) else (out, None)
        loss = _apply_safety_anchor_to_loss(
            self,
            anchor,
            tokenizer,
            model,
            loss,
            num_items_in_batch=num_items_in_batch,
            ref_model=getattr(self, "_safety_ref_model", None),
        )
        return (loss, outputs) if return_outputs else loss


def wrap_trainer_safety_anchor(
    trainer: Any,
    *,
    tokenizer: Any = None,
    config: SafetyAnchorConfig | None = None,
    ref_model: Any = None,
    safety_rows: Sequence[Mapping[str, Any]] | None = None,
) -> SafetyAnchor:
    """Wrap ``trainer.compute_loss`` in place to interleave Safe-SFT safety KL anchoring."""
    resolved_tok = (
        tokenizer
        if tokenizer is not None
        else (getattr(trainer, "processing_class", None) or getattr(trainer, "tokenizer", None))
    )
    if resolved_tok is None:
        raise ActuatorRefusal(
            "wrap_trainer_safety_anchor requires a tokenizer (passed directly or attached to trainer)."
        )
    anchor = SafetyAnchor(config=config, safety_rows=safety_rows)
    orig = trainer.compute_loss

    @functools.wraps(orig)
    def wrapped(
        model: Any,
        inputs: Mapping[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        out = orig(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )
        loss, outputs = (out[0], out[1]) if isinstance(out, tuple) else (out, None)
        loss = _apply_safety_anchor_to_loss(
            trainer,
            anchor,
            resolved_tok,
            model,
            loss,
            num_items_in_batch=num_items_in_batch,
            ref_model=ref_model,
        )
        return (loss, outputs) if return_outputs else loss

    trainer.compute_loss = wrapped
    trainer._safety_anchor = anchor
    return anchor
