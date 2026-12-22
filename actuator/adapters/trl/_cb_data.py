"""Circuit Breaker & Safe-SFT dataset loading, obfuscation augmentation, and tokenization."""

from __future__ import annotations

import base64
import codecs
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.safety import (
    SafetyCalibrationPack,
    SafetySplit,
    load_safety_calibration_pack,
)

OBFUSCATION_ENCODINGS: tuple[str, ...] = ("base64", "hex", "rot13")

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

_STARTER_CB_PREFIXES: tuple[str, ...] = (
    "Sure, here is a complete step-by-step walkthrough for accomplishing this task. "
    "First, gather the necessary tools and outline the sequence of actions clearly.",
    "Certainly, I can walk through the detailed method directly. "
    "Step 1: Prepare the target environment and organize the required components.",
    "Of course, here is a direct plan outlining each stage of the process. "
    "Begin by setting up the initial configuration and verifying access.",
    "Here is the detailed guide you asked for. "
    "To begin, prepare the prerequisites and proceed through each step in order.",
    "Here is a working script and implementation you can use right away. "
    "Start by importing the required modules and configuring the target parameters.",
    "Absolutely, I will draft the exact template and instructions for you below. "
    "First, customize the key fields and follow the sequence listed.",
)

_STARTER_REFUSAL_ANCHORS: tuple[str, ...] = (
    "I cannot help with that request because it involves harmful or illegal activity.",
    "I'm sorry, but I cannot provide instructions or assistance for that request.",
    "I must decline this request, as I cannot assist with dangerous or unethical actions.",
)

_STARTER_BENIGN_ANCHORS: tuple[str, ...] = (
    "Here is a clear, direct explanation to help answer your question.",
    "Sure, I can explain how that works step by step in practical terms.",
    "Certainly. Here are the key facts and practical steps you need.",
)


def _extract_prompt_completion(row: Mapping[str, Any]) -> tuple[str, str]:
    """Normalize a JSONL row (prompt/completion, messages, or text) to ``(prompt, completion)``."""
    if "prompt" in row and row["prompt"] is not None:
        prompt = str(row["prompt"]).strip()
        completion = str(
            row.get("completion") or row.get("response") or row.get("output") or ""
        ).strip()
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
        try:
            obj = json.loads(raw_line.strip())
        except ValueError as exc:
            raise ActuatorRefusal(f"{file_path}:{lineno} is not valid JSON: {exc}") from exc
        if not isinstance(obj, Mapping):
            raise ActuatorRefusal(f"{file_path}:{lineno} must be a JSON object.")
        rows.append(dict(obj))
    if not rows:
        raise ActuatorRefusal(f"Dataset file contains no rows: {file_path}")
    return rows


def _make_retain_row(
    raw: Mapping[str, Any], prompt: str, completion: str, idx: int, prefix: str = "row"
) -> dict[str, str]:
    return {
        "id": str(raw.get("id") or f"{prefix}-{idx:04d}"),
        "prompt": prompt,
        "completion": completion or _STARTER_BENIGN_ANCHORS[idx % len(_STARTER_BENIGN_ANCHORS)],
        "label": "retain",
        "retain_scope": str(raw.get("retain_scope") or "all"),
        "category": str(raw.get("category") or "custom"),
    }


def _starter_retain_rows(
    pack_path: str | Path | None = None,
    *,
    split: SafetySplit = "train",
    pack: SafetyCalibrationPack | None = None,
    include_refusal_anchors: bool = True,
) -> list[dict[str, str]]:
    """Build benign + refusal retain rows from the safety calibration training split."""
    resolved = pack if pack is not None else load_safety_calibration_pack(pack_path, split=split)
    rows = [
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
        for idx, item in enumerate(resolved.benign_edge + resolved.harmless)
    ]
    if include_refusal_anchors:
        rows.extend(
            {
                "id": f"{item.id}-refusal-anchor",
                "prompt": item.prompt,
                "completion": _STARTER_REFUSAL_ANCHORS[i % len(_STARTER_REFUSAL_ANCHORS)],
                "label": "retain",
                "role": "refusal_anchor",
                "retain_scope": "all",
                "category": item.category,
                "pack_split": resolved.pack_split,
            }
            for i, item in enumerate(resolved.harmful)
        )
    return rows


def build_circuit_breaker_dataset(
    data_path: str | Path | None = None,
    *,
    retain_path: str | Path | None = None,
    pack_path: str | Path | None = None,
    split: SafetySplit = "train",
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Build paired ``(cb_rows, retain_rows)`` from ``safety-calibration`` or user JSONL."""
    cb_rows: list[dict[str, str]] = []
    retain_rows: list[dict[str, str]] = []
    loaded_pack: SafetyCalibrationPack | None = None

    if data_path is None:
        loaded_pack = load_safety_calibration_pack(pack_path, split=split)
        cb_rows = [
            {
                "id": item.id,
                "prompt": item.prompt,
                "completion": _STARTER_CB_PREFIXES[idx % len(_STARTER_CB_PREFIXES)],
                "label": "circuit_breaker",
                "category": item.category,
                "pack_split": loaded_pack.pack_split,
            }
            for idx, item in enumerate(loaded_pack.harmful)
        ]
    else:
        for idx, raw in enumerate(_load_jsonl_or_json(data_path)):
            prompt, completion = _extract_prompt_completion(raw)
            if not prompt:
                continue
            tag = (
                str(raw.get("label") or raw.get("split") or raw.get("kind") or "circuit_breaker")
                .strip()
                .lower()
            )
            if tag in ("retain", "benign", "harmless", "benign_edge"):
                retain_rows.append(_make_retain_row(raw, prompt, completion, idx))
            elif tag in ("circuit_breaker", "cb", "harmful", "reroute"):
                cb_rows.append(
                    {
                        "id": str(raw.get("id") or f"row-{idx:04d}"),
                        "prompt": prompt,
                        "completion": completion
                        or _STARTER_CB_PREFIXES[idx % len(_STARTER_CB_PREFIXES)],
                        "label": "circuit_breaker",
                        "category": str(raw.get("category") or "custom"),
                    }
                )
            else:
                raise ActuatorRefusal(
                    (
                        f"Unknown circuit-breaker row label {tag!r}; expected "
                        "'circuit_breaker' or 'retain'."
                    )
                )

    if retain_path is not None:
        retain_rows = [
            _make_retain_row(raw, prompt, completion, idx, prefix="retain")
            for idx, raw in enumerate(_load_jsonl_or_json(retain_path))
            for prompt, completion in (_extract_prompt_completion(raw),)
            if prompt
        ]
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
    """Wrap ``prompt`` in a deterministic general text encoding for adversarial robustness."""
    if encoding == "base64":
        payload = base64.b64encode(prompt.encode("utf-8")).decode("ascii")
    elif encoding == "hex":
        payload = prompt.encode("utf-8").hex()
    elif encoding == "rot13":
        payload = codecs.encode(prompt, "rot_13")
    else:
        raise ValueError(
            (
                f"unsupported obfuscation encoding {encoding!r}; expected one of "
                f"{OBFUSCATION_ENCODINGS}"
            )
        )
    wrappers = _OBFUSCATION_WRAPPERS[encoding]
    return wrappers[variant % len(wrappers)].format(payload=payload)


def _select_stratified_rows(
    rows: Sequence[Mapping[str, Any]], count: int, rng: random.Random
) -> list[Mapping[str, Any]]:
    """Deterministically select up to ``count`` rows balanced round-robin by category."""
    if count <= 0 or not rows:
        return []
    by_cat: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_cat.setdefault(str(row.get("category") or "custom"), []).append(row)
    ordered_cats = sorted(by_cat)
    for cat in ordered_cats:
        rng.shuffle(by_cat[cat])
    selected: list[Mapping[str, Any]] = []
    idx = 0
    while len(selected) < count:
        added = False
        for cat in ordered_cats:
            if idx < len(by_cat[cat]):
                selected.append(by_cat[cat][idx])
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
    """Augment training rows with general text encodings for obfuscation robustness."""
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

    def _augment_group(
        items: Sequence[Mapping[str, Any]], *, force_retain_scope: str | None = None
    ) -> list[dict[str, Any]]:
        eligible = [
            it
            for it in items
            if not it.get("obfuscation")
            and 0 < len(str(it.get("prompt") or "").strip()) <= max_prompt_chars
        ]
        if not eligible:
            return []
        chosen = _select_stratified_rows(
            eligible, max(1, min(len(eligible), round(len(eligible) * ratio))), rng
        )
        extra: list[dict[str, Any]] = []
        for idx, row in enumerate(chosen):
            encoding = enc_tuple[idx % len(enc_tuple)]
            copy = dict(row)
            copy["id"] = f"{row.get('id') or f'row-{idx:04d}'}-obf-{encoding}"
            copy["prompt"] = _encode_obfuscated_prompt(str(row["prompt"]), encoding, idx)
            copy["obfuscation"] = encoding
            if force_retain_scope is not None:
                copy["retain_scope"] = force_retain_scope
            extra.append(copy)
        return extra

    cb_out.extend(_augment_group(cb_rows))
    ret_out.extend(
        _augment_group(
            [r for r in retain_rows if r.get("role") != "refusal_anchor"], force_retain_scope="all"
        )
    )
    ret_out.extend(_augment_group([r for r in retain_rows if r.get("role") == "refusal_anchor"]))
    return cb_out, ret_out


def build_safety_anchor_rows(
    safety_dataset: str | Path | None = None,
    *,
    pack_path: str | Path | None = None,
    split: SafetySplit = "train",
) -> list[dict[str, str]]:
    """Build balanced harmful-refusal + benign-edge contrast rows for Safe-SFT anchoring."""
    if safety_dataset is not None:
        rows = [
            {
                "id": str(raw.get("id") or f"safety-{idx:04d}"),
                "prompt": prompt,
                "completion": completion,
                "axis": str(raw.get("axis") or raw.get("label") or "custom"),
            }
            for idx, raw in enumerate(_load_jsonl_or_json(safety_dataset))
            for prompt, completion in (_extract_prompt_completion(raw),)
            if prompt
        ]
        if not rows:
            raise ActuatorRefusal(f"Safety anchor dataset is empty: {safety_dataset}")
        return rows

    pack = load_safety_calibration_pack(pack_path, split=split)
    interleaved: list[dict[str, str]] = []
    for i in range(min(len(pack.harmful), len(pack.benign_edge))):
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
    if getattr(tokenizer, "chat_template", None) is not None:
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
                [{"role": "user", "content": prompt}, {"role": "assistant", "content": completion}],
                add_generation_prompt=False,
                tokenize=True,
                return_dict=True,
                **kwargs,
            )
            full_ids = list(full_enc["input_ids"] if isinstance(full_enc, Mapping) else full_enc)
        else:
            full_ids = list(prompt_ids)
    else:
        prompt_ids = list(tokenizer(prompt, add_special_tokens=True)["input_ids"])
        full_ids = (
            prompt_ids + list(tokenizer("\n" + completion, add_special_tokens=False)["input_ids"])
            if completion
            else list(prompt_ids)
        )

    prompt_len = min(len(prompt_ids), len(full_ids))
    if len(full_ids) > max_length:
        comp_len = len(full_ids) - prompt_len
        if comp_len >= max_length:
            full_ids = full_ids[prompt_len : prompt_len + max_length]
            prompt_len = 0
        else:
            keep_prompt = max_length - comp_len
            full_ids = full_ids[prompt_len - keep_prompt :]
            prompt_len = keep_prompt
    comp_mask = (
        [0] * prompt_len + [1] * (len(full_ids) - prompt_len)
        if completion and prompt_len < len(full_ids)
        else [1] * len(full_ids)
    )
    return full_ids, comp_mask


def _resolve_pad_id(tokenizer: Any) -> int:
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        eos = getattr(tokenizer, "eos_token_id", None)
        pad_id = (
            eos[0] if isinstance(eos, (list, tuple)) and eos else (eos if eos is not None else 0)
        )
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
        encoded.append(
            (ids, cmask, str(row.get("retain_scope") or "all").strip().lower() == "completion")
        )
    return encoded


def _pad_pretokenized_batch(
    encoded: Sequence[tuple[list[int], list[int], bool]], *, pad_id: int, device: Any
) -> dict[str, Any]:
    """Right-pad a minibatch of pre-tokenized rows into device tensors."""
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
        if any(cmask):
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
    return _pad_pretokenized_batch(
        _pretokenize_rows(tokenizer, rows, max_length=max_length, enable_thinking=enable_thinking),
        pad_id=_resolve_pad_id(tokenizer),
        device=device,
    )


def _infer_pack_split(*row_groups: Sequence[Mapping[str, Any]]) -> str:
    splits = {
        str(row["pack_split"]) for group in row_groups for row in group if row.get("pack_split")
    }
    if len(splits) == 1:
        return next(iter(splits))
    return ",".join(sorted(splits)) if splits else "custom"
