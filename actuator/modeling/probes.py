"""Shared model introspection: decoder layers, chat rendering, activation hooks, and LoRA tensors."""

from __future__ import annotations

import inspect
import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal, install_command
from actuator.io.atomic import read_json
from actuator.io.checkpoints import read_safetensors_header

_LOGGER = logging.getLogger(__name__)
_LORA_KEY = re.compile(
    r"(?P<module>.+?)\.(?:lora_(?P<lin>[AB])(?:\.[^.]+)?\.weight"
    r"|lora_embedding_(?P<emb>[AB])(?:\.[^.]+)?(?:\.weight)?)"
)
_TOWERS = re.compile(
    "vision|visual|image|audio|speech|video|encoder|tower|projector|vqmodel|vq_model"
)
_TEXT_EMBEDDINGS = (
    "embed_tokens",
    "wte",
    "embed_in",
    "word_embeddings",
    "tok_embeddings",
    "embeddings",
)
Refusal = type[ActuatorRefusal]


def _in_tower(name: str) -> bool:
    return _TOWERS.search(name.lower()) is not None


def _find_layer_lists(model: Any) -> list[Any]:
    import torch

    try:
        from transformers.modeling_layers import GradientCheckpointingLayer as Checkpointed
    except ImportError:
        Checkpointed = None
    found: dict[str, Any] = {}
    modules = dict(model.named_modules())
    for name, stack in modules.items():
        if not isinstance(stack, torch.nn.ModuleList) or not len(stack) or _in_tower(name):
            continue
        if any(name.startswith(outer) for outer in found):
            continue
        classes = {type(layer) for layer in stack}
        kind = type(stack[0]).__name__ if len(classes) == 1 else ""
        if not kind.endswith("DecoderLayer"):
            parent = modules.get(name.rpartition(".")[0])
            if all(getattr(parent, table, None) is None for table in _TEXT_EMBEDDINGS):
                continue
            shared = Checkpointed and all(issubclass(cls, Checkpointed) for cls in classes)
            if not shared and not kind.endswith(("Block", "Layer")):
                continue
        found[f"{name}." if name else ""] = stack
    return list(found.values())


def discover_decoder_layers(model: Any, *, require: bool = False) -> list[tuple[int, str, Any]]:
    names = {id(m): name for name, m in model.named_modules()}
    layers = {id(layer): layer for stack in _find_layer_lists(model) for layer in stack}
    if require and not layers:
        raise ActuatorRefusal(
            "Could not discover a text decoder layer stack on this model. "
            "Provide a standard causal language model or VLM with a text decoder stack.",
            code="model_unsupported",
            facts={"cause": "no_decoder_layers"},
        )
    return [(at, names[key], layer) for at, (key, layer) in enumerate(layers.items())]


def primary_layer_stack(model: Any) -> tuple[str, Any] | None:
    import torch

    stacks = _find_layer_lists(model) or [
        m
        for name, m in model.named_modules()
        if isinstance(m, torch.nn.ModuleList)
        and len(m)
        and not _in_tower(name)
        and name.rpartition(".")[2].lower() in ("layers", "blocks", "h", "decoder_layers")
    ]
    if not stacks:
        return None
    longest = max(stacks, key=len)
    return next((name, m) for name, m in model.named_modules() if m is longest)


def model_input_device(model: Any, requested: str | None = None) -> Any:
    import torch

    if requested is not None:
        return torch.device(requested)
    table = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    holders = [getattr(table, "weight", None), model, *model.parameters()]
    devices = (getattr(h, "device", None) for h in holders)
    return next((d for d in devices if d is not None and str(d) != "meta"), torch.device("cpu"))


def no_cache_kwargs(module: Any) -> dict[str, Any]:
    try:
        takes = inspect.signature(module.forward).parameters.values()
    except (TypeError, ValueError, AttributeError):
        return {}
    return (
        {"use_cache": False}
        if any(p.name == "use_cache" or p.kind is p.VAR_KEYWORD for p in takes)
        else {}
    )


def reads_thinking(tokenizer_or_template: Any) -> bool:
    template = (
        tokenizer_or_template
        if isinstance(tokenizer_or_template, str)
        else getattr(tokenizer_or_template, "chat_template", None)
    )
    if isinstance(template, dict):
        template = template.get("default")
    if not template:
        return False
    try:
        from transformers.utils.chat_template_utils import _get_template_variables

        return "enable_thinking" in _get_template_variables(template)
    except (ImportError, AttributeError, TypeError, ValueError, RuntimeError):
        return "enable_thinking" in str(template)


def _plain_turn(turn: Mapping[str, Any]) -> str:
    content = turn.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(
            str(p.get("text")) for p in content if isinstance(p, Mapping) and p.get("text")
        )
    text = str(content)
    if turn.get("tool_calls"):
        text = f"{text}\n{json.dumps(turn['tool_calls'], ensure_ascii=False)}".strip()
    role = str(turn.get("role") or "").strip()
    return f"{role}: {text}" if role else text


def _ids(encoded: Any) -> list[int]:
    if isinstance(encoded, Mapping) or hasattr(encoded, "input_ids"):
        encoded = encoded["input_ids"]
    return [int(token) for token in encoded]


def render_chat(
    tokenizer: Any,
    prompt: str | Sequence[Mapping[str, Any]],
    *,
    add_generation_prompt: bool = True,
    tokenize: bool = False,
    thinking: bool | None = None,
    tools: Sequence[Any] | None = None,
    template_kwargs: Mapping[str, Any] | None = None,
    images: Sequence[Any] | None = None,
) -> Any:
    template = getattr(tokenizer, "chat_template", None)
    single = isinstance(prompt, str)
    turns = [{"role": "user", "content": prompt}] if single else [dict(t) for t in prompt]
    if not template and images is None:
        text = prompt if single else "\n".join(map(_plain_turn, turns))
        if add_generation_prompt and not single:
            text += "\nassistant: "
        return _ids(tokenizer(text)) if tokenize else text
    asked = dict(template_kwargs or {}) | {
        "add_generation_prompt": add_generation_prompt,
        "tokenize": tokenize,
    }
    if tools:
        asked["tools"] = list(tools)
    if thinking is not None and reads_thinking(template):
        asked["enable_thinking"] = bool(thinking)
    if images is not None:
        from trl.data_utils import prepare_multimodal_messages

        asked |= {"tokenize": True, "return_dict": True, "return_tensors": "pt"}
        turns = prepare_multimodal_messages(turns, images=list(images))
    try:
        made = tokenizer.apply_chat_template(turns, **asked)
    except TypeError:
        if asked.pop("enable_thinking", None) is None:
            raise
        made = tokenizer.apply_chat_template(turns, **asked)
    return made if images is not None else (_ids(made) if tokenize else str(made))


def chat_assistant_mask(
    tokenizer: Any, turns: Sequence[Mapping[str, Any]], **chat: Any
) -> tuple[list[int], list[int]]:
    chat |= {"add_generation_prompt": False, "tokenize": True}
    ids = render_chat(tokenizer, turns, **chat)
    mask = [0] * len(ids)
    start = 0
    for at, turn in enumerate(turns, start=1):
        end = min(len(render_chat(tokenizer, turns[:at], **chat)), len(ids))
        if str(turn.get("role") or "").strip().lower() == "assistant":
            mask[start:end] = [1] * max(0, end - start)
        start = end
    return ids, mask


def collect_residual_activations(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[Any],
    *,
    layer_entries: Sequence[tuple[int, str, Any]] | None = None,
    token_position: Literal["last_prompt", "mean_prompt"] = "last_prompt",
    batch_size: int = 8,
    max_length: int = 512,
    enable_thinking: bool = False,
    device: str | None = None,
) -> dict[int, Any]:
    import torch
    from torch.nn.utils.rnn import pad_sequence

    if token_position not in ("last_prompt", "mean_prompt"):
        raise ValueError(
            f"token_position must be 'last_prompt' or 'mean_prompt', got {token_position!r}"
        )
    if batch_size < 1 or max_length < 1:
        raise ValueError(f"batch_size ({batch_size}) and max_length ({max_length}) must be >= 1")
    layers = discover_decoder_layers(model) if layer_entries is None else layer_entries
    if not prompts or not layers:
        return {}
    rows = [
        torch.tensor(
            render_chat(tokenizer, p, tokenize=True, thinking=enable_thinking)[:max_length]
        )
        for p in prompts
    ]
    kept: dict[int, list[Any]] = {number: [] for number, _, _ in layers}
    mask: Any = None

    def keep(number: int) -> Any:
        def hook(_layer: Any, _inputs: Any, output: Any) -> None:
            hidden = getattr(output, "last_hidden_state", output)
            hidden = hidden[0] if isinstance(hidden, tuple) else hidden
            if isinstance(hidden, torch.Tensor) and hidden.ndim >= 2:
                m = mask
                if hidden.ndim == 2:
                    hidden = hidden.unsqueeze(0)
                    m = torch.ones(hidden.shape[:2])
                m = m.to(hidden.device)
                if token_position == "last_prompt":
                    vecs = hidden[
                        torch.arange(len(hidden), device=hidden.device),
                        m.long().cumsum(dim=1).argmax(dim=1),
                    ]
                else:
                    w = m.float().unsqueeze(-1)
                    vecs = (hidden.float() * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
                kept[number].append(vecs.detach().to(device="cpu", dtype=torch.float32))

        return hook

    where = model_input_device(model, device)
    training = bool(getattr(model, "training", False))
    model.eval()
    hooks = [layer.register_forward_hook(keep(number)) for number, _, layer in layers]
    try:
        with torch.inference_mode():
            for at in range(0, len(rows), batch_size):
                batch = rows[at : at + batch_size]
                ids = pad_sequence(batch, batch_first=True).to(where)
                mask = pad_sequence([torch.ones_like(r) for r in batch], batch_first=True).to(where)
                model(input_ids=ids, attention_mask=mask, **no_cache_kwargs(model))
    finally:
        for hook in hooks:
            hook.remove()
        model.train(training)
    return {number: torch.cat(vecs) for number, vecs in kept.items() if vecs}


def extract_contrast_means(
    model: Any,
    tokenizer: Any,
    pos_prompts: Sequence[Any],
    neg_prompts: Sequence[Any],
    *,
    layer_entries: Sequence[tuple[int, str, Any]] | None = None,
    **how: Any,
) -> tuple[dict[int, Any], dict[int, float], dict[int, float]]:
    directions: dict[int, Any] = {}
    scores: dict[int, float] = {}
    gaps: dict[int, float] = {}
    if not pos_prompts or not neg_prompts:
        return directions, scores, gaps
    states = collect_residual_activations(
        model, tokenizer, [*pos_prompts, *neg_prompts], layer_entries=layer_entries, **how
    )
    for number, vectors in states.items():
        pos = vectors[: len(pos_prompts)]
        neg = vectors[len(pos_prompts) :]
        apart = pos.mean(dim=0) - neg.mean(dim=0)
        length = float(apart.norm())
        if not 1e-8 < length < math.inf:
            continue
        unit = apart / length
        spread = [float((side @ unit).var(unbiased=False)) for side in (pos, neg)]
        gap = float((pos @ unit).mean() - (neg @ unit).mean())
        score = gap / math.sqrt(0.5 * sum(spread) + 1e-8)
        directions[number] = unit
        gaps[number] = gap
        scores[number] = score if math.isfinite(score) else 0.0
    return directions, scores, gaps


def strip_peft_prefix(module_name: str) -> str:
    while module_name.startswith("base_model.model."):
        module_name = module_name.removeprefix("base_model.model.")
    return module_name.removeprefix("base_model.")


def match_lora_pattern(module_name: str, pattern_map: Mapping[str, Any] | None) -> Any | None:
    patterns = pattern_map or {}
    short = strip_peft_prefix(module_name)
    for name in (short, module_name, short.removeprefix("model.")):
        if name in patterns:
            return patterns[name]
    for pattern, value in patterns.items():
        try:
            found = re.fullmatch(rf"(?:.*\.)?(?:{pattern})", module_name) is not None
        except re.error:
            found = f".{module_name}".endswith(f".{pattern}")
        if found:
            return value
    return None


def resolve_lora_scale(
    module_name: str, cfg: Mapping[str, Any], actual_rank: int, *, strict_rank: bool = False
) -> tuple[int, float, float]:
    declared = match_lora_pattern(module_name, cfg.get("rank_pattern"))
    facts = {"module": module_name, "actual_rank": actual_rank}
    if strict_rank and actual_rank <= 0:
        raise ActuatorRefusal(
            f"LoRA tensor for {module_name!r} has invalid rank {actual_rank}.",
            code="incompatible_block",
            facts=facts,
        )
    if strict_rank and declared is not None and int(declared) != actual_rank:
        raise ActuatorRefusal(
            f"LoRA rank mismatch for {module_name!r}: declared {int(declared)} != weight {actual_rank}.",
            code="incompatible_block",
            facts={**facts, "declared_rank": int(declared)},
        )
    rank = actual_rank if strict_rank else int(declared or actual_rank or cfg.get("r") or 1)
    alpha = match_lora_pattern(module_name, cfg.get("alpha_pattern"))
    alpha = float(cfg.get("lora_alpha", rank) if alpha is None else alpha)
    return rank, alpha, alpha / (math.sqrt(rank) if cfg.get("use_rslora") else rank)


def parse_lora_key(key: str) -> tuple[str, Literal["A", "B"], bool] | None:
    match = _LORA_KEY.fullmatch(key)
    if match is None:
        return None
    side: Any = match["lin"] or match["emb"]
    return match["module"], side, match["lin"] is None


def extract_lora_pairs(
    tensors: Mapping[str, Any], *, source: str | Path = "", error_cls: Refusal = ActuatorRefusal
) -> tuple[dict[str, tuple[str, Any, Any]], dict[str, Any]]:
    halves: dict[str, dict[str, tuple[str, Any]]] = {"A": {}, "B": {}}
    other: dict[str, Any] = {}
    for key, tensor in tensors.items():
        parsed = parse_lora_key(key)
        if parsed is None:
            other[key] = tensor
            continue
        module, side, embedding = parsed
        if module in halves[side]:
            raise error_cls(
                f"Multiple lora_{'embedding_' if embedding else ''}{side} tensors for {module!r} "
                f"in {source}; save a single active adapter per directory before composing."
            )
        halves[side][module] = ("embedding" if embedding else "linear", tensor)
    no_b = sorted(halves["A"].keys() - halves["B"].keys())[:5]
    no_a = sorted(halves["B"].keys() - halves["A"].keys())[:5]
    if no_b or no_a:
        raise error_cls(
            f"Unpaired LoRA weights in {source}: missing B for {no_b}, missing A for {no_a}."
        )
    pairs: dict[str, tuple[str, Any, Any]] = {}
    for module, (kind, a) in sorted(halves["A"].items()):
        other_kind, b = halves["B"][module]
        if kind != other_kind:
            raise error_cls(
                f"Mismatched LoRA tensor kind for {module} in {source}: {kind} vs {other_kind}."
            )
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise error_cls(
                f"Invalid LoRA shapes for {module} in {source}: A={tuple(a.shape)}, B={tuple(b.shape)}."
            )
        pairs[module] = (kind, a, b)
    return pairs, other


def _numpy_tensors(path: Path, error_cls: Refusal) -> dict[str, Any]:
    import numpy as np
    import safetensors

    try:
        entries = safetensors.deserialize(path.read_bytes())
    except Exception as exc:
        raise error_cls(
            f"Could not read safetensors file {path}: {exc}",
            code="incompatible_block",
            facts={"path": str(path)},
        ) from exc
    tensors: dict[str, Any] = {}
    for name, entry in entries:
        dtype = str(entry["dtype"]).upper()
        stored = {"F32": "<f4", "F16": "<f2", "F64": "<f8", "BF16": "<u2"}.get(dtype)
        if stored is None:
            raise error_cls(
                f"Unsupported safetensors dtype {dtype!r} for LoRA tensor {name!r}.",
                code="incompatible_block",
                facts={"tensor": name, "dtype": dtype},
            )
        values = np.frombuffer(entry["data"], dtype=stored).reshape(entry["shape"])
        if dtype == "BF16":
            values = (values.astype("<u4") << 16).view("<f4")
        tensors[name] = np.array(values, dtype=np.float32)
    return tensors


def load_lora_tensors(
    adapter_dir: str | Path,
    *,
    framework: Literal["pt", "numpy"] = "pt",
    allow_bin: bool = True,
    error_cls: Refusal = ActuatorRefusal,
) -> tuple[dict[str, Any], Path]:
    root = Path(adapter_dir).expanduser()
    whole = root / "adapter_model.safetensors"
    pickled = root / "adapter_model.bin"
    path = pickled if allow_bin and pickled.is_file() and not whole.is_file() else whole
    if not path.is_file():
        raise error_cls(
            f"Adapter directory {root} contains neither adapter_model.safetensors nor adapter_model.bin.",
            code="incompatible_block",
            facts={"adapter_dir": str(root)},
        )
    if path == whole and framework == "numpy":
        return _numpy_tensors(path, error_cls), path
    try:
        import torch
        from safetensors.torch import load_file
    except ModuleNotFoundError as exc:
        cmd = install_command("trl")
        raise error_cls(
            f"Reading {path.name} needs {'PyTorch' if path == pickled else 'safetensors'} "
            f"({exc.name} is missing): run {cmd}.",
            code="engine_missing",
            facts={"part": "torch" if path == pickled else "safetensors"},
            remedies=({"command": cmd},),
        ) from exc
    if path == whole:
        return load_file(path, device="cpu"), path
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, Mapping):
        raise error_cls(
            f"Expected state dict in {path}, got {type(loaded).__name__}.",
            code="incompatible_block",
        )
    if framework == "numpy":
        return {str(k): t.float().numpy() for k, t in loaded.items()}, path
    return dict(loaded), path


def index_safetensors_dir(weights_dir: Path) -> dict[str, Path]:
    index = read_json(weights_dir / "model.safetensors.index.json") or {}
    listed = index.get("weight_map")
    if isinstance(listed, Mapping):
        there = {
            str(k): weights_dir / str(f)
            for k, f in listed.items()
            if (weights_dir / str(f)).is_file()
        }
        if there:
            return there
    single = weights_dir / "model.safetensors"
    found: dict[str, Path] = {}
    for shard in [single] if single.is_file() else sorted(weights_dir.glob("*.safetensors")):
        try:
            found |= dict.fromkeys(read_safetensors_header(shard).tensors, shard)
        except ActuatorRefusal as exc:
            _LOGGER.debug("Skipping unreadable safetensors file %s: %s", shard, exc)
    return found
