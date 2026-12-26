"""A model's weights as one list of parts, from its config or from its safetensors header."""

from __future__ import annotations

import functools
import json
import math
import re
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.recipes.gguf_header import _GGUF_META, _pos_int_of, cached_file
from actuator.recipes.memory.lora_targets import is_excluded_lora_target_name
from actuator.recipes.schema import hub_source
from actuator.recipes.traits import (
    _EXPERT_COUNT_KEYS,
    Unavailable,
    _is_offline,
    read_model_config,
    stored_as,
    text_config,
)

DTYPE_BYTES = {"float32": 4, "bfloat16": 2, "float16": 2}
COUNTED = "_actuator_counted"
_HEADER_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2}
_HEADER_DTYPES = {"F32": "float32", "BF16": "bfloat16", "F16": "float16"}
_BNB_STATE = ".quant_state.bitsandbytes__"
# How weights may be packed whose number the header of their files tells.
_COUNTED_IN = ("", "nf4", "mxfp4")
_WEIGHT_FILES = (
    ("model.safetensors.index.json", "model.safetensors"),
    ("pytorch_model.bin.index.json", "pytorch_model.bin"),
)
_NAMES = {
    "vocab": ("vocab_size",),
    "hidden": ("hidden_size", "n_embd", "d_model"),
    "layers": ("num_hidden_layers", "n_layer", "num_layers"),
    "heads": ("num_attention_heads", "n_head"),
    "inner": ("intermediate_size", "n_inner", "ffn_dim", "d_ff"),
    "experts": _EXPERT_COUNT_KEYS,
    "routed": ("moe_intermediate_size",),
    "shared": ("n_shared_experts", "num_shared_experts"),
    "dense": ("first_k_dense_replace",),
    "chosen": ("num_experts_per_tok", "top_k"),
    "extra": ("hidden_size_per_layer_input",),
    "extra_vocab": ("vocab_size_per_layer_input",),
}


@dataclass(frozen=True)
class Part:
    """One module's weight, ``times`` over; ``sides`` are its input and output widths.

    ``kind`` is linear, expert (a routed one), other, or tied (a head that is the embedding).
    """

    name: str
    count: int
    kind: str = "other"
    sides: tuple[int, int] | None = None
    times: int = 1
    leaf: str = ""

    @property
    def features(self) -> int:
        return self.times * sum(self.sides or ())


@dataclass(frozen=True)
class Flow:
    """What one token's activations pass through, as the config declares it."""

    heads: int
    active: int
    per_layer_input: int
    adapted_in: int


@dataclass(frozen=True)
class Layout:
    """The parts of a model, its sizes, and how its checkpoint is stored."""

    parts: tuple[Part, ...]
    vocab: int
    hidden: int
    layers: int
    dtype: str
    model_type: str
    architectures: str
    stored4: bool
    mxfp4: bool
    flow: Flow | None

    @functools.cached_property
    def counts(self) -> Counter[str]:
        total: Counter[str] = Counter()
        for part in self.parts:
            total[part.kind] += part.count
        return total

    @property
    def parameters(self) -> int:
        return self.counts.total() - self.counts["tied"]

    @property
    def embedding(self) -> int:
        return self.vocab * self.hidden

    @property
    def largest(self) -> int:
        """The parameters of the largest layer an adapter can train."""
        layers = (p.count // p.times for p in self.parts if p.kind in ("linear", "expert"))
        return max(layers, default=0)

    @functools.cached_property
    def modules(self) -> Counter[str]:
        total: Counter[str] = Counter()
        for part in self.parts:
            total[part.name] += part.count
        return total

    @functools.cached_property
    def expert_features(self) -> Counter[str]:
        total: Counter[str] = Counter()
        for part in self.parts:
            named = is_excluded_lora_target_name(part.name, freeze_moe_router=False)
            if part.kind == "expert" and part.sides and not named:
                total[part.leaf] += part.features
        return total


def stored_quantization(config: Mapping[str, Any]) -> str | None:
    """``nf4`` for a checkpoint that bitsandbytes packed in 4 bits."""
    return "nf4" if stored_as(config).method == "nf4" else None


def _trainable(config: Mapping[str, Any], engine: str | None) -> None:
    """Raise for a checkpoint stored in a form that no run trains from."""
    method = stored_as(config).method
    if method == "mlx" and engine != "mlx":
        raise Unavailable(
            "the checkpoint is stored in MLX quantized format, which only training.engine: mlx "
            "trains from"
        )
    if method not in (*_COUNTED_IN, "mlx"):
        raise Unavailable(
            f"the checkpoint is stored quantized ({method}), which the run does not train from"
        )


def _dtype(text: Mapping[str, Any]) -> Any:
    return text.get("dtype") or text.get("torch_dtype")


# What its tensors are: stated by the header of its weight files, or worked out from its config

Tensor = tuple[str, str, tuple[int, ...]]


def _attention(text: Mapping[str, Any], at: int, hidden: int, heads: int) -> dict[str, Any]:
    """The projections of layer ``at``, whose heads a model may size layer by layer."""
    kinds = text.get("layer_types") or ()
    own = (text.get("per_layer_config") or {}).get(str(at)) or {}
    if not own and at < len(kinds) and kinds[at] == "full_attention":
        # Gemma 4 as transformers wrote it before it said this for each layer.
        named = {"head_dim": "global_head_dim", "num_key_value_heads": "num_global_key_value_heads"}
        own = {name: text[old] for name, old in named.items() if text.get(old)}
    sizes = {**text, **own}
    head = _pos_int_of(sizes, "head_dim") or max(hidden // heads, 1)
    keys = (_pos_int_of(sizes, "num_key_value_heads", "num_kv_heads") or heads) * head
    into = {"k_proj": (keys, hidden), "v_proj": (keys, hidden), "o_proj": (hidden, heads * head)}
    return {"q_proj": (heads * head, hidden), **into}


def _worked_out(text: Mapping[str, Any], size: Mapping[str, int]) -> Iterator[Tensor]:
    """The tensors of a common decoder of this config, named and shaped as transformers has them."""
    hidden = size["hidden"]
    vocab = size["vocab"]
    extra = size["extra"]
    dtype = {name: raw for raw, name in _HEADER_DTYPES.items()}[_dtype(text) or "float32"]

    def mlp(at: str, inner: int, *stack: int) -> Iterator[Tensor]:
        ends = "" if stack else ".weight"
        for leaf in ("gate_proj", "up_proj", "down_proj"):
            shape = (hidden, inner) if leaf == "down_proj" else (inner, hidden)
            yield f"{at}.{leaf}{ends}", dtype, (*stack, *shape)

    yield "model.embed_tokens.weight", dtype, (vocab, hidden)
    yield "model.norm.weight", dtype, (hidden,)
    if extra:
        wide = extra * size["layers"]
        table = (size["extra_vocab"] or vocab, wide)
        yield "model.embed_tokens_per_layer.weight", dtype, (math.prod(table),)
    for i in range(size["layers"]):
        at = f"model.layers.{i}"
        for leaf, shape in _attention(text, i, hidden, size["heads"]).items():
            yield f"{at}.self_attn.{leaf}.weight", dtype, shape
        if i < size["dense"]:
            yield from mlp(f"{at}.mlp", size["inner"])
        else:
            yield from mlp(f"{at}.mlp.experts", size["routed"], size["experts"])
            if size["shared"]:
                yield from mlp(f"{at}.mlp.shared_experts", size["shared"] * size["routed"])
        yield f"{at}.input_layernorm.weight", dtype, (hidden,)
        yield f"{at}.post_attention_layernorm.weight", dtype, (hidden,)
        if extra:
            yield f"{at}.per_layer_input_gate.weight", dtype, (extra, hidden)
            yield f"{at}.per_layer_projection.weight", dtype, (hidden, extra)
    if not text.get("tie_word_embeddings"):
        yield "lm_head.weight", dtype, (vocab, hidden)


def _flow(text: Mapping[str, Any], size: Mapping[str, int]) -> Flow:
    hidden = size["hidden"]
    inner = size["inner"]
    layers = [_attention(text, at, hidden, size["heads"]) for at in range(size["layers"])]
    active = 2 * inner if text.get("use_double_wide_mlp") else inner
    if size["experts"]:
        routed = ((size["chosen"] or 2) + size["shared"]) * size["routed"]
        active = max(routed, inner if size["dense"] else 0)
    queries = max(layer["q_proj"][0] for layer in layers)
    return Flow(
        heads=queries,
        active=active,
        per_layer_input=size["extra"],
        adapted_in=5 * hidden + queries + (active if size["experts"] else inner),
    )


def _sizes(text: Mapping[str, Any]) -> dict[str, int]:
    size = {name: _pos_int_of(text, *keys) or 0 for name, keys in _NAMES.items()}
    size["inner"] = size["inner"] or size["routed"] or 4 * size["hidden"]
    size["routed"] = size["routed"] or size["inner"]
    size["dense"] = min(size["dense"], size["layers"]) if size["experts"] else size["layers"]
    return size


def _is_told(text: Mapping[str, Any], size: Mapping[str, int]) -> bool:
    """Whether the config alone says what a plain decoder's activations pass through."""
    needs = ("vocab", "hidden", "layers", "heads")
    return all(size[name] for name in needs) and (_dtype(text) or "float32") in DTYPE_BYTES


def _part(tensor: Tensor, names: set[str], vocab: int) -> Part | None:
    """A tensor as a part, those in 4 bits by what they unpack to, or none for their states."""
    name, dtype, shape = tensor
    count = math.prod(shape)
    module, _, leaf = name.rpartition(".")
    stem, _, suffix = name.rpartition("_")
    kind = "expert" if ".experts." in name else "linear"
    if ".weight." in name or (suffix == "scales" and f"{stem}_blocks" in names):
        return None
    if f"{name}{_BNB_STATE}nf4" in names or f"{name}{_BNB_STATE}fp4" in names:
        return Part(module, count * _HEADER_BYTES.get(dtype, 1) * 2, "linear")
    if suffix == "blocks" and f"{stem}_scales" in names:
        stack, rows, blocks, _ = shape if len(shape) == 4 else (1, 0, 0, 0)
        leaf = leaf.removesuffix("_blocks")
        return Part(module, count * 2, kind, (rows, blocks * 32), stack, leaf)
    if name.endswith("bias") or vocab in shape or len(shape) not in (2, 3):
        return Part(module, count)
    sides = shape[-2:][::-1]
    if kind == "expert" and len(shape) == 3:
        return Part(module, count, kind, sides, shape[0], leaf)
    if len(shape) == 3:
        return Part(module, count)
    return Part(module, count, kind, sides, 1, module.rpartition(".")[2])


def _counted(config: Mapping[str, Any], tensors: Sequence[Tensor]) -> Layout:
    names = {name for name, _, _ in tensors}
    text = text_config(config)
    size = _sizes(text)
    flat = [shape for _, _, shape in tensors if len(shape) == 2]
    if not size["vocab"] or not size["hidden"]:  # the largest table holds the words
        size["vocab"], size["hidden"] = max(flat, key=math.prod, default=(0, 0))
    parts = [p for p in (_part(t, names, size["vocab"]) for t in tensors) if p is not None]
    stored: Counter[str] = Counter()
    for _, dtype, shape in tensors:
        stored[_HEADER_DTYPES.get(dtype, "")] += math.prod(shape)
    del stored[""]
    declared = _dtype(text)
    dtype = declared if declared in DTYPE_BYTES else next(iter(stored.most_common(1)), (None,))[0]
    if dtype is None or not parts:
        raise Unavailable("its safetensors header holds no floating-point weights it counts")
    words = sorted((size["vocab"], size["hidden"]))
    alone = sum(sorted(shape) == words for shape in flat) == 1
    tied = alone or text.get("tie_word_embeddings")
    if tied and not any(n.endswith("lm_head.weight") for n in names):
        parts.append(Part("lm_head", math.prod(words), "tied"))
    numbered = (re.match(r"(.*?)\.(\d+)\.", name) for name in names)
    return Layout(
        parts=tuple(parts),
        vocab=size["vocab"],
        hidden=size["hidden"],
        layers=size["layers"] or 1 + max((int(m[2]) for m in numbered if m), default=0),
        dtype=dtype,
        model_type=str(text.get("model_type") or "").strip().lower(),
        architectures=" ".join(config.get("architectures") or ()),
        stored4=stored_quantization(config) is not None,
        mxfp4=stored_as(config).method == "mxfp4",
        flow=_flow(text, size) if _is_told(text, size) else None,
    )


def layout(config: Mapping[str, Any], *, engine: str | None = None) -> Layout:
    """``config``'s weights; raises :class:`Unavailable` when they cannot be told or trained."""
    _trainable(config, engine)
    if COUNTED in config:
        return config[COUNTED]
    text = text_config(config)
    size = _sizes(text)
    if not _is_told(text, size):
        raise Unavailable(
            "the config lacks standard transformer dimensions "
            "(vocab_size, hidden_size, num_hidden_layers, num_attention_heads) or a readable dtype"
        )
    return _counted(config, tuple(_worked_out(text, size)))


def read_config(
    model: str, *, read_hub: bool = True, gguf_file: str | None = None
) -> dict[str, Any]:
    """The model's config, with its weights counted from the header where the config hides them."""
    config = read_model_config(model, read_hub=read_hub, gguf_file=gguf_file)
    method = stored_as(config).method
    if _GGUF_META in config or method not in _COUNTED_IN:
        return config
    pictured = ("vision_config", "audio_config", "visual_config")
    hides = method == "mxfp4" or any(isinstance(config.get(key), Mapping) for key in pictured)
    text = text_config(config)
    if not hides and _is_told(text, _sizes(text)):
        return config
    try:
        return {**config, COUNTED: _counted(config, _tensors(model, read_hub=read_hub))}
    except Unavailable:
        return config


@functools.cache
def _tensors(model: str, read_hub: bool = True) -> tuple[Tensor, ...]:
    try:
        from huggingface_hub import get_local_safetensors_metadata, get_safetensors_metadata
        from huggingface_hub.errors import NotASafetensorsRepoError, SafetensorsParsingError
    except ImportError:
        raise Unavailable("huggingface_hub is not installed") from None
    from actuator.errors import as_refusal

    local = Path(model).expanduser()
    repo, revision = (str(local), None) if local.is_dir() else hub_source(model)
    folder = local if local.is_dir() else _cached_snapshot(repo, revision, _WEIGHT_FILES[:1])
    if folder is None and (not read_hub or _is_offline()):
        raise Unavailable(f"{repo}'s weights are not in the Hugging Face cache to count")
    try:
        header = (
            get_local_safetensors_metadata(folder)
            if folder is not None
            else get_safetensors_metadata(repo, revision=revision)
        )
    except (NotASafetensorsRepoError, SafetensorsParsingError, OSError, ValueError) as exc:
        raise Unavailable(f"{repo}'s safetensors header could not be read ({exc})") from None
    except Exception as exc:
        if getattr(as_refusal(exc), "code", None) not in ("hub_unreachable", "offline_missing"):
            raise
        raise Unavailable(f"the Hub could not be reached for {repo}'s weights") from None
    return tuple(
        (name, info.dtype, tuple(info.shape))
        for f in header.files_metadata.values()
        for name, info in f.tensors.items()
    )


def _cached_snapshot(
    repo: str, revision: str | None, names: Sequence[tuple[str, str]] = _WEIGHT_FILES
) -> Path | None:
    for index, single in names:
        found = cached_file(repo, index, revision)
        if found is not None:
            try:
                files = set(json.loads(found.read_bytes())["weight_map"].values())
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                return None
            whole = files and all(cached_file(repo, f, revision) for f in files)
            return found.parent if whole else None
        found = cached_file(repo, single, revision)
        if found is not None:
            return found.parent
    return None


def downloaded(model: str) -> bool:
    """Whether ``model`` is a local folder, or its weight files are all in the Hub cache."""
    return Path(model).expanduser().is_dir() or _cached_snapshot(*hub_source(model)) is not None
