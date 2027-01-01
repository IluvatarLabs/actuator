"""GGUF shard resolution and header summary (pure stdlib, zero torch); read through ``recipes.traits``."""

from __future__ import annotations

import contextlib
import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.compress._gguf_contracts import GGUF_SHARD_RE, resolve_gguf_shard_paths
from actuator.compress._gguf_io import kv_get, read_gguf_header
from actuator.errors import ActuatorRefusal


def _pos_int(val: Any) -> int | None:
    return int(val) if isinstance(val, int) and not isinstance(val, bool) and val > 0 else None


def _pos_int_of(mapping: Mapping[str, Any], *keys: str) -> int | None:
    return next(filter(None, (_pos_int(mapping.get(key)) for key in keys)), None)


def split_revision(spec: str) -> tuple[str, str | None]:
    """``owner/name@revision`` as its name and revision."""
    name, at, revision = spec.rpartition("@")
    return (name, revision) if (at and name and revision and "@" not in name) else (spec, None)


def is_commit_sha(revision: str | None) -> bool:
    return isinstance(revision, str) and bool(re.fullmatch(r"[0-9a-fA-F]{40}", revision))


def cached_file(repo: str, name: str, revision: str | None = None) -> Path | None:
    """A file of a Hub repository that is in its cache here, also where the library is not."""
    try:
        from huggingface_hub import try_to_load_from_cache

        found = try_to_load_from_cache(repo, name, revision=revision)
        return Path(found) if isinstance(found, str) else None
    except ImportError:
        pass
    env = os.environ
    home = env.get("HF_HOME") or f"{env.get('XDG_CACHE_HOME') or '~/.cache'}/huggingface"
    cache = env.get("HF_HUB_CACHE") or env.get("HUGGINGFACE_HUB_CACHE") or f"{home}/hub"
    folder = Path(os.path.expandvars(cache)).expanduser() / f"models--{repo.replace('/', '--')}"
    commit = revision or "main"
    with contextlib.suppress(OSError):
        commit = (folder / "refs" / commit).read_text(encoding="utf-8").strip() or commit
    path = folder / "snapshots" / commit / name
    return path if path.is_file() else None


_UNREADABLE = (ValueError, TypeError, KeyError, AttributeError, OverflowError)
_BLK_LAYER_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
_MOE_TENSOR_RE = re.compile(r"(?:_exps\.|ffn_(?:gate|up|down|gate_up)\.\d+\.)")
_ATTN_KV_TENSOR_RE = re.compile(
    r"(?:^|\.)(?:attn_k|attn_v|attn_kv|attn_kv_a|attn_k_b|attn_v_b|k_proj|v_proj)\b", re.IGNORECASE
)
_SSM_RECURRENT_TENSOR_RE = re.compile(
    r"(?:^|\.)(?:ssm_|shortconv|linear_attn|delta_net|rwkv_|wkv_|mamba_)", re.IGNORECASE
)
# Tables that words are looked up in, which nothing trains and which need not stand on the GPU.
_FROZEN_TABLES = ("per_layer_token_embd", "embed_tokens_per_layer", "engram.embed")
_FROZEN_TABLES += ("engram_embedding", "ngram_embedding", "ple_embedding")
_GGUF_META = "_actuator_gguf_meta"
_SSM_META_SUFFIXES = ("inner_size", "state_size", "conv_kernel", "group_count", "time_step_rank")
# What a model's config.json calls the values in its header.
_CONFIG_KEYS = {
    "num_hidden_layers": "block_count",
    "hidden_size": "embedding_length",
    "intermediate_size": "feed_forward_length",
    "num_attention_heads": "attention.head_count",
    "num_key_value_heads": "attention.head_count_kv",
    "head_dim": "attention.key_length",
    "num_local_experts": "expert_count",
    "num_experts_per_tok": "expert_used_count",
    "moe_intermediate_size": "expert_feed_forward_length",
    "kv_lora_rank": "attention.kv_lora_rank",
    "ple_ngram_size": "ple.ngram_size",
    "vocab_size": "vocab_size",
}


@dataclass
class GgufSummary:
    """What the header of a GGUF model says: its metadata, and the bytes each part of it takes.

    Layers that only draft tokens are in neither: training and llama-server leave them out.
    """

    arch: str | None = None
    kv_map: dict[str, Any] = field(default_factory=dict)
    non_layer_bytes: int = 0
    frozen_table_bytes: int = 0
    dense_by_layer: Counter[int] = field(default_factory=Counter)
    moe_by_layer: Counter[int] = field(default_factory=Counter)
    attn_layers: set[int] = field(default_factory=set)
    ssm_layers: set[int] = field(default_factory=set)
    has_output_weight: bool = False
    has_vision: bool = False

    @property
    def ssm_only_layers(self) -> set[int]:
        return self.ssm_layers - self.attn_layers

    def kv(self, key: str) -> Any:
        """A metadata value, or nothing where it is not there or cannot be read."""
        try:
            return self.kv_map[key].decode()
        except _UNREADABLE:
            return None

    def kv_int(self, key: str) -> int | None:
        """A count, or the largest one where the header has one for each layer."""
        value = self.kv(key)
        return _pos_int(max(value, default=0) if isinstance(value, list) else value)

    def has_ssm_meta(self) -> bool:
        return any(f"{self.arch}.ssm.{name}" in self.kv_map for name in _SSM_META_SUFFIXES)


def resolve_gguf_shards_strict(
    model_file: str | Path,
    *,
    manifest_paths: Sequence[str | Path] = (),
    check_header: bool = True,
) -> tuple[Path, ...]:
    """Every shard of a GGUF model or of a folder that holds one; a refusal when one is missing."""
    file = Path(model_file).expanduser().absolute()
    shards = resolve_gguf_shard_paths(file)
    if shards and file.is_dir():
        file = next((path for path in shards if GGUF_SHARD_RE.match(path.name)), shards[0])
        shards = resolve_gguf_shard_paths(file)
    why = f"Base GGUF model not found at {file}."
    expected = 1
    numbered = GGUF_SHARD_RE.match(file.name)
    if numbered:
        expected = int(numbered["total"])
    if shards and check_header:
        stated = _pos_int(kv_get(read_gguf_header(shards[0]), "split.count")) or 0
        expected = max(expected, stated, len(manifest_paths))
    if len(shards) >= expected:
        return shards
    if numbered:
        there = {int(GGUF_SHARD_RE.match(path.name)["index"]) for path in shards}
        missing = ", ".join(str(at) for at in range(1, expected + 1) if at not in there)
        why = f"Incomplete multi-shard GGUF {file.name}: missing part {missing} of {expected}."
    elif shards:
        why = f"{file.name} is one of {expected} parts of a model, and its name says no number."
    raise ActuatorRefusal(why, code="incompatible_block", facts={"model_file": str(file)})


def resolve_local_or_cached_gguf_shards(
    model: str | Path, gguf_file: str | None = None
) -> tuple[Path, ...]:
    """The shards of a GGUF model that are on this computer, in a folder or the Hub's cache."""
    found = Path(model).expanduser()
    if found.is_dir() and gguf_file:
        found /= gguf_file
    if gguf_file and not found.exists():
        repo, revision = split_revision(str(model))
        with contextlib.suppress(OSError, ValueError):
            found = cached_file(repo, gguf_file, revision) or found
    if found.is_file() and found.suffix.lower() != ".gguf":
        return ()
    return resolve_gguf_shard_paths(found)


def inspect_gguf_shards(shards: Sequence[Path]) -> GgufSummary:
    """Read the header of every shard."""
    found = GgufSummary()
    headers = [read_gguf_header(shard) for shard in shards]
    for header in reversed(headers):
        found.kv_map.update(header.kv_map)
    found.arch = str(found.kv("general.architecture") or "").strip().lower() or None
    tensors = {tensor.name: tensor for header in reversed(headers) for tensor in header.tensors}
    placed = {name: _BLK_LAYER_RE.match(name) for name in tensors}
    drafts = {int(at[1]) for at in placed.values() if at and "nextn." in at[2]}
    for name, tensor in tensors.items():
        layer = placed[name] and int(placed[name][1])
        if layer is None or layer not in drafts:
            _count_tensor(found, name.lower(), int(tensor.nbytes), layer)
    return found


def _count_tensor(found: GgufSummary, name: str, size: int, layer: int | None) -> None:
    found.has_output_weight |= name == "output.weight"
    found.has_vision |= name.startswith(("v.", "mm.", "visual.", "vision."))
    if any(table in name for table in _FROZEN_TABLES):
        found.frozen_table_bytes += size
        return
    if layer is None:
        found.non_layer_bytes += size
        return
    if _ATTN_KV_TENSOR_RE.search(name):
        found.attn_layers.add(layer)
    elif _SSM_RECURRENT_TENSOR_RE.search(name):
        found.ssm_layers.add(layer)
    held = found.moe_by_layer if _MOE_TENSOR_RE.search(name) else found.dense_by_layer
    held[layer] += size


def gguf_config(shards: Sequence[Path]) -> dict[str, Any]:
    """What a ``config.json`` would say of a packed GGUF model, and the bytes its parts take."""
    s = inspect_gguf_shards(shards)
    said = {name: s.kv_int(f"{s.arch}.{key}") for name, key in _CONFIG_KEYS.items()}
    layers = s.dense_by_layer + s.moe_by_layer
    drafts = s.kv_int(f"{s.arch}.nextn_predict_layers") or 0
    said["num_hidden_layers"] = (said["num_hidden_layers"] or max(layers, default=0) + 1) - drafts
    words = s.kv("tokenizer.ggml.tokens") if said["vocab_size"] is None else None
    if isinstance(words, list):
        said["vocab_size"] = len(words)
    return {
        **{name: value for name, value in said.items() if value is not None},
        "model_type": s.arch,
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": not s.has_output_weight,
        _GGUF_META: {
            "total_bytes": layers.total() + s.non_layer_bytes + s.frozen_table_bytes,
            "non_layer_bytes": s.non_layer_bytes,
            "frozen_table_bytes": s.frozen_table_bytes,
            "layer_bytes": dict(layers),
            "has_vision": s.has_vision,
        },
    }
