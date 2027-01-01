"""Composable sparse attention settings and zero-torch public facade."""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any

from actuator.errors import ActuatorRefusal

ATTN_IMPL_NAME = "actuator_sparse_attn"
SPARSE_ATTN_METHODS = ("sliding_sink", "block_topk", "duo_heads", "quest", "auto", "qsa")
TRAINABLE_SPARSE_METHODS = tuple(m for m in SPARSE_ATTN_METHODS if m != "quest")
VALID_BLOCK_SIZES = (64, 128, 256)
SPARSE_SCORERS = ("mean", "quest_minmax")
_MODS = (
    ("_duo", {"DuoStreamingCache", "calibrate_duo_heads", "load_head_profile"}),
    ("_duo", {"maybe_duo_cache", "model_weights_digest"}),
    ("_backend", {"enable_sparse_attention", "disable_sparse_attention"}),
    ("_backend", {"sparse_attention_stats", "active_sparse_config"}),
)


@contextlib.contextmanager
def scoped_sparse_attention(model: Any, config: Any, *, mode: str = "eval") -> Iterator[Any]:
    from actuator.adapters.sparse_attn import _backend

    with _backend.scoped_sparse_attention(model, config, mode=mode) as handle:
        yield handle


@dataclass(frozen=True)
class SparseAttentionConfig:
    method: str = "block_topk"
    block_size: int = 64
    top_k_blocks: int = 16
    sink_tokens: int = 16
    window_size: int = 512
    sink_blocks: int = 2
    local_blocks: int = 4
    top_p: float | None = None
    skip_first_n_layers: int | None = None
    scorer: str | None = None
    min_sparse_len: int | None = None
    profile_path: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


def normalize_sparse_attention(raw: Any, *, mode: str = "eval", kv_cache: Any = None) -> Any:
    if raw is None or raw is False:
        return None
    from pydantic import ValidationError

    from actuator.recipes.schema.sections import SparseAttentionSpec, _sparse_attn_value

    val = asdict(raw) if isinstance(raw, SparseAttentionConfig) else raw
    val = val.model_dump() if callable(getattr(val, "model_dump", None)) else val
    try:
        data = _sparse_attn_value(val)
        if data is None:
            return None
        cfg = SparseAttentionConfig(**SparseAttentionSpec.model_validate(data).model_dump())
    except (ValueError, ValidationError) as exc:
        msg = exc.errors()[0]["msg"] if isinstance(exc, ValidationError) else str(exc)
        raise ActuatorRefusal(f"Invalid sparse_attention: {msg}") from None
    if kv_cache is not None:
        msg = "Cannot combine kv_cache with sparse_attention."
        raise ActuatorRefusal(msg, code="sparse_attention_with_kv_cache")
    if mode == "train" and cfg.method == "quest":
        raise ActuatorRefusal("`quest` is inference-only.", code="sparse_attention_inference_only")
    if mode == "train" and cfg.method == "duo_heads" and not cfg.profile_path:
        raise ActuatorRefusal("duo_heads requires profile_path.", code="duo_heads_requires_profile")
    return cfg


def resolve_sparse_method(cfg: SparseAttentionConfig, *, has_qsa: bool, mode: str = "train") -> str:
    if cfg.method != "auto":
        return cfg.method
    return "qsa" if has_qsa else ("block_topk" if mode == "train" else "quest")


def __getattr__(name: str) -> Any:
    for sub, names in _MODS:
        if name in names:
            return getattr(importlib.import_module(f"{__name__}.{sub}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
