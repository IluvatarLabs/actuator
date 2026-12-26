"""The compressed KV cache's settings, readable without PyTorch; the cache is in :mod:`._kv_layers`."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Sequence
from typing import Any

from actuator.errors import ActuatorRefusal

ATTN_IMPL_NAME = "actuator_compressed_kv"
KV_CACHE_MODES: tuple[str, ...] = ("int4", "int3")
_OFF = frozenset({"none", "off", "false", ""})
_WITH_TORCH = (
    "enable_compressed_kv_attention",
    "model_uses_compressed_kv_attention",
    "register_compressed_kv_attention",
    "restore_attn_implementation",
    "scoped_compressed_kv_attention",
)


class _CompressedKVCacheMeta(type):
    def __call__(
        cls,
        mode: str | None = None,
        *,
        bits: int | None = None,
        model: Any = None,
        config: Any = None,
        sink_tokens: int = 4,
        recent_tokens: int = 64,
        block_size: int = 64,
        whiten: bool = True,
        rotate: bool = True,
        fused: bool | None = None,
    ) -> Any:
        opts = {
            "bits": bits,
            "model": model,
            "config": config,
            "sink_tokens": sink_tokens,
            "recent_tokens": recent_tokens,
            "block_size": block_size,
            "whiten": whiten,
            "rotate": rotate,
            "fused": fused,
        }
        resolve_kv_cache_settings(mode, **opts)
        from actuator.adapters.inference import _kv_layers

        return _kv_layers.CompressedKVCache(mode, **opts)

    def __instancecheck__(cls, instance: Any) -> bool:
        mod = sys.modules.get("actuator.adapters.inference._kv_layers")
        impl = getattr(mod, "CompressedKVCache", None) if mod is not None else None
        return (impl is not None and isinstance(instance, impl)) or super().__instancecheck__(
            instance
        )

    def __subclasscheck__(cls, subclass: type) -> bool:
        mod = sys.modules.get("actuator.adapters.inference._kv_layers")
        impl = getattr(mod, "CompressedKVCache", None) if mod is not None else None
        return (impl is not None and issubclass(subclass, impl)) or super().__subclasscheck__(
            subclass
        )


class CompressedKVCache(metaclass=_CompressedKVCacheMeta):
    """Opt-in 4-bit (``"int4"``) or 3-bit (``"int3"``) KV cache; loads PyTorch only when used."""

    @classmethod
    def for_model(
        cls,
        model: Any,
        mode: str | None = None,
        *,
        bits: int | None = None,
        sink_tokens: int = 4,
        recent_tokens: int = 64,
        block_size: int = 64,
        whiten: bool = True,
        rotate: bool = True,
        fused: bool | None = None,
    ) -> Any:
        """Validate settings, build a cache for ``model``, then enable packed attention unless ``fused=False``."""
        opts = {
            "bits": bits,
            "sink_tokens": sink_tokens,
            "recent_tokens": recent_tokens,
            "block_size": block_size,
            "whiten": whiten,
            "rotate": rotate,
            "fused": fused,
        }
        resolve_kv_cache_settings(mode, model=model, **opts)
        from actuator.adapters.inference import _kv_layers

        return _kv_layers.CompressedKVCache.for_model(model, mode, **opts)

    @classmethod
    def from_mode(
        cls,
        mode: str = "int4",
        *,
        model: Any = None,
        config: Any = None,
        sink_tokens: int = 4,
        recent_tokens: int = 64,
        block_size: int = 64,
        whiten: bool = True,
        rotate: bool = True,
        fused: bool | None = None,
    ) -> Any:
        """Construct a compressed KV cache from a mode string (``"int4"`` or ``"int3"``)."""
        return cls(
            mode,
            model=model,
            config=config,
            sink_tokens=sink_tokens,
            recent_tokens=recent_tokens,
            block_size=block_size,
            whiten=whiten,
            rotate=rotate,
            fused=fused,
        )

    @staticmethod
    def enable(model: Any) -> str | None:
        from actuator.adapters.inference import _kv_layers

        return _kv_layers.enable_compressed_kv_attention(model)

    @staticmethod
    def restore(model: Any, prev: str | None) -> None:
        from actuator.adapters.inference import _kv_layers

        _kv_layers.restore_attn_implementation(model, prev)


def __getattr__(name: str) -> Any:
    if name not in _WITH_TORCH:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from actuator.adapters.inference import _kv_layers

    return getattr(_kv_layers, name)


def normalize_kv_cache_mode(mode: Any) -> str | None:
    if mode is None:
        return None
    if isinstance(mode, bool) or not isinstance(mode, str):
        raise ActuatorRefusal(f"--kv-cache {mode!r}: choose 'int4', 'int3', or 'none'.")
    cleaned = mode.strip().lower()
    if cleaned in _OFF:
        return None
    if cleaned in KV_CACHE_MODES:
        return cleaned
    raise ActuatorRefusal(f"--kv-cache {mode!r}: unsupported; choose 'int4', 'int3', or 'none'.")


def resolve_kv_cache_settings(
    mode: Any = None,
    *,
    bits: Any = None,
    model: Any = None,
    config: Any = None,
    sink_tokens: Any = 4,
    recent_tokens: Any = 64,
    block_size: Any = 64,
    whiten: Any = True,
    rotate: Any = True,
    fused: Any = None,
) -> tuple[int, bool]:
    del config
    norm = normalize_kv_cache_mode(mode)
    if mode is not None and norm is None:
        raise ActuatorRefusal(
            f"CompressedKVCache(mode={mode!r}) disables KV compression; omit "
            "CompressedKVCache or choose mode='int4' or mode='int3'."
        )
    if bits is not None and (
        isinstance(bits, bool) or not isinstance(bits, int) or bits not in (3, 4)
    ):
        raise ActuatorRefusal(
            f"bits={bits!r}: unsupported KV cache quantization bits; expected 3 or 4."
        )
    if norm is not None:
        resolved_bits = 4 if norm == "int4" else 3
        if bits is not None and bits != resolved_bits:
            raise ActuatorRefusal(
                f"Conflicting KV cache settings: mode={norm!r} uses {resolved_bits}-bit "
                f"quantization, but bits={bits} was also passed."
            )
    else:
        resolved_bits = 4 if bits is None else bits
    least = {"sink_tokens": 0, "recent_tokens": 0, "block_size": 1}
    for name, given in zip(least, (sink_tokens, recent_tokens, block_size)):
        if isinstance(given, bool) or not isinstance(given, int) or given < least[name]:
            raise ActuatorRefusal(f"{name}={given!r}: give an integer >= {least[name]}.")
    for name, given in (("whiten", whiten), ("rotate", rotate)):
        if not isinstance(given, bool):
            raise ActuatorRefusal(f"{name}={given!r}: expected True or False.")
    if fused is not None and not isinstance(fused, bool):
        raise ActuatorRefusal(f"fused={fused!r}: expected True, False, or None.")
    if fused is True and model is None:
        raise ActuatorRefusal(
            "CompressedKVCache(..., fused=True) requires passing model=... or using "
            "CompressedKVCache.for_model(model, ...) so fused Triton decode only runs on "
            "verified attention modules."
        )
    return resolved_bits, (fused is not False) and (model is not None)


def partition_equal_length_groups(
    sequences: Sequence[Sequence[int]],
    *,
    max_group_size: int | None = None,
    by_identity: bool = False,
) -> list[list[int]]:
    """Indices of ``sequences`` grouped by length (or by content), so no group needs padding."""
    most = len(sequences) if max_group_size is None else max(1, int(max_group_size))
    groups: list[list[int]] = []
    filling: dict[Any, list[int]] = {}
    for at, sequence in enumerate(sequences):
        key = tuple(sequence) if by_identity else len(sequence)
        group = filling.get(key)
        if group is None or len(group) >= most:
            group = filling[key] = []
            groups.append(group)
        group.append(at)
    return groups


def cache_generate_kwarg(model: Any = None) -> str:
    """The argument that takes a cache: ``cache`` from transformers 5.24, ``past_key_values`` before."""
    from transformers.generation.utils import GenerationMixin

    prepare = getattr(model, "prepare_inputs_for_generation", None)
    if not callable(prepare):
        prepare = GenerationMixin.prepare_inputs_for_generation
    names = inspect.signature(prepare).parameters
    return "past_key_values" if "past_key_values" in names else "cache"
