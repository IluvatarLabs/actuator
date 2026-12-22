"""Clean-room, model-agnostic compressed KV cache for local Hugging Face generation.

Provides strictly opt-in 4-bit (``int4``) and 3-bit (``int3``) key/value compression
with online per-channel centering + diagonal whitening and deterministic per-layer
orthogonal Randomized Walsh-Hadamard rotation (WRHT), exact native-precision attention
sink and recent-tail protection, and fused zero-point-factored Triton Split-K decode
attention on CUDA. Pure stdlib + ``actuator.errors`` at import time.
"""

from __future__ import annotations

import ast
import contextlib
import inspect
import logging
import sys
import textwrap
import threading
from collections.abc import Iterator, Sequence
from typing import Any

from actuator.adapters.inference._kv_layers import (
    _CACHE_CLASSES,
    _build_cache_classes,
    _extract_decoder_config,
)
from actuator.adapters.inference._kv_quant import (
    _DEFAULT_RHT_SEED,
    _FP16_DOT_Q_MAX_ABS,
    _FP16_MAX,
    _THREE_BIT_GAUSSIAN_RMS_CLIP,
    _WHITEN_STD_FLOOR,
    _build_hadamard_matrix,
    _build_layer_rht_matrices,
    _coerce_int,
    _is_power_of_two,
    _next_power_of_two,
    _use_fp16_dot,
    dequantize_unpack_int3,
    dequantize_unpack_int4,
    quantize_pack_int3,
    quantize_pack_int4,
)
from actuator.adapters.inference._kv_triton import (
    ATTN_IMPL_NAME,
    _compressed_kv_attention_forward,
    _eager_attention_fallback,
    _fused_quantized_decode_attention,
    _get_triton_kernels,
    _QuantizedLayerView,
    _SharedDecodeWorkspace,
    register_compressed_kv_attention,
)
from actuator.errors import ActuatorRefusal

__all__ = [
    "ATTN_IMPL_NAME",
    "KV_CACHE_MODES",
    "CompressedKVCache",
    "cache_generate_kwarg",
    "dequantize_unpack_int3",
    "dequantize_unpack_int4",
    "enable_compressed_kv_attention",
    "model_uses_compressed_kv_attention",
    "normalize_kv_cache_mode",
    "partition_equal_length_groups",
    "quantize_pack_int3",
    "quantize_pack_int4",
    "register_compressed_kv_attention",
    "restore_attn_implementation",
    "scoped_compressed_kv_attention",
]

KV_CACHE_MODES: tuple[str, ...] = ("int4", "int3")
_KV_CACHE_DISABLED: frozenset[str] = frozenset({"none", "off", "false", ""})
_LOGGER = logging.getLogger(__name__)
_AST_LOCK = threading.Lock()
_OPAQUE_ATTN_CLASS_CACHE: dict[type, bool] = {}

_REEXPORTS = (
    _DEFAULT_RHT_SEED,
    _FP16_DOT_Q_MAX_ABS,
    _FP16_MAX,
    _THREE_BIT_GAUSSIAN_RMS_CLIP,
    _WHITEN_STD_FLOOR,
    _build_hadamard_matrix,
    _build_layer_rht_matrices,
    _coerce_int,
    _is_power_of_two,
    _next_power_of_two,
    _use_fp16_dot,
    _compressed_kv_attention_forward,
    _eager_attention_fallback,
    _fused_quantized_decode_attention,
    _get_triton_kernels,
    _QuantizedLayerView,
    _SharedDecodeWorkspace,
)


def normalize_kv_cache_mode(mode: Any) -> str | None:
    """Validate and normalize an optional KV cache mode before any model loads."""
    if mode is None:
        return None
    if isinstance(mode, bool) or not isinstance(mode, str):
        raise ActuatorRefusal(
            f"--kv-cache {mode!r}: choose 'int4', 'int3', or 'none' (full precision)."
        )
    cleaned = mode.strip().lower()
    if cleaned in _KV_CACHE_DISABLED:
        return None
    if cleaned in KV_CACHE_MODES:
        return cleaned
    choices = ", ".join(repr(m) for m in KV_CACHE_MODES)
    raise ActuatorRefusal(
        (
            f"--kv-cache {mode!r}: unsupported KV cache mode; choose one of {choices}, or "
            "'none' for full precision."
        )
    )


def _resolve_bits(mode: Any = None, bits: Any = None) -> int:
    norm_mode = normalize_kv_cache_mode(mode)
    if mode is not None and norm_mode is None:
        raise ActuatorRefusal(
            (
                f"CompressedKVCache(mode={mode!r}) disables KV compression; omit "
                "CompressedKVCache or choose mode='int4' or mode='int3'."
            )
        )
    if bits is not None and (
        isinstance(bits, bool) or not isinstance(bits, int) or bits not in (3, 4)
    ):
        raise ActuatorRefusal(
            f"bits={bits!r}: unsupported KV cache quantization bits; expected 3 or 4."
        )
    if norm_mode is not None:
        mode_bits = 4 if norm_mode == "int4" else 3
        if bits is not None and bits != mode_bits:
            raise ActuatorRefusal(
                (
                    f"Conflicting KV cache settings: mode={norm_mode!r} uses {mode_bits}-bit "
                    f"quantization, but bits={bits} was also passed."
                )
            )
        return mode_bits
    return int(bits) if bits is not None else 4


def _validate_cache_options(
    *, sink_tokens: Any, recent_tokens: Any, block_size: Any, whiten: Any, rotate: Any, fused: Any
) -> tuple[int, int, int, bool, bool, bool | None]:
    for name, val, lo in (
        ("sink_tokens", sink_tokens, 0),
        ("recent_tokens", recent_tokens, 0),
        ("block_size", block_size, 1),
    ):
        if isinstance(val, bool) or not isinstance(val, int) or val < lo:
            raise ActuatorRefusal(f"{name}={val!r}: give a whole number of tokens, {lo} or more.")
    for name, val in (("whiten", whiten), ("rotate", rotate)):
        if not isinstance(val, bool):
            raise ActuatorRefusal(f"{name}={val!r}: expected True or False.")
    if fused is not None and not isinstance(fused, bool):
        raise ActuatorRefusal(f"fused={fused!r}: expected True, False, or None.")
    return sink_tokens, recent_tokens, block_size, whiten, rotate, fused


def _node_mentions_any(node: ast.AST, names: set[str]) -> bool:
    return any(isinstance(child, ast.Name) and child.id in names for child in ast.walk(node))


def _is_kv_update_assign(stmt: ast.stmt) -> tuple[str, str] | None:
    if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
        return None
    target = stmt.targets[0]
    if not isinstance(target, (ast.Tuple, ast.List)) or len(target.elts) != 2:
        return None
    k_elt, v_elt = target.elts
    if (
        isinstance(k_elt, ast.Name)
        and isinstance(v_elt, ast.Name)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and stmt.value.func.attr == "update"
    ):
        return k_elt.id, v_elt.id
    return None


def _count_update_calls(node: ast.AST) -> int:
    return sum(
        1
        for child in ast.walk(node)
        if isinstance(child, ast.Call)
        and isinstance(child.func, ast.Attribute)
        and child.func.attr == "update"
    )


def _extract_iface_bindings(stmt: ast.stmt, kv_names: set[str]) -> set[str]:
    if _node_mentions_any(stmt, kv_names):
        return set()
    bound: set[str] = set()
    if isinstance(stmt, ast.Assign) and _node_mentions_any(stmt.value, {"ALL_ATTENTION_FUNCTIONS"}):
        bound.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
    elif (
        isinstance(stmt, ast.AnnAssign)
        and stmt.value is not None
        and isinstance(stmt.target, ast.Name)
        and _node_mentions_any(stmt.value, {"ALL_ATTENTION_FUNCTIONS"})
    ):
        bound.add(stmt.target.id)
    elif isinstance(stmt, ast.If) and _node_mentions_any(stmt, {"ALL_ATTENTION_FUNCTIONS"}):
        for sub in (*stmt.body, *stmt.orelse):
            bound.update(_extract_iface_bindings(sub, kv_names))
    return bound


def _is_clean_opaque_attn_call(
    stmt: ast.stmt, iface_vars: set[str], k_var: str, v_var: str
) -> bool:
    call: ast.Call | None = None
    kv = {k_var, v_var}
    if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
        if any(_node_mentions_any(t, kv) for t in stmt.targets):
            return False
        call = stmt.value
    elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.value, ast.Call):
        if _node_mentions_any(stmt.target, kv):
            return False
        call = stmt.value
    elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        call = stmt.value
    if call is None:
        return False
    is_iface = (
        isinstance(call.func, ast.Name) and call.func.id in iface_vars
    ) or _node_mentions_any(call.func, {"ALL_ATTENTION_FUNCTIONS"})
    if not is_iface or _node_mentions_any(call.func, kv):
        return False

    k_ok = v_ok = False
    for idx, arg in enumerate(call.args):
        if idx == 2 and isinstance(arg, ast.Name) and arg.id == k_var:
            k_ok = True
        elif idx == 3 and isinstance(arg, ast.Name) and arg.id == v_var:
            v_ok = True
        elif _node_mentions_any(arg, kv):
            return False
    for kw in call.keywords:
        if kw.arg == "key" and isinstance(kw.value, ast.Name) and kw.value.id == k_var:
            k_ok = True
        elif kw.arg == "value" and isinstance(kw.value, ast.Name) and kw.value.id == v_var:
            v_ok = True
        elif _node_mentions_any(kw.value, kv):
            return False
    return k_ok and v_ok


def _find_kv_update_stmt(body: list[ast.stmt]) -> tuple[int, str, str] | None:
    for idx, stmt in enumerate(body):
        direct = _is_kv_update_assign(stmt)
        if direct is not None:
            return idx, direct[0], direct[1]
        if isinstance(stmt, ast.If) and _count_update_calls(stmt) == 1:
            found = next(
                (
                    (j, *res)
                    for j, sub in enumerate(stmt.body)
                    if (res := _is_kv_update_assign(sub)) is not None
                ),
                None,
            )
            if found is None:
                return None
            j, k_var, v_var = found
            kv = {k_var, v_var}
            if any(_node_mentions_any(sub, kv) for sub in (*stmt.body[j + 1 :], *stmt.orelse)):
                return None
            return idx, k_var, v_var
    return None


def _forward_source_forwards_opaque_kv(source: str) -> bool:
    """AST-verify that a ``forward`` method passes ``past_key_values.update`` directly to attention."""
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return False
    func_def = next(
        (n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))), None
    )
    if func_def is None or _count_update_calls(func_def) != 1:
        return False
    found = _find_kv_update_stmt(func_def.body)
    if found is None:
        return False
    upd_idx, k_var, v_var = found
    if not k_var or not v_var or k_var == v_var:
        return False

    kv_names = {k_var, v_var}
    iface_vars: set[str] = set()
    for stmt in func_def.body[:upd_idx]:
        iface_vars.update(_extract_iface_bindings(stmt, kv_names))

    attn_call_seen = False
    for stmt in func_def.body[upd_idx + 1 :]:
        if not attn_call_seen:
            new_ifaces = _extract_iface_bindings(stmt, kv_names)
            if new_ifaces:
                iface_vars.update(new_ifaces)
                continue
            if _is_clean_opaque_attn_call(stmt, iface_vars, k_var, v_var):
                attn_call_seen = True
                continue
            if _node_mentions_any(stmt, kv_names):
                return False
        elif _node_mentions_any(stmt, kv_names):
            return False
    return attn_call_seen


def _attention_class_forwards_opaque_kv(attn_cls: type) -> bool:
    with _AST_LOCK:
        cached = _OPAQUE_ATTN_CLASS_CACHE.get(attn_cls)
    if cached is not None:
        return cached
    forward_fn = getattr(attn_cls, "forward", None)
    if forward_fn is None:
        result = False
    else:
        try:
            src = inspect.getsource(inspect.unwrap(forward_fn))
        except (OSError, TypeError, ValueError):
            result = False
        else:
            result = _forward_source_forwards_opaque_kv(src)
    with _AST_LOCK:
        _OPAQUE_ATTN_CLASS_CACHE[attn_cls] = result
    return result


def _is_prompt_learning_peft(model: Any) -> bool:
    peft_cfg = getattr(model, "peft_config", None)
    return isinstance(peft_cfg, dict) and any(
        getattr(cfg, "is_prompt_learning", False) for cfg in peft_cfg.values()
    )


def _unwrap_base_model(model: Any) -> Any:
    getter = getattr(model, "get_base_model", None)
    if callable(getter):
        try:
            unwrapped = getter()
            if unwrapped is not None:
                return unwrapped
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("get_base_model fallback on %s: %s", type(model).__name__, exc)
    if getattr(model, "__dict__", {}).get("_hf_peft_config_loaded", False) or hasattr(
        type(model), "base_model_prefix"
    ):
        return model
    if getattr(model, "peft_config", None) is not None:
        inner = getattr(model, "model", None)
        if inner is not None and inner is not model:
            return inner
        base = getattr(model, "base_model", None)
        if base is not None:
            return getattr(base, "model", base)
    return model


def _require_supported_architecture(model: Any = None, config: Any = None) -> None:
    if model is not None and _is_prompt_learning_peft(model):
        raise ActuatorRefusal(
            "Compressed KV cache is not supported with prompt-learning PEFT adapters "
            "(prefix or prompt tuning replaces custom Cache objects); use LoRA or full weights, or run without --kv-cache."
        )
    base_cfg = (
        config
        if config is not None
        else (getattr(_unwrap_base_model(model), "config", None) if model is not None else None)
    )
    if base_cfg is not None and getattr(base_cfg, "is_encoder_decoder", False):
        raise ActuatorRefusal(
            "Compressed KV cache is not supported on encoder-decoder architectures "
            "(they require EncoderDecoderCache rather than a flat decoder Cache); run without --kv-cache."
        )
    text_cfg = _extract_decoder_config(base_cfg)
    if (base_cfg is not None and getattr(base_cfg, "add_cross_attention", False)) or (
        text_cfg is not None
        and (
            getattr(text_cfg, "add_cross_attention", False)
            or getattr(text_cfg, "cross_attention_layers", None)
        )
    ):
        raise ActuatorRefusal(
            (
                "Compressed KV cache is not supported on models with cross-attention layers; "
                "run without --kv-cache."
            )
        )


def _get_text_decoder_and_config(model: Any) -> tuple[Any, Any, bool]:
    base = _unwrap_base_model(model)
    cfg = getattr(base, "config", None)
    sub_configs = getattr(cfg, "sub_configs", None)
    is_composite = isinstance(sub_configs, dict) and "text_config" in sub_configs
    text_cfg = _extract_decoder_config(cfg)
    if not is_composite:
        return base, text_cfg, False
    text_decoder: Any = None
    get_dec = getattr(base, "get_decoder", None)
    if callable(get_dec):
        with contextlib.suppress(AttributeError, NotImplementedError):
            text_decoder = get_dec()
    text_decoder = (
        text_decoder
        or getattr(base, "language_model", None)
        or getattr(getattr(base, "model", None), "language_model", None)
    )
    return (text_decoder if text_decoder is not None else base), text_cfg, True


def _decoder_attention_classes_forward_opaque_kv(text_decoder: Any) -> bool:
    modules_fn = getattr(text_decoder, "modules", None)
    if not callable(modules_fn):
        return False
    seen: set[type] = set()
    verified = 0
    for sub in modules_fn():
        if not hasattr(sub, "layer_idx"):
            continue
        cls = type(sub)
        if cls in seen:
            continue
        seen.add(cls)
        forward_fn = getattr(cls, "forward", None)
        if forward_fn is None:
            continue
        try:
            src = inspect.getsource(inspect.unwrap(forward_fn))
        except (OSError, TypeError, ValueError):
            if "Attention" in cls.__name__ or any(
                hasattr(sub, a) for a in ("q_proj", "kv_proj", "qkv_proj")
            ):
                return False
            continue
        if ".update(" not in src:
            continue
        if not _attention_class_forwards_opaque_kv(cls):
            return False
        verified += 1
    return verified > 0


def _model_supports_compressed_kv_attention(model: Any) -> bool:
    if _is_prompt_learning_peft(model):
        return False
    base_cfg = getattr(_unwrap_base_model(model), "config", None)
    if base_cfg is not None and (
        getattr(base_cfg, "is_encoder_decoder", False)
        or getattr(base_cfg, "add_cross_attention", False)
    ):
        return False
    text_decoder, text_cfg, _ = _get_text_decoder_and_config(model)
    if getattr(text_decoder, "_supports_sdpa", True) is False:
        return False
    if text_cfg is not None:
        cap = getattr(text_cfg, "attn_logit_softcapping", None)
        num_shared = getattr(text_cfg, "num_kv_shared_layers", None)
        if (
            getattr(text_cfg, "add_cross_attention", False)
            or (isinstance(cap, (int, float)) and not isinstance(cap, bool) and float(cap) > 0.0)
            or (isinstance(num_shared, int) and num_shared > 0)
            or getattr(text_cfg, "cross_attention_layers", None)
        ):
            return False
    return _decoder_attention_classes_forward_opaque_kv(text_decoder)


def _read_attn_impl(model: Any) -> str | None:
    text_decoder, text_cfg, is_composite = _get_text_decoder_and_config(model)
    cfgs = (text_cfg, getattr(text_decoder, "config", None)) if is_composite else ()
    for cfg in (*cfgs, getattr(_unwrap_base_model(model), "config", None)):
        if cfg is not None:
            impl = getattr(cfg, "_attn_implementation", None)
            if isinstance(impl, str):
                return impl
    return None


def model_uses_compressed_kv_attention(model: Any) -> bool:
    """Return True when ``model`` safely dispatches its text decoder to ``ATTN_IMPL_NAME``."""
    if not _model_supports_compressed_kv_attention(model):
        return False
    text_decoder, text_cfg, is_composite = _get_text_decoder_and_config(model)
    cfgs = (
        (text_cfg, getattr(text_decoder, "config", None))
        if is_composite
        else (text_cfg, getattr(_unwrap_base_model(model), "config", None))
    )
    return any(
        cfg is not None and getattr(cfg, "_attn_implementation", None) == ATTN_IMPL_NAME
        for cfg in cfgs
    )


def enable_compressed_kv_attention(model: Any) -> str | None:
    """Register and activate fused compressed KV attention on ``model``'s text decoder."""
    _require_supported_architecture(model=model)
    register_compressed_kv_attention()
    prev = _read_attn_impl(model)
    if not _model_supports_compressed_kv_attention(model) or prev == ATTN_IMPL_NAME:
        return prev

    base = _unwrap_base_model(model)
    text_decoder, _, is_composite = _get_text_decoder_and_config(model)
    if is_composite:
        base_setter = getattr(base, "set_attn_implementation", None)
        if callable(base_setter):
            with contextlib.suppress(ValueError, NotImplementedError, AttributeError, TypeError):
                base_setter({"text_config": ATTN_IMPL_NAME})
        if (not model_uses_compressed_kv_attention(model)) and (text_decoder is not base):
            dec_setter = getattr(text_decoder, "set_attn_implementation", None)
            if callable(dec_setter):
                with contextlib.suppress(ValueError, NotImplementedError, AttributeError):
                    dec_setter(ATTN_IMPL_NAME)
        return prev

    setter = getattr(base, "set_attn_implementation", None)
    if callable(setter):
        with contextlib.suppress(ValueError, NotImplementedError, AttributeError):
            setter(ATTN_IMPL_NAME)
        return prev
    cfg = getattr(base, "config", None)
    if cfg is not None and hasattr(cfg, "_attn_implementation"):
        cfg._attn_implementation = ATTN_IMPL_NAME
    return prev


def restore_attn_implementation(model: Any, prev: str | None) -> None:
    """Restore ``model``'s text-decoder attention implementation after scoped compressed KV use."""
    if model is None or prev == ATTN_IMPL_NAME:
        return
    current = _read_attn_impl(model)
    if (prev is not None and current == prev) or (prev is None and current != ATTN_IMPL_NAME):
        return

    base = _unwrap_base_model(model)
    text_decoder, text_cfg, is_composite = _get_text_decoder_and_config(model)

    def _direct_set(cfg_obj: Any, value: str | None) -> None:
        if cfg_obj is None:
            return
        if hasattr(cfg_obj, "_attn_implementation_internal"):
            cfg_obj._attn_implementation_internal = value
        elif hasattr(cfg_obj, "_attn_implementation"):
            cfg_obj._attn_implementation = value

    def _needs_fallback() -> bool:
        now = _read_attn_impl(model)
        return (now == ATTN_IMPL_NAME) if prev is None else (now != prev)

    def _direct_restore_tree(root: Any, value: str | None) -> None:
        seen_cfgs: set[int] = set()
        for cfg_obj in (text_cfg, getattr(root, "config", None)):
            if cfg_obj is not None and id(cfg_obj) not in seen_cfgs:
                seen_cfgs.add(id(cfg_obj))
                _direct_set(cfg_obj, value)
        modules_fn = getattr(root, "modules", None)
        if callable(modules_fn):
            for sub in modules_fn():
                sub_cfg = getattr(sub, "config", None)
                if (
                    sub_cfg is not None
                    and id(sub_cfg) not in seen_cfgs
                    and getattr(sub_cfg, "_attn_implementation", None) == ATTN_IMPL_NAME
                ):
                    seen_cfgs.add(id(sub_cfg))
                    _direct_set(sub_cfg, value)

    if is_composite:
        base_setter = getattr(base, "set_attn_implementation", None)
        if callable(base_setter):
            with contextlib.suppress(ValueError, NotImplementedError, AttributeError, TypeError):
                base_setter({"text_config": prev})
        if (_needs_fallback()) and (text_decoder is not base):
            dec_setter = getattr(text_decoder, "set_attn_implementation", None)
            if callable(dec_setter):
                with contextlib.suppress(
                    ValueError, NotImplementedError, AttributeError, TypeError
                ):
                    dec_setter(prev)
        if _needs_fallback():
            _direct_restore_tree(text_decoder, prev)
        return

    setter = getattr(base, "set_attn_implementation", None)
    if callable(setter):
        with contextlib.suppress(ValueError, NotImplementedError, AttributeError, TypeError):
            setter(prev)
    if _needs_fallback():
        _direct_restore_tree(base, prev)


@contextlib.contextmanager
def scoped_compressed_kv_attention(model: Any) -> Iterator[str | None]:
    """Temporarily enable compressed KV attention on ``model`` and restore on exit."""
    prev = enable_compressed_kv_attention(model)
    try:
        yield prev
    finally:
        restore_attn_implementation(model, prev)


def partition_equal_length_groups(
    sequences: Sequence[Sequence[int]],
    *,
    max_group_size: int | None = None,
    by_identity: bool = False,
) -> list[list[int]]:
    """Partition sequence indices into zero-padding equal-length sub-batches."""
    cap = None if max_group_size is None else max(1, int(max_group_size))
    groups: list[list[int]] = []
    open_by_key: dict[Any, int] = {}
    for idx, seq in enumerate(sequences):
        key: Any = tuple(seq) if by_identity else len(seq)
        g_idx = open_by_key.get(key)
        if g_idx is not None and (cap is None or len(groups[g_idx]) < cap):
            groups[g_idx].append(idx)
        else:
            open_by_key[key] = len(groups)
            groups.append([idx])
    return groups


def cache_generate_kwarg(model: Any = None) -> str:
    """Return ``'cache'`` on ``transformers >= 5.24``/``6.x`` or ``'past_key_values'`` earlier."""
    target = _unwrap_base_model(model) if model is not None else None
    if "transformers" in sys.modules:
        with contextlib.suppress(ImportError, AttributeError, TypeError, ValueError):
            from transformers.generation.utils import GenerationMixin

            if (
                target is None
                or isinstance(model, GenerationMixin)
                or isinstance(target, GenerationMixin)
            ):
                params = inspect.signature(GenerationMixin.prepare_inputs_for_generation).parameters
                return "cache" if "cache" in params else "past_key_values"
    if target is not None:
        for attr in ("prepare_inputs_for_generation", "generate"):
            fn = getattr(target, attr, None)
            if callable(fn):
                try:
                    params = inspect.signature(fn).parameters
                except (TypeError, ValueError):
                    continue
                if "cache" in params:
                    return "cache"
                if "past_key_values" in params:
                    return "past_key_values"
    return "past_key_values"


class _CompressedKVCacheMeta(type):
    """Metaclass preserving zero-torch import while supporting ``isinstance`` against the lazy Cache."""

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
        return cls._create(
            mode=mode,
            bits=bits,
            model=model,
            config=config,
            sink_tokens=sink_tokens,
            recent_tokens=recent_tokens,
            block_size=block_size,
            whiten=whiten,
            rotate=rotate,
            fused=fused,
        )

    def __instancecheck__(cls, instance: Any) -> bool:
        impl = _CACHE_CLASSES.get("cache_cls")
        return (impl is not None and isinstance(instance, impl)) or super().__instancecheck__(
            instance
        )

    def __subclasscheck__(cls, subclass: type) -> bool:
        impl = _CACHE_CLASSES.get("cache_cls")
        return (impl is not None and issubclass(subclass, impl)) or super().__subclasscheck__(
            subclass
        )


class CompressedKVCache(metaclass=_CompressedKVCacheMeta):
    """Opt-in WRHT 4-bit (``"int4"``) or 3-bit (``"int3"``) Hugging Face ``Cache``."""

    @classmethod
    def _create(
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
        resolved_bits = _resolve_bits(mode=mode, bits=bits)
        s_tok, r_tok, blk, use_w, use_r, req_fused = _validate_cache_options(
            sink_tokens=sink_tokens,
            recent_tokens=recent_tokens,
            block_size=block_size,
            whiten=whiten,
            rotate=rotate,
            fused=fused,
        )
        _require_supported_architecture(model=model, config=config)
        if req_fused is True and model is None:
            raise ActuatorRefusal(
                "CompressedKVCache(..., fused=True) requires passing model=... or using "
                "CompressedKVCache.for_model(model, ...) so fused Triton decode only runs on verified attention modules."
            )
        resolved_config = (
            config
            if config is not None
            else (getattr(_unwrap_base_model(model), "config", None) if model is not None else None)
        )
        effective_fused = (
            False
            if req_fused is False
            else bool(model is not None and model_uses_compressed_kv_attention(model))
        )
        _, cache_cls = _build_cache_classes()
        return cache_cls(
            bits=resolved_bits,
            config=resolved_config,
            sink_tokens=s_tok,
            recent_tokens=r_tok,
            block_size=blk,
            whiten=use_w,
            rotate=use_r,
            fused=effective_fused,
        )

    @classmethod
    def for_model(
        cls,
        model: Any,
        mode: str = "int4",
        *,
        sink_tokens: int = 4,
        recent_tokens: int = 64,
        block_size: int = 64,
        whiten: bool = True,
        rotate: bool = True,
        fused: bool | None = None,
    ) -> Any:
        """Enable compressed KV attention on ``model`` (unless ``fused=False``) and return a bound cache."""
        norm_mode = normalize_kv_cache_mode(mode)
        _validate_cache_options(
            sink_tokens=sink_tokens,
            recent_tokens=recent_tokens,
            block_size=block_size,
            whiten=whiten,
            rotate=rotate,
            fused=fused,
        )
        _require_supported_architecture(model=model)
        if fused is not False:
            enable_compressed_kv_attention(model)
        return cls(
            mode=norm_mode,
            model=model,
            sink_tokens=sink_tokens,
            recent_tokens=recent_tokens,
            block_size=block_size,
            whiten=whiten,
            rotate=rotate,
            fused=fused,
        )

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
            mode=mode,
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
        return enable_compressed_kv_attention(model)

    @staticmethod
    def restore(model: Any, prev: str | None) -> None:
        restore_attn_implementation(model, prev)
