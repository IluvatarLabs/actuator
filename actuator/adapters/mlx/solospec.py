"""Clean-room two-pass self-speculative LoRA decoding (SoloSpec) for MLX and Python.

Pure stdlib at import time: importing this module NEVER imports ``torch`` or
``mlx``. All MLX operations load ``mlx.core`` lazily inside runtime fast paths
and raise :class:`~actuator.errors.ActuatorRefusal` (``code="mlx_unavailable"``)
when MLX execution is explicitly requested on an environment without ``mlx``.

Architecture
------------
1. **Hybrid recurrent & KV boundary snapshots** (:class:`RecurrentBoundarySnapshot`,
   :class:`HybridStateSnapshotManager`): captures and rolls back BOTH per-layer
   KV cache lengths and hybrid recurrent / GatedDeltaNet state arrays
   (``conv_state``, ``ssm_state``, and any additional named recurrent buffers)
   to exact accepted token boundaries so rejected draft tokens never corrupt
   hybrid architectures.
2. **Vectorized lossless speculative verification** (:func:`verify_speculative_batch`):
   exact greedy identity at ``temperature == 0`` and exact target-distribution
   preservation at ``temperature > 0`` via acceptance probability
   ``min(1, p_target(x_t) / p_draft(x_t))`` and residual resampling from
   normalized ``max(0, p_target - p_draft)``.
3. **Two-pass toggleable draft LoRA decoder** (:class:`SoloSpecDecoder`):
   - **Pass 1 (draft adapter enabled):** proposes ``gamma`` draft tokens and
     their draft log-probabilities from the current verified boundary, then
     rolls state back to the pre-draft boundary.
   - **Pass 2 (draft adapter disabled):** runs the frozen base model over all
     ``gamma + 1`` positions in a single parallel forward pass, verifies the
     batch, rolls KV and hybrid recurrent states back to the exact accepted
     boundary, and emits ``accepted_count + 1`` lossless tokens with full
     acceptance-rate and tokens-per-step telemetry.
"""

from __future__ import annotations

import copy
import importlib
import math
import random
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "DEFAULT_RECURRENT_STATE_KEYS",
    "DraftAdapterController",
    "HybridLayerState",
    "HybridStateSnapshotManager",
    "RecurrentBoundarySnapshot",
    "SoloSpecConfig",
    "SoloSpecDecoder",
    "SoloSpecGeneration",
    "SoloSpecStepResult",
    "SoloSpecTelemetry",
    "SpeculativeBatchResult",
    "verify_speculative_batch",
]

DEFAULT_RECURRENT_STATE_KEYS: tuple[str, ...] = (
    "conv_state",
    "ssm_state",
    "delta_state",
    "recurrent_state",
)


def _require_mlx() -> Any:
    """Lazily import ``mlx.core`` or fail closed with ``mlx_unavailable``."""
    try:
        return importlib.import_module("mlx.core")
    except Exception as exc:
        raise ActuatorRefusal(
            "SoloSpec MLX fast path requires `mlx`, which is not installed in this "
            f"environment ({type(exc).__name__}: {exc}). "
            'Install it with `pip install "actuator-train[mlx]"`.',
            code="mlx_unavailable",
            facts={"component": "solospec", "reason": "mlx_not_installed"},
            remedies=({"command": 'pip install "actuator-train[mlx]"'},),
        ) from exc


def _is_mlx_array(value: Any) -> bool:
    cls = type(value)
    return cls.__module__.startswith("mlx.") and cls.__name__ == "array"


def _clone_state_value(value: Any) -> Any:
    """Create an isolated deep copy of a Python nested structure or MLX array."""
    if value is None:
        return None
    if _is_mlx_array(value):
        mx = importlib.import_module("mlx.core")
        copied = mx.array(value)
        mx.eval(copied)
        return copied
    if isinstance(value, (int, float, bool, str, bytes)):
        return value
    if isinstance(value, list):
        return [_clone_state_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_state_value(item) for item in value)
    if isinstance(value, dict):
        return {k: _clone_state_value(v) for k, v in value.items()}
    return copy.deepcopy(value)


def _slice_kv_sequence(buf: Any, target_len: int, seq_axis: int = 0) -> Any:
    """Truncate a KV sequence buffer (Python list or MLX array) to ``target_len``."""
    if buf is None:
        return None
    n = max(0, int(target_len))
    if _is_mlx_array(buf):
        mx = importlib.import_module("mlx.core")
        ndim = len(buf.shape)
        if ndim == 0:
            return buf
        axis = seq_axis if seq_axis >= 0 else ndim + seq_axis
        if axis < 0 or axis >= ndim:
            raise ValueError(f"seq_axis {seq_axis} out of range for shape {tuple(buf.shape)}")
        if buf.shape[axis] <= n:
            return buf
        slices = [slice(None)] * ndim
        slices[axis] = slice(0, n)
        trimmed = buf[tuple(slices)]
        mx.eval(trimmed)
        return trimmed
    if isinstance(buf, list):
        if seq_axis == 0:
            return buf[:n]
        return [_slice_kv_sequence(sub, n, seq_axis - 1) for sub in buf]
    if isinstance(buf, tuple):
        if seq_axis == 0:
            return buf[:n]
        return tuple(_slice_kv_sequence(sub, n, seq_axis - 1) for sub in buf)
    return buf


# ---------------------------------------------------------------------------
# 1. Hybrid KV + Recurrent State Snapshot Manager
# ---------------------------------------------------------------------------


@dataclass
class HybridLayerState:
    """Mutable per-layer cache container supporting both KV and recurrent states.

    Covers standard attention layers (``keys``, ``values``, ``kv_len``) and
    hybrid recurrent / GatedDeltaNet / SSM layers (``conv_state``, ``ssm_state``,
    and arbitrary extra recurrent tensors in ``extra_recurrent``).
    """

    layer_idx: int
    keys: Any = None
    values: Any = None
    kv_len: int = 0
    kv_seq_axis: int = 0
    conv_state: Any = None
    ssm_state: Any = None
    extra_recurrent: dict[str, Any] = field(default_factory=dict)

    def trim_kv(self, target_len: int) -> None:
        n = max(0, int(target_len))
        self.kv_len = min(self.kv_len, n)
        if self.keys is not None:
            self.keys = _slice_kv_sequence(self.keys, n, seq_axis=self.kv_seq_axis)
        if self.values is not None:
            self.values = _slice_kv_sequence(self.values, n, seq_axis=self.kv_seq_axis)


@dataclass(frozen=True)
class RecurrentBoundarySnapshot:
    """Immutable snapshot of KV lengths and hybrid recurrent states at one token boundary."""

    token_position: int
    kv_lengths: dict[int, int]
    recurrent_states: dict[int, dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "token_position": self.token_position,
            "kv_lengths": dict(self.kv_lengths),
            "recurrent_layers": sorted(self.recurrent_states.keys()),
            "recurrent_keys_by_layer": {
                idx: sorted(states.keys()) for idx, states in self.recurrent_states.items()
            },
            "metadata": dict(self.metadata),
        }


_KNOWN_KV_ATTRS: tuple[str, ...] = ("keys", "values", "offset", "kv_len", "trim")


def _has_caches_container(obj: Any) -> bool:
    caches = getattr(obj, "caches", None)
    return isinstance(caches, (list, tuple))


def _has_writable_state(obj: Any) -> bool:
    cls = type(obj)
    for base in cls.__mro__:
        if "state" in base.__dict__:
            desc = base.__dict__["state"]
            if isinstance(desc, property):
                return desc.fget is not None and desc.fset is not None
            return True
    return hasattr(obj, "state")


class HybridStateSnapshotManager:
    """Captures and rolls back KV cache lengths AND hybrid recurrent state arrays.

    Works uniformly with:
    - sequences of :class:`HybridLayerState` objects,
    - real ``mlx-lm`` cache objects (``ArraysCache``, ``KVCache``,
      ``RotatingKVCache``, ``QuantizedKVCache``, ``CacheList``) via recursive
      ``.caches`` traversal and ``.state`` getter/setter deep-cloning
      (explicitly preserving ``None`` entries for 1-token / uninitialized
      prompt boundaries),
    - custom cache objects exposing ``offset`` / ``trim`` / ``keys`` /
      ``values`` / ``conv_state`` / ``ssm_state``,
    - sequences of ``dict`` layer caches, or
    - an optional :class:`~actuator.adapters.mlx.allotrope.AllotropeKVSlab` via
      ``truncate_sequence(seq_id, target_len, layer_idx=...)``.

    Fails loudly with :class:`TypeError` when given an unrecognized stateful
    cache object that exposes none of these interfaces.
    """

    def __init__(
        self,
        *,
        recurrent_keys: Sequence[str] = DEFAULT_RECURRENT_STATE_KEYS,
    ) -> None:
        self._recurrent_keys = tuple(recurrent_keys)
        self._rollbacks: int = 0

    @property
    def rollback_count(self) -> int:
        return self._rollbacks

    def _read_kv_len(self, layer: Any) -> int:
        if isinstance(layer, HybridLayerState):
            return int(layer.kv_len)
        if isinstance(layer, Mapping):
            if "kv_len" in layer:
                return int(layer["kv_len"])
            if "offset" in layer:
                return int(layer["offset"])
            k = layer.get("keys")
            if k is not None:
                return int(k.shape[0]) if _is_mlx_array(k) else len(k)
            return 0
        if _has_caches_container(layer):
            return max((self._read_kv_len(c) for c in layer.caches), default=0)
        for attr in ("kv_len", "offset"):
            val = getattr(layer, attr, None)
            if isinstance(val, int) and not isinstance(val, bool):
                return int(val)
        size_fn = getattr(layer, "size", None)
        if callable(size_fn):
            try:
                sz = size_fn()
                if isinstance(sz, int) and not isinstance(sz, bool):
                    return int(sz)
            except Exception:
                pass
        k = getattr(layer, "keys", None)
        if k is not None:
            return int(k.shape[0]) if _is_mlx_array(k) else len(k)
        return 0

    def _capture_cache_node(self, layer: Any) -> dict[str, Any]:
        """Recursively snapshot one layer or child cache, preserving explicit ``None`` states."""
        if isinstance(layer, HybridLayerState):
            rec: dict[str, Any] = {
                "conv_state": _clone_state_value(layer.conv_state),
                "ssm_state": _clone_state_value(layer.ssm_state),
                "__extra_keys__": tuple(layer.extra_recurrent.keys()),
                "__kv_none__": (layer.keys is None, layer.values is None),
            }
            for k, v in layer.extra_recurrent.items():
                rec[k] = _clone_state_value(v)
            return rec

        if isinstance(layer, Mapping):
            rec = {}
            for key in self._recurrent_keys:
                if key in layer:
                    rec[key] = _clone_state_value(layer[key])
            if "keys" in layer or "values" in layer:
                rec["__kv_none__"] = (layer.get("keys") is None, layer.get("values") is None)
            return rec

        if _has_caches_container(layer):
            return {
                "__caches__": [
                    {
                        "kv_len": self._read_kv_len(child),
                        "state": self._capture_cache_node(child),
                    }
                    for child in layer.caches
                ]
            }

        if _has_writable_state(layer):
            rec = {"__state__": _clone_state_value(layer.state)}
            for key in self._recurrent_keys:
                if hasattr(layer, key):
                    rec[key] = _clone_state_value(getattr(layer, key))
            return rec

        has_known_rec = any(hasattr(layer, key) for key in self._recurrent_keys)
        has_known_kv = any(hasattr(layer, attr) for attr in _KNOWN_KV_ATTRS)
        if not has_known_rec and not has_known_kv:
            raise TypeError(
                f"Unsupported cache object of type {type(layer).__name__!r}: expected "
                "HybridLayerState, Mapping, an mlx-lm cache exposing .caches or writable .state, "
                "or an object exposing known KV/recurrent attributes."
            )

        rec = {}
        for key in self._recurrent_keys:
            if hasattr(layer, key):
                rec[key] = _clone_state_value(getattr(layer, key))
        if hasattr(layer, "keys") or hasattr(layer, "values"):
            rec["__kv_none__"] = (
                getattr(layer, "keys", None) is None,
                getattr(layer, "values", None) is None,
            )
        return rec

    def _extract_recurrent(self, layer: Any) -> dict[str, Any]:
        return self._capture_cache_node(layer)

    def capture(
        self,
        cache_layers: Sequence[Any],
        *,
        token_position: int,
        kv_slab: Any = None,
        seq_id: str | None = None,
    ) -> RecurrentBoundarySnapshot:
        """Capture an immutable snapshot of KV lengths and hybrid recurrent states."""
        kv_lengths: dict[int, int] = {}
        recurrent_states: dict[int, dict[str, Any]] = {}
        for idx, layer in enumerate(cache_layers):
            layer_id = (
                int(getattr(layer, "layer_idx", idx))
                if not isinstance(layer, Mapping)
                else int(layer.get("layer_idx", idx))
            )
            if kv_slab is not None and seq_id is not None and hasattr(kv_slab, "sequence_length"):
                kv_lengths[layer_id] = int(kv_slab.sequence_length(seq_id, layer_idx=layer_id))
            else:
                kv_lengths[layer_id] = self._read_kv_len(layer)
            rec = self._capture_cache_node(layer)
            if rec:
                recurrent_states[layer_id] = rec
        return RecurrentBoundarySnapshot(
            token_position=int(token_position),
            kv_lengths=kv_lengths,
            recurrent_states=recurrent_states,
        )

    def _restore_cache_node(
        self,
        layer: Any,
        saved_rec: Mapping[str, Any] | None,
        target_len: int | None,
    ) -> None:
        if saved_rec is not None and "__caches__" in saved_rec:
            if not _has_caches_container(layer):
                raise TypeError(
                    f"Cannot restore CacheList snapshot into {type(layer).__name__!r} without .caches"
                )
            saved_children = saved_rec["__caches__"]
            if len(layer.caches) != len(saved_children):
                raise ValueError(
                    f"CacheList length mismatch on restore: expected {len(saved_children)}, got {len(layer.caches)}"
                )
            for child, child_snap in zip(layer.caches, saved_children, strict=True):
                self._restore_cache_node(child, child_snap["state"], child_snap["kv_len"])
            return

        if saved_rec is not None and "__state__" in saved_rec:
            if not _has_writable_state(layer):
                raise TypeError(
                    f"Cannot restore .state snapshot into {type(layer).__name__!r} without writable .state"
                )
            layer.state = _clone_state_value(saved_rec["__state__"])
            for k, v in saved_rec.items():
                if k != "__state__":
                    setattr(layer, k, _clone_state_value(v))
            return

        if target_len is not None:
            self._restore_kv_len(layer, target_len)

        if saved_rec is not None:
            kv_none = saved_rec.get("__kv_none__")
            if kv_none is not None:
                k_was_none, v_was_none = kv_none
                if isinstance(layer, HybridLayerState):
                    if k_was_none:
                        layer.keys = None
                    if v_was_none:
                        layer.values = None
                elif isinstance(layer, dict):
                    if k_was_none and "keys" in layer:
                        layer["keys"] = None
                    if v_was_none and "values" in layer:
                        layer["values"] = None
                else:
                    if k_was_none and hasattr(layer, "keys"):
                        setattr(layer, "keys", None)
                    if v_was_none and hasattr(layer, "values"):
                        setattr(layer, "values", None)
            self._restore_recurrent(layer, saved_rec)

    def restore(
        self,
        cache_layers: Sequence[Any],
        snapshot: RecurrentBoundarySnapshot,
        *,
        kv_slab: Any = None,
        seq_id: str | None = None,
    ) -> None:
        """Roll back KV lengths and deep-restore hybrid recurrent states to ``snapshot``."""
        for idx, layer in enumerate(cache_layers):
            layer_id = (
                int(getattr(layer, "layer_idx", idx))
                if not isinstance(layer, Mapping)
                else int(layer.get("layer_idx", idx))
            )
            target_len = snapshot.kv_lengths.get(layer_id)
            if target_len is not None and kv_slab is not None and seq_id is not None and hasattr(kv_slab, "truncate_sequence"):
                kv_slab.truncate_sequence(seq_id, target_len, layer_idx=layer_id)

            saved_rec = snapshot.recurrent_states.get(layer_id)
            self._restore_cache_node(layer, saved_rec, target_len)

        self._rollbacks += 1

    def _restore_kv_len(self, layer: Any, target_len: int) -> None:
        n = max(0, int(target_len))
        if isinstance(layer, HybridLayerState):
            layer.trim_kv(n)
            return
        if isinstance(layer, dict):
            if "kv_len" in layer:
                layer["kv_len"] = n
            if "offset" in layer:
                layer["offset"] = n
            axis = int(layer.get("kv_seq_axis", 0))
            if layer.get("keys") is not None:
                layer["keys"] = _slice_kv_sequence(layer["keys"], n, seq_axis=axis)
            if layer.get("values") is not None:
                layer["values"] = _slice_kv_sequence(layer["values"], n, seq_axis=axis)
            return
        cur_len = self._read_kv_len(layer)
        if hasattr(layer, "trim") and callable(layer.trim) and cur_len > n:
            layer.trim(cur_len - n)
        else:
            axis = int(getattr(layer, "kv_seq_axis", 0))
            if hasattr(layer, "keys") and getattr(layer, "keys") is not None:
                setattr(layer, "keys", _slice_kv_sequence(getattr(layer, "keys"), n, seq_axis=axis))
            if hasattr(layer, "values") and getattr(layer, "values") is not None:
                setattr(layer, "values", _slice_kv_sequence(getattr(layer, "values"), n, seq_axis=axis))
            if hasattr(layer, "offset"):
                setattr(layer, "offset", n)
            if hasattr(layer, "kv_len"):
                setattr(layer, "kv_len", n)

    def _restore_recurrent(self, layer: Any, saved_rec: Mapping[str, Any]) -> None:
        _meta_keys = {"__extra_keys__", "__kv_none__", "__state__", "__caches__"}
        if isinstance(layer, HybridLayerState):
            if "conv_state" in saved_rec:
                layer.conv_state = _clone_state_value(saved_rec["conv_state"])
            if "ssm_state" in saved_rec:
                layer.ssm_state = _clone_state_value(saved_rec["ssm_state"])
            saved_extra_keys = saved_rec.get("__extra_keys__")
            if saved_extra_keys is not None:
                allowed = set(saved_extra_keys)
                for stale_key in list(layer.extra_recurrent.keys()):
                    if stale_key not in allowed:
                        del layer.extra_recurrent[stale_key]
            for k, v in saved_rec.items():
                if k not in {"conv_state", "ssm_state"} and k not in _meta_keys:
                    layer.extra_recurrent[k] = _clone_state_value(v)
            return
        if isinstance(layer, dict):
            for k, v in saved_rec.items():
                if k not in _meta_keys:
                    layer[k] = _clone_state_value(v)
            return
        for k, v in saved_rec.items():
            if k not in _meta_keys:
                setattr(layer, k, _clone_state_value(v))


# ---------------------------------------------------------------------------
# 2. Vectorized Lossless Stochastic Speculative Verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpeculativeBatchResult:
    """Outcome of verifying ``gamma`` draft tokens against ``gamma + 1`` target logits."""

    accepted_draft_tokens: tuple[int, ...]
    next_token: int
    emitted_tokens: tuple[int, ...]
    accepted_count: int
    draft_count: int
    bonus_accepted: bool
    acceptance_probs: tuple[float, ...]
    rejected_at: int | None
    backend: str = "python"

    @property
    def acceptance_rate(self) -> float:
        return (self.accepted_count / self.draft_count) if self.draft_count > 0 else 0.0

    @property
    def tokens_emitted(self) -> int:
        return len(self.emitted_tokens)

    def as_dict(self) -> dict[str, Any]:
        return {
            "accepted_draft_tokens": list(self.accepted_draft_tokens),
            "next_token": self.next_token,
            "emitted_tokens": list(self.emitted_tokens),
            "accepted_count": self.accepted_count,
            "draft_count": self.draft_count,
            "bonus_accepted": self.bonus_accepted,
            "acceptance_probs": [round(p, 6) for p in self.acceptance_probs],
            "acceptance_rate": round(self.acceptance_rate, 6),
            "tokens_emitted": self.tokens_emitted,
            "rejected_at": self.rejected_at,
            "backend": self.backend,
        }


def _softmax_py(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    if not logits:
        raise ValueError("logits row cannot be empty")
    inv_t = 1.0 / float(temperature)
    scaled = [float(v) * inv_t for v in logits]
    m = max(scaled)
    exps = [math.exp(max(-80.0, v - m)) for v in scaled]
    total = math.fsum(exps)
    if total <= 0.0 or not math.isfinite(total):
        n = len(logits)
        return [1.0 / n] * n
    return [e / total for e in exps]


def _argmax_py(row: Sequence[float]) -> int:
    if not row:
        raise ValueError("logits row cannot be empty")
    best_idx = 0
    best_val = float(row[0])
    for idx in range(1, len(row)):
        val = float(row[idx])
        if val > best_val:
            best_val = val
            best_idx = idx
    return best_idx


def _sample_categorical_py(probs: Sequence[float], u: float) -> int:
    """Inverse-CDF categorical draw using uniform ``u`` in ``[0, 1)``."""
    target = max(0.0, min(1.0 - 1e-15, float(u)))
    cdf = 0.0
    last_nonzero = 0
    for idx, p in enumerate(probs):
        pv = max(0.0, float(p))
        if pv > 0.0:
            last_nonzero = idx
        cdf += pv
        if target < cdf:
            return idx
    return last_nonzero


def _verify_speculative_batch_mlx(
    draft_tokens: Sequence[int],
    draft_logprobs: Any,
    target_logits: Any,
    *,
    temperature: float,
    uniform_draws: Sequence[float] | None,
    residual_draw: float | None,
    rng: random.Random,
) -> SpeculativeBatchResult:
    mx = _require_mlx()
    gamma = len(draft_tokens)
    t_arr = target_logits if _is_mlx_array(target_logits) else mx.array(target_logits, dtype=mx.float32)
    t_arr = t_arr.astype(mx.float32)
    if t_arr.ndim != 2 or t_arr.shape[0] != gamma + 1:
        raise ValueError(
            f"target_logits must have shape ({gamma + 1}, vocab_size), got {tuple(t_arr.shape)}"
        )

    if gamma == 0:
        if temperature == 0.0:
            tok = int(mx.argmax(t_arr[0], axis=-1).item())
        else:
            p0 = mx.softmax(t_arr[0] / float(temperature), axis=-1)
            mx.eval(p0)
            u_res = rng.random() if residual_draw is None else float(residual_draw)
            tok = _sample_categorical_py([float(v) for v in p0.tolist()], u_res)
        return SpeculativeBatchResult(
            accepted_draft_tokens=(),
            next_token=tok,
            emitted_tokens=(tok,),
            accepted_count=0,
            draft_count=0,
            bonus_accepted=True,
            acceptance_probs=(),
            rejected_at=None,
            backend="mlx",
        )

    draft_idx = mx.array([int(t) for t in draft_tokens], dtype=mx.int32)

    if temperature == 0.0:
        greedy = mx.argmax(t_arr, axis=-1)
        matches = (greedy[:gamma] == draft_idx)
        mx.eval(greedy, matches)
        greedy_list = [int(v) for v in greedy.tolist()]
        match_list = [bool(v) for v in matches.tolist()]
        accept_probs = tuple(1.0 if m else 0.0 for m in match_list)
        first_rej = next((i for i, ok in enumerate(match_list) if not ok), None)
        if first_rej is None:
            accepted = tuple(int(t) for t in draft_tokens)
            nxt = greedy_list[gamma]
            return SpeculativeBatchResult(
                accepted_draft_tokens=accepted,
                next_token=nxt,
                emitted_tokens=accepted + (nxt,),
                accepted_count=gamma,
                draft_count=gamma,
                bonus_accepted=True,
                acceptance_probs=accept_probs,
                rejected_at=None,
                backend="mlx",
            )
        accepted = tuple(int(t) for t in draft_tokens[:first_rej])
        nxt = greedy_list[first_rej]
        return SpeculativeBatchResult(
            accepted_draft_tokens=accepted,
            next_token=nxt,
            emitted_tokens=accepted + (nxt,),
            accepted_count=first_rej,
            draft_count=gamma,
            bonus_accepted=False,
            acceptance_probs=accept_probs,
            rejected_at=first_rej,
            backend="mlx",
        )

    # Stochastic lossless verification (vectorized over all gamma positions in MLX).
    d_arr = draft_logprobs if _is_mlx_array(draft_logprobs) else mx.array(draft_logprobs, dtype=mx.float32)
    d_arr = d_arr.astype(mx.float32)
    if d_arr.ndim != 2 or d_arr.shape[0] != gamma or d_arr.shape[1] != t_arr.shape[1]:
        raise ValueError(
            f"draft_logprobs must have shape ({gamma}, {t_arr.shape[1]}), got {tuple(d_arr.shape)}"
        )

    p_all = mx.softmax(t_arr / float(temperature), axis=-1)  # [gamma + 1, V]
    q_all = mx.softmax(d_arr, axis=-1)  # [gamma, V]
    row_idx = mx.arange(gamma, dtype=mx.int32)
    p_tok = p_all[row_idx, draft_idx]
    q_tok = q_all[row_idx, draft_idx]
    safe_q = mx.where(q_tok > 0.0, q_tok, 1.0)
    raw_ratio = mx.where(q_tok > 0.0, p_tok / safe_q, mx.where(p_tok > 0.0, 1.0, 0.0))
    acc_probs_arr = mx.minimum(raw_ratio, 1.0)

    u_list = (
        [rng.random() for _ in range(gamma)]
        if uniform_draws is None
        else [float(u) for u in uniform_draws]
    )
    if len(u_list) != gamma:
        raise ValueError(f"uniform_draws length {len(u_list)} != gamma {gamma}")
    u_arr = mx.array(u_list, dtype=mx.float32)
    acc_mask_arr = u_arr < acc_probs_arr
    mx.eval(p_all, q_all, acc_probs_arr, acc_mask_arr)

    acc_probs = tuple(float(v) for v in acc_probs_arr.tolist())
    acc_mask = [bool(v) for v in acc_mask_arr.tolist()]
    first_rej = next((i for i, ok in enumerate(acc_mask) if not ok), None)
    u_res = rng.random() if residual_draw is None else float(residual_draw)

    if first_rej is None:
        bonus_probs = [float(v) for v in p_all[gamma].tolist()]
        nxt = _sample_categorical_py(bonus_probs, u_res)
        accepted = tuple(int(t) for t in draft_tokens)
        return SpeculativeBatchResult(
            accepted_draft_tokens=accepted,
            next_token=nxt,
            emitted_tokens=accepted + (nxt,),
            accepted_count=gamma,
            draft_count=gamma,
            bonus_accepted=True,
            acceptance_probs=acc_probs,
            rejected_at=None,
            backend="mlx",
        )

    residual = mx.maximum(p_all[first_rej] - q_all[first_rej], 0.0)
    res_sum = mx.sum(residual)
    mx.eval(residual, res_sum)
    res_total = float(res_sum.item())
    if res_total > 0.0 and math.isfinite(res_total):
        res_probs = [float(v) / res_total for v in residual.tolist()]
    else:
        res_probs = [float(v) for v in p_all[first_rej].tolist()]
    nxt = _sample_categorical_py(res_probs, u_res)
    accepted = tuple(int(t) for t in draft_tokens[:first_rej])
    return SpeculativeBatchResult(
        accepted_draft_tokens=accepted,
        next_token=nxt,
        emitted_tokens=accepted + (nxt,),
        accepted_count=first_rej,
        draft_count=gamma,
        bonus_accepted=False,
        acceptance_probs=acc_probs,
        rejected_at=first_rej,
        backend="mlx",
    )


def verify_speculative_batch(
    draft_tokens: Sequence[int],
    draft_logprobs: Any,
    target_logits: Any,
    *,
    temperature: float = 0.0,
    uniform_draws: Sequence[float] | None = None,
    residual_draw: float | None = None,
    rng: random.Random | None = None,
    seed: int | None = None,
    use_mlx: bool = False,
) -> SpeculativeBatchResult:
    """Lossless speculative decoding verification (pure-Python reference + lazy MLX fast path).

    - When ``temperature == 0.0``: guarantees exact greedy token-for-token identity
      with autoregressive target decoding.
    - When ``temperature > 0.0``: accepts each draft token ``x_t`` with probability
      ``min(1, p_target(x_t) / p_draft(x_t))``, and on first rejection resamples
      from normalized ``max(0, p_target - p_draft)``, preserving the exact target
      distribution ``p_target`` mathematically.
    """
    temp = float(temperature)
    if not math.isfinite(temp) or temp < 0.0:
        raise ValueError(f"temperature must be finite and >= 0.0, got {temperature!r}")

    eff_rng = rng if rng is not None else random.Random(seed)
    if use_mlx or _is_mlx_array(target_logits) or _is_mlx_array(draft_logprobs):
        return _verify_speculative_batch_mlx(
            draft_tokens,
            draft_logprobs,
            target_logits,
            temperature=temp,
            uniform_draws=uniform_draws,
            residual_draw=residual_draw,
            rng=eff_rng,
        )

    gamma = len(draft_tokens)
    t_rows = [list(row) for row in target_logits]
    if len(t_rows) != gamma + 1:
        raise ValueError(
            f"target_logits must have gamma + 1 = {gamma + 1} rows, got {len(t_rows)}"
        )

    if gamma == 0:
        if temp == 0.0:
            nxt = _argmax_py(t_rows[0])
        else:
            p0 = _softmax_py(t_rows[0], temperature=temp)
            u_res = eff_rng.random() if residual_draw is None else float(residual_draw)
            nxt = _sample_categorical_py(p0, u_res)
        return SpeculativeBatchResult(
            accepted_draft_tokens=(),
            next_token=nxt,
            emitted_tokens=(nxt,),
            accepted_count=0,
            draft_count=0,
            bonus_accepted=True,
            acceptance_probs=(),
            rejected_at=None,
            backend="python",
        )

    vocab_size = len(t_rows[0])
    if any(len(row) != vocab_size for row in t_rows):
        raise ValueError("all target_logits rows must share the same vocab_size")

    if temp == 0.0:
        greedy = [_argmax_py(row) for row in t_rows]
        acc_probs_list: list[float] = []
        first_rej: int | None = None
        for idx in range(gamma):
            ok = int(draft_tokens[idx]) == greedy[idx]
            acc_probs_list.append(1.0 if ok else 0.0)
            if not ok and first_rej is None:
                first_rej = idx
        if first_rej is None:
            accepted = tuple(int(t) for t in draft_tokens)
            nxt = greedy[gamma]
            return SpeculativeBatchResult(
                accepted_draft_tokens=accepted,
                next_token=nxt,
                emitted_tokens=accepted + (nxt,),
                accepted_count=gamma,
                draft_count=gamma,
                bonus_accepted=True,
                acceptance_probs=tuple(acc_probs_list),
                rejected_at=None,
                backend="python",
            )
        accepted = tuple(int(t) for t in draft_tokens[:first_rej])
        nxt = greedy[first_rej]
        return SpeculativeBatchResult(
            accepted_draft_tokens=accepted,
            next_token=nxt,
            emitted_tokens=accepted + (nxt,),
            accepted_count=first_rej,
            draft_count=gamma,
            bonus_accepted=False,
            acceptance_probs=tuple(acc_probs_list),
            rejected_at=first_rej,
            backend="python",
        )

    d_rows = [list(row) for row in draft_logprobs]
    if len(d_rows) != gamma or any(len(row) != vocab_size for row in d_rows):
        raise ValueError(
            f"draft_logprobs must have shape ({gamma}, {vocab_size})"
        )

    u_list = (
        [eff_rng.random() for _ in range(gamma)]
        if uniform_draws is None
        else [float(u) for u in uniform_draws]
    )
    if len(u_list) != gamma:
        raise ValueError(f"uniform_draws length {len(u_list)} != gamma {gamma}")

    p_rows = [_softmax_py(row, temperature=temp) for row in t_rows]
    # Draft logprobs represent the already-temperature-scaled draft log-distribution.
    q_rows = [_softmax_py(row, temperature=1.0) for row in d_rows]

    acc_probs: list[float] = []
    first_rej = None
    for idx in range(gamma):
        tok = int(draft_tokens[idx])
        if tok < 0 or tok >= vocab_size:
            raise ValueError(f"draft token {tok} out of range [0, {vocab_size})")
        p_tok = p_rows[idx][tok]
        q_tok = q_rows[idx][tok]
        if q_tok > 0.0:
            a_prob = min(1.0, p_tok / q_tok)
        else:
            a_prob = 1.0 if p_tok > 0.0 else 0.0
        acc_probs.append(a_prob)
        if first_rej is None and not (u_list[idx] < a_prob):
            first_rej = idx

    u_res = eff_rng.random() if residual_draw is None else float(residual_draw)
    if first_rej is None:
        nxt = _sample_categorical_py(p_rows[gamma], u_res)
        accepted = tuple(int(t) for t in draft_tokens)
        return SpeculativeBatchResult(
            accepted_draft_tokens=accepted,
            next_token=nxt,
            emitted_tokens=accepted + (nxt,),
            accepted_count=gamma,
            draft_count=gamma,
            bonus_accepted=True,
            acceptance_probs=tuple(acc_probs),
            rejected_at=None,
            backend="python",
        )

    residual = [max(0.0, pv - qv) for pv, qv in zip(p_rows[first_rej], q_rows[first_rej], strict=True)]
    res_total = math.fsum(residual)
    if res_total > 0.0 and math.isfinite(res_total):
        res_probs = [r / res_total for r in residual]
    else:
        res_probs = p_rows[first_rej]
    nxt = _sample_categorical_py(res_probs, u_res)
    accepted = tuple(int(t) for t in draft_tokens[:first_rej])
    return SpeculativeBatchResult(
        accepted_draft_tokens=accepted,
        next_token=nxt,
        emitted_tokens=accepted + (nxt,),
        accepted_count=first_rej,
        draft_count=gamma,
        bonus_accepted=False,
        acceptance_probs=tuple(acc_probs),
        rejected_at=first_rej,
        backend="python",
    )


# ---------------------------------------------------------------------------
# 3. Toggleable Draft LoRA Adapter & Two-Pass SoloSpec Decoder
# ---------------------------------------------------------------------------


class DraftAdapterController:
    """Safe context-managed toggle for enabling/disabling a draft LoRA adapter."""

    def __init__(
        self,
        *,
        on_toggle: Callable[[bool], None] | None = None,
        initial_enabled: bool = False,
    ) -> None:
        self._on_toggle = on_toggle
        self._enabled = bool(initial_enabled)
        self._toggle_count = 0

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def toggle_count(self) -> int:
        return self._toggle_count

    def set_enabled(self, enabled: bool) -> None:
        target = bool(enabled)
        if target != self._enabled or self._toggle_count == 0:
            self._enabled = target
            self._toggle_count += 1
            if self._on_toggle is not None:
                self._on_toggle(target)

    @contextmanager
    def draft_enabled(self) -> Iterator[None]:
        prev = self._enabled
        self.set_enabled(True)
        try:
            yield
        finally:
            self.set_enabled(prev)

    @contextmanager
    def draft_disabled(self) -> Iterator[None]:
        prev = self._enabled
        self.set_enabled(False)
        try:
            yield
        finally:
            self.set_enabled(prev)


@dataclass(frozen=True)
class SoloSpecConfig:
    """Configuration for two-pass self-speculative LoRA decoding."""

    gamma: int = 4
    temperature: float = 0.0
    max_new_tokens: int = 64
    eos_token_id: int | None = None
    use_mlx: bool = False
    seed: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.gamma, bool) or self.gamma < 1:
            raise ValueError(f"gamma must be an integer >= 1, got {self.gamma!r}")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError(f"temperature must be finite and >= 0.0, got {self.temperature!r}")
        if isinstance(self.max_new_tokens, bool) or self.max_new_tokens < 1:
            raise ValueError(
                f"max_new_tokens must be an integer >= 1, got {self.max_new_tokens!r}"
            )


@dataclass
class SoloSpecTelemetry:
    """Cumulative acceptance-rate, tokens-per-step, and rollback telemetry."""

    steps: int = 0
    draft_proposed: int = 0
    draft_accepted: int = 0
    bonus_tokens: int = 0
    total_emitted: int = 0
    rollbacks: int = 0
    adapter_toggles: int = 0

    @property
    def acceptance_rate(self) -> float:
        return (self.draft_accepted / self.draft_proposed) if self.draft_proposed > 0 else 0.0

    @property
    def mean_tokens_per_step(self) -> float:
        return (self.total_emitted / self.steps) if self.steps > 0 else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "draft_proposed": self.draft_proposed,
            "draft_accepted": self.draft_accepted,
            "bonus_tokens": self.bonus_tokens,
            "total_emitted": self.total_emitted,
            "acceptance_rate": round(self.acceptance_rate, 6),
            "mean_tokens_per_step": round(self.mean_tokens_per_step, 6),
            "rollbacks": self.rollbacks,
            "adapter_toggles": self.adapter_toggles,
        }


@dataclass(frozen=True)
class SoloSpecStepResult:
    """Record for one complete two-pass SoloSpec decode step."""

    draft_tokens: tuple[int, ...]
    batch_result: SpeculativeBatchResult
    committed_position: int
    rolled_back_tokens: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "draft_tokens": list(self.draft_tokens),
            "batch_result": self.batch_result.as_dict(),
            "committed_position": self.committed_position,
            "rolled_back_tokens": self.rolled_back_tokens,
        }


@dataclass(frozen=True)
class SoloSpecGeneration:
    """Final output of :meth:`SoloSpecDecoder.generate`."""

    generated_tokens: tuple[int, ...]
    steps: tuple[SoloSpecStepResult, ...]
    telemetry: SoloSpecTelemetry

    def as_dict(self) -> dict[str, Any]:
        return {
            "generated_tokens": list(self.generated_tokens),
            "steps": [s.as_dict() for s in self.steps],
            "telemetry": self.telemetry.as_dict(),
        }


def _row_to_list(row: Any) -> list[float]:
    if _is_mlx_array(row):
        mx = importlib.import_module("mlx.core")
        mx.eval(row)
        return [float(v) for v in row.tolist()]
    return [float(v) for v in row]


def _log_softmax_py(logits: Sequence[float], temperature: float) -> list[float]:
    if temperature <= 0.0:
        # Sharp one-hot logprob approximation (not used for greedy path, kept well-defined).
        top = _argmax_py(logits)
        return [0.0 if i == top else -1e9 for i in range(len(logits))]
    probs = _softmax_py(logits, temperature=temperature)
    return [math.log(max(p, 1e-30)) for p in probs]


class SoloSpecDecoder:
    """Two-pass self-speculative LoRA decoder with exact hybrid-state rollback.

    Parameters
    ----------
    forward_fn:
        Callable ``(tokens: list[int], cache_layers: Sequence[Any], draft_enabled: bool)``
        returning either:
        - ``logits`` of shape ``[len(tokens), vocab_size]``, OR
        - ``(logits, boundary_snapshots)`` where ``boundary_snapshots`` is a
          sequence of length ``len(tokens)`` holding per-position
          :class:`RecurrentBoundarySnapshot` objects captured after each token
          in the parallel forward pass.
        If ``boundary_snapshots`` is not returned on a rejected hybrid step,
        the decoder rolls back to the pre-step snapshot and replays the exact
        accepted prefix ``[last_token, *accepted_draft]`` under the frozen base
        so hybrid ``conv_state`` / ``ssm_state`` are always 100% exact.
    adapter:
        :class:`DraftAdapterController` toggled ON for Pass 1 and OFF for Pass 2.
    config:
        :class:`SoloSpecConfig`.
    snapshot_manager:
        Optional :class:`HybridStateSnapshotManager`.
    """

    def __init__(
        self,
        forward_fn: Callable[[list[int], Sequence[Any], bool], Any],
        *,
        adapter: DraftAdapterController | None = None,
        config: SoloSpecConfig | None = None,
        snapshot_manager: HybridStateSnapshotManager | None = None,
    ) -> None:
        self._forward_fn = forward_fn
        self._adapter = adapter if adapter is not None else DraftAdapterController()
        self._config = config if config is not None else SoloSpecConfig()
        self._snapshots = (
            snapshot_manager if snapshot_manager is not None else HybridStateSnapshotManager()
        )
        self._rng = random.Random(self._config.seed)
        self._telemetry = SoloSpecTelemetry()

    @property
    def adapter(self) -> DraftAdapterController:
        return self._adapter

    @property
    def telemetry(self) -> SoloSpecTelemetry:
        return self._telemetry

    @property
    def snapshot_manager(self) -> HybridStateSnapshotManager:
        return self._snapshots

    def _unpack_forward(self, raw: Any) -> tuple[Any, Sequence[RecurrentBoundarySnapshot] | None]:
        if isinstance(raw, tuple) and len(raw) == 2 and (
            raw[1] is None or (isinstance(raw[1], Sequence) and not isinstance(raw[1], (str, bytes)))
        ):
            if raw[1] is None or len(raw[1]) == 0 or isinstance(raw[1][0], RecurrentBoundarySnapshot):
                return raw[0], raw[1]
        return raw, None

    def _sample_draft_token(self, logits_row: Any) -> tuple[int, list[float]]:
        row = _row_to_list(logits_row)
        temp = self._config.temperature
        if temp == 0.0:
            tok = _argmax_py(row)
            return tok, _log_softmax_py(row, temperature=0.0)
        probs = _softmax_py(row, temperature=temp)
        tok = _sample_categorical_py(probs, self._rng.random())
        logprobs = [math.log(max(p, 1e-30)) for p in probs]
        return tok, logprobs

    def step(
        self,
        last_token: int,
        cache_layers: Sequence[Any],
        *,
        token_position: int,
        gamma: int | None = None,
        kv_slab: Any = None,
        seq_id: str | None = None,
    ) -> SoloSpecStepResult:
        """Execute one two-pass SoloSpec decode step from ``token_position``."""
        eff_gamma = int(gamma if gamma is not None else self._config.gamma)
        if eff_gamma < 1:
            raise ValueError(f"gamma must be >= 1, got {eff_gamma}")

        if self._config.use_mlx:
            _require_mlx()

        # Snapshot verified state at boundary P BEFORE Pass 1 mutates anything.
        pre_step_snap = self._snapshots.capture(
            cache_layers,
            token_position=token_position,
            kv_slab=kv_slab,
            seq_id=seq_id,
        )

        # ---- Pass 1: Enable draft LoRA to propose `gamma` draft tokens + draft logprobs ----
        draft_tokens: list[int] = []
        draft_logprobs: list[list[float]] = []
        with self._adapter.draft_enabled():
            cur_tok = int(last_token)
            for _ in range(eff_gamma):
                raw_d = self._forward_fn([cur_tok], cache_layers, True)
                d_logits, _ = self._unpack_forward(raw_d)
                next_tok, next_lp = self._sample_draft_token(d_logits[0])
                draft_tokens.append(next_tok)
                draft_logprobs.append(next_lp)
                cur_tok = next_tok

        # Roll back completely to verified boundary P before frozen base verification!
        self._snapshots.restore(
            cache_layers,
            pre_step_snap,
            kv_slab=kv_slab,
            seq_id=seq_id,
        )

        # ---- Pass 2: Disable draft LoRA so frozen base verifies all gamma + 1 positions ----
        verify_tokens = [int(last_token), *draft_tokens]
        with self._adapter.draft_disabled():
            raw_t = self._forward_fn(verify_tokens, cache_layers, False)
            target_logits, step_boundaries = self._unpack_forward(raw_t)

        batch_result = verify_speculative_batch(
            draft_tokens,
            draft_logprobs,
            target_logits,
            temperature=self._config.temperature,
            rng=self._rng,
            use_mlx=self._config.use_mlx,
        )

        # Exact boundary rollback for KV cache AND hybrid recurrent states!
        accepted_n = batch_result.accepted_count
        rolled_back = eff_gamma - accepted_n
        committed_pos = token_position + 1 + accepted_n

        if rolled_back > 0:
            if step_boundaries is not None and len(step_boundaries) == eff_gamma + 1:
                self._snapshots.restore(
                    cache_layers,
                    step_boundaries[accepted_n],
                    kv_slab=kv_slab,
                    seq_id=seq_id,
                )
            else:
                # Exact fallback when forward_fn does not emit per-token boundary snapshots:
                # roll back to pre_step_snap and replay only the accepted prefix under frozen base.
                self._snapshots.restore(
                    cache_layers,
                    pre_step_snap,
                    kv_slab=kv_slab,
                    seq_id=seq_id,
                )
                accepted_prefix = [int(last_token), *draft_tokens[:accepted_n]]
                with self._adapter.draft_disabled():
                    self._forward_fn(accepted_prefix, cache_layers, False)

        # Record telemetry.
        self._telemetry.steps += 1
        self._telemetry.draft_proposed += eff_gamma
        self._telemetry.draft_accepted += accepted_n
        self._telemetry.bonus_tokens += 1 if batch_result.bonus_accepted else 0
        self._telemetry.total_emitted += batch_result.tokens_emitted
        self._telemetry.rollbacks = self._snapshots.rollback_count
        self._telemetry.adapter_toggles = self._adapter.toggle_count

        return SoloSpecStepResult(
            draft_tokens=tuple(draft_tokens),
            batch_result=batch_result,
            committed_position=committed_pos,
            rolled_back_tokens=rolled_back,
        )

    def generate(
        self,
        prompt_tokens: Sequence[int],
        cache_layers: Sequence[Any],
        *,
        max_new_tokens: int | None = None,
        kv_slab: Any = None,
        seq_id: str | None = None,
    ) -> SoloSpecGeneration:
        """Prefill prompt prefix under frozen base and run SoloSpec decode loop."""
        if not prompt_tokens:
            raise ValueError("prompt_tokens must be non-empty")

        limit = int(max_new_tokens if max_new_tokens is not None else self._config.max_new_tokens)
        if limit < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {limit}")

        # Prefill all prompt tokens except the final token so the cache holds P = len(prompt) - 1
        # and last_token = prompt[-1] is ready for Pass 1 / Pass 2.
        prefix = [int(t) for t in prompt_tokens[:-1]]
        last_tok = int(prompt_tokens[-1])
        pos = 0
        if prefix:
            with self._adapter.draft_disabled():
                self._forward_fn(prefix, cache_layers, False)
            pos = len(prefix)

        emitted: list[int] = []
        steps: list[SoloSpecStepResult] = []
        eos = self._config.eos_token_id

        while len(emitted) < limit:
            remaining = limit - len(emitted)
            step_gamma = min(self._config.gamma, max(1, remaining))
            step_res = self.step(
                last_tok,
                cache_layers,
                token_position=pos,
                gamma=step_gamma,
                kv_slab=kv_slab,
                seq_id=seq_id,
            )
            steps.append(step_res)
            pos = step_res.committed_position

            hit_eos = False
            for tok in step_res.batch_result.emitted_tokens:
                emitted.append(int(tok))
                if eos is not None and int(tok) == eos:
                    hit_eos = True
                    break
                if len(emitted) >= limit:
                    break
            if hit_eos or len(emitted) >= limit:
                break
            last_tok = int(step_res.batch_result.next_token)

        return SoloSpecGeneration(
            generated_tokens=tuple(emitted),
            steps=tuple(steps),
            telemetry=self._telemetry,
        )
