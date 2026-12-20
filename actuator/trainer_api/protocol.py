"""Wire protocol, little-endian tensor framing, and request/response models for Actuator Trainer API.

Pure Python standard library at import time (zero ``torch``, ``numpy``, ``starlette``, or
``uvicorn`` imports). Enforces strict bounds on payload sizes, tensor dtypes/shapes, monotonic
train-lane sequence numbers, adapter weight selectors, and exact multi-turn token continuation.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "ALL_LOSS_NAMES",
    "ALLOWED_LOGPROBS_MODE",
    "MAX_BODY_BYTES",
    "MAX_TENSOR_BYTES",
    "MAX_TENSOR_ELEMENTS",
    "MAX_TENSOR_NDIM",
    "PROTOCOL_VERSION",
    "SUPPORTED_DTYPES",
    "CreateSessionRequest",
    "Datum",
    "ExportRequest",
    "ForwardBackwardRequest",
    "ForwardRequest",
    "OptimStepRequest",
    "ProtocolError",
    "SampleCompletion",
    "SampleRequest",
    "SaveStateRequest",
    "SeqConflictError",
    "SnapshotNotFoundError",
    "SnapshotRequest",
    "TurnContinuation",
    "WireTensor",
    "canonical_body_sha256",
    "decode_tensor",
    "decode_tensor_1d",
    "encode_tensor",
    "hash_token_ids",
    "parse_weight_selector",
    "reshape_flat",
    "resolve_sample_prompts",
]

PROTOCOL_VERSION = "actuator.trainer_api/v1"
ALLOWED_LOGPROBS_MODE = "processed_logprobs"

MAX_BODY_BYTES = 32 * 1024 * 1024
MAX_TENSOR_BYTES = 16 * 1024 * 1024
MAX_TENSOR_ELEMENTS = 4_194_304
MAX_TENSOR_NDIM = 4

SUPPORTED_DTYPES: dict[str, tuple[str, int]] = {
    "float32": ("f", 4),
    "float64": ("d", 8),
    "int32": ("i", 4),
    "int64": ("q", 8),
    "uint32": ("I", 4),
    "bool": ("?", 1),
}

ALL_LOSS_NAMES: tuple[str, ...] = (
    "cross_entropy",
    "linear",
    "importance_sampling",
    "ppo",
    "grpo_kl",
    "cispo",
    "dro",
    "stable_reinforce",
    "simpo",
    "orpo",
    "kto",
    "npo",
    "kl_anchor",
)

_SNAPSHOT_SELECTOR_RE = re.compile(r"^snapshot:([1-9][0-9]*)$")
_SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]{1,128}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class ProtocolError(ActuatorRefusal):
    """Raised on malformed wire payloads, invalid tensor shapes/dtypes, or contract violations."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        code: str = "refused",
        facts: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, facts=facts)
        self.status_code = int(status_code)


class SeqConflictError(ProtocolError):
    """Raised when a train-lane ``seq`` violates monotonic ordering or idempotency digest."""

    def __init__(
        self,
        message: str,
        *,
        facts: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message, status_code=409, code="refused", facts=facts)


class SnapshotNotFoundError(ProtocolError, KeyError):
    """Raised when a requested ``snapshot:<seq>`` selector does not exist (``KeyError`` -> HTTP 404)."""

    def __init__(
        self,
        message: str,
        *,
        facts: Mapping[str, Any] | None = None,
    ) -> None:
        ProtocolError.__init__(self, message, status_code=404, code="refused", facts=facts)

    def __str__(self) -> str:
        return Exception.__str__(self)


# ---------------------------------------------------------------------------
# Hashing & Weight Selector Helpers
# ---------------------------------------------------------------------------


def canonical_body_sha256(payload: Mapping[str, Any] | bytes) -> str:
    """Return deterministic SHA-256 hex digest for idempotent train-lane request matching."""
    if isinstance(payload, (bytes, bytearray)):
        raw = bytes(payload)
    else:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
    return hashlib.sha256(raw).hexdigest()


def hash_token_ids(token_ids: Sequence[int]) -> str:
    """Compute a deterministic SHA-256 hex digest over little-endian signed 64-bit token IDs."""
    validated = _validate_token_id_list(token_ids, field_name="token_ids", allow_empty=True)
    raw = struct.pack(f"<{len(validated)}q", *validated) if validated else b""
    return hashlib.sha256(raw).hexdigest()


def parse_weight_selector(weights: str) -> tuple[str, int | None]:
    """Validate and parse ``weights`` selector into ``(kind, snapshot_seq)``.

    Allowed values: ``"current"``, ``"base"``, ``"initial"``, or ``"snapshot:<seq>"`` where
    ``<seq>`` is a positive integer.
    """
    if not isinstance(weights, str) or not weights.strip():
        raise ProtocolError(
            "weights selector must be a non-empty string ('current', 'base', 'initial', or 'snapshot:<seq>').",
            facts={"weights": weights},
        )
    cleaned = weights.strip()
    if cleaned in ("current", "base", "initial"):
        return cleaned, None
    match = _SNAPSHOT_SELECTOR_RE.fullmatch(cleaned)
    if match:
        return "snapshot", int(match.group(1))
    raise ProtocolError(
        f"Invalid weights selector {weights!r}; expected 'current', 'base', 'initial', or 'snapshot:<seq>'.",
        facts={"weights": weights},
    )


# ---------------------------------------------------------------------------
# Little-Endian Base64 Wire Tensor Framing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WireTensor:
    """Base64-encoded little-endian dense tensor for HTTP JSON transport."""

    dtype: str
    shape: tuple[int, ...]
    data_b64: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "dtype": self.dtype,
            "shape": list(self.shape),
            "data_b64": self.data_b64,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> WireTensor:
        if isinstance(raw, WireTensor):
            return raw
        if not isinstance(raw, Mapping):
            raise ProtocolError("WireTensor must be a JSON object with dtype, shape, and data_b64.")
        dtype = raw.get("dtype")
        shape_raw = raw.get("shape")
        data_b64 = raw.get("data_b64")
        if not isinstance(dtype, str) or dtype not in SUPPORTED_DTYPES:
            raise ProtocolError(
                f"Unsupported tensor dtype {dtype!r}; supported: {sorted(SUPPORTED_DTYPES)}.",
                facts={"dtype": dtype},
            )
        if not isinstance(shape_raw, (list, tuple)):
            raise ProtocolError("Tensor shape must be a list of non-negative integers.")
        shape = _validate_shape(shape_raw)
        if not isinstance(data_b64, str):
            raise ProtocolError("Tensor data_b64 must be a base64 string.")
        return cls(dtype=dtype, shape=shape, data_b64=data_b64)


def _validate_shape(shape_raw: Sequence[Any]) -> tuple[int, ...]:
    if len(shape_raw) > MAX_TENSOR_NDIM:
        raise ProtocolError(
            f"Tensor rank {len(shape_raw)} exceeds maximum allowed ndim ({MAX_TENSOR_NDIM}).",
            facts={"ndim": len(shape_raw), "max_ndim": MAX_TENSOR_NDIM},
        )
    dims: list[int] = []
    for dim in shape_raw:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise ProtocolError(
                f"Tensor shape dimension must be a non-negative integer, got {dim!r}.",
                facts={"dim": dim},
            )
        dims.append(dim)
    return tuple(dims)


def _numel_of_shape(shape: tuple[int, ...]) -> int:
    total = 1
    for dim in shape:
        total *= dim
        if total > MAX_TENSOR_ELEMENTS:
            raise ProtocolError(
                f"Tensor element count exceeds maximum allowed ({MAX_TENSOR_ELEMENTS}).",
                facts={"shape": list(shape), "max_elements": MAX_TENSOR_ELEMENTS},
            )
    return total


def _flatten_and_infer_shape(values: Any) -> tuple[list[Any], tuple[int, ...]]:
    if not isinstance(values, (list, tuple)):
        raise ProtocolError("Tensor values must be a list or nested list.")
    if len(values) == 0:
        return [], (0,)
    first = values[0]
    if isinstance(first, (list, tuple)):
        sub_flat: list[Any] = []
        expected_sub_shape: tuple[int, ...] | None = None
        for item in values:
            if not isinstance(item, (list, tuple)):
                raise ProtocolError("Ragged nested tensor values are not allowed.")
            flat_i, sub_shape = _flatten_and_infer_shape(item)
            if expected_sub_shape is None:
                expected_sub_shape = sub_shape
            elif sub_shape != expected_sub_shape:
                raise ProtocolError(
                    f"Ragged nested tensor shape: expected {expected_sub_shape}, got {sub_shape}."
                )
            sub_flat.extend(flat_i)
        assert expected_sub_shape is not None
        return sub_flat, (len(values),) + expected_sub_shape
    for item in values:
        if isinstance(item, (list, tuple)):
            raise ProtocolError("Ragged nested tensor values are not allowed.")
    return list(values), (len(values),)


def encode_tensor(
    values: Sequence[Any],
    *,
    dtype: str = "float32",
    shape: Sequence[int] | None = None,
    max_bytes: int = MAX_TENSOR_BYTES,
) -> WireTensor:
    """Encode a flat or nested Python sequence into a little-endian base64 :class:`WireTensor`."""
    if dtype not in SUPPORTED_DTYPES:
        raise ProtocolError(
            f"Unsupported tensor dtype {dtype!r}; supported: {sorted(SUPPORTED_DTYPES)}.",
            facts={"dtype": dtype},
        )
    fmt_char, itemsize = SUPPORTED_DTYPES[dtype]
    flat, inferred_shape = _flatten_and_infer_shape(values)
    resolved_shape = _validate_shape(shape) if shape is not None else _validate_shape(inferred_shape)
    numel = _numel_of_shape(resolved_shape)
    if len(flat) != numel:
        raise ProtocolError(
            f"Tensor value count {len(flat)} does not match shape {list(resolved_shape)} (expected {numel}).",
            facts={"value_count": len(flat), "shape": list(resolved_shape)},
        )
    byte_len = numel * itemsize
    if byte_len > max_bytes:
        raise ProtocolError(
            f"Encoded tensor size {byte_len} bytes exceeds limit ({max_bytes} bytes).",
            facts={"byte_len": byte_len, "max_bytes": max_bytes},
        )
    if numel == 0:
        return WireTensor(dtype=dtype, shape=resolved_shape, data_b64="")

    coerced: list[Any]
    if dtype in ("float32", "float64"):
        coerced = []
        for v in flat:
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ProtocolError(f"Expected numeric value for {dtype}, got {v!r}.")
            coerced.append(float(v))
    elif dtype in ("int32", "int64", "uint32"):
        coerced = []
        for v in flat:
            if isinstance(v, bool) or not isinstance(v, int):
                raise ProtocolError(f"Expected integer value for {dtype}, got {v!r}.")
            coerced.append(int(v))
    else:
        coerced = [bool(v) for v in flat]

    try:
        raw = struct.pack(f"<{numel}{fmt_char}", *coerced)
    except struct.error as exc:
        raise ProtocolError(f"Failed to pack tensor as little-endian {dtype}: {exc}") from exc
    data_b64 = base64.b64encode(raw).decode("ascii")
    return WireTensor(dtype=dtype, shape=resolved_shape, data_b64=data_b64)


def decode_tensor(
    tensor: WireTensor | Mapping[str, Any],
    *,
    expected_dtype: str | None = None,
    expected_ndim: int | None = None,
    max_bytes: int = MAX_TENSOR_BYTES,
    require_finite: bool = False,
) -> tuple[list[Any], tuple[int, ...], str]:
    """Validate and decode a little-endian base64 :class:`WireTensor` into ``(flat, shape, dtype)``."""
    wire = WireTensor.from_dict(tensor)
    if expected_dtype is not None and wire.dtype != expected_dtype:
        raise ProtocolError(
            f"Expected tensor dtype {expected_dtype!r}, got {wire.dtype!r}.",
            facts={"expected_dtype": expected_dtype, "dtype": wire.dtype},
        )
    if expected_ndim is not None and len(wire.shape) != expected_ndim:
        raise ProtocolError(
            f"Expected tensor with ndim={expected_ndim}, got shape {list(wire.shape)}.",
            facts={"expected_ndim": expected_ndim, "shape": list(wire.shape)},
        )
    fmt_char, itemsize = SUPPORTED_DTYPES[wire.dtype]
    numel = _numel_of_shape(wire.shape)
    expected_bytes = numel * itemsize
    if expected_bytes > max_bytes:
        raise ProtocolError(
            f"Declared tensor size {expected_bytes} bytes exceeds limit ({max_bytes} bytes).",
            facts={"byte_len": expected_bytes, "max_bytes": max_bytes},
        )

    # Bound base64 input length BEFORE decoding to prevent memory amplification attacks.
    max_b64_len = ((max_bytes + 2) // 3) * 4 + 16
    if len(wire.data_b64) > max_b64_len:
        raise ProtocolError(
            f"Tensor base64 payload length {len(wire.data_b64)} exceeds bound ({max_b64_len}).",
            facts={"b64_len": len(wire.data_b64), "max_b64_len": max_b64_len},
        )
    if expected_bytes == 0:
        if wire.data_b64:
            try:
                raw = base64.b64decode(wire.data_b64.encode("ascii"), validate=True)
            except (ValueError, UnicodeEncodeError) as exc:
                raise ProtocolError(f"Invalid base64 tensor payload: {exc}") from exc
            if len(raw) != 0:
                raise ProtocolError(
                    f"Empty-shape tensor {list(wire.shape)} carried {len(raw)} unexpected bytes."
                )
        return [], wire.shape, wire.dtype

    try:
        raw = base64.b64decode(wire.data_b64.encode("ascii"), validate=True)
    except (ValueError, UnicodeEncodeError) as exc:
        raise ProtocolError(f"Invalid base64 tensor payload: {exc}") from exc

    if len(raw) != expected_bytes:
        raise ProtocolError(
            f"Decoded tensor byte length {len(raw)} does not match shape {list(wire.shape)} "
            f"and dtype {wire.dtype} (expected {expected_bytes} bytes).",
            facts={"actual_bytes": len(raw), "expected_bytes": expected_bytes},
        )
    values = list(struct.unpack(f"<{numel}{fmt_char}", raw))
    if require_finite and wire.dtype in ("float32", "float64"):
        for idx, val in enumerate(values):
            if not math.isfinite(val):
                raise ProtocolError(
                    f"Tensor contains non-finite value {val!r} at flat index {idx}.",
                    facts={"index": idx},
                )
    return values, wire.shape, wire.dtype


def decode_tensor_1d(
    tensor: WireTensor | Mapping[str, Any],
    *,
    expected_len: int | None = None,
    expected_dtype: str | None = None,
    require_finite: bool = False,
) -> list[float]:
    """Decode a 1-D numeric :class:`WireTensor` into a Python ``list[float]``."""
    vals, shape, _ = decode_tensor(
        tensor,
        expected_dtype=expected_dtype,
        expected_ndim=1,
        require_finite=require_finite,
    )
    if expected_len is not None and shape[0] != expected_len:
        raise ProtocolError(
            f"Expected 1-D tensor length {expected_len}, got {shape[0]}.",
            facts={"expected_len": expected_len, "actual_len": shape[0]},
        )
    return [float(v) for v in vals]


def reshape_flat(flat: Sequence[Any], shape: Sequence[int]) -> Any:
    """Reshape a flat sequence into nested Python lists matching ``shape``."""
    dims = tuple(shape)
    if not dims:
        return list(flat)
    if len(dims) == 1:
        return list(flat)
    stride = 1
    for d in dims[1:]:
        stride *= d
    return [
        reshape_flat(flat[i * stride : (i + 1) * stride], dims[1:])
        for i in range(dims[0])
    ]


# ---------------------------------------------------------------------------
# Validation Helpers for Request Models
# ---------------------------------------------------------------------------


def _validate_token_id_list(
    raw: Any,
    *,
    field_name: str,
    allow_empty: bool = False,
) -> list[int]:
    if not isinstance(raw, (list, tuple)):
        raise ProtocolError(f"{field_name} must be a list of non-negative integers.")
    if not allow_empty and len(raw) == 0:
        raise ProtocolError(f"{field_name} must not be empty.")
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ProtocolError(
                f"{field_name} entries must be non-negative integers, got {item!r}.",
                facts={"field": field_name},
            )
        out.append(item)
    return out


def _validate_positive_int(raw: Any, field_name: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ProtocolError(f"{field_name} must be a positive integer, got {raw!r}.")
    return raw


def _validate_finite_float(
    raw: Any,
    field_name: str,
    *,
    min_value: float | None = None,
) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ProtocolError(f"{field_name} must be a finite number, got {raw!r}.")
    fval = float(raw)
    if not math.isfinite(fval):
        raise ProtocolError(f"{field_name} must be finite, got {raw!r}.")
    if min_value is not None and fval < min_value:
        raise ProtocolError(f"{field_name} must be >= {min_value}, got {fval}.")
    return fval


def _opt_wire_tensor(raw: Any) -> WireTensor | None:
    if raw is None:
        return None
    if isinstance(raw, WireTensor):
        return raw
    if isinstance(raw, Mapping):
        return WireTensor.from_dict(raw)
    if isinstance(raw, (list, tuple)):
        return encode_tensor(raw, dtype="float32")
    raise ProtocolError(f"Expected WireTensor or sequence of floats, got {type(raw).__name__}.")


# ---------------------------------------------------------------------------
# Request & Response Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Datum:
    """Single tokenized training/scoring sequence with optional per-token tensors."""

    tokens: list[int]
    target_tokens: list[int] | None = None
    weights: WireTensor | None = None
    advantages: WireTensor | None = None
    sampling_logprobs: WireTensor | None = None
    ref_logprobs: WireTensor | None = None
    linear_coeffs: WireTensor | None = None
    pair_role: str | None = None
    pair_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def scored_len(self) -> int:
        if self.target_tokens is not None:
            return len(self.target_tokens)
        return max(len(self.tokens) - 1, 0)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"tokens": list(self.tokens)}
        if self.target_tokens is not None:
            out["target_tokens"] = list(self.target_tokens)
        if self.weights is not None:
            out["weights"] = self.weights.to_dict()
        if self.advantages is not None:
            out["advantages"] = self.advantages.to_dict()
        if self.sampling_logprobs is not None:
            out["sampling_logprobs"] = self.sampling_logprobs.to_dict()
        if self.ref_logprobs is not None:
            out["ref_logprobs"] = self.ref_logprobs.to_dict()
        if self.linear_coeffs is not None:
            out["linear_coeffs"] = self.linear_coeffs.to_dict()
        if self.pair_role is not None:
            out["pair_role"] = self.pair_role
        if self.pair_id is not None:
            out["pair_id"] = self.pair_id
        if self.metadata:
            out["metadata"] = dict(self.metadata)
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> Datum:
        if isinstance(raw, Datum):
            return raw
        if not isinstance(raw, Mapping):
            raise ProtocolError("Each datum must be a JSON object.")
        tokens = _validate_token_id_list(raw.get("tokens"), field_name="tokens", allow_empty=False)
        raw_targets = raw.get("target_tokens")
        target_tokens = (
            _validate_token_id_list(raw_targets, field_name="target_tokens", allow_empty=False)
            if raw_targets is not None
            else None
        )
        scored_len = len(target_tokens) if target_tokens is not None else len(tokens) - 1
        if scored_len < 1:
            raise ProtocolError(
                "Datum must have at least 2 tokens (or explicit non-empty target_tokens)."
            )
        if target_tokens is not None and len(target_tokens) > len(tokens):
            raise ProtocolError(
                f"target_tokens length ({len(target_tokens)}) cannot exceed tokens length ({len(tokens)})."
            )

        weights = _opt_wire_tensor(raw.get("weights"))
        advantages = _opt_wire_tensor(raw.get("advantages"))
        sampling_logprobs = _opt_wire_tensor(raw.get("sampling_logprobs"))
        ref_logprobs = _opt_wire_tensor(raw.get("ref_logprobs"))
        linear_coeffs = _opt_wire_tensor(raw.get("linear_coeffs"))

        # Validate per-token tensor lengths eagerly so bad wire tensors fail fast.
        for name, wt in (
            ("weights", weights),
            ("advantages", advantages),
            ("sampling_logprobs", sampling_logprobs),
            ("ref_logprobs", ref_logprobs),
            ("linear_coeffs", linear_coeffs),
        ):
            if wt is not None:
                decode_tensor_1d(wt, expected_len=scored_len, require_finite=True)

        pair_role = raw.get("pair_role")
        if pair_role is not None:
            if pair_role not in ("chosen", "rejected", "desirable", "undesirable"):
                raise ProtocolError(
                    f"Invalid pair_role {pair_role!r}; expected chosen, rejected, desirable, or undesirable."
                )
        pair_id = raw.get("pair_id")
        if pair_id is not None and not isinstance(pair_id, str):
            raise ProtocolError("pair_id must be a string when supplied.")
        metadata = raw.get("metadata") or {}
        if not isinstance(metadata, Mapping):
            raise ProtocolError("metadata must be a JSON object.")
        return cls(
            tokens=tokens,
            target_tokens=target_tokens,
            weights=weights,
            advantages=advantages,
            sampling_logprobs=sampling_logprobs,
            ref_logprobs=ref_logprobs,
            linear_coeffs=linear_coeffs,
            pair_role=pair_role,
            pair_id=pair_id,
            metadata=dict(metadata),
        )


@dataclass(frozen=True)
class CreateSessionRequest:
    """Parameters to initialize a new interactive LoRA trainer session."""

    model: str
    backend: str = "torch"
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    target_modules: list[str] | None = None
    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    seed: int = 42
    vocab_size: int = 64
    max_cost_usd: float | None = None
    gpu_hourly_usd: float | None = None
    max_snapshots: int = 8
    vllm_enabled: bool = False
    vllm_config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model": self.model,
            "backend": self.backend,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "max_grad_norm": self.max_grad_norm,
            "seed": self.seed,
            "vocab_size": self.vocab_size,
            "max_snapshots": self.max_snapshots,
            "vllm_enabled": self.vllm_enabled,
        }
        if self.target_modules is not None:
            out["target_modules"] = list(self.target_modules)
        if self.max_cost_usd is not None:
            out["max_cost_usd"] = self.max_cost_usd
        if self.gpu_hourly_usd is not None:
            out["gpu_hourly_usd"] = self.gpu_hourly_usd
        if self.vllm_config:
            out["vllm_config"] = dict(self.vllm_config)
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> CreateSessionRequest:
        if isinstance(raw, CreateSessionRequest):
            return raw
        if not isinstance(raw, Mapping):
            raise ProtocolError("Session creation body must be a JSON object.")
        model = str(raw.get("model") or "").strip()
        if not model:
            raise ProtocolError("model is required and must be a non-empty string.")
        backend = str(raw.get("backend", "torch")).strip().lower()
        if backend not in ("torch", "mock"):
            raise ProtocolError(f"Unsupported backend {backend!r}; expected 'torch' or 'mock'.")
        lora_rank = _validate_positive_int(raw.get("lora_rank", 16), "lora_rank")
        lora_alpha = _validate_finite_float(raw.get("lora_alpha", 32.0), "lora_alpha", min_value=0.0)
        lora_dropout = _validate_finite_float(
            raw.get("lora_dropout", 0.0), "lora_dropout", min_value=0.0
        )
        if lora_dropout >= 1.0:
            raise ProtocolError("lora_dropout must be in [0.0, 1.0).")
        raw_targets = raw.get("target_modules")
        target_modules: list[str] | None = None
        if raw_targets is not None:
            if not isinstance(raw_targets, (list, tuple)) or not all(
                isinstance(t, str) and t.strip() for t in raw_targets
            ):
                raise ProtocolError("target_modules must be a list of non-empty strings.")
            target_modules = [t.strip() for t in raw_targets]
        learning_rate = _validate_finite_float(
            raw.get("learning_rate", 1e-4), "learning_rate", min_value=0.0
        )
        weight_decay = _validate_finite_float(
            raw.get("weight_decay", 0.0), "weight_decay", min_value=0.0
        )
        max_grad_norm = _validate_finite_float(
            raw.get("max_grad_norm", 1.0), "max_grad_norm", min_value=0.0
        )
        seed = int(raw.get("seed", 42))
        vocab_size = _validate_positive_int(raw.get("vocab_size", 64), "vocab_size")
        max_cost_usd = (
            _validate_finite_float(raw["max_cost_usd"], "max_cost_usd", min_value=0.0)
            if raw.get("max_cost_usd") is not None
            else None
        )
        gpu_hourly_usd = (
            _validate_finite_float(raw["gpu_hourly_usd"], "gpu_hourly_usd", min_value=0.0)
            if raw.get("gpu_hourly_usd") is not None
            else None
        )
        max_snapshots = _validate_positive_int(raw.get("max_snapshots", 8), "max_snapshots")
        vllm_enabled = bool(raw.get("vllm_enabled", False))
        vllm_config = raw.get("vllm_config") or {}
        if not isinstance(vllm_config, Mapping):
            raise ProtocolError("vllm_config must be a JSON object.")
        return cls(
            model=model,
            backend=backend,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
            seed=seed,
            vocab_size=vocab_size,
            max_cost_usd=max_cost_usd,
            gpu_hourly_usd=gpu_hourly_usd,
            max_snapshots=max_snapshots,
            vllm_enabled=vllm_enabled,
            vllm_config=dict(vllm_config),
        )


@dataclass(frozen=True)
class ForwardBackwardRequest:
    """Ordered train-lane forward + backward gradient accumulation request."""

    seq: int
    data: list[Datum]
    loss: str = "cross_entropy"
    loss_config: dict[str, Any] = field(default_factory=dict)
    weights: str = "current"
    return_logprobs: bool = False
    micro_batch_size: int | None = None
    accum_scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "seq": self.seq,
            "data": [d.to_dict() for d in self.data],
            "loss": self.loss,
            "weights": self.weights,
            "return_logprobs": self.return_logprobs,
            "accum_scale": self.accum_scale,
        }
        if self.loss_config:
            out["loss_config"] = dict(self.loss_config)
        if self.micro_batch_size is not None:
            out["micro_batch_size"] = self.micro_batch_size
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> ForwardBackwardRequest:
        if isinstance(raw, ForwardBackwardRequest):
            return raw
        if not isinstance(raw, Mapping):
            raise ProtocolError("forward_backward body must be a JSON object.")
        seq = _validate_positive_int(raw.get("seq"), "seq")
        raw_data = raw.get("data")
        if not isinstance(raw_data, (list, tuple)) or len(raw_data) == 0:
            raise ProtocolError("data must be a non-empty list of Datum objects.")
        data = [Datum.from_dict(item) for item in raw_data]
        loss = str(raw.get("loss", "cross_entropy")).strip().lower()
        if loss not in ALL_LOSS_NAMES:
            raise ProtocolError(
                f"Unknown loss {loss!r}; supported losses: {', '.join(ALL_LOSS_NAMES)}.",
                facts={"loss": loss},
            )
        loss_config = raw.get("loss_config") or {}
        if not isinstance(loss_config, Mapping):
            raise ProtocolError("loss_config must be a JSON object.")
        weights = str(raw.get("weights", "current")).strip()
        parse_weight_selector(weights)
        if weights != "current":
            raise ProtocolError(
                f"forward_backward only accumulates gradients on weights='current', got {weights!r}.",
                facts={"weights": weights},
            )
        return_logprobs = bool(raw.get("return_logprobs", False))
        mb = raw.get("micro_batch_size")
        micro_batch_size = _validate_positive_int(mb, "micro_batch_size") if mb is not None else None
        accum_scale = _validate_finite_float(raw.get("accum_scale", 1.0), "accum_scale", min_value=0.0)
        return cls(
            seq=seq,
            data=data,
            loss=loss,
            loss_config=dict(loss_config),
            weights=weights,
            return_logprobs=return_logprobs,
            micro_batch_size=micro_batch_size,
            accum_scale=accum_scale,
        )


@dataclass(frozen=True)
class ForwardRequest:
    """No-grad forward scoring / logprob inspection request (supports any weight selector)."""

    data: list[Datum]
    loss: str | None = None
    loss_config: dict[str, Any] = field(default_factory=dict)
    weights: str = "current"
    return_logprobs: bool = True
    seq: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "data": [d.to_dict() for d in self.data],
            "weights": self.weights,
            "return_logprobs": self.return_logprobs,
        }
        if self.loss is not None:
            out["loss"] = self.loss
        if self.loss_config:
            out["loss_config"] = dict(self.loss_config)
        if self.seq is not None:
            out["seq"] = self.seq
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> ForwardRequest:
        if isinstance(raw, ForwardRequest):
            return raw
        if not isinstance(raw, Mapping):
            raise ProtocolError("forward body must be a JSON object.")
        raw_data = raw.get("data")
        if not isinstance(raw_data, (list, tuple)) or len(raw_data) == 0:
            raise ProtocolError("data must be a non-empty list of Datum objects.")
        data = [Datum.from_dict(item) for item in raw_data]
        loss_raw = raw.get("loss")
        loss: str | None = None
        if loss_raw is not None:
            loss = str(loss_raw).strip().lower()
            if loss not in ALL_LOSS_NAMES:
                raise ProtocolError(
                    f"Unknown loss {loss!r}; supported losses: {', '.join(ALL_LOSS_NAMES)}.",
                    facts={"loss": loss},
                )
        loss_config = raw.get("loss_config") or {}
        if not isinstance(loss_config, Mapping):
            raise ProtocolError("loss_config must be a JSON object.")
        weights = str(raw.get("weights", "current")).strip()
        parse_weight_selector(weights)
        return_logprobs = bool(raw.get("return_logprobs", True))
        seq_raw = raw.get("seq")
        seq = _validate_positive_int(seq_raw, "seq") if seq_raw is not None else None
        return cls(
            data=data,
            loss=loss,
            loss_config=dict(loss_config),
            weights=weights,
            return_logprobs=return_logprobs,
            seq=seq,
        )


@dataclass(frozen=True)
class OptimStepRequest:
    """Ordered train-lane optimizer step request."""

    seq: int
    learning_rate: float | None = None
    max_grad_norm: float | None = None
    weight_decay: float | None = None
    zero_grad: bool = True

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"seq": self.seq, "zero_grad": self.zero_grad}
        if self.learning_rate is not None:
            out["learning_rate"] = self.learning_rate
        if self.max_grad_norm is not None:
            out["max_grad_norm"] = self.max_grad_norm
        if self.weight_decay is not None:
            out["weight_decay"] = self.weight_decay
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> OptimStepRequest:
        if isinstance(raw, OptimStepRequest):
            return raw
        if not isinstance(raw, Mapping):
            raise ProtocolError("optim_step body must be a JSON object.")
        seq = _validate_positive_int(raw.get("seq"), "seq")
        lr = (
            _validate_finite_float(raw["learning_rate"], "learning_rate", min_value=0.0)
            if raw.get("learning_rate") is not None
            else None
        )
        mgn = (
            _validate_finite_float(raw["max_grad_norm"], "max_grad_norm", min_value=0.0)
            if raw.get("max_grad_norm") is not None
            else None
        )
        wd = (
            _validate_finite_float(raw["weight_decay"], "weight_decay", min_value=0.0)
            if raw.get("weight_decay") is not None
            else None
        )
        zero_grad = bool(raw.get("zero_grad", True))
        return cls(
            seq=seq,
            learning_rate=lr,
            max_grad_norm=mgn,
            weight_decay=wd,
            zero_grad=zero_grad,
        )


@dataclass(frozen=True)
class SnapshotRequest:
    """Ordered train-lane adapter snapshot request (addressable via ``snapshot:<seq>``)."""

    seq: int
    name: str | None = None
    sync_sampler: bool = True

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"seq": self.seq, "sync_sampler": self.sync_sampler}
        if self.name is not None:
            out["name"] = self.name
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> SnapshotRequest:
        if isinstance(raw, SnapshotRequest):
            return raw
        if not isinstance(raw, Mapping):
            raise ProtocolError("snapshot body must be a JSON object.")
        seq = _validate_positive_int(raw.get("seq"), "seq")
        name = raw.get("name")
        if name is not None:
            if not isinstance(name, str) or not _SAFE_NAME_RE.fullmatch(name):
                raise ProtocolError(
                    f"Invalid snapshot name {name!r}; expected 1-128 [a-zA-Z0-9._-] characters."
                )
        sync_sampler = bool(raw.get("sync_sampler", True))
        return cls(seq=seq, name=name, sync_sampler=sync_sampler)


@dataclass(frozen=True)
class SaveStateRequest:
    """Ordered train-lane full checkpoint state save request."""

    seq: int
    path: str
    include_optimizer: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "path": self.path,
            "include_optimizer": self.include_optimizer,
        }

    @classmethod
    def from_dict(cls, raw: Any) -> SaveStateRequest:
        if isinstance(raw, SaveStateRequest):
            return raw
        if not isinstance(raw, Mapping):
            raise ProtocolError("save_state body must be a JSON object.")
        seq = _validate_positive_int(raw.get("seq"), "seq")
        path = str(raw.get("path") or "").strip()
        if not path:
            raise ProtocolError("save_state requires a non-empty destination path.")
        include_optimizer = bool(raw.get("include_optimizer", True))
        return cls(seq=seq, path=path, include_optimizer=include_optimizer)


@dataclass(frozen=True)
class ExportRequest:
    """Ordered train-lane adapter or merged model export request."""

    seq: int
    path: str
    format: str = "adapter"

    def to_dict(self) -> dict[str, Any]:
        return {"seq": self.seq, "path": self.path, "format": self.format}

    @classmethod
    def from_dict(cls, raw: Any) -> ExportRequest:
        if isinstance(raw, ExportRequest):
            return raw
        if not isinstance(raw, Mapping):
            raise ProtocolError("export body must be a JSON object.")
        seq = _validate_positive_int(raw.get("seq"), "seq")
        path = str(raw.get("path") or "").strip()
        if not path:
            raise ProtocolError("export requires a non-empty destination path.")
        fmt = str(raw.get("format", "adapter")).strip().lower()
        if fmt not in ("adapter", "merged"):
            raise ProtocolError(f"Unsupported export format {fmt!r}; expected 'adapter' or 'merged'.")
        return cls(seq=seq, path=path, format=fmt)


# ---------------------------------------------------------------------------
# Sample Lane & Exact Multi-Turn Continue Contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TurnContinuation:
    """Exact token-level multi-turn continuation preserving prior token IDs without retokenization."""

    prior_token_ids: list[int]
    append_token_ids: list[int] = field(default_factory=list)
    prefix_sha256: str | None = None

    def resolve_prompt_tokens(self) -> list[int]:
        """Verify ``prefix_sha256`` (when provided) and return exact concatenated token IDs."""
        if self.prefix_sha256 is not None:
            actual = hash_token_ids(self.prior_token_ids)
            if actual != self.prefix_sha256:
                raise ProtocolError(
                    "Multi-turn continuation prefix_sha256 mismatch: prior_token_ids do not match "
                    "the exact token history from the previous turn.",
                    facts={"expected_sha256": self.prefix_sha256, "actual_sha256": actual},
                )
        combined = list(self.prior_token_ids) + list(self.append_token_ids)
        if not combined:
            raise ProtocolError("Multi-turn continuation produced an empty token sequence.")
        return combined

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "prior_token_ids": list(self.prior_token_ids),
            "append_token_ids": list(self.append_token_ids),
        }
        if self.prefix_sha256 is not None:
            out["prefix_sha256"] = self.prefix_sha256
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> TurnContinuation:
        if isinstance(raw, TurnContinuation):
            return raw
        if not isinstance(raw, Mapping):
            raise ProtocolError("Each continue_from entry must be a JSON object.")
        prior = _validate_token_id_list(
            raw.get("prior_token_ids"), field_name="prior_token_ids", allow_empty=False
        )
        append = _validate_token_id_list(
            raw.get("append_token_ids", []),
            field_name="append_token_ids",
            allow_empty=True,
        )
        prefix_sha256 = raw.get("prefix_sha256")
        if prefix_sha256 is not None:
            if not isinstance(prefix_sha256, str) or not _SHA256_HEX_RE.fullmatch(
                prefix_sha256.lower()
            ):
                raise ProtocolError("prefix_sha256 must be a 64-character lowercase SHA-256 hex digest.")
            prefix_sha256 = prefix_sha256.lower()
        return cls(
            prior_token_ids=prior,
            append_token_ids=append,
            prefix_sha256=prefix_sha256,
        )


@dataclass(frozen=True)
class SampleRequest:
    """Concurrent sample-lane generation request with exact token IDs and processed logprobs."""

    prompts: list[list[int]] = field(default_factory=list)
    continue_from: list[TurnContinuation] | None = None
    weights: str = "current"
    max_tokens: int = 128
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    n: int = 1
    stop_token_ids: list[int] = field(default_factory=list)
    seed: int | None = None
    return_logprobs: bool = True
    logprobs_mode: str = ALLOWED_LOGPROBS_MODE

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "weights": self.weights,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "n": self.n,
            "stop_token_ids": list(self.stop_token_ids),
            "return_logprobs": self.return_logprobs,
            "logprobs_mode": self.logprobs_mode,
        }
        if self.prompts:
            out["prompts"] = [list(p) for p in self.prompts]
        if self.continue_from is not None:
            out["continue_from"] = [c.to_dict() for c in self.continue_from]
        if self.seed is not None:
            out["seed"] = self.seed
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> SampleRequest:
        if isinstance(raw, SampleRequest):
            return raw
        if not isinstance(raw, Mapping):
            raise ProtocolError("sample body must be a JSON object.")
        raw_prompts = raw.get("prompts")
        raw_continue = raw.get("continue_from")
        if raw_prompts and raw_continue:
            raise ProtocolError("Specify either prompts or continue_from, not both.")
        prompts: list[list[int]] = []
        continue_from: list[TurnContinuation] | None = None
        if raw_continue is not None:
            if not isinstance(raw_continue, (list, tuple)) or len(raw_continue) == 0:
                raise ProtocolError("continue_from must be a non-empty list.")
            continue_from = [TurnContinuation.from_dict(item) for item in raw_continue]
            # Validate prefix hashes eagerly.
            for cont in continue_from:
                cont.resolve_prompt_tokens()
        elif raw_prompts is not None:
            if not isinstance(raw_prompts, (list, tuple)) or len(raw_prompts) == 0:
                raise ProtocolError("prompts must be a non-empty list of token-ID lists.")
            prompts = [
                _validate_token_id_list(p, field_name=f"prompts[{idx}]", allow_empty=False)
                for idx, p in enumerate(raw_prompts)
            ]
        else:
            raise ProtocolError("sample requires either non-empty prompts or continue_from.")

        weights = str(raw.get("weights", "current")).strip()
        parse_weight_selector(weights)
        max_tokens = _validate_positive_int(raw.get("max_tokens", 128), "max_tokens")
        temperature = _validate_finite_float(
            raw.get("temperature", 1.0), "temperature", min_value=0.0
        )
        top_p = _validate_finite_float(raw.get("top_p", 1.0), "top_p", min_value=0.0)
        if top_p <= 0.0 or top_p > 1.0:
            raise ProtocolError(f"top_p must be in (0.0, 1.0], got {top_p}.")
        raw_top_k = raw.get("top_k", -1)
        if isinstance(raw_top_k, bool) or not isinstance(raw_top_k, int) or raw_top_k < -1:
            raise ProtocolError(f"top_k must be -1 or a non-negative integer, got {raw_top_k!r}.")
        n = _validate_positive_int(raw.get("n", 1), "n")
        stop_token_ids = _validate_token_id_list(
            raw.get("stop_token_ids", []),
            field_name="stop_token_ids",
            allow_empty=True,
        )
        seed_raw = raw.get("seed")
        seed: int | None = None
        if seed_raw is not None:
            if isinstance(seed_raw, bool) or not isinstance(seed_raw, int):
                raise ProtocolError(f"seed must be an integer, got {seed_raw!r}.")
            seed = seed_raw
        return_logprobs = bool(raw.get("return_logprobs", True))
        logprobs_mode = str(raw.get("logprobs_mode", ALLOWED_LOGPROBS_MODE)).strip()
        if logprobs_mode != ALLOWED_LOGPROBS_MODE:
            raise ProtocolError(
                f"logprobs_mode must be {ALLOWED_LOGPROBS_MODE!r} for exact sampler-trainer "
                f"logprob parity, got {logprobs_mode!r}.",
                facts={"logprobs_mode": logprobs_mode},
            )
        return cls(
            prompts=prompts,
            continue_from=continue_from,
            weights=weights,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=raw_top_k,
            n=n,
            stop_token_ids=stop_token_ids,
            seed=seed,
            return_logprobs=return_logprobs,
            logprobs_mode=logprobs_mode,
        )


def resolve_sample_prompts(request: SampleRequest) -> list[list[int]]:
    """Resolve exact token-ID prompts from ``prompts`` or multi-turn ``continue_from``."""
    if request.continue_from is not None:
        return [cont.resolve_prompt_tokens() for cont in request.continue_from]
    return [list(p) for p in request.prompts]


@dataclass(frozen=True)
class SampleCompletion:
    """Single completion with exact token IDs, continuation prefix hash, and processed logprobs."""

    prompt_token_ids: list[int]
    token_ids: list[int]
    full_token_ids: list[int]
    full_prefix_sha256: str
    logprobs: WireTensor | None
    finish_reason: str
    weights_version: str

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "prompt_token_ids": list(self.prompt_token_ids),
            "token_ids": list(self.token_ids),
            "full_token_ids": list(self.full_token_ids),
            "full_prefix_sha256": self.full_prefix_sha256,
            "finish_reason": self.finish_reason,
            "weights_version": self.weights_version,
        }
        if self.logprobs is not None:
            out["logprobs"] = self.logprobs.to_dict()
        return out

    @classmethod
    def from_tokens(
        cls,
        *,
        prompt_token_ids: Sequence[int],
        token_ids: Sequence[int],
        logprobs_values: Sequence[float] | None,
        finish_reason: str,
        weights_version: str,
    ) -> SampleCompletion:
        p_ids = [int(t) for t in prompt_token_ids]
        g_ids = [int(t) for t in token_ids]
        full = p_ids + g_ids
        lp_tensor = (
            encode_tensor([float(v) for v in logprobs_values], dtype="float32")
            if logprobs_values is not None
            else None
        )
        return cls(
            prompt_token_ids=p_ids,
            token_ids=g_ids,
            full_token_ids=full,
            full_prefix_sha256=hash_token_ids(full),
            logprobs=lp_tensor,
            finish_reason=str(finish_reason),
            weights_version=str(weights_version),
        )
