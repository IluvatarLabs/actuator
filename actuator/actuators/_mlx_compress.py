"""Apple Silicon MLX compression wrapper over all five ``mlx-lm 0.32.2`` tools.

**Zero heavy top-level imports.** Only the Python standard library and :mod:`actuator.errors`
are imported at module load time so callers on non-Mac hosts and zero-torch CLI paths stay
lightweight.

Wraps the exact upstream ``python -m mlx_lm <tool>`` entry points verified in ``mlx-lm 0.32.2``:

* ``convert`` — affine (2/3/4/5/6/8-bit + mixed-bit ``--quant-predicate`` presets) and
  microscaling (``mxfp4``, ``nvfp4``, ``mxfp8``) conversion.
* ``dynamic-quant`` — sensitivity-guided mixed-bit quantization targeting ``--target-bpw``.
* ``gptq`` — Hessian-aware 2/4/8-bit affine GPTQ quantization.
* ``dwq`` — Distilled Weight Quantization for affine ``q_bits < 8`` models, with a local
  offline dataset bridge and optional two-step ``--target-dir`` / ``--targets-only`` disk
  caching so teacher and student do not coexist during distillation.
* ``awq`` — Activation-aware Weight Quantization guarded to ``mlx-lm``'s 10 supported model
  types and online availability.

Each tool runs as ``python -m actuator.actuators._mlx_compress <tool> ...``, which is
``mlx_lm``'s own command line with MLX's buffer cache capped (:data:`_MLX_CACHE_LIMIT`).
"""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "MLX_AFFINE_BITS",
    "MLX_AWQ_MODEL_TYPES",
    "MLX_CALIBRATION_CACHE",
    "MLX_GPTQ_BITS",
    "MLX_METHODS",
    "MLX_MODES",
    "MLX_MODE_FIXED",
    "MLX_PREDICATES",
    "ResolvedMlxOptions",
    "affine_effective_bpw",
    "dynamic_quant_bpw_bounds",
    "is_mlx_stageable_qwen35_text",
    "measure_mlx_bpw",
    "run_mlx_compress",
    "stage_mlx_compatible_source",
    "validate_mlx_hybrid_interval",
    "validate_mlx_options",
    "write_dwq_dataset_dir",
]

MLX_METHODS: tuple[str, ...] = ("convert", "dynamic-quant", "gptq", "dwq", "awq")
MLX_MODES: tuple[str, ...] = ("affine", "mxfp4", "nvfp4", "mxfp8")
MLX_PREDICATES: tuple[str, ...] = ("mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6")
MLX_AFFINE_BITS: tuple[int, ...] = (2, 3, 4, 5, 6, 8)
_MLX_LM = "actuator.actuators._mlx_compress"
_MLX_CACHE_LIMIT = (
    1 << 30
)  # Cap MLX freed-buffer cache so dwq/dynamic_quant/gptq/awq do not blow RAM.
_MAX_SAFETENSORS_HEADER_BYTES = (
    100 * 1024 * 1024
)  # 100 MiB header cap (matches server/gguf_size.py).
MLX_GPTQ_BITS: tuple[int, ...] = (2, 4, 8)
MLX_MODE_FIXED: dict[str, tuple[int, int]] = {"mxfp4": (32, 4), "nvfp4": (16, 4), "mxfp8": (32, 8)}
MLX_AWQ_MODEL_TYPES: tuple[str, ...] = (
    "llama",
    "mistral",
    "ministral3",
    "mistral3",
    "llava",
    "qwen2",
    "qwen3",
    "gemma3_text",
    "gemma3",
    "deepseek_v2",
)
MLX_CALIBRATION_CACHE: Path = Path.home() / ".cache" / "mlx-lm" / "calibration_v5.txt"
_DWQ_DEFAULT_VALID_SAMPLES = 32
_DWQ_DEFAULT_BATCH_SIZE = 4
_DEFAULT_AFFINE_GROUP_SIZE = 64
_AFFINE_GROUP_OVERHEAD_BITS = 32.0  # fp16 scale (16 bits) + fp16 bias (16 bits) per group
_UNSET: Any = object()


def affine_effective_bpw(bits: int, group_size: int = _DEFAULT_AFFINE_GROUP_SIZE) -> float:
    """Effective bits per weight for MLX affine quantization including fp16 scale + bias overhead."""
    return float(bits) + _AFFINE_GROUP_OVERHEAD_BITS / float(group_size)


def dynamic_quant_bpw_bounds(group_size: int | None = None) -> tuple[float, float]:
    """Achievable ``(min_bpw, max_bpw)`` interval for MLX affine ``dynamic-quant``."""
    g = _DEFAULT_AFFINE_GROUP_SIZE if group_size is None else int(group_size)
    return affine_effective_bpw(MLX_AFFINE_BITS[0], g), affine_effective_bpw(MLX_AFFINE_BITS[-1], g)


def _select_dynamic_quant_bits(
    target_bpw: float, q_bits: int | None, q_group_size: int | None
) -> tuple[int, int]:
    """Validate ``target_bpw`` feasibility and return exact bracketing ``(low_bits, high_bits)``."""
    g = _DEFAULT_AFFINE_GROUP_SIZE if q_group_size is None else int(q_group_size)
    min_bpw, max_bpw = dynamic_quant_bpw_bounds(g)
    if target_bpw < min_bpw - 1e-9 or target_bpw > max_bpw + 1e-9:
        raise ActuatorRefusal(
            (
                f"--target-bpw {target_bpw} is outside the achievable range [{min_bpw:.2f}, "
                f"{max_bpw:.2f}] for MLX affine quantization at q_group_size={g} (each group "
                f"adds {_AFFINE_GROUP_OVERHEAD_BITS / g:.2f} bpw scale+bias overhead). Choose "
                f"a --target-bpw between {min_bpw:.2f} and {max_bpw:.2f}, or adjust "
                "--q-group-size. Nothing was exported."
            ),
            code="budget_infeasible",
            facts={
                "target_bpw": float(target_bpw),
                "min_bpw": min_bpw,
                "max_bpw": max_bpw,
                "q_group_size": g,
            },
        )
    if q_bits is not None:
        low_eff = affine_effective_bpw(q_bits, g)
        if low_eff > target_bpw + 1e-9:
            raise ActuatorRefusal(
                (
                    f"--q-bits {q_bits} with q_group_size={g} has minimum effective width "
                    f"{low_eff:.2f} bpw > --target-bpw {target_bpw}. Omit or lower --q-bits, "
                    "increase --q-group-size, or raise --target-bpw. Nothing was exported."
                ),
                code="compat_conflict",
                facts={
                    "q_bits": q_bits,
                    "q_group_size": g,
                    "effective_bpw": low_eff,
                    "target_bpw": float(target_bpw),
                },
            )
        higher = [b for b in MLX_AFFINE_BITS if b > q_bits]
        if not higher:
            raise ActuatorRefusal(
                (
                    f"--q-bits {q_bits} is already the maximum MLX affine width and cannot be "
                    f"mixed by dynamic-quant. Use --mlx-method convert --q-bits {q_bits} or "
                    "omit --q-bits. Nothing was exported."
                ),
                code="compat_conflict",
                facts={"q_bits": q_bits, "target_bpw": float(target_bpw)},
            )
        high_cands = [b for b in higher if affine_effective_bpw(b, g) >= target_bpw - 1e-9]
        return q_bits, (high_cands[0] if high_cands else higher[-1])
    low_cands = [b for b in MLX_AFFINE_BITS[:-1] if affine_effective_bpw(b, g) <= target_bpw + 1e-9]
    low_bits = low_cands[-1] if low_cands else MLX_AFFINE_BITS[0]
    high_cands = [
        b
        for b in MLX_AFFINE_BITS
        if b > low_bits and affine_effective_bpw(b, g) >= target_bpw - 1e-9
    ]
    return low_bits, (high_cands[0] if high_cands else MLX_AFFINE_BITS[-1])


def _read_safetensors_headers(directory: Path) -> tuple[int, dict[str, dict[str, Any]]]:
    total_bytes = 0
    headers = {}
    if not directory.is_dir():
        return 0, headers
    for st_file in sorted(directory.glob("*.safetensors")):
        try:
            with st_file.open("rb") as stream:
                raw_len = stream.read(8)
                if len(raw_len) != 8:
                    continue
                (header_len,) = struct.unpack("<Q", raw_len)
                if header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                    raise ActuatorRefusal(
                        (
                            f"Refusing safetensors file {st_file.name}: header length "
                            f"{header_len:,} bytes exceeds 100 MiB cap."
                        ),
                        code="refused",
                        facts={
                            "file": str(st_file),
                            "header_bytes": int(header_len),
                            "max_header_bytes": _MAX_SAFETENSORS_HEADER_BYTES,
                        },
                    )
                header = json.loads(stream.read(header_len).decode("utf-8"))
        except (OSError, ValueError, struct.error):
            continue
        if not isinstance(header, dict):
            continue
        for name, meta in header.items():
            if name == "__metadata__" or not isinstance(meta, dict):
                continue
            offsets = meta.get("data_offsets")
            if (
                isinstance(offsets, list)
                and len(offsets) == 2
                and all(isinstance(x, int) for x in offsets)
                and offsets[1] >= offsets[0]
            ):
                total_bytes += offsets[1] - offsets[0]
            headers[name] = meta
    return total_bytes, headers


def measure_mlx_bpw(
    out_dir: str | Path,
    *,
    original_model_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Compute actual measured BPW from saved MLX ``*.safetensors`` bytes and parameter count."""
    out_path = Path(out_dir)
    weight_bytes, out_headers = _read_safetensors_headers(out_path)
    if weight_bytes <= 0 or not out_headers:
        return None

    param_count = 0
    if original_model_dir is not None:
        _, orig_headers = _read_safetensors_headers(Path(original_model_dir))
        for meta in orig_headers.values():
            shape = meta.get("shape")
            if isinstance(shape, list) and all(isinstance(d, int) and d >= 0 for d in shape):
                param_count += math.prod(shape) if shape else 1

    if param_count <= 0:
        default_group = _DEFAULT_AFFINE_GROUP_SIZE
        qcfg: dict[str, Any] = {}
        cfg_file = out_path / "config.json"
        if cfg_file.is_file():
            try:
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                raw_q = cfg.get("quantization") or cfg.get("quantization_config") or {}
                if isinstance(raw_q, dict):
                    qcfg = raw_q
                    if isinstance(raw_q.get("group_size"), int) and raw_q["group_size"] > 0:
                        default_group = raw_q["group_size"]
            except (OSError, ValueError):
                pass
        for name, meta in out_headers.items():
            if name.endswith((".scales", ".biases")):
                continue
            base = name.removesuffix(".weight")
            scales_meta = out_headers.get(f"{base}.scales")
            if scales_meta is not None:
                s_shape = scales_meta.get("shape")
                if isinstance(s_shape, list) and all(
                    isinstance(d, int) and d >= 0 for d in s_shape
                ):
                    layer_cfg = qcfg.get(base)
                    layer_g = (
                        layer_cfg["group_size"]
                        if isinstance(layer_cfg, dict)
                        and isinstance(layer_cfg.get("group_size"), int)
                        and layer_cfg["group_size"] > 0
                        else default_group
                    )
                    param_count += (math.prod(s_shape) if s_shape else 1) * layer_g
                    continue
            shape = meta.get("shape")
            if isinstance(shape, list) and all(isinstance(d, int) and d >= 0 for d in shape):
                param_count += math.prod(shape) if shape else 1

    if param_count <= 0:
        return None
    return {
        "measured_bpw": round((weight_bytes * 8.0) / float(param_count), 4),
        "weight_bytes": weight_bytes,
        "param_count": param_count,
    }


@dataclass(frozen=True)
class ResolvedMlxOptions:
    """Validated and defaulted MLX compression options."""

    method: str
    q_bits: int | None
    q_mode: str
    q_group_size: int | None
    quant_predicate: str | None
    target_bpw: float | None


def validate_mlx_hybrid_interval(config: dict[str, Any]) -> tuple[bool, int | None]:
    """Strictly validate that a hybrid model's ``full_attention_interval`` and ``layer_types``
    match ``mlx-lm``'s fixed-interval placement rule ``(i + 1) % every == 0``.

    Returns ``(is_valid, every)``. ``every`` is ``None`` when ``full_attention_interval`` is
    malformed (anything other than ``None`` or a positive non-boolean ``int``); when ``None`` is
    supplied in ``config``, ``every`` defaults to ``4`` (``mlx-lm``'s default).
    """
    if not isinstance(config, dict):
        return False, None
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    raw_every = text.get("full_attention_interval")
    if raw_every is None:
        every = 4
    elif isinstance(raw_every, int) and not isinstance(raw_every, bool) and raw_every >= 1:
        every = raw_every
    else:
        return False, None

    layer_types = text.get("layer_types")
    if layer_types is None:
        return True, every
    if not isinstance(layer_types, list) or len(layer_types) == 0:
        return False, every
    raw_num_layers = text.get("num_hidden_layers")
    if (
        isinstance(raw_num_layers, int)
        and not isinstance(raw_num_layers, bool)
        and raw_num_layers > 0
        and len(layer_types) != raw_num_layers
    ):
        return False, every
    expected = [
        "linear_attention" if (i + 1) % every else "full_attention" for i in range(len(layer_types))
    ]
    return layer_types == expected, every


def is_mlx_stageable_qwen35_text(config: dict[str, Any]) -> bool:
    """Return ``True`` when ``config`` is a ``qwen3_5_text`` checkpoint whose layer layout
    matches ``mlx-lm``'s fixed ``full_attention_interval`` cadence.

    ``mlx-lm 0.32.2``'s ``mlx_lm.models.qwen3_5`` loads flat ``Qwen3_5ForCausalLM`` weights and
    config natively when ``model_type == "qwen3_5"``, placing full attention on layer indices
    where ``(i + 1) % full_attention_interval == 0``. Custom non-interval ``layer_types``
    layouts cannot be staged because ``mlx-lm`` ignores ``layer_types`` and would instantiate
    the wrong mixer at mismatched layers.
    """
    if not isinstance(config, dict) or config.get("model_type") != "qwen3_5_text":
        return False
    valid, _ = validate_mlx_hybrid_interval(config)
    return valid


@contextmanager
def stage_mlx_compatible_source(source: Path) -> Iterator[Path]:
    """Yield a temporary symlinked view of ``source`` with ``model_type: "qwen3_5"`` when
    ``source`` is a fixed-interval ``qwen3_5_text`` checkpoint; otherwise yield ``source``
    untouched.

    Every top-level entry except ``config.json`` is symlinked so weight files are never copied.
    """
    src = Path(source)
    cfg_path = src / "config.json"
    if not src.is_dir() or not cfg_path.is_file():
        yield src
        return
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        yield src
        return
    if not isinstance(cfg, dict) or not is_mlx_stageable_qwen35_text(cfg):
        yield src
        return
    staged_cfg = dict(cfg)
    staged_cfg["model_type"] = "qwen3_5"
    with tempfile.TemporaryDirectory(prefix="actuator-mlx-qwen35-") as tmp:
        staged_dir = Path(tmp)
        src_resolved = src.resolve()
        for entry in src_resolved.iterdir():
            if entry.name == "config.json":
                continue
            (staged_dir / entry.name).symlink_to(entry)
        (staged_dir / "config.json").write_text(
            json.dumps(staged_cfg, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        yield staged_dir


def _read_model_type(model_dir: Path) -> str | None:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return None
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    model_type = data.get("model_type")
    if isinstance(model_type, str) and model_type:
        return model_type
    text_cfg = data.get("text_config")
    if isinstance(text_cfg, dict):
        nested = text_cfg.get("model_type")
        if isinstance(nested, str) and nested:
            return nested
    return None


def _non_empty_texts(calibration_texts: Sequence[str] | None) -> list[str]:
    if calibration_texts is None:
        return []
    return [text for text in calibration_texts if isinstance(text, str) and text.strip()]


def _validate_mlx_fixed_mode(
    method: str, q_mode: str, q_bits: int | None, q_group_size: int | None
) -> ResolvedMlxOptions:
    fixed_group, fixed_bits = MLX_MODE_FIXED[q_mode]
    if method == "dwq":
        raise ActuatorRefusal(
            f"mlx-lm DWQ only tunes affine layers with q_bits < 8 and would be a no-op on "
            f"q_mode={q_mode!r}. Use --q-mode affine with --q-bits 2..6 for dwq, or use "
            f"--mlx-method convert for {q_mode}. Nothing was exported."
        )
    if method != "convert":
        raise ActuatorRefusal(
            f"--mlx-method {method} only supports q_mode='affine' in mlx-lm, not "
            f"q_mode={q_mode!r}. Use --mlx-method convert for {q_mode}. Nothing was exported."
        )
    if q_bits is not None and q_bits != fixed_bits:
        raise ActuatorRefusal(
            f"q_mode={q_mode!r} requires q_bits={fixed_bits} (and q_group_size={fixed_group}), "
            f"not q_bits={q_bits}. Omit --q-bits or set --q-bits {fixed_bits}. Nothing was exported."
        )
    if q_group_size is not None and q_group_size != fixed_group:
        raise ActuatorRefusal(
            f"q_mode={q_mode!r} requires q_group_size={fixed_group} (and q_bits={fixed_bits}), "
            f"not q_group_size={q_group_size}. Omit --q-group-size or set --q-group-size {fixed_group}. "
            f"Nothing was exported."
        )
    return ResolvedMlxOptions(
        method=method,
        q_bits=fixed_bits,
        q_mode=q_mode,
        q_group_size=fixed_group,
        quant_predicate=None,
        target_bpw=None,
    )


def _validate_mlx_affine_method(
    model_path: Path,
    method: str,
    q_mode: str,
    resolved_bits: int | None,
    resolved_group: int | None,
    *,
    quant_predicate: str | None,
    target_bpw: float | None,
    calibration_texts: Sequence[str] | None,
    offline: bool,
) -> ResolvedMlxOptions:
    if method == "convert":
        grp = (
            _DEFAULT_AFFINE_GROUP_SIZE
            if (quant_predicate is not None and resolved_group is None)
            else resolved_group
        )
        return ResolvedMlxOptions(
            method=method,
            q_bits=resolved_bits,
            q_mode=q_mode,
            q_group_size=grp,
            quant_predicate=quant_predicate,
            target_bpw=None,
        )
    if method == "dynamic-quant":
        if target_bpw is None:
            raise ActuatorRefusal(
                (
                    "--mlx-method dynamic-quant requires --target-bpw (for example, "
                    "--target-bpw 4.5). Nothing was exported."
                )
            )
        _select_dynamic_quant_bits(float(target_bpw), resolved_bits, resolved_group)
        if offline and not MLX_CALIBRATION_CACHE.is_file():
            raise ActuatorRefusal(
                (
                    "--mlx-method dynamic-quant downloads mlx-lm's calibration text on first "
                    f"run ({MLX_CALIBRATION_CACHE} is not cached) and cannot run offline. Use "
                    "--mlx-method convert or --mlx-method dwq with local calibration data "
                    "instead. Nothing was exported."
                ),
                code="offline_missing",
            )
        return ResolvedMlxOptions(
            method=method,
            q_bits=resolved_bits,
            q_mode=q_mode,
            q_group_size=resolved_group,
            quant_predicate=None,
            target_bpw=float(target_bpw),
        )
    effective_bits = 4 if resolved_bits is None else resolved_bits
    if method == "gptq":
        if effective_bits not in MLX_GPTQ_BITS:
            raise ActuatorRefusal(
                f"--mlx-method gptq in mlx-lm only supports q_bits in {{{', '.join(str(b) for b in MLX_GPTQ_BITS)}}}, not {effective_bits}. Choose --q-bits 2, 4, or 8. Nothing was exported."
            )
        if offline and not MLX_CALIBRATION_CACHE.is_file():
            raise ActuatorRefusal(
                (
                    "--mlx-method gptq downloads mlx-lm's calibration text on first run ("
                    f"{MLX_CALIBRATION_CACHE} is not cached) and cannot run offline. Use "
                    "--mlx-method convert or --mlx-method dwq with local calibration data "
                    "instead. Nothing was exported."
                ),
                code="offline_missing",
            )
        return ResolvedMlxOptions(
            method=method,
            q_bits=effective_bits,
            q_mode=q_mode,
            q_group_size=resolved_group or _DEFAULT_AFFINE_GROUP_SIZE,
            quant_predicate=None,
            target_bpw=None,
        )
    if method == "dwq":
        if effective_bits >= 8:
            raise ActuatorRefusal(
                (
                    "--mlx-method dwq only unfreezes affine layers with q_bits < 8 (got "
                    f"q_bits={effective_bits}). Choose q_bits in 2, 3, 4, 5, or 6, or use "
                    "--mlx-method convert for 8-bit MLX. Nothing was exported."
                )
            )
        texts = _non_empty_texts(calibration_texts)
        if calibration_texts is not None and len(texts) < 2:
            raise ActuatorRefusal(
                (
                    "--mlx-method dwq needs at least 2 non-empty calibration texts for its "
                    f"train and validation split, got {len(texts)}. Nothing was exported."
                )
            )
        if offline and not texts:
            raise ActuatorRefusal(
                (
                    "--mlx-method dwq defaults to downloading allenai/tulu-3-sft-mixture "
                    "from the Hub when no calibration texts are supplied, and cannot do that "
                    "offline. Supply --calibration-data FILE (or export a run with training "
                    "rows). Nothing was exported."
                ),
                code="offline_missing",
            )
        return ResolvedMlxOptions(
            method=method,
            q_bits=effective_bits,
            q_mode=q_mode,
            q_group_size=resolved_group or _DEFAULT_AFFINE_GROUP_SIZE,
            quant_predicate=quant_predicate,
            target_bpw=None,
        )
    if offline:
        raise ActuatorRefusal(
            (
                "--mlx-method awq fetches calibration text from an online gist and cannot "
                "run offline. Use --mlx-method convert or --mlx-method dwq with local "
                "calibration data instead. Nothing was exported."
            ),
            code="offline_missing",
        )
    model_type = _read_model_type(model_path)
    if model_type not in MLX_AWQ_MODEL_TYPES:
        found_desc = repr(model_type) if model_type is not None else "unknown (missing config.json)"
        raise ActuatorRefusal(
            (
                f"--mlx-method awq in mlx-lm does not support model_type {found_desc}. "
                f"Supported model types: {', '.join(MLX_AWQ_MODEL_TYPES)}. Use --mlx-method "
                "convert, gptq, or dwq instead. Nothing was exported."
            ),
            code="model_unsupported",
            facts={"model_type": model_type, "supported": list(MLX_AWQ_MODEL_TYPES)},
        )
    return ResolvedMlxOptions(
        method=method,
        q_bits=effective_bits,
        q_mode=q_mode,
        q_group_size=resolved_group or _DEFAULT_AFFINE_GROUP_SIZE,
        quant_predicate=None,
        target_bpw=None,
    )


def validate_mlx_options(
    model_dir: str | Path,
    *,
    method: str = "convert",
    q_bits: int | None = _UNSET,
    q_mode: str = "affine",
    q_group_size: int | None = None,
    quant_predicate: str | None = None,
    target_bpw: float | None = None,
    calibration_texts: Sequence[str] | None = None,
    offline: bool = False,
) -> ResolvedMlxOptions:
    """Validate ``mlx-lm 0.32.2`` compression options before launching any subprocess."""
    if q_bits is _UNSET:
        q_bits = None if method == "dynamic-quant" else 4
    if method not in MLX_METHODS:
        raise ActuatorRefusal(
            (
                f"Unknown MLX method {method!r}. Choose one of: {', '.join(MLX_METHODS)}. "
                "Nothing was exported."
            )
        )
    if q_mode not in MLX_MODES:
        raise ActuatorRefusal(
            (
                f"Unknown MLX quantization mode {q_mode!r}. Choose one of: "
                f"{', '.join(MLX_MODES)}. Nothing was exported."
            )
        )
    if method in ("gptq", "awq", "dynamic-quant") and _non_empty_texts(calibration_texts):
        raise ActuatorRefusal(
            (
                f"--mlx-method {method} uses mlx-lm's built-in calibration corpus and does "
                "not accept --calibration-data. Omit --calibration-data or use --mlx-method "
                "dwq for custom local calibration data. Nothing was exported."
            ),
            code="compat_conflict",
            facts={"mlx_method": method, "calibration_data": True},
        )
    if quant_predicate is not None:
        if quant_predicate not in MLX_PREDICATES:
            raise ActuatorRefusal(
                (
                    f"Unknown MLX quant predicate {quant_predicate!r}. Choose one of: "
                    f"{', '.join(MLX_PREDICATES)}. Nothing was exported."
                )
            )
        if q_mode != "affine":
            raise ActuatorRefusal(
                (
                    f"--quant-predicate {quant_predicate} only supports q_mode='affine' in "
                    f"mlx-lm, not q_mode={q_mode!r}. Set --q-mode affine or omit "
                    "--quant-predicate. Nothing was exported."
                )
            )
        if method not in ("convert", "dwq"):
            raise ActuatorRefusal(
                (
                    f"--quant-predicate {quant_predicate} cannot be combined with "
                    f"--mlx-method {method}; use convert or dwq instead. Nothing was exported."
                )
            )
    if q_mode in MLX_MODE_FIXED:
        return _validate_mlx_fixed_mode(method, q_mode, q_bits, q_group_size)
    if q_bits is not None and q_bits not in MLX_AFFINE_BITS:
        raise ActuatorRefusal(
            (
                f"Unsupported MLX affine bit depth q_bits={q_bits}. Choose one of: "
                f"{', '.join(str(b) for b in MLX_AFFINE_BITS)}. Nothing was exported."
            )
        )
    if q_group_size is not None and q_group_size <= 0:
        raise ActuatorRefusal(
            f"q_group_size must be a positive integer, got {q_group_size}. Nothing was exported."
        )
    return _validate_mlx_affine_method(
        Path(model_dir),
        method,
        q_mode,
        q_bits,
        q_group_size,
        quant_predicate=quant_predicate,
        target_bpw=target_bpw,
        calibration_texts=calibration_texts,
        offline=offline,
    )


def write_dwq_dataset_dir(
    calibration_texts: Sequence[str],
    dataset_dir: str | Path,
) -> tuple[Path, int, int, int]:
    """Write ``calibration_texts`` as a local JSONL dataset directory for ``mlx_lm dwq``.

    Returns ``(dataset_dir, num_train_samples, num_valid_samples, batch_size)`` so both the train
    and validation splits hold at least one full batch with zero overlap for any row count ``>= 2``.
    """
    texts = _non_empty_texts(calibration_texts)
    if len(texts) < 2:
        raise ActuatorRefusal(
            f"--mlx-method dwq needs at least 2 non-empty calibration texts, got {len(texts)}. "
            f"Nothing was exported."
        )
    out_dir = Path(dataset_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_file = out_dir / "train.jsonl"
    with open(train_file, "w", encoding="utf-8") as stream:
        stream.writelines(json.dumps({"text": text}, ensure_ascii=False) + "\n" for text in texts)

    total = len(texts)
    batch_size = min(_DWQ_DEFAULT_BATCH_SIZE, max(1, total // 2))
    valid_samples = min(_DWQ_DEFAULT_VALID_SAMPLES, max(batch_size, total // 5))
    if total - valid_samples < batch_size:
        valid_samples = batch_size
    train_samples = total - valid_samples
    return out_dir, train_samples, valid_samples, batch_size


def _convert_command(
    python: str,
    model_dir: Path,
    out: Path,
    *,
    q_bits: int | None,
    q_mode: str,
    q_group_size: int | None,
    quant_predicate: str | None,
) -> list[str]:
    cmd = [python, "-m", _MLX_LM, "convert", "--hf-path", str(model_dir), "--mlx-path", str(out)]
    if q_bits is not None or q_mode != "affine" or quant_predicate is not None:
        cmd.append("-q")
        if q_bits is not None:
            cmd += ["--q-bits", str(q_bits)]
        cmd += ["--q-mode", q_mode]
        if q_group_size is not None:
            cmd += ["--q-group-size", str(q_group_size)]
        if quant_predicate is not None:
            cmd += ["--quant-predicate", quant_predicate]
    return cmd


def _dynamic_quant_command(
    python: str,
    model_dir: Path,
    out: Path,
    *,
    target_bpw: float,
    q_bits: int | None,
    q_group_size: int | None,
    seed: int,
) -> list[str]:
    cmd = [
        python,
        "-m",
        _MLX_LM,
        "dynamic_quant",
        "--model",
        str(model_dir),
        "--mlx-path",
        str(out),
        "--target-bpw",
        str(target_bpw),
        "--seed",
        str(seed),
    ]
    low_bits, high_bits = _select_dynamic_quant_bits(target_bpw, q_bits, q_group_size)
    if low_bits != 4:
        cmd += ["--low-bits", str(low_bits)]
    if high_bits != 5:
        cmd += ["--high-bits", str(high_bits)]
    if q_group_size is not None:
        cmd += ["--low-group-size", str(q_group_size), "--high-group-size", str(q_group_size)]
    return cmd


def _quant_tool_command(
    python: str, tool: str, model_dir: Path, out: Path, *, q_bits: int, q_group_size: int, seed: int
) -> list[str]:
    return [
        python,
        "-m",
        _MLX_LM,
        tool,
        "--model",
        str(model_dir),
        "--mlx-path",
        str(out),
        "--bits",
        str(q_bits),
        "--group-size",
        str(q_group_size),
        "--seed",
        str(seed),
    ]


def _dwq_common_args(
    python: str,
    model_dir: Path,
    *,
    q_bits: int,
    q_group_size: int,
    seed: int,
    data_dir: Path | None,
    num_samples: int | None,
    valid_samples: int | None = None,
    batch_size: int | None = None,
) -> list[str]:
    cmd = [
        python,
        "-m",
        _MLX_LM,
        "dwq",
        "--model",
        str(model_dir),
        "--bits",
        str(q_bits),
        "--group-size",
        str(q_group_size),
        "--seed",
        str(seed),
    ]
    for flag, val in (
        ("--data-path", data_dir),
        ("--num-samples", num_samples),
        ("--valid-samples", valid_samples),
        ("--batch-size", batch_size),
    ):
        if val is not None:
            cmd += [flag, str(val)]
    return cmd


def _invoke(cmd: list[str], *, label: str, cwd: Path | None, runner: Callable[..., Any]) -> None:
    kwargs: dict[str, Any] = {"check": False, **({"cwd": str(cwd)} if cwd is not None else {})}
    done = runner(cmd, **kwargs)
    if done.returncode != 0:
        raise ActuatorRefusal(
            f"mlx_lm {label} exited {done.returncode} (its output is above). Nothing was exported."
        )


_RUN_MLX_OPTS = frozenset(
    {
        "quant_predicate",
        "target_bpw",
        "dwq_cache_targets",
        "calibration_texts",
        "offline",
        "seed",
        "python",
        "runner",
        "result_metadata",
    }
)


def run_mlx_compress(
    model_dir: str | Path,
    out: str | Path,
    *,
    method: str = "convert",
    q_bits: int | None = _UNSET,
    q_mode: str = "affine",
    q_group_size: int | None = None,
    **options: Any,
) -> Path:
    """Validate options and execute the requested ``mlx-lm 0.32.2`` compression tool."""
    bad = sorted(set(options) - _RUN_MLX_OPTS)
    if bad:
        raise TypeError(f"run_mlx_compress() got unexpected keyword argument(s): {', '.join(bad)}")
    dwq_cache_targets = bool(options.get("dwq_cache_targets", True))
    calibration_texts = options.get("calibration_texts")
    seed = int(options.get("seed", 123))
    py = str(options["python"]) if options.get("python") is not None else sys.executable
    exec_fn = options.get("runner") or subprocess.run
    result_metadata = options.get("result_metadata")
    resolved = validate_mlx_options(
        model_dir,
        method=method,
        q_bits=q_bits,
        q_mode=q_mode,
        q_group_size=q_group_size,
        quant_predicate=options.get("quant_predicate"),
        target_bpw=options.get("target_bpw"),
        calibration_texts=calibration_texts,
        offline=bool(options.get("offline", False)),
    )
    model_path = Path(model_dir).expanduser().resolve()
    out_path = Path(out).expanduser().resolve()

    with stage_mlx_compatible_source(model_path) as staged_source:
        if resolved.method == "convert":
            cmd = _convert_command(
                py,
                staged_source,
                out_path,
                q_bits=resolved.q_bits,
                q_mode=resolved.q_mode,
                q_group_size=resolved.q_group_size,
                quant_predicate=resolved.quant_predicate,
            )
            _invoke(cmd, label="convert", cwd=None, runner=exec_fn)
            return out_path
        if resolved.method == "dynamic-quant":
            assert resolved.target_bpw is not None
            with tempfile.TemporaryDirectory(prefix="actuator-mlx-dynq-") as work:
                cmd = _dynamic_quant_command(
                    py,
                    staged_source,
                    out_path,
                    target_bpw=resolved.target_bpw,
                    q_bits=resolved.q_bits,
                    q_group_size=resolved.q_group_size,
                    seed=seed,
                )
                _invoke(cmd, label="dynamic_quant", cwd=Path(work), runner=exec_fn)
            bpw_info = measure_mlx_bpw(out_path, original_model_dir=model_path)
            if bpw_info is not None and result_metadata is not None:
                result_metadata.update(bpw_info)
                result_metadata["target_bpw"] = resolved.target_bpw
            return out_path
        if resolved.method in ("gptq", "awq"):
            assert resolved.q_bits is not None and resolved.q_group_size is not None
            cmd = _quant_tool_command(
                py,
                resolved.method,
                staged_source,
                out_path,
                q_bits=resolved.q_bits,
                q_group_size=resolved.q_group_size,
                seed=seed,
            )
            _invoke(cmd, label=resolved.method, cwd=None, runner=exec_fn)
            return out_path

        assert resolved.q_bits is not None and resolved.q_group_size is not None
        with tempfile.TemporaryDirectory(prefix="actuator-mlx-dwq-") as work:
            work_path = Path(work)
            data_dir, num_samples, valid_samples, batch_size = (
                write_dwq_dataset_dir(calibration_texts, work_path / "dwq-data")
                if calibration_texts is not None
                else (None, None, None, None)
            )
            student_dir: Path | None = None
            if resolved.quant_predicate is not None or dwq_cache_targets:
                student_dir = work_path / "student"
                _invoke(
                    _convert_command(
                        py,
                        staged_source,
                        student_dir,
                        q_bits=resolved.q_bits,
                        q_mode="affine",
                        q_group_size=resolved.q_group_size,
                        quant_predicate=resolved.quant_predicate,
                    ),
                    label="convert",
                    cwd=None,
                    runner=exec_fn,
                )
            base_dwq = _dwq_common_args(
                py,
                staged_source,
                q_bits=resolved.q_bits,
                q_group_size=resolved.q_group_size,
                seed=seed,
                data_dir=data_dir,
                num_samples=num_samples,
                valid_samples=valid_samples,
                batch_size=batch_size,
            )
            q_flag = ["--quantized-model", str(student_dir)] if student_dir is not None else []
            if dwq_cache_targets:
                target_dir = work_path / "targets"
                _invoke(
                    [*base_dwq, "--target-dir", str(target_dir), "--targets-only"],
                    label="dwq --targets-only",
                    cwd=None,
                    runner=exec_fn,
                )
                _invoke(
                    [
                        *base_dwq,
                        "--target-dir",
                        str(target_dir),
                        "--mlx-path",
                        str(out_path),
                        *q_flag,
                    ],
                    label="dwq",
                    cwd=None,
                    runner=exec_fn,
                )
            else:
                _invoke(
                    [*base_dwq, "--mlx-path", str(out_path), *q_flag],
                    label="dwq",
                    cwd=None,
                    runner=exec_fn,
                )
    return out_path


def _extract_valid_samples(argv: list[str]) -> tuple[list[str], int | None]:
    cleaned: list[str] = []
    valid_samples: int | None = None
    idx = 0
    while idx < len(argv):
        if argv[idx] == "--valid-samples" and idx + 1 < len(argv):
            valid_samples = int(argv[idx + 1])
            idx += 2
            continue
        cleaned.append(argv[idx])
        idx += 1
    return cleaned, valid_samples


def _mlx_lm_main(argv: list[str]) -> None:
    """``mlx_lm``'s command line (``argv`` is its tool and the tool's arguments) with MLX's
    buffer cache capped at :data:`_MLX_CACHE_LIMIT` and optional DWQ ``--valid-samples`` bound."""
    import functools

    import mlx.core as mx
    from mlx_lm import cli

    cleaned_argv, valid_samples = _extract_valid_samples(list(argv))
    if valid_samples is not None and cleaned_argv and cleaned_argv[0] == "dwq":
        from mlx_lm.quant import dwq as dwq_mod

        dwq_mod.load_data = functools.partial(dwq_mod.load_data, num_valid_samples=valid_samples)
    mx.set_cache_limit(_MLX_CACHE_LIMIT)
    sys.argv = ["mlx_lm", *cleaned_argv]
    cli.main()


if __name__ == "__main__":
    _mlx_lm_main(sys.argv[1:])
