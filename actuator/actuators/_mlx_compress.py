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
"""All five compression tools exposed by ``mlx-lm 0.32.2``."""

MLX_MODES: tuple[str, ...] = ("affine", "mxfp4", "nvfp4", "mxfp8")
"""Quantization modes accepted by ``mlx_lm convert --q-mode``."""

MLX_PREDICATES: tuple[str, ...] = ("mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6")
"""Mixed-bit quantization recipes accepted by ``mlx_lm convert --quant-predicate``."""

MLX_AFFINE_BITS: tuple[int, ...] = (2, 3, 4, 5, 6, 8)
"""Supported bit depths for ``affine`` quantization."""

_MLX_LM = "actuator.actuators._mlx_compress"
"""The module each ``mlx-lm`` tool runs through (``python -m``): see :func:`_mlx_lm_main`."""

_MLX_CACHE_LIMIT = 1 << 30
"""Bytes of freed buffers MLX keeps for reuse while an ``mlx-lm`` tool runs. MLX's default
keeps them up to its memory limit (45.6 GiB on a 48 GB Mac), and ``mlx-lm``'s ``dwq``,
``dynamic_quant``, ``gptq`` and ``awq`` never clear it (its generate, evaluate and training
loops do), so every batch of a new length adds its buffers. On Qwen3-0.6B on a 48 GB Mac,
``dwq``'s teacher pass went past 24 GB in four seconds by default and peaked at 10 GiB capped,
done in 14 s; the other three tools also ran faster and in less memory capped."""

MLX_GPTQ_BITS: tuple[int, ...] = (2, 4, 8)
"""Supported bit depths asserted by ``mlx_lm/quant/gptq.py``."""

MLX_MODE_FIXED: dict[str, tuple[int, int]] = {
    "mxfp4": (32, 4),
    "nvfp4": (16, 4),
    "mxfp8": (32, 8),
}
"""Fixed ``(q_group_size, q_bits)`` pairs for non-affine ``mlx-lm`` quantization modes."""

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
"""Exact keys of ``AWQ_MODEL_CONFIGS`` in ``mlx_lm/quant/awq.py`` (``mlx-lm 0.32.2``)."""

MLX_CALIBRATION_CACHE: Path = Path.home() / ".cache" / "mlx-lm" / "calibration_v5.txt"
"""Default calibration cache file fetched by ``mlx_lm/quant/utils.py`` (``load_data``)."""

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
    return (
        affine_effective_bpw(MLX_AFFINE_BITS[0], g),
        affine_effective_bpw(MLX_AFFINE_BITS[-1], g),
    )


def _select_dynamic_quant_bits(
    target_bpw: float,
    q_bits: int | None,
    q_group_size: int | None,
) -> tuple[int, int]:
    """Validate ``target_bpw`` feasibility and return exact bracketing ``(low_bits, high_bits)``."""
    g = _DEFAULT_AFFINE_GROUP_SIZE if q_group_size is None else int(q_group_size)
    min_bpw, max_bpw = dynamic_quant_bpw_bounds(g)
    if target_bpw < min_bpw - 1e-9 or target_bpw > max_bpw + 1e-9:
        raise ActuatorRefusal(
            f"--target-bpw {target_bpw} is outside the achievable range [{min_bpw:.2f}, {max_bpw:.2f}] "
            f"for MLX affine quantization at q_group_size={g} (each group stores a 16-bit scale and "
            f"16-bit bias, adding {_AFFINE_GROUP_OVERHEAD_BITS / g:.2f} bpw overhead). Choose a "
            f"--target-bpw between {min_bpw:.2f} and {max_bpw:.2f}, or adjust --q-group-size. "
            f"Nothing was exported.",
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
                f"--q-bits {q_bits} with q_group_size={g} has a minimum effective width of "
                f"{low_eff:.2f} bpw, which exceeds --target-bpw {target_bpw}. Omit --q-bits, "
                f"lower --q-bits, increase --q-group-size, or raise --target-bpw. Nothing was exported.",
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
                f"--q-bits {q_bits} is already the maximum MLX affine width and cannot be mixed "
                f"by dynamic-quant. Use --mlx-method convert --q-bits {q_bits} or omit --q-bits. "
                f"Nothing was exported.",
                code="compat_conflict",
                facts={"q_bits": q_bits, "target_bpw": float(target_bpw)},
            )
        high_candidates = [
            b for b in higher if affine_effective_bpw(b, g) >= target_bpw - 1e-9
        ]
        return q_bits, (high_candidates[0] if high_candidates else higher[-1])

    low_candidates = [
        b for b in MLX_AFFINE_BITS[:-1] if affine_effective_bpw(b, g) <= target_bpw + 1e-9
    ]
    low_bits = low_candidates[-1] if low_candidates else MLX_AFFINE_BITS[0]
    high_candidates = [
        b
        for b in MLX_AFFINE_BITS
        if b > low_bits and affine_effective_bpw(b, g) >= target_bpw - 1e-9
    ]
    high_bits = high_candidates[0] if high_candidates else MLX_AFFINE_BITS[-1]
    return low_bits, high_bits


def _read_safetensors_headers(directory: Path) -> tuple[int, dict[str, dict[str, Any]]]:
    total_bytes = 0
    headers: dict[str, dict[str, Any]] = {}
    if not directory.is_dir():
        return 0, headers
    for st_file in sorted(directory.glob("*.safetensors")):
        try:
            with st_file.open("rb") as stream:
                raw_len = stream.read(8)
                if len(raw_len) != 8:
                    continue
                (header_len,) = struct.unpack("<Q", raw_len)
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
                if isinstance(s_shape, list) and all(isinstance(d, int) and d >= 0 for d in s_shape):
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
        "linear_attention" if (i + 1) % every else "full_attention"
        for i in range(len(layer_types))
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
    """Validate ``mlx-lm 0.32.2`` compression options before launching any subprocess.

    Raises :class:`ActuatorRefusal` with a plain-English reason on any unsupported combination,
    and returns :class:`ResolvedMlxOptions` with mode-specific defaults filled in.
    """
    if q_bits is _UNSET:
        q_bits = None if method == "dynamic-quant" else 4
    model_path = Path(model_dir)
    if method not in MLX_METHODS:
        raise ActuatorRefusal(
            f"Unknown MLX method {method!r}. Choose one of: {', '.join(MLX_METHODS)}. "
            f"Nothing was exported."
        )
    if q_mode not in MLX_MODES:
        raise ActuatorRefusal(
            f"Unknown MLX quantization mode {q_mode!r}. Choose one of: {', '.join(MLX_MODES)}. "
            f"Nothing was exported."
        )

    if method in ("gptq", "awq", "dynamic-quant") and _non_empty_texts(calibration_texts):
        raise ActuatorRefusal(
            f"--mlx-method {method} uses mlx-lm's built-in calibration corpus and does not "
            f"accept --calibration-data. Omit --calibration-data or use --mlx-method dwq for "
            f"custom local calibration data. Nothing was exported.",
            code="compat_conflict",
            facts={"mlx_method": method, "calibration_data": True},
        )

    if quant_predicate is not None:
        if quant_predicate not in MLX_PREDICATES:
            raise ActuatorRefusal(
                f"Unknown MLX quant predicate {quant_predicate!r}. Choose one of: "
                f"{', '.join(MLX_PREDICATES)}. Nothing was exported."
            )
        if q_mode != "affine":
            raise ActuatorRefusal(
                f"--quant-predicate {quant_predicate} only supports q_mode='affine' in mlx-lm, "
                f"not q_mode={q_mode!r}. Set --q-mode affine or omit --quant-predicate. "
                f"Nothing was exported."
            )
        if method not in ("convert", "dwq"):
            raise ActuatorRefusal(
                f"--quant-predicate {quant_predicate} cannot be combined with --mlx-method "
                f"{method}; use convert or dwq instead. Nothing was exported."
            )

    if q_mode in MLX_MODE_FIXED:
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
                f"not q_bits={q_bits}. Omit --q-bits or set --q-bits {fixed_bits}. "
                f"Nothing was exported."
            )
        if q_group_size is not None and q_group_size != fixed_group:
            raise ActuatorRefusal(
                f"q_mode={q_mode!r} requires q_group_size={fixed_group} (and q_bits={fixed_bits}), "
                f"not q_group_size={q_group_size}. Omit --q-group-size or set "
                f"--q-group-size {fixed_group}. Nothing was exported."
            )
        return ResolvedMlxOptions(
            method=method,
            q_bits=fixed_bits,
            q_mode=q_mode,
            q_group_size=fixed_group,
            quant_predicate=None,
            target_bpw=None,
        )

    # Affine mode checks.
    if q_bits is not None and q_bits not in MLX_AFFINE_BITS:
        allowed_bits = ", ".join(str(b) for b in MLX_AFFINE_BITS)
        raise ActuatorRefusal(
            f"Unsupported MLX affine bit depth q_bits={q_bits}. Choose one of: {allowed_bits}. "
            f"Nothing was exported."
        )
    if q_group_size is not None and q_group_size <= 0:
        raise ActuatorRefusal(
            f"q_group_size must be a positive integer, got {q_group_size}. Nothing was exported."
        )

    resolved_bits = q_bits
    resolved_group = q_group_size

    if method == "convert":
        if quant_predicate is not None and resolved_group is None:
            resolved_group = _DEFAULT_AFFINE_GROUP_SIZE
        return ResolvedMlxOptions(
            method=method,
            q_bits=resolved_bits,
            q_mode=q_mode,
            q_group_size=resolved_group,
            quant_predicate=quant_predicate,
            target_bpw=None,
        )

    if method == "dynamic-quant":
        if target_bpw is None:
            raise ActuatorRefusal(
                "--mlx-method dynamic-quant requires --target-bpw (for example, --target-bpw 4.5). "
                "Nothing was exported."
            )
        _select_dynamic_quant_bits(float(target_bpw), resolved_bits, resolved_group)
        if offline and not MLX_CALIBRATION_CACHE.is_file():
            raise ActuatorRefusal(
                f"--mlx-method dynamic-quant downloads mlx-lm's calibration text on first run "
                f"({MLX_CALIBRATION_CACHE} is not cached) and cannot run offline. Use "
                f"--mlx-method convert or --mlx-method dwq with local calibration data instead. "
                f"Nothing was exported.",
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

    if method == "gptq":
        effective_bits = 4 if resolved_bits is None else resolved_bits
        if effective_bits not in MLX_GPTQ_BITS:
            allowed = ", ".join(str(b) for b in MLX_GPTQ_BITS)
            raise ActuatorRefusal(
                f"--mlx-method gptq in mlx-lm only supports q_bits in {{{allowed}}}, not "
                f"{effective_bits}. Choose --q-bits 2, 4, or 8. Nothing was exported."
            )
        if offline and not MLX_CALIBRATION_CACHE.is_file():
            raise ActuatorRefusal(
                f"--mlx-method gptq downloads mlx-lm's calibration text on first run "
                f"({MLX_CALIBRATION_CACHE} is not cached) and cannot run offline. Use "
                f"--mlx-method convert or --mlx-method dwq with local calibration data instead. "
                f"Nothing was exported.",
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
        effective_bits = 4 if resolved_bits is None else resolved_bits
        if effective_bits >= 8:
            raise ActuatorRefusal(
                f"--mlx-method dwq only unfreezes affine layers with q_bits < 8 "
                f"(got q_bits={effective_bits}). Choose q_bits in 2, 3, 4, 5, or 6, or use "
                f"--mlx-method convert for 8-bit MLX. Nothing was exported."
            )
        texts = _non_empty_texts(calibration_texts)
        if calibration_texts is not None and len(texts) < 2:
            raise ActuatorRefusal(
                f"--mlx-method dwq needs at least 2 non-empty calibration texts for its train and "
                f"validation split, got {len(texts)}. Nothing was exported."
            )
        if offline and not texts:
            raise ActuatorRefusal(
                "--mlx-method dwq defaults to downloading allenai/tulu-3-sft-mixture from the "
                "Hub when no calibration texts are supplied, and cannot do that offline. Supply "
                "--calibration-data FILE (or export a run with training rows). Nothing was "
                "exported.",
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

    # method == "awq"
    if offline:
        raise ActuatorRefusal(
            "--mlx-method awq fetches calibration text from an online gist and cannot run "
            "offline. Use --mlx-method convert or --mlx-method dwq with local calibration data "
            "instead. Nothing was exported.",
            code="offline_missing",
        )
    model_type = _read_model_type(model_path)
    if model_type not in MLX_AWQ_MODEL_TYPES:
        supported = ", ".join(MLX_AWQ_MODEL_TYPES)
        found_desc = repr(model_type) if model_type is not None else "unknown (missing config.json)"
        raise ActuatorRefusal(
            f"--mlx-method awq in mlx-lm does not support model_type {found_desc}. "
            f"Supported model types: {supported}. Use --mlx-method convert, gptq, or dwq "
            f"instead. Nothing was exported.",
            code="model_unsupported",
            facts={"model_type": model_type, "supported": list(MLX_AWQ_MODEL_TYPES)},
        )
    effective_bits = 4 if resolved_bits is None else resolved_bits
    return ResolvedMlxOptions(
        method=method,
        q_bits=effective_bits,
        q_mode=q_mode,
        q_group_size=resolved_group or _DEFAULT_AFFINE_GROUP_SIZE,
        quant_predicate=None,
        target_bpw=None,
    )


def write_dwq_dataset_dir(
    calibration_texts: Sequence[str],
    dataset_dir: str | Path,
) -> tuple[Path, int, int]:
    """Write ``calibration_texts`` as a local Hugging Face JSONL dataset directory for ``mlx_lm dwq``.

    ``mlx_lm/quant/dwq.py`` (``load_data``) passes ``--data-path`` to ``datasets.load_dataset(path,
    split='train')`` and reserves up to 32 trailing rows for validation. Returning
    ``(dataset_dir, num_train_samples, batch_size)`` guarantees both the training split and the
    validation split contain at least one full batch so ``dwq`` works offline on any local row
    count ``>= 2``.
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
    return out_dir, train_samples, batch_size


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
    cmd = [
        python,
        "-m",
        _MLX_LM,
        "convert",
        "--hf-path",
        str(model_dir),
        "--mlx-path",
        str(out),
    ]
    quantize = q_bits is not None or q_mode != "affine" or quant_predicate is not None
    if quantize:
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
        cmd += [
            "--low-group-size",
            str(q_group_size),
            "--high-group-size",
            str(q_group_size),
        ]
    return cmd


def _gptq_command(
    python: str,
    model_dir: Path,
    out: Path,
    *,
    q_bits: int,
    q_group_size: int,
    seed: int,
) -> list[str]:
    return [
        python,
        "-m",
        _MLX_LM,
        "gptq",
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


def _awq_command(
    python: str,
    model_dir: Path,
    out: Path,
    *,
    q_bits: int,
    q_group_size: int,
    seed: int,
) -> list[str]:
    return [
        python,
        "-m",
        _MLX_LM,
        "awq",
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
    batch_size: int | None,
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
    if data_dir is not None:
        cmd += ["--data-path", str(data_dir)]
    if num_samples is not None:
        cmd += ["--num-samples", str(num_samples)]
    if batch_size is not None:
        cmd += ["--batch-size", str(batch_size)]
    return cmd


def _invoke(
    cmd: list[str],
    *,
    label: str,
    cwd: Path | None,
    runner: Callable[..., Any],
) -> None:
    kwargs: dict[str, Any] = {"check": False}
    if cwd is not None:
        kwargs["cwd"] = str(cwd)
    done = runner(cmd, **kwargs)
    if done.returncode != 0:
        raise ActuatorRefusal(
            f"mlx_lm {label} exited {done.returncode} (its output is above). Nothing was exported."
        )


def run_mlx_compress(
    model_dir: str | Path,
    out: str | Path,
    *,
    method: str = "convert",
    q_bits: int | None = _UNSET,
    q_mode: str = "affine",
    q_group_size: int | None = None,
    quant_predicate: str | None = None,
    target_bpw: float | None = None,
    dwq_cache_targets: bool = True,
    calibration_texts: Sequence[str] | None = None,
    offline: bool = False,
    seed: int = 123,
    python: str | Path | None = None,
    runner: Callable[..., Any] | None = None,
    result_metadata: dict[str, Any] | None = None,
) -> Path:
    """Validate options and execute the requested ``mlx-lm 0.32.2`` compression tool.

    Returns the output ``Path`` on success, or raises :class:`ActuatorRefusal` if pre-flight
    validation or the ``mlx-lm`` subprocess fails. When ``result_metadata`` is supplied for
    ``dynamic-quant``, records the actual measured BPW from the saved weight safetensors.
    """
    resolved = validate_mlx_options(
        model_dir,
        method=method,
        q_bits=q_bits,
        q_mode=q_mode,
        q_group_size=q_group_size,
        quant_predicate=quant_predicate,
        target_bpw=target_bpw,
        calibration_texts=calibration_texts,
        offline=offline,
    )
    model_path = Path(model_dir).expanduser().resolve()
    out_path = Path(out).expanduser().resolve()
    py = str(python) if python is not None else sys.executable
    exec_fn = subprocess.run if runner is None else runner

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

        if resolved.method == "gptq":
            assert resolved.q_bits is not None and resolved.q_group_size is not None
            cmd = _gptq_command(
                py,
                staged_source,
                out_path,
                q_bits=resolved.q_bits,
                q_group_size=resolved.q_group_size,
                seed=seed,
            )
            _invoke(cmd, label="gptq", cwd=None, runner=exec_fn)
            return out_path

        if resolved.method == "awq":
            assert resolved.q_bits is not None and resolved.q_group_size is not None
            cmd = _awq_command(
                py,
                staged_source,
                out_path,
                q_bits=resolved.q_bits,
                q_group_size=resolved.q_group_size,
                seed=seed,
            )
            _invoke(cmd, label="awq", cwd=None, runner=exec_fn)
            return out_path

        # method == "dwq"
        assert resolved.q_bits is not None and resolved.q_group_size is not None
        with tempfile.TemporaryDirectory(prefix="actuator-mlx-dwq-") as work:
            work_path = Path(work)
            data_dir: Path | None = None
            num_samples: int | None = None
            batch_size: int | None = None
            if calibration_texts is not None:
                data_dir, num_samples, batch_size = write_dwq_dataset_dir(
                    calibration_texts, work_path / "dwq-data"
                )

            student_dir: Path | None = None
            if resolved.quant_predicate is not None or dwq_cache_targets:
                # Always pre-quantize the initial student in a separate subprocess when caching
                # teacher targets so the distillation pass passes --quantized-model alongside
                # --target-dir and never reloads the 16-bit teacher with the student.
                student_dir = work_path / "student"
                prep_cmd = _convert_command(
                    py,
                    staged_source,
                    student_dir,
                    q_bits=resolved.q_bits,
                    q_mode="affine",
                    q_group_size=resolved.q_group_size,
                    quant_predicate=resolved.quant_predicate,
                )
                _invoke(prep_cmd, label="convert", cwd=None, runner=exec_fn)

            base_dwq = _dwq_common_args(
                py,
                staged_source,
                q_bits=resolved.q_bits,
                q_group_size=resolved.q_group_size,
                seed=seed,
                data_dir=data_dir,
                num_samples=num_samples,
                batch_size=batch_size,
            )

            if dwq_cache_targets:
                target_dir = work_path / "targets"
                # Step 1: compute top-1024 teacher logits to disk and exit, freeing teacher RAM.
                targets_cmd = base_dwq + ["--target-dir", str(target_dir), "--targets-only"]
                _invoke(targets_cmd, label="dwq --targets-only", cwd=None, runner=exec_fn)

                # Step 2: distill the student using the disk-cached teacher targets.
                student_cmd = base_dwq + [
                    "--target-dir",
                    str(target_dir),
                    "--mlx-path",
                    str(out_path),
                ]
                if student_dir is not None:
                    student_cmd += ["--quantized-model", str(student_dir)]
                _invoke(student_cmd, label="dwq", cwd=None, runner=exec_fn)
            else:
                direct_cmd = base_dwq + ["--mlx-path", str(out_path)]
                if student_dir is not None:
                    direct_cmd += ["--quantized-model", str(student_dir)]
                _invoke(direct_cmd, label="dwq", cwd=None, runner=exec_fn)

    return out_path


def _mlx_lm_main(argv: list[str]) -> None:
    """``mlx_lm``'s command line (``argv`` is its tool and the tool's arguments) with MLX's
    buffer cache capped at :data:`_MLX_CACHE_LIMIT`."""
    import mlx.core as mx
    from mlx_lm import cli

    mx.set_cache_limit(_MLX_CACHE_LIMIT)
    sys.argv = ["mlx_lm", *argv]
    cli.main()


if __name__ == "__main__":
    _mlx_lm_main(sys.argv[1:])
