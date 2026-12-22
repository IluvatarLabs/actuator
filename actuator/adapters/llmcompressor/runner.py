"""The program ``actuator export --vllm`` and ``actuator compress`` run in llm-compressor's
own environment.

``llm-compressor>=0.15,<0.16`` (with ``compressed-tensors 0.20.1`` and ``auto-round``) lives in
its own environment beside the GGUF toolchain (``--with-llmcompressor``), and
:mod:`actuator.actuators.quantize` runs this file by path in a subprocess with that
environment's Python. Only the execution helpers invoked by :func:`main` import
``llmcompressor``, ``compressed_tensors``, or ``transformers``.

Supported actions (``--action``):

* ``quantize`` (default): runs ``llmcompressor.oneshot`` with an upstream-verified modifier
  chain — optional pre-transform (``spinquant``, ``smoothquant``, ``awq``, or ``quip``)
  followed by a quantizer (``rtn`` -> ``QuantizationModifier``, ``gptq`` -> ``GPTQModifier``,
  or ``autoround`` -> ``AutoRoundModifier``), optional FP8 KV-cache quantization
  (``--kv-quant fp8``), and automatic MoE router/gate protection in ``ignore``.
* ``rotate``: applies offline SpinQuant rotations (``r1``, ``r2``) directly to a 16-bit
  Hugging Face checkpoint via ``SpinQuantConverter`` and ``convert_checkpoint``, ensuring no
  stale ``quantization_config`` remains in ``config.json``.
* ``prune``: applies one-shot MoE expert pruning via ``REAPPruningModifier`` with
  ``--keep-ratio`` and calibration rows, emitting a smaller standard 16-bit MoE checkpoint.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "MAX_LENGTH",
    "QUIP_BLOCK_SIZE",
    "REFUSED",
    "SMOOTHQUANT_SCHEMES",
    "VALID_ACTIONS",
    "VALID_ALGORITHMS",
    "VALID_COMBOS",
    "VALID_KV_QUANTS",
    "VALID_PRE_TRANSFORMS",
    "build_ignore_list",
    "build_quantize_recipe",
    "check_kv_quant_support",
    "command",
    "main",
    "quip_block_refusal",
    "select_spinquant_block_size",
    "strip_quantization_config",
    "validate_quantize_options",
]

REFUSED = 2
"""The exit code for a request the user can fix, its reason on stderr: the CLI's refusal code."""

MAX_LENGTH = 2048
"""Maximum token length for each calibration row."""

VALID_ACTIONS = ("quantize", "rotate", "prune")
VALID_PRE_TRANSFORMS = ("none", "spinquant", "smoothquant", "awq", "quip")
VALID_ALGORITHMS = ("rtn", "gptq", "autoround")
VALID_KV_QUANTS = ("none", "fp8")

VALID_COMBOS: frozenset[tuple[str, str]] = frozenset(
    {
        ("none", "rtn"),
        ("none", "gptq"),
        ("none", "autoround"),
        ("spinquant", "rtn"),
        ("smoothquant", "rtn"),
        ("awq", "rtn"),
        ("awq", "gptq"),
        ("quip", "gptq"),
    }
)
"""Upstream-verified ``(pre_transform, algorithm)`` pairs supported in llm-compressor 0.15."""

SMOOTHQUANT_SCHEMES: frozenset[str] = frozenset(
    {
        "W8A8",
        "INT" + "8",
        "FP8",
        "FP8_DYNAMIC",
        "FP8_BLOCK",
        "MXFP8",
    }
)
"""Preset schemes eligible for ``smoothquant`` activation-outlier smoothing."""

QUIP_BLOCK_SIZE = 128
"""QuIP's rotation block when ``--block-size`` is not given: llm-compressor 0.15.0's own QuIP
example (``examples/transform/quip_example.py``: deterministic ``hadamard``,
``transform_block_size=128``). Without a block, QuIPModifier rotates each layer's whole input
with a random Hadamard matrix kept in float64 in the checkpoint: Qwen3-0.6B W4A16 wrote 4.0 GiB
of rotations beside 0.5 GiB of weights (4.77 GB in all, against 1.5 GB for the 16-bit model)."""

_NVFP4_SCHEMES: frozenset[str] = frozenset({"NVFP4", "NVFP4A16"})
_MXFP_SCHEMES: frozenset[str] = frozenset(
    {"MXFP4", "MXFP4A16", "MXFP4XFP8", "MXFP6A16", "MXFP6A8", "MXFP8", "MXFP8A16"}
)
_MOE_CONFIG_KEYS: tuple[str, ...] = (
    "num_experts",
    "num_local_experts",
    "moe_num_experts",
    "n_routed_experts",
)
_MOE_ROUTER_LEAVES: frozenset[str] = frozenset(
    {"router", "shared_expert_gate", "ffn_gate_inp", "router_gate", "moe_gate"}
)
_MOE_PARENT_MARKERS: tuple[str, ...] = (
    "mlp",
    "moe",
    "block_sparse_moe",
    "feed_forward",
    "ffn",
)
_FUSED_QKV_LEAVES: frozenset[str] = frozenset({"qkv_proj", "c_attn", "query_key_value", "wqkv"})
_MLA_KV_LEAVES: frozenset[str] = frozenset({"kv_a_proj_with_mqa", "kv_a_proj", "kv_b_proj"})
_LAYER_INDEX_RE = re.compile(r"(?<=\.)\d+(?=\.)")


def _refuse(message: str) -> int:
    print(message, file=sys.stderr)
    return REFUSED


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _config_to_dict(config: Any) -> dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, Mapping):
        return dict(config)
    to_dict = getattr(config, "to_dict", None)
    if callable(to_dict):
        result = to_dict()
        if isinstance(result, Mapping):
            return dict(result)
    return {
        key: getattr(config, key)
        for key in dir(config)
        if not key.startswith("_") and not callable(getattr(config, key, None))
    }


def _text_config_dict(config: Any) -> dict[str, Any]:
    data = _config_to_dict(config)
    nested = data.get("text_config")
    if nested is not None:
        nested_dict = _config_to_dict(nested)
        if nested_dict:
            return nested_dict
    return data


def _read_model_config_json(model_path: Path) -> dict[str, Any]:
    cfg_path = model_path / "config.json"
    if not cfg_path.is_file():
        return {}
    try:
        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _is_mla_config(config: Any) -> bool:
    text_cfg = _text_config_dict(config)
    return text_cfg.get("kv_lora_rank") is not None


def _is_moe_config(config: Any) -> bool:
    for cfg in (_config_to_dict(config), _text_config_dict(config)):
        for key in _MOE_CONFIG_KEYS:
            value = cfg.get(key)
            if isinstance(value, int) and value > 1:
                return True
        top_k = cfg.get("num_experts_per_tok")
        if isinstance(top_k, int) and top_k >= 1:
            return True
    return False


def _extract_dims(config: Any) -> tuple[int | None, int | None]:
    text_cfg = _text_config_dict(config)
    hidden = text_cfg.get("hidden_size")
    hidden_size = int(hidden) if isinstance(hidden, int) and hidden > 0 else None
    head = text_cfg.get("head_dim")
    head_dim = int(head) if isinstance(head, int) and head > 0 else None
    if head_dim is None and hidden_size is not None:
        heads = text_cfg.get("num_attention_heads")
        if isinstance(heads, int) and heads > 0 and hidden_size % heads == 0:
            head_dim = hidden_size // heads
    return hidden_size, head_dim


def _normalize_kv_quant(kv_quant: str | None) -> str:
    """Normalize KV-cache quant aliases (``f16``/``bf16`` mean unquantized -> ``none``)."""
    if kv_quant is None:
        return "none"
    norm = str(kv_quant).strip().lower()
    if norm in ("", "none", "f16", "bf16"):
        return "none"
    return norm


def validate_quantize_options(
    scheme: str,
    *,
    pre_transform: str = "none",
    algorithm: str = "rtn",
    kv_quant: str = "none",
    block_size: int | None = None,
) -> str | None:
    """Validate ``quantize`` flags against llm-compressor 0.15's supported combinations.

    Returns ``None`` when valid, or a plain-English refusal message otherwise.
    """
    kv_quant = _normalize_kv_quant(kv_quant)
    if pre_transform not in VALID_PRE_TRANSFORMS:
        return (
            f"Unknown --pre-transform {pre_transform!r}. "
            f"Choose one of: {', '.join(VALID_PRE_TRANSFORMS)}. Nothing was exported."
        )
    if algorithm not in VALID_ALGORITHMS:
        return (
            f"Unknown --algorithm {algorithm!r}. "
            f"Choose one of: {', '.join(VALID_ALGORITHMS)}. Nothing was exported."
        )
    if kv_quant not in VALID_KV_QUANTS:
        return (
            f"Unknown --kv-quant {kv_quant!r}. "
            f"Choose one of: {', '.join(VALID_KV_QUANTS)} (or f16/bf16 for unquantized). "
            f"Nothing was exported."
        )
    if block_size is not None and block_size <= 0:
        return f"--block-size must be a positive integer, got {block_size}. Nothing was exported."
    if (pre_transform, algorithm) not in VALID_COMBOS:
        allowed = ", ".join(
            f"{pt}+{alg}" for pt, alg in sorted(VALID_COMBOS) if pt == pre_transform
        )
        return (
            f"llm-compressor 0.15 does not support combining --pre-transform {pre_transform} "
            f"with --algorithm {algorithm}. Valid pairs for {pre_transform}: {allowed}. "
            f"Nothing was exported."
        )
    scheme_upper = scheme.upper()
    if pre_transform == "smoothquant" and scheme_upper not in SMOOTHQUANT_SCHEMES:
        supported = ", ".join(sorted(SMOOTHQUANT_SCHEMES))
        return (
            f"--pre-transform smoothquant is only supported for 8-bit activation schemes "
            f"({supported}), not {scheme}. Nothing was exported."
        )
    return None


def select_spinquant_block_size(
    hidden_size: int | None,
    head_dim: int | None,
    *,
    scheme: str | None = None,
    requested_block_size: int | None = None,
    require_head_divisible: bool = True,
) -> tuple[int | None, str]:
    """Choose ``(transform_block_size, transform_type)`` for fixed/random Hadamard rotations.

    For auto-selection (``requested_block_size is None``), picks the largest power-of-2
    divisor of ``gcd(hidden_size, head_dim)`` that satisfies scheme alignment (16 for NVFP4,
    32 for MXFP4/MXFP6/MXFP8). When no valid power-of-2 fits, falls back to
    ``(None, "random-hadamard")``. Raises :class:`ValueError` if an explicit
    ``requested_block_size`` cannot divide the required dimensions or alignment.
    """
    scheme_upper = (scheme or "").upper()
    if scheme_upper in _NVFP4_SCHEMES:
        align = 16
    elif scheme_upper in _MXFP_SCHEMES:
        align = 32
    else:
        align = 1

    if requested_block_size is not None:
        if requested_block_size <= 0:
            raise ValueError(f"--block-size must be positive, got {requested_block_size}")
        if hidden_size is not None and hidden_size % requested_block_size != 0:
            raise ValueError(
                f"--block-size {requested_block_size} does not divide hidden_size {hidden_size}"
            )
        if require_head_divisible and head_dim is not None and head_dim % requested_block_size != 0:
            raise ValueError(
                f"--block-size {requested_block_size} does not divide head_dim {head_dim}"
            )
        if align > 1 and requested_block_size % align != 0:
            raise ValueError(
                f"--block-size {requested_block_size} must be a multiple of {align} "
                f"for {scheme_upper}"
            )
        if _is_power_of_two(requested_block_size) and (
            not require_head_divisible or head_dim is None or _is_power_of_two(head_dim)
        ):
            return requested_block_size, "hadamard"
        return requested_block_size, "random-hadamard"

    if hidden_size is None:
        return None, "random-hadamard"

    divisor_base = (
        math.gcd(hidden_size, head_dim)
        if (require_head_divisible and head_dim is not None)
        else hidden_size
    )
    # Largest power of 2 dividing divisor_base.
    pow2 = divisor_base & -divisor_base
    head_ok = not require_head_divisible or head_dim is None or _is_power_of_two(head_dim)
    if pow2 >= max(2, align) and head_ok:
        return pow2, "hadamard"
    return None, "random-hadamard"


def quip_block_refusal(config: Any, block_size: int | None) -> str | None:
    """Why QuIP's rotation block cannot be used on this model, or ``None``: the block has to
    divide the input width of every rotated linear layer (attention in and out, the MLP's in
    and out), which ``config.json`` gives without loading any weights."""
    block = QUIP_BLOCK_SIZE if block_size is None else block_size
    text_cfg = _text_config_dict(config)
    hidden_size, head_dim = _extract_dims(config)
    widths = {hidden_size}
    heads = text_cfg.get("num_attention_heads")
    if isinstance(heads, int) and head_dim:
        widths.add(heads * head_dim)
    for key in ("intermediate_size", "moe_intermediate_size", "shared_expert_intermediate_size"):
        value = text_cfg.get(key)
        if isinstance(value, int) and value > 0:
            widths.add(value)
    widths.discard(None)
    if not widths:
        return None
    misfit = sorted(w for w in widths if w % block)
    if not misfit:
        return None
    common = math.gcd(*widths)
    # The largest power of two dividing every width, at most the default block: a bigger block
    # keeps bigger rotation matrices in the checkpoint for no measured gain.
    fits = min(common & -common, QUIP_BLOCK_SIZE)
    if fits == QUIP_BLOCK_SIZE:
        remedy = f"omit --block-size ({QUIP_BLOCK_SIZE} divides all of them)"
    elif fits >= 16:
        remedy = f"pass --block-size {fits} (the largest power of two dividing all of them)"
    else:
        remedy = "choose another --pre-transform"
    return (
        f"--pre-transform quip rotates each linear layer's input in blocks of {block}, which "
        f"does not divide this model's layer width{'s' if len(misfit) > 1 else ''} "
        f"{', '.join(str(w) for w in misfit)}: {remedy}. Nothing was exported."
    )


def _module_name_to_regex(name: str) -> str:
    """Turn a concrete module path into an anchored ``re:...`` pattern with numeric layer wildcards."""
    collapsed = _LAYER_INDEX_RE.sub(r"\\d+", name)
    # Escape dots outside the numeric placeholder.
    escaped = re.escape(collapsed).replace(r"\\d\+", r"\d+")
    return f"re:^{escaped}$"


def build_ignore_list(
    model: Any,
    config: Any,
    extra: Iterable[str] | None = None,
) -> list[str]:
    """Build the llm-compressor ``ignore`` list, protecting ``lm_head`` and MoE routers/gates."""
    ignore: list[str] = ["lm_head"]
    seen: set[str] = {"lm_head"}

    def _add(pattern: str) -> None:
        cleaned = pattern.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            ignore.append(cleaned)

    moe_model = _is_moe_config(config)
    named_modules = list(model.named_modules()) if model is not None else []
    if not moe_model:
        for name, module in named_modules:
            cls_name = type(module).__name__
            if "MoE" in cls_name or "Expert" in cls_name or ".experts" in name:
                moe_model = True
                break

    for name, module in named_modules:
        if not name:
            continue
        parts = name.split(".")
        leaf = parts[-1]
        leaf_lower = leaf.lower()
        cls_lower = type(module).__name__.lower()
        parent_lower = parts[-2].lower() if len(parts) >= 2 else ""

        is_router = leaf_lower in _MOE_ROUTER_LEAVES
        if not is_router and leaf_lower == "gate":
            is_router = moe_model or any(m in parent_lower for m in _MOE_PARENT_MARKERS)
        if not is_router and (
            "router" in cls_lower or "topk" in cls_lower or "moegate" in cls_lower
        ):
            is_router = True

        if is_router:
            _add(_module_name_to_regex(name))

    if extra is not None:
        for item in extra:
            _add(item)

    return ignore


def check_kv_quant_support(model: Any, config: Any) -> str | None:
    """Verify the model has separate ``k_proj`` and ``v_proj`` modules for FP8 KV quantization.

    Returns ``None`` when supported, or a plain-English refusal message for fused-QKV or MLA
    models.
    """
    if _is_mla_config(config):
        return (
            "--kv-quant fp8 is not supported on Multi-Head Latent Attention (MLA) models "
            "(kv_lora_rank is set): llm-compressor KV quantization requires separate k_proj "
            "and v_proj layers. Omit --kv-quant fp8. Nothing was exported."
        )

    leaves: set[str] = set()
    if model is not None:
        for name, _ in model.named_modules():
            if name:
                leaves.add(name.rsplit(".", 1)[-1])

    mla_found = sorted(leaves & _MLA_KV_LEAVES)
    if mla_found:
        return (
            f"--kv-quant fp8 is not supported on MLA models (found {', '.join(mla_found)}): "
            f"llm-compressor KV quantization requires separate k_proj and v_proj layers. "
            f"Omit --kv-quant fp8. Nothing was exported."
        )

    has_k = "k_proj" in leaves
    has_v = "v_proj" in leaves
    if not (has_k and has_v):
        fused_found = sorted(leaf for leaf in leaves if leaf.lower() in _FUSED_QKV_LEAVES)
        if fused_found:
            return (
                f"--kv-quant fp8 is not supported on fused-QKV models "
                f"(found {', '.join(fused_found)} without separate k_proj and v_proj). "
                f"Omit --kv-quant fp8. Nothing was exported."
            )
        return (
            "--kv-quant fp8 requires separate k_proj and v_proj attention modules, which "
            "were not found in this model. Omit --kv-quant fp8. Nothing was exported."
        )

    return None


def _make_fp8_kv_scheme() -> Any:
    from compressed_tensors.quantization import (
        QuantizationArgs,
        QuantizationStrategy,
        QuantizationType,
    )

    return QuantizationArgs(
        num_bits=8,
        type=QuantizationType.FLOAT,
        strategy=QuantizationStrategy.TENSOR,
        symmetric=True,
        dynamic=False,
    )


def build_quantize_recipe(
    scheme: str,
    *,
    pre_transform: str = "none",
    algorithm: str = "rtn",
    kv_quant: str = "none",
    ignore: Sequence[str] = ("lm_head",),
    block_size: int | None = None,
    config: Any = None,
) -> list[Any]:
    """Construct the ordered list of llm-compressor 0.15 modifiers for ``quantize``."""
    scheme_upper = scheme.upper()
    ignore_list = list(ignore)
    kv_scheme = _make_fp8_kv_scheme() if kv_quant == "fp8" else None

    modifiers: list[Any] = []
    if pre_transform == "spinquant":
        from llmcompressor.modifiers.transform.spinquant import SpinQuantModifier

        hidden_size, head_dim = _extract_dims(config)
        is_mla = _is_mla_config(config)
        rotations = ["r1".upper()] if is_mla else ["r1".upper(), "r2".upper()]
        resolved_block, transform_type = select_spinquant_block_size(
            hidden_size,
            head_dim,
            scheme=scheme_upper,
            requested_block_size=block_size,
            require_head_divisible=not is_mla,
        )
        modifiers.append(
            SpinQuantModifier(
                rotations=rotations,
                transform_type=transform_type,
                transform_block_size=resolved_block,
                learnable=False,
                randomize=False,
            )
        )
    elif pre_transform == "smoothquant":
        from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier

        modifiers.append(SmoothQuantModifier(smoothing_strength=0.5, ignore=ignore_list))
    elif pre_transform == "awq":
        from llmcompressor.modifiers.transform.awq import AWQModifier

        # llm-compressor 0.15 AWQModifier forbids extra fields (no `ignore`); ignored/MoE router
        # layers are protected by the paired quantizer's `ignore=ignore_list` below.
        modifiers.append(AWQModifier())
    elif pre_transform == "quip":
        from llmcompressor.modifiers.transform.quip import QuIPModifier

        quip_block = QUIP_BLOCK_SIZE if block_size is None else block_size
        modifiers.append(
            QuIPModifier(
                rotations=["v"],
                transform_type="hadamard" if _is_power_of_two(quip_block) else "random-hadamard",
                transform_block_size=quip_block,
                ignore=ignore_list,
                learnable=False,
                randomize=False,
            )
        )

    quant_kwargs: dict[str, Any] = {
        "targets": "Linear",
        "scheme": scheme_upper,
        "ignore": ignore_list,
    }
    if kv_scheme is not None:
        quant_kwargs["kv_cache_scheme"] = kv_scheme

    if algorithm == "rtn":
        from llmcompressor.modifiers.quantization import QuantizationModifier

        modifiers.append(QuantizationModifier(**quant_kwargs))
    elif algorithm == "gptq":
        from llmcompressor.modifiers.gptq import GPTQModifier

        modifiers.append(GPTQModifier(**quant_kwargs))
    elif algorithm == "autoround":
        from llmcompressor.modifiers.autoround import AutoRoundModifier

        modifiers.append(AutoRoundModifier(**quant_kwargs))
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    return modifiers


def strip_quantization_config(out_dir: Path) -> bool:
    """Remove any stale ``quantization_config`` / ``compression_version`` from ``config.json``.

    Returns ``True`` if ``config.json`` was modified, ``False`` otherwise.
    """
    cfg_path = out_dir / "config.json"
    if not cfg_path.is_file():
        return False
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return False
    changed = False
    for key in ("quantization_config", "compression_version"):
        if key in data:
            del data[key]
            changed = True
    nested = data.get("text_config")
    if isinstance(nested, dict):
        for key in ("quantization_config", "compression_version"):
            if key in nested:
                del nested[key]
                changed = True
    if changed:
        cfg_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return changed


def _parse_ignore_extra(raw: Sequence[str] | None) -> list[str]:
    if not raw:
        return []
    out: list[str] = []
    for entry in raw:
        for part in entry.split(","):
            cleaned = part.strip()
            if cleaned:
                out.append(cleaned)
    return out


def _parse_rotations(raw: str) -> tuple[str, ...]:
    items = tuple(part.strip().upper() for part in raw.split(",") if part.strip())
    allowed = {"r1".upper(), "r2".upper()}
    if not items or not set(items) <= allowed:
        raise ValueError(f"--rotations must be a comma-separated subset of r1,r2; got {raw!r}.")
    # Preserve deterministic order without duplicates.
    deduped: list[str] = []
    for item in items:
        if item not in deduped:
            deduped.append(item)
    return tuple(deduped)


def command(
    python: Path,
    model: Path,
    scheme: str | None = None,
    out: Path | None = None,
    calibration: Path | None = None,
    *,
    action: str = "quantize",
    pre_transform: str = "none",
    algorithm: str = "rtn",
    kv_quant: str = "none",
    block_size: int | None = None,
    ignore_extra: Sequence[str] | None = None,
    rotations: Sequence[str] | str | None = None,
    keep_ratio: float | None = None,
) -> list[str]:
    """The command line that runs this file with ``python`` (the llm-compressor environment's)."""
    if out is None:
        raise ValueError("out is required")
    if action not in VALID_ACTIONS:
        raise ValueError(f"Unknown action {action!r}; expected one of {VALID_ACTIONS}")
    if action == "quantize" and not scheme:
        raise ValueError("scheme is required for action='quantize'")

    line = [str(python), str(Path(__file__).resolve())]
    if action != "quantize":
        line += ["--action", action]
    line += ["--model", str(model)]
    if scheme is not None:
        line += ["--scheme", scheme]
    line += ["--out", str(out)]
    if calibration is not None:
        line += ["--calibration", str(calibration)]
    if pre_transform != "none":
        line += ["--pre-transform", pre_transform]
    if algorithm != "rtn":
        line += ["--algorithm", algorithm]
    kv_quant = _normalize_kv_quant(kv_quant)
    if kv_quant != "none":
        line += ["--kv-quant", kv_quant]
    if block_size is not None:
        line += ["--block-size", str(block_size)]
    if ignore_extra:
        for pattern in ignore_extra:
            line += ["--ignore-extra", pattern]
    if rotations is not None:
        rot_str = rotations if isinstance(rotations, str) else ",".join(rotations)
        line += ["--rotations", rot_str]
    if keep_ratio is not None:
        line += ["--keep-ratio", str(keep_ratio)]
    return line


def _run_oneshot_with_calibration(
    oneshot_fn: Any,
    *,
    model: Any,
    tokenizer: Any,
    recipe: Any,
    out: str | None,
    calibration_path: str,
    extra_kwargs: Mapping[str, Any] | None = None,
) -> None:
    with open(calibration_path, encoding="utf-8") as stream:
        texts = [json.loads(line)["text"] for line in stream if line.strip()]
    with tempfile.TemporaryDirectory(prefix="actuator-calibration-") as rows:
        with open(Path(rows) / "train.json", "w", encoding="utf-8") as stream:
            for text in texts:
                ids = tokenizer(
                    text, add_special_tokens=False, truncation=True, max_length=MAX_LENGTH
                )
                stream.write(json.dumps(dict(ids)) + "\n")
        kwargs: dict[str, Any] = {
            "model": model,
            "tokenizer": tokenizer,
            "recipe": recipe,
            "dataset": "json",
            "dataset_path": rows,
            "splits": "train",
            "max_seq_length": MAX_LENGTH,
            "num_calibration_samples": len(texts),
        }
        if out is not None:
            kwargs["output_dir"] = out
        if extra_kwargs:
            kwargs.update(extra_kwargs)
        oneshot_fn(**kwargs)


def _run_quantize(args: argparse.Namespace) -> int:
    if not args.scheme:
        return _refuse("--scheme is required for --action quantize. Nothing was exported.")

    refusal = validate_quantize_options(
        args.scheme,
        pre_transform=args.pre_transform,
        algorithm=args.algorithm,
        kv_quant=args.kv_quant,
        block_size=args.block_size,
    )
    if refusal is not None:
        return _refuse(refusal)

    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Validate scheme preset name and static-activation calibration requirement before loading
    # model weights.
    try:
        probe = QuantizationModifier(
            targets="Linear", scheme=args.scheme.upper(), ignore=["lm_head"]
        )
    except ValueError as exc:
        return _refuse(
            f"llm-compressor has no scheme named {args.scheme} ({exc}). Its scheme names include "
            f"W4A16, W8A8, FP8_DYNAMIC, FP8_BLOCK, NVFP4 and MXFP4. Nothing was exported."
        )

    needs_calibration = (
        bool(getattr(probe, "requires_calibration_data", False))
        or args.algorithm in ("gptq", "autoround")
        or args.pre_transform in ("smoothquant", "awq")
        or args.kv_quant == "fp8"
    )
    if needs_calibration and args.calibration is None:
        return _refuse(
            f"{args.scheme} (pre-transform={args.pre_transform}, algorithm={args.algorithm}, "
            f"kv-quant={args.kv_quant}) requires calibration rows, and none were supplied. Pass "
            f"--calibration-data FILE, export a run's export-native, or choose a data-free "
            f"scheme (W4A16, W8A8, FP8_DYNAMIC, FP8_BLOCK, MXFP4 with rtn). Nothing was exported."
        )

    # Fast pre-load MLA guard for --kv-quant fp8 when config.json is readable.
    disk_config = _read_model_config_json(Path(args.model))
    if args.pre_transform == "quip" and disk_config:
        quip_refusal = quip_block_refusal(disk_config, args.block_size)
        if quip_refusal is not None:
            return _refuse(quip_refusal)
    if args.kv_quant == "fp8" and _is_mla_config(disk_config):
        msg = check_kv_quant_support(None, disk_config)
        if msg is not None:
            return _refuse(msg)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model_config = getattr(model, "config", None) or disk_config

    if args.kv_quant == "fp8":
        kv_refusal = check_kv_quant_support(model, model_config)
        if kv_refusal is not None:
            return _refuse(kv_refusal)

    ignore = build_ignore_list(model, model_config, extra=_parse_ignore_extra(args.ignore_extra))
    try:
        recipe = build_quantize_recipe(
            args.scheme,
            pre_transform=args.pre_transform,
            algorithm=args.algorithm,
            kv_quant=args.kv_quant,
            ignore=ignore,
            block_size=args.block_size,
            config=model_config,
        )
    except (ImportError, ValueError, NotImplementedError) as exc:
        return _refuse(f"Could not configure llm-compressor recipe: {exc}. Nothing was exported.")

    recipe_needs_cal = needs_calibration or any(
        bool(getattr(mod, "requires_calibration_data", False)) for mod in recipe
    )
    if recipe_needs_cal and args.calibration is None:
        return _refuse(
            "This llm-compressor recipe requires calibration rows, and none were supplied. "
            "Nothing was exported."
        )

    if not recipe_needs_cal:
        oneshot(model=model, tokenizer=tokenizer, recipe=recipe, output_dir=args.out)
        return 0

    _run_oneshot_with_calibration(
        oneshot,
        model=model,
        tokenizer=tokenizer,
        recipe=recipe,
        out=args.out,
        calibration_path=args.calibration,
    )
    return 0


def _run_rotate(args: argparse.Namespace) -> int:
    try:
        rotations = _parse_rotations(args.rotations)
    except ValueError as exc:
        return _refuse(f"{exc} Nothing was written.")

    if args.block_size is not None and args.block_size <= 0:
        return _refuse(f"--block-size must be a positive integer, got {args.block_size}.")

    try:
        from compressed_tensors.entrypoints.convert.convert_checkpoint import (
            convert_checkpoint,
        )
        from llmcompressor.entrypoints.model_free.spinquant import SpinQuantConverter
    except ImportError as exc:
        return _refuse(
            f"Offline weight rotation needs llm-compressor>=0.15,<0.16 with SpinQuantConverter "
            f"({exc}). Upgrade the vLLM Quantization add-on. Nothing was written."
        )

    model_path = Path(args.model)
    disk_config = _read_model_config_json(model_path)
    r1_tag = "r1".upper()
    r2_tag = "r2".upper()
    if _is_mla_config(disk_config) and r2_tag in rotations:
        print(
            "MLA model detected (kv_lora_rank is set): restricting offline SpinQuant rotation "
            "to r1 only because r2 requires uncompressed v_proj -> o_proj heads.",
            file=sys.stderr,
        )
        rotations = (r1_tag,)

    hidden_size, head_dim = _extract_dims(disk_config)
    try:
        resolved_block, transform_type = select_spinquant_block_size(
            hidden_size,
            head_dim,
            requested_block_size=args.block_size,
            require_head_divisible=(r2_tag in rotations),
        )
    except ValueError as exc:
        return _refuse(f"{exc}. Nothing was written.")

    try:
        converter = SpinQuantConverter.from_pretrained(
            str(model_path),
            rotations=rotations,
            transform_type=transform_type,
            transform_block_size=resolved_block,
        )
        convert_checkpoint(
            model_stub=str(model_path),
            save_directory=args.out,
            converter=[converter],
        )
    except (ValueError, NotImplementedError) as exc:
        return _refuse(f"SpinQuant rotation refused this checkpoint: {exc}. Nothing was written.")

    strip_quantization_config(Path(args.out))
    return 0


def _run_prune(args: argparse.Namespace) -> int:
    if args.keep_ratio is None:
        return _refuse("--keep-ratio (between 0 and 1, e.g. 0.75) is required for --action prune.")
    if not (0.0 < args.keep_ratio < 1.0):
        return _refuse(
            f"--keep-ratio must be strictly between 0 and 1 (e.g. 0.75), got {args.keep_ratio}."
        )
    if args.calibration is None:
        return _refuse(
            "REAP MoE expert pruning requires calibration rows (--calibration FILE). "
            "Nothing was written."
        )

    model_path = Path(args.model)
    disk_config = _read_model_config_json(model_path)
    if disk_config and not _is_moe_config(disk_config):
        return _refuse(
            "REAP expert pruning only applies to Mixture-of-Experts (MoE) models, and "
            "this checkpoint's config.json declares no MoE experts. Nothing was written."
        )

    try:
        from llmcompressor import oneshot
        from llmcompressor.modifiers.pruning.reap import REAPPruningModifier
    except ImportError as exc:
        return _refuse(
            f"MoE expert pruning needs llm-compressor>=0.15,<0.16 with REAPPruningModifier "
            f"({exc}). Upgrade the vLLM Quantization add-on. Nothing was written."
        )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    sparsity = round(1.0 - float(args.keep_ratio), 10)
    extra_ignore = _parse_ignore_extra(args.ignore_extra)
    try:
        modifier = REAPPruningModifier(sparsity=sparsity, ignore=extra_ignore)
    except ValueError as exc:
        return _refuse(f"Invalid REAP pruning configuration: {exc}. Nothing was written.")

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model_config = getattr(model, "config", None) or disk_config
    if not _is_moe_config(model_config):
        return _refuse(
            "REAP expert pruning only applies to Mixture-of-Experts (MoE) models. "
            "Nothing was written."
        )

    try:
        _run_oneshot_with_calibration(
            oneshot,
            model=model,
            tokenizer=tokenizer,
            recipe=modifier,
            out=None,
            calibration_path=args.calibration,
            extra_kwargs={"moe_calibrate_all_experts": False},
        )
    except ValueError as exc:
        return _refuse(f"REAP expert pruning refused this model: {exc}. Nothing was written.")

    # oneshot prunes llm-compressor's per-expert copy of each MoE layer (LinearExperts2D).
    # Saved as it is, transformers finds none of the model's own fused expert weights and
    # starts them at random (vLLM still loads it); packing them back first, as llm-compressor's
    # repack_moe documents for a REAP-only recipe, saves the checkpoint every loader reads.
    from llmcompressor.modeling import repack_moe

    repack_moe(model)
    # repack_moe also copies each layer's MoNE "novices" onto the fused experts: empty after
    # REAP, and a key the model does not have, which transformers reports as unexpected.
    for module in model.modules():
        novices = getattr(module, "novices", None)
        if novices is not None and novices.numel() == 0:
            del module.novices
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    if "quantization_config" not in disk_config:
        strip_quantization_config(Path(args.out))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--action",
        default="quantize",
        choices=VALID_ACTIONS,
        help="operation to run: quantize (default), rotate, or prune",
    )
    parser.add_argument("--model", required=True, help="a Hugging Face model directory")
    parser.add_argument(
        "--scheme",
        default=None,
        help="a compressed-tensors scheme name (required for --action quantize)",
    )
    parser.add_argument("--out", required=True, help="the directory to write")
    parser.add_argument(
        "--calibration", default=None, help='JSON lines of {"text": ...}, one row each'
    )
    parser.add_argument(
        "--pre-transform",
        default="none",
        choices=VALID_PRE_TRANSFORMS,
        help="optional weight/activation transform before quantization",
    )
    parser.add_argument(
        "--algorithm",
        default="rtn",
        choices=VALID_ALGORITHMS,
        help="quantization algorithm: rtn (default), gptq, or autoround",
    )
    parser.add_argument(
        "--kv-quant",
        default="none",
        help="optional KV-cache quantization: none/f16/bf16 (default: none) or fp8",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=None,
        help="optional Hadamard block size for spinquant or quip transforms",
    )
    parser.add_argument(
        "--ignore-extra",
        action="append",
        default=None,
        help="extra module name or re:... regex to exclude from quantization/pruning",
    )
    parser.add_argument(
        "--rotations",
        default="r1,r2",
        help="comma-separated offline SpinQuant rotations for --action rotate (default: r1,r2)",
    )
    parser.add_argument(
        "--keep-ratio",
        type=float,
        default=None,
        help="fraction of MoE experts to keep for --action prune (e.g. 0.75)",
    )
    args = parser.parse_args(argv)
    args.kv_quant = _normalize_kv_quant(args.kv_quant)

    if args.action == "quantize":
        return _run_quantize(args)
    if args.action == "rotate":
        return _run_rotate(args)
    if args.action == "prune":
        return _run_prune(args)
    return _refuse(f"Unknown action {args.action!r}.")


if __name__ == "__main__":
    sys.exit(main())
