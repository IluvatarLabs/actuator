"""Zero-torch MLX <-> PEFT LoRA safetensors bridge.

Converts bit-identically between ``mlx-lm`` LoRA adapters and Hugging Face PEFT LoRA
adapters using raw safetensors framing + NumPy byte-view transposes (zero ``torch``/``mlx``).
"""

from __future__ import annotations

import importlib.util
import json
import math
import platform
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.adapters.mlx._peft_safetensors import (
    _DTYPE_ELEMENT_BYTES as _DTYPE_ELEMENT_BYTES,
    _FINITE_CHUNK_BYTES as _FINITE_CHUNK_BYTES,
    _FLOAT_DTYPE_BYTES as _FLOAT_DTYPE_BYTES,
    _LAYER_INDEX_RE as _LAYER_INDEX_RE,
    TOKENIZER_FILES,
    _base_num_layers,
    _check_shard_finite as _check_shard_finite,
    _chunk_has_non_finite as _chunk_has_non_finite,
    _collect_safetensors_shards as _collect_safetensors_shards,
    _copy_tokenizer_files,
    _read_safetensors_header,
    _read_safetensors_raw,
    _strip_peft_prefix,
    _transpose_2d_raw,
    _valid_int_list as _valid_int_list,
    _write_safetensors_raw,
    base_tensor_shapes,
    has_non_mlx_quantization,
    is_mlx_adapter_dir,
    is_peft_adapter_dir,
    overlay_adapter_tokenizer,
    verify_safetensors_finite,
)
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json

__all__ = [
    "TOKENIZER_FILES",
    "base_tensor_shapes",
    "fuse_peft_adapter_mlx",
    "has_non_mlx_quantization",
    "is_mlx_adapter_dir",
    "is_peft_adapter_dir",
    "mlx_peft_ineligible_reason",
    "mlx_to_peft_adapter",
    "overlay_adapter_tokenizer",
    "peft_adapter_mlx_ineligible_reason",
    "peft_to_mlx_adapter",
    "verify_safetensors_finite",
]


def peft_adapter_mlx_ineligible_reason(peft_adapter_dir: Path) -> str | None:
    """Return plain-English reason why a PEFT adapter cannot be loaded/fused by MLX, else ``None``."""
    peft_dir = Path(peft_adapter_dir)
    cfg_p = peft_dir / "adapter_config.json"
    w_p = peft_dir / "adapter_model.safetensors"
    if not cfg_p.is_file() or not w_p.is_file():
        return (
            f"{peft_dir} is not a complete PEFT adapter directory (needs adapter_config.json "
            "and adapter_model.safetensors)."
        )
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return f"Unreadable PEFT adapter_config.json at {cfg_p}: {exc}"
    if not isinstance(cfg, dict) or str(cfg.get("peft_type") or "").upper() != "LORA":
        return (
            "MLX native adapter loading supports PEFT LORA adapters only; got "
            f"{cfg.get('peft_type') if isinstance(cfg, dict) else None!r}."
        )
    unsupported = [
        (
            cfg.get("use_dora"),
            f"PEFT adapter {peft_dir} uses DoRA (use_dora=true), unsupported by MLX PEFT bridge.",
        ),
        (
            cfg.get("fan_in_fan_out"),
            f"PEFT adapter {peft_dir} uses fan_in_fan_out=true, unsupported by MLX PEFT bridge.",
        ),
        (
            cfg.get("modules_to_save"),
            (
                f"PEFT adapter {peft_dir} specifies modules_to_save="
                f"{cfg.get('modules_to_save')!r}, unsupported by mlx_lm."
            ),
        ),
        (
            cfg.get("rank_pattern") or cfg.get("alpha_pattern"),
            (
                f"PEFT adapter {peft_dir} uses per-module rank_pattern/alpha_pattern, "
                "unsupported by mlx_lm."
            ),
        ),
        (
            cfg.get("bias") not in (None, "", "none"),
            (
                f"PEFT adapter {peft_dir} sets bias={cfg.get('bias')!r}, unsupported by MLX "
                "PEFT bridge."
            ),
        ),
        (
            cfg.get("alora_invocation_tokens") not in (None, [], ()),
            (
                f"PEFT adapter {peft_dir} is an Activated LoRA (alora_invocation_tokens), "
                "unsupported by mlx_lm."
            ),
        ),
        (
            cfg.get("layer_replication") not in (None, [], ()),
            f"PEFT adapter {peft_dir} specifies layer_replication, unsupported by MLX PEFT bridge.",
        ),
    ]
    for flag, msg in unsupported:
        if flag:
            return msg
    r = cfg.get("r")
    alpha = cfg.get("lora_alpha")
    if (
        isinstance(r, bool)
        or not isinstance(r, int)
        or r <= 0
        or isinstance(alpha, bool)
        or not isinstance(alpha, (int, float))
    ):
        return f"PEFT adapter {cfg_p} has invalid LoRA parameters r={r!r}, lora_alpha={alpha!r}."
    try:
        header, _, _ = _read_safetensors_header(w_p)
    except ActuatorRefusal as exc:
        return str(exc)
    names = [k for k in header if k != "__metadata__"]
    if not names:
        return f"PEFT adapter weights file {w_p} contains zero tensors."
    for key in names:
        if not _strip_peft_prefix(key).endswith(
            (".lora_A.weight", ".lora_A.default.weight", ".lora_B.weight", ".lora_B.default.weight")
        ):
            return (
                f"PEFT adapter {w_p} contains non-LoRA tensor {key!r}, which cannot be loaded "
                "or fused by mlx_lm."
            )
    return None


def _read_base_file_bytes(
    base_spec: str, filename: str, *, read_hub: bool
) -> tuple[bytes | None, bool]:
    from actuator.recipes.schema import hub_source

    source, rev = hub_source(str(base_spec))
    local = Path(source).expanduser()
    if local.is_dir():
        target = local / filename
        if not target.is_file():
            return None, True
        try:
            return target.read_bytes(), True
        except OSError:
            return None, False
    try:
        from huggingface_hub import hf_hub_download, try_to_load_from_cache
        from huggingface_hub.errors import EntryNotFoundError
    except ImportError:
        return None, False
    cached = try_to_load_from_cache(source, filename, revision=rev)
    if isinstance(cached, str):
        try:
            return Path(cached).read_bytes(), True
        except OSError:
            return None, False
    if not read_hub:
        return None, False
    try:
        return Path(hf_hub_download(source, filename, revision=rev)).read_bytes(), True
    except EntryNotFoundError:
        return None, True
    except OSError:
        return None, False


def _compare_json_vocab(
    base_spec: str, adp: Path, filename: str, field: str | None, *, read_hub: bool
) -> str | None:
    p = adp / filename
    if not p.is_file():
        return None
    try:
        adp_doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"Adapter {adp} has an unreadable {filename}."
    adp_val = adp_doc.get(field) if (field and isinstance(adp_doc, dict)) else adp_doc
    if not isinstance(adp_val, dict) or not adp_val:
        return None
    base_raw, resolved = _read_base_file_bytes(base_spec, filename, read_hub=read_hub)
    if not resolved:
        return (
            f"Adapter {adp} defines {field or filename} and base {filename} could not be "
            f"verified against {base_spec}."
        )
    base_val: dict[str, Any] = {}
    if base_raw is not None:
        try:
            parsed = json.loads(base_raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return f"Base model {base_spec} has an unreadable {filename}."
        cand = parsed.get(field) if (field and isinstance(parsed, dict)) else parsed
        if isinstance(cand, dict):
            base_val = cand
    if adp_val != base_val:
        return (
            f"Adapter {adp} modifies {field or filename} relative to {base_spec}, so "
            "vocabulary changes must be handled by TRL."
        )
    return None


def _adapter_tokenizer_vocab_changed(
    base_spec: str, adapter_dir: Path, *, read_hub: bool
) -> str | None:
    adp = Path(adapter_dir)
    err = _compare_json_vocab(base_spec, adp, "added_tokens.json", None, read_hub=read_hub)
    if err:
        return err
    err = _compare_json_vocab(
        base_spec, adp, "tokenizer_config.json", "added_tokens_decoder", read_hub=read_hub
    )
    if err:
        return err
    adp_tj = adp / "tokenizer.json"
    if adp_tj.is_file():
        try:
            adp_raw = adp_tj.read_bytes()
        except OSError:
            return f"Adapter {adp} has an unreadable tokenizer.json."
        base_raw, resolved = _read_base_file_bytes(base_spec, "tokenizer.json", read_hub=read_hub)
        if not resolved or base_raw is None:
            return (
                f"Adapter {adp} supplies tokenizer.json not verified against base {base_spec}"
                ", so vocabulary compatibility must be handled by TRL."
            )
        if adp_raw != base_raw:
            try:
                adp_d = json.loads(adp_raw.decode("utf-8"))
                base_d = json.loads(base_raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                return f"Unreadable tokenizer.json in {adp} or {base_spec}."
            if (
                not (isinstance(adp_d, dict) and isinstance(base_d, dict))
                or adp_d.get("added_tokens") != base_d.get("added_tokens")
                or (adp_d.get("model") or {}).get("vocab")
                != (base_d.get("model") or {}).get("vocab")
                or (adp_d.get("model") or {}).get("merges")
                != (base_d.get("model") or {}).get("merges")
            ):
                return (
                    f"Adapter {adp} modifies tokenizer.json vocabulary or added_tokens "
                    f"relative to {base_spec}, so it must be handled by TRL."
                )
    for vf in (
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
        "spiece.model",
        "sentencepiece.bpe.model",
    ):
        adp_vf = adp / vf
        if adp_vf.is_file():
            base_raw, resolved = _read_base_file_bytes(base_spec, vf, read_hub=read_hub)
            if not resolved or base_raw is None or adp_vf.read_bytes() != base_raw:
                return (
                    f"Adapter {adp} modifies {vf} relative to {base_spec}, so vocabulary "
                    "changes must be handled by TRL."
                )
    return None


def mlx_peft_ineligible_reason(
    base_spec: str,
    adapter_dir: Path | None = None,
    *,
    read_hub: bool = True,
    check_platform: bool = True,
) -> str | None:
    """Shared MLX eligibility check used by native MLX merge, eval, and PEFT fusion."""
    if check_platform:
        if sys.platform != "darwin" or platform.machine() != "arm64":
            return "Native MLX execution requires Apple Silicon macOS."
        if importlib.util.find_spec("mlx_lm") is None:
            return "mlx-lm is not installed."
    from actuator.recipes.schema import hub_source, is_gguf_source

    base_text = str(base_spec or "").strip()
    if not base_text:
        return "Base model specifier is empty."
    source_only, _ = hub_source(base_text)
    if is_gguf_source(base_text) or source_only.lower().endswith(".gguf"):
        return f"Base model {base_text} is a GGUF file/repo, which mlx-lm cannot load."
    if Path(source_only).expanduser().is_file():
        return f"Base model {base_text} is a file rather than an MLX/HF checkpoint directory."
    if adapter_dir is not None:
        adp = Path(adapter_dir)
        if is_peft_adapter_dir(adp):
            reason = peft_adapter_mlx_ineligible_reason(adp)
            if reason:
                return reason
        elif not is_mlx_adapter_dir(adp):
            return f"{adp} is neither a standard PEFT nor an MLX adapter directory."
    from actuator.adapters.mlx import _config, _experts, _unsupported_model_type, parts_refusal

    try:
        cfg = _config(base_text, read_hub=read_hub)
    except (OSError, ValueError) as exc:
        return f"Could not read config.json for {base_text}: {exc}"
    if cfg is None:
        return f"Base model {base_text} has no readable config.json."
    non_mlx = has_non_mlx_quantization(cfg)
    if non_mlx:
        return (
            f"Base model {base_text} uses non-MLX quantization ({non_mlx}), which mlx-lm "
            "cannot load or fuse."
        )
    try:
        parts = parts_refusal(base_text, read_hub=read_hub)
        if parts:
            return str(parts)
        experts = _experts(base_text, read_hub=read_hub)
        if experts:
            return f"Base model {base_text} is a mixture-of-experts model ({experts})."
        bad_type = _unsupported_model_type(base_text, read_hub=read_hub)
        if bad_type:
            return f"Base model {base_text} uses unsupported MLX model_type {bad_type!r}."
    except (OSError, ValueError, ActuatorRefusal) as exc:
        return str(exc)
    return (
        _adapter_tokenizer_vocab_changed(base_text, Path(adapter_dir), read_hub=read_hub)
        if adapter_dir is not None
        else None
    )


def _convert_mlx_tensors_to_peft(
    raw_tensors: Mapping[str, tuple[str, tuple[int, ...], bytes]],
    base_shapes: Mapping[str, tuple[int, ...]],
    lora_r: int,
    label: str,
) -> tuple[dict[str, tuple[str, tuple[int, ...], bytes]], list[str]]:
    grouped: dict[str, dict[str, tuple[str, tuple[int, ...], bytes]]] = {}
    unexpected: list[str] = []
    for key, entry in raw_tensors.items():
        if key.endswith(".lora_a"):
            grouped.setdefault(key[:-7], {})["a"] = entry
        elif key.endswith(".lora_b"):
            grouped.setdefault(key[:-7], {})["b"] = entry
        else:
            unexpected.append(key)
    if unexpected:
        raise ActuatorRefusal(
            (
                f"mlx-lm saved non-LoRA adapter tensor(s) ({', '.join(sorted(unexpected)[:4])}"
                f") for {label}. Export with --export merged or train with training.engine: "
                "trl. Nothing was exported."
            )
        )
    peft_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    errors = []
    adapted = []
    for mod_path in sorted(grouped):
        pair = grouped[mod_path]
        base_key = f"{mod_path}.weight"
        if "a" not in pair or "b" not in pair:
            errors.append(f"{mod_path} (missing lora_a or lora_b)")
            continue
        if base_key not in base_shapes or len(base_shapes[base_key]) != 2:
            errors.append(f"{base_key} (missing or non-2D in base safetensors headers)")
            continue
        out_dim, in_dim = base_shapes[base_key]
        (a_dt, a_sh, a_b), (b_dt, b_sh, b_b) = pair["a"], pair["b"]
        if a_sh != (in_dim, lora_r) or b_sh != (lora_r, out_dim):
            errors.append(
                (
                    f"{mod_path} (MLX shapes {a_sh}/{b_sh} do not match base "
                    f"{base_shapes[base_key]} with r={lora_r})"
                )
            )
            continue
        pa_sh, pa_b = _transpose_2d_raw(f"{mod_path}.lora_a", a_dt, a_sh, a_b)
        pb_sh, pb_b = _transpose_2d_raw(f"{mod_path}.lora_b", b_dt, b_sh, b_b)
        peft_tensors[f"base_model.model.{mod_path}.lora_A.weight"] = (a_dt, pa_sh, pa_b)
        peft_tensors[f"base_model.model.{mod_path}.lora_B.weight"] = (b_dt, pb_sh, pb_b)
        adapted.append(mod_path)
    if errors:
        more = f" (+{len(errors) - 4} more)" if len(errors) > 4 else ""
        raise ActuatorRefusal(
            (
                f"mlx-lm saved adapter weights for {label} that do not match the Hugging Face "
                f"base layout ({'; '.join(errors[:4])}{more}). Train with training.engine: "
                "trl or use --export merged. Nothing was exported."
            )
        )
    return peft_tensors, adapted


def mlx_to_peft_adapter(
    mlx_adapter_dir: Path,
    base_model_dir: Path,
    out_dir: Path,
    *,
    base_model_id: str,
    lora_r: int,
    lora_alpha: float,
    lora_dropout: float = 0.0,
    num_layers: int | None = None,
    spec: str = "",
) -> dict[str, Any]:
    """Convert an MLX-native adapter folder to a verified standard PEFT ``export-adapter/``."""
    from actuator.recipes.schema import hub_source

    src_weights = mlx_adapter_dir / "adapters.safetensors"
    if not src_weights.is_file():
        raise ActuatorRefusal(
            f"MLX adapter weights not found at {src_weights}. Nothing was exported."
        )
    mlx_cfg: dict[str, Any] = {}
    cfg_p = mlx_adapter_dir / "adapter_config.json"
    if cfg_p.is_file():
        try:
            loaded = json.loads(cfg_p.read_text(encoding="utf-8"))
            mlx_cfg = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            mlx_cfg = {}
    eff_nl = (
        num_layers
        if num_layers is not None
        else (
            int(raw)
            if isinstance(raw := mlx_cfg.get("num_layers", -1), int) and not isinstance(raw, bool)
            else -1
        )
    )
    raw_tensors, _ = _read_safetensors_raw(src_weights)
    if not raw_tensors:
        raise ActuatorRefusal(
            f"MLX adapter weights file {src_weights} contains zero tensors. Nothing was exported."
        )
    base_shapes = base_tensor_shapes(base_model_dir)
    if not base_shapes:
        raise ActuatorRefusal(
            (
                f"Base model directory {base_model_dir} has no readable safetensors headers. "
                "Nothing was exported."
            )
        )
    peft_tensors, adapted = _convert_mlx_tensors_to_peft(
        raw_tensors, base_shapes, lora_r, spec or base_model_id
    )
    target_modules = sorted({p.rsplit(".", 1)[-1] for p in adapted})
    layers_to_transform: list[int] | None = None
    if isinstance(eff_nl, int) and eff_nl > 0:
        total_layers = _base_num_layers(base_model_dir, base_shapes)
        if total_layers is None or eff_nl > total_layers:
            raise ActuatorRefusal(
                (
                    f"Cannot compute PEFT layers_to_transform for num_layers={eff_nl} "
                    f"(detected: {total_layers}). Nothing was exported."
                )
            )
        layers_to_transform = list(range(total_layers - eff_nl, total_layers))
    base_source, base_revision = hub_source(str(base_model_id))
    alpha_val: int | float = (
        int(lora_alpha)
        if isinstance(lora_alpha, int)
        or (isinstance(lora_alpha, float) and lora_alpha.is_integer())
        else float(lora_alpha)
    )
    peft_cfg: dict[str, Any] = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": base_source,
        "revision": base_revision,
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "r": int(lora_r),
        "lora_alpha": alpha_val,
        "lora_dropout": float(lora_dropout),
        "bias": "none",
        "fan_in_fan_out": False,
        "target_modules": target_modules,
        "layers_to_transform": layers_to_transform,
        "layers_pattern": None,
        "modules_to_save": None,
        "rank_pattern": {},
        "alpha_pattern": {},
    }
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        _write_safetensors_raw(
            out_dir / "adapter_model.safetensors", peft_tensors, metadata={"format": "pt"}
        )
        atomic_write_json(out_dir / "adapter_config.json", peft_cfg)
        copied_tok = _copy_tokenizer_files(base_model_dir, out_dir)
    except BaseException:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise
    return {
        "adapter_config": peft_cfg,
        "adapted_modules": len(adapted),
        "target_modules": target_modules,
        "layers_to_transform": layers_to_transform,
        "tokenizer_files": copied_tok,
    }


def peft_to_mlx_adapter(peft_adapter_dir: Path, out_dir: Path) -> Path:
    """Reverse-convert a standard PEFT LoRA adapter folder into an MLX adapter folder."""
    peft_dir = Path(peft_adapter_dir)
    reason = peft_adapter_mlx_ineligible_reason(peft_dir)
    if reason:
        raise ActuatorRefusal(reason)
    cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / (math.sqrt(r) if bool(cfg.get("use_rslora", False)) else float(r))
    raw_tensors, _ = _read_safetensors_raw(peft_dir / "adapter_model.safetensors")
    if not raw_tensors:
        raise ActuatorRefusal(
            (
                f"PEFT adapter weights file {peft_dir / 'adapter_model.safetensors'} contains "
                "zero tensors."
            )
        )
    mlx_tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    adapted: set[str] = set()
    suffixes = (
        (".lora_A.weight", "lora_a"),
        (".lora_A.default.weight", "lora_a"),
        (".lora_B.weight", "lora_b"),
        (".lora_B.default.weight", "lora_b"),
    )
    for key, (dt, sh, payload) in raw_tensors.items():
        clean = _strip_peft_prefix(key)
        matched = next(
            ((clean[: -len(suf)], tgt) for suf, tgt in suffixes if clean.endswith(suf)), None
        )
        if matched is None:
            raise ActuatorRefusal(
                f"PEFT adapter contains non-LoRA tensor {key!r}, which cannot be loaded by mlx_lm."
            )
        mod_path, tgt = matched
        m_sh, m_b = _transpose_2d_raw(key, dt, sh, payload)
        mlx_tensors[f"{mod_path}.{tgt}"] = (dt, m_sh, m_b)
        adapted.add(mod_path)
    missing = [
        p
        for p in sorted(adapted)
        if f"{p}.lora_a" not in mlx_tensors or f"{p}.lora_b" not in mlx_tensors
    ]
    if missing:
        raise ActuatorRefusal(f"PEFT adapter has unpaired LoRA weight(s), e.g. {missing[0]}.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_safetensors_raw(out_dir / "adapters.safetensors", mlx_tensors)
    atomic_write_json(
        out_dir / "adapter_config.json",
        {
            "fine_tune_type": "lora",
            "num_layers": -1,
            "lora_parameters": {
                "rank": r,
                "scale": scale,
                "dropout": float(cfg.get("lora_dropout") or 0.0),
                "keys": sorted(adapted),
            },
        },
    )
    return out_dir


def fuse_peft_adapter_mlx(
    base_model_dir: Path, peft_adapter_dir: Path, out_dir: Path, *, spec: str = ""
) -> Path:
    """Fuse a PEFT LoRA adapter onto its 16-bit base model using ``mlx_lm fuse --dequantize``."""
    from actuator.adapters.mlx import _foreign_layout, _run

    base_dir = Path(base_model_dir)
    adapter_dir = Path(peft_adapter_dir)
    reason = mlx_peft_ineligible_reason(
        str(base_dir), adapter_dir, read_hub=False, check_platform=False
    )
    if reason:
        raise ActuatorRefusal(f"{reason} Nothing was exported.")
    target = Path(out_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.mlx-fuse-", dir=str(target.parent)))
    try:
        with tempfile.TemporaryDirectory(prefix="actuator-mlx-fuse-") as scratch:
            mlx_adp = peft_to_mlx_adapter(adapter_dir, Path(scratch) / "mlx-adapter")
            _run(
                "mlx-lm's fuse",
                [
                    "mlx_lm.cli",
                    "fuse",
                    "--model",
                    str(base_dir),
                    "--adapter-path",
                    str(mlx_adp),
                    "--save-path",
                    str(staging),
                    "--dequantize",
                ],
            )
        foreign = _foreign_layout(base_dir, staging, spec or str(base_dir))
        if foreign:
            raise ActuatorRefusal(foreign)
        verify_safetensors_finite(staging)
        overlay_adapter_tokenizer(adapter_dir, staging)
        if target.exists():
            shutil.rmtree(target)
        staging.replace(target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target
