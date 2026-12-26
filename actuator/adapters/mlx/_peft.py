"""LoRA adapters between MLX and PEFT, and fusing a PEFT adapter on a Mac, without PyTorch."""

from __future__ import annotations

import importlib.util
import json
import platform
import re
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_stage_dir, atomic_write_json, read_json
from actuator.io.checkpoints import read_safetensors_header
from actuator.modeling.probes import (
    extract_lora_pairs,
    parse_lora_key,
    resolve_lora_scale,
    strip_peft_prefix,
)
from actuator.recipes.gguf_header import cached_file
from actuator.recipes.schema import hub_source, is_gguf_source
from actuator.recipes.traits import stored_as, text_config

_VOCAB_FILES = (
    ("added_tokens.json", True),
    ("tokenizer_config.json", True),
    ("tokenizer.json", False),
    ("vocab.json", False),
    ("merges.txt", False),
    ("tokenizer.model", False),
    ("spiece.model", False),
    ("sentencepiece.bpe.model", False),
)
TOKENIZER_FILES = (
    *(name for name, _ in _VOCAB_FILES),
    "special_tokens_map.json",
    "chat_template.jinja",
    "chat_template.json",
)
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_PEFT_UNSUPPORTED = (
    "use_dora",
    "fan_in_fan_out",
    "modules_to_save",
    "rank_pattern",
    "alpha_pattern",
    "alora_invocation_tokens",
    "layer_replication",
)


def is_peft_adapter_dir(path: Path) -> bool:
    if (
        not (path.is_dir() and (path / "adapter_model.safetensors").is_file())
        or (path / "config.json").is_file()
    ):
        return False
    cfg = read_json(path / "adapter_config.json")
    return cfg is not None and isinstance(cfg.get("peft_type"), str)


def is_mlx_adapter_dir(path: Path) -> bool:
    if not path.is_dir() or not (path / "adapters.safetensors").is_file():
        return False
    cfg = read_json(path / "adapter_config.json")
    return cfg is not None and "peft_type" not in cfg


def mlx_adapter_refusal(adapter_dir: str | Path, *, why: str = "") -> ActuatorRefusal:
    """Actionable refusal when a PyTorch/PEFT path receives a Mac-format MLX adapter."""
    folder = Path(adapter_dir)
    sibling = folder.parent / "export-adapter"
    hint = (
        f" Use the exported PEFT adapter at {sibling} instead."
        if sibling != folder and is_peft_adapter_dir(sibling)
        else " Run on Apple Silicon with mlx-lm installed, or convert it to PEFT with "
        "mlx_to_peft_adapter."
    )
    detail = f" ({why})" if why else ""
    return ActuatorRefusal(
        f"{folder} is a Mac/MLX-format adapter (adapters.safetensors){detail}, which PEFT/PyTorch "
        f"cannot load directly.{hint}",
        code="mlx_adapter_format",
        facts={"adapter_dir": str(folder)},
    )


def _collect_shards(directory: Path) -> list[Path]:
    wmap = (read_json(directory / "model.safetensors.index.json") or {}).get("weight_map")
    if isinstance(wmap, dict):
        named = [directory / r for r in dict.fromkeys(wmap.values()) if isinstance(r, str)]
        shards = [shard for shard in named if shard.is_file()]
        if shards:
            return shards
    return sorted(directory.glob("model*.safetensors")) or sorted(
        p for p in directory.glob("*.safetensors") if p.name != "adapters.safetensors"
    )


def base_tensor_shapes(directory: Path) -> dict[str, tuple[int, ...]]:
    return {
        k: t.shape
        for s in _collect_shards(Path(directory))
        for k, t in read_safetensors_header(s).tensors.items()
    }


def verify_safetensors_finite(directory: Path) -> None:
    """Verify every float tensor across safetensors shards is finite."""
    import mlx.core as mx

    shards = _collect_shards(Path(directory))
    if not shards:
        raise ActuatorRefusal(
            f"Checkpoint {directory} has no safetensors shards. Nothing was exported."
        )
    bad: list[str] = []
    for shard in shards:
        tensors = mx.load(str(shard))
        for name in list(tensors):
            tensor = tensors.pop(name)
            if mx.issubdtype(tensor.dtype, mx.floating) and not mx.isfinite(tensor).all():
                bad.append(
                    f"{name} ({str(tensor.dtype).removeprefix('mlx.core.')} in {shard.name})"
                )
    if bad:
        raise ActuatorRefusal(
            f"Fused checkpoint has non-finite weights in {', '.join(bad[:4])}. Nothing was exported.",
            code="non_finite_weights",
            facts={"tensors": bad[:4]},
        )


def overlay_adapter_tokenizer(adapter_dir: Path, target_dir: Path) -> list[str]:
    """Copy the adapter's tokenizer files over the target's; its chat template replaces theirs."""
    copied: list[str] = []
    for name in TOKENIZER_FILES:
        src = adapter_dir / name
        if src.is_file():
            dst = target_dir / name
            dst.unlink(missing_ok=True)
            shutil.copyfile(src, dst)
            copied.append(name)
    if (read_json(adapter_dir / "tokenizer_config.json") or {}).get("chat_template") and not (
        adapter_dir / "chat_template.jinja"
    ).is_file():
        (target_dir / "chat_template.jinja").unlink(missing_ok=True)
    return copied


def has_non_mlx_quantization(config: Any) -> str | None:
    if not isinstance(config, Mapping):
        return None
    method = stored_as(text_config(config)).method
    if method in ("", "mlx"):
        return None
    return "bitsandbytes" if method == "nf4" else method


def peft_adapter_mlx_ineligible_reason(peft_adapter_dir: Path) -> str | None:
    pdir = Path(peft_adapter_dir)
    cfg_p = pdir / "adapter_config.json"
    w_p = pdir / "adapter_model.safetensors"
    if not cfg_p.is_file() or not w_p.is_file():
        return f"{pdir} is not a complete PEFT adapter directory."
    cfg = read_json(cfg_p)
    if cfg is None or str(cfg.get("peft_type") or "").upper() != "LORA":
        return f"MLX PEFT bridge requires readable PEFT LORA adapter_config.json at {cfg_p}."
    used = [k for k in _PEFT_UNSUPPORTED if cfg.get(k)] + (
        ["bias"] if cfg.get("bias") not in (None, "", "none") else []
    )
    if used:
        return f"PEFT adapter {pdir} uses {used[0]}, unsupported by MLX PEFT bridge."
    r = cfg.get("r")
    alpha = cfg.get("lora_alpha")
    bad_ra = (
        type(r) is not int
        or r <= 0
        or isinstance(alpha, bool)
        or not isinstance(alpha, int | float)
    )
    if bad_ra:
        return f"PEFT adapter {cfg_p} has invalid r={r!r} / lora_alpha={alpha!r}."
    try:
        names = list(read_safetensors_header(w_p).tensors)
    except ActuatorRefusal as exc:
        return f"Unreadable PEFT weights {w_p}: {exc}"
    if not names:
        return f"PEFT adapter weights {w_p} contain zero tensors."
    for name in names:
        parsed = parse_lora_key(name)
        if parsed is None or parsed[2]:
            return f"PEFT adapter {w_p} contains non-LoRA tensor {name!r}."
    return None


def _read_base_bytes(base_spec: str, fname: str, *, read_hub: bool) -> tuple[bytes | None, bool]:
    """A base model file's bytes, or None when it has no such file; False when that is unknown."""
    src, rev = hub_source(str(base_spec))
    local = Path(src).expanduser()
    if local.is_dir():
        try:
            return (local / fname).read_bytes(), True
        except FileNotFoundError:
            return None, True
        except OSError:
            return None, False
    try:
        cached = cached_file(src, fname, rev)
        if cached is not None:
            return cached.read_bytes(), True
        if not read_hub:
            return None, False
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

        return Path(hf_hub_download(src, fname, revision=rev)).read_bytes(), True
    except EntryNotFoundError:
        return None, True
    except (ImportError, LocalEntryNotFoundError, OSError):
        return None, False


def _vocabulary(fname: str, raw: bytes) -> Any:
    """The part of a tokenizer file that decides token ids."""
    if not fname.endswith(".json") or fname == "vocab.json":
        return raw
    doc = json.loads(raw.decode("utf-8"))
    if not isinstance(doc, dict):
        raise ValueError(f"{fname} is not a JSON object")
    if fname == "added_tokens.json":
        return doc
    if fname == "tokenizer_config.json":
        return doc.get("added_tokens_decoder") or {}
    model = doc.get("model") or {}
    return doc.get("added_tokens"), model.get("vocab"), model.get("merges")


def mlx_peft_ineligible_reason(
    base_spec: str,
    adapter_dir: Path | None = None,
    *,
    read_hub: bool = True,
    check_platform: bool = True,
) -> str | None:
    if check_platform and (sys.platform != "darwin" or platform.machine() != "arm64"):
        return "Native MLX execution requires Apple Silicon macOS."
    if check_platform and importlib.util.find_spec("mlx_lm") is None:
        return "mlx-lm is not installed."
    from actuator.adapters.mlx import _config, model_mlx_ineligible

    base_text = str(base_spec or "").strip()
    if not base_text:
        return "Base model specifier is empty."
    src = hub_source(base_text)[0]
    if (
        is_gguf_source(base_text)
        or src.lower().endswith(".gguf")
        or Path(src).expanduser().is_file()
    ):
        return f"Base model {base_text} is a GGUF/file source unsupported by mlx-lm."
    if adapter_dir is not None:
        adp = Path(adapter_dir)
        if is_peft_adapter_dir(adp):
            reason = peft_adapter_mlx_ineligible_reason(adp)
            if reason:
                return reason
        elif not is_mlx_adapter_dir(adp):
            return f"{adp} is neither a PEFT nor an MLX adapter directory."
    try:
        cfg = _config(base_text, read_hub=read_hub)
        if cfg is None:
            return f"Base model {base_text} has no readable config.json."
        non_mlx = has_non_mlx_quantization(cfg)
        if non_mlx:
            return f"Base model {base_text} uses non-MLX quantization ({non_mlx})."
        problem = model_mlx_ineligible(base_text, read_hub=read_hub, config=cfg)
        if problem:
            return problem
    except (OSError, ValueError, ActuatorRefusal) as exc:
        return str(exc)
    if adapter_dir is None:
        return None
    for fname, opt_base in _VOCAB_FILES:
        af = adp / fname
        if not af.is_file():
            continue
        try:
            araw = af.read_bytes()
            aval = _vocabulary(fname, araw)
        except (OSError, UnicodeDecodeError, ValueError):
            return f"Adapter {adp} has unreadable {fname}."
        if opt_base and not aval:
            continue
        braw, ok = _read_base_bytes(base_text, fname, read_hub=read_hub)
        if not ok or (not opt_base and braw is None):
            return f"Adapter {adp} {fname} cannot be verified against {base_text}."
        if braw == araw:
            continue
        try:
            bval = {} if braw is None else _vocabulary(fname, braw)
        except (UnicodeDecodeError, ValueError):
            return f"Base model {base_text} has unreadable {fname}."
        if aval != bval:
            return f"Adapter {adp} modifies {fname} relative to {base_text}; use TRL."
    return None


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
    """Convert an MLX adapter folder to a standard PEFT adapter checked against its base model."""
    import mlx.core as mx

    from actuator.adapters.loading import write_adapter_config

    weights = Path(mlx_adapter_dir) / "adapters.safetensors"
    if not weights.is_file():
        raise ActuatorRefusal(f"MLX adapter weights not found at {weights}. Nothing was exported.")
    if num_layers is None:
        config = read_json(Path(mlx_adapter_dir) / "adapter_config.json") or {}
        num_layers = int(config.get("num_layers") or -1)
    tensors = mx.load(str(weights))
    shapes = base_tensor_shapes(base_model_dir)
    if not tensors or not shapes:
        raise ActuatorRefusal(
            f"Empty adapter or unreadable base headers ({base_model_dir}). Nothing was exported."
        )
    unexpected = sorted(k for k in tensors if not k.endswith((".lora_a", ".lora_b")))
    if unexpected:
        raise ActuatorRefusal(
            f"Non-LoRA tensor(s) ({', '.join(unexpected[:4])}) for "
            f"{spec or base_model_id}. Nothing was exported."
        )
    converted: dict[str, Any] = {}
    errors: list[str] = []
    adapted = sorted({name.rpartition(".")[0] for name in tensors})
    for module in adapted:
        down = tensors.get(f"{module}.lora_a")
        up = tensors.get(f"{module}.lora_b")
        base = shapes.get(f"{module}.weight", ())
        if down is None or up is None or len(base) != 2:
            errors.append(f"{module} (unpaired or missing 2D {module}.weight)")
        elif down.shape != (base[1], lora_r) or up.shape != (lora_r, base[0]):
            errors.append(f"{module} ({down.shape}/{up.shape} != {base}, r={lora_r})")
        else:
            name = f"base_model.model.{module}"
            converted[f"{name}.lora_A.weight"] = down.T
            converted[f"{name}.lora_B.weight"] = up.T
    if errors:
        raise ActuatorRefusal(
            f"MLX adapter layout mismatch ({'; '.join(errors[:4])}). Nothing was exported."
        )
    targets = sorted({module.rsplit(".", 1)[-1] for module in adapted})
    layers = None
    if num_layers > 0:
        bcfg = read_json(Path(base_model_dir) / "config.json") or {}
        total = text_config(bcfg).get("num_hidden_layers") or (
            max((int(m.group(1)) for m in map(_LAYER_RE.search, shapes) if m), default=-1) + 1
        )
        if num_layers > total:
            raise ActuatorRefusal(
                f"Invalid num_layers={num_layers} (total={total}). Nothing was exported."
            )
        layers = list(range(total - num_layers, total))
    with atomic_stage_dir(out_dir) as staged:
        mx.save_safetensors(str(staged / "adapter_model.safetensors"), converted, {"format": "pt"})
        config = write_adapter_config(
            staged,
            str(base_model_id),
            rank=int(lora_r),
            targets=targets,
            lora_alpha=int(lora_alpha) if float(lora_alpha).is_integer() else float(lora_alpha),
            lora_dropout=float(lora_dropout),
            layers_to_transform=layers,
        )
        tokenizer_files = overlay_adapter_tokenizer(Path(base_model_dir), staged)
    return {
        "adapter_config": config,
        "adapted_modules": len(adapted),
        "target_modules": targets,
        "layers_to_transform": layers,
        "tokenizer_files": tokenizer_files,
    }


def peft_to_mlx_adapter(peft_adapter_dir: Path, out_dir: Path) -> Path:
    """Convert a standard PEFT LoRA adapter folder into an MLX adapter folder."""
    import mlx.core as mx

    folder = Path(peft_adapter_dir)
    reason = peft_adapter_mlx_ineligible_reason(folder)
    if reason:
        raise ActuatorRefusal(reason)
    cfg = read_json(folder / "adapter_config.json") or {}
    pairs, _ = extract_lora_pairs(mx.load(str(folder / "adapter_model.safetensors")), source=folder)
    converted: dict[str, Any] = {}
    adapted: list[str] = []
    for module, (_, a, b) in pairs.items():
        clean = strip_peft_prefix(module)
        adapted.append(clean)
        converted[f"{clean}.lora_a"] = a.T
        converted[f"{clean}.lora_b"] = b.T
    rank, _, scale = resolve_lora_scale("", cfg, int(cfg["r"]))
    parameters = {
        "rank": rank,
        "scale": scale,
        "dropout": float(cfg.get("lora_dropout") or 0.0),
        "keys": adapted,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_dir / "adapters.safetensors"), converted)
    atomic_write_json(
        out_dir / "adapter_config.json",
        {"fine_tune_type": "lora", "num_layers": -1, "lora_parameters": parameters},
    )
    return out_dir


def fuse_peft_adapter_mlx(
    base_model_dir: Path, peft_adapter_dir: Path, out_dir: Path, *, spec: str = ""
) -> Path:
    """Fuse a PEFT LoRA adapter onto its 16-bit base model with ``mlx_lm fuse --dequantize``."""
    from actuator.adapters.mlx import fuse_adapter

    base = Path(base_model_dir)
    adapter = Path(peft_adapter_dir)
    reason = mlx_peft_ineligible_reason(str(base), adapter, read_hub=False, check_platform=False)
    if reason:
        raise ActuatorRefusal(f"{reason} Nothing was exported.")
    with (
        atomic_stage_dir(out_dir) as staged,
        tempfile.TemporaryDirectory(prefix="actuator-mlx-fuse-") as scratch,
    ):
        converted = peft_to_mlx_adapter(adapter, Path(scratch) / "mlx-adapter")
        fuse_adapter(base, converted, staged, spec=spec or str(base))
        overlay_adapter_tokenizer(adapter, staged)
    return Path(out_dir)
