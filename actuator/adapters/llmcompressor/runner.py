"""The program llm-compressor's own environment runs: quantize, rotate or prune (stdlib at import)."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REFUSED = 2
MAX_LENGTH = 2048
QUIP_BLOCK_SIZE = 128
VALID_ACTIONS = ("quantize", "rotate", "prune")
VALID_PRE_TRANSFORMS = ("none", "spinquant", "smoothquant", "awq", "quip")
VALID_ALGORITHMS = ("rtn", "gptq", "autoround")
VALID_KV_QUANTS = ("none", "fp8")
_NVFP4 = frozenset({"NVFP4", "NVFP4A16"})
_MXFP = frozenset({"MXFP4", "MXFP4A16", "MXFP4XFP8", "MXFP6A16", "MXFP6A8", "MXFP8", "MXFP8A16"})
_EXPERT_COUNTS = ("num_experts", "num_local_experts", "moe_num_experts", "n_routed_experts")
_ROUTERS = frozenset({"router", "shared_expert_gate", "ffn_gate_inp", "router_gate", "moe_gate"})
_MOE_PARENTS = ("mlp", "moe", "feed_forward", "ffn")
_FUSED_QKV = frozenset({"qkv_proj", "c_attn", "query_key_value", "wqkv"})
_MLA_KV = frozenset({"kv_a_proj_with_mqa", "kv_a_proj", "kv_b_proj"})
_MODIFIERS = {
    "rtn": ("quantization", "QuantizationModifier"),
    "gptq": ("gptq", "GPTQModifier"),
    "autoround": ("autoround", "AutoRoundModifier"),
    "spinquant": ("transform.spinquant", "SpinQuantModifier"),
    "smoothquant": ("transform.smoothquant", "SmoothQuantModifier"),
    "awq": ("transform.awq", "AWQModifier"),
    "quip": ("transform.quip", "QuIPModifier"),
    "reap": ("pruning.reap", "REAPPruningModifier"),
}
_LAYER_INDEX = re.compile(r"(?<=\.)\d+(?=\.)")


class _Refuse(Exception):
    pass


def _modifier(name: str, **kwargs: Any) -> Any:
    module, cls = _MODIFIERS[name]
    return getattr(importlib.import_module(f"llmcompressor.modifiers.{module}"), cls)(**kwargs)


def _is_pow2(v: int) -> bool:
    return v > 0 and (v & (v - 1)) == 0


def _norm_kv(kv: str | None) -> str:
    name = str(kv or "").strip().lower()
    return "none" if name in ("", "f16", "bf16") else name


class _Shape:
    """What the refusals and block sizes read from a model's config."""

    def __init__(self, config: Any) -> None:
        whole = dict(config if isinstance(config, Mapping) else config.to_dict())
        self.text = dict(whole.get("text_config") or whole)
        self.hidden = self._count("hidden_size")
        self.heads = self._count("num_attention_heads")
        self.head_dim = self._count("head_dim")
        if not self.head_dim and self.hidden and self.heads and self.hidden % self.heads == 0:
            self.head_dim = self.hidden // self.heads
        self.mla = self.text.get("kv_lora_rank") is not None
        self.moe = any(
            any((self._count(k, of) or 0) > 1 for k in _EXPERT_COUNTS)
            or self._count("num_experts_per_tok", of)
            for of in (whole, self.text)
        )

    def _count(self, key: str, of: Mapping[str, Any] | None = None) -> int | None:
        value = (self.text if of is None else of).get(key)
        return value if isinstance(value, int) and value > 0 else None

    def widths(self) -> set[int]:
        keys = ("intermediate_size", "moe_intermediate_size", "shared_expert_intermediate_size")
        found = {self.hidden, *(self._count(k) for k in keys)}
        if self.heads and self.head_dim:
            found.add(self.heads * self.head_dim)
        return {w for w in found if w}


def _spinquant_transform(
    shape: _Shape, asked: int | None, rotations: Sequence[str], scheme: str = ""
) -> dict[str, Any]:
    """SpinQuant's transform arguments: ``asked`` checked, or the largest Hadamard block the
    hidden size, the heads (R2 rotates them) and the scheme's group size all take."""
    align = 16 if scheme in _NVFP4 else (32 if scheme in _MXFP else 1)
    head = shape.head_dim if "R2" in rotations else None
    if asked is not None:
        if asked <= 0:
            raise _Refuse(f"--block-size must be positive, got {asked}.")
        for name, size in (("hidden_size", shape.hidden), ("head_dim", head)):
            if size and size % asked:
                raise _Refuse(f"--block-size {asked} does not divide {name} {size}")
        if asked % align:
            raise _Refuse(f"--block-size {asked} must be a multiple of {align} for {scheme}")
        block = asked
    else:
        shared = math.gcd(shape.hidden or 0, head or 0)
        block = shared & -shared if shape.hidden else 0
    exact = _is_pow2(block) and (head is None or _is_pow2(head))
    if asked is None and (not exact or block < max(2, align)):
        return {"transform_block_size": None, "transform_type": "random-hadamard"}
    kind = "hadamard" if exact else "random-hadamard"
    return {"transform_block_size": block, "transform_type": kind}


def _kv_refusal(shape: _Shape, model: Any = None) -> str | None:
    """Why ``--kv-quant fp8`` cannot run on this model; without ``model``, from the config alone."""
    if shape.mla:
        return "--kv-quant fp8 unsupported on MLA models (kv_lora_rank set)."
    if model is None:
        return None
    leaves = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    mla = sorted(leaves & _MLA_KV)
    if mla:
        return f"--kv-quant fp8 unsupported on MLA models ({', '.join(mla)})."
    if {"k_proj", "v_proj"} <= leaves:
        return None
    fused = sorted(leaf for leaf in leaves if leaf.lower() in _FUSED_QKV)
    why = f"fused: {', '.join(fused)}" if fused else "missing"
    return f"--kv-quant fp8 requires separate k_proj/v_proj ({why})."


def _ignored(model: Any, moe: bool, extra: Sequence[str]) -> list[str]:
    """``lm_head``, every MoE router (one pattern across layers), and the caller's own names."""
    modules = [(name, type(mod).__name__) for name, mod in model.named_modules() if name]
    moe = moe or any("MoE" in c or "Expert" in c or ".experts" in n for n, c in modules)
    found = ["lm_head"]
    for name, cls in modules:
        *_, parent, leaf = ("", *name.lower().split("."))
        if (
            leaf in _ROUTERS
            or (leaf == "gate" and (moe or any(p in parent for p in _MOE_PARENTS)))
            or any(t in cls.lower() for t in ("router", "topk", "moegate"))
        ):
            parts = map(re.escape, _LAYER_INDEX.sub("*", name).split("*"))
            found.append("re:^" + r"\d+".join(parts) + "$")
    return list(dict.fromkeys([*found, *extra]))


def strip_quantization_config(out_dir: Path) -> None:
    """Drop the source's ``quantization_config`` from a checkpoint written unquantized."""
    path = out_dir / "config.json"
    if not path.is_file():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    for scope in (data, data.get("text_config") or {}):
        for key in ("quantization_config", "compression_version"):
            scope.pop(key, None)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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
    """The command line that runs this file under llm-compressor's ``python``."""
    if out is None or action not in VALID_ACTIONS or (action == "quantize" and not scheme):
        raise ValueError(f"Invalid runner args: action={action!r}, scheme={scheme!r}, out={out!r}")
    rotated = rotations if isinstance(rotations, str) else ",".join(rotations or ())
    line = [str(python), str(Path(__file__).resolve())]
    for flag, val, default in (
        ("--action", action, "quantize"),
        ("--model", model, None),
        ("--scheme", scheme, None),
        ("--out", out, None),
        ("--calibration", calibration, None),
        ("--pre-transform", pre_transform, "none"),
        ("--algorithm", algorithm, "rtn"),
        ("--kv-quant", _norm_kv(kv_quant), "none"),
        ("--block-size", block_size, None),
        ("--rotations", rotated, ""),
        ("--keep-ratio", keep_ratio, None),
        *(("--ignore-extra", pattern, None) for pattern in ignore_extra or ()),
    ):
        if val != default:
            line += [flag, str(val)]
    return line


def _oneshot(model: Any, tok: Any, recipe: Any, calibration: str | None, **extra: Any) -> None:
    from llmcompressor import oneshot

    kwargs = {"model": model, "tokenizer": tok, "recipe": recipe, **extra}
    if calibration is None:
        oneshot(**kwargs)
        return
    lines = Path(calibration).read_text(encoding="utf-8").splitlines()
    texts = [json.loads(line)["text"] for line in lines if line.strip()]
    with tempfile.TemporaryDirectory(prefix="actuator-calibration-") as rows:
        with open(Path(rows) / "train.json", "w", encoding="utf-8") as f:
            for text in texts:
                ids = tok(text, add_special_tokens=False, truncation=True, max_length=MAX_LENGTH)
                f.write(json.dumps(dict(ids)) + "\n")
        oneshot(
            **kwargs,
            dataset="json",
            dataset_path=rows,
            splits="train",
            max_seq_length=MAX_LENGTH,
            num_calibration_samples=len(texts),
        )


def _load(path: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(path, dtype="auto")
    if model.dtype == torch.float32:  # the packed formats unpack to 16 bits beside these weights
        model = model.to(torch.bfloat16)
    return model, AutoTokenizer.from_pretrained(path)


def _rotate(args: argparse.Namespace, disk: dict[str, Any]) -> None:
    rotations = list(dict.fromkeys(r.strip().upper() for r in args.rotations.split(",") if r))
    if not rotations or not set(rotations) <= {"R1", "R2"}:
        raise _Refuse(f"--rotations must be a subset of r1,r2; got {args.rotations!r}.")
    from compressed_tensors.entrypoints.convert.convert_checkpoint import convert_checkpoint
    from llmcompressor.entrypoints.model_free.spinquant import SpinQuantConverter

    shape = _Shape(disk)
    if shape.mla:
        rotations = ["R1"]
    converter = SpinQuantConverter.from_pretrained(
        args.model,
        rotations=tuple(rotations),
        **_spinquant_transform(shape, args.block_size, rotations),
    )
    convert_checkpoint(model_stub=args.model, save_directory=args.out, converter=[converter])
    strip_quantization_config(Path(args.out))


def _prune(args: argparse.Namespace, disk: dict[str, Any]) -> None:
    if args.keep_ratio is None or not (0.0 < args.keep_ratio < 1.0):
        raise _Refuse(f"--keep-ratio must be strictly between 0 and 1, got {args.keep_ratio}.")
    if args.calibration is None:
        raise _Refuse("REAP MoE pruning requires --calibration FILE.")
    from llmcompressor.modeling import repack_moe

    sparsity = round(1.0 - args.keep_ratio, 10)
    recipe = _modifier("reap", sparsity=sparsity, ignore=args.ignore_extra)
    model, tok = _load(args.model)
    if not _Shape(model.config).moe:
        raise _Refuse("REAP expert pruning only applies to MoE models.")
    _oneshot(model, tok, recipe, args.calibration, moe_calibrate_all_experts=False)
    repack_moe(model)
    for mod in model.modules():
        if getattr(mod, "novices", None) is not None and mod.novices.numel() == 0:
            del mod.novices
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    if "quantization_config" not in disk:
        strip_quantization_config(Path(args.out))


def _quantize(args: argparse.Namespace, disk: dict[str, Any]) -> None:
    if not args.scheme:
        raise _Refuse("--scheme is required for --action quantize.")
    shape = _Shape(disk)
    if args.pre_transform == "quip":
        block = args.block_size or QUIP_BLOCK_SIZE
        widths = shape.widths()
        misfit = sorted(w for w in widths if w % block)
        if misfit:
            shared = math.gcd(*widths)
            fits = min(shared & -shared, QUIP_BLOCK_SIZE)
            fix = f"pass --block-size {fits}" if fits >= 16 else "choose another --pre-transform"
            if fits == QUIP_BLOCK_SIZE:
                fix = f"omit --block-size ({QUIP_BLOCK_SIZE})"
            raise _Refuse(
                f"quip block {block} does not divide {', '.join(map(str, misfit))}: {fix}."
            )
    if args.kv_quant == "fp8":
        kv_err = _kv_refusal(shape)
        if kv_err:
            raise _Refuse(kv_err)
    args.scheme = args.scheme.upper()
    probe = _modifier("rtn", targets="Linear", scheme=args.scheme, ignore=["lm_head"])
    calibrated = (
        getattr(probe, "requires_calibration_data", False)
        or args.algorithm in ("gptq", "autoround")
        or args.pre_transform in ("smoothquant", "awq")
        or args.kv_quant == "fp8"
    )
    if calibrated and args.calibration is None:
        how = f"{args.scheme} ({args.pre_transform}/{args.algorithm})"
        raise _Refuse(f"{how} requires --calibration FILE.")
    model, tok = _load(args.model)
    shape = _Shape(model.config)  # config.json leaves out what its class has as a default
    kwargs: dict[str, Any] = {"targets": "Linear", "scheme": args.scheme}
    if args.kv_quant == "fp8":
        kv_err = _kv_refusal(shape, model)
        if kv_err:
            raise _Refuse(kv_err)
        from compressed_tensors.quantization import QuantizationArgs

        kwargs["kv_cache_scheme"] = QuantizationArgs(
            num_bits=8, type="float", strategy="tensor", symmetric=True, dynamic=False
        )
    ignore = _ignored(model, shape.moe, args.ignore_extra)
    kwargs["ignore"] = ignore
    name = args.pre_transform
    fixed: dict[str, Any] = {"learnable": False, "randomize": False}
    if name == "spinquant":
        rotations = ["R1"] if shape.mla else ["R1", "R2"]
        fixed |= _spinquant_transform(shape, args.block_size, rotations, args.scheme)
        recipe = [_modifier(name, rotations=rotations, **fixed)]
    elif name == "smoothquant":
        recipe = [_modifier(name, smoothing_strength=0.5, ignore=ignore)]
    elif name == "quip":
        block = args.block_size or QUIP_BLOCK_SIZE
        kind = "hadamard" if _is_pow2(block) else "random-hadamard"
        fixed.update(transform_type=kind, transform_block_size=block)
        recipe = [_modifier(name, rotations=["v"], ignore=ignore, **fixed)]
    else:
        recipe = [_modifier(name)] if name == "awq" else []
    recipe.append(_modifier(args.algorithm, **kwargs))
    calibration = args.calibration if calibrated else None
    _oneshot(model, tok, recipe, calibration, output_dir=args.out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Quantize, rotate or prune a model for vLLM.")
    p.add_argument("--action", default="quantize", choices=VALID_ACTIONS)
    p.add_argument("--model", required=True)
    p.add_argument("--scheme")
    p.add_argument("--out", required=True)
    p.add_argument("--calibration")
    p.add_argument("--pre-transform", default="none", choices=VALID_PRE_TRANSFORMS)
    p.add_argument("--algorithm", default="rtn", choices=VALID_ALGORITHMS)
    p.add_argument("--kv-quant", default="none", type=_norm_kv, choices=VALID_KV_QUANTS)
    p.add_argument("--block-size", type=int)
    p.add_argument("--ignore-extra", action="append", default=[])
    p.add_argument("--rotations", default="r1,r2")
    p.add_argument("--keep-ratio", type=float)
    args = p.parse_args(argv)
    args.ignore_extra = [n.strip() for e in args.ignore_extra for n in e.split(",") if n.strip()]
    config = Path(args.model) / "config.json"
    disk = json.loads(config.read_text(encoding="utf-8")) if config.is_file() else {}
    try:
        {"quantize": _quantize, "rotate": _rotate, "prune": _prune}[args.action](args, disk)
    except (_Refuse, ImportError, ValueError, NotImplementedError) as exc:
        print(str(exc), file=sys.stderr)
        return REFUSED
    return 0


if __name__ == "__main__":
    sys.exit(main())
