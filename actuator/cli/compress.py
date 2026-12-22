"""``actuator compress {rotate|prune|prune-gguf|slice-mlp|trim-vocab|recover|compose-prompts}``.

``COMMAND``/``HELP``/``add_arguments``/``run`` register under ``More commands`` in
``actuator/cli/_main.py``. Covers offline SpinQuant rotation, REAP MoE pruning,
pure-GGUF structural MoE pruning / Wanda MLP slicing / Rule-P/L/U vocabulary trimming
(writing ``vocab_trim_meta.json`` alongside ``compress.json``), EoRA recovery adapters,
and zero-torch CSPD soft-prompt composition.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.cli._render import labelled
from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json

__all__ = ["COMMAND", "HELP", "add_arguments", "execute_compress", "run"]

COMMAND = "compress"
HELP = (
    "weight rotation, MoE pruning, MLP slicing, vocab trimming, EoRA recovery, and "
    "soft-prompt composition"
)


def _add_hf_compress_parsers(sub: Any) -> None:
    rot = sub.add_parser(
        "rotate",
        help="apply offline orthogonal weight rotation (SpinQuant R1/R2) to a 16-bit model",
    )
    rot.add_argument("model", help="a 16-bit HF model directory, run directory, or HF Hub ID")
    rot.add_argument("--out", required=True, metavar="DIR", help="a new or empty directory")
    rot.add_argument(
        "--rotations",
        default="r1,r2",
        metavar="LIST",
        help="comma-separated rotations: r1, r2, or r1,r2",
    )
    rot.add_argument(
        "--block-size",
        type=int,
        default=None,
        metavar="INT",
        help="optional Hadamard block size (default: auto)",
    )
    rot.add_argument(
        "--export-anyway",
        action="store_true",
        help="allow transforming a model whose run gate blocked export",
    )

    prn = sub.add_parser(
        "prune", help="apply structural MoE expert pruning (REAP) to a 16-bit MoE model"
    )
    prn.add_argument("model", help="a 16-bit HF MoE model directory, run directory, or HF Hub ID")
    prn.add_argument("--out", required=True, metavar="DIR", help="a new or empty directory")
    prn.add_argument(
        "--method",
        default="reap",
        choices=("reap",),
        help="MoE expert pruning method (default: reap)",
    )
    prn.add_argument(
        "--keep-ratio",
        type=float,
        default=0.75,
        metavar="FLOAT",
        help="fraction of MoE experts to keep in (0, 1)",
    )
    prn.add_argument(
        "--calibration-data",
        default=None,
        metavar="FILE",
        help="calibration rows file (JSONL, JSON, CSV, Parquet, TXT)",
    )
    prn.add_argument(
        "--calibration-mode",
        default="full",
        choices=("full", "assistant-dense"),
        help="calibration mode: full or assistant-dense",
    )
    prn.add_argument(
        "--calibration-mix",
        type=float,
        default=0.3,
        metavar="RATIO",
        help="general-domain anchor blend ratio (default: 0.3)",
    )
    prn.add_argument(
        "--export-anyway",
        action="store_true",
        help="allow transforming a model whose run gate blocked export",
    )

    rec = sub.add_parser(
        "recover",
        help=(
            "build a training-free EoRA recovery LoRA adapter for a quantized "
            "compressed-tensors model"
        ),
    )
    rec.add_argument(
        "quantized",
        metavar="QUANTIZED",
        help="quantized compressed-tensors HF checkpoint directory",
    )
    rec.add_argument(
        "--against", required=True, metavar="BASE_16BIT", help="paired 16-bit reference HF model"
    )
    rec.add_argument(
        "--method",
        default="eora",
        choices=("eora",),
        help="post-quantization recovery method (default: eora)",
    )
    rec.add_argument(
        "--rank",
        type=int,
        default=64,
        metavar="INT",
        help="LoRA recovery adapter rank (default: 64)",
    )
    rec.add_argument(
        "--tikhonov",
        type=float,
        default=1e-4,
        metavar="FLOAT",
        help="Tikhonov damping lambda (default: 1e-4)",
    )
    rec.add_argument(
        "--calibration-data",
        default=None,
        metavar="FILE",
        help="calibration rows file (JSONL, JSON, TXT)",
    )
    rec.add_argument(
        "--max-samples",
        type=int,
        default=64,
        metavar="INT",
        help="maximum calibration samples (default: 64)",
    )
    rec.add_argument(
        "--max-seq-len",
        type=int,
        default=1024,
        metavar="INT",
        help="max sequence length per sample (default: 1024)",
    )
    rec.add_argument(
        "--export-anyway",
        action="store_true",
        help="allow transforming a model whose run gate blocked export",
    )
    rec.add_argument(
        "--dry-run",
        action="store_true",
        help="validate compatibility and print the recovery plan without writing",
    )
    rec.add_argument(
        "--json", dest="as_json", action="store_true", help="emit structured JSON output"
    )
    rec.add_argument("--out", required=True, metavar="DIR", help="a new or empty output directory")


def _add_gguf_and_prompt_parsers(sub: Any) -> None:
    def _add_common_gguf(p: Any, *, with_judge: bool) -> None:
        if with_judge:
            p.add_argument(
                "--imatrix",
                default=None,
                metavar="FILE",
                help="companion imatrix.gguf for activation-weighted ranking",
            )
            p.add_argument(
                "--max-kld",
                type=float,
                default=None,
                metavar="FLOAT",
                help="max allowed mean KLD against source GGUF (default: 0.05)",
            )
            p.add_argument(
                "--judge-data",
                default=None,
                metavar="FILE",
                help="held-out .txt/.json/.jsonl file for post-cut KLD judgement",
            )
            p.add_argument(
                "--allow-unverified", action="store_true", help="skip post-cut KLD judgement"
            )
        p.add_argument(
            "--dry-run",
            action="store_true",
            help="validate compatibility and print execution plan without writing",
        )
        p.add_argument(
            "--json", dest="as_json", action="store_true", help="emit structured JSON output"
        )
        p.add_argument(
            "--out", required=True, metavar="PATH", help="output directory or .gguf file path"
        )

    pg = sub.add_parser(
        "prune-gguf",
        help="physically prune routed MoE experts directly on an unquantized 16-bit GGUF",
    )
    pg.add_argument(
        "model", metavar="MODEL.gguf", help="path to an unquantized 16-bit MoE GGUF file"
    )
    pg.add_argument(
        "--experts",
        dest="prune_experts",
        type=int,
        required=True,
        metavar="K",
        help="routed MoE experts to keep per layer",
    )
    _add_common_gguf(pg, with_judge=True)

    sm = sub.add_parser(
        "slice-mlp", help="Wanda per-layer MLP width slicing directly on an unquantized 16-bit GGUF"
    )
    sm.add_argument(
        "model", metavar="MODEL.gguf", help="path to an unquantized 16-bit dense GGUF file"
    )
    sm.add_argument(
        "--width",
        dest="slice_mlp",
        required=True,
        metavar="W",
        help="target MLP width: integer, JSON mapping, or JSON file path",
    )
    sm.add_argument(
        "--allow-custom-runtime",
        action="store_true",
        help="opt into transforms requiring a non-stock runtime",
    )
    _add_common_gguf(sm, with_judge=True)

    tv = sub.add_parser(
        "trim-vocab",
        help="Rule-P/L/U vocabulary trimming on a quantized GGUF (byte-exact kept rows)",
    )
    tv.add_argument("model", metavar="MODEL.gguf", help="path to a quantized GGUF file")
    tv.add_argument(
        "--vocab",
        dest="trim_vocab",
        required=True,
        metavar="K|auto",
        help="target vocabulary size ('auto' or positive integer)",
    )
    tv.add_argument(
        "--data",
        default=None,
        metavar="FILE",
        help="optional frequency corpus file (.jsonl, .json, or .txt)",
    )
    _add_common_gguf(tv, with_judge=False)

    cp = sub.add_parser(
        "compose-prompts",
        help="concatenate compatible CSPD soft-prompt cartridge bundles [P_1; ...; P_N]",
    )
    cp.add_argument(
        "bundles",
        nargs="+",
        metavar="BUNDLE_DIR",
        help="two or more cartridge bundle directories in exact order",
    )
    cp.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help="output directory for the composed cartridge_bundle",
    )
    cp.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        metavar="INT",
        help="override base model context length",
    )
    cp.add_argument(
        "--min-remaining-context",
        type=int,
        default=512,
        metavar="INT",
        help="minimum remaining context tokens (default: 512)",
    )
    cp.add_argument(
        "--base-model-fingerprint",
        default=None,
        metavar="SHA256",
        help="expected base_model_fingerprint SHA-256",
    )
    cp.add_argument(
        "--model-config", default=None, metavar="PATH", help="base model directory or config.json"
    )
    cp.add_argument(
        "--dry-run",
        action="store_true",
        help="verify fingerprints and context budget without writing",
    )
    cp.add_argument(
        "--json", dest="as_json", action="store_true", help="emit structured JSON output"
    )


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="compress_command", required=True)
    _add_hf_compress_parsers(sub)
    _add_gguf_and_prompt_parsers(sub)


def _resolve_input_model(
    raw_model: str, *, export_anyway: bool
) -> tuple[str, Path | None, bool, bool]:
    from actuator.actuators import quantize

    if quantize.is_hub_repo_id(raw_model):
        return raw_model, None, True, False
    candidate = Path(raw_model).expanduser()
    run_dir = None
    blocked = False
    if (candidate / "receipt.json").is_file():
        run_dir = candidate
        found = quantize.kept_model(candidate)
        if found is None:
            raise ActuatorRefusal(
                (
                    f"The run in {candidate} kept no model to transform (`actuator explain "
                    f"{candidate}`). Nothing was written."
                )
            )
        candidate, blocked = found
        if blocked:
            quantize.refuse_held(run_dir, candidate, export_anyway=export_anyway)
    else:
        held = quantize.held_back_by(candidate)
        if held is not None:
            run_dir = held
            blocked = True
            quantize.refuse_held(held, candidate, export_anyway=export_anyway)
    return str(candidate), run_dir, False, blocked


def _check_out(out: Path) -> None:
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            (
                f"--out {out} already exists and is not an empty directory; pass a new --out. "
                "Nothing was written."
            )
        )


def _run_rotate(args: Any) -> int:
    from actuator.actuators import quantize
    from actuator.recipes import compat

    out = Path(args.out)
    _check_out(out)
    export_anyway = bool(getattr(args, "export_anyway", False))
    inspect_target, _, is_hub, _ = _resolve_input_model(
        str(args.model), export_anyway=export_anyway
    )
    rot_items = tuple(p.strip().lower() for p in str(args.rotations).split(",") if p.strip())
    if not rot_items or not set(rot_items) <= {"r1", "r2"}:
        raise ActuatorRefusal(
            (
                "--rotations must be a comma-separated subset of r1,r2; got "
                f"{args.rotations!r}. Nothing was written."
            )
        )
    traits = compat.inspect_model_traits(inspect_target, allow_hub=True)
    report = compat.validate_block(
        "rotate",
        traits,
        options={
            "rotations": rot_items,
            "block_size": args.block_size if args.block_size is not None else "auto",
        },
        export_anyway=export_anyway,
    )
    report.raise_if_incompatible()
    for issue in report.issues:
        if issue.state == "degraded":
            print(f"  warning [{issue.block}]: {issue.message} ({issue.remedy})", file=sys.stderr)
    model_path = quantize.resolve_model_source(inspect_target) if is_hub else Path(inspect_target)
    if not (model_path / "config.json").is_file():
        raise ActuatorRefusal(
            (
                f"{model_path} is not a 16-bit Hugging Face model directory (missing "
                "config.json). Nothing was written."
            )
        )
    if out.exists():
        out.rmdir()
    artifact = quantize.rotate(model_path, out, rotations=rot_items, block_size=args.block_size)
    for line in [
        *labelled("Saved", [f"{artifact.path} (16-bit SpinQuant-rotated checkpoint)"]),
        *labelled("Next", [f"actuator export {artifact.path} --vllm FP8_DYNAMIC --out <dir>"]),
    ]:
        print(line)
    return 0


def _run_prune(args: Any) -> int:
    from actuator.actuators import quantize
    from actuator.recipes import compat

    out = Path(args.out)
    _check_out(out)
    export_anyway = bool(getattr(args, "export_anyway", False))
    inspect_target, run_dir, is_hub, _ = _resolve_input_model(
        str(args.model), export_anyway=export_anyway
    )
    cal_data = getattr(args, "calibration_data", None)
    if (cal_data is None) and (run_dir is not None):
        rows = quantize.training_rows(run_dir)
        if rows is not None:
            cal_data = str(rows)
    traits = compat.inspect_model_traits(inspect_target, allow_hub=True)
    report = compat.validate_block(
        "prune",
        traits,
        options={
            "method": args.method,
            "keep_ratio": args.keep_ratio,
            "calibration_data": cal_data,
        },
        export_anyway=export_anyway,
        calibration_data=cal_data,
    )
    report.raise_if_incompatible()
    for issue in report.issues:
        if issue.state == "degraded":
            print(f"  warning [{issue.block}]: {issue.message} ({issue.remedy})", file=sys.stderr)
    model_path = quantize.resolve_model_source(inspect_target) if is_hub else Path(inspect_target)
    if not (model_path / "config.json").is_file():
        raise ActuatorRefusal(
            (
                f"{model_path} is not a 16-bit Hugging Face MoE model directory (missing "
                "config.json). Nothing was written."
            )
        )
    if out.exists():
        out.rmdir()
    artifact = quantize.prune(
        model_path,
        out,
        method=args.method,
        keep_ratio=args.keep_ratio,
        calibration_data=cal_data,
        calibration_mode=getattr(args, "calibration_mode", "full") or "full",
        calibration_mix=float(getattr(args, "calibration_mix", 0.3)),
    )
    for line in [
        *labelled(
            "Saved",
            [f"{artifact.path} (16-bit REAP-pruned MoE checkpoint, keep_ratio={args.keep_ratio})"],
        ),
        *labelled("Next", [f"actuator export {artifact.path} --gguf --out <dir>"]),
    ]:
        print(line)
    return 0


def _inspect_hf_dir_traits(path: Path) -> dict[str, Any]:
    from actuator.recipes import compat

    mt = compat.inspect_model_traits(path, allow_hub=False)
    traits: dict[str, Any] = {
        **({"arch": mt.model_type.strip().lower()} if mt.model_type else {}),
        **({"is_moe": bool(mt.is_moe)} if (mt.config_loaded and not mt.offline_missing) else {}),
    }
    resolved = compat._resolve_local_model_dir(path)
    cfg_path: Path | None = (
        resolved / "config.json" if (resolved / "config.json").is_file() else None
    )
    if cfg_path is None and (resolved / "adapter_config.json").is_file():
        base = (compat._read_json_dict(resolved / "adapter_config.json") or {}).get(
            "base_model_name_or_path"
        )
        if isinstance(base, str) and base:
            bd = Path(base).expanduser()
            if bd.is_dir() and (bd / "config.json").is_file():
                cfg_path = bd / "config.json"
            else:
                try:
                    from huggingface_hub import try_to_load_from_cache

                    repo, rev = compat._split_hub_source(base)
                    cached = try_to_load_from_cache(repo, "config.json", revision=rev)
                    cfg_path = (
                        Path(cached) if isinstance(cached, str) and Path(cached).is_file() else None
                    )
                except (ImportError, OSError):
                    cfg_path = None
    cfg = compat._read_json_dict(cfg_path) if cfg_path is not None else None
    if cfg is None:
        return traits
    sub = (
        cfg.get("text_config")
        if isinstance(cfg.get("text_config"), Mapping)
        else (cfg.get("decoder") if isinstance(cfg.get("decoder"), Mapping) else {})
    )
    tcfg = {**cfg, **sub}
    if "arch" not in traits:
        ra = tcfg.get("model_type") or cfg.get("model_type")
        if (isinstance(ra, str)) and (ra.strip()):
            traits["arch"] = ra.strip().lower()
    for key in ("num_local_experts", "num_experts", "n_routed_experts", "num_routed_experts"):
        v = tcfg.get(key)
        if isinstance(v, int) and not isinstance(v, bool):
            traits["expert_count"] = v
            traits.setdefault("is_moe", v > 1)
            break
    for key in ("num_experts_per_tok", "num_experts_per_token", "top_k_experts"):
        v = tcfg.get(key)
        if isinstance(v, int) and not isinstance(v, bool):
            traits["expert_used_count"] = v
            break
    pn = tcfg.get("ple_ngram_size")
    if isinstance(pn, int) and not isinstance(pn, bool) and pn > 0:
        traits.update({"ple_ngram_size": pn, "has_hashed_ple": True})
    elif bool(tcfg.get("has_hashed_ple")):
        traits["has_hashed_ple"] = True
    return traits


def _inspect_gguf_input(model: str) -> tuple[dict[str, Any], bool, bool]:
    path = Path(model).expanduser()
    if path.is_file() and path.suffix.lower() == ".gguf":
        from actuator.compress._gguf_io import UNQUANTIZED_TYPES, kv_get, read_gguf_header

        hdr = read_gguf_header(path)
        arch = str(kv_get(hdr, "general.architecture", "") or "").strip().lower()
        traits: dict[str, Any] = {"arch": arch} if arch else {}
        ec = kv_get(hdr, f"{arch}.expert_count") if arch else None
        if isinstance(ec, int) and not isinstance(ec, bool):
            traits.update({"expert_count": ec, "is_moe": ec > 0})
        else:
            traits["is_moe"] = any(t.name.endswith("ffn_down_exps.weight") for t in hdr.tensors)
        used = kv_get(hdr, f"{arch}.expert_used_count") if arch else None
        if isinstance(used, int) and not isinstance(used, bool):
            traits["expert_used_count"] = used
        if any(e.key.endswith((".ple.ngram_size", ".ple_ngram_size")) for e in hdr.kv_entries):
            traits["has_hashed_ple"] = True
        quantized = any(
            len(t.dims) >= 2 and t.ggml_type not in UNQUANTIZED_TYPES for t in hdr.tensors
        )
        return traits, True, quantized
    return (_inspect_hf_dir_traits(path), False, False) if path.is_dir() else ({}, False, False)


def _parse_trim_vocab(raw: str | int | None) -> str | int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ActuatorRefusal("--trim-vocab must be 'auto' or a positive integer.")
    if isinstance(raw, int):
        if raw <= 0:
            raise ActuatorRefusal(f"--trim-vocab must be positive, got {raw}.")
        return raw
    text = str(raw).strip().lower()
    if text == "auto":
        return "auto"
    if text.isdigit() and int(text) > 0:
        return int(text)
    raise ActuatorRefusal(
        f"--trim-vocab {raw!r} must be 'auto' or a positive integer (e.g. 32768)."
    )


def _slice_spec_needs_wanda(spec: str | int | Mapping[Any, Any]) -> bool:
    if isinstance(spec, (bool, int)):
        return True
    raw_obj: Any = spec
    if not isinstance(spec, Mapping):
        text = str(spec).strip()
        if text.isdigit():
            return True
        cand = Path(text).expanduser()
        try:
            raw_obj = json.loads(cand.read_text(encoding="utf-8") if cand.is_file() else text)
        except (OSError, ValueError):
            return True
    return (
        isinstance(raw_obj, Mapping)
        and any(isinstance(v, int) and not isinstance(v, bool) for v in raw_obj.values())
        or not isinstance(raw_obj, Mapping)
    )


def _parse_slice_mlp_spec(spec: str | int | Mapping[Any, Any], gguf_path: Path) -> dict[int, Any]:
    from actuator.compress._gguf_io import read_gguf_header

    if isinstance(spec, Mapping):
        raw_obj: Any = dict(spec)
    elif isinstance(spec, int) and not isinstance(spec, bool):
        raw_obj = spec
    else:
        text = str(spec).strip()
        cand = Path(text).expanduser()
        if cand.is_file():
            try:
                raw_obj = json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ActuatorRefusal(f"Could not read --slice-mlp file {cand}: {exc}.") from None
        elif text.isdigit():
            raw_obj = int(text)
        else:
            try:
                raw_obj = json.loads(text)
            except ValueError as exc:
                raise ActuatorRefusal(f"Could not parse --slice-mlp {spec!r}: {exc}.") from None
    if isinstance(raw_obj, int) and not isinstance(raw_obj, bool):
        if raw_obj <= 0:
            raise ActuatorRefusal(f"--slice-mlp width must be positive, got {raw_obj}.")
        hdr = read_gguf_header(gguf_path)
        layers = [
            int(p[1])
            for t in hdr.tensors
            if t.name.startswith("blk.")
            and t.name.endswith(".ffn_down.weight")
            and len(p := t.name.split(".")) >= 3
            and p[1].isdigit()
        ]
        if not layers:
            has_moe = any(
                t.name.startswith("blk.") and t.name.endswith(".ffn_down_exps.weight")
                for t in hdr.tensors
            )
            msg = (
                f"{gguf_path} contains MoE expert MLP layers only; use prune-gguf for MoE."
                if has_moe
                else f"{gguf_path} has no dense MLP ffn_down.weight tensors to slice."
            )
            raise ActuatorRefusal(msg, code="incompatible_block", facts={"path": str(gguf_path)})
        return {idx: raw_obj for idx in sorted(set(layers))}
    if isinstance(raw_obj, Mapping):
        parsed: dict[int, Any] = {}
        for k, v in raw_obj.items():
            try:
                parsed[int(k)] = v
            except (TypeError, ValueError):
                raise ActuatorRefusal(f"--slice-mlp layer key {k!r} must be an integer.") from None
        if not parsed:
            raise ActuatorRefusal("--slice-mlp mapping must not be empty.")
        return parsed
    raise ActuatorRefusal(
        f"--slice-mlp must resolve to a positive integer or mapping, got {type(raw_obj).__name__}."
    )


def _validate_gguf_compress_compat(
    blocks: Sequence[str],
    *,
    traits: Mapping[str, Any],
    host_kind: str,
    allow_custom_runtime: bool,
    prune_experts: int | None,
    slice_mlp: Any,
    trim_vocab: str | int | None,
    imatrix: bool,
    is_quantized: bool,
) -> tuple[list[str], list[str], dict[str, Any]]:
    from actuator.recipes import compat

    chain_fn = getattr(compat, "validate_transform_chain", None)
    export_fn = getattr(compat, "validate_export_compatibility", None)
    if chain_fn is not None and export_fn is not None:
        cr = chain_fn(
            blocks,
            model_traits=traits,
            host_kind=host_kind,
            allow_custom_runtime=allow_custom_runtime,
            context={
                "prune_experts": prune_experts,
                "imatrix": imatrix,
                "is_quantized_input": is_quantized,
            },
        )
        cr.raise_if_blocked()
        er = export_fn(
            format="gguf",
            model_traits=traits,
            imatrix=imatrix,
            prune_experts=prune_experts,
            slice_mlp=slice_mlp is not None,
            trim_vocab=trim_vocab,
            allow_custom_runtime=allow_custom_runtime,
            is_quantized_input=is_quantized,
            host_kind=host_kind,
        )
        er.raise_if_blocked()
        return (
            list(cr.canonical_order),
            list(
                dict.fromkeys([w.message for w in cr.warnings] + [w.message for w in er.warnings])
            ),
            er.as_dict(),
        )

    from actuator.compress.moe_prune import STOCK_ARRAY_FFN_ARCHS

    order = sorted(
        blocks, key=lambda b: {"prune_experts": 0, "slice_mlp": 1, "trim_vocab": 2}.get(b, 99)
    )
    if prune_experts is not None:
        if is_quantized:
            raise ActuatorRefusal(
                (
                    "Physical MoE expert pruning requires an unquantized 16-bit GGUF file. "
                    "Nothing was written."
                ),
                code="incompatible_block",
            )
        ec = traits.get("expert_count")
        used = traits.get("expert_used_count")
        if traits.get("is_moe") is False or (
            "expert_count" in traits and (ec is None or int(ec) <= 0)
        ):
            raise ActuatorRefusal(
                (
                    "Physical MoE expert pruning requires a Mixture-of-Experts model. "
                    "Nothing was written."
                ),
                code="incompatible_block",
            )
        if (
            prune_experts <= 0
            or (used is not None and prune_experts < int(used))
            or (ec is not None and int(ec) > 0 and prune_experts > int(ec))
        ):
            raise ActuatorRefusal(
                (
                    f"Requested kept expert count ({prune_experts}) is out of valid bounds. "
                    "Nothing was written."
                ),
                code="incompatible_block",
            )
    if slice_mlp is not None:
        if is_quantized:
            raise ActuatorRefusal(
                "Wanda MLP slicing requires an unquantized 16-bit GGUF file. Nothing was written.",
                code="incompatible_block",
            )
        arch = str(traits.get("arch") or "").strip().lower()
        if not allow_custom_runtime and arch and arch not in STOCK_ARRAY_FFN_ARCHS:
            raise ActuatorRefusal(
                (
                    f"Wanda MLP slicing on {arch!r} is not natively supported by stock "
                    "llama.cpp (pass --allow-custom-runtime). Nothing was written."
                ),
                code="incompatible_block",
            )
    if trim_vocab is not None and bool(traits.get("has_hashed_ple")):
        raise ActuatorRefusal(
            (
                "GGUF vocabulary trimming is incompatible with hashed n-gram PLE "
                "architectures. Nothing was written."
            ),
            code="incompatible_block",
        )
    return order, [], {"ok": True, "blocks": list(blocks), "canonical_order": order, "warnings": []}


def _say(line: str) -> None:
    print(f"  {line}", file=sys.stderr, flush=True)


def _run_structural_gguf_cuts(
    *,
    current_gguf: Path | None,
    current_imatrix: Path | None,
    out_dir: Path,
    final_gguf_path: Path,
    receipt_path: Path,
    plan_payload: dict[str, Any],
    steps_done: list[dict[str, Any]],
    opts: Mapping[str, Any],
) -> tuple[Path | None, Path | None]:
    from actuator.compress import structural_judge
    from actuator.compress.moe_prune import prune_moe_experts, slice_mlp_widths

    prune_experts = opts["prune_experts"]
    slice_mlp = opts["slice_mlp"]
    trim_vocab = opts["trim_vocab"]
    allow_custom = bool(opts["allow_custom"])
    allow_unverified = bool(opts["allow_unverified"])
    max_kld = float(opts["max_kld"])
    judged_text = opts["judged_text"]
    parsed_slice_widths = opts["parsed_slice_widths"]
    if not allow_unverified:
        structural_judge._tools_bin(
            ("llama-perplexity",),
            what=structural_judge._WHAT,
            nothing=structural_judge._NOTHING,
            when_missing="; run once online so Actuator can fetch them, or pass --allow-unverified.",
        )

    src_gguf = current_gguf
    staged_paths: list[Path] = []
    cut_target = cut_staged = cut_target_im = cut_staged_im = None
    step_idxs: list[int] = []
    try:
        if prune_experts is not None:
            if current_gguf is None or not current_gguf.is_file():
                raise ActuatorRefusal(
                    (
                        "prune-gguf (--prune-experts) requires an unquantized 16-bit GGUF "
                        "file as MODEL."
                    )
                )
            dst = (
                out_dir / "pruned-experts.gguf"
                if (slice_mlp is not None or trim_vocab is not None)
                else final_gguf_path
            )
            stg = out_dir / f".{dst.name}.staged.gguf"
            dst_im = out_dir / "imatrix-pruned.gguf" if current_imatrix is not None else None
            stg_im = out_dir / f".{dst_im.name}.staged.gguf" if dst_im is not None else None
            staged_paths.extend(p for p in (stg, stg_im) if p is not None)
            res = prune_moe_experts(
                current_gguf,
                stg,
                keep_experts=int(prune_experts),
                imatrix_src=current_imatrix,
                imatrix_dst=stg_im,
            )
            current_gguf = res.dst_gguf
            cut_target = dst
            cut_staged = res.dst_gguf
            if res.imatrix_dst is not None:
                current_imatrix = res.imatrix_dst
                cut_target_im = dst_im
                cut_staged_im = res.imatrix_dst
            step_idxs.append(len(steps_done))
            steps_done.append(
                {
                    "block": "prune_experts",
                    "dst_gguf": str(dst),
                    "original_expert_count": res.original_expert_count,
                    "kept_expert_counts": res.kept_expert_counts,
                    "src_bytes": res.src_bytes,
                    "dst_bytes": res.dst_bytes,
                    "imatrix_dst": str(dst_im) if dst_im else None,
                }
            )

        if slice_mlp is not None:
            if current_gguf is None or not current_gguf.is_file():
                raise ActuatorRefusal(
                    "slice-mlp (--slice-mlp) requires an unquantized 16-bit GGUF file as MODEL."
                )
            widths = (
                parsed_slice_widths
                if (parsed_slice_widths is not None and prune_experts is None)
                else _parse_slice_mlp_spec(slice_mlp, current_gguf)
            )
            dst = out_dir / "sliced-mlp.gguf" if trim_vocab is not None else final_gguf_path
            stg = out_dir / f".{dst.name}.staged.gguf"
            dst_im = out_dir / "imatrix-sliced.gguf" if current_imatrix is not None else None
            stg_im = out_dir / f".{dst_im.name}.staged.gguf" if dst_im is not None else None
            staged_paths.extend(p for p in (stg, stg_im) if p is not None)
            res = slice_mlp_widths(
                current_gguf,
                stg,
                widths=widths,
                imatrix_src=current_imatrix,
                imatrix_dst=stg_im,
                allow_custom_runtime=allow_custom,
            )
            current_gguf = res.dst_gguf
            cut_target = dst
            cut_staged = res.dst_gguf
            if res.imatrix_dst is not None:
                current_imatrix = res.imatrix_dst
                cut_target_im = dst_im
                cut_staged_im = res.imatrix_dst
            step_idxs.append(len(steps_done))
            steps_done.append(
                {
                    "block": "slice_mlp",
                    "dst_gguf": str(dst),
                    "layer_widths": list(res.layer_widths),
                    "src_bytes": res.src_bytes,
                    "dst_bytes": res.dst_bytes,
                    "imatrix_dst": str(dst_im) if dst_im else None,
                }
            )

        assert cut_target is not None and cut_staged is not None and src_gguf is not None
        if not allow_unverified:
            assert judged_text is not None
            jlog = cut_target.with_name(cut_target.name + ".judge.log")
            measured = structural_judge.measure_cut(
                src_gguf, cut_staged, judged_text, work_dir=out_dir, log=jlog, say=_say
            )
            state = structural_judge.classify_cut(measured, max_kld=max_kld)
            plan_payload["structural_verdict"] = {
                "state": state,
                "promoted": state == "ok",
                "max_kld": max_kld,
                "wreck_kld": structural_judge.WRECK_KLD,
                "measured": measured,
                "summary": structural_judge.describe_cut(measured),
                "judge_log": str(jlog),
            }
            if state != "ok":
                for idx in step_idxs:
                    steps_done[idx].update(
                        {"dst_gguf": None, "imatrix_dst": None, "promoted": False}
                    )
                atomic_write_json(
                    receipt_path,
                    {
                        **plan_payload,
                        "promoted": False,
                        "steps": steps_done,
                        "artifact": None,
                        "receipt_path": str(receipt_path),
                    },
                    sort_keys=True,
                )
                raise structural_judge.refuse_cut(
                    measured,
                    state=state,
                    max_kld=max_kld,
                    receipt_path=receipt_path,
                    has_imatrix=opts["imatrix_path"] is not None,
                )
        else:
            plan_payload["structural_verdict"] = {
                "state": "unverified",
                "promoted": True,
                "max_kld": max_kld,
                "wreck_kld": structural_judge.WRECK_KLD,
                "measured": None,
                "summary": "Structural cut judge bypassed via --allow-unverified.",
            }
        cut_staged.replace(cut_target)
        current_gguf = cut_target
        if cut_staged_im is not None and cut_target_im is not None:
            cut_staged_im.replace(cut_target_im)
            current_imatrix = cut_target_im
        for idx in step_idxs:
            steps_done[idx]["promoted"] = True
    finally:
        for p in staged_paths:
            p.unlink(missing_ok=True)
    return current_gguf, current_imatrix


def execute_compress(args: Any) -> dict[str, Any]:
    """Validate and execute pure-GGUF structural compression and return a structured summary."""
    from actuator.actuators._calibration import read_corpus_texts
    from actuator.compress import structural_judge, vocab_trim
    from actuator.recipes import hardware

    prune_experts = getattr(args, "prune_experts", None)
    slice_mlp = getattr(args, "slice_mlp", None)
    trim_vocab = _parse_trim_vocab(getattr(args, "trim_vocab", None))
    allow_custom = bool(getattr(args, "allow_custom_runtime", False))
    allow_unverified = bool(getattr(args, "allow_unverified", False))
    dry_run = bool(getattr(args, "dry_run", False))
    data_path = getattr(args, "data", None)
    imatrix_path = getattr(args, "imatrix", None)
    raw_max_kld = getattr(args, "max_kld", None)
    judge_data = getattr(args, "judge_data", None)
    if not any((prune_experts is not None, slice_mlp is not None, trim_vocab is not None)):
        raise ActuatorRefusal(
            (
                "Select at least one GGUF compression block: prune-gguf (--experts K), "
                "slice-mlp (--width W), or trim-vocab (--vocab K|auto)."
            )
        )

    has_cut = (prune_experts is not None) or (slice_mlp is not None)
    max_kld = (
        structural_judge.validate_max_kld(raw_max_kld)
        if raw_max_kld is not None
        else structural_judge.OK_KLD
    )
    model_str = str(args.model)
    out_arg = Path(args.out)
    out_is_file = out_arg.suffix.lower() == ".gguf"
    out_dir, final_gguf = (
        (out_arg.parent, out_arg) if out_is_file else (out_arg, out_arg / "model.gguf")
    )
    traits, is_gguf, is_quantized = _inspect_gguf_input(model_str)
    if (
        slice_mlp is not None
        and imatrix_path is None
        and _slice_spec_needs_wanda(slice_mlp)
        and not allow_unverified
    ):
        raise ActuatorRefusal(
            (
                "slice-mlp (--slice-mlp) without --imatrix ranks neurons by weight size "
                "alone, which destroys models. Pass --imatrix IMATRIX.gguf or "
                "--allow-unverified. Nothing was written."
            ),
            code="refused",
            facts={"flag": "--slice-mlp", "missing": "--imatrix"},
        )

    blocks = [
        b
        for b, flag in (
            ("prune_experts", prune_experts is not None),
            ("slice_mlp", slice_mlp is not None),
            ("trim_vocab", trim_vocab is not None),
        )
        if flag
    ]
    order, warnings, compat_dict = _validate_gguf_compress_compat(
        blocks,
        traits=traits,
        host_kind=hardware.detect().kind,
        allow_custom_runtime=allow_custom,
        prune_experts=prune_experts,
        slice_mlp=slice_mlp,
        trim_vocab=trim_vocab,
        imatrix=imatrix_path is not None,
        is_quantized=is_quantized,
    )
    parsed_slice = (
        _parse_slice_mlp_spec(slice_mlp, Path(model_str).expanduser())
        if (slice_mlp is not None and is_gguf and Path(model_str).expanduser().is_file())
        else None
    )
    needs_wanda = (
        any(isinstance(v, int) and not isinstance(v, bool) for v in parsed_slice.values())
        if parsed_slice is not None
        else (slice_mlp is not None and _slice_spec_needs_wanda(slice_mlp))
    )
    if needs_wanda and imatrix_path is None:
        if not allow_unverified:
            raise ActuatorRefusal(
                (
                    "slice-mlp (--slice-mlp) without --imatrix ranks neurons by weight size "
                    "alone. Pass --imatrix or --allow-unverified. Nothing was written."
                ),
                code="refused",
                facts={"flag": "--slice-mlp", "missing": "--imatrix"},
            )
        warnings.append(
            (
                "slice-mlp is running without --imatrix under --allow-unverified: "
                "weight-only ranking frequently destroys model outputs."
            )
        )

    judged_text = (
        (
            structural_judge.judge_text_from_file(judge_data)
            if judge_data is not None
            else structural_judge.default_judge_text()
        )
        if (has_cut and not allow_unverified)
        else None
    )
    payload: dict[str, Any] = {
        "schema": "actuator.compress/v1",
        "dry_run": dry_run,
        "model": model_str,
        "out": str(out_arg),
        "blocks": blocks,
        "canonical_order": order,
        "model_traits": traits,
        "is_gguf": is_gguf,
        "is_quantized_input": is_quantized,
        "warnings": warnings,
        "compatibility": compat_dict,
        **(
            {
                "structural_judge": {
                    "mode": "bypassed" if allow_unverified else "measured",
                    "max_kld": max_kld,
                    "wreck_kld": structural_judge.WRECK_KLD,
                    "judge_text": judged_text.source if judged_text else None,
                }
            }
            if has_cut
            else {}
        ),
    }
    if dry_run:
        return payload

    cur_gguf = Path(model_str).expanduser() if is_gguf else None
    cur_im = Path(imatrix_path).expanduser() if imatrix_path else None
    if cur_im is not None and not cur_im.is_file():
        raise ActuatorRefusal(
            f"--imatrix file does not exist: {cur_im}. Nothing was written.",
            code="refused",
            facts={"flag": "--imatrix", "path": str(cur_im)},
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / "compress.json"
    steps_done = []

    if has_cut:
        cur_gguf, cur_im = _run_structural_gguf_cuts(
            current_gguf=cur_gguf,
            current_imatrix=cur_im,
            out_dir=out_dir,
            final_gguf_path=final_gguf,
            receipt_path=receipt_path,
            plan_payload=payload,
            steps_done=steps_done,
            opts={
                "prune_experts": prune_experts,
                "slice_mlp": slice_mlp,
                "trim_vocab": trim_vocab,
                "allow_custom": allow_custom,
                "allow_unverified": allow_unverified,
                "max_kld": max_kld,
                "judged_text": judged_text,
                "parsed_slice_widths": parsed_slice,
                "imatrix_path": imatrix_path,
            },
        )
    if trim_vocab is not None:
        if cur_gguf is None or not cur_gguf.is_file():
            raise ActuatorRefusal(
                "trim-vocab (--trim-vocab) requires a quantized GGUF file as MODEL."
            )
        texts = read_corpus_texts(data_path, include_turns=True)
        keep_ids = vocab_trim.resolve_trim_keep_ids(cur_gguf, trim_vocab, texts)
        res = vocab_trim.trim_gguf_vocab(cur_gguf, final_gguf, keep_ids, calibration_texts=texts)
        meta_path = vocab_trim.write_vocab_trim_meta(res.dst_gguf, trim_vocab, res, keep_ids)
        cur_gguf = res.dst_gguf
        steps_done.append(
            {
                "block": "trim_vocab",
                "dst_gguf": str(res.dst_gguf),
                "vocab_trim_meta": str(meta_path),
                "original_vocab_size": res.original_vocab_size,
                "new_vocab_size": res.new_vocab_size,
                "merges_before": res.merges_before,
                "merges_after": res.merges_after,
                "src_bytes": res.src_bytes,
                "dst_bytes": res.dst_bytes,
                "parity_gate": res.parity_gate,
                "tokenizer_family": res.tokenizer_family,
                "byte_exact_kept_weights": True,
                "drops_unused_vocab": True,
                "off_domain_note": (
                    "Kept token embeddings and output rows were copied byte-for-byte with "
                    "zero requantization; dropped vocabulary entries cannot be generated on "
                    "off-domain text."
                ),
            }
        )

    payload.update(
        {
            "promoted": True,
            "steps": steps_done,
            "artifact": str(cur_gguf) if cur_gguf else str(out_dir),
            "receipt_path": str(receipt_path),
        }
    )
    atomic_write_json(receipt_path, payload, sort_keys=True)
    return payload


def _run_gguf_compress(args: argparse.Namespace) -> int:
    summary = execute_compress(args)
    if bool(getattr(args, "as_json", False)):
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    for w in summary.get("warnings", ()):
        print(f"  warning: {w}", file=sys.stderr)
    if summary.get("dry_run"):
        print(
            (
                f"  compress dry-run: {summary['model']} -> {summary['out']}\n  canonical "
                f"order: {' -> '.join(summary['canonical_order'])}\n  nothing was written to "
                "disk."
            )
        )
        return 0
    print(f"  compressed {summary['model']} -> {summary['artifact']}")
    for step in summary.get("steps", ()):
        print(f"    {step['block']}: done")
    v = summary.get("structural_verdict")
    if isinstance(v, Mapping):
        print(f"  structural judge ({v.get('state')}): {v.get('summary')}")
    if summary.get("receipt_path"):
        print(f"  receipt: {summary['receipt_path']}")
    return 0


def _run_recover(args: argparse.Namespace) -> int:
    from actuator.compress.eora import recover_eora

    summary = recover_eora(
        str(args.quantized),
        against=str(args.against),
        out=Path(args.out),
        method=str(getattr(args, "method", "eora") or "eora"),
        rank=int(getattr(args, "rank", 64)),
        tikhonov=float(getattr(args, "tikhonov", 1e-4)),
        calibration_data=getattr(args, "calibration_data", None),
        max_samples=int(getattr(args, "max_samples", 64)),
        max_seq_len=int(getattr(args, "max_seq_len", 1024)),
        export_anyway=bool(getattr(args, "export_anyway", False)),
        dry_run=bool(getattr(args, "dry_run", False)),
    )
    if bool(getattr(args, "as_json", False)):
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if summary.get("dry_run"):
        print(
            (
                f"  recover dry-run (eora, rank={summary['rank']}): {summary['quantized']} -> "
                f"{summary['out']}\n  16-bit reference: {summary['against']}\n  nothing was "
                "written to disk."
            )
        )
        return 0
    for line in [
        *labelled(
            "Saved",
            [
                (
                    f"{summary['adapter_path']} (EoRA LoRA rank={summary['rank']}, "
                    f"{summary['layers_recovered']} layers recovered)"
                )
            ],
        ),
        *labelled("Next", [str(summary.get("vllm_example") or "")]),
    ]:
        print(line)
    return 0


def _run_compose_prompts(args: argparse.Namespace) -> int:
    from actuator.compress.soft_prompt import compose_soft_prompts

    summary = compose_soft_prompts(
        list(args.bundles),
        out_dir=Path(args.out),
        max_model_len=getattr(args, "max_model_len", None),
        min_remaining_context=int(getattr(args, "min_remaining_context", 512)),
        expected_base_model_fingerprint=getattr(args, "base_model_fingerprint", None),
        model_config=getattr(args, "model_config", None),
        dry_run=bool(getattr(args, "dry_run", False)),
    )
    if bool(getattr(args, "as_json", False)):
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if summary.get("dry_run"):
        print(
            (
                f"  compose-prompts dry-run: {len(summary['components'])} bundles -> "
                f"{summary['num_prefix_tokens']} prefix tokens (insert_position="
                f"{summary['insert_position']})"
            )
        )
        if summary.get("remaining_context") is not None:
            print(
                (
                    f"  context budget: {summary['remaining_context']} tokens remaining "
                    f"(max_model_len={summary['max_model_len']})"
                )
            )
        print("  nothing was written to disk.")
        return 0
    for line in [
        *labelled(
            "Saved",
            [
                (
                    f"{summary['out_dir']} ({summary['num_prefix_tokens']} prefix tokens "
                    f"across {len(summary['components'])} experts, insert_position="
                    f"{summary['insert_position']})"
                )
            ],
        ),
        *labelled(
            "Serve",
            [
                (
                    "HF inputs_embeds only: "
                    "actuator.load_cartridge(out_dir).prepare_inputs_embeds(model, input_ids)"
                )
            ],
        ),
    ]:
        print(line)
    return 0


def run(args: argparse.Namespace) -> int:
    from actuator.cli import launch

    with launch.stops_on_sigterm():
        handlers = {
            "rotate": _run_rotate,
            "prune": _run_prune,
            "prune-gguf": _run_gguf_compress,
            "slice-mlp": _run_gguf_compress,
            "trim-vocab": _run_gguf_compress,
            "recover": _run_recover,
            "compose-prompts": _run_compose_prompts,
        }
        fn = handlers.get(args.compress_command)
        if fn is None:
            raise ActuatorRefusal(f"Unknown compress subcommand {args.compress_command!r}.")
        return fn(args)
