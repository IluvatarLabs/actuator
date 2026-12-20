"""``actuator compress {rotate|prune|prune-gguf|slice-mlp|trim-vocab|recover|draft-head|search|compose-prompts}``.

``COMMAND``/``HELP``/``add_arguments``/``run`` are what ``actuator/cli/_main.py`` registers
under ``More commands``, keeping the 10 primary verbs unchanged.

Subcommands:

* ``rotate``: offline orthogonal weight rotation (SpinQuant R1/R2) via ``llm-compressor``,
  emitting a standard 16-bit Hugging Face checkpoint.
* ``prune``: structural MoE expert pruning (REAP) via ``llm-compressor``, emitting a smaller
  16-bit Hugging Face MoE checkpoint.
* ``prune-gguf``: pure-GGUF stock-safe physical MoE expert pruning (no PyTorch required),
  judged against the unpruned source GGUF via :mod:`actuator.compress.structural_judge`.
* ``slice-mlp``: pure-GGUF Wanda per-layer MLP width slicing (no PyTorch required),
  judged against the unpruned source GGUF via :mod:`actuator.compress.structural_judge`.
* ``trim-vocab``: pure-GGUF Rule-P BPE vocabulary trimming (byte-exact copy of kept
  quantized rows; dropped vocabulary entries cannot be generated on off-domain text).
* ``recover``: training-free clean-room EoRA recovery LoRA adapter for dense
  ``compressed-tensors`` checkpoints against their 16-bit reference.
* ``draft-head``: speculative draft-head training (EAGLE-3 or MTP) via isolated SpecForge,
  with optional ``llama.cpp`` GGUF conversion for supported EAGLE-3 architectures.
* ``search``: multi-objective Optuna Pareto search over dynamic GGUF + KV + CPU-MoE
  configurations under a target VRAM and context budget.
* ``compose-prompts``: zero-torch CSPD soft-prompt concatenation ``[P_1; ...; P_N]`` across
  independently distilled ``cartridge_bundle`` directories with fail-closed fingerprint and
  context-budget checks.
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

__all__ = ["COMMAND", "HELP", "add_arguments", "execute_compress", "run"]

COMMAND = "compress"
HELP = "weight rotation, MoE pruning, MLP slicing, vocab trimming, EoRA recovery, draft heads, quant search, and soft-prompt composition"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    sub = parser.add_subparsers(dest="compress_command", required=True)

    rot = sub.add_parser(
        "rotate",
        help="apply offline orthogonal weight rotation (SpinQuant R1/R2) to a 16-bit model",
    )
    rot.add_argument(
        "model",
        help="a 16-bit Hugging Face model directory, run directory, or Hugging Face Hub ID",
    )
    rot.add_argument("--out", required=True, metavar="DIR", help="a new or empty directory")
    rot.add_argument(
        "--rotations",
        default="r1,r2",
        metavar="LIST",
        help="comma-separated rotations: r1, r2, or r1,r2 (default: r1,r2)",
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
        "prune",
        help="apply structural MoE expert pruning (REAP) to a 16-bit MoE model",
    )
    prn.add_argument(
        "model",
        help="a 16-bit Hugging Face MoE model directory, run directory, or Hugging Face Hub ID",
    )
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
        help="fraction of MoE experts to keep in (0, 1) (default: 0.75)",
    )
    prn.add_argument(
        "--calibration-data",
        default=None,
        metavar="FILE",
        help="calibration rows file (JSONL, JSON, CSV, Parquet, or TXT)",
    )
    prn.add_argument(
        "--calibration-mode",
        default="full",
        choices=("full", "assistant-dense"),
        help="calibration preparation mode: full (default) or assistant-dense",
    )
    prn.add_argument(
        "--calibration-mix",
        type=float,
        default=0.3,
        metavar="RATIO",
        help="general-domain anchor blend ratio for assistant-dense calibration (default: 0.3)",
    )
    prn.add_argument(
        "--export-anyway",
        action="store_true",
        help="allow transforming a model whose run gate blocked export",
    )

    pg = sub.add_parser(
        "prune-gguf",
        help="physically prune routed MoE experts directly on an unquantized 16-bit GGUF",
    )
    pg.add_argument(
        "model",
        metavar="MODEL.gguf",
        help="path to an unquantized 16-bit MoE GGUF file",
    )
    pg.add_argument(
        "--experts",
        dest="prune_experts",
        type=int,
        required=True,
        metavar="K",
        help="uniform number of routed MoE experts to keep per layer",
    )
    pg.add_argument(
        "--imatrix",
        default=None,
        metavar="FILE",
        help="companion imatrix.gguf for activation-weighted ranking and automatic subsetting",
    )
    pg.add_argument(
        "--max-kld",
        type=float,
        default=None,
        metavar="FLOAT",
        help="maximum allowed mean KL divergence per token against the source GGUF (default: 0.05, max: 0.5)",
    )
    pg.add_argument(
        "--judge-data",
        default=None,
        metavar="FILE",
        help="held-out .txt/.json/.jsonl file for post-cut KLD judgement (default: built-in general text)",
    )
    pg.add_argument(
        "--allow-unverified",
        action="store_true",
        help="skip post-cut KLD judgement",
    )
    pg.add_argument(
        "--dry-run",
        action="store_true",
        help="validate compatibility and print the execution plan without writing to disk",
    )
    pg.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="emit structured JSON output",
    )
    pg.add_argument(
        "--out",
        required=True,
        metavar="PATH",
        help="output directory or .gguf file path",
    )

    sm = sub.add_parser(
        "slice-mlp",
        help="Wanda per-layer MLP width slicing directly on an unquantized 16-bit GGUF",
    )
    sm.add_argument(
        "model",
        metavar="MODEL.gguf",
        help="path to an unquantized 16-bit dense GGUF file",
    )
    sm.add_argument(
        "--width",
        dest="slice_mlp",
        required=True,
        metavar="W",
        help=(
            "target MLP width: positive integer for all dense layers, JSON mapping layer->width/indices, "
            "or path to a JSON file"
        ),
    )
    sm.add_argument(
        "--imatrix",
        default=None,
        metavar="FILE",
        help="companion imatrix.gguf for Wanda activation-weighted neuron ranking (required unless --allow-unverified)",
    )
    sm.add_argument(
        "--max-kld",
        type=float,
        default=None,
        metavar="FLOAT",
        help="maximum allowed mean KL divergence per token against the source GGUF (default: 0.05, max: 0.5)",
    )
    sm.add_argument(
        "--judge-data",
        default=None,
        metavar="FILE",
        help="held-out .txt/.json/.jsonl file for post-cut KLD judgement (default: built-in general text)",
    )
    sm.add_argument(
        "--allow-custom-runtime",
        action="store_true",
        help="explicitly opt into transforms requiring a non-stock runtime (non-array-FFN architectures)",
    )
    sm.add_argument(
        "--allow-unverified",
        action="store_true",
        help="skip post-cut KLD judgement (and allow slicing without --imatrix)",
    )
    sm.add_argument(
        "--dry-run",
        action="store_true",
        help="validate compatibility and print the execution plan without writing to disk",
    )
    sm.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="emit structured JSON output",
    )
    sm.add_argument(
        "--out",
        required=True,
        metavar="PATH",
        help="output directory or .gguf file path",
    )

    tv = sub.add_parser(
        "trim-vocab",
        help="Rule-P BPE vocabulary trimming on a quantized GGUF (byte-exact kept rows)",
    )
    tv.add_argument(
        "model",
        metavar="MODEL.gguf",
        help="path to a quantized GGUF file",
    )
    tv.add_argument(
        "--vocab",
        dest="trim_vocab",
        required=True,
        metavar="K|auto",
        help=(
            "target vocabulary size ('auto' or positive integer; byte-exact copy for kept token rows, "
            "dropped entries cannot be generated off-domain)"
        ),
    )
    tv.add_argument(
        "--data",
        default=None,
        metavar="FILE",
        help="optional frequency corpus file (.jsonl, .json, or .txt)",
    )
    tv.add_argument(
        "--dry-run",
        action="store_true",
        help="validate compatibility and print the execution plan without writing to disk",
    )
    tv.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="emit structured JSON output",
    )
    tv.add_argument(
        "--out",
        required=True,
        metavar="PATH",
        help="output directory or .gguf file path",
    )

    rec = sub.add_parser(
        "recover",
        help="build a training-free EoRA recovery LoRA adapter for a quantized compressed-tensors model",
    )
    rec.add_argument(
        "quantized",
        metavar="QUANTIZED",
        help="path to a quantized compressed-tensors Hugging Face checkpoint directory",
    )
    rec.add_argument(
        "--against",
        required=True,
        metavar="BASE_16BIT",
        help="path (or Hub ID) of the paired 16-bit reference Hugging Face model",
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
        help="Tikhonov diagonal damping lambda for eigenspace stability (default: 1e-4)",
    )
    rec.add_argument(
        "--calibration-data",
        default=None,
        metavar="FILE",
        help="calibration rows file (JSONL, JSON, or TXT) for input activation eigenspace estimation",
    )
    rec.add_argument(
        "--max-samples",
        type=int,
        default=64,
        metavar="INT",
        help="maximum calibration samples to pass through the 16-bit reference (default: 64)",
    )
    rec.add_argument(
        "--max-seq-len",
        type=int,
        default=1024,
        metavar="INT",
        help="maximum sequence length per calibration sample (default: 1024)",
    )
    rec.add_argument(
        "--export-anyway",
        action="store_true",
        help="allow transforming a model whose run gate blocked export",
    )
    rec.add_argument(
        "--dry-run",
        action="store_true",
        help="validate compatibility and print the recovery plan without writing to disk",
    )
    rec.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="emit structured JSON output",
    )
    rec.add_argument("--out", required=True, metavar="DIR", help="a new or empty output directory")

    dh = sub.add_parser(
        "draft-head",
        help="train and export a speculative draft head (EAGLE-3 or MTP) via SpecForge",
    )
    dh.add_argument(
        "model",
        metavar="TARGET_HF_MODEL",
        help="path (or Hub ID) of the 16-bit Hugging Face target model directory",
    )
    dh.add_argument(
        "--data",
        default=None,
        metavar="FILE",
        help="training dataset file (JSONL/JSON) for draft-head distillation",
    )
    dh.add_argument(
        "--method",
        default="eagle3",
        choices=("eagle3", "mtp"),
        help="speculative draft-head method: eagle3 (default) or mtp",
    )
    dh.add_argument(
        "--steps",
        type=int,
        default=None,
        metavar="N",
        help="optional maximum SpecForge training steps",
    )
    dh.add_argument(
        "--epochs",
        type=int,
        default=None,
        metavar="N",
        help="optional number of SpecForge training epochs",
    )
    dh.add_argument(
        "--gguf-out",
        default=None,
        metavar="DIR",
        help="optional directory or .gguf path for EAGLE-3 GGUF conversion (4 supported archs only)",
    )
    dh.add_argument(
        "--draft-arch",
        default=None,
        metavar="ARCH",
        help="optional expected draft architecture for upfront GGUF compatibility validation",
    )
    dh.add_argument(
        "--sglang-url",
        default=None,
        metavar="URL",
        help=(
            "external SGLang capture server URL for SpecForge online mode "
            "(env: ACTUATOR_SPECFORGE_SGLANG_URL; default: http://127.0.0.1:30000)"
        ),
    )
    dh.add_argument(
        "--mooncake-url",
        default=None,
        metavar="URL",
        help=(
            "external Mooncake HTTP metadata server URL for SpecForge online mode "
            "(env: ACTUATOR_SPECFORGE_MOONCAKE_URL; default: http://127.0.0.1:35880/metadata)"
        ),
    )
    dh.add_argument(
        "--mooncake-master",
        default=None,
        metavar="HOST:PORT",
        help=(
            "external Mooncake master RPC address for SpecForge online mode "
            "(env: ACTUATOR_SPECFORGE_MOONCAKE_MASTER; default: <mooncake-host>:35551)"
        ),
    )
    dh.add_argument(
        "--export-anyway",
        action="store_true",
        help="allow transforming a model whose run gate blocked export",
    )
    dh.add_argument(
        "--dry-run",
        action="store_true",
        help="validate compatibility and print the draft-head plan without writing to disk",
    )
    dh.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="emit structured JSON output",
    )
    dh.add_argument("--out", required=True, metavar="DIR", help="a new or empty output directory")

    srch = sub.add_parser(
        "search",
        help="autonomous Optuna Pareto search over dynamic GGUF + KV + CPU-MoE quantization configs",
    )
    srch.add_argument(
        "model",
        metavar="MODEL",
        help="path (or Hub ID) of a 16-bit Hugging Face model or run directory",
    )
    srch.add_argument(
        "--target-vram",
        required=True,
        metavar="SIZE",
        help="hard VRAM ceiling including weights, KV cache, and runtime reserve (e.g. 12GB)",
    )
    srch.add_argument(
        "--context",
        type=int,
        default=32768,
        metavar="INT",
        help="target context length for KV cache budgeting and evaluation (default: 32768)",
    )
    srch.add_argument(
        "--data",
        default=None,
        metavar="FILE",
        help="calibration dataset file (disjoint from --eval-data)",
    )
    srch.add_argument(
        "--eval-data",
        default=None,
        metavar="FILE",
        help="unseen evaluation dataset file for KLD and rollout verification",
    )
    srch.add_argument(
        "--trials",
        type=int,
        default=8,
        metavar="N",
        help="number of Optuna multi-objective search trials (default: 8)",
    )
    srch.add_argument(
        "--max-kld",
        type=float,
        default=None,
        metavar="FLOAT",
        help="optional maximum allowed mean KL divergence per token",
    )
    srch.add_argument(
        "--seed",
        type=int,
        default=42,
        metavar="INT",
        help="random seed for the Optuna multi-objective sampler (default: 42)",
    )
    srch.add_argument(
        "--export-anyway",
        action="store_true",
        help="allow searching a model whose run gate blocked export",
    )
    srch.add_argument(
        "--dry-run",
        action="store_true",
        help="validate search space and print the search plan without writing to disk",
    )
    srch.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="emit structured JSON output",
    )
    srch.add_argument("--out", required=True, metavar="DIR", help="a new or empty output directory")

    cp = sub.add_parser(
        "compose-prompts",
        help="concatenate two or more compatible CSPD soft-prompt cartridge bundles [P_1; ...; P_N]",
    )
    cp.add_argument(
        "bundles",
        nargs="+",
        metavar="BUNDLE_DIR",
        help="two or more cartridge bundle directories to concatenate in exact order",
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
        help="override base model context length for the remaining-context budget check",
    )
    cp.add_argument(
        "--min-remaining-context",
        type=int,
        default=512,
        metavar="INT",
        help="minimum remaining context tokens after prefix concatenation (default: 512)",
    )
    cp.add_argument(
        "--base-model-fingerprint",
        default=None,
        metavar="SHA256",
        help="optional expected base_model_fingerprint SHA-256 to enforce fail-closed",
    )
    cp.add_argument(
        "--model-config",
        default=None,
        metavar="PATH",
        help="optional base model directory or config.json to verify compatibility against",
    )
    cp.add_argument(
        "--dry-run",
        action="store_true",
        help="verify fingerprints and context budget without writing to disk",
    )
    cp.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="emit structured JSON output",
    )


def _resolve_input_model(
    raw_model: str, *, export_anyway: bool
) -> tuple[str, Path | None, bool, bool]:
    """Check blocked-gate status and locate run model dir without downloading Hub weights yet.

    Returns ``(inspect_target, run_dir, is_hub, blocked)``.
    """
    from actuator.actuators import quantize

    is_hub = quantize.is_hub_repo_id(raw_model)
    if is_hub:
        return raw_model, None, True, False

    candidate = Path(raw_model).expanduser()
    run_dir: Path | None = None
    blocked = False
    if (candidate / "receipt.json").is_file():
        run_dir = candidate
        found = quantize.kept_model(candidate)
        if found is None:
            raise ActuatorRefusal(
                f"The run in {candidate} kept no model to transform "
                f"(`actuator explain {candidate}` says how it ended). Nothing was written."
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
            f"--out {out} already exists and is not an empty directory; pass a new --out. "
            f"Nothing was written."
        )


def _run_rotate(args: Any) -> int:
    from actuator.actuators import quantize
    from actuator.recipes import compat

    out = Path(args.out)
    _check_out(out)

    export_anyway = bool(getattr(args, "export_anyway", False))
    inspect_target, _run_dir, is_hub, _blocked = _resolve_input_model(
        str(args.model), export_anyway=export_anyway
    )

    rot_items = tuple(
        part.strip().lower() for part in str(args.rotations).split(",") if part.strip()
    )
    if not rot_items or not set(rot_items) <= {"r1", "r2"}:
        raise ActuatorRefusal(
            f"--rotations must be a comma-separated subset of r1,r2; got {args.rotations!r}. "
            f"Nothing was written."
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

    model_path = (
        quantize.resolve_model_source(inspect_target) if is_hub else Path(inspect_target)
    )
    if not (model_path / "config.json").is_file():
        raise ActuatorRefusal(
            f"{model_path} is not a 16-bit Hugging Face model directory (missing config.json). "
            f"If it is a LoRA adapter, merge it first with `actuator export --merged`. "
            f"Nothing was written."
        )

    if out.exists():
        out.rmdir()
    artifact = quantize.rotate(
        model_path,
        out,
        rotations=rot_items,
        block_size=args.block_size,
    )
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
    inspect_target, run_dir, is_hub, _blocked = _resolve_input_model(
        str(args.model), export_anyway=export_anyway
    )

    cal_data = getattr(args, "calibration_data", None)
    if cal_data is None and run_dir is not None:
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

    model_path = (
        quantize.resolve_model_source(inspect_target) if is_hub else Path(inspect_target)
    )
    if not (model_path / "config.json").is_file():
        raise ActuatorRefusal(
            f"{model_path} is not a 16-bit Hugging Face MoE model directory (missing config.json). "
            f"If it is a LoRA adapter, merge it first with `actuator export --merged`. "
            f"Nothing was written."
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


def _inspect_gguf_input(model: str) -> tuple[dict[str, Any], bool, bool]:
    """Read lightweight structural traits from a GGUF file (or HF dir) without loading weights.

    Returns ``(model_traits, is_gguf_file, is_quantized_input)``.
    """
    path = Path(model).expanduser()
    if path.is_file() and path.suffix.lower() == ".gguf":
        from actuator.compress._gguf_io import UNQUANTIZED_TYPES, kv_get, read_gguf_header

        header = read_gguf_header(path)
        arch = str(kv_get(header, "general.architecture", "") or "").strip().lower()
        traits: dict[str, Any] = {}
        if arch:
            traits["arch"] = arch
        exp_count = kv_get(header, f"{arch}.expert_count") if arch else None
        has_exps = any(t.name.endswith("ffn_down_exps.weight") for t in header.tensors)
        if isinstance(exp_count, int) and not isinstance(exp_count, bool):
            traits["expert_count"] = exp_count
            traits["is_moe"] = exp_count > 0
        else:
            traits["is_moe"] = has_exps
        used = kv_get(header, f"{arch}.expert_used_count") if arch else None
        if isinstance(used, int) and not isinstance(used, bool):
            traits["expert_used_count"] = used
        ple_keys = [
            entry.key
            for entry in header.kv_entries
            if entry.key.endswith(".ple.ngram_size") or entry.key.endswith(".ple_ngram_size")
        ]
        if ple_keys:
            traits["has_hashed_ple"] = True
        quantized = any(
            len(t.dims) >= 2 and t.ggml_type not in UNQUANTIZED_TYPES for t in header.tensors
        )
        return traits, True, quantized

    if path.is_dir():
        from actuator.recipes import compat

        model_traits = compat.inspect_model_traits(path, allow_hub=False)
        traits = {}
        if model_traits.model_type:
            traits["arch"] = model_traits.model_type.strip().lower()
        if model_traits.config_loaded and not model_traits.offline_missing:
            traits["is_moe"] = bool(model_traits.is_moe)

        resolved = compat._resolve_local_model_dir(path)
        cfg_path: Path | None = None
        if (resolved / "config.json").is_file():
            cfg_path = resolved / "config.json"
        elif (resolved / "adapter_config.json").is_file():
            adp = compat._read_json_dict(resolved / "adapter_config.json") or {}
            base = adp.get("base_model_name_or_path")
            if isinstance(base, str) and base:
                base_dir = Path(base).expanduser()
                if base_dir.is_dir() and (base_dir / "config.json").is_file():
                    cfg_path = base_dir / "config.json"
                else:
                    try:
                        from huggingface_hub import try_to_load_from_cache

                        repo, rev = compat._split_hub_source(base)
                        cached = try_to_load_from_cache(repo, "config.json", revision=rev)
                        if isinstance(cached, str) and Path(cached).is_file():
                            cfg_path = Path(cached)
                    except Exception:
                        cfg_path = None

        cfg = compat._read_json_dict(cfg_path) if cfg_path is not None else None
        if cfg is not None:
            text_sub = (
                cfg.get("text_config")
                if isinstance(cfg.get("text_config"), Mapping)
                else cfg.get("decoder")
                if isinstance(cfg.get("decoder"), Mapping)
                else {}
            )
            text_cfg: dict[str, Any] = {**cfg, **text_sub}
            if "arch" not in traits:
                raw_arch = text_cfg.get("model_type") or cfg.get("model_type")
                if isinstance(raw_arch, str) and raw_arch.strip():
                    traits["arch"] = raw_arch.strip().lower()
            for key in ("num_local_experts", "num_experts", "n_routed_experts", "num_routed_experts"):
                raw_val = text_cfg.get(key)
                if isinstance(raw_val, int) and not isinstance(raw_val, bool):
                    traits["expert_count"] = raw_val
                    if "is_moe" not in traits:
                        traits["is_moe"] = raw_val > 1
                    break
            for key in ("num_experts_per_tok", "num_experts_per_token", "top_k_experts"):
                raw_val = text_cfg.get(key)
                if isinstance(raw_val, int) and not isinstance(raw_val, bool):
                    traits["expert_used_count"] = raw_val
                    break
            ple_ngram = text_cfg.get("ple_ngram_size")
            if isinstance(ple_ngram, int) and not isinstance(ple_ngram, bool) and ple_ngram > 0:
                traits["ple_ngram_size"] = ple_ngram
                traits["has_hashed_ple"] = True
            elif bool(text_cfg.get("has_hashed_ple")):
                traits["has_hashed_ple"] = True
        return traits, False, False

    return {}, False, False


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
    """Whether ``spec`` specifies integer widths (requiring Wanda/imatrix) vs explicit index lists."""
    if isinstance(spec, bool):
        return True
    if isinstance(spec, int):
        return True
    if isinstance(spec, Mapping):
        return any(
            isinstance(val, int) and not isinstance(val, bool) for val in spec.values()
        )
    text = str(spec).strip()
    if text.isdigit():
        return True
    candidate = Path(text).expanduser()
    raw_obj: Any = None
    if candidate.is_file():
        try:
            raw_obj = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return True
    else:
        try:
            raw_obj = json.loads(text)
        except ValueError:
            return True
    if isinstance(raw_obj, Mapping):
        return any(
            isinstance(val, int) and not isinstance(val, bool) for val in raw_obj.values()
        )
    return True


def _parse_slice_mlp_spec(spec: str | int | Mapping[Any, Any], gguf_path: Path) -> dict[int, Any]:
    """Parse ``slice-mlp`` width spec into ``{layer_idx: target_width_or_indices}``."""
    from actuator.compress._gguf_io import read_gguf_header

    if isinstance(spec, Mapping):
        raw_obj: Any = dict(spec)
    elif isinstance(spec, int) and not isinstance(spec, bool):
        raw_obj = spec
    else:
        text = str(spec).strip()
        candidate = Path(text).expanduser()
        if candidate.is_file():
            try:
                raw_obj = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ActuatorRefusal(
                    f"Could not read --slice-mlp file {candidate}: {exc}."
                ) from None
        elif text.isdigit():
            raw_obj = int(text)
        else:
            try:
                raw_obj = json.loads(text)
            except ValueError as exc:
                raise ActuatorRefusal(
                    f"Could not parse --slice-mlp {spec!r}: expected an integer width, a JSON "
                    f"mapping like '{{\"0\": 4096}}', or a JSON file path ({exc})."
                ) from None

    if isinstance(raw_obj, int) and not isinstance(raw_obj, bool):
        if raw_obj <= 0:
            raise ActuatorRefusal(f"--slice-mlp width must be positive, got {raw_obj}.")
        header = read_gguf_header(gguf_path)
        layers: list[int] = []
        has_moe_exps = False
        for tensor in header.tensors:
            if tensor.name.startswith("blk.") and tensor.name.endswith(".ffn_down.weight"):
                parts = tensor.name.split(".")
                if len(parts) >= 3 and parts[1].isdigit():
                    layers.append(int(parts[1]))
            elif tensor.name.startswith("blk.") and tensor.name.endswith(".ffn_down_exps.weight"):
                has_moe_exps = True
        if not layers:
            if has_moe_exps:
                raise ActuatorRefusal(
                    f"{gguf_path} contains MoE expert MLP layers (ffn_down_exps.weight) only; "
                    "--slice-mlp supports dense ffn_down.weight layers only "
                    "(use prune-gguf / --prune-experts for MoE layers).",
                    code="incompatible_block",
                    facts={"path": str(gguf_path)},
                )
            raise ActuatorRefusal(
                f"{gguf_path} has no dense MLP ffn_down.weight tensors to slice.",
                code="incompatible_block",
                facts={"path": str(gguf_path)},
            )
        return {layer_idx: raw_obj for layer_idx in sorted(set(layers))}

    if isinstance(raw_obj, Mapping):
        parsed: dict[int, Any] = {}
        for k, v in raw_obj.items():
            try:
                idx = int(k)
            except (TypeError, ValueError):
                raise ActuatorRefusal(
                    f"--slice-mlp layer key {k!r} must be an integer layer index."
                ) from None
            parsed[idx] = v
        if not parsed:
            raise ActuatorRefusal("--slice-mlp mapping must not be empty.")
        return parsed

    raise ActuatorRefusal(
        f"--slice-mlp must resolve to a positive integer or layer-to-width mapping, "
        f"got {type(raw_obj).__name__}."
    )


def _collect_turn_texts(value: Any, out: list[str]) -> None:
    """Every text value in a data row (message contents, prompts, answers), each on its own."""
    if isinstance(value, str):
        if value.strip():
            out.append(value)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if key != "role":
                _collect_turn_texts(item, out)
    elif isinstance(value, list):
        for item in value:
            _collect_turn_texts(item, out)


def _render_row_plain(row: Any) -> str:
    if isinstance(row, str):
        return row.strip()
    if not isinstance(row, Mapping):
        return ""
    if isinstance(row.get("messages"), list):
        parts = []
        for msg in row["messages"]:
            if isinstance(msg, Mapping):
                role = str(msg.get("role") or "user").strip()
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    parts.append(f"{role}: {content.strip()}")
        return "\n".join(parts)
    if isinstance(row.get("text"), str):
        return row["text"].strip()
    pieces = []
    for key in ("instruction", "system", "prompt", "input", "question", "completion", "output", "response", "answer"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            pieces.append(val.strip())
    return "\n".join(pieces)


def _read_corpus_texts(data_path: str | Path | None) -> list[str]:
    from actuator.actuators._calibration import BUILTIN_GENERAL_ANCHORS

    if data_path is None:
        return list(BUILTIN_GENERAL_ANCHORS)
    path = Path(data_path).expanduser()
    if not path.is_file():
        raise ActuatorRefusal(f"--data file not found: {path}.")
    rows: list[Any] = []
    if path.suffix.lower() == ".jsonl":
        from actuator.data.jsonl import iter_jsonl_lines

        for line in iter_jsonl_lines(path.read_text(encoding="utf-8")):
            rows.append(json.loads(line.strip()))
    elif path.suffix.lower() == ".json":
        parsed = json.loads(path.read_text(encoding="utf-8"))
        rows = parsed if isinstance(parsed, list) else [parsed]
    else:
        rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    texts = [rendered for row in rows[:4096] if (rendered := _render_row_plain(row))]
    if not texts:
        return list(BUILTIN_GENERAL_ANCHORS)
    # Count both rendered rows and each bare turn text so byte-level BPE keeps both
    # space-prefixed and turn-initial tokens.
    turns: list[str] = []
    for row in rows[:4096]:
        _collect_turn_texts(row, turns)
    return texts + turns


def _resolve_trim_keep_ids(
    gguf_path: Path,
    trim_spec: str | int,
    texts: Sequence[str],
    *,
    tools_dir: str | Path | None = None,
) -> list[int]:
    """Compute merge/atom-closed keep IDs for ``trim_spec`` (``'auto'`` or integer K).

    Uses ``llama-tokenize`` as the primary counter across all supported GGUF tokenizer
    families (``gpt2``/``bpe``/``gemma4``, ``llama``, ``t5``), falling back to the
    pure-Python BPE counter only for ``gpt2``/``bpe`` when ``llama-tokenize`` is absent.
    """
    from actuator.compress import vocab_trim

    tok = vocab_trim.read_gguf_tokenizer(gguf_path)
    vocab_trim.tokenizer_family(tok, gguf_path)
    orig_vocab = len(tok.tokens)
    model_low = tok.model.strip().lower()
    try:
        counts = vocab_trim.count_tokens_llama_tokenize(gguf_path, texts, tools_dir=tools_dir)
    except ActuatorRefusal as exc:
        if (
            (exc.code == "incompatible_block" and model_low in ("gpt2", "bpe"))
            or vocab_trim.is_unsupported_bpe_llama_tokenize_failure(tok, exc)
        ):
            counts = vocab_trim.count_tokens_from_texts(gguf_path, texts)
        else:
            raise
    if trim_spec == "auto":
        target = min(orig_vocab, max(len(counts) * 2, min(orig_vocab, 32768)))
        try:
            return vocab_trim.rule_keep_set(gguf_path, counts, target)
        except ActuatorRefusal as exc:
            mandatory = (exc.facts or {}).get("mandatory_size")
            if isinstance(mandatory, int) and mandatory > target:
                return vocab_trim.rule_keep_set(gguf_path, counts, min(orig_vocab, mandatory))
            raise
    return vocab_trim.rule_keep_set(gguf_path, counts, int(trim_spec))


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
    """Validate pure-GGUF structural blocks, delegating to ``compat`` when available."""
    from actuator.recipes import compat

    chain_fn = getattr(compat, "validate_transform_chain", None)
    export_fn = getattr(compat, "validate_export_compatibility", None)
    if chain_fn is not None and export_fn is not None:
        chain_report = chain_fn(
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
        chain_report.raise_if_blocked()
        export_report = export_fn(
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
        export_report.raise_if_blocked()
        warnings = list(
            dict.fromkeys(
                [w.message for w in chain_report.warnings]
                + [w.message for w in export_report.warnings]
            )
        )
        return list(chain_report.canonical_order), warnings, export_report.as_dict()

    # Standalone pure-GGUF compatibility checks matching compat.py semantics.
    from actuator.compress.moe_prune import STOCK_ARRAY_FFN_ARCHS

    canonical_rank = {"prune_experts": 0, "slice_mlp": 1, "trim_vocab": 2}
    canonical_order = sorted(blocks, key=lambda b: canonical_rank.get(b, 99))
    warnings_out: list[str] = []

    if prune_experts is not None:
        if is_quantized:
            raise ActuatorRefusal(
                "Physical MoE expert pruning requires an unquantized 16-bit GGUF file; "
                "this input GGUF is already quantized. Nothing was written.",
                code="incompatible_block",
            )
        expert_count = traits.get("expert_count")
        if traits.get("is_moe") is False or (
            "expert_count" in traits and (expert_count is None or int(expert_count) <= 0)
        ):
            raise ActuatorRefusal(
                "Physical MoE expert pruning requires a Mixture-of-Experts model; "
                "this model is dense. Nothing was written.",
                code="incompatible_block",
            )
        used = traits.get("expert_used_count")
        if prune_experts <= 0 or (used is not None and prune_experts < int(used)):
            active_note = f"active expert_used_count ({int(used)})" if used is not None else "1"
            raise ActuatorRefusal(
                f"Requested kept expert count ({prune_experts}) is below {active_note}. "
                "Nothing was written.",
                code="incompatible_block",
            )
        if expert_count is not None and int(expert_count) > 0 and prune_experts > int(expert_count):
            raise ActuatorRefusal(
                f"Requested kept expert count ({prune_experts}) exceeds total expert_count "
                f"({int(expert_count)}). Nothing was written.",
                code="incompatible_block",
            )

    if slice_mlp is not None:
        if is_quantized:
            raise ActuatorRefusal(
                "Wanda per-layer MLP width slicing requires an unquantized 16-bit GGUF file; "
                "this input GGUF is already quantized. Nothing was written.",
                code="incompatible_block",
            )
        arch = str(traits.get("arch") or "").strip().lower()
        if not allow_custom_runtime and arch and arch not in STOCK_ARRAY_FFN_ARCHS:
            supported = ", ".join(sorted(STOCK_ARRAY_FFN_ARCHS))
            raise ActuatorRefusal(
                f"Wanda per-layer MLP width slicing on architecture {arch!r} is not natively "
                f"supported by stock llama.cpp (array feed_forward_length is stock-safe only on: "
                f"{supported}). Pass --allow-custom-runtime to opt in. Nothing was written.",
                code="incompatible_block",
            )

    if trim_vocab is not None:
        if bool(traits.get("has_hashed_ple")):
            raise ActuatorRefusal(
                "GGUF vocabulary trimming is incompatible with hashed n-gram per-layer "
                "embedding architectures. Nothing was written.",
                code="incompatible_block",
            )

    compat_dict: dict[str, Any] = {
        "ok": True,
        "blocks": list(blocks),
        "canonical_order": canonical_order,
        "warnings": warnings_out,
    }
    return canonical_order, warnings_out, compat_dict


def _say(line: str) -> None:
    print(f"  {line}", file=sys.stderr, flush=True)


def _write_receipt(receipt_path: Path, payload: Mapping[str, Any]) -> None:
    """Write ``compress.json`` atomically in ``receipt_path.parent``."""
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = receipt_path.with_name(f".{receipt_path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(receipt_path)


def execute_compress(args: Any) -> dict[str, Any]:
    """Validate and execute pure-GGUF structural compression and return a structured summary."""
    from actuator.compress import structural_judge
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
            "Select at least one GGUF compression block: prune-gguf (--experts K), "
            "slice-mlp (--width W), or trim-vocab (--vocab K|auto)."
        )

    has_structural_cut = (prune_experts is not None) or (slice_mlp is not None)
    max_kld = (
        structural_judge.validate_max_kld(raw_max_kld)
        if raw_max_kld is not None
        else structural_judge.OK_KLD
    )

    model_str = str(args.model)
    out_arg = Path(args.out)
    out_is_gguf_file = out_arg.suffix.lower() == ".gguf"
    out_dir = out_arg.parent if out_is_gguf_file else out_arg
    final_gguf_path = out_arg if out_is_gguf_file else (out_dir / "model.gguf")
    traits, is_gguf, is_quantized = _inspect_gguf_input(model_str)
    host_kind = hardware.detect().kind

    # Refuse weight-only MLP slicing before anything else when --imatrix is omitted.
    if slice_mlp is not None and imatrix_path is None and _slice_spec_needs_wanda(slice_mlp):
        if not allow_unverified:
            raise ActuatorRefusal(
                "slice-mlp (--slice-mlp) without --imatrix ranks MLP neurons by weight size "
                "alone, which destroys models (measured KLD 6.8 to 10.7 on real checkpoints). "
                "Pass --imatrix IMATRIX.gguf calibrated on representative text, or pass "
                "--allow-unverified explicitly to override. Nothing was written.",
                code="refused",
                facts={"flag": "--slice-mlp", "missing": "--imatrix"},
            )

    blocks: list[str] = []
    if prune_experts is not None:
        blocks.append("prune_experts")
    if slice_mlp is not None:
        blocks.append("slice_mlp")
    if trim_vocab is not None:
        blocks.append("trim_vocab")

    canonical_order, all_warnings, compat_dict = _validate_gguf_compress_compat(
        blocks,
        traits=traits,
        host_kind=host_kind,
        allow_custom_runtime=allow_custom,
        prune_experts=prune_experts,
        slice_mlp=slice_mlp,
        trim_vocab=trim_vocab,
        imatrix=imatrix_path is not None,
        is_quantized=is_quantized,
    )

    parsed_slice_widths: dict[int, Any] | None = None
    if slice_mlp is not None:
        if is_gguf and Path(model_str).expanduser().is_file():
            parsed_slice_widths = _parse_slice_mlp_spec(slice_mlp, Path(model_str).expanduser())
            needs_wanda = any(
                isinstance(val, int) and not isinstance(val, bool)
                for val in parsed_slice_widths.values()
            )
        else:
            needs_wanda = _slice_spec_needs_wanda(slice_mlp)
        if needs_wanda and imatrix_path is None:
            if not allow_unverified:
                raise ActuatorRefusal(
                    "slice-mlp (--slice-mlp) without --imatrix ranks MLP neurons by weight size "
                    "alone, which destroys models (measured KLD 6.8 to 10.7 on real checkpoints). "
                    "Pass --imatrix IMATRIX.gguf calibrated on representative text, or pass "
                    "--allow-unverified explicitly to override. Nothing was written.",
                    code="refused",
                    facts={"flag": "--slice-mlp", "missing": "--imatrix"},
                )
            all_warnings.append(
                "slice-mlp is running without --imatrix under --allow-unverified: "
                "weight-only neuron ranking frequently destroys model outputs."
            )

    judged_text: structural_judge.JudgeText | None = None
    if has_structural_cut and not allow_unverified:
        judged_text = (
            structural_judge.judge_text_from_file(judge_data)
            if judge_data is not None
            else structural_judge.default_judge_text()
        )

    plan_payload: dict[str, Any] = {
        "schema": "actuator.compress/v1",
        "dry_run": dry_run,
        "model": model_str,
        "out": str(out_arg),
        "blocks": blocks,
        "canonical_order": canonical_order,
        "model_traits": traits,
        "is_gguf": is_gguf,
        "is_quantized_input": is_quantized,
        "warnings": all_warnings,
        "compatibility": compat_dict,
    }
    if has_structural_cut:
        plan_payload["structural_judge"] = {
            "mode": "bypassed" if allow_unverified else "measured",
            "max_kld": max_kld,
            "wreck_kld": structural_judge.WRECK_KLD,
            "judge_text": judged_text.source if judged_text is not None else None,
        }

    if dry_run:
        return plan_payload

    current_gguf: Path | None = Path(model_str).expanduser() if is_gguf else None
    current_imatrix: Path | None = Path(imatrix_path).expanduser() if imatrix_path else None
    if current_imatrix is not None and not current_imatrix.is_file():
        raise ActuatorRefusal(
            f"--imatrix file does not exist or is not a readable file: {current_imatrix}. "
            "Pass a valid llama-imatrix GGUF file, or omit --imatrix. Nothing was written.",
            code="refused",
            facts={"flag": "--imatrix", "path": str(current_imatrix)},
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / "compress.json"
    steps_done: list[dict[str, Any]] = []

    if has_structural_cut and not allow_unverified:
        structural_judge._tools_bin(
            ("llama-perplexity",),
            what=structural_judge._WHAT,
            nothing=structural_judge._NOTHING,
            when_missing="; run once online so Actuator can fetch them, or pass --allow-unverified.",
        )

    if has_structural_cut:
        structural_src_gguf = current_gguf
        staged_paths: list[Path] = []
        cut_target_gguf: Path | None = None
        cut_staged_gguf: Path | None = None
        cut_target_im: Path | None = None
        cut_staged_im: Path | None = None
        structural_step_indices: list[int] = []

        try:
            if prune_experts is not None:
                if current_gguf is None or not current_gguf.is_file():
                    raise ActuatorRefusal(
                        "prune-gguf (--prune-experts) requires an unquantized 16-bit GGUF file "
                        "as MODEL (or use `actuator export MODEL --gguf --prune-experts K --out DIR`)."
                    )
                from actuator.compress.moe_prune import prune_moe_experts

                dst_gguf = (
                    out_dir / "pruned-experts.gguf"
                    if (slice_mlp is not None or trim_vocab is not None)
                    else final_gguf_path
                )
                staged_gguf = out_dir / f".{dst_gguf.name}.staged.gguf"
                staged_paths.append(staged_gguf)
                dst_im = out_dir / "imatrix-pruned.gguf" if current_imatrix is not None else None
                staged_im = (
                    out_dir / f".{dst_im.name}.staged.gguf" if dst_im is not None else None
                )
                if staged_im is not None:
                    staged_paths.append(staged_im)
                res = prune_moe_experts(
                    current_gguf,
                    staged_gguf,
                    keep_experts=int(prune_experts),
                    imatrix_src=current_imatrix,
                    imatrix_dst=staged_im,
                )
                current_gguf = res.dst_gguf
                cut_target_gguf = dst_gguf
                cut_staged_gguf = res.dst_gguf
                if res.imatrix_dst is not None:
                    current_imatrix = res.imatrix_dst
                    cut_target_im = dst_im
                    cut_staged_im = res.imatrix_dst
                structural_step_indices.append(len(steps_done))
                steps_done.append(
                    {
                        "block": "prune_experts",
                        "dst_gguf": str(dst_gguf),
                        "original_expert_count": res.original_expert_count,
                        "kept_expert_counts": res.kept_expert_counts,
                        "src_bytes": res.src_bytes,
                        "dst_bytes": res.dst_bytes,
                        "imatrix_dst": str(dst_im) if dst_im is not None else None,
                    }
                )

            if slice_mlp is not None:
                if current_gguf is None or not current_gguf.is_file():
                    raise ActuatorRefusal(
                        "slice-mlp (--slice-mlp) requires an unquantized 16-bit GGUF file as MODEL."
                    )
                from actuator.compress.moe_prune import slice_mlp_widths

                widths = (
                    parsed_slice_widths
                    if (parsed_slice_widths is not None and prune_experts is None)
                    else _parse_slice_mlp_spec(slice_mlp, current_gguf)
                )
                dst_gguf = (out_dir / "sliced-mlp.gguf") if trim_vocab is not None else final_gguf_path
                staged_gguf = out_dir / f".{dst_gguf.name}.staged.gguf"
                staged_paths.append(staged_gguf)
                dst_im = out_dir / "imatrix-sliced.gguf" if current_imatrix is not None else None
                staged_im = (
                    out_dir / f".{dst_im.name}.staged.gguf" if dst_im is not None else None
                )
                if staged_im is not None:
                    staged_paths.append(staged_im)
                res = slice_mlp_widths(
                    current_gguf,
                    staged_gguf,
                    widths=widths,
                    imatrix_src=current_imatrix,
                    imatrix_dst=staged_im,
                    allow_custom_runtime=allow_custom,
                )
                current_gguf = res.dst_gguf
                cut_target_gguf = dst_gguf
                cut_staged_gguf = res.dst_gguf
                if res.imatrix_dst is not None:
                    current_imatrix = res.imatrix_dst
                    cut_target_im = dst_im
                    cut_staged_im = res.imatrix_dst
                structural_step_indices.append(len(steps_done))
                steps_done.append(
                    {
                        "block": "slice_mlp",
                        "dst_gguf": str(dst_gguf),
                        "layer_widths": list(res.layer_widths),
                        "src_bytes": res.src_bytes,
                        "dst_bytes": res.dst_bytes,
                        "imatrix_dst": str(dst_im) if dst_im is not None else None,
                    }
                )

            assert cut_target_gguf is not None and cut_staged_gguf is not None
            assert structural_src_gguf is not None
            if not allow_unverified:
                assert judged_text is not None
                judge_log = cut_target_gguf.with_name(cut_target_gguf.name + ".judge.log")
                measured = structural_judge.measure_cut(
                    structural_src_gguf,
                    cut_staged_gguf,
                    judged_text,
                    work_dir=out_dir,
                    log=judge_log,
                    say=_say,
                )
                state = structural_judge.classify_cut(measured, max_kld=max_kld)
                summary_line = structural_judge.describe_cut(measured)
                verdict_payload: dict[str, Any] = {
                    "state": state,
                    "promoted": state == "ok",
                    "max_kld": max_kld,
                    "wreck_kld": structural_judge.WRECK_KLD,
                    "measured": measured,
                    "summary": summary_line,
                    "judge_log": str(judge_log),
                }
                plan_payload["structural_verdict"] = verdict_payload
                if state != "ok":
                    for idx in structural_step_indices:
                        steps_done[idx]["dst_gguf"] = None
                        steps_done[idx]["imatrix_dst"] = None
                        steps_done[idx]["promoted"] = False
                    refused_receipt = {
                        **plan_payload,
                        "promoted": False,
                        "steps": steps_done,
                        "artifact": None,
                        "receipt_path": str(receipt_path),
                    }
                    _write_receipt(receipt_path, refused_receipt)
                    raise structural_judge.refuse_cut(
                        measured,
                        state=state,
                        max_kld=max_kld,
                        receipt_path=receipt_path,
                        has_imatrix=imatrix_path is not None,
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

            cut_staged_gguf.replace(cut_target_gguf)
            current_gguf = cut_target_gguf
            if cut_staged_im is not None and cut_target_im is not None:
                cut_staged_im.replace(cut_target_im)
                current_imatrix = cut_target_im
            for idx in structural_step_indices:
                steps_done[idx]["promoted"] = True
        finally:
            for path in staged_paths:
                path.unlink(missing_ok=True)

    if trim_vocab is not None:
        if current_gguf is None or not current_gguf.is_file():
            raise ActuatorRefusal(
                "trim-vocab (--trim-vocab) requires a quantized GGUF file as MODEL "
                "(or use `actuator export MODEL --gguf --trim-vocab K --out DIR`)."
            )
        from actuator.compress import vocab_trim

        texts = _read_corpus_texts(data_path)
        keep_ids = _resolve_trim_keep_ids(current_gguf, trim_vocab, texts)
        dst_gguf = final_gguf_path
        res = vocab_trim.trim_gguf_vocab(
            current_gguf,
            dst_gguf,
            keep_ids,
            calibration_texts=texts,
        )
        current_gguf = res.dst_gguf
        steps_done.append(
            {
                "block": "trim_vocab",
                "dst_gguf": str(res.dst_gguf),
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
                    "Kept token embeddings and output rows were copied byte-for-byte with zero "
                    "requantization; dropped vocabulary entries cannot be generated on off-domain text."
                ),
            }
        )

    plan_payload["promoted"] = True
    plan_payload["steps"] = steps_done
    plan_payload["artifact"] = str(current_gguf) if current_gguf is not None else str(out_dir)
    plan_payload["receipt_path"] = str(receipt_path)
    _write_receipt(receipt_path, plan_payload)
    return plan_payload


def _run_gguf_compress(args: argparse.Namespace) -> int:
    summary = execute_compress(args)
    as_json = bool(getattr(args, "as_json", False))
    if as_json:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    for warning in summary.get("warnings", ()):
        print(f"  warning: {warning}", file=sys.stderr)
    if summary.get("dry_run"):
        print(f"  compress dry-run: {summary['model']} -> {summary['out']}")
        print(f"  canonical order: {' -> '.join(summary['canonical_order'])}")
        print("  nothing was written to disk.")
        return 0
    print(f"  compressed {summary['model']} -> {summary['artifact']}")
    for step in summary.get("steps", ()):
        print(f"    {step['block']}: done")
    verdict = summary.get("structural_verdict")
    if isinstance(verdict, Mapping):
        print(f"  structural judge ({verdict.get('state')}): {verdict.get('summary')}")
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
        print(f"  recover dry-run (eora, rank={summary['rank']}): {summary['quantized']} -> {summary['out']}")
        print(f"  16-bit reference: {summary['against']}")
        print("  nothing was written to disk.")
        return 0
    for line in [
        *labelled(
            "Saved",
            [
                f"{summary['adapter_path']} (EoRA LoRA rank={summary['rank']}, "
                f"{summary['layers_recovered']} layers recovered)"
            ],
        ),
        *labelled("Next", [str(summary.get("vllm_example") or "")]),
    ]:
        print(line)
    return 0


def _run_draft_head(args: argparse.Namespace) -> int:
    from actuator.compress.draft_head import train_draft_head

    summary = train_draft_head(
        str(args.model),
        data=getattr(args, "data", None),
        out=Path(args.out),
        method=str(getattr(args, "method", "eagle3") or "eagle3"),
        steps=getattr(args, "steps", None),
        epochs=getattr(args, "epochs", None),
        gguf_out=getattr(args, "gguf_out", None),
        draft_arch=getattr(args, "draft_arch", None),
        sglang_url=getattr(args, "sglang_url", None),
        mooncake_url=getattr(args, "mooncake_url", None),
        mooncake_master=getattr(args, "mooncake_master", None),
        export_anyway=bool(getattr(args, "export_anyway", False)),
        dry_run=bool(getattr(args, "dry_run", False)),
    )
    if bool(getattr(args, "as_json", False)):
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    if summary.get("dry_run"):
        print(f"  draft-head dry-run ({summary['method']}): {summary['target_model']} -> {summary['out']}")
        print(f"  compatible on this host: {summary['compatible']} (addon installed: {summary['addon_installed']})")
        svc = summary.get("services") or {}
        if svc.get("mode") == "offline_colocated":
            print("  service mode: offline_colocated (precomputed hidden states; no external services)")
        else:
            print(
                f"  service mode: {svc.get('mode', 'disaggregated_external')} "
                f"(sglang={svc.get('sglang_url')}, mooncake={svc.get('mooncake_url')}, "
                f"master={svc.get('mooncake_master')})"
            )
        print("  nothing was written to disk.")
        return 0
    cmds = summary.get("launch_commands") or {}
    next_lines = [str(v) for v in cmds.values() if v]
    for line in [
        *labelled("Saved", [f"{summary['draft_dir']} ({summary['method']} speculative draft head)"]),
        *(labelled("Next", next_lines) if next_lines else []),
    ]:
        print(line)
    return 0


def _run_search(args: argparse.Namespace) -> int:
    from actuator.compress.quant_search import search_quant_config

    summary = search_quant_config(
        str(args.model),
        target_vram=str(args.target_vram),
        out=Path(args.out),
        context=int(getattr(args, "context", 32768)),
        data=getattr(args, "data", None),
        eval_data=getattr(args, "eval_data", None),
        trials=int(getattr(args, "trials", 8)),
        max_kld=getattr(args, "max_kld", None),
        seed=int(getattr(args, "seed", 42)),
        export_anyway=bool(getattr(args, "export_anyway", False)),
        dry_run=bool(getattr(args, "dry_run", False)),
    )
    if bool(getattr(args, "as_json", False)):
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
        return 0
    if summary.get("dry_run"):
        print(
            f"  search dry-run: {summary['model']} (target_vram={summary['target_vram']}, "
            f"context={summary['context']}, trials={summary['trials_requested']})"
        )
        print("  nothing was written to disk.")
        return 0
    best = summary.get("best_trial")
    if isinstance(best, Mapping):
        params = best.get("params") or {}
        metrics = best.get("metrics") or {}
        print(
            f"  best config: vram_scale={params.get('target_vram_scale')} "
            f"alloc={params.get('alloc_mode')} "
            f"kv={params.get('kv_quant')} cpu_moe={params.get('cpu_moe')} "
            f"(kld={metrics.get('kld_mean')}, tok/s={metrics.get('generated_tokens_per_second')})"
        )
    else:
        print("  no feasible configuration met all VRAM and EOS sanity constraints.")
    print(f"  receipt: {summary['receipt_path']}")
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
            f"  compose-prompts dry-run: {len(summary['components'])} bundles -> "
            f"{summary['num_prefix_tokens']} prefix tokens (insert_position={summary['insert_position']})"
        )
        if summary.get("remaining_context") is not None:
            print(
                f"  context budget: {summary['remaining_context']} tokens remaining "
                f"(max_model_len={summary['max_model_len']})"
            )
        print("  nothing was written to disk.")
        return 0
    for line in [
        *labelled(
            "Saved",
            [
                f"{summary['out_dir']} ({summary['num_prefix_tokens']} prefix tokens across "
                f"{len(summary['components'])} experts, insert_position={summary['insert_position']})"
            ],
        ),
        *labelled(
            "Serve",
            [
                "HF inputs_embeds only: actuator.load_cartridge(out_dir).prepare_inputs_embeds(model, input_ids)"
            ],
        ),
    ]:
        print(line)
    return 0


def run(args: argparse.Namespace) -> int:
    from actuator.cli import launch

    with launch.stops_on_sigterm():
        if args.compress_command == "rotate":
            return _run_rotate(args)
        if args.compress_command == "prune":
            return _run_prune(args)
        if args.compress_command in ("prune-gguf", "slice-mlp", "trim-vocab"):
            return _run_gguf_compress(args)
        if args.compress_command == "recover":
            return _run_recover(args)
        if args.compress_command == "draft-head":
            return _run_draft_head(args)
        if args.compress_command == "search":
            return _run_search(args)
        if args.compress_command == "compose-prompts":
            return _run_compose_prompts(args)
        raise ActuatorRefusal(f"Unknown compress subcommand {args.compress_command!r}.")
