"""Export CLI argument registration, run-artifact inspection, and bundle/kernel-kit exporters."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from actuator.actuators.export import (
    ExportRefused,
    export_harness_bundle,
    export_harness_patch,
    export_kernel_kit,
)
from actuator.actuators.quantize import (
    EXPORT_LOG,
    GGUF_DEFAULT,
    TORCHAO_SCHEMES,
    TORCHAO_UNSUPPORTED,
)
from actuator.cli._render import labelled
from actuator.errors import ActuatorRefusal

BLOCKED_RECORD = "blocked-export.json"


def _add_export_format_group(parser: argparse.ArgumentParser) -> None:
    form = parser.add_mutually_exclusive_group(required=True)
    form.add_argument(
        "--gguf", action="store_true", help="GGUF, the file Ollama, LM Studio and llama.cpp run"
    )
    form.add_argument(
        "--merged",
        "--merge",
        dest="merged",
        action="store_true",
        help="a standalone Hugging Face checkpoint (merges a LoRA adapter onto its original)",
    )
    form.add_argument(
        "--torchao",
        nargs="?",
        const="",
        metavar="SCHEME",
        help=(
            "a checkpoint quantized by torchao, which transformers and vLLM load, in one of "
            "training.qat_scheme's schemes; without SCHEME, a run trained with one exports "
            "in it: "
        )
        + "; ".join(f"{n}: {w}" for n, w in TORCHAO_SCHEMES.items())
        + f". Not written on this install: {', '.join(TORCHAO_UNSUPPORTED)}",
    )
    form.add_argument(
        "--vllm",
        metavar="SCHEME",
        help=(
            "a checkpoint vLLM serves, quantized by llm-compressor to its scheme (W4A16, "
            "W8A8, FP8_DYNAMIC, NVFP4, ...); llm-compressor runs in its own environment, "
            "which the installer adds with --with-llmcompressor"
        ),
    )
    form.add_argument(
        "--mlx", action="store_true", help="MLX, which mlx_lm and LM Studio load on a Mac"
    )
    form.add_argument(
        "--adapter",
        action="store_true",
        help="the LoRA adapter a run kept, unmerged, to load beside the original model",
    )
    form.add_argument(
        "--lora-gguf",
        action="store_true",
        help=(
            "a llama.cpp --lora GGUF adapter written directly from a PEFT LoRA adapter (no "
            "16-bit base model required)"
        ),
    )
    form.add_argument(
        "--bundle",
        action="store_true",
        help=(
            "a coupled delivery bundle (<out>/bundle/) with adapter, harness patch, "
            "verifiers manifest, verdict, and SHA-256 bundle_manifest.json"
        ),
    )
    form.add_argument(
        "--harness-patch",
        dest="harness_patch",
        action="store_true",
        help=(
            "a harness patch delivery bundle (<out>/bundle/) with harness patch diffs, "
            "verifiers manifest, verdict, and SHA-256 bundle_manifest.json"
        ),
    )
    form.add_argument(
        "--kernel-kit",
        dest="kernel_kit",
        action="store_true",
        help=(
            "a self-contained GPU kernel serving-kit (<out>/serving-kit/) with verified "
            "kernels, modes.json, vLLM custom-op plugin, preflight launcher, and SHA-256 "
            "manifest.json"
        ),
    )
    form.add_argument(
        "--format",
        dest="export_format",
        choices=("kernel-kit",),
        default=None,
        help="explicit serving-kit export format alias ('kernel-kit')",
    )


def _add_export_gguf_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--quant",
        default=None,
        metavar="T1,T2,...",
        help=(
            "with --gguf: one or more of llama-quantize's types, comma-separated, each "
            f"written from one conversion: {GGUF_DEFAULT} (default; about a third of f16's "
            "size), q8_0, q6_k, q5_k_m, q4_k_s, q3_k_m, iq3_xs, q2_k, f16, bf16 and every "
            "other type llama.cpp lists"
        ),
    )
    parser.add_argument(
        "--imatrix",
        action="store_true",
        help=(
            "with --gguf: quantize with an importance matrix built from the run's training "
            "rows or --calibration-data (llama-imatrix), for better small types"
        ),
    )
    parser.add_argument(
        "--target-vram",
        default=None,
        metavar="SIZE",
        help=(
            "with --gguf: dynamic mixed-precision allocation targeting a VRAM budget (for "
            "example 8GB or 12GiB), verified via llama-quantize --dry-run"
        ),
    )
    parser.add_argument(
        "--max-kld",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "with --gguf: bracket-search dynamic tiers for the smallest profile achieving "
            "mean KLD <= FLOAT"
        ),
    )
    parser.add_argument(
        "--alloc-mode",
        choices=("imatrix", "kl-surrogate"),
        default="imatrix",
        help="with --gguf --target-vram: sensitivity allocator mode (default: imatrix)",
    )
    parser.add_argument(
        "--allocation",
        default=None,
        metavar="MASK.json",
        help=(
            "with --gguf: apply an existing portable allocation-mask.json instead of solving "
            "a new one"
        ),
    )
    parser.add_argument(
        "--context",
        type=int,
        default=None,
        metavar="TOKENS",
        help="with --gguf: target context length for VRAM and KV-cache budgeting (default 4096)",
    )
    parser.add_argument(
        "--kv-quant",
        default=None,
        metavar="DTYPE",
        help=(
            "KV-cache quantization: for --gguf (f16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1) "
            "or for --vllm (fp8)"
        ),
    )
    parser.add_argument(
        "--cpu-moe",
        default=None,
        metavar="auto|N",
        help=(
            "with --gguf: offload MoE routed expert layers to CPU RAM ('auto' or "
            "non-negative integer layer count)"
        ),
    )
    parser.add_argument(
        "--calibration-mode",
        default="full",
        choices=("full", "assistant-dense", "assistant-masked", "assistant-only"),
        help=(
            "calibration preparation mode: full (default), assistant-dense (compacts verbose "
            "tool outputs and blends general anchors), assistant-masked (GGUF PyTorch "
            "hooks), or assistant-only (GGUF assistant turns blended with general anchors)"
        ),
    )
    parser.add_argument(
        "--calibration-data",
        default=None,
        metavar="FILE",
        help="rows file (JSONL, JSON, CSV, Parquet, or TXT) for --imatrix, --vllm, or --mlx",
    )
    parser.add_argument(
        "--calibration-mix",
        type=float,
        default=0.3,
        metavar="RATIO",
        help="general-domain anchor blend ratio for assistant calibration modes (default 0.3)",
    )
    parser.add_argument(
        "--eval-data",
        default=None,
        metavar="FILE",
        help=(
            "with --gguf: disjoint evaluation rows file for --max-kld or quantized verdict "
            "on external models"
        ),
    )
    parser.add_argument(
        "--prune-experts",
        type=int,
        default=None,
        metavar="INT",
        help="with --gguf: physically prune MoE experts to INT per layer before quantization",
    )
    parser.add_argument(
        "--trim-vocab",
        default=None,
        metavar="VAL",
        help=(
            "with --gguf: Rule-P BPE vocabulary trimming after quantization ('auto' or "
            "positive integer); shrinks embedding/output tables by dropping unused tokens "
            "(dropped tokens cannot be produced as single tokens on off-domain text)"
        ),
    )
    parser.add_argument(
        "--allow-unverified",
        action="store_true",
        help="with --gguf --prune-experts: skip the post-pruning structural KLD gate",
    )
    parser.add_argument(
        "--allow-custom-runtime",
        action="store_true",
        help="with --gguf: allow transforms that require a patched non-stock runtime",
    )
    parser.add_argument(
        "--no-nextn",
        action="store_true",
        help="with --gguf: omit built-in NextN/MTP layers where supported by the converter",
    )
    parser.add_argument(
        "--mtp",
        action="store_true",
        help=(
            "with --gguf: export built-in NextN/MTP layers and pass --nextn to llama-imatrix "
            "where supported by the converter"
        ),
    )
    parser.add_argument(
        "--ollama",
        default=None,
        metavar="NAME",
        help=(
            "with --gguf: also add the model to Ollama under NAME (`ollama create`); with "
            "several types, one model per type, NAME:<type>. A NAME Ollama already has is "
            "refused unless --replace is given"
        ),
    )
    parser.add_argument(
        "--ollama-replace",
        "--replace",
        dest="ollama_replace",
        action="store_true",
        help="with --ollama: replace the model of that name Ollama already has",
    )
    parser.add_argument(
        "--converter",
        default=None,
        metavar="PATH",
        help=(
            "with --gguf: a GGUF converter to use instead of the one Actuator installs, for "
            "example llama.cpp's convert_hf_to_gguf.py; a converter script runs under "
            "Actuator's Python and needs its own requirements there; or give the command "
            "that runs it"
        ),
    )


def _add_export_runtime_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--lora-dtype",
        default=None,
        choices=("q8_0", "f16", "bf16", "f32"),
        help=(
            "with --lora-gguf: tensor precision for the exported LoRA GGUF (default q8_0; "
            "tensors whose inner dimension is not a multiple of 32 fall back to f16)"
        ),
    )
    parser.add_argument(
        "--base-gguf",
        default=None,
        metavar="FILE",
        help=(
            "with --lora-gguf: optional base .gguf file used to derive architecture and "
            "verify tensor shapes when exporting an adapter without actuator_gguf_base.json"
        ),
    )
    parser.add_argument(
        "--acl-scope",
        default=None,
        metavar="SCOPE",
        help=(
            "with --bundle or --harness-patch: ACL scope tag (public, org, tenant:<id>, or "
            "group:<id>)"
        ),
    )
    parser.add_argument(
        "--parity-receipt",
        dest="parity_receipt",
        default=None,
        metavar="PATH",
        help=(
            "with --kernel-kit: JSON file declaring measured full-model prompt parity "
            "(token_identical or within_dtype_tol with num_prompts >= 1)"
        ),
    )
    parser.add_argument(
        "--pre-transform",
        default="none",
        choices=("none", "spinquant", "smoothquant", "awq", "quip"),
        help="with --vllm: optional pre-quantization transform (default none)",
    )
    parser.add_argument(
        "--algorithm",
        default="rtn",
        choices=("rtn", "gptq", "autoround"),
        help="with --vllm: quantization algorithm (default rtn)",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=None,
        metavar="INT",
        help="with --vllm: optional Hadamard block size for spinquant or quip transforms",
    )
    parser.add_argument(
        "--mlx-method",
        default="convert",
        choices=("convert", "dynamic-quant", "gptq", "dwq", "awq"),
        help="with --mlx: mlx-lm compression tool (default convert)",
    )
    parser.add_argument(
        "--q-mode",
        default="affine",
        choices=("affine", "mxfp4", "nvfp4", "mxfp8"),
        help="with --mlx: quantization mode (default affine)",
    )
    parser.add_argument(
        "--q-group-size",
        type=int,
        default=None,
        metavar="INT",
        help="with --mlx: quantization group size (for example 16, 32, 64, 128)",
    )
    parser.add_argument(
        "--quant-predicate",
        default=None,
        choices=("mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6"),
        help="with --mlx: affine mixed-bit quantization predicate preset",
    )
    parser.add_argument(
        "--target-bpw",
        type=float,
        default=None,
        metavar="FLOAT",
        help="with --mlx --mlx-method dynamic-quant: target bits per weight (for example 4.5)",
    )
    parser.add_argument(
        "--dwq-cache-targets",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "with --mlx --mlx-method dwq: cache teacher logits to disk before distillation "
            "(enabled by default; pass --no-dwq-cache-targets to disable)"
        ),
    )
    parser.add_argument(
        "--q-bits",
        type=int,
        choices=(2, 3, 4, 5, 6, 8),
        default=None,
        help=(
            "with --mlx: quantize to 2, 3, 4, 5, 6, or 8 bits per weight (default: weights' "
            "own type)"
        ),
    )
    parser.add_argument(
        "--no-judge",
        action="store_true",
        help=(
            "do not judge a run's quantized GGUF files against its 16-bit model on the run's "
            "unseen rows (judged by default)"
        ),
    )
    parser.add_argument(
        "--export-anyway",
        action="store_true",
        help=(
            "export a model the run's gate blocked: ARTIFACT is that run's folder, "
            "export-native.scoring, or adapter; the export says it was blocked"
        ),
    )
    parser.add_argument("--out", required=True, metavar="DIR", help="a new or empty directory")
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help=(
            "print every detail instead of the short account: with --gguf the converter's, "
            "the quantizer's and the comparison's own output as they run (by default it goes "
            f"to the file DIR{EXPORT_LOG}, beside DIR); each file's identity; and the "
            "libraries' warnings"
        ),
    )


def add_export_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "artifact",
        help=(
            "a model directory, run directory, or Hugging Face Hub ID (owner/repo[@rev]): a "
            "run's folder (the model it kept), its export-native, its LoRA adapter "
            "(export-adapter, merged onto the original for every format but --adapter), any "
            "local model or adapter, or a Hub repo ID"
        ),
    )
    _add_export_format_group(parser)
    _add_export_runtime_flags(parser)
    _add_export_gguf_flags(parser)


def add_push_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "artifact",
        help=(
            "a run's directory (its export-adapter or export-native is pushed), its "
            "export-adapter or export-native, or a directory `actuator export` wrote"
        ),
    )
    parser.add_argument(
        "--repo",
        required=True,
        metavar="NAME",
        help="the Hugging Face repository: owner/name, or name in your own account",
    )
    parser.add_argument(
        "--public", action="store_true", help="make a new repository public (default: private)"
    )
    parser.add_argument(
        "--export-anyway",
        action="store_true",
        help=(
            "upload a model the run's gate held back (that run's folder, "
            "export-native.scoring or adapter, which it keeps); its model card says it was "
            "held back"
        ),
    )


def is_bundle_dir(path: Path) -> bool:
    return (path / "bundle_manifest.json").is_file()


def is_harness_patch_dir(path: Path) -> bool:
    return (
        ((path / "patch_metadata.json").is_file() or (path / "patch.diff").is_file())
        and not (path / "config.json").is_file()
        and not (path / "adapter_config.json").is_file()
    )


def read_json_mapping(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _inspect_run_dir(target: Path, info: dict[str, Any]) -> dict[str, Any]:
    receipt = read_json_mapping(target / "receipt.json") or {}
    info["run_dir"], info["receipt_path"] = str(target), str(target / "receipt.json")
    if isinstance(receipt.get("acl_scope"), str):
        info["acl_scope"] = receipt["acl_scope"]
    bundle_dir = target / "bundle"
    if is_bundle_dir(bundle_dir):
        info["bundle_dir"] = str(bundle_dir)
        manifest = read_json_mapping(bundle_dir / "bundle_manifest.json") or {}
        if info["acl_scope"] is None and isinstance(manifest.get("acl_scope"), str):
            info["acl_scope"] = manifest["acl_scope"]
    for cand in (target / "export-adapter", target / "adapter", bundle_dir / "adapter"):
        if (cand / "adapter_config.json").is_file():
            info["adapter_dir"] = str(cand)
            break
    for cand in (target / "harness_patch", bundle_dir / "harness_patch"):
        if cand.is_dir() and (
            (cand / "patch_metadata.json").is_file() or (cand / "patch.diff").is_file()
        ):
            info["harness_patch_dir"] = str(cand)
            break
    for cand in (
        target / "verifiers" / "manifest.json",
        bundle_dir / "verifiers" / "manifest.json",
    ):
        if cand.is_file():
            info["verifiers_manifest_path"] = str(cand)
            break
    for cand in (
        target / "harness_verdict.json",
        target / "verdict.json",
        bundle_dir / "verdict.json",
    ):
        if cand.is_file():
            info["verdict_path"] = str(cand)
            break
    rec_kind = str(receipt.get("artifact_kind") or "").strip()
    if rec_kind in ("bundle", "harness_patch"):
        info["kind"] = rec_kind
    elif info["bundle_dir"] or (info["harness_patch_dir"] and info["adapter_dir"]):
        info["kind"] = "bundle"
    elif info["harness_patch_dir"]:
        info["kind"] = "harness_patch"
    elif (target / "export-native" / "config.json").is_file():
        info["kind"] = "model"
    elif info["adapter_dir"]:
        info["kind"] = "adapter"
    else:
        info["kind"] = "run"
    return info


def inspect_run_artifact(path: str | Path) -> dict[str, Any]:
    """Inspect a run, model, adapter, ``bundle``, or ``harness_patch`` directory."""
    target = Path(path).expanduser()
    info: dict[str, Any] = {
        "path": str(target),
        "kind": "unknown",
        "run_dir": None,
        "bundle_dir": None,
        "adapter_dir": None,
        "harness_patch_dir": None,
        "verifiers_manifest_path": None,
        "verdict_path": None,
        "receipt_path": None,
        "acl_scope": None,
    }
    if not target.is_dir():
        return info
    if is_bundle_dir(target):
        manifest = read_json_mapping(target / "bundle_manifest.json") or {}
        kind = str(manifest.get("artifact_kind") or "bundle")
        info["kind"] = kind if kind in ("bundle", "harness_patch") else "bundle"
        info["bundle_dir"] = str(target)
        if (target / "adapter" / "adapter_config.json").is_file():
            info["adapter_dir"] = str(target / "adapter")
        if (target / "harness_patch").is_dir():
            info["harness_patch_dir"] = str(target / "harness_patch")
        if (target / "verifiers" / "manifest.json").is_file():
            info["verifiers_manifest_path"] = str(target / "verifiers" / "manifest.json")
        if (target / "verdict.json").is_file():
            info["verdict_path"] = str(target / "verdict.json")
        if (target / "receipt.json").is_file():
            info["receipt_path"] = str(target / "receipt.json")
        elif (target.parent / "receipt.json").is_file():
            info["run_dir"], info["receipt_path"] = (
                str(target.parent),
                str(target.parent / "receipt.json"),
            )
        if isinstance(manifest.get("acl_scope"), str):
            info["acl_scope"] = manifest["acl_scope"]
        return info
    if is_harness_patch_dir(target):
        info["kind"], info["harness_patch_dir"] = "harness_patch", str(target)
        if (target.parent / "receipt.json").is_file():
            info["run_dir"], info["receipt_path"] = (
                str(target.parent),
                str(target.parent / "receipt.json"),
            )
            for name in ("harness_verdict.json", "verdict.json"):
                if (target.parent / name).is_file():
                    info["verdict_path"] = str(target.parent / name)
                    break
            if (target.parent / "verifiers" / "manifest.json").is_file():
                info["verifiers_manifest_path"] = str(target.parent / "verifiers" / "manifest.json")
        return info
    if (target / "receipt.json").is_file():
        return _inspect_run_dir(target, info)
    if (target / "adapter_config.json").is_file() and not (target / "config.json").is_file():
        info["kind"], info["adapter_dir"] = "adapter", str(target)
        cfg = read_json_mapping(target / "adapter_config.json") or {}
        if isinstance(cfg.get("acl_scope"), str):
            info["acl_scope"] = cfg["acl_scope"]
        if (target.parent / "receipt.json").is_file():
            info["run_dir"], info["receipt_path"] = (
                str(target.parent),
                str(target.parent / "receipt.json"),
            )
        return info
    if (target / "config.json").is_file():
        info["kind"] = "model"
        if (target.parent / "receipt.json").is_file():
            info["run_dir"], info["receipt_path"] = (
                str(target.parent),
                str(target.parent / "receipt.json"),
            )
    return info


def export_bundle_or_patch(
    args: Any,
    candidate: Path,
    *,
    format_name: str,
    record_blocked: Callable[[Path, Path | None, Path, bool], None],
) -> int:
    from actuator.actuators import quantize

    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            (
                f"--out {out} already exists and is not an empty directory; export writes a "
                "new one and never replaces a model. Pass a new --out."
            )
        )
    info = inspect_run_artifact(candidate)
    run = Path(info["run_dir"]) if info["run_dir"] else None
    blocked = False
    if run is not None:
        if ((read_json_mapping(run / "receipt.json") or {}).get("export") or {}).get("blocked"):
            quantize.refuse_held(run, candidate, export_anyway=bool(args.export_anyway))
            blocked = True
    else:
        held = quantize.held_back_by(candidate)
        if held is not None:
            quantize.refuse_held(held, candidate, export_anyway=bool(args.export_anyway))
            run = held
            blocked = True
    if args.export_anyway and not blocked:
        raise ActuatorRefusal(
            (
                f"--export-anyway exports an artifact a run's gate blocked, and {candidate} "
                "is not one. Leave out --export-anyway. Nothing was exported."
            )
        )
    adapter_dir = (
        Path(info["adapter_dir"])
        if format_name == "bundle" and info["adapter_dir"] is not None
        else None
    )
    patch_dir = Path(info["harness_patch_dir"]) if info["harness_patch_dir"] is not None else None
    if format_name == "harness_patch" and patch_dir is None:
        raise ActuatorRefusal(
            (
                "--harness-patch requires a harness_patch directory (patch_metadata.json or "
                f"patch.diff), and none was found under {candidate}. Nothing was exported."
            )
        )
    if format_name == "bundle" and adapter_dir is None and patch_dir is None:
        raise ActuatorRefusal(
            (
                f"--bundle requires at least a LoRA adapter or harness_patch under {candidate}"
                ", and neither was found. Nothing was exported."
            )
        )

    verifiers_manifest: dict[str, Any] = {}
    if info["verifiers_manifest_path"]:
        verifiers_manifest = read_json_mapping(Path(info["verifiers_manifest_path"])) or {}
    elif run is not None:
        for alt in (run / "hygiene_report.json", run / "qualified_tasks.json"):
            loaded = read_json_mapping(alt)
            if loaded is not None:
                verifiers_manifest = loaded
                break
    verdict: Any = Path(info["verdict_path"]) if info["verdict_path"] else None
    if verdict is None and info["receipt_path"]:
        rec = read_json_mapping(Path(info["receipt_path"])) or {}
        if isinstance(
            rec.get("harness_verdict"),
            dict,
        ):
            verdict = rec["harness_verdict"]
    receipt_path = Path(info["receipt_path"]) if info["receipt_path"] else None
    acl_scope = getattr(args, "acl_scope", None) or info["acl_scope"] or "org"
    try:
        artifact = (
            export_harness_patch(
                out,
                harness_patch=patch_dir,
                verifiers_manifest=verifiers_manifest,
                verdict=verdict,
                receipt_path=receipt_path,
                acl_scope=acl_scope,
            )
            if format_name == "harness_patch"
            else export_harness_bundle(
                out,
                adapter_dir=adapter_dir,
                harness_patch=patch_dir,
                verifiers_manifest=verifiers_manifest,
                verdict=verdict,
                receipt_path=receipt_path,
                acl_scope=acl_scope,
            )
        )
    except ExportRefused as exc:
        raise ActuatorRefusal(f"{exc}. Nothing was exported.") from exc

    record_blocked(out, run, candidate, blocked)
    what = (
        "your harness patch delivery bundle (SHA-256 verified)"
        if format_name == "harness_patch"
        else "your coupled delivery bundle (SHA-256 verified)"
    )
    if blocked:
        what += f"; exported though the run's gate blocked it ({BLOCKED_RECORD} beside it says so)"
    then = f"actuator push {artifact.path} --repo <owner/name>"
    if args.verbose:
        print(
            (
                f"  wrote {artifact.path}\n    {artifact.format}, {len(artifact.files)} "
                f"files, {artifact.digest}\n    manifest: "
                f"{Path(artifact.path) / 'bundle_manifest.json'}\n  next: {then}"
            )
        )
    else:
        for line in [*labelled("Saved", [f"{artifact.path} ({what})"]), *labelled("Next", [then])]:
            print(line)
    return 0


def _load_kernel_kit_source(candidate: Path) -> tuple[dict[str, Any], dict[str, str]]:
    src_kit = (
        candidate / "serving-kit"
        if (candidate / "serving-kit" / "manifest.json").is_file()
        else candidate
    )
    meta_doc: dict[str, Any] | None = None
    kernels: dict[str, str] = {}
    if (src_kit / "manifest.json").is_file() and (src_kit / "receipt.json").is_file():
        from actuator.kernels.serving_kit import verify_serving_kit

        ok, problems = verify_serving_kit(src_kit)
        if not ok:
            raise ActuatorRefusal(
                (
                    f"Source serving-kit {src_kit} failed SHA-256 verification: "
                    f"{'; '.join(problems)}. Nothing was exported."
                )
            )
        meta_doc = read_json_mapping(src_kit / "receipt.json") or {}
        meta_doc["modes"] = (read_json_mapping(src_kit / "modes.json") or {}).get("modes")
        kdir = src_kit / "kernels"
        if kdir.is_dir():
            kernels = {
                p.stem: p.read_text(encoding="utf-8")
                for p in sorted(kdir.glob("*.py"))
                if p.name not in ("__init__.py", "registry.py")
            }
    elif (candidate / "kernel_opt_result.json").is_file():
        meta_doc = read_json_mapping(candidate / "kernel_opt_result.json") or {}
        kdir = candidate / "kernels"
        if kdir.is_dir():
            kernels = {
                p.stem: p.read_text(encoding="utf-8")
                for p in sorted(kdir.glob("*.py"))
                if p.name not in ("__init__.py", "registry.py")
            }
        if not kernels and isinstance(meta_doc.get("kernels"), dict):
            kernels = {str(k): str(v) for k, v in meta_doc["kernels"].items()}
    if meta_doc is None or not kernels:
        raise ActuatorRefusal(
            (
                "--kernel-kit requires a verified kernel-opt run (kernel_opt_result.json + "
                f"kernels/) or serving-kit/ directory under {candidate}. Nothing was exported."
            )
        )
    return meta_doc, kernels


def export_kernel_kit_cli(args: Any, candidate: Path) -> int:
    """Export a SHA-256 verified GPU kernel ``serving-kit/`` into ``<out>/serving-kit/``."""
    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            (
                f"--out {out} already exists and is not an empty directory; export writes a "
                "new one and never replaces an artifact. Pass a new --out."
            )
        )
    if not candidate.is_dir():
        raise ActuatorRefusal(
            (
                "--kernel-kit requires a kernel-opt run directory or serving-kit directory, "
                f"and {candidate} does not exist. Nothing was exported."
            )
        )
    meta_doc, kernels = _load_kernel_kit_source(candidate)
    receipts = meta_doc.get("verification_receipts") or []
    if not isinstance(receipts, list) or not receipts:
        raise ActuatorRefusal(
            (
                f"--kernel-kit source {candidate} has no parent-graded verification receipts. "
                "Nothing was exported."
            )
        )
    passing_by_sha: dict[str, dict[str, Any]] = {}
    for idx, rec in enumerate(receipts):
        if not isinstance(rec, dict) or rec.get("status") != "PASS" or not rec.get("correct"):
            raise ActuatorRefusal(
                (
                    f"--kernel-kit source {candidate} contains a non-PASS verification "
                    f"receipt at index {idx}. Nothing was exported."
                )
            )
        r_sha = str(rec.get("kernel_sha256") or "").strip().lower()
        if len(r_sha) != 64 or any(ch not in "0123456789abcdef" for ch in r_sha):
            raise ActuatorRefusal(
                (
                    f"--kernel-kit source {candidate} receipt[{idx}] is missing a valid "
                    "kernel_sha256 binding. Nothing was exported."
                )
            )
        passing_by_sha[r_sha] = rec
    for k_name, k_src in sorted(kernels.items()):
        k_sha = hashlib.sha256(k_src.encode("utf-8")).hexdigest()
        if k_sha not in passing_by_sha:
            raise ActuatorRefusal(
                (
                    f"--kernel-kit kernel {k_name!r} (sha256={k_sha[:16]}...) has no matching "
                    f"passing verification receipt in {candidate}. Nothing was exported."
                )
            )

    parity = meta_doc.get("parity")
    parity_arg = getattr(args, "parity_receipt", None)
    if parity_arg:
        p_path = Path(str(parity_arg)).expanduser()
        loaded_parity = read_json_mapping(p_path)
        if not isinstance(loaded_parity, dict):
            raise ActuatorRefusal(
                f"Could not read parity receipt JSON from {p_path}. Nothing was exported."
            )
        if "mode" not in loaded_parity and isinstance(loaded_parity.get("parity"), dict):
            loaded_parity = dict(loaded_parity["parity"])
        parity = (
            {**parity, **loaded_parity}
            if (isinstance(parity, dict) and parity.get("mode") != "unverified")
            else loaded_parity
        )
    if not isinstance(parity, dict) or parity.get("mode") == "unverified":
        raise ActuatorRefusal(
            (
                f"--kernel-kit source {candidate} is missing a measured parity declaration "
                "(token_identical or within_dtype_tol with num_prompts >= 1; pass "
                "--parity-receipt). Nothing was exported."
            )
        )

    try:
        artifact = export_kernel_kit(
            out,
            model_id=str(meta_doc.get("model_id") or "unknown-model"),
            gpu_arch=str(meta_doc.get("gpu_arch") or "sm_90"),
            kernels=kernels,
            verification_receipts=receipts,
            parity=parity,
            optimization_class=str(meta_doc.get("optimization_class") or "parity_preserving"),
            quality_gate_receipt=meta_doc.get("quality_gate_receipt"),
            modes=meta_doc.get("modes"),
            roofline=meta_doc.get("roofline"),
        )
    except ExportRefused as exc:
        raise ActuatorRefusal(f"{exc}. Nothing was exported.") from exc
    then = (
        f"python3 {Path(artifact.path) / 'vllm' / 'launch.py'} --model "
        f"{artifact.metadata.get('model_id')} --dry-run"
    )
    if args.verbose:
        print(
            (
                f"  wrote {artifact.path}\n    {artifact.format}, {len(artifact.files)} "
                f"files, {artifact.digest}\n    manifest: "
                f"{Path(artifact.path) / 'manifest.json'}\n  next: {then}"
            )
        )
    else:
        for line in [
            *labelled("Saved", [f"{artifact.path} (your verified GPU kernel serving-kit)"]),
            *labelled("Next", [then]),
        ]:
            print(line)
    return 0
