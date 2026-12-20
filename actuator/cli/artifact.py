"""``actuator export`` and ``actuator push``: put a trained model where it runs, or share it.
Their parsers live here, with their handlers, so the command's owner owns both:
``cli/_main.py`` calls :func:`add_export_arguments` and :func:`add_push_arguments`.

Both are thin over :mod:`actuator.actuators.quantize` and :mod:`actuator.actuators.hub`.
``export`` writes exactly one format into ``--out``:

* ``--gguf [--quant T1,T2,...] [--imatrix] [--ollama NAME [--replace]]``: llama.cpp's converter
  once, then ``llama-quantize`` for each type (``q4_k_m`` by default), an Ollama ``Modelfile``
  beside each file (with a run's system prompt), and ``ollama create`` with ``--ollama``; a NAME
  Ollama already has is refused, before converting and again before ``ollama create``, unless
  ``--replace`` is given (``ollama create`` replaces a model without a word).
  llama.cpp's tools are fetched at the pinned release the first time an export needs them
  (``actuators/_gguf_tools``; ``scripts/install.sh`` and the app's Training Engine add-on place
  them the same way); ``--converter`` names another converter.
* ``--merged``: the model as one standalone Hugging Face checkpoint (a LoRA adapter merged onto
  its original, in its run's declared ``training.dtype``, else the original's own precision, as
  a run on a graphics card loads it; a whole model copied as it is).
* ``--torchao [SCHEME]`` (``training.qat_scheme``'s names; a QAT run's own scheme when none is
  given), ``--vllm SCHEME`` (llm-compressor, in its own environment) and
  ``--mlx [--q-bits 4|8]``: a quantized checkpoint directory at ``--out``.
* ``--adapter``: the LoRA adapter a run kept, unmerged, at ``--out``.

A LoRA adapter (a default run's ``export-adapter``, the adapter it kept alone as its model, or any
other) is merged onto the model it started from (``quantize.merged``) before every format but
``--adapter``.

A run whose gate blocked its export keeps the weights its final measurement scored in
``export-native.scoring`` (``flows.SCORED_EXPORT``), and its adapter; ``export`` takes that folder
only with ``--export-anyway``, once the user has the verdict, and then writes it in any of the
formats above, saying in its account and in ``blocked-export.json`` beside the files that the gate
blocked it (:data:`BLOCKED_RECORD`). Every other model inside such a run (its adapter, a
checkpoint) is held the same way (``quantize.held_back_by``). The run's receipt, written when the
run ended, is not rewritten.

ARTIFACT is a model directory, or a run's folder, which stands for the model it kept
(``quantize.kept_model``). When it is a run's ``export-adapter`` or ``export-native``, its parent
is the run: the run's own training rows calibrate ``--imatrix`` and a static ``--vllm`` scheme, its
adapter is what ``--adapter`` copies, and each quantized GGUF file is judged against the 16-bit
file it was quantized from, on the run's unseen rows (``actuator.eval.quantized.judge_export``,
into ``<out>/quantized.json``; ``--no-judge`` skips it).

The installed converter runs under this install's own interpreter so the transformers
package that wrote the model's tokenizer is the one that reads it.
A limit: llama.cpp tests its converter on transformers 4.57.6 (its
``requirements/requirements-convert_legacy_llama.txt``), not on this install's.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from actuator.actuators.export import (
    ExportRefused,
    export_backend_native,
    export_harness_bundle,
    export_harness_patch,
    export_kernel_kit,
    export_lora_gguf,
    export_tokenizer_kit,
)
from actuator.actuators.quantize import (
    EXPORT_LOG,
    GGUF_DEFAULT,
    GGUF_TYPES,
    TORCHAO_SCHEMES,
    TORCHAO_UNSUPPORTED,
)
from actuator.cli._render import labelled
from actuator.errors import ActuatorRefusal, install_command

__all__ = [
    "BLOCKED_RECORD",
    "add_export_arguments",
    "add_push_arguments",
    "export",
    "inspect_run_artifact",
    "push",
]

BLOCKED_RECORD = "blocked-export.json"
"""The record ``actuator export --export-anyway`` writes beside the files it exports: that the
run's gate blocked this model, which run it is, and the identity of the weights it was exported
from, so the verdict travels with the bytes the receipt's own does not reach."""


def add_export_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "artifact",
        help=(
            "a model directory, run directory, or Hugging Face Hub ID (owner/repo[@rev]): a run's "
            "folder (the model it kept), its export-native, its LoRA adapter (export-adapter, "
            "merged onto the original for every format but --adapter), any local model or adapter, "
            "or a Hub repo ID"
        ),
    )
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
        const="",  # given without a scheme: a QAT run's own (export resolves it)
        metavar="SCHEME",
        help=(
            "a checkpoint quantized by torchao, which transformers and vLLM load, in one of "
            "training.qat_scheme's schemes; without SCHEME, a run trained "
            "with one exports in it: "
            + "; ".join(f"{name}: {what}" for name, what in TORCHAO_SCHEMES.items())
            + f". Not written on this install: {', '.join(TORCHAO_UNSUPPORTED)}"
        ),
    )
    form.add_argument(
        "--vllm",
        metavar="SCHEME",
        help=(
            "a checkpoint vLLM serves, quantized by llm-compressor to its scheme (W4A16, W8A8, "
            "FP8_DYNAMIC, NVFP4, ...); llm-compressor runs in its own environment, which the "
            "installer adds with --with-llmcompressor"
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
            "a llama.cpp --lora GGUF adapter written directly from a PEFT LoRA adapter "
            "(no 16-bit base model required)"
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
            "a self-contained GPU kernel serving-kit (<out>/serving-kit/) with verified kernels, "
            "modes.json, vLLM custom-op plugin, preflight launcher, and SHA-256 manifest.json"
        ),
    )
    form.add_argument(
        "--tokenizer-kit",
        dest="tokenizer_kit",
        action="store_true",
        help=(
            "a source-only first-party tokenizer serving-kit (<out>/serving-kit/) containing "
            "reviewed atok_reference.c, canonical .atok table, build.py, fast_tokenizer.py, "
            "and SHA-256 manifest.json (never precompiled binaries or untrusted C)"
        ),
    )
    form.add_argument(
        "--format",
        dest="export_format",
        choices=("tokenizer-kit", "kernel-kit"),
        default=None,
        help="explicit serving-kit export format alias ('tokenizer-kit' or 'kernel-kit')",
    )
    parser.add_argument(
        "--lora-dtype",
        default=None,
        choices=("q8_0", "f16", "bf16", "f32"),
        help=(
            "with --lora-gguf: tensor precision for the exported LoRA GGUF "
            "(default q8_0; tensors whose inner dimension is not a multiple of 32 fall back to f16)"
        ),
    )
    parser.add_argument(
        "--base-gguf",
        default=None,
        metavar="FILE",
        help=(
            "with --lora-gguf: optional base .gguf file used to derive architecture and verify "
            "tensor shapes when exporting an adapter without actuator_gguf_base.json"
        ),
    )
    parser.add_argument(
        "--acl-scope",
        default=None,
        metavar="SCOPE",
        help=(
            "with --bundle or --harness-patch: ACL scope tag "
            "(public, org, tenant:<id>, or group:<id>)"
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
        "--tokenizer-slug",
        dest="slug",
        default=None,
        metavar="NAME",
        help="with --tokenizer-kit: short slug for tokenizers/<slug>.c and <slug>.atok",
    )
    parser.add_argument(
        "--quant",
        default=None,
        metavar="T1,T2,...",
        help=(
            f"with --gguf: one or more of llama-quantize's types, comma-separated, each written "
            f"from one conversion: {GGUF_DEFAULT} (default; about a third of f16's size), q8_0, "
            f"q6_k, q5_k_m, q4_k_s, q3_k_m, iq3_xs, q2_k, f16, bf16 and every other type "
            f"llama.cpp lists"
        ),
    )
    parser.add_argument(
        "--imatrix",
        action="store_true",
        help=(
            "with --gguf: quantize with an importance matrix built from the run's training rows "
            "or --calibration-data (llama-imatrix), for better small types"
        ),
    )
    parser.add_argument(
        "--target-vram",
        default=None,
        metavar="SIZE",
        help=(
            "with --gguf: dynamic mixed-precision allocation targeting a VRAM budget "
            "(for example 8GB or 12GiB), verified via llama-quantize --dry-run"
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
        help="with --gguf: apply an existing portable allocation-mask.json instead of solving a new one",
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
            "with --gguf: offload MoE routed expert layers to CPU RAM ('auto' or non-negative "
            "integer layer count)"
        ),
    )
    parser.add_argument(
        "--calibration-mode",
        default="full",
        choices=("full", "assistant-dense", "assistant-masked", "assistant-only"),
        help=(
            "calibration preparation mode: full (default), assistant-dense (compacts verbose "
            "tool outputs and blends general anchors), assistant-masked (GGUF PyTorch hooks), or "
            "assistant-only (GGUF assistant turns blended with general anchors)"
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
            "with --gguf: disjoint evaluation rows file for --max-kld or quantized verdict on "
            "external models"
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
            "with --gguf: Rule-P BPE vocabulary trimming after quantization ('auto' or positive "
            "integer); shrinks embedding/output tables by dropping unused tokens (dropped tokens "
            "cannot be produced as single tokens on off-domain text)"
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
        "--ollama",
        default=None,
        metavar="NAME",
        help=(
            "with --gguf: also add the model to Ollama under NAME (`ollama create`); with several "
            "types, one model per type, NAME:<type>. A NAME Ollama already has is refused unless "
            "--replace is given"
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
            "example llama.cpp's convert_hf_to_gguf.py; a converter script runs under Actuator's "
            "Python and needs its own requirements there; or give the command that runs it"
        ),
    )
    parser.add_argument(
        "--q-bits",
        type=int,
        choices=(2, 3, 4, 5, 6, 8),
        default=None,
        help="with --mlx: quantize to 2, 3, 4, 5, 6, or 8 bits per weight (default: weights' own type)",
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
            "print every detail instead of the short account: with --gguf the converter's, the "
            "quantizer's and the comparison's own output as they run (by default it goes to the file "
            f"DIR{EXPORT_LOG}, beside DIR); each file's identity; and the libraries' warnings"
        ),
    )


def add_push_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "artifact",
        help="a run's directory (its export-adapter or export-native is pushed), its "
        "export-adapter or export-native, or a directory `actuator export` wrote",
    )
    parser.add_argument(
        "--repo",
        required=True,
        metavar="NAME",
        help="the Hugging Face repository: owner/name, or name in your own account",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="make a new repository public (default: private)",
    )
    parser.add_argument(
        "--export-anyway",
        action="store_true",
        help=(
            "upload a model the run's gate held back (that run's folder, export-native.scoring or "
            "adapter, which it keeps); its model card says it was held back"
        ),
    )


def _run_export_sibling(model: Path) -> Path | None:
    """When ``model`` is a missing ``export-adapter`` or ``export-native`` inside a run folder
    that saved the other one, return that existing sibling path."""
    expanded = model.expanduser()
    if expanded.exists() or expanded.name not in ("export-adapter", "export-native"):
        return None
    if not (expanded.parent / "receipt.json").is_file():
        return None
    other = "export-native" if expanded.name == "export-adapter" else "export-adapter"
    sibling_expanded = expanded.parent / other
    if (sibling_expanded / "config.json").is_file() or (
        sibling_expanded / "adapter_config.json"
    ).is_file():
        return model.parent / other
    return None


def _model_dir(path: str, flag: str) -> Path:
    model = Path(path)
    if not ((model / "config.json").is_file() or (model / "adapter_config.json").is_file()):
        sibling = _run_export_sibling(model)
        if sibling is not None:
            raise ActuatorRefusal(
                f"{model} does not exist (this run saved {sibling}); "
                f"pass {model.parent} or {sibling} instead."
            )
        raise ActuatorRefusal(
            f"{flag} {model} is not a model directory (no config.json or adapter_config.json). "
            f"Give a run directory, its export-adapter or export-native directory, or any "
            f"save_pretrained model or LoRA adapter directory."
        )
    return model


def _blended(run: Path) -> bool:
    """Whether the run's gate judged a blend of its trained model and the original
    (``transform.merge_back``): its receipt's flow holds the ``merge back`` stage
    (``recipes/pipeline.py`` ``after_training``), and ``_merge_back`` removed the adapter."""
    if not (run / "receipt.json").is_file():
        return False
    from actuator.audit.receipt import read_receipt

    return any(stage.get("name") == "merge back" for stage in read_receipt(run).get("flow", []))


def _parse_cpu_moe(raw: Any) -> str | int | None:
    if raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool):
        if raw < 0:
            raise ActuatorRefusal(
                f"--cpu-moe must be 'auto' or a non-negative integer, got {raw}. Nothing was exported."
            )
        return raw
    text = str(raw).strip().lower()
    if not text:
        return None
    if text == "auto":
        return "auto"
    try:
        value = int(text)
    except ValueError as exc:
        raise ActuatorRefusal(
            f"--cpu-moe must be 'auto' or a non-negative integer, got {raw!r}. Nothing was exported."
        ) from exc
    if value < 0:
        raise ActuatorRefusal(
            f"--cpu-moe must be 'auto' or a non-negative integer, got {value}. Nothing was exported."
        )
    return value


def _precheck_export_compat(args: Any, artifact_spec: str, *, cpu_moe: str | int | None) -> None:
    """Run declarative pre-load compatibility checks before downloading Hub snapshots or merging."""
    from actuator.recipes import compat

    block_name: str | None = None
    opts: dict[str, Any] = {}
    cal_data = getattr(args, "calibration_data", None)
    eval_data = getattr(args, "eval_data", None)

    if args.gguf:
        block_name = "export-gguf"
        opts = {
            "quant": getattr(args, "quant", None),
            "target_vram": getattr(args, "target_vram", None),
            "max_kld": getattr(args, "max_kld", None),
            "alloc_mode": getattr(args, "alloc_mode", "imatrix"),
            "allocation": getattr(args, "allocation", None),
            "context": getattr(args, "context", None),
            "kv_quant": getattr(args, "kv_quant", None),
            "cpu_moe": cpu_moe,
            "imatrix": bool(getattr(args, "imatrix", False)),
            "calibration_mode": getattr(args, "calibration_mode", "full"),
            "calibration_data": cal_data,
            "eval_data": eval_data,
            "no_nextn": bool(getattr(args, "no_nextn", False)),
            "mtp": bool(getattr(args, "mtp", False)),
            "prune_experts": getattr(args, "prune_experts", None),
            "trim_vocab": getattr(args, "trim_vocab", None),
            "allow_custom_runtime": bool(getattr(args, "allow_custom_runtime", False)),
        }
    elif args.vllm:
        block_name = "export-vllm"
        opts = {
            "scheme": args.vllm,
            "pre_transform": getattr(args, "pre_transform", "none"),
            "algorithm": getattr(args, "algorithm", "rtn"),
            "kv_quant": getattr(args, "kv_quant", None),
            "block_size": getattr(args, "block_size", None),
            "calibration_mode": getattr(args, "calibration_mode", "full"),
            "calibration_data": cal_data,
        }
    elif args.mlx:
        block_name = "export-mlx"
        opts = {
            "mlx_method": getattr(args, "mlx_method", "convert"),
            "q_bits": getattr(args, "q_bits", None),
            "q_mode": getattr(args, "q_mode", "affine"),
            "q_group_size": getattr(args, "q_group_size", None),
            "quant_predicate": getattr(args, "quant_predicate", None),
            "target_bpw": getattr(args, "target_bpw", None),
            "dwq_cache_targets": (
                True
                if getattr(args, "dwq_cache_targets", None) is None
                else bool(args.dwq_cache_targets)
            ),
            "kv_quant": getattr(args, "kv_quant", None),
            "calibration_data": cal_data,
        }
    elif args.torchao is not None:
        # When --torchao is passed with an explicit scheme, pre-check before Hub download / merge.
        if args.torchao:
            block_name = "export-torchao"
            opts = {"scheme": args.torchao}
    elif getattr(args, "lora_gguf", False):
        block_name = "export-lora-gguf"
        opts = {
            "lora_dtype": getattr(args, "lora_dtype", None) or "q8_0",
            "base_gguf": getattr(args, "base_gguf", None),
        }

    if block_name is None:
        return
    if block_name == "export-lora-gguf" and block_name not in getattr(compat, "BLOCKS", {}):
        return

    traits = compat.inspect_model_traits(artifact_spec, allow_hub=True)
    # `actuator export` automatically merges LoRA adapters before full-model quantization formats,
    # except `--lora-gguf` which converts the PEFT adapter directly without loading a 16-bit base.
    if traits.artifact_kind == "peft-adapter" and block_name != "export-lora-gguf":
        traits = dataclasses.replace(traits, artifact_kind="hf-16bit")
    report = compat.validate_block(
        block_name,
        traits,
        options=opts,
        export_anyway=bool(getattr(args, "export_anyway", False)),
        calibration_data=cal_data,
        eval_data=eval_data,
    )
    report.raise_if_incompatible()
    for issue in report.issues:
        if issue.state == "degraded":
            print(f"  warning [{issue.block}]: {issue.message} ({issue.remedy})", file=sys.stderr)


def _is_bundle_dir(path: Path) -> bool:
    return (path / "bundle_manifest.json").is_file()


def _is_harness_patch_dir(path: Path) -> bool:
    return (
        ((path / "patch_metadata.json").is_file() or (path / "patch.diff").is_file())
        and not (path / "config.json").is_file()
        and not (path / "adapter_config.json").is_file()
    )


def _read_json_mapping(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


def inspect_run_artifact(path: str | Path) -> dict[str, Any]:
    """Inspect a run, model, adapter, ``bundle``, or ``harness_patch`` directory.

    Returns a structured summary recognizing ``bundle`` (``bundle_manifest.json``)
    and ``harness_patch`` (``patch_metadata.json`` / ``patch.diff``) alongside
    standard run, adapter, and full checkpoint directories.
    """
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

    if _is_bundle_dir(target):
        manifest = _read_json_mapping(target / "bundle_manifest.json") or {}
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
            info["run_dir"] = str(target.parent)
            info["receipt_path"] = str(target.parent / "receipt.json")
        if isinstance(manifest.get("acl_scope"), str):
            info["acl_scope"] = manifest["acl_scope"]
        return info

    if _is_harness_patch_dir(target):
        info["kind"] = "harness_patch"
        info["harness_patch_dir"] = str(target)
        if (target.parent / "receipt.json").is_file():
            info["run_dir"] = str(target.parent)
            info["receipt_path"] = str(target.parent / "receipt.json")
            for name in ("harness_verdict.json", "verdict.json"):
                if (target.parent / name).is_file():
                    info["verdict_path"] = str(target.parent / name)
                    break
            if (target.parent / "verifiers" / "manifest.json").is_file():
                info["verifiers_manifest_path"] = str(target.parent / "verifiers" / "manifest.json")
        return info

    if (target / "receipt.json").is_file():
        receipt = _read_json_mapping(target / "receipt.json") or {}
        info["run_dir"] = str(target)
        info["receipt_path"] = str(target / "receipt.json")
        if isinstance(receipt.get("acl_scope"), str):
            info["acl_scope"] = receipt["acl_scope"]
        bundle_dir = target / "bundle"
        if _is_bundle_dir(bundle_dir):
            info["bundle_dir"] = str(bundle_dir)
            manifest = _read_json_mapping(bundle_dir / "bundle_manifest.json") or {}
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
        elif info["bundle_dir"]:
            info["kind"] = "bundle"
        elif info["harness_patch_dir"] and not info["adapter_dir"]:
            info["kind"] = "harness_patch"
        elif info["harness_patch_dir"] and info["adapter_dir"]:
            info["kind"] = "bundle"
        elif (target / "export-native" / "config.json").is_file():
            info["kind"] = "model"
        elif info["adapter_dir"]:
            info["kind"] = "adapter"
        else:
            info["kind"] = "run"
        return info

    if (target / "adapter_config.json").is_file() and not (target / "config.json").is_file():
        info["kind"] = "adapter"
        info["adapter_dir"] = str(target)
        cfg = _read_json_mapping(target / "adapter_config.json") or {}
        if isinstance(cfg.get("acl_scope"), str):
            info["acl_scope"] = cfg["acl_scope"]
        if (target.parent / "receipt.json").is_file():
            info["run_dir"] = str(target.parent)
            info["receipt_path"] = str(target.parent / "receipt.json")
        return info

    if (target / "config.json").is_file():
        info["kind"] = "model"
        if (target.parent / "receipt.json").is_file():
            info["run_dir"] = str(target.parent)
            info["receipt_path"] = str(target.parent / "receipt.json")
    return info


def _export_bundle_or_patch(
    args: Any,
    candidate: Path,
    *,
    format_name: str,
) -> int:
    """Export a ``bundle`` or ``harness_patch`` into ``<out>/bundle/``."""
    from actuator.actuators import quantize

    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            f"--out {out} already exists and is not an empty directory; export writes a "
            f"new one and never replaces a model. Pass a new --out."
        )

    info = inspect_run_artifact(candidate)
    run = Path(info["run_dir"]) if info["run_dir"] else None
    blocked = False
    if run is not None:
        receipt_doc = _read_json_mapping(run / "receipt.json") or {}
        if (receipt_doc.get("export") or {}).get("blocked"):
            quantize.refuse_held(run, candidate, export_anyway=bool(args.export_anyway))
            blocked = True
    else:
        held = quantize.held_back_by(candidate)
        if held is not None:
            quantize.refuse_held(held, candidate, export_anyway=bool(args.export_anyway))
            run, blocked = held, True

    if args.export_anyway and not blocked:
        raise ActuatorRefusal(
            f"--export-anyway exports an artifact a run's gate blocked, and {candidate} is not "
            "one. Leave out --export-anyway. Nothing was exported."
        )

    adapter_dir = (
        Path(info["adapter_dir"])
        if format_name == "bundle" and info["adapter_dir"] is not None
        else None
    )
    patch_dir = Path(info["harness_patch_dir"]) if info["harness_patch_dir"] is not None else None

    if format_name == "harness_patch" and patch_dir is None:
        raise ActuatorRefusal(
            f"--harness-patch requires a harness_patch directory (patch_metadata.json or "
            f"patch.diff), and none was found under {candidate}. Nothing was exported."
        )
    if format_name == "bundle" and adapter_dir is None and patch_dir is None:
        raise ActuatorRefusal(
            f"--bundle requires at least a LoRA adapter or harness_patch under {candidate}, "
            "and neither was found. Nothing was exported."
        )

    verifiers_manifest: dict[str, Any] = {}
    if info["verifiers_manifest_path"]:
        verifiers_manifest = _read_json_mapping(Path(info["verifiers_manifest_path"])) or {}
    elif run is not None:
        for alt in (run / "hygiene_report.json", run / "qualified_tasks.json"):
            loaded = _read_json_mapping(alt)
            if loaded is not None:
                verifiers_manifest = loaded
                break

    verdict: Any = None
    if info["verdict_path"]:
        verdict = Path(info["verdict_path"])
    elif info["receipt_path"]:
        receipt_doc = _read_json_mapping(Path(info["receipt_path"])) or {}
        if isinstance(receipt_doc.get("harness_verdict"), dict):
            verdict = receipt_doc["harness_verdict"]

    receipt_path = Path(info["receipt_path"]) if info["receipt_path"] else None
    acl_scope = getattr(args, "acl_scope", None) or info["acl_scope"] or "org"

    try:
        if format_name == "harness_patch":
            artifact = export_harness_patch(
                out,
                harness_patch=patch_dir,
                verifiers_manifest=verifiers_manifest,
                verdict=verdict,
                receipt_path=receipt_path,
                acl_scope=acl_scope,
            )
        else:
            artifact = export_harness_bundle(
                out,
                adapter_dir=adapter_dir,
                harness_patch=patch_dir,
                verifiers_manifest=verifiers_manifest,
                verdict=verdict,
                receipt_path=receipt_path,
                acl_scope=acl_scope,
            )
    except ExportRefused as exc:
        raise ActuatorRefusal(f"{exc}. Nothing was exported.") from exc

    _record_blocked(out, run, candidate, blocked)
    what = (
        "your harness patch delivery bundle (SHA-256 verified)"
        if format_name == "harness_patch"
        else "your coupled delivery bundle (SHA-256 verified)"
    )
    if blocked:
        what += f"; exported though the run's gate blocked it ({BLOCKED_RECORD} beside it says so)"
    then = f"actuator push {artifact.path} --repo <owner/name>"
    if args.verbose:
        print(f"  wrote {artifact.path}")
        print(f"    {artifact.format}, {len(artifact.files)} files, {artifact.digest}")
        print(f"    manifest: {Path(artifact.path) / 'bundle_manifest.json'}")
        print(f"  next: {then}")
    else:
        for line in [*labelled("Saved", [f"{artifact.path} ({what})"]), *labelled("Next", [then])]:
            print(line)
    return 0


def export(args: Any) -> int:
    """Write ARTIFACT in the one format asked, into ``--out``. A run's folder stands for the model
    it kept (``quantize.kept_model``, the one rule push, chat, judging and the app find it by). A
    LoRA adapter (the one a run kept alone as its model, ``quantize.run_adapter``, or any other) is
    copied for ``--adapter`` and, for every other format, merged onto the model it started from
    first (``quantize.merged``), into a folder beside ``--out`` that is removed once the export
    ends. Recognizes ``bundle`` and ``harness_patch`` artifacts cleanly."""
    from actuator.cli import launch

    with launch.stops_on_sigterm():
        return _export(args)


def _export_kernel_kit_cli(args: Any, candidate: Path) -> int:
    """Export a SHA-256 verified GPU kernel ``serving-kit/`` into ``<out>/serving-kit/``."""
    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            f"--out {out} already exists and is not an empty directory; export writes a "
            f"new one and never replaces an artifact. Pass a new --out."
        )
    if not candidate.is_dir():
        raise ActuatorRefusal(
            f"--kernel-kit requires a kernel-opt run directory or serving-kit directory, "
            f"and {candidate} does not exist. Nothing was exported."
        )

    # Support either a direct serving-kit directory or a run directory containing kernel_opt_result.json.
    src_kit = candidate / "serving-kit" if (candidate / "serving-kit" / "manifest.json").is_file() else candidate
    meta_doc: dict[str, Any] | None = None
    kernels: dict[str, str] = {}

    if (src_kit / "manifest.json").is_file() and (src_kit / "receipt.json").is_file():
        from actuator.kernels.serving_kit import verify_serving_kit

        ok, problems = verify_serving_kit(src_kit)
        if not ok:
            raise ActuatorRefusal(
                f"Source serving-kit {src_kit} failed SHA-256 verification: {'; '.join(problems)}. "
                "Nothing was exported."
            )
        meta_doc = _read_json_mapping(src_kit / "receipt.json") or {}
        modes_doc = _read_json_mapping(src_kit / "modes.json") or {}
        meta_doc["modes"] = modes_doc.get("modes")
        kernels_dir = src_kit / "kernels"
        if kernels_dir.is_dir():
            for py_file in sorted(kernels_dir.glob("*.py")):
                if py_file.name in ("__init__.py", "registry.py"):
                    continue
                kernels[py_file.stem] = py_file.read_text(encoding="utf-8")
    elif (candidate / "kernel_opt_result.json").is_file():
        meta_doc = _read_json_mapping(candidate / "kernel_opt_result.json") or {}
        kernels_dir = candidate / "kernels"
        if kernels_dir.is_dir():
            for py_file in sorted(kernels_dir.glob("*.py")):
                if py_file.name in ("__init__.py", "registry.py"):
                    continue
                kernels[py_file.stem] = py_file.read_text(encoding="utf-8")
        if not kernels and isinstance(meta_doc.get("kernels"), dict):
            kernels = {str(k): str(v) for k, v in meta_doc["kernels"].items()}

    if meta_doc is None or not kernels:
        raise ActuatorRefusal(
            f"--kernel-kit requires a verified kernel-opt run (kernel_opt_result.json + kernels/) "
            f"or serving-kit/ directory under {candidate}. Nothing was exported."
        )

    import hashlib

    receipts = meta_doc.get("verification_receipts") or []
    if not isinstance(receipts, list) or not receipts:
        raise ActuatorRefusal(
            f"--kernel-kit source {candidate} has no parent-graded verification receipts. "
            "Nothing was exported."
        )
    passing_by_sha: dict[str, dict[str, Any]] = {}
    for idx, rec in enumerate(receipts):
        if not isinstance(rec, dict) or rec.get("status") != "PASS" or not rec.get("correct"):
            raise ActuatorRefusal(
                f"--kernel-kit source {candidate} contains a non-PASS verification receipt at index {idx}. "
                "Nothing was exported."
            )
        r_sha = str(rec.get("kernel_sha256") or "").strip().lower()
        if len(r_sha) != 64 or any(ch not in "0123456789abcdef" for ch in r_sha):
            raise ActuatorRefusal(
                f"--kernel-kit source {candidate} receipt[{idx}] is missing a valid kernel_sha256 binding. "
                "Nothing was exported."
            )
        passing_by_sha[r_sha] = rec

    for k_name, k_src in sorted(kernels.items()):
        k_sha = hashlib.sha256(k_src.encode("utf-8")).hexdigest()
        if k_sha not in passing_by_sha:
            raise ActuatorRefusal(
                f"--kernel-kit kernel {k_name!r} (sha256={k_sha[:16]}...) has no matching passing "
                f"verification receipt in {candidate}. Nothing was exported."
            )

    parity = meta_doc.get("parity")
    parity_receipt_arg = getattr(args, "parity_receipt", None)
    if parity_receipt_arg:
        p_path = Path(str(parity_receipt_arg)).expanduser()
        loaded_parity = _read_json_mapping(p_path)
        if not isinstance(loaded_parity, dict):
            raise ActuatorRefusal(
                f"Could not read parity receipt JSON from {p_path}. Nothing was exported."
            )
        if "mode" not in loaded_parity and isinstance(loaded_parity.get("parity"), dict):
            loaded_parity = dict(loaded_parity["parity"])
        if isinstance(parity, dict) and parity.get("mode") != "unverified":
            merged_parity = dict(parity)
            merged_parity.update(loaded_parity)
            parity = merged_parity
        else:
            parity = loaded_parity

    if not isinstance(parity, dict) or parity.get("mode") == "unverified":
        raise ActuatorRefusal(
            f"--kernel-kit source {candidate} is missing a measured parity declaration "
            "(token_identical or within_dtype_tol with num_prompts >= 1; pass --parity-receipt). "
            "Nothing was exported."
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

    then = f"python3 {Path(artifact.path) / 'vllm' / 'launch.py'} --model {artifact.metadata.get('model_id')} --dry-run"
    if args.verbose:
        print(f"  wrote {artifact.path}")
        print(f"    {artifact.format}, {len(artifact.files)} files, {artifact.digest}")
        print(f"    manifest: {Path(artifact.path) / 'manifest.json'}")
        print(f"  next: {then}")
    else:
        for line in [
            *labelled("Saved", [f"{artifact.path} (your verified GPU kernel serving-kit)"]),
            *labelled("Next", [then]),
        ]:
            print(line)
    return 0


def _export_tokenizer_kit_cli(args: Any, candidate: Path) -> int:
    """Export a source-only first-party tokenizer ``serving-kit/`` into ``<out>/serving-kit/``."""
    from actuator.kernels.cpu_c11 import (
        FIRST_PARTY_ATOK_REFERENCE_PATH,
        verify_first_party_atok_reference,
    )
    from actuator.kernels.serving_kit import verify_serving_kit
    from actuator.kernels.tokenizer_spec import export_atok

    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            f"--out {out} already exists and is not an empty directory; export writes a "
            f"new one and never replaces an artifact. Pass a new --out."
        )

    # Case 1: Re-export an already-verified tokenizer serving-kit directory.
    src_kit = (
        candidate / "serving-kit"
        if (candidate / "serving-kit" / "manifest.json").is_file()
        else candidate
    )
    if (
        src_kit.is_dir()
        and (src_kit / "manifest.json").is_file()
        and (src_kit / "receipt.json").is_file()
        and (src_kit / "tokenizers").is_dir()
    ):
        ok, problems = verify_serving_kit(src_kit)
        if not ok:
            raise ActuatorRefusal(
                f"Source tokenizer serving-kit {src_kit} failed verification: {'; '.join(problems)}. "
                "Nothing was exported."
            )
        rec_doc = _read_json_mapping(src_kit / "receipt.json") or {}
        tok_dir = src_kit / "tokenizers"
        c_files = sorted(tok_dir.glob("*.c"))
        if not c_files:
            raise ActuatorRefusal(
                f"Source tokenizer serving-kit {src_kit} has no tokenizers/*.c source. "
                "Nothing was exported."
            )
        c_file = c_files[0]
        slug = str(getattr(args, "slug", None) or c_file.stem)
        atok_file = tok_dir / f"{c_file.stem}.atok"
        if not atok_file.is_file():
            raise ActuatorRefusal(
                f"Source tokenizer serving-kit {src_kit} is missing {atok_file.name}. "
                "Nothing was exported."
            )
        source_c = c_file.read_text(encoding="utf-8")
        atok_bytes = atok_file.read_bytes()
        receipts = list(rec_doc.get("verification_receipts") or [])
        model_id = str(rec_doc.get("model_id") or candidate.name)
        parity = rec_doc.get("parity")
    else:
        # Case 2: Model / tokenizer directory (or run directory containing tokenizer.json).
        tok_target: Path = candidate
        if candidate.is_dir() and not (candidate / "tokenizer.json").is_file():
            for sub in ("export-native", "export-adapter", "model"):
                if (candidate / sub / "tokenizer.json").is_file():
                    tok_target = candidate / sub
                    break
        if not tok_target.exists():
            raise ActuatorRefusal(
                f"--tokenizer-kit requires a model/tokenizer directory with tokenizer.json "
                f"or a verified tokenizer serving-kit, and {candidate} does not exist. "
                "Nothing was exported."
            )
        atok_bytes, _meta = export_atok(tok_target)
        source_c = FIRST_PARTY_ATOK_REFERENCE_PATH.read_text(encoding="utf-8")
        slug = str(getattr(args, "slug", None) or tok_target.stem or "tokenizer")
        receipt_obj = verify_first_party_atok_reference(
            tokenizer_or_path=tok_target,
            source_path=FIRST_PARTY_ATOK_REFERENCE_PATH,
        )
        if not receipt_obj.correct or receipt_obj.status != "PASS":
            raise ActuatorRefusal(
                f"First-party tokenizer verification failed ({receipt_obj.error_class}: "
                f"{receipt_obj.error_message}). Nothing was exported."
            )
        rec_dict = receipt_obj.as_dict()
        raw_meta = dict(rec_dict.get("raw_metadata") or {})
        try:
            from actuator.compress.vocab_adapt import compute_tokenizer_fingerprint

            tok_for_fp: Any = None
            if tok_target.is_dir():
                try:
                    from transformers import AutoTokenizer

                    tok_for_fp = AutoTokenizer.from_pretrained(str(tok_target), local_files_only=True)
                except Exception:  # noqa: BLE001
                    tok_for_fp = None
            if tok_for_fp is None:
                from tokenizers import Tokenizer

                tok_json = tok_target / "tokenizer.json" if tok_target.is_dir() else tok_target
                if tok_json.is_file():
                    tok_for_fp = Tokenizer.from_file(str(tok_json))
            if tok_for_fp is not None:
                raw_meta["tokenizer_fingerprint"] = compute_tokenizer_fingerprint(tok_for_fp)
                backend = getattr(tok_for_fp, "backend_tokenizer", None)
                if backend is not None:
                    raw_meta["backend_tokenizer_fingerprint"] = compute_tokenizer_fingerprint(backend)
        except Exception:  # noqa: BLE001
            pass
        rec_dict["raw_metadata"] = raw_meta
        receipts = [rec_dict]
        model_id = str(tok_target.name or "tokenizer")
        parity = None

    try:
        artifact = export_tokenizer_kit(
            out,
            model_id=model_id,
            slug=slug,
            source_c=source_c,
            atok_bytes=atok_bytes,
            verification_receipts=receipts,
            parity=parity,
        )
    except ExportRefused as exc:
        raise ActuatorRefusal(f"{exc}. Nothing was exported.") from exc

    then = f"python3 {Path(artifact.path) / 'verify_serving.py'}"
    if getattr(args, "verbose", False):
        print(f"  wrote {artifact.path}")
        print(f"    {artifact.format}, {len(artifact.files)} files, {artifact.digest}")
        print(f"    manifest: {Path(artifact.path) / 'manifest.json'}")
        print(f"  next: {then}")
    else:
        for line in [
            *labelled("Saved", [f"{artifact.path} (your verified source-only tokenizer serving-kit)"]),
            *labelled("Next", [then]),
        ]:
            print(line)
    return 0


def _export(args: Any) -> int:
    from actuator.actuators import quantize

    want_bundle = bool(getattr(args, "bundle", False))
    want_patch = bool(getattr(args, "harness_patch", False))
    explicit_fmt = getattr(args, "export_format", None)
    want_kernel_kit = bool(getattr(args, "kernel_kit", False)) or explicit_fmt == "kernel-kit"
    want_tokenizer_kit = (
        bool(getattr(args, "tokenizer_kit", False)) or explicit_fmt == "tokenizer-kit"
    )
    acl_scope = getattr(args, "acl_scope", None)
    raw_artifact = str(args.artifact)
    target_vram = getattr(args, "target_vram", None)
    max_kld = getattr(args, "max_kld", None)
    alloc_mode = getattr(args, "alloc_mode", "imatrix") or "imatrix"
    allocation = getattr(args, "allocation", None)
    context = getattr(args, "context", None)
    kv_quant = getattr(args, "kv_quant", None)
    cpu_moe = _parse_cpu_moe(getattr(args, "cpu_moe", None))
    eval_data = getattr(args, "eval_data", None)
    no_nextn = bool(getattr(args, "no_nextn", False))
    mtp = bool(getattr(args, "mtp", False))
    prune_experts = getattr(args, "prune_experts", None)
    trim_vocab = getattr(args, "trim_vocab", None)
    allow_unverified = bool(getattr(args, "allow_unverified", False))
    allow_custom_runtime = bool(getattr(args, "allow_custom_runtime", False))
    pre_transform = getattr(args, "pre_transform", "none") or "none"
    algorithm = getattr(args, "algorithm", "rtn") or "rtn"
    block_size = getattr(args, "block_size", None)
    mlx_method = getattr(args, "mlx_method", "convert") or "convert"
    q_mode = getattr(args, "q_mode", "affine") or "affine"
    q_group_size = getattr(args, "q_group_size", None)
    quant_predicate = getattr(args, "quant_predicate", None)
    target_bpw = getattr(args, "target_bpw", None)
    dwq_cache_targets = getattr(args, "dwq_cache_targets", None)

    given_gguf: dict[str, Any] = {
        "--quant": args.quant,
        "--imatrix": args.imatrix,
        "--ollama": args.ollama,
        "--converter": args.converter,
        "--target-vram": target_vram,
        "--max-kld": max_kld,
        "--alloc-mode": alloc_mode if alloc_mode != "imatrix" else None,
        "--allocation": allocation,
        "--context": context,
        "--cpu-moe": cpu_moe,
        "--eval-data": eval_data,
        "--no-nextn": no_nextn,
        "--mtp": mtp,
        "--prune-experts": prune_experts,
        "--trim-vocab": trim_vocab,
        "--allow-unverified": allow_unverified,
        "--allow-custom-runtime": allow_custom_runtime,
    }
    if str(getattr(args, "calibration_mode", "full") or "full").strip().lower() == "assistant-only":
        given_gguf["--calibration-mode assistant-only"] = True
    gguf_only = [flag for flag, value in given_gguf.items() if value not in (None, False, "")]
    if gguf_only and not args.gguf:
        one = len(gguf_only) == 1
        raise ActuatorRefusal(
            f"{', '.join(gguf_only)} {'goes' if one else 'go'} with --gguf, and this export is not "
            f"a GGUF. Leave {'it' if one else 'them'} out, or export --gguf. Nothing was exported."
        )
    vllm_only = [
        flag
        for flag, value in (
            ("--pre-transform", pre_transform if pre_transform != "none" else None),
            ("--algorithm", algorithm if algorithm != "rtn" else None),
            ("--block-size", block_size),
        )
        if value is not None
    ]
    if vllm_only and not args.vllm:
        them = "it" if len(vllm_only) == 1 else "them"
        raise ActuatorRefusal(
            f"{', '.join(vllm_only)} go with --vllm, and this export is not for vLLM. Leave "
            f"{them} out, or export --vllm SCHEME. Nothing was exported."
        )
    mlx_only = [
        flag
        for flag, value in (
            ("--q-bits", args.q_bits),
            ("--mlx-method", mlx_method if mlx_method != "convert" else None),
            ("--q-mode", q_mode if q_mode != "affine" else None),
            ("--q-group-size", q_group_size),
            ("--quant-predicate", quant_predicate),
            ("--target-bpw", target_bpw),
            ("--dwq-cache-targets", dwq_cache_targets),
        )
        if value is not None
    ]
    if mlx_only and not args.mlx:
        them = "it" if len(mlx_only) == 1 else "them"
        raise ActuatorRefusal(
            f"{', '.join(mlx_only)} go with --mlx. Leave {them} out, or export --mlx. "
            f"Nothing was exported."
        )
    lora_gguf_flag = bool(getattr(args, "lora_gguf", False))
    lora_gguf_only = [
        flag
        for flag, value in (
            ("--lora-dtype", getattr(args, "lora_dtype", None)),
            ("--base-gguf", getattr(args, "base_gguf", None)),
        )
        if value is not None
    ]
    if lora_gguf_only and not lora_gguf_flag:
        them = "it" if len(lora_gguf_only) == 1 else "them"
        raise ActuatorRefusal(
            f"{', '.join(lora_gguf_only)} go with --lora-gguf. Leave {them} out, or export "
            f"--lora-gguf. Nothing was exported."
        )
    if kv_quant is not None and args.mlx:
        raise ActuatorRefusal(
            "--kv-quant is not supported on --mlx exports (MLX KV-cache quantization is applied "
            "at inference or evaluation time via `actuator eval --eval quantized --kv-quant`). "
            "Leave out --kv-quant for --mlx export. Nothing was exported.",
            code="compat_conflict",
            facts={"flag": "--kv-quant", "runtime": "mlx"},
        )
    if kv_quant is not None and not (args.gguf or args.vllm):
        raise ActuatorRefusal(
            "--kv-quant goes with --gguf or --vllm. Leave it out or pick a runtime. "
            "Nothing was exported."
        )
    if args.gguf and args.quant and (target_vram is not None or max_kld is not None):
        flags = [
            flag
            for flag, value in (("--target-vram", target_vram), ("--max-kld", max_kld))
            if value is not None
        ]
        raise ActuatorRefusal(
            f"--quant cannot be combined with {' and '.join(flags)}: dynamic GGUF sizing chooses "
            f"the quantization profile automatically. Leave out --quant, or leave out "
            f"{' and '.join(flags)}. Nothing was exported.",
            code="compat_conflict",
            facts={"flags": ["--quant", *flags]},
        )
    if args.gguf and max_kld is not None and bool(getattr(args, "no_judge", False)):
        raise ActuatorRefusal(
            "--max-kld selects the smallest GGUF profile meeting a KLD threshold, which requires "
            "KLD judging and cannot be combined with --no-judge. Leave out --no-judge, or use "
            "--target-vram / --quant instead. Nothing was exported.",
            code="compat_conflict",
            facts={"flags": ["--max-kld", "--no-judge"]},
        )
    if args.gguf and kv_quant is not None:
        from actuator.recipes.compat import GGUF_KV_DTYPES

        # A flag no model makes valid: refused before the model is looked up (a Hub model's
        # configuration fetched) or anything is downloaded.
        if str(kv_quant).strip().lower() not in GGUF_KV_DTYPES:
            raise ActuatorRefusal(
                f"--kv-quant {kv_quant} is not a KV-cache type llama.cpp runs a GGUF with; it "
                f"runs {', '.join(sorted(GGUF_KV_DTYPES))}."
                + (" An fp8 KV cache is vLLM's (--vllm)." if "fp8" in str(kv_quant).lower() else "")
                + " Nothing was exported.",
                code="compat_conflict",  # a code of errors.CODES, as the other conflicts here
                facts={"runtime": "gguf", "kv_quant": kv_quant, "allowed": sorted(GGUF_KV_DTYPES)},
            )
    if args.ollama_replace and not args.ollama:
        raise ActuatorRefusal(
            "--replace goes with --ollama NAME: it replaces the model of that name Ollama already "
            "has. Leave it out, or add --ollama NAME. Nothing was exported."
        )
    if acl_scope is not None and not (want_bundle or want_patch):
        raise ActuatorRefusal(
            "--acl-scope goes with --bundle or --harness-patch. Leave it out, or export "
            "--bundle / --harness-patch. Nothing was exported."
        )

    is_hub = quantize.is_hub_repo_id(raw_artifact)
    candidate = Path(raw_artifact).expanduser() if not is_hub else Path(raw_artifact)
    if want_bundle or want_patch:
        return _export_bundle_or_patch(
            args,
            candidate,
            format_name="harness_patch" if want_patch else "bundle",
        )
    if want_kernel_kit:
        return _export_kernel_kit_cli(args, candidate)
    if want_tokenizer_kit:
        return _export_tokenizer_kit_cli(args, candidate)

    if args.ollama:
        quantize.refuse_without_ollama()
    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ActuatorRefusal(
            f"--out {out} already exists and is not an empty directory; export writes a "
            f"new one and never replaces a model. Pass a new --out."
        )

    if not is_hub:
        if _is_bundle_dir(candidate):
            bundle_adapter = candidate / "adapter"
            if (bundle_adapter / "adapter_config.json").is_file():
                candidate = bundle_adapter
            else:
                raise ActuatorRefusal(
                    f"{candidate} is a harness patch bundle without model weights; export it with "
                    "--harness-patch or --bundle. Nothing was exported."
                )
        elif _is_harness_patch_dir(candidate):
            raise ActuatorRefusal(
                f"{candidate} is a harness_patch artifact (no model weights); export it with "
                "--harness-patch or --bundle. Nothing was exported."
            )

        is_convert_dir = (
            candidate.is_dir()
            and not (candidate / "config.json").is_file()
            and not (candidate / "adapter_config.json").is_file()
            and (
                (candidate / "convert_manifest.json").is_file()
                or (candidate / "gates.json").is_file()
            )
        )
        if (candidate / "receipt.json").is_file() or is_convert_dir:
            found = quantize.kept_model(candidate)
            if found is None:
                if is_convert_dir:
                    raise ActuatorRefusal(
                        f"The conversion in {candidate} kept no model to export (expected "
                        f"{candidate / 'model' / 'config.json'}). Nothing was exported."
                    )
                info = inspect_run_artifact(candidate)
                if info["kind"] in ("bundle", "harness_patch"):
                    flag = "--bundle" if info["kind"] == "bundle" else "--harness-patch"
                    raise ActuatorRefusal(
                        f"The run in {candidate} produced a {info['kind']} artifact rather than "
                        f"standalone model weights; export it with `actuator export {candidate} "
                        f"{flag} --out <dir>`. Nothing was exported."
                    )
                raise ActuatorRefusal(
                    f"The run in {candidate} kept no model to export (`actuator explain {candidate}` "
                    f"says how it ended). Nothing was exported."
                )
            if is_convert_dir and quantize._conversion_blocked(candidate):
                quantize.refuse_held(candidate, found[0], export_anyway=args.export_anyway)
            candidate = found[0]

    if is_hub or candidate.exists():
        _precheck_export_compat(args, raw_artifact if is_hub else str(candidate), cpu_moe=cpu_moe)

    if is_hub:
        candidate = quantize.resolve_model_source(raw_artifact)

    kept = quantize.run_adapter(candidate, export_anyway=args.export_anyway)
    model = candidate if kept is not None else _model_dir(str(candidate), "the artifact")
    if kept is None and quantize.is_adapter(model):  # a LoRA adapter of no run's record
        kept = (None, model, False)
    if kept is not None:
        run, adapter, blocked = kept
        if args.export_anyway and not blocked:
            raise ActuatorRefusal(
                f"--export-anyway exports a model a run's gate blocked, and {adapter} is not one"
                + (f": the run in {run} exported it itself" if run is not None else "")
                + ". Leave out --export-anyway. Nothing was exported."
            )
        if args.adapter or lora_gguf_flag:
            return _write(args, adapter, out, run, blocked=blocked, adapter=adapter)
        return _write(args, adapter, out, run, blocked=blocked, kept_as=adapter)
    from actuator.recipes.pipeline import SCORED_EXPORT

    candidate = model.expanduser().absolute()
    has_receipt = (candidate / "receipt.json").is_file() or (
        candidate.name in ("export-native", SCORED_EXPORT)
        and (candidate.parent / "receipt.json").is_file()
    )
    associated = (
        quantize.run_export(model, export_anyway=args.export_anyway) if has_receipt else None
    )
    run = associated[0] if associated is not None else None
    blocked = associated is not None and associated[1].name == SCORED_EXPORT
    held = quantize.held_back_by(candidate) if associated is None else None
    if held is not None:  # another model inside a run whose gate blocked its export
        quantize.refuse_held(held, candidate, export_anyway=args.export_anyway)
        run, blocked = held, True
    if args.export_anyway and not blocked:
        raise ActuatorRefusal(
            f"--export-anyway exports a model a run's gate blocked (that run's "
            f"export-native.scoring or adapter), and {model} is not one. Leave out "
            f"--export-anyway. Nothing was exported."
        )
    return _write(args, model, out, run, blocked=blocked)


def _write(
    args: Any,
    model: Path,
    out: Path,
    run: Path | None,
    *,
    blocked: bool,
    adapter: Path | None = None,
    kept_as: Path | None = None,
) -> int:
    """Write ``model`` (of the run in ``run``, ``None`` for any other) in the format ``args``
    asks, into ``out``. ``adapter``: the LoRA adapter a run kept alone, copied as it is for
    ``--adapter``; ``kept_as``: that adapter (``model``), merged onto its original once every
    check of the format that needs no weights has passed (:func:`_whole`)."""
    from actuator.actuators import quantize

    source = kept_as or model
    if args.gguf:
        return _gguf(args, model, out, run, blocked=blocked, kept_as=kept_as)
    if getattr(args, "lora_gguf", False):
        return _lora_gguf(args, adapter or model, out, run, blocked=blocked, has_adapter=adapter is not None)
    if args.adapter and adapter is None and run is None:
        raise ActuatorRefusal(
            f"--adapter copies a LoRA adapter, and {model} is neither a LoRA adapter directory "
            f"nor a run's export. Give a run directory, its export-adapter or export-native, or "
            f"an adapter directory. Nothing was exported."
        )
    if args.adapter and run is not None and _blended(run):
        raise ActuatorRefusal(
            f"This run blended its trained model back toward the original (transform.merge_back), "
            f"so the model its gate judged is the blend, and an adapter alone is not that model: "
            f"the run keeps none. Export the whole model instead: actuator export {model} --gguf "
            f"--out <dir> (or --torchao, --vllm, --mlx), or copy {model} as it is. Nothing was "
            f"exported."
        )
    scheme = trained = None
    if args.torchao is not None:
        # Without an explicit scheme, reuse the scheme the run trained with (training.qat_scheme).
        trained = quantize.qat_scheme(run) if run is not None else None
        scheme = args.torchao or trained
        if not scheme:
            raise ActuatorRefusal(
                f"--torchao needs a scheme: {', '.join(TORCHAO_SCHEMES)}. Without one it takes "
                f"the scheme a run trained for (training.qat_scheme), and {model} is not the "
                f"export of such a run. Nothing was exported."
            )
        quantize.torchao_ready(model, scheme, as_trained=scheme == trained)
    elif args.vllm:
        quantize.vllm_ready(model)
    elif args.mlx:
        quantize.mlx_ready(model, export_anyway=bool(args.export_anyway))
    with _whole(run, kept_as, model, out) as whole:
        if out.exists():  # empty: the checkpoint directory takes its place
            out.rmdir()
        if args.merged:
            # The adapter merged onto its original moves into place; a whole model is copied
            # as it is.
            artifact = export_backend_native(whole, out, exporter=_move if kept_as else _copy)
            what = "your merged Hugging Face model"
            then = f"AutoModelForCausalLM.from_pretrained({str(out)!r}) loads it"
        elif scheme is not None:
            artifact = quantize.torchao(whole, out, scheme, as_trained=scheme == trained)
            what = f"your model, quantized to {scheme} by torchao"
            then = f"AutoModelForCausalLM.from_pretrained({str(out)!r}) loads it; so does vllm serve"
        elif args.vllm:
            # Calibration prefers explicit --calibration-data, else the run's own rows.
            cal_data = getattr(args, "calibration_data", None)
            cal_mode = getattr(args, "calibration_mode", "full") or "full"
            cal_mix = float(getattr(args, "calibration_mix", 0.3))
            rows = quantize.training_rows(run) if (cal_data is None and run is not None) else None
            calibration = None
            effective_cal_data = cal_data
            if cal_data is None and rows is not None:
                if cal_mode == "full":
                    calibration = quantize.calibration_texts(
                        whole, rows, chat=quantize.trained_as_chat(run, rows)
                    )
                else:
                    effective_cal_data = rows
            artifact = quantize.vllm(
                whole,
                out,
                args.vllm,
                calibration=calibration,
                pre_transform=getattr(args, "pre_transform", "none") or "none",
                algorithm=getattr(args, "algorithm", "rtn") or "rtn",
                kv_quant=getattr(args, "kv_quant", None) or "none",
                block_size=getattr(args, "block_size", None),
                calibration_mode=cal_mode,
                calibration_data=effective_cal_data,
                calibration_mix=cal_mix,
            )
            what = f"your model, quantized to {args.vllm} for vLLM"
            then = f"vllm serve {out}"
        elif args.mlx:
            cal_data = getattr(args, "calibration_data", None)
            cal_mode = getattr(args, "calibration_mode", "full") or "full"
            cal_mix = float(getattr(args, "calibration_mix", 0.3))
            rows = quantize.training_rows(run) if (cal_data is None and run is not None) else None
            calibration = None
            effective_cal_data = cal_data
            if cal_data is None and rows is not None:
                if cal_mode == "full":
                    calibration = quantize.calibration_texts(
                        whole, rows, chat=quantize.trained_as_chat(run, rows)
                    )
                else:
                    effective_cal_data = rows
            mlx_method = getattr(args, "mlx_method", "convert") or "convert"
            dwq_cache = getattr(args, "dwq_cache_targets", None)
            artifact = quantize.mlx(
                whole,
                out,
                args.q_bits,
                method=mlx_method,
                q_mode=getattr(args, "q_mode", "affine") or "affine",
                q_group_size=getattr(args, "q_group_size", None),
                quant_predicate=getattr(args, "quant_predicate", None),
                target_bpw=getattr(args, "target_bpw", None),
                dwq_cache_targets=True if dwq_cache is None else bool(dwq_cache),
                calibration=calibration,
                calibration_data=effective_cal_data,
                calibration_mode=cal_mode,
                calibration_mix=cal_mix,
                export_anyway=bool(args.export_anyway),
            )
            bits = f", quantized to {args.q_bits} bits" if args.q_bits is not None else ""
            method_note = f" ({mlx_method})" if mlx_method != "convert" else ""
            what = f"your model for MLX{method_note}{bits}"
            then = f"mlx_lm.generate --model {out} --prompt 'Hello' (or open it in LM Studio)"
        else:
            artifact = quantize.adapter(run, out, adapter)
            what = "the LoRA adapter, to load beside the original model"
            then = f"PEFT's PeftModel.from_pretrained(original_model, {str(out)!r}) loads it"
            if run is not None and quantize.adapter_takes_template(run, model):
                what += " once this run's chat template is copied onto it"
                then = (
                    f"first copy this run's chat template onto the original model, as training "
                    f"did: trl.clone_chat_template(original_model, "
                    f"AutoTokenizer.from_pretrained({str(out)!r}), {str(out)!r}); then {then}"
                    + ("" if adapter is not None else f". Or use the trained model itself, {model}")
                )
    _record_blocked(out, run, source, blocked)
    if blocked:
        what += f"; exported though the run's gate blocked it ({BLOCKED_RECORD} beside it says so)"
    if args.verbose:
        print(f"  wrote {artifact.path}")
        print(f"    {artifact.format}, {len(artifact.files)} files, {artifact.digest}")
        print(f"  next: {then}")
    else:
        for line in [*labelled("Saved", [f"{artifact.path} ({what})"]),
                     *labelled("Next", [then])]:
            print(line)
    return 0


def _lora_gguf(
    args: Any,
    model: Path,
    out: Path,
    run: Path | None,
    *,
    blocked: bool,
    has_adapter: bool,
) -> int:
    """Convert a PEFT LoRA adapter directly into a ``llama.cpp --lora`` GGUF file without
    loading or merging a 16-bit base model (:func:`_whole` is never invoked)."""
    from actuator.compress._gguf_contracts import read_gguf_base_manifest

    if run is not None and _blended(run):
        raise ActuatorRefusal(
            f"This run blended its trained model back toward the original (transform.merge_back), "
            f"so the model its gate judged is the blend, and an adapter alone is not that model: "
            f"the run keeps none. Export the whole model instead: actuator export {model} --gguf "
            f"--out <dir>. Nothing was exported."
        )

    adapter_dir = model
    if not has_adapter:
        if run is not None and (run / "export-adapter" / "adapter_config.json").is_file():
            adapter_dir = run / "export-adapter"
        elif not (adapter_dir / "adapter_config.json").is_file():
            raise ActuatorRefusal(
                f"--lora-gguf converts a PEFT LoRA adapter directly to llama.cpp --lora GGUF "
                f"(without loading a 16-bit base model), and {model} is not a LoRA adapter "
                f"directory (missing adapter_config.json). Give a LoRA run directory, its "
                f"export-adapter directory, or any PEFT LoRA adapter directory. Nothing was exported."
            )

    lora_dtype = str(getattr(args, "lora_dtype", None) or "q8_0").strip().lower()
    base_gguf = getattr(args, "base_gguf", None)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "adapter.gguf"
    try:
        artifact = export_lora_gguf(
            adapter_dir,
            target,
            base_gguf=base_gguf,
            lora_dtype=lora_dtype,
        )
    except ExportRefused as exc:
        raise ActuatorRefusal(f"{exc}. Nothing was exported.") from exc

    _record_blocked(out, run, adapter_dir, blocked)
    manifest = read_gguf_base_manifest(adapter_dir)
    if base_gguf:
        base_hint = str(base_gguf)
    elif manifest is not None and manifest.base_gguf_paths:
        base_hint = manifest.base_gguf_paths[0]
    elif manifest is not None and manifest.base_gguf_file:
        base_hint = manifest.base_gguf_file
    else:
        base_hint = "<base-model.gguf>"

    what = f"your LoRA adapter for llama.cpp ({lora_dtype})"
    if blocked:
        what += f"; exported though the run's gate blocked it ({BLOCKED_RECORD} beside it says so)"
    then = f"llama-server -m {base_hint} --lora {artifact.path}"

    if args.verbose:
        meta = artifact.metadata
        with open(artifact.path, "rb") as stream:
            file_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        print(f"  wrote {artifact.path}")
        print(f"    sha256 of {Path(artifact.path).name}: {file_sha256}")
        print(
            f"    GGUF v{meta['gguf_version']}, {meta['tensor_count']} tensors, "
            f"{meta.get('architecture', '?')}, {lora_dtype}"
        )
        print(f"  next: {then}")
    else:
        for line in [*labelled("Saved", [f"{artifact.path} ({what})"]), *labelled("Next", [then])]:
            print(line)
    return 0


@contextlib.contextmanager
def _whole(run: Path | None, adapter: Path | None, model: Path, out: Path) -> Iterator[Path]:
    """The whole model an export writes: ``model`` itself, or, where ``adapter`` (a LoRA adapter
    kept alone) is given, it merged onto its original (``quantize.merged``) in a folder beside
    ``--out`` that is removed once the export ends."""
    if adapter is None:
        yield model
        return
    from actuator.actuators import quantize

    where = Path(os.path.abspath(out))
    staging = where.with_name(f".{where.name}.merged")
    if staging.exists():
        shutil.rmtree(staging)  # a merge an earlier export of this --out left
    try:
        yield quantize.merged(run, adapter, staging)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _copy(source: Path, path: Path) -> None:
    shutil.copytree(source, path)


def _move(source: Path, path: Path) -> None:
    """A merge staged beside ``--out`` (``export``) put in place: a rename on the same disk."""
    shutil.move(str(source), str(path))


def _record_blocked(out: Path, run: Path | None, model: Path, blocked: bool) -> None:
    """Write :data:`BLOCKED_RECORD` into ``out`` where ``model`` is a blocked run's kept weights:
    the run, that its gate blocked the export, the identity of the weights exported (the
    receipt's ``export.kept``) and how to read why; nothing otherwise."""
    if not blocked or run is None:
        return
    import json

    from actuator.audit.receipt import read_receipt

    if (run / "receipt.json").is_file():
        kept = (read_receipt(run).get("export") or {}).get("kept") or {}
        note = (
            f"The run's gate blocked this model's export; it was exported with "
            f"`actuator export --export-anyway`. `actuator explain {run.resolve()}` says why the "
            f"gate blocked it."
        )
    else:
        kept = {}
        note = (
            f"The conversion in {run.resolve()} did not clear its export checks; this model was "
            f"exported with `actuator export --export-anyway`. See `{(run / 'gates.json').resolve()}`."
        )
    record = {
        "schema": "actuator.blocked-export/v1",
        "exported_anyway": True,
        "run": str(run.resolve()),
        "from": {"path": str(model.resolve()), "digest": kept.get("digest")},
        "note": note,
    }
    (out / BLOCKED_RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def _gguf(
    args: Any,
    model: Path,
    out: Path,
    run: Path | None,
    *,
    blocked: bool = False,
    kept_as: Path | None = None,
) -> int:
    from actuator.actuators import quantize

    target_vram = getattr(args, "target_vram", None)
    max_kld = getattr(args, "max_kld", None)
    alloc_mode = getattr(args, "alloc_mode", "imatrix") or "imatrix"
    allocation = getattr(args, "allocation", None)
    prune_experts = getattr(args, "prune_experts", None)
    trim_vocab = getattr(args, "trim_vocab", None)
    allow_unverified = bool(getattr(args, "allow_unverified", False))
    allow_custom_runtime = bool(getattr(args, "allow_custom_runtime", False))
    if args.quant and (target_vram is not None or max_kld is not None):
        flags = [
            flag
            for flag, value in (("--target-vram", target_vram), ("--max-kld", max_kld))
            if value is not None
        ]
        raise ActuatorRefusal(
            f"--quant cannot be combined with {' and '.join(flags)}: dynamic GGUF sizing chooses "
            f"the quantization profile automatically. Leave out --quant, or leave out "
            f"{' and '.join(flags)}. Nothing was exported.",
            code="compat_conflict",
            facts={"flags": ["--quant", *flags]},
        )
    if allocation is not None and (target_vram is not None or max_kld is not None):
        raise ActuatorRefusal(
            "--allocation cannot be combined with --target-vram or --max-kld; pass either an "
            "existing allocation mask or a target budget. Nothing was exported.",
            code="compat_conflict",
            facts={"flags": ["--allocation"]},
        )
    if max_kld is not None and bool(getattr(args, "no_judge", False)):
        raise ActuatorRefusal(
            "--max-kld selects the smallest GGUF profile meeting a KLD threshold, which requires "
            "KLD judging and cannot be combined with --no-judge. Leave out --no-judge, or use "
            "--target-vram / --quant instead. Nothing was exported.",
            code="compat_conflict",
            facts={"flags": ["--max-kld", "--no-judge"]},
        )

    asked = [kind.strip().lower() for kind in (args.quant or GGUF_DEFAULT).split(",")]
    types = list(dict.fromkeys(kind for kind in asked if kind))
    unknown = [kind for kind in types if kind not in GGUF_TYPES]
    if not types or unknown:
        named = ", ".join(unknown) or "no type"
        raise ActuatorRefusal(
            f"--quant {args.quant}: {named} is not one of llama-quantize's types, which are "
            f"{', '.join(GGUF_TYPES)}. Nothing was exported."
        )
    names = quantize.ollama_names(args.ollama, types) if args.ollama else []
    quantize.refuse_taken_ollama(names, replace=args.ollama_replace)
    cal_data = getattr(args, "calibration_data", None)
    cal_mode = getattr(args, "calibration_mode", "full") or "full"
    cal_mix = float(getattr(args, "calibration_mix", 0.3))
    context = getattr(args, "context", None)
    kv_quant = getattr(args, "kv_quant", None)
    cpu_moe = _parse_cpu_moe(getattr(args, "cpu_moe", None))
    eval_data = getattr(args, "eval_data", None)
    no_nextn = bool(getattr(args, "no_nextn", False))
    mtp = bool(getattr(args, "mtp", False))

    calibration: list[Any] | None = None
    effective_cal_data: str | Path | None = cal_data
    auto_calibrate = any(
        x is not None for x in (target_vram, max_kld, allocation, prune_experts, trim_vocab)
    )
    need_imatrix = bool(args.imatrix or cal_data is not None or cal_mode != "full")
    if args.imatrix and cal_data is None:
        rows = quantize.training_rows(run) if run is not None else None
        if rows is None:
            why = (
                f"the run in {run} trained on rows that are not a file on this computer"
                if run is not None
                else f"{model} is not a run folder, export-adapter, or export-native"
            )
            raise ActuatorRefusal(
                f"--imatrix builds the importance matrix from a run's training rows or "
                f"--calibration-data, and {why}. Pass --calibration-data FILE, give a run folder "
                f"with local training rows, or leave out --imatrix. Nothing was exported."
            )
        if cal_mode == "full":
            calibration = quantize.calibration_texts(
                model, rows, chat=quantize.trained_as_chat(run, rows)
            )
        elif cal_mode == "assistant-only":
            from actuator.data.rows import validate as validate_rows

            calibration = list(validate_rows(rows).rows[: quantize.CALIBRATION_ROWS])
        else:
            effective_cal_data = rows
    elif cal_mode == "assistant-only" and cal_data is None:
        rows = quantize.training_rows(run) if run is not None else None
        if rows is not None:
            from actuator.data.rows import validate as validate_rows

            calibration = list(validate_rows(rows).rows[: quantize.CALIBRATION_ROWS])
    elif cal_mode != "full" and effective_cal_data is None and run is not None:
        effective_cal_data = quantize.training_rows(run)
    elif auto_calibrate and not args.imatrix and cal_data is None and run is not None:
        # Dynamic sizing, allocation masks, and structural cuts calibrate from the run's training
        # rows when available on disk so masks rebuild byte for byte.
        rows = quantize.training_rows(run)
        if rows is not None:
            calibration = quantize.calibration_texts(
                model, rows, chat=quantize.trained_as_chat(run, rows)
            )
            need_imatrix = True

    if kept_as is not None:
        # A LoRA adapter kept alone is merged first (_whole): every check that needs none of
        # its weights, llama.cpp's tools fetched included, comes before that work.
        quantize.gguf_ready(
            model,
            types,
            converter=args.converter,
            imatrix=need_imatrix and cal_mode != "assistant-masked",
            masked_imatrix=cal_mode == "assistant-masked",
            dynamic=bool(target_vram is not None or max_kld is not None),
            verbose=args.verbose,
            target_vram=target_vram,
            max_kld=max_kld,
            alloc_mode=alloc_mode,
            allocation=allocation,
            calibration_mode=cal_mode,
            calibration_mix=cal_mix,
            context=context,
            kv_quant=kv_quant,
            prune_experts=prune_experts,
            trim_vocab=trim_vocab,
            allow_unverified=allow_unverified,
            allow_custom_runtime=allow_custom_runtime,
        )
    # By default the tools' own output goes to the file DIR.export.log beside --out, never into
    # it (--out is what push uploads), and each step is one plain line; -v streams it here, as
    # the tools print it. Absolute, so --out . or .. puts it beside that folder too.
    where = Path(os.path.abspath(out))
    log = None if args.verbose else where.with_name(where.name + EXPORT_LOG)
    making = None
    if log is not None:
        if target_vram is not None:
            label_desc = f"dynamic GGUF ({target_vram})"
            what = f"{label_desc} of {model}, for Ollama and LM Studio, in {out}"
        elif max_kld is not None:
            label_desc = f"dynamic GGUF (max-kld {max_kld:g})"
            what = f"{label_desc} of {model}, for Ollama and LM Studio, in {out}"
        elif allocation is not None:
            what = f"dynamic GGUF (allocation mask) of {model}, for Ollama and LM Studio, in {out}"
        else:
            files = "a GGUF file" if len(types) == 1 else f"{len(types)} GGUF files"
            what = f"{files} of {model} ({', '.join(types)}), for Ollama and LM Studio, in {out}"
        making = labelled("Making", [what])[0]
    try:
        with _whole(run, kept_as, model, out) as whole:
            written = quantize.gguf(
                whole,
                out,
                types,
                converter=args.converter,
                calibration=calibration,
                system=quantize.system_prompt(run) if run is not None else None,
                judge_run=None
                if run is None or args.no_judge or not (run / "receipt.json").is_file()
                else run,
                log=log,
                making=making,
                target_vram=target_vram,
                max_kld=max_kld,
                alloc_mode=alloc_mode,
                allocation=allocation,
                context=context,
                kv_quant=kv_quant,
                cpu_moe=cpu_moe,
                calibration_mode=cal_mode,
                calibration_data=effective_cal_data,
                calibration_mix=cal_mix,
                eval_data=None if args.no_judge else eval_data,
                no_nextn=no_nextn,
                mtp=mtp,
                no_judge=bool(getattr(args, "no_judge", False)),
                prune_experts=prune_experts,
                trim_vocab=trim_vocab,
                allow_unverified=allow_unverified,
                allow_custom_runtime=allow_custom_runtime,
            )
    finally:
        # Files an export wrote carry the record even when it then ended refused (a later type
        # that failed, a comparison asked for that did not run).
        if out.is_dir() and any(out.iterdir()):
            _record_blocked(out, run, kept_as or model, blocked)

    ollama = shutil.which("ollama") if names else None
    # Asked again now, minutes after the first check: a model added to Ollama under one of these
    # names while the export ran is not replaced either, unless --replace says to.
    taken = [] if ollama is None or args.ollama_replace else quantize.ollama_taken(names)
    if taken is None:
        create = "; ".join(
            f"ollama create {name} -f {modelfile}"
            for (_, _, modelfile), name in zip(written, names, strict=True)
        )
        raise ActuatorRefusal(
            f"the GGUF files and their Modelfiles are in {out}, but Ollama did not answer when "
            f"asked which models it has (`ollama list` failed; is it running?), so nothing was "
            f"added to it: a model it already has under {', '.join(names)} would be replaced. "
            f"Once Ollama is running, run: {create}"
        )
    if taken:
        create = "; ".join(
            f"ollama create {name} -f {modelfile}"
            for (_, _, modelfile), name in zip(written, names, strict=True)
            if name in taken
        )
        raise ActuatorRefusal(
            f"the GGUF files and their Modelfiles are in {out}, but Ollama now has a model named "
            f"{', '.join(taken)} (added while this export ran), so nothing was added to Ollama "
            f"and nothing in it was replaced. To replace it, run: {create}; or run the same with "
            f"another name.",
            code="ollama_name_taken",
            facts={"names": taken},
        )
    if ollama is not None:
        for (_, _, modelfile), name in zip(written, names, strict=True):
            print(
                f"  creating the Ollama model {name} (ollama create)"
                if log is None
                else f"Adding it to Ollama as {name} ...",
                flush=True,
            )
            # Captured: ollama create redraws its progress with terminal escapes whether or not
            # it writes to a terminal (cmd/cmd.go CreateHandler, progress/progress.go), which
            # fill a log.
            created = subprocess.run(
                [ollama, "create", name, "-f", str(modelfile)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                check=False,
            )
            if created.returncode != 0:
                print(created.stdout, end="", file=sys.stderr)  # Ollama's, above the refusal
                raise ActuatorRefusal(
                    f"the GGUF files and their Modelfiles are in {out}, but ollama create {name} "
                    f"exited {created.returncode} (its output is above). Once Ollama is running, "
                    f"run: ollama create {name} -f {modelfile}"
                )
    if names and ollama is None:  # gone since the export began (refuse_without_ollama)
        raise ActuatorRefusal(
            f"the GGUF files and their Modelfiles are in {out}, but Ollama is not installed on "
            f"this computer, so {', '.join(names)} was not created. Install it from "
            f"https://ollama.com/download, then run: ollama create {names[0]} -f "
            f"{written[0][2]}",
            code="ollama_missing",
        )
    judged = out / "quantized.json"  # written by the judgement alone, into a new --out

    dynamic_label: str | None = None
    if target_vram is not None:
        dynamic_label = f"mixed-precision, <= {target_vram}"
    elif max_kld is not None:
        dynamic_label = f"mixed-precision, KLD <= {max_kld:g}"
    elif allocation is not None:
        dynamic_label = "mixed-precision, allocation mask"

    # Printed last, so a log's tail (the web app's) shows the files.
    if log is not None:
        _gguf_account(written, judged, log, names, blocked=blocked, kind_label=dynamic_label)
        return 0
    if blocked:
        print(f"  exported though the run's gate blocked it; {out / BLOCKED_RECORD} says so")
    for kind, artifact, modelfile in written:
        meta = artifact.metadata
        # The file's own hash: sha256sum's, and Ollama's blob's.
        with open(artifact.path, "rb") as stream:
            file_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        print(f"  wrote {artifact.path}")
        print(f"    sha256 of {Path(artifact.path).name}: {file_sha256}")
        shown_kind = dynamic_label or kind
        print(f"    GGUF v{meta['gguf_version']}, {meta['tensor_count']} tensors, {shown_kind}")
        print(f"  wrote {modelfile}")
    mask_file = out / "allocation-mask.json"
    if mask_file.is_file():
        print(f"  wrote {mask_file}: portable dynamic mixed-precision allocation mask")
    if judged.is_file():
        print(f"  wrote {judged}: each quantized file against the 16-bit model")
    if not names:
        for _, artifact, modelfile in written:
            print(
                f"  next: ollama create <name> -f {modelfile}   (or open {artifact.path} in "
                f"LM Studio)"
            )
    else:
        for name in names:
            print(f"  created the Ollama model {name}")
            print(f"  next: ollama run {name}")
    return 0


def _gguf_account(
    written: list[Any],
    judged: Path,
    log: Path,
    names: list[str],
    *,
    blocked: bool = False,
    kind_label: str | None = None,
) -> None:
    """A GGUF export's short account: the files written, the log of the tools' own output, and
    how to run the model, as the full lines in :func:`_gguf` say it; ``blocked``: that the run's
    gate blocked the model, exported anyway."""
    anyway = "; exported though the run's gate blocked it" if blocked else ""
    saved = []
    for kind, artifact, modelfile in written:
        shown_kind = kind_label or kind
        saved += [
            f"{artifact.path} (your model, {shown_kind}{anyway})",
            f"{modelfile} (what Ollama reads to add it)",
        ]
    if blocked:
        record = Path(written[0][1].path).parent / BLOCKED_RECORD
        saved.append(f"{record} (the record that the run's gate blocked this model)")
    mask_file = Path(written[0][1].path).parent / "allocation-mask.json"
    if mask_file.is_file():
        saved.append(f"{mask_file} (the portable dynamic mixed-precision allocation mask)")
    if judged.is_file():
        saved.append(f"{judged} (how each smaller file compares with the full-size model)")
    lines = labelled("Saved", [*saved, f"{log} (the tools' own output)"])
    if not names:
        lines += labelled(
            "Next",
            [
                f"ollama create NAME -f {modelfile}   (choose any NAME; or open {artifact.path} "
                f"in LM Studio)"
                for _, artifact, modelfile in written
            ],
        )
    else:
        lines += labelled("Added", [f"to Ollama as {name}" for name in names])
        lines += labelled("Next", [f"ollama run {name}" for name in names])
    for line in lines:
        print(line)


def push(args: Any) -> int:
    """Upload ARTIFACT to the Hub repository ``--repo``, private unless ``--public``."""
    model = Path(args.artifact)
    sibling = _run_export_sibling(model)
    if sibling is not None:
        raise ActuatorRefusal(
            f"{model} does not exist (this run saved {sibling}); "
            f"pass {model.parent} or {sibling} instead."
        )
    try:
        from actuator.actuators.hub import push as upload

        url = upload(
            args.artifact,
            args.repo,
            private=not args.public,
            export_anyway=bool(getattr(args, "export_anyway", False)),
        )
    except ModuleNotFoundError as exc:
        if not (exc.name or "").startswith("huggingface_hub"):
            raise
        from actuator import engine

        raise ActuatorRefusal(
            f"actuator push needs the [trl] extra ({exc.name} is not installed): "
            f"{install_command('trl')}",
            code="engine_missing",
            facts={"engine": None, "for": engine.for_words(), "part": True},
            remedies=({"addon": engine.ADDON}, {"command": engine.command()}),
        ) from exc
    print(f"  pushed to {url}")
    return 0
