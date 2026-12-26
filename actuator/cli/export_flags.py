"""Declarative flag tables for ``actuator export`` and ``actuator push``."""

from __future__ import annotations

import argparse
import functools

from actuator.actuators.quantize import (
    EXPORT_LOG,
    GGUF_DEFAULT,
    TORCHAO_SCHEMES,
    TORCHAO_UNSUPPORTED,
)
from actuator.cli.declare import arg, flag, register

gguf = functools.partial(flag, group="gguf")
vllm = functools.partial(flag, group="vllm")
mlx = functools.partial(flag, group="mlx")
lora = functools.partial(flag, group="lora_gguf")
_SCHEMES = "; ".join(f"{name}: {what}" for name, what in TORCHAO_SCHEMES.items())

ExportSource = {
    "artifact": arg(
        "a model directory, run directory, or Hugging Face Hub ID (owner/repo[@rev]): a run's "
        "folder (the model it kept), its export-native, its LoRA adapter (export-adapter, merged "
        "onto the original for every format but --adapter), any local model or adapter, or a Hub "
        "repo ID"
    )
}

ExportFormatFlags = {
    "gguf": flag("GGUF, the file Ollama, LM Studio and llama.cpp run", False),
    "merged": flag(
        "a standalone Hugging Face checkpoint (merges a LoRA adapter onto its original)",
        False,
        names=("--merged", "--merge"),
    ),
    "torchao": flag(
        "a checkpoint quantized by torchao, which transformers and vLLM load, in one of "
        "training.qat_scheme's schemes; without SCHEME, a run trained with one exports in it: "
        f"{_SCHEMES}. Not written on this install: {', '.join(TORCHAO_UNSUPPORTED)}",
        metavar="SCHEME",
        nargs="?",
        const="",
    ),
    "vllm": flag(
        "a checkpoint vLLM serves, quantized by llm-compressor to its scheme (W4A16, W8A8, "
        "FP8_DYNAMIC, NVFP4, ...); llm-compressor runs in its own environment, which the "
        "installer adds with --with-llmcompressor",
        metavar="SCHEME",
    ),
    "mlx": flag("MLX, which mlx_lm and LM Studio load on a Mac", False),
    "adapter": flag(
        "the LoRA adapter a run kept, unmerged, to load beside the original model", False
    ),
    "lora_gguf": flag(
        "a llama.cpp --lora GGUF adapter written directly from a PEFT LoRA adapter (no 16-bit base model required)",
        False,
    ),
    "bundle": flag(
        "a coupled delivery bundle (<out>/bundle/) with adapter, harness patch, verifiers "
        "manifest, verdict, and SHA-256 bundle_manifest.json",
        False,
    ),
    "harness_patch": flag(
        "a harness patch delivery bundle (<out>/bundle/) with harness patch diffs, verifiers "
        "manifest, verdict, and SHA-256 bundle_manifest.json",
        False,
    ),
    "kernel_kit": flag(
        "a self-contained GPU kernel serving-kit (<out>/serving-kit/) with verified kernels, "
        "modes.json, vLLM custom-op plugin, preflight launcher, and SHA-256 manifest.json",
        False,
    ),
    "export_format": flag(
        "explicit serving-kit export format alias ('kernel-kit')",
        choices=("kernel-kit",),
        names=("--format",),
    ),
}

ExportFlags = {
    "lora_dtype": lora(
        "with --lora-gguf: tensor precision for the exported LoRA GGUF (default q8_0; tensors "
        "whose inner dimension is not a multiple of 32 fall back to f16)",
        choices=("q8_0", "f16", "bf16", "f32"),
    ),
    "base_gguf": lora(
        "with --lora-gguf: optional base .gguf file used to derive architecture and verify tensor "
        "shapes when exporting an adapter without actuator_gguf_base.json",
        metavar="FILE",
    ),
    "acl_scope": flag(
        "with --bundle or --harness-patch: ACL scope tag (public, org, tenant:<id>, or group:<id>)",
        metavar="SCOPE",
    ),
    "parity_receipt": flag(
        "with --kernel-kit: JSON file declaring measured full-model prompt parity "
        "(token_identical or within_dtype_tol with num_prompts >= 1)",
        metavar="PATH",
    ),
    "pre_transform": vllm(
        "with --vllm: optional pre-quantization transform (default none)",
        "none",
        choices=("none", "spinquant", "smoothquant", "awq", "quip"),
    ),
    "algorithm": vllm(
        "with --vllm: quantization algorithm (default rtn)",
        "rtn",
        choices=("rtn", "gptq", "autoround"),
    ),
    "block_size": vllm(
        "with --vllm: optional Hadamard block size for spinquant or quip transforms", int, "INT"
    ),
    "mlx_method": mlx(
        "with --mlx: mlx-lm compression tool (default convert)",
        "convert",
        choices=("convert", "dynamic-quant", "gptq", "dwq", "awq"),
    ),
    "q_mode": mlx(
        "with --mlx: quantization mode (default affine)",
        "affine",
        choices=("affine", "mxfp4", "nvfp4", "mxfp8"),
    ),
    "q_group_size": mlx(
        "with --mlx: quantization group size (for example 16, 32, 64, 128)", int, "INT"
    ),
    "quant_predicate": mlx(
        "with --mlx: affine mixed-bit quantization predicate preset",
        choices=("mixed_2_6", "mixed_3_4", "mixed_3_6", "mixed_4_6"),
    ),
    "target_bpw": mlx(
        "with --mlx --mlx-method dynamic-quant: target bits per weight (for example 4.5)",
        float,
        "FLOAT",
    ),
    "dwq_cache_targets": mlx(
        "with --mlx --mlx-method dwq: cache teacher logits to disk before distillation (enabled "
        "by default; pass --no-dwq-cache-targets to disable)",
        action=argparse.BooleanOptionalAction,
    ),
    "q_bits": mlx(
        "with --mlx: quantize to 2, 3, 4, 5, 6, or 8 bits per weight (default: weights' own type)",
        int,
        choices=(2, 3, 4, 5, 6, 8),
    ),
    "no_judge": flag(
        "do not judge a run's quantized GGUF files against its 16-bit model on the run's unseen "
        "rows (judged by default)",
        False,
    ),
    "export_anyway": flag(
        "export a model the run's gate blocked: ARTIFACT is that run's folder, "
        "export-native.scoring, or adapter; the export says it was blocked",
        False,
    ),
    "out": flag("a new or empty directory", metavar="DIR", required=True),
    "verbose": flag(
        "print every detail instead of the short account: with --gguf the converter's, the "
        "quantizer's and the comparison's own output as they run (by default it goes to the file "
        f"DIR{EXPORT_LOG}, beside DIR); each file's identity; and the libraries' warnings",
        False,
        names=("-v", "--verbose"),
    ),
    "quant": gguf(
        "with --gguf: one or more of llama-quantize's types, comma-separated, each written from "
        f"one conversion: {GGUF_DEFAULT} (default; about a third of f16's size), q8_0, q6_k, "
        "q5_k_m, q4_k_s, q3_k_m, iq3_xs, q2_k, f16, bf16 and every other type llama.cpp lists",
        metavar="T1,T2,...",
    ),
    "imatrix": gguf(
        "with --gguf: quantize with an importance matrix built from the run's training rows or "
        "--calibration-data (llama-imatrix), for better small types",
        False,
    ),
    "target_vram": gguf(
        "with --gguf: dynamic mixed-precision allocation targeting a VRAM budget (for example 8GB "
        "or 12GiB), verified via llama-quantize --dry-run",
        metavar="SIZE",
    ),
    "max_kld": gguf(
        "with --gguf: bracket-search dynamic tiers for the smallest profile achieving mean KLD <= FLOAT",
        float,
        "FLOAT",
    ),
    "alloc_mode": gguf(
        "with --gguf --target-vram: sensitivity allocator mode (default: imatrix)",
        "imatrix",
        choices=("imatrix", "kl-surrogate"),
    ),
    "allocation": gguf(
        "with --gguf: apply an existing portable allocation-mask.json instead of solving a new one",
        metavar="MASK.json",
    ),
    "context": gguf(
        "with --gguf: target context length for VRAM and KV-cache budgeting (default 4096)",
        int,
        "TOKENS",
    ),
    "kv_quant": flag(
        "KV-cache quantization: for --gguf (f16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1) or for --vllm (fp8)",
        metavar="DTYPE",
    ),
    "cpu_moe": gguf(
        "with --gguf: offload MoE routed expert layers to CPU RAM ('auto' or non-negative integer layer count)",
        metavar="auto|N",
    ),
    "calibration_mode": flag(
        "calibration preparation mode: full (default), assistant-dense (compacts verbose tool "
        "outputs and blends general anchors), assistant-masked (GGUF PyTorch hooks), or "
        "assistant-only (GGUF assistant turns blended with general anchors)",
        "full",
        choices=("full", "assistant-dense", "assistant-masked", "assistant-only"),
    ),
    "calibration_data": flag(
        "rows file (JSONL, JSON, CSV, Parquet, or TXT) for --imatrix, --vllm, or --mlx",
        metavar="FILE",
    ),
    "calibration_mix": flag(
        "general-domain anchor blend ratio for assistant calibration modes (default 0.3)",
        0.3,
        "RATIO",
    ),
    "eval_data": gguf(
        "with --gguf: disjoint evaluation rows file for --max-kld or quantized verdict on external models",
        metavar="FILE",
    ),
    "prune_experts": gguf(
        "with --gguf: physically prune MoE experts to INT per layer before quantization", int, "INT"
    ),
    "trim_vocab": gguf(
        "with --gguf: Rule-P BPE vocabulary trimming after quantization ('auto' or positive "
        "integer); shrinks embedding/output tables by dropping unused tokens (dropped tokens "
        "cannot be produced as single tokens on off-domain text)",
        metavar="VAL",
    ),
    "text_only": gguf(
        "with --gguf: export text weights only of a vision-language model (drops image encoder)",
        False,
    ),
    "mmproj": gguf(
        "with --gguf: also export the multimodal vision projector (model-mmproj.gguf) via "
        "llama.cpp's convert_hf_to_gguf.py --mmproj",
        False,
    ),
    "allow_unverified": gguf(
        "with --gguf --prune-experts: skip the post-pruning structural KLD gate", False
    ),
    "allow_custom_runtime": gguf(
        "with --gguf: allow transforms that require a patched non-stock runtime", False
    ),
    "no_nextn": gguf(
        "with --gguf: omit built-in NextN/MTP layers where supported by the converter", False
    ),
    "mtp": gguf(
        "with --gguf: export built-in NextN/MTP layers and pass --nextn to llama-imatrix where "
        "supported by the converter",
        False,
    ),
    "ollama": gguf(
        "with --gguf: also add the model to Ollama under NAME (`ollama create`); with several "
        "types, one model per type, NAME:<type>. A NAME Ollama already has is refused unless "
        "--replace is given",
        metavar="NAME",
    ),
    "ollama_replace": flag(
        "with --ollama: replace the model of that name Ollama already has",
        False,
        names=("--ollama-replace", "--replace"),
    ),
    "converter": gguf(
        "with --gguf: a GGUF converter to use instead of the one Actuator installs, for example "
        "llama.cpp's convert_hf_to_gguf.py; a converter script runs under Actuator's Python and "
        "needs its own requirements there; or give the command that runs it",
        metavar="PATH",
    ),
}

PushFlags = {
    "artifact": arg(
        "a run's directory (its export-adapter or export-native is pushed), its export-adapter or "
        "export-native, or a directory `actuator export` wrote"
    ),
    "repo": flag(
        "the Hugging Face repository: owner/name, or name in your own account",
        metavar="NAME",
        required=True,
    ),
    "public": flag("make a new repository public (default: private)", False),
    "export_anyway": flag(
        "upload a model the run's gate held back (that run's folder, export-native.scoring or "
        "adapter, which it keeps); its model card says it was held back",
        False,
    ),
}


def add_export_arguments(parser: argparse.ArgumentParser) -> None:
    register(parser, ExportSource)
    register(parser.add_mutually_exclusive_group(required=True), ExportFormatFlags)
    register(parser, ExportFlags)
