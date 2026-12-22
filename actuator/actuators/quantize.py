"""Every way ``actuator export`` writes a model smaller or elsewhere.

GGUF orchestration lives in :mod:`actuator.actuators._quantize_gguf`; model-source,
adapter, Ollama, and calibration helpers live in :mod:`actuator.actuators._quantize_source`.
This module re-exports the complete public API and implements TorchAO, vLLM/llm-compressor,
SpinQuant rotation, REAP pruning, and MLX export entrypoints.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from actuator.actuators._quantize_gguf import (
    EXPORT_LOG,
    GGUF_DEFAULT,
    GGUF_DIRECT,
    GGUF_NOTES,
    GGUF_TYPES,
    GGUF_UNQUANTIZED,
    PROBE_CHUNKS,
    _needs_no_mtp,
    _strip_zero_qwen35_output_biases,
    gguf,
    gguf_ready,
    gguf_tools,
)
from actuator.actuators._quantize_source import (
    CALIBRATION_ROWS,
    GGUF_DROPS_OUTPUT,
    INSTALLER,
    _conversion_blocked,
    _env_offline,
    _ollama_key,
    _pinned_adapter_model,
    _refuse_images,
    _refuse_mlx_unloadable,
    _refuse_reward_model,
    _run_recipe,
    _unwrap_local_model_dir,
    adapter,
    adapter_load,
    adapter_takes_template,
    calibration_texts,
    held_back_by,
    is_adapter,
    is_hub_repo_id,
    kept_model,
    merged,
    merges_here,
    ollama_listed,
    ollama_names,
    ollama_taken,
    qat_scheme,
    refuse_dropped_output,
    refuse_held,
    refuse_taken_ollama,
    refuse_without_ollama,
    resolve_model_source,
    run_adapter,
    run_export,
    run_export_with_state,
    select_run_adapter,
    system_prompt,
    tools_facts,
    tools_refusal,
    trained_as_chat,
    training_rows,
)
from actuator.actuators.export import ExportArtifact, export_checkpoint, export_mlx
from actuator.errors import ActuatorRefusal, install_command, installer_command

__all__ = [
    "CALIBRATION_ROWS",
    "EXPORT_LOG",
    "GGUF_DEFAULT",
    "GGUF_DIRECT",
    "GGUF_DROPS_OUTPUT",
    "GGUF_NOTES",
    "GGUF_TYPES",
    "GGUF_UNQUANTIZED",
    "INSTALLER",
    "PROBE_CHUNKS",
    "TORCHAO_SCHEMES",
    "TORCHAO_UNSUPPORTED",
    "_conversion_blocked",
    "_needs_no_mtp",
    "_ollama_key",
    "_pinned_adapter_model",
    "_run_recipe",
    "_strip_zero_qwen35_output_biases",
    "adapter",
    "adapter_load",
    "adapter_takes_template",
    "calibration_texts",
    "gguf",
    "gguf_ready",
    "gguf_tools",
    "held_back_by",
    "is_adapter",
    "is_hub_repo_id",
    "kept_model",
    "merged",
    "merges_here",
    "mlx",
    "mlx_ready",
    "ollama_listed",
    "ollama_names",
    "ollama_taken",
    "prune",
    "qat_scheme",
    "refuse_dropped_output",
    "refuse_held",
    "refuse_taken_ollama",
    "refuse_without_ollama",
    "resolve_model_source",
    "rotate",
    "run_adapter",
    "run_export",
    "run_export_with_state",
    "select_run_adapter",
    "system_prompt",
    "tools_facts",
    "tools_refusal",
    "torchao",
    "torchao_ready",
    "trained_as_chat",
    "training_rows",
    "vllm",
    "vllm_ready",
]

TORCHAO_SCHEMES: dict[str, str] = {
    "int4": "4-bit weights in groups of 128 (Int4WeightOnlyConfig; an Ampere or newer NVIDIA GPU)",
    "int8": "8-bit weights, one scale per row (IntxWeightOnlyConfig)",
    "fp8-fp8": (
        "8-bit float weights and activations, one scale per row "
        "(Float8DynamicActivationFloat8WeightConfig; an Ada or newer NVIDIA GPU)"
    ),
    "nvfp4": (
        "4-bit float weights and activations in blocks of 16 "
        "(NVFP4DynamicActivationNVFP4WeightConfig; a Blackwell NVIDIA GPU)"
    ),
    "mxfp8": (
        "8-bit float weights and activations in blocks of 32 "
        "(MXDynamicActivationMXWeightConfig; a Blackwell NVIDIA GPU)"
    ),
    "cactus": "8-bit weights in groups of 32, Cactus's layout (IntxWeightOnlyConfig)",
}

TORCHAO_UNSUPPORTED: dict[str, str] = {
    "fp8-int4": (
        "it needs Meta's mslk kernels, which no Actuator install carries, and this install's "
        "torchao (0.18) cannot save its 4-bit weights into a checkpoint"
    ),
    "int8-int4": (
        "it is a mobile (ExecuTorch) scheme that also quantizes embeddings and unties the "
        "output layer, whereas this export quantizes the saved model as transformers loads it"
    ),
    "phone-deployment": (
        "it is an alias for int8-int4 (ExecuTorch), which also quantizes embeddings and "
        "unties the output layer, whereas this export quantizes the saved model as "
        "transformers loads it"
    ),
    "mxfp4": (
        "torchao cannot serialize packed MXFP4 checkpoints through transformers "
        "TorchAoConfig yet; export with --vllm MXFP4 or --gguf mxfp4_moe instead"
    ),
    "ste-1.58": (
        "it is a straight-through 1.58-bit QAT scheme with no TorchAO checkpoint format; "
        "export with --gguf tq1_0 / tq2_0 (or --mlx --q-bits 2) instead"
    ),
    "ste-2bit": (
        "it is a straight-through 2-bit QAT scheme with no TorchAO checkpoint format; export "
        "with --gguf q2_k / tq2_0 (or --mlx --q-bits 2) instead"
    ),
}


def torchao_ready(model_dir: str | Path, scheme: str, *, as_trained: bool = False) -> None:
    _refuse_reward_model(Path(model_dir), "torchao's checkpoint")
    if scheme in TORCHAO_UNSUPPORTED:
        own = " (the scheme this run trained for, training.qat_scheme)" if as_trained else ""
        raise ActuatorRefusal(
            (
                f"--torchao {scheme}{own} cannot be written on this install: "
                f"{TORCHAO_UNSUPPORTED[scheme]}. Export another scheme ("
                f"{', '.join(TORCHAO_SCHEMES)}), or --gguf. Nothing was exported."
            )
        )
    if scheme not in TORCHAO_SCHEMES:
        raise ActuatorRefusal(
            (
                f"--torchao {scheme} is not one of training.qat_scheme's schemes. This "
                f"install writes {', '.join(TORCHAO_SCHEMES)}. Nothing was exported."
            )
        )
    if importlib.util.find_spec("torchao") is None:
        raise ActuatorRefusal(
            (
                "--torchao needs torchao, which Actuator's installer adds on Linux with an "
                "NVIDIA GPU. On a Mac, --mlx --q-bits 4 writes a quantized model for Apple "
                "Silicon; anywhere, --gguf writes one for Ollama and LM Studio. Nothing was "
                "exported."
            )
        )
    _refuse_images(
        Path(model_dir),
        (
            "torchao's checkpoint of it would answer without seeing them: this export loads "
            "it as a causal language model and saves its tokenizer, not the processor that "
            "turns a picture into the model's input"
        ),
    )


def vllm_ready(model_dir: str | Path) -> Path:
    _refuse_reward_model(Path(model_dir), "vLLM's checkpoint")
    from actuator.adapters.llmcompressor import python as environment

    python = environment()
    if not python.is_file():
        raise ActuatorRefusal(
            (
                "--vllm runs llm-compressor in its own environment beside Actuator, which is "
                f"not installed (looked for {python}). Install vLLM Quantization from the "
                f"app, or run {installer_command('--with-llmcompressor')}. Nothing was "
                "exported."
            ),
            code="export_tools_missing",
            facts={"tool": "llm-compressor", "path": str(python)},
            remedies=(
                {"addon": "vllm-export"},
                {"command": installer_command("--with-llmcompressor")},
            ),
        )
    _refuse_images(
        Path(model_dir),
        (
            "llm-compressor's checkpoint is written here with its one-shot recipe for a "
            "language model, which is not made for the part that reads images"
        ),
    )
    return python


def mlx_ready(model_dir: str | Path, *, export_anyway: bool = False) -> None:
    resolved = _unwrap_local_model_dir(model_dir, export_anyway=export_anyway)
    _refuse_reward_model(resolved, "MLX")
    if importlib.util.find_spec("mlx_lm") is None:
        raise ActuatorRefusal(
            (
                "--mlx needs mlx-lm, which Actuator installs on Apple Silicon Macs: "
                f"{install_command('mlx')}. Elsewhere, --gguf writes a model for Ollama and "
                "LM Studio. Nothing was exported."
            )
        )
    _refuse_images(
        resolved,
        (
            "an MLX model of it would answer without seeing them: mlx-lm converts the "
            "language model and leaves the part that reads images behind"
        ),
    )
    _refuse_mlx_unloadable(resolved)


def torchao(
    model_dir: str | Path, out: str | Path, scheme: str, *, as_trained: bool = False
) -> ExportArtifact:
    torchao_ready(model_dir, scheme, as_trained=as_trained)
    from importlib.metadata import version

    def write(source: Path, path: Path) -> None:
        import torch
        from torchao.prototype.mx_formats import (
            MXDynamicActivationMXWeightConfig,
            NVFP4DynamicActivationNVFP4WeightConfig,
        )
        from torchao.quantization import (
            Float8DynamicActivationFloat8WeightConfig,
            Int4WeightOnlyConfig,
            IntxWeightOnlyConfig,
            PerAxis,
            PerGroup,
            PerRow,
        )
        from transformers import AutoConfig, TorchAoConfig

        from actuator.adapters.loading import loaders

        config = {
            "int4": lambda: Int4WeightOnlyConfig(
                group_size=128, int4_packing_format="tile_packed_to_4d"
            ),
            "int8": lambda: IntxWeightOnlyConfig(weight_dtype=torch.int8, granularity=PerAxis(0)),
            "fp8-fp8": lambda: Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()),
            "nvfp4": lambda: NVFP4DynamicActivationNVFP4WeightConfig(use_triton_kernel=False),
            "mxfp8": lambda: MXDynamicActivationMXWeightConfig(
                activation_dtype=torch.float8_e4m3fn, weight_dtype=torch.float8_e4m3fn
            ),
            "cactus": lambda: IntxWeightOnlyConfig(
                weight_dtype=torch.int8, granularity=PerGroup(32)
            ),
        }[scheme]()
        quantization = TorchAoConfig(config, modules_to_not_convert=None)
        model_class, tokenizer_class = loaders(None, AutoConfig.from_pretrained(source))
        print(f"  quantizing {source} with torchao ({scheme})", flush=True)
        model = model_class.from_pretrained(
            source, dtype=torch.bfloat16, device_map="auto", quantization_config=quantization
        )
        model.save_pretrained(path)
        tokenizer_class.from_pretrained(source).save_pretrained(path)

    return export_checkpoint(
        Path(model_dir),
        out,
        converter=write,
        format_name=f"torchao-{scheme}",
        exporter_name=f"transformers TorchAoConfig, torchao {version('torchao')}",
        quantized=True,
    )


def _resolve_backend_calibration(
    model_dir: str | Path,
    *,
    calibration: Sequence[str] | None,
    calibration_data: str | Path | None,
    calibration_mode: str,
    calibration_mix: float,
    backend_name: str,
    limit: int | None = None,
    chat: bool | None = None,
) -> Sequence[str] | None:
    if calibration_mode == "assistant-masked":
        raise ActuatorRefusal(
            (
                "--calibration-mode assistant-masked writes a GGUF importance matrix and is "
                f"only supported for --gguf, not {backend_name}. Use --calibration-mode "
                "assistant-dense or full instead. Nothing was exported."
            )
        )
    if calibration is not None:
        return calibration[:limit] if limit is not None else calibration
    if calibration_data is None:
        return None
    from actuator.actuators import _calibration

    kwargs: dict[str, Any] = {
        "model_dir": model_dir,
        "mode": calibration_mode,
        "mix": calibration_mix,
        "chat": chat,
    }
    if limit is not None:
        kwargs["limit"] = limit
    return _calibration.prepare_calibration_texts(calibration_data, **kwargs).texts


_VLLM_OPTS = frozenset(
    {"block_size", "ignore_extra", "calibration_mode", "calibration_data", "calibration_mix"}
)


def vllm(
    model_dir: str | Path,
    out: str | Path,
    scheme: str,
    *,
    calibration: Sequence[str] | None = None,
    pre_transform: str = "none",
    algorithm: str = "rtn",
    kv_quant: str = "none",
    **options: Any,
) -> ExportArtifact:
    bad = sorted(set(options) - _VLLM_OPTS)
    if bad:
        raise TypeError(f"vllm() got unexpected keyword argument(s): {', '.join(bad)}")
    from actuator.adapters.llmcompressor import runner

    norm_kv = kv_quant.strip().lower() if isinstance(kv_quant, str) else "none"
    norm_kv = "none" if norm_kv in ("", "f16", "bf16") else norm_kv
    block_size = options.get("block_size")
    ignore_extra = options.get("ignore_extra")
    err = runner.validate_quantize_options(
        scheme,
        pre_transform=pre_transform,
        algorithm=algorithm,
        kv_quant=norm_kv,
        block_size=block_size,
    )
    if (err) is not None:
        raise ActuatorRefusal(err)
    python = vllm_ready(model_dir)
    eff_cal = _resolve_backend_calibration(
        model_dir,
        calibration=calibration,
        calibration_data=options.get("calibration_data"),
        calibration_mode=str(options.get("calibration_mode", "full")),
        calibration_mix=float(options.get("calibration_mix", 0.3)),
        backend_name="--vllm",
    )

    def write(source: Path, path: Path) -> None:
        with tempfile.TemporaryDirectory(prefix="actuator-calibration-") as work:
            rows = None
            if eff_cal is not None:
                rows = Path(work) / "calibration.jsonl"
                rows.write_text(
                    "".join(json.dumps({"text": t}) + "\n" for t in eff_cal), encoding="utf-8"
                )
            print(f"  quantizing {source} with llm-compressor ({scheme})", flush=True)
            done = subprocess.run(
                runner.command(
                    python,
                    source,
                    scheme,
                    path,
                    rows,
                    action="quantize",
                    pre_transform=pre_transform,
                    algorithm=algorithm,
                    kv_quant=norm_kv,
                    block_size=block_size,
                    ignore_extra=ignore_extra,
                ),
                check=False,
            )
        if done.returncode == runner.REFUSED:
            raise ActuatorRefusal(f"llm-compressor refused {scheme}: its reason is above.")
        if done.returncode != 0:
            raise ActuatorRefusal(
                (
                    f"llm-compressor exited {done.returncode} (its output is above). Nothing "
                    "was exported."
                )
            )

    return export_checkpoint(
        Path(model_dir),
        out,
        converter=write,
        format_name=f"compressed-tensors-{scheme.lower()}",
        exporter_name=f"llm-compressor ({python})",
        quantized=True,
    )


def rotate(
    model_dir: str | Path,
    out: str | Path,
    *,
    rotations: Sequence[str] | str = ("r1", "r2"),
    block_size: int | None = None,
) -> ExportArtifact:
    from actuator.adapters.llmcompressor import runner

    if block_size is not None and block_size <= 0:
        raise ActuatorRefusal(
            f"--block-size must be a positive integer, got {block_size}. Nothing was written."
        )
    rot_str = rotations if isinstance(rotations, str) else ",".join(rotations)
    rot_items = [p.strip().lower() for p in rot_str.split(",") if p.strip()]
    if not rot_items or not set(rot_items) <= {"r1", "r2"}:
        raise ActuatorRefusal(
            (
                f"--rotations must be a comma-separated subset of r1,r2; got {rotations!r}. "
                "Nothing was written."
            )
        )
    python = vllm_ready(model_dir)

    def write(source: Path, path: Path) -> None:
        print(
            f"  rotating {source} with llm-compressor SpinQuant ({','.join(rot_items)})", flush=True
        )
        done = subprocess.run(
            runner.command(
                python,
                source,
                out=path,
                action="rotate",
                rotations=rot_items,
                block_size=block_size,
            ),
            check=False,
        )
        if done.returncode == runner.REFUSED:
            raise ActuatorRefusal("llm-compressor refused SpinQuant rotation: its reason is above.")
        if done.returncode != 0:
            raise ActuatorRefusal(
                (
                    f"llm-compressor rotate exited {done.returncode} (its output is above). "
                    "Nothing was written."
                )
            )

    return export_checkpoint(
        Path(model_dir),
        out,
        converter=write,
        format_name="rotated-16bit",
        exporter_name=f"llm-compressor spinquant ({python})",
        quantized=False,
    )


def prune(
    model_dir: str | Path,
    out: str | Path,
    *,
    method: str = "reap",
    keep_ratio: float = 0.75,
    calibration: Sequence[str] | None = None,
    calibration_data: str | Path | None = None,
    calibration_mode: str = "full",
    calibration_mix: float = 0.3,
    calibration_samples: int | None = None,
    ignore_extra: Sequence[str] | None = None,
) -> ExportArtifact:
    from actuator.adapters.llmcompressor import runner

    if method != "reap":
        raise ActuatorRefusal(
            f"Unknown pruning method {method!r}; supported method is 'reap'. Nothing was written."
        )
    if not (0.0 < float(keep_ratio) < 1.0):
        raise ActuatorRefusal(
            (
                f"--keep-ratio must be strictly between 0 and 1 (e.g. 0.75), got {keep_ratio}"
                ". Nothing was written."
            )
        )
    python = vllm_ready(model_dir)
    eff_cal = _resolve_backend_calibration(
        model_dir,
        calibration=calibration,
        calibration_data=calibration_data,
        calibration_mode=calibration_mode,
        calibration_mix=calibration_mix,
        backend_name="compress prune",
        limit=calibration_samples,
    )
    if not eff_cal:
        raise ActuatorRefusal(
            (
                "REAP MoE expert pruning requires calibration rows (--calibration-data "
                "FILE). Nothing was written."
            )
        )

    def write(source: Path, path: Path) -> None:
        with tempfile.TemporaryDirectory(prefix="actuator-prune-cal-") as work:
            rows = Path(work) / "calibration.jsonl"
            rows.write_text(
                "".join(json.dumps({"text": t}) + "\n" for t in eff_cal), encoding="utf-8"
            )
            print(
                f"  pruning {source} with llm-compressor REAP (keep_ratio={keep_ratio})", flush=True
            )
            done = subprocess.run(
                runner.command(
                    python,
                    source,
                    out=path,
                    calibration=rows,
                    action="prune",
                    keep_ratio=keep_ratio,
                    ignore_extra=ignore_extra,
                ),
                check=False,
            )
        if done.returncode == runner.REFUSED:
            raise ActuatorRefusal("llm-compressor refused REAP pruning: its reason is above.")
        if done.returncode != 0:
            raise ActuatorRefusal(
                (
                    f"llm-compressor prune exited {done.returncode} (its output is above). "
                    "Nothing was written."
                )
            )

    return export_checkpoint(
        Path(model_dir),
        out,
        converter=write,
        format_name=f"pruned-{method}",
        exporter_name=f"llm-compressor reap ({python})",
        quantized=False,
    )


_MLX_OPTS = frozenset(
    {
        "quant_predicate",
        "target_bpw",
        "dwq_cache_targets",
        "calibration",
        "calibration_data",
        "calibration_mode",
        "calibration_mix",
        "export_anyway",
    }
)


def mlx(
    model_dir: str | Path,
    out: str | Path,
    q_bits: int | None = None,
    *,
    method: str = "convert",
    q_mode: str = "affine",
    q_group_size: int | None = None,
    **options: Any,
) -> ExportArtifact:
    bad = sorted(set(options) - _MLX_OPTS)
    if bad:
        raise TypeError(f"mlx() got unexpected keyword argument(s): {', '.join(bad)}")
    from actuator.actuators import _mlx_compress

    export_anyway = bool(options.get("export_anyway", False))
    resolved_model = _unwrap_local_model_dir(model_dir, export_anyway=export_anyway)
    mlx_ready(resolved_model, export_anyway=export_anyway)
    eff_cal = _resolve_backend_calibration(
        resolved_model,
        calibration=options.get("calibration"),
        calibration_data=options.get("calibration_data"),
        calibration_mode=str(options.get("calibration_mode", "full")),
        calibration_mix=float(options.get("calibration_mix", 0.3)),
        backend_name="--mlx",
    )
    offline = _env_offline()
    quant_predicate = options.get("quant_predicate")
    target_bpw = options.get("target_bpw")
    dwq_cache_targets = bool(options.get("dwq_cache_targets", True))
    resolved = _mlx_compress.validate_mlx_options(
        resolved_model,
        method=method,
        q_bits=q_bits,
        q_mode=q_mode,
        q_group_size=q_group_size,
        quant_predicate=quant_predicate,
        target_bpw=target_bpw,
        calibration_texts=eff_cal,
        offline=offline,
    )
    mlx_meta: dict[str, Any] = {}

    def write(source: Path, path: Path) -> None:
        _mlx_compress.run_mlx_compress(
            source,
            path,
            method=method,
            q_bits=q_bits,
            q_mode=q_mode,
            q_group_size=q_group_size,
            quant_predicate=quant_predicate,
            target_bpw=target_bpw,
            dwq_cache_targets=dwq_cache_targets,
            calibration_texts=eff_cal,
            offline=offline,
            result_metadata=mlx_meta,
        )

    is_q = (
        resolved.q_bits is not None
        or resolved.method != "convert"
        or resolved.q_mode != "affine"
        or resolved.quant_predicate is not None
    )
    artifact = export_mlx(resolved_model, out, converter=write, quantized=is_q)
    return replace(artifact, metadata={**artifact.metadata, **mlx_meta}) if mlx_meta else artifact
